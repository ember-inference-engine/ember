//! Live Wide `CP4-EP4` and `DP2-CP2-EP4` context-parallel prefill execution
//! (`cp4_prefill{T}` & `cp2_prefill{T}`, `Refs #2334`).
//!
//! Activates `#2368`'s lockstep `try_decide_cp_prefill` scheduler and
//! [`CpHelperLeaseTable`] in live Wide DP4-EP4 serving with **zero P2P KV
//! migration**, **zero new flags/env vars** (100% manifest-auto), and **zero
//! `unsafe`**:
//!
//! 1. **Exact-span owner coalescing (`resolve_wide_cp_owner_span`):** coalesces
//!    contiguous strictly non-terminal, non-boundary, non-state-transfer reports
//!    whose exact token sum equals `cp{2,4}_prefill{T}` (`0%` padding, never
//!    crossing `terminal_prefill*`, `last_prefill`, or interior `snapshot1` /
//!    dual-checkpoint boundaries).
//! 2. **Bitmask mirror continuity (`CpWorldRelay`):** cold chunks starting at
//!    `prompt_start == 0` can enter either `CP4` or `CP2`; continuation chunks
//!    (`prompt_start > 0`) require every rank in the CP group to hold committed
//!    KV pages for `[0..prompt_start)`, enabling zero-recompute `CP4 -> CP2`
//!    downshift when a 2nd cold prompt arrives while fail-closing `CP2 -> CP4`.
//! 3. **Helper scratch lease + rank-local `init1` (`WideCpHelperPool`):** idle
//!    helper ranks allocate a non-colliding scratch slot (`free_slot_for_lanes`),
//!    lease VRAM pages (`PagePool`), run rank-local `init1` on chunk 0 so
//!    `PreparedBatch` sees `r.status == RUNNING` / matching `generation` /
//!    `consumed_tokens == 0`, stage the owner's immutable `Arc<Vec<u32>>` slice
//!    with symmetric `SharedEngramGather` coalescing (2→1 / 4→1), and launch
//!    `cp{2,4}_prefill{T}` in exact `LaunchGate` lockstep.
//! 4. **2-phase commit vote & leak-free reclamation:** Owner + Helper(s) stage
//!    and vote via `CpWorldRelay::vote_group_ready` before launching GPU work;
//!    any refusal rolls back newly leased pages and falls back together to
//!    `launch_dp_ep_zero_live`. Non-CP steps, deferred admissions, mode switches,
//!    and epoch exits call [`WideCpHelperPool::release_all`] so `100%` of helper
//!    KV pages are returned immediately.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;

use super::super::packed_prefill;
use super::super::{lane_prefill_selected, PrearmedEngram, Serving};
use super::cp_warm_hydrate;
use super::dual_mode_step;
use super::graph_index::DpEpGraphIndex;
use super::prefill_select::commit_coexec_subchunk_remainder;
use super::upcast_engram::{self, NextUpcastRung, UpcastRungSpec};
use super::{
    is_ep_collective_graph, lane_is_decode_ready, next_prefill_report, Live, PrefillSelectContext,
};
use crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
use crate::prefill_policy::is_coexec_cp2_prefill;
use crate::rank_group::cp_prefill::{
    CpHelperLeaseKey, CpHelperLeaseTable, CpOwnerChunk, CpOwnerPublish, CpWavePlan,
    CP_HELPER_IDLE_TTL_STEPS, WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS,
};
use crate::rank_group::{DpEpPrefillCandidate, DpEpRankStepReport, RankWorld};

type CpOwnerRank = (
    bool,
    bool,
    u32,
    bool,
    Reverse<usize>,
    u32,
    Reverse<u64>,
    Reverse<usize>,
);

#[inline]
fn cp_lane_reports_and_next(lane: &Live) -> Option<(&[crate::contract_stage::Report], usize)> {
    if let Some(st) = lane.mtp_prefill.as_ref() {
        Some((&st.reports, st.next))
    } else if let Some(st) = lane.prefill.as_ref() {
        Some((&st.reports, st.next))
    } else {
        None
    }
}

#[inline]
fn cp_lane_in_progress(lane: &Live) -> bool {
    let Some((reports, next)) = cp_lane_reports_and_next(lane) else {
        return false;
    };
    let clamped_next = next.min(reports.len());
    clamped_next > 0
        && reports[..clamped_next]
            .iter()
            .any(|r| is_ep_collective_graph(&r.graph))
}

#[inline]
fn cp_lane_remaining_tokens(lane: &Live, next_report: &crate::contract_stage::Report) -> usize {
    let Some((reports, next)) = cp_lane_reports_and_next(lane) else {
        return next_report
            .prompt_end
            .saturating_sub(next_report.prompt_start);
    };
    let clamped_next = next.min(reports.len());
    if clamped_next + 1 == reports.len() {
        return next_report
            .prompt_end
            .saturating_sub(next_report.prompt_start);
    }
    let remaining: usize = reports[clamped_next..]
        .iter()
        .filter(|r| is_ep_collective_graph(&r.graph))
        .map(|r| r.prompt_end.saturating_sub(r.prompt_start))
        .sum();
    if remaining > 0 {
        remaining
    } else {
        next_report
            .prompt_end
            .saturating_sub(next_report.prompt_start)
    }
}

#[inline]
fn cp_lane_wait(ctx: PrefillSelectContext<'_>, lane_uid: u64) -> u32 {
    let Some(first_seen) = ctx.first_seen else {
        return 0;
    };
    let seen = first_seen.get(&lane_uid).copied().unwrap_or(ctx.epoch_step);
    u32::try_from(ctx.epoch_step.saturating_sub(seen)).unwrap_or(u32::MAX)
}

#[inline]
fn cp_owner_lane_rank(
    in_progress: bool,
    lane_wait: u32,
    is_pioneer: bool,
    remaining_tokens: usize,
    lane_uid: u64,
    idx: usize,
    continuous: bool,
) -> CpOwnerRank {
    if !continuous {
        return (
            false,
            false,
            0,
            false,
            Reverse(0),
            0,
            Reverse(0),
            Reverse(idx),
        );
    }
    let starved = lane_wait >= DP_EP_PREFILL_STARVE_STEPS;
    let starved_wait = if starved { lane_wait } else { 0 };
    (
        in_progress,
        starved,
        starved_wait,
        is_pioneer,
        Reverse(remaining_tokens),
        lane_wait,
        Reverse(lane_uid),
        Reverse(idx),
    )
}

/// Minimum VRAM KV page headroom reserved for local active decode/speculative
/// lanes on a rank holding a dormant Wide CP helper mirror.
const CP_HELPER_DECODE_RESERVE_MIN_PAGES: usize = 64;
/// Per-decode-lane VRAM KV page headroom multiplier when pruning dormant helper
/// mirrors under KV pressure.
const CP_HELPER_DECODE_RESERVE_PER_LANE: usize = 4;

/// Minimum VRAM KV page headroom reserved for local active decode/speculative
/// lanes on a rank acting as (or holding a mirror for) a Wide CP helper.
#[inline]
fn helper_decode_vram_reserve(active_decode_lanes: usize) -> usize {
    if active_decode_lanes == 0 {
        0
    } else {
        CP_HELPER_DECODE_RESERVE_MIN_PAGES
            .max(active_decode_lanes.saturating_mul(CP_HELPER_DECODE_RESERVE_PER_LANE))
    }
}

/// Exact-fit contiguous non-terminal owner span covering one Wide
/// `cp{2,4}_prefill{T}` launch (`0%` padding).
pub(super) struct WideCpOwnerSpan {
    pub(super) is_mtp: bool,
    pub(super) prompt_start: usize,
    pub(super) prompt_end: usize,
    /// Zero for a mixed CP2 strict prefix of the front native rung. The
    /// staged remainder replaces the front rung only after the pair commits.
    pub(super) consumed_reports: usize,
    pub(super) lane_seq: i64,
    pub(super) execution_rows: u64,
    pub(super) next_rung: Option<NextUpcastRung>,
    /// Next exact-fit contiguous non-terminal Wide CP chunk
    /// `(graph, next_prompt_end)` immediately following `prompt_end`, so both
    /// owner and helpers overlap Chunk `k + 1`'s Zig-Zag Engram gather during
    /// Chunk `k`.
    pub(super) next_cp_lookahead: Option<(String, usize)>,
}

/// Active helper-side scratch slot and pooled KV pages mirroring one remote
/// owner lane across consecutive non-terminal Wide CP chunks.
struct WideCpHelperSlot {
    slot: i64,
    state_slot: i64,
    generation: i64,
    owner_generation: i64,
    lease: Option<ember_core::PageLease>,
    pages: Vec<i32>,
    initialized: bool,
    last_world_step: u64,
    prearmed: Option<PrearmedEngram>,
}

/// Per-rank Wide CP helper KV lease & scratch-slot manager.
///
/// Tracks committed history through [`CpHelperLeaseTable`] and owns the real
/// [`ember_core::PageLease`]s backing each active mirror so dropping or calling
/// [`Self::release_all`] returns `100%` of pages back to `Serving::kv_pool`.
#[derive(Default)]
pub(super) struct WideCpHelperPool {
    table: CpHelperLeaseTable,
    slots: BTreeMap<CpHelperLeaseKey, WideCpHelperSlot>,
}

/// Newly allocated resources for one staged helper chunk that are committed to
/// [`WideCpHelperPool`] only after the 2-phase group vote and GPU launch succeed.
struct PendingHelperAlloc {
    key: CpHelperLeaseKey,
    slot: i64,
    state_slot: i64,
    generation: i64,
    owner_generation: i64,
    is_new_slot: bool,
    hydrated_from_zero: bool,
    extra_lease: Option<ember_core::PageLease>,
    staging_pages: Vec<i32>,
    initialized_now: bool,
}

impl WideCpHelperPool {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub(super) fn active_lease_pages(&self) -> usize {
        self.table.total_leased_pages()
    }

    #[cfg(test)]
    pub(super) fn has_prearmed(&self, key: CpHelperLeaseKey) -> bool {
        self.slots.get(&key).is_some_and(|s| s.prearmed.is_some())
    }

    #[cfg(test)]
    pub(super) fn mirror_pages_for_test(&self, key: CpHelperLeaseKey) -> Option<&[i32]> {
        self.slots.get(&key).map(|s| s.pages.as_slice())
    }

    /// Drop any dormant helper Engram lookahead arms before this rank runs an
    /// active non-CP prefill so helper `PrefetchSlot`s never contend with
    /// active prefill lookahead while retaining the helper KV mirror itself.
    pub(super) fn clear_prearmed(&mut self) {
        for slot in self.slots.values_mut() {
            slot.prearmed = None;
        }
    }

    /// Take the prearmed Engram lookahead stored on `key` for the upcoming CP
    /// continuation chunk.
    fn take_prearmed(&mut self, key: CpHelperLeaseKey) -> Option<PrearmedEngram> {
        self.slots.get_mut(&key).and_then(|s| s.prearmed.take())
    }

    /// Reconcile owner-side CP mirrors against `lives` (evicting any owned
    /// lane whose cursor moved past `committed_tokens`, transitioned to decode,
    /// retired, or migrated) and prune helper-side mirrors that were
    /// invalidated by their owner, collided with a live slot, exceeded
    /// [`CP_HELPER_IDLE_TTL_STEPS`], or crowd local decode VRAM headroom.
    ///
    /// Lock-free O(1) fast-path (~2 ns) when `serving.rank` owns no active CP
    /// mirrors and `self.slots.is_empty()`.
    pub(super) fn reconcile_and_prune(
        &mut self,
        serving: &mut Serving,
        world: &RankWorld,
        lives: &[Live],
        world_step: u64,
    ) {
        world.cp_relay.reconcile_owner_lanes(
            serving.rank,
            |lane_uid, owner_gen, committed_tokens| {
                lives.iter().any(|lane| {
                    lane.lane_uid == lane_uid
                        && !lane.done
                        && !lane.restore_refused()
                        && lane.resume.generation == owner_gen
                        && lane_next_prefill_cursor(lane) == Some(committed_tokens)
                })
            },
        );

        if self.slots.is_empty() {
            return;
        }
        let active_decode_lanes = lives.iter().filter(|l| lane_is_decode_ready(l)).count();
        let decode_reserve = helper_decode_vram_reserve(active_decode_lanes);
        let decode_vram_tight = if decode_reserve > 0 {
            serving.kv_pool.as_ref().is_some_and(|pool| {
                helper_vram_headroom_pages(serving, pool, decode_reserve) < decode_reserve
            })
        } else {
            false
        };
        let to_release: Vec<CpHelperLeaseKey> = self
            .slots
            .iter()
            .filter_map(|(&key, entry)| {
                // Only poll `cp_relay.is_rank_mirrored` once `world_step` has
                // strictly advanced past `entry.last_world_step`: that proves
                // every rank has crossed the next `dp_ep_agree_step` barrier
                // and therefore the owner's `record_committed_group` from
                // `entry.last_world_step` has happened-before this check.
                let owner_still_valid = world_step <= entry.last_world_step
                    || world.cp_relay.is_rank_mirrored(serving.rank, key);
                let slot_collision = lives.iter().any(|l| l.slot == entry.slot);
                let ttl_expired =
                    world_step.saturating_sub(entry.last_world_step) > CP_HELPER_IDLE_TTL_STEPS;
                (!owner_still_valid || slot_collision || ttl_expired || decode_vram_tight)
                    .then_some(key)
            })
            .collect();
        for key in to_release {
            self.release_key(serving, world, key);
        }
    }

    /// Release one helper mirror lease, returning its `PageLease` to
    /// `Serving::kv_pool` and clearing this rank's mirror bit in `world.cp_relay`.
    pub(super) fn release_key(
        &mut self,
        serving: &mut Serving,
        world: &RankWorld,
        key: CpHelperLeaseKey,
    ) {
        if let Some(entry) = self.slots.remove(&key) {
            if let Some(lease) = entry.lease {
                serving.release_leased_pages(lease);
            }
        }
        let _ = self.table.release(key);
        world.cp_relay.clear_rank_mirror(serving.rank, key);
    }

    /// An unfilled last page can carry part of the next continuation without
    /// another lease. A cold start releases the mirror, including that page.
    fn mirror_tail_tokens(&self, page_tokens: usize) -> usize {
        self.slots
            .iter()
            .map(|(&key, slot)| {
                slot.pages
                    .len()
                    .saturating_mul(page_tokens)
                    .saturating_sub(self.table.committed_tokens(key))
            })
            .max()
            .unwrap_or(0)
    }

    /// Release all helper mirror leases held on this rank (invoked before
    /// non-CP steps, deferred admissions, Narrow mode flips, and epoch exits),
    /// clearing only helper bits so any lane owned by `serving.rank` retains
    /// its own owner mirror bit.
    pub(super) fn release_all(&mut self, serving: &mut Serving, world: &RankWorld) {
        if self.slots.is_empty() {
            return;
        }
        let keys: Vec<CpHelperLeaseKey> = self.slots.keys().copied().collect();
        for key in keys {
            if let Some(entry) = self.slots.remove(&key) {
                if let Some(lease) = entry.lease {
                    serving.release_leased_pages(lease);
                }
            }
            let _ = self.table.release(key);
            world.cp_relay.clear_rank_mirror(serving.rank, key);
        }
        world.cp_relay.clear_all_for_rank(serving.rank);
    }

    /// Release any helper lease whose scratch `slot` collides with a live lane
    /// in `lives` (defensive guard if a client lane was admitted onto this rank).
    pub(super) fn release_conflicting_slots(
        &mut self,
        serving: &mut Serving,
        world: &RankWorld,
        lives: &[Live],
    ) {
        if self.slots.is_empty() || lives.is_empty() {
            return;
        }
        let colliding: Vec<CpHelperLeaseKey> = self
            .slots
            .iter()
            .filter_map(|(&key, entry)| lives.iter().any(|l| l.slot == entry.slot).then_some(key))
            .collect();
        for key in colliding {
            self.release_key(serving, world, key);
        }
    }

    /// Prepare scratch slot, VRAM page lease delta, and either chunk-0
    /// rank-local `init1` or warm-prefix BAR1 P2P + `restore1` hydration for
    /// mirroring `chunk` on this helper rank. Any failure rolls back newly
    /// allocated pages cleanly before returning `Err`.
    fn prepare_for_chunk(
        &mut self,
        serving: &mut Serving,
        world: &RankWorld,
        dual_epoch: Option<&mut dual_mode_step::DualModeEpochState>,
        lives: &[Live],
        key: CpHelperLeaseKey,
        chunk: &CpOwnerChunk,
    ) -> Result<PendingHelperAlloc> {
        let page_tokens = serving.page_tokens.max(1);
        let needed_pages = chunk.prompt_end.div_ceil(page_tokens);
        if serving.page_table_reach != 0 && needed_pages as u64 > serving.page_table_reach {
            anyhow::bail!(
                "CP helper needed_pages={needed_pages} exceeds page_table_reach={}",
                serving.page_table_reach
            );
        }

        // Drop any stale mirror of a DIFFERENT owner lane on this helper rank so
        // at most one mirror lease is pinned at a time (e.g. CP4 -> CP2 switch
        // where Ranks 2 & 3 start mirroring Rank 2 instead of Rank 0).
        let stale_keys: Vec<CpHelperLeaseKey> =
            self.slots.keys().copied().filter(|&k| k != key).collect();
        for stale in stale_keys {
            self.release_key(serving, world, stale);
        }

        if chunk.prompt_start == 0 {
            // Fresh cold start from token 0: drop any previous mirror for `key`
            // so we allocate a clean generation + fresh rank-local `init1`.
            if self.slots.contains_key(&key) {
                self.release_key(serving, world, key);
            }
            let slot_usize = serving
                .free_slot_avoiding_async_reply(lives)
                .or_else(|| {
                    if serving.has_pending_async_reply_snapshots() {
                        serving.drain_pending_async_reply_if_needed();
                        serving.free_slot_avoiding_async_reply(lives)
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("no free scratch slot on CP helper rank {}", serving.rank)
                })?;
            let slot = slot_usize as i64;
            let state_slot = serving.live_state_slot(slot);
            let generation = serving.next_generation(slot);
            let (extra_lease, staging_pages) = alloc_helper_pages(serving, None, needed_pages)?;
            if let Err(err) = init_helper_slot_if_needed(
                serving,
                slot,
                state_slot,
                generation,
                &staging_pages,
                chunk,
            ) {
                if let Some(lease) = extra_lease {
                    serving.release_leased_pages(lease);
                }
                return Err(err);
            }
            Ok(PendingHelperAlloc {
                key,
                slot,
                state_slot,
                generation,
                owner_generation: chunk.owner_generation,
                is_new_slot: true,
                hydrated_from_zero: false,
                extra_lease,
                staging_pages,
                initialized_now: true,
            })
        } else if let Some(warm) = chunk.warm_hydration.as_ref().filter(|_| {
            // Zero-P2P reuse on `CP2 -> CP4` mid-prefill upjumps (or partial
            // sibling prune recovery): if this helper ALREADY holds an exact
            // live mirror of `(key, owner_generation, prompt_start)`, skip BAR1
            // P2P + `restore*` completely and fall through to the delta-page
            // continuation branch below!
            !(self.table.committed_tokens(key) == chunk.prompt_start
                && self.slots.get(&key).is_some_and(|e| {
                    e.owner_generation == chunk.owner_generation
                        && e.initialized
                        && !lives.iter().any(|l| l.slot == e.slot)
                }))
        }) {
            // Fresh warm-prefix bootstrap (`prompt_start > 0`): drop any stale
            // mirror for `key`, lease `[0..prompt_end)` VRAM pages, pull
            // `[0..prompt_start)` + sealed continuation state via BAR1 P2P
            // (with local GDDR7 D2D dedup), and run rank-local `restore*`.
            if self.slots.contains_key(&key) {
                self.release_key(serving, world, key);
            }
            let dm_epoch = dual_epoch.ok_or_else(|| {
                anyhow::anyhow!(
                    "warm CP helper rank {} missing DualModeEpochState",
                    serving.rank
                )
            })?;
            let memory = cp_warm_hydrate::serving_warm_cp_memory(serving, world, Some(dm_epoch))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "warm CP helper rank {} missing PeerMemoryTable or restore* graph",
                        serving.rank
                    )
                })?;
            let slot_usize = serving
                .free_slot_avoiding_async_reply(lives)
                .or_else(|| {
                    if serving.has_pending_async_reply_snapshots() {
                        serving.drain_pending_async_reply_if_needed();
                        serving.free_slot_avoiding_async_reply(lives)
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no free scratch slot on warm CP helper rank {}",
                        serving.rank
                    )
                })?;
            let slot = slot_usize as i64;
            let state_slot = serving.live_state_slot(slot);
            let generation = serving.next_generation(slot);
            let (extra_lease, staging_pages) = alloc_helper_pages(serving, None, needed_pages)?;
            if let Err(warm_err) = cp_warm_hydrate::hydrate_helper_warm_cp_prefix(
                serving,
                lives,
                &memory,
                dm_epoch,
                slot,
                state_slot,
                generation,
                &staging_pages,
                chunk,
                warm,
            ) {
                if let Some(lease) = extra_lease {
                    if warm_err.dma_unsynced {
                        // Async BAR1/D2D DMA into destination VRAM pages could
                        // not be drained: withhold the pages permanently so
                        // `kv_pool` never re-leases them while GPU writes may
                        // still be in flight.
                        std::mem::forget(lease);
                    } else {
                        serving.release_leased_pages(lease);
                    }
                }
                if warm_err.dma_unsynced {
                    serving.context_dead = true;
                    serving.abandoned_launch = true;
                }
                return Err(warm_err.err);
            }
            Ok(PendingHelperAlloc {
                key,
                slot,
                state_slot,
                generation,
                owner_generation: chunk.owner_generation,
                is_new_slot: true,
                hydrated_from_zero: true,
                extra_lease,
                staging_pages,
                initialized_now: true,
            })
        } else {
            // Continuation chunk (`prompt_start > 0`): must match existing committed mirror!
            let committed = self.table.committed_tokens(key);
            anyhow::ensure!(
                committed == chunk.prompt_start,
                "CP helper lease mismatch for owner={} lane={}: committed={committed} != prompt_start={}",
                key.owner_rank,
                key.lane_uid,
                chunk.prompt_start
            );
            let entry = self.slots.get(&key).ok_or_else(|| {
                anyhow::anyhow!(
                    "CP helper missing active slot for continuation owner={} lane={}",
                    key.owner_rank,
                    key.lane_uid
                )
            })?;
            anyhow::ensure!(
                entry.owner_generation == chunk.owner_generation,
                "CP helper owner generation mismatch for owner={} lane={}: mirror={} != chunk={}",
                key.owner_rank,
                key.lane_uid,
                entry.owner_generation,
                chunk.owner_generation
            );
            anyhow::ensure!(
                entry.initialized && !lives.iter().any(|l| l.slot == entry.slot),
                "CP helper slot {} unavailable for continuation",
                entry.slot
            );
            let existing_pages = entry.pages.len();
            let delta = needed_pages.saturating_sub(existing_pages);
            let after_page = entry
                .pages
                .last()
                .copied()
                .and_then(|p| u64::try_from(p).ok());
            let (extra_lease, new_page_ids) = if delta > 0 {
                alloc_helper_pages(serving, after_page, delta)?
            } else {
                (None, Vec::new())
            };
            let mut staging_pages = Vec::with_capacity(existing_pages + new_page_ids.len());
            staging_pages.extend_from_slice(&entry.pages);
            staging_pages.extend_from_slice(&new_page_ids);
            Ok(PendingHelperAlloc {
                key,
                slot: entry.slot,
                state_slot: entry.state_slot,
                generation: entry.generation,
                owner_generation: entry.owner_generation,
                is_new_slot: false,
                hydrated_from_zero: false,
                extra_lease,
                staging_pages,
                initialized_now: false,
            })
        }
    }

    /// Commit `pending` into the helper pool after the CP group launch succeeds.
    fn commit_pending(
        &mut self,
        pending: PendingHelperAlloc,
        chunk_start: usize,
        chunk_end: usize,
        page_tokens: usize,
        world_step: u64,
        next_prearmed: Option<PrearmedEngram>,
    ) -> Result<()> {
        let key = pending.key;
        let effective_start = if pending.hydrated_from_zero {
            0
        } else {
            chunk_start
        };
        self.table
            .advance_chunk(key, effective_start, chunk_end, page_tokens, world_step)
            .map_err(|e| anyhow::anyhow!(e))?;
        if pending.is_new_slot {
            self.slots.insert(
                key,
                WideCpHelperSlot {
                    slot: pending.slot,
                    state_slot: pending.state_slot,
                    generation: pending.generation,
                    owner_generation: pending.owner_generation,
                    lease: pending.extra_lease,
                    pages: pending.staging_pages,
                    initialized: pending.initialized_now,
                    last_world_step: world_step,
                    prearmed: next_prearmed,
                },
            );
        } else if let Some(entry) = self.slots.get_mut(&key) {
            if let Some(mut extra) = pending.extra_lease {
                if let Some(existing_lease) = entry.lease.as_mut() {
                    existing_lease
                        .append(&mut extra)
                        .map_err(|e| anyhow::anyhow!("CP helper lease append failed: {e}"))?;
                } else {
                    entry.lease = Some(extra);
                }
            }
            entry.pages = pending.staging_pages;
            entry.last_world_step = world_step;
            entry.prearmed = next_prearmed;
        }
        Ok(())
    }

    /// Roll back `pending` when staging or the 2-phase ready vote declines,
    /// releasing any newly leased pages without disturbing an existing prefix lease.
    fn rollback_pending(&mut self, serving: &mut Serving, pending: PendingHelperAlloc) {
        if let Some(lease) = pending.extra_lease {
            serving.release_leased_pages(lease);
        }
        if let Some(entry) = self.slots.get_mut(&pending.key) {
            entry.prearmed = None;
        }
    }
}

/// Avoid a second CachedRing walk when the cold probe and reusable mirrors
/// already cover the warm offer plus the parked decoders' reserve.
fn warm_helper_offer(
    max_pages: usize,
    decode_reserve: usize,
    mirrors: usize,
    probed_pages: usize,
    probe: impl FnOnce(usize) -> usize,
) -> usize {
    let target = max_pages
        .saturating_add(decode_reserve)
        .saturating_sub(mirrors);
    if probed_pages >= target {
        max_pages
    } else {
        probe(target)
            .saturating_add(mirrors)
            .saturating_sub(decode_reserve)
            .min(max_pages)
    }
}

/// Available VRAM KV pages on this helper rank, including reclaimable
/// unpinned follower peer blocks and idle (unpinned, no live subtree)
/// `SessionCache` prefixes that [`alloc_helper_pages`] can immediately evict.
///
/// Fast-paths on raw free VRAM headroom so steady waves with ample free pages
/// perform zero scans; on VMM-tiered pools, counts strictly VRAM-resident
/// pages (`pid < vram_capacity`) and never counts Host-NUMA VMM pages.
fn helper_vram_headroom_pages(
    serving: &Serving,
    pool: &ember_core::PagePool,
    needed: usize,
) -> usize {
    if !pool.has_host_vmm_tier() {
        let raw = pool.free_pages();
        if raw >= needed {
            return raw;
        }
        let after_peer = raw.saturating_add(serving.peer_block_cache.reclaimable_pages());
        if after_peer >= needed {
            return after_peer.min(pool.capacity());
        }
        return after_peer
            .saturating_add(serving.idle_cached_reclaimable_pages())
            .min(pool.capacity());
    }
    let stats = pool.tier_stats();
    let raw = stats.vram_free;
    if raw >= needed {
        return raw;
    }
    // Mirror the allocator's peer-first, VRAM-only reclaim policy, including
    // pinned anchors and ancestors of shared readers and row-reuse slots.
    serving.wide_vram_headroom_up_to(pool, None, needed)
}

fn alloc_helper_pages(
    serving: &mut Serving,
    after_page: Option<u64>,
    count: usize,
) -> Result<(Option<ember_core::PageLease>, Vec<i32>)> {
    if count == 0 {
        return Ok((None, Vec::new()));
    }
    if let Some(pool) = serving.kv_pool.as_ref().cloned() {
        let is_vmm = pool.has_host_vmm_tier();
        let free_now = || {
            if is_vmm {
                pool.tier_stats().vram_free
            } else {
                pool.free_pages()
            }
        };
        // Never probe with a doomed `lease`/`lease_in_tier`: a refused lease
        // increments `PagePoolStats::refusals` (`ember_kv_pool_exhausted_total`)
        // even when warm peer/prefix caches have plenty of reclaimable pages
        // (`serve/kv_boot.rs:773`). Reclaim on demand BEFORE calling `lease`.
        if free_now() < count {
            if is_vmm {
                let ts = pool.tier_stats();
                let missing = count.saturating_sub(ts.vram_free).max(1);
                let _ = serving
                    .peer_block_cache
                    .evict_unpinned_vram(missing, ts.vram_capacity as u64);
            } else {
                let missing = count.saturating_sub(pool.free_pages()).max(1);
                let _ = serving.peer_block_cache.evict_unpinned(missing);
            }
        }
        if free_now() < count {
            if is_vmm {
                let _ = serving.reclaim_idle_vram_prefixes_until(count);
            } else {
                let _ = serving.evict_idle_prefixes_until(count);
            }
        }
        let avail = free_now();
        if avail < count {
            anyhow::bail!(
                "CP helper KV pool lacks {count} free {} pages after reclamation (available={avail})",
                if is_vmm { "VRAM" } else { "pool" }
            );
        }
        let mut lease = if is_vmm {
            pool.lease_in_tier(ember_core::PageTier::Vram, count)
        } else {
            pool.lease_after(after_page, count)
        }
        .map_err(|e| anyhow::anyhow!("CP helper KV pool lease ({count} pages) failed: {e}"))?;
        serving.clear_lease_pages(&mut lease);
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        Ok((Some(lease), pages))
    } else {
        // Legacy/unpooled synthetic test fixture: monotonic non-negative page ids.
        let base = after_page.map_or(0, |p| p + 1);
        let pages: Vec<i32> = (0..count).map(|i| (base as i32) + (i as i32)).collect();
        Ok((None, pages))
    }
}

fn has_wide_init_graph(graphs: &[ember_core::GraphContract]) -> bool {
    graphs.iter().any(|g| {
        g.kind == crate::contract_stage::kind::INIT && !ember_core::is_narrow_graph_name(&g.name)
    })
}

fn min_wide_cp_chunk_tokens(
    graph_index: &DpEpGraphIndex,
    group_sizes_mask: u8,
    max_tokens: usize,
    refused_upcast: &BTreeSet<String>,
) -> usize {
    let mut min_cap: Option<usize> = None;
    for (bit, cp_group) in [
        (ember_core::CP_GROUP_BIT_2, 2usize),
        (ember_core::CP_GROUP_BIT_4, 4usize),
    ] {
        if (group_sizes_mask & bit) == 0 {
            continue;
        }
        for no_mtp in [false, true] {
            graph_index.for_each_non_terminal_cp_prefill_for(
                cp_group,
                usize::MAX,
                no_mtp,
                max_tokens,
                refused_upcast,
                |_, cap| {
                    if cap > 0 {
                        min_cap = Some(min_cap.map_or(cap, |cur| cur.min(cap)));
                    }
                },
            );
        }
    }
    min_cap.unwrap_or(max_tokens)
}

fn init_helper_slot_if_needed(
    serving: &mut Serving,
    slot: i64,
    state_slot: i64,
    generation: i64,
    pages: &[i32],
    chunk: &CpOwnerChunk,
) -> Result<()> {
    #[cfg(test)]
    if serving.scripted.is_some() && serving.built.is_empty() {
        return Ok(());
    }
    serving.execute_rank_local_init_with_prompt(
        slot,
        state_slot,
        generation,
        pages,
        &chunk.ids,
        &chunk.sampling,
        chunk.budget,
        None,
        chunk.eos_count,
    )
}

/// Current prefill cursor for an owner lane, preserving Wide CP mirror
/// continuity across both paused prefill rungs (`prompt_start`) and local
/// mid-ladder `snapshot1` checkpoints (`boundary == Some(committed_tokens)`).
fn lane_next_prefill_cursor(lane: &Live) -> Option<usize> {
    let (rep, _) = next_prefill_report(lane)?;
    if rep.prompt_end > rep.prompt_start {
        Some(rep.prompt_start)
    } else {
        rep.boundary
    }
}

/// Measure an exact-fit contiguous non-terminal Wide CP span of `target_cap`
/// tokens starting at `reports[start_idx]`, leaving `>= 1` trailing token and
/// `>= 1` trailing report for `terminal_prefill*`.
fn measure_wide_cp_span_at(
    lane: &Live,
    reports: &[crate::contract_stage::Report],
    start_idx: usize,
    last_prefill: Option<usize>,
    target_cap: usize,
    target_no_mtp: bool,
    graph_index: &DpEpGraphIndex,
) -> Option<(usize, usize, usize)> {
    if target_cap == 0 {
        return None;
    }
    let first = reports.get(start_idx)?;
    if !packed_prefill::lane_report_packable_fields(lane, first) {
        return None;
    }
    let prompt_start = first.prompt_start;
    let mut span_end = prompt_start;
    let mut consumed = 0usize;
    for (offset, rep) in reports[start_idx..].iter().enumerate() {
        let idx = start_idx + offset;
        if rep.sample || rep.pending_input || rep.boundary.is_some() || last_prefill == Some(idx) {
            break;
        }
        let meta = graph_index.resolve(&rep.graph);
        if !meta.is_collective
            || !meta.is_prefill_kind
            || meta.is_complete_prefill
            || meta.is_packed_or_piped
            || meta.is_state_transfer
            || meta.no_mtp != target_no_mtp
        {
            break;
        }
        if rep.prompt_end <= rep.prompt_start || rep.prompt_start != span_end {
            break;
        }
        span_end = rep.prompt_end;
        consumed += 1;
        if span_end.saturating_sub(prompt_start) >= target_cap {
            break;
        }
    }
    let span_tokens = span_end.saturating_sub(prompt_start);
    if consumed == 0
        || span_tokens != target_cap
        || span_end >= lane.ids.len()
        || start_idx + consumed >= reports.len()
    {
        return None;
    }
    Some((prompt_start, span_end, consumed))
}

/// Resolve the next exact-fit contiguous Wide CP chunk `(graph, next_end)`
/// immediately following `span_end` (`reports[next_start_idx]`), preferring the
/// same `graph` (`target_cap`) and stepping down cleanly to a smaller
/// `cp{cp_group}_prefill{T}` graph near the prompt tail.
#[allow(clippy::too_many_arguments)]
fn resolve_wide_cp_next_cp_lookahead(
    lane: &Live,
    reports: &[crate::contract_stage::Report],
    next_start_idx: usize,
    last_prefill: Option<usize>,
    span_end: usize,
    graph: &str,
    cp_group: usize,
    target_cap: usize,
    target_no_mtp: bool,
    graph_index: &DpEpGraphIndex,
) -> Option<(String, usize)> {
    if let Some((ns, ne, _)) = measure_wide_cp_span_at(
        lane,
        reports,
        next_start_idx,
        last_prefill,
        target_cap,
        target_no_mtp,
        graph_index,
    ) {
        if ns == span_end {
            return Some((graph.to_owned(), ne));
        }
    }
    let remaining_after = lane.ids.len().saturating_sub(span_end);
    if remaining_after < 2 {
        return None;
    }
    let empty_refused = BTreeSet::new();
    if is_coexec_cp2_prefill(graph) {
        return graph_index
            .wide_coexec_cp2_prefills_for(
                target_no_mtp,
                (target_cap - 1).min(remaining_after - 1),
                &empty_refused,
            )
            .find_map(|(name, cap)| {
                let (ns, ne, _) = measure_wide_cp_span_at(
                    lane,
                    reports,
                    next_start_idx,
                    last_prefill,
                    cap,
                    target_no_mtp,
                    graph_index,
                )?;
                (ns == span_end).then(|| (name.to_owned(), ne))
            });
    }
    let mut best: Option<(usize, String, usize)> = None;
    graph_index.for_each_non_terminal_cp_prefill_for(
        cp_group,
        remaining_after,
        target_no_mtp,
        target_cap,
        &empty_refused,
        |cand_graph, cand_cap| {
            if cand_cap >= target_cap {
                return;
            }
            if let Some((ns, ne, _)) = measure_wide_cp_span_at(
                lane,
                reports,
                next_start_idx,
                last_prefill,
                cand_cap,
                target_no_mtp,
                graph_index,
            ) {
                if ns == span_end
                    && best.as_ref().is_none_or(|(best_cap, best_g, _)| {
                        (cand_cap, cand_graph) > (*best_cap, best_g.as_str())
                    })
                {
                    best = Some((cand_cap, cand_graph.to_owned(), ne));
                }
            }
        },
    );
    best.map(|(_, g, ne)| (g, ne))
}

/// Coalesce `>= 1` contiguous strictly non-terminal, non-boundary,
/// non-state-transfer reports starting at `lane`'s current report into an
/// exact-fit `cp{2,4}_prefill{T}[-no-mtp]` span (`0%` padding, leaving `>= 1`
/// token for `terminal_prefill*`).
pub(super) fn resolve_wide_cp_owner_span(
    lane: &Live,
    graph: &str,
    graph_index: &DpEpGraphIndex,
) -> Option<WideCpOwnerSpan> {
    let (cp_group, target_cap) = crate::prefill_policy::cp_encoder_prefill_spec(graph)?;
    if target_cap == 0 || lane.done || lane.restore_refused() {
        return None;
    }
    let target_no_mtp = graph.ends_with("-no-mtp");
    let (is_mtp, reports, start_idx, last_prefill, execution_rows) =
        if let Some(st) = lane.mtp_prefill.as_ref() {
            (
                true,
                st.reports.as_slice(),
                st.next,
                Some(st.last_prefill),
                st.execution_rows,
            )
        } else if let Some(st) = lane.prefill.as_ref() {
            (false, st.reports.as_slice(), st.next, None, 1u64)
        } else {
            return None;
        };
    let first = reports.get(start_idx)?;
    let first_tokens = first.prompt_end.saturating_sub(first.prompt_start);
    let split = first_tokens > target_cap && is_coexec_cp2_prefill(graph);
    // Even when peeling a smaller mixed prefix, prove the entire native
    // rung is non-terminal, contiguous and followed by a separate tail.
    let (prompt_start, span_end, consumed) = measure_wide_cp_span_at(
        lane,
        reports,
        start_idx,
        last_prefill,
        if split { first_tokens } else { target_cap },
        target_no_mtp,
        graph_index,
    )?;
    if split {
        let split_end = prompt_start + target_cap;
        let repeat = span_end - split_end >= target_cap;
        return Some(WideCpOwnerSpan {
            is_mtp,
            prompt_start,
            prompt_end: split_end,
            consumed_reports: 0,
            lane_seq: first.sequence,
            execution_rows,
            next_rung: Some(NextUpcastRung {
                graph: if repeat {
                    graph.to_owned()
                } else {
                    first.graph.clone()
                },
                sequence: first.sequence.saturating_add(1),
                start: split_end,
                end: if repeat {
                    split_end + target_cap
                } else {
                    span_end
                },
            }),
            next_cp_lookahead: repeat.then(|| (graph.to_owned(), split_end + target_cap)),
        });
    }
    let next_start_idx = start_idx + consumed;
    let next_cp_lookahead = resolve_wide_cp_next_cp_lookahead(
        lane,
        reports,
        next_start_idx,
        last_prefill,
        span_end,
        graph,
        cp_group,
        target_cap,
        target_no_mtp,
        graph_index,
    );
    let next_rung = if let Some((ref next_graph, next_end)) = next_cp_lookahead {
        reports.get(next_start_idx).map(|r| NextUpcastRung {
            graph: next_graph.clone(),
            sequence: r.sequence,
            start: span_end,
            end: next_end,
        })
    } else {
        reports.get(next_start_idx).and_then(|r| {
            (r.prompt_end > r.prompt_start && !r.pending_input).then(|| NextUpcastRung {
                graph: r.graph.clone(),
                sequence: r.sequence,
                start: r.prompt_start,
                end: r.prompt_end,
            })
        })
    };
    Some(WideCpOwnerSpan {
        is_mtp,
        prompt_start,
        prompt_end: span_end,
        consumed_reports: consumed,
        lane_seq: first.sequence,
        execution_rows,
        next_rung,
        next_cp_lookahead,
    })
}

/// Advance `lane`'s prefill ladder past `span.consumed_reports` reports after a
/// committed Wide `cp{2,4}_prefill{T}` step, keeping trailing report sequences
/// strictly monotonic.
fn advance_wide_cp_owner_reports(
    lane: &mut Live,
    graph: &str,
    span: &WideCpOwnerSpan,
    cohort_seq: i64,
    frame: usize,
    completion_frames: i64,
) {
    if span.is_mtp {
        let Some(state) = lane.mtp_prefill.as_mut() else {
            return;
        };
        let k = state.next;
        if let Some(report) = state.reports.get_mut(k) {
            report.graph = graph.to_string();
            report.prompt_start = span.prompt_start;
            report.prompt_end = span.prompt_end;
            report.sequence = cohort_seq;
            report.frame = frame;
        }
        state.whole_ladder = false;
        state.page_table_window_len = 0;
        state.next = k
            .saturating_add(span.consumed_reports)
            .min(state.reports.len());
        state.bump_trailing_sequences(state.next, cohort_seq.saturating_add(1), completion_frames);
    } else {
        let Some(state) = lane.prefill.as_mut() else {
            return;
        };
        let k = state.next;
        if let Some(report) = state.reports.get_mut(k) {
            report.graph = graph.to_string();
            report.prompt_start = span.prompt_start;
            report.prompt_end = span.prompt_end;
            report.sequence = cohort_seq;
            report.frame = frame;
        }
        state.whole_ladder = false;
        state.first_rung = None;
        state.page_table_window_len = 0;
        state.next = k
            .saturating_add(span.consumed_reports)
            .min(state.reports.len());
        state.bump_trailing_sequences(state.next, cohort_seq.saturating_add(1), completion_frames);
    }
}

#[derive(Default)]
struct WideCpOffers {
    candidates: Vec<DpEpPrefillCandidate>,
    ranks: Vec<(bool, CpOwnerRank)>,
    warm_needed: Vec<usize>,
}

impl Serving {
    /// Filter and finalize `report`'s Wide `CP4-EP4` / `DP2-CP2-EP4` candidates,
    /// `cp_prefill_enabled` gate, and per-rank `cp_helper_blocked` guard:
    ///
    /// - Only emits `cp{2,4}_prefill{T}` buckets backed by an exact-fit
    ///   contiguous non-terminal owner span whose prefix `[0..prompt_start)` is
    ///   already mirrored across the full CP group in `world.cp_relay`.
    /// - Sets `report.cp_prefill_enabled = true` automatically (0 flags) when
    ///   the signed package declares CP graphs, `--deterministic` is off, and
    ///   `init*` exists (on real GPU sessions), while unconditionally setting
    ///   `report.cp_helper_blocked` whenever this rank lacks a free scratch
    ///   slot or VRAM headroom above its active-decode reserve.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_wide_cp_prefill_report(
        &self,
        world: &RankWorld,
        dual_epoch: Option<&dual_mode_step::DualModeEpochState>,
        lives: &[Live],
        refused_upcast: &BTreeSet<String>,
        warm_cp_refused: &BTreeSet<(u64, usize)>,
        helpers: &WideCpHelperPool,
        prefill_first_seen: &std::collections::HashMap<u64, u64>,
        prefill_epoch_step: u64,
        last_wide_world_step: u64,
        report: &mut DpEpRankStepReport,
    ) {
        report.cp_warm_helper_vram_pages = 0;
        report.cp_helper_delta_tokens = None;
        report.cp4_warm_needed_pages.clear();
        report.cp2_warm_needed_pages.clear();
        if let Some(coexec) = report.coexec_cp2.as_deref_mut() {
            coexec.candidates.clear();
            coexec.warm_needed_pages.clear();
            coexec.graphs.clear();
        }
        let Some(cp) = world.parallelism().cp_prefill else {
            report.cp_prefill_enabled = false;
            report.cp_helper_blocked = false;
            report.cp4_prefill_candidates.clear();
            report.cp2_prefill_candidates.clear();
            return;
        };
        let graph_index = self.dp_ep_graph_index();
        let has_coexec_cp2 = cp.group_sizes_mask & ember_core::CP_GROUP_BIT_2 != 0
            && graph_index.has_wide_coexec_cp2_prefills();
        let has_any_cp_graph = graph_index.has_wide_cp4_prefills()
            || graph_index.has_wide_cp2_prefills()
            || has_coexec_cp2;
        if self.deterministic
            || !has_any_cp_graph
            || cp.max_tokens == 0
            || cp.group_sizes_mask == 0
            || (self.s.session.is_some() && !has_wide_init_graph(&self.contracts.model.graphs))
        {
            report.cp_prefill_enabled = false;
            report.cp_helper_blocked = false;
            report.cp4_prefill_candidates.clear();
            report.cp2_prefill_candidates.clear();
            return;
        }

        // A helper may have no prefill lanes at all. Publish its usable
        // catalog independently of the owner's exact-fit offers.
        let mut min_coexec_cap = cp.max_tokens;
        if has_coexec_cp2 {
            for no_mtp in [false, true] {
                for (name, cap) in
                    graph_index.wide_coexec_cp2_prefills_for(no_mtp, cp.max_tokens, refused_upcast)
                {
                    min_coexec_cap = min_coexec_cap.min(cap);
                    report
                        .coexec_cp2
                        .get_or_insert_with(Default::default)
                        .graphs
                        .push(name.to_owned());
                }
            }
        }
        let offer_coexec_cp2 = report
            .coexec_cp2
            .as_deref()
            .is_some_and(|c| !c.graphs.is_empty());

        let warm_mem = cp_warm_hydrate::serving_warm_cp_memory(self, world, dual_epoch);
        let warm_tx_row_avail = warm_mem.as_deref().is_some_and(|mem| {
            let state_pool_rows = mem.rank_memory(self.rank).map(|m| m.state_pool.rows);
            self.count_wide_rebalance_available_tx_rows(lives, state_pool_rows) > 0
        });
        let page_tokens = self.page_tokens.max(1);
        let ctx = if report.continuous {
            PrefillSelectContext::continuous_with(prefill_first_seen, prefill_epoch_step)
        } else {
            PrefillSelectContext::closed()
        };
        let cp4 = (cp.group_sizes_mask & ember_core::CP_GROUP_BIT_4) != 0
            && graph_index.has_wide_cp4_prefills();
        let cp2_ordinary = (cp.group_sizes_mask & ember_core::CP_GROUP_BIT_2) != 0
            && graph_index.has_wide_cp2_prefills();
        let cp2_coexec =
            (cp.group_sizes_mask & ember_core::CP_GROUP_BIT_2) != 0 && offer_coexec_cp2;
        let cp2 = cp2_ordinary || cp2_coexec;
        let mut offers4 = WideCpOffers::default();
        let mut offers2 = WideCpOffers::default();
        let mut mixed = WideCpOffers::default();
        if cp4 || cp2 {
            for (idx, lane) in lives.iter().enumerate() {
                if lane.done || lane.restore_refused() {
                    continue;
                }
                let Some((rep, _)) = next_prefill_report(lane) else {
                    continue;
                };
                if !packed_prefill::lane_report_packable_fields(lane, rep) {
                    continue;
                }
                let meta = graph_index.resolve(&rep.graph);
                if !meta.is_collective
                    || !meta.is_prefill_kind
                    || meta.is_complete_prefill
                    || meta.is_packed_or_piped
                {
                    continue;
                }
                let remaining = cp_lane_remaining_tokens(lane, rep);
                let [mirror4, mirror2] = world.cp_relay.can_run_cp_groups_at_step(
                    self.rank,
                    lane.lane_uid,
                    lane.resume.generation,
                    rep.prompt_start,
                    [4, 2],
                    Some(last_wide_world_step),
                );
                // Share lane ranking, not mirror eligibility or hydration ROI.
                // Each output still sees lanes in original slice order.
                let mut lane_rank = None;
                for (cp_group, enabled, already_mirrored, out) in [
                    (4, cp4, mirror4, &mut offers4),
                    (2, cp2, mirror2, &mut offers2),
                ] {
                    if !enabled {
                        continue;
                    }
                    let warm_prefix_ok = if already_mirrored || !warm_tx_row_avail {
                        false
                    } else {
                        warm_mem
                            .as_deref()
                            .and_then(|mem| {
                                cp_warm_hydrate::can_owner_warm_hydrate_cp_lane(
                                    self,
                                    mem,
                                    lane,
                                    rep,
                                    cp_group,
                                    remaining,
                                    warm_cp_refused,
                                )
                            })
                            .is_some()
                    };
                    if !already_mirrored && !warm_prefix_ok {
                        continue;
                    }
                    let rank = (
                        already_mirrored,
                        *lane_rank.get_or_insert_with(|| {
                            cp_owner_lane_rank(
                                cp_lane_in_progress(lane),
                                cp_lane_wait(ctx, lane.lane_uid),
                                lane.active_shared_head_pioneer().is_some(),
                                remaining,
                                lane.lane_uid,
                                idx,
                                ctx.continuous,
                            )
                        }),
                    );
                    let offer =
                        |dst: &mut WideCpOffers, graph: &str, cap: usize, complete: bool| {
                            let pos = dst.candidates.iter().position(|c| c.graph == graph);
                            if pos.is_some_and(|i| rank <= dst.ranks[i])
                                || resolve_wide_cp_owner_span(lane, graph, &graph_index).is_none()
                            {
                                return;
                            }
                            let needed_pages = if already_mirrored {
                                0
                            } else {
                                rep.prompt_start.saturating_add(cap).div_ceil(page_tokens)
                            };
                            if let Some(i) = pos {
                                dst.ranks[i] = rank;
                                dst.warm_needed[i] = needed_pages;
                            } else {
                                dst.candidates.push(DpEpPrefillCandidate {
                                    graph: graph.to_owned(),
                                    capacity: cap,
                                    tokens: cap,
                                    complete,
                                    native: true,
                                });
                                dst.ranks.push(rank);
                                dst.warm_needed.push(needed_pages);
                            }
                        };
                    if cp_group == 4 || cp2_ordinary {
                        graph_index.for_each_non_terminal_cp_prefill_for(
                            cp_group,
                            remaining,
                            meta.no_mtp,
                            cp.max_tokens,
                            refused_upcast,
                            |graph, cap| offer(out, graph, cap, false),
                        );
                    }
                    if cp_group == 2 && cp2_coexec {
                        for (graph, cap) in graph_index.wide_coexec_cp2_prefills_for(
                            meta.no_mtp,
                            cp.max_tokens.min(remaining.saturating_sub(1)),
                            refused_upcast,
                        ) {
                            // FullMainOnly for EP matching; never a sampling rung.
                            offer(&mut mixed, graph, cap, true);
                        }
                    }
                }
            }
        }
        report.cp4_prefill_candidates = offers4.candidates;
        report.cp4_warm_needed_pages = offers4.warm_needed;
        report.cp2_prefill_candidates = offers2.candidates;
        report.cp2_warm_needed_pages = offers2.warm_needed;
        if !mixed.candidates.is_empty() || report.coexec_cp2.is_some() {
            let coexec = report.coexec_cp2.get_or_insert_with(Default::default);
            coexec.candidates = mixed.candidates;
            coexec.warm_needed_pages = mixed.warm_needed;
        }

        // Unconditionally evaluate helper slot & VRAM headroom (including the
        // active-decode reserve) on EVERY CP-wired rank — even ranks carrying
        // `cp*_prefill_candidates` — because `try_decide_cp_prefill` can still
        // draft a candidate-holding rank as a CP helper (Priority 3
        // `same_pair_collision`, or Priority 1/2 when `enc_live[r] == 0`).
        // Keeping `cp_prefill_enabled = true` and reporting `cp_helper_blocked`
        // separately lets a VRAM-tight owner still run CP when its helpers are
        // ready while preventing any unsafe helper assignment.
        let has_slot = !helpers.is_empty()
            || crate::serve::pages::free_slot_for_lanes(lives, self.max_batch).is_some();
        let active_decode_lanes = lives
            .iter()
            .filter(|l| lane_is_decode_ready(l))
            .count()
            .max(report.decode_lanes.saturating_add(report.spec_lanes));
        let decode_reserve = helper_decode_vram_reserve(active_decode_lanes);
        let mut probed_pages = 0;
        let has_kv_headroom = match self.kv_pool.as_ref() {
            Some(pool) => {
                let chunk_tokens = if decode_reserve > 0 {
                    // With active parked decoders on this helper rank,
                    // require headroom for the largest ITL-capped CP chunk
                    // (`<= 8,192`) PLUS `decode_reserve` so committing the
                    // chunk never triggers post-wave `decode_vram_tight`
                    // mirror thrashing or decoder KV starvation.
                    cp.max_tokens
                        .min(4 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS)
                } else {
                    min_wide_cp_chunk_tokens(
                        &graph_index,
                        cp.group_sizes_mask,
                        cp.max_tokens,
                        refused_upcast,
                    )
                    .min(min_coexec_cap)
                };
                // Readiness for the smallest graph does not imply that the
                // largest offered chunk fits. Bound the election by the actual
                // delta budget, including partial-page continuation space.
                let max_chunk = if decode_reserve > 0 {
                    chunk_tokens
                } else {
                    cp.max_tokens
                };
                let target = max_chunk
                    .div_ceil(page_tokens)
                    .saturating_add(decode_reserve);
                probed_pages = helper_vram_headroom_pages(self, pool, target);
                let delta_tokens = probed_pages
                    .saturating_sub(decode_reserve)
                    .saturating_mul(page_tokens)
                    .saturating_add(helpers.mirror_tail_tokens(page_tokens));
                report.cp_helper_delta_tokens = Some(delta_tokens);
                probed_pages >= decode_reserve && delta_tokens >= chunk_tokens
            }
            None => true,
        };
        let helper_ready = has_slot && has_kv_headroom;
        report.cp_prefill_enabled = true;
        report.cp_helper_blocked = !helper_ready;
        if helper_ready && warm_mem.is_some() && warm_tx_row_avail {
            report.cp_warm_helper_vram_pages = match self.kv_pool.as_ref() {
                Some(pool) => {
                    let max_warm_pages =
                        cp_warm_hydrate::cp_warm_max_hydration_pages(page_tokens, cp.max_tokens);
                    // Existing helper mirror pages are either reused in
                    // place (`CP2 -> CP4` upjump) or released before warm
                    // allocation (`prepare_for_chunk`), so they contribute
                    // to this rank's usable warm-hydration VRAM capacity
                    // while strictly preserving `decode_reserve` for active
                    // parked decoders on this helper rank.
                    warm_helper_offer(
                        max_warm_pages,
                        decode_reserve,
                        helpers.active_lease_pages(),
                        probed_pages,
                        |target| helper_vram_headroom_pages(self, pool, target),
                    )
                }
                None => usize::MAX,
            };
        }
    }

    fn select_wide_cp_owner_lane(
        &self,
        world: &RankWorld,
        warm_memory: Option<&crate::dual_mode::transfer::PeerMemoryTable>,
        warm_cp_refused: &BTreeSet<(u64, usize)>,
        lives: &[Live],
        graph: &str,
        ctx: PrefillSelectContext<'_>,
    ) -> Option<(usize, WideCpOwnerSpan, bool)> {
        let (cp_group, _) = crate::prefill_policy::cp_encoder_prefill_spec(graph)?;
        let graph_index = self.dp_ep_graph_index();
        let mut best: Option<((bool, CpOwnerRank), usize, WideCpOwnerSpan, bool)> = None;
        for (idx, lane) in lives.iter().enumerate() {
            let Some(span) = resolve_wide_cp_owner_span(lane, graph, &graph_index) else {
                continue;
            };
            let Some((rep, _)) = next_prefill_report(lane) else {
                continue;
            };
            let remaining = cp_lane_remaining_tokens(lane, rep);
            let already_mirrored = world.cp_relay.can_run_cp_chunk(
                self.rank,
                lane.lane_uid,
                lane.resume.generation,
                span.prompt_start,
                cp_group,
            );
            let needs_warm_hydration = if already_mirrored {
                false
            } else if warm_memory
                .and_then(|mem| {
                    cp_warm_hydrate::can_owner_warm_hydrate_cp_lane(
                        self,
                        mem,
                        lane,
                        rep,
                        cp_group,
                        remaining,
                        warm_cp_refused,
                    )
                })
                .is_some()
            {
                true
            } else {
                continue;
            };
            let lane_wait = cp_lane_wait(ctx, lane.lane_uid);
            let rank = (
                already_mirrored,
                cp_owner_lane_rank(
                    cp_lane_in_progress(lane),
                    lane_wait,
                    lane.active_shared_head_pioneer().is_some(),
                    remaining,
                    lane.lane_uid,
                    idx,
                    ctx.continuous,
                ),
            );
            if best.as_ref().is_none_or(|(cur, _, _, _)| rank > *cur) {
                best = Some((rank, idx, span, needs_warm_hydration));
            }
        }
        best.map(|(_, idx, span, warm)| (idx, span, warm))
    }

    /// Execute one world-agreed Wide `CP4-EP4` or `DP2-CP2-EP4` step (`plan`)
    /// in strict lockstep across owner, helper(s), and any idle `CP2` pair.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dp_ep_run_wide_cp_step(
        &mut self,
        world: &RankWorld,
        dual_epoch: Option<&mut dual_mode_step::DualModeEpochState>,
        plan: &CpWavePlan,
        world_step: u64,
        lives: &mut [Live],
        helpers: &mut WideCpHelperPool,
        refused_upcast: &mut BTreeSet<String>,
        warm_cp_refused: &mut BTreeSet<(u64, usize)>,
        select: PrefillSelectContext<'_>,
    ) -> Result<()> {
        self.note_plan_progress();
        let owner_opt = plan.per_rank_owner.get(self.rank).copied().flatten();
        match owner_opt {
            None => {
                // Idle pair in a 1-pair DP2-CP2-EP4 wave: participate
                // zero-live at LaunchGate without wiping a live mirror held
                // for this pair's own paused owner (`reconcile_and_prune`
                // reclaims invalidated, colliding, tight-VRAM, or stale
                // mirrors automatically).
                self.launch_dp_ep_zero_live(&plan.graph)
            }
            Some(owner) if owner == self.rank => {
                helpers.release_all(self, world);
                self.dp_ep_run_wide_cp_owner(
                    world,
                    dual_epoch,
                    plan,
                    world_step,
                    lives,
                    refused_upcast,
                    warm_cp_refused,
                    select,
                )
            }
            Some(owner) => self.dp_ep_run_wide_cp_helper(
                world,
                dual_epoch,
                plan,
                world_step,
                owner,
                lives,
                helpers,
                refused_upcast,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dp_ep_run_wide_cp_owner(
        &mut self,
        world: &RankWorld,
        dual_epoch: Option<&mut dual_mode_step::DualModeEpochState>,
        plan: &CpWavePlan,
        world_step: u64,
        lives: &mut [Live],
        refused_upcast: &mut BTreeSet<String>,
        warm_cp_refused: &mut BTreeSet<(u64, usize)>,
        select: PrefillSelectContext<'_>,
    ) -> Result<()> {
        let graph = plan.graph.as_str();
        let timeout = world.cp_relay.timeout();
        let warm_memory =
            cp_warm_hydrate::serving_warm_cp_memory(self, world, dual_epoch.as_deref());
        let Some((idx, span, needs_warm_hydration)) = self.select_wide_cp_owner_lane(
            world,
            warm_memory.as_deref(),
            warm_cp_refused,
            lives,
            graph,
            select,
        ) else {
            // `select_wide_cp_owner_lane` runs strictly after `dp_ep_agree_step`
            // (happens-after every helper's pre-step `reconcile_and_prune`).
            // Returning `None` here means a helper legitimately pruned its
            // mirror (e.g. `decode_vram_tight`, `slot_collision`, or TTL)
            // between our offer and the barrier — emit a transient zero-live
            // wave WITHOUT permanently blacklisting `graph` in `refused_upcast`.
            world.cp_relay.publish_owner_chunk(
                world_step,
                self.rank,
                CpOwnerPublish::TransientFallbackZeroLive,
            );
            let _ = world.cp_relay.vote_group_ready(
                world_step,
                self.rank,
                plan.cp_group_size,
                self.rank,
                false,
                timeout,
            )?;
            return self.launch_dp_ep_zero_live(graph);
        };
        let lane_uid = lives[idx].lane_uid;
        let eos_count = if lives[idx].eos.suppresses(0) {
            0
        } else {
            self.eos.len()
        };
        let (warm_hydration, owner_tx_snap_row) = if needs_warm_hydration {
            let seal_res = match (warm_memory.as_deref(), dual_epoch) {
                (Some(memory), Some(dm_epoch)) => cp_warm_hydrate::seal_owner_warm_cp_prefix(
                    self,
                    lives,
                    idx,
                    span.prompt_start,
                    eos_count,
                    memory,
                    dm_epoch,
                ),
                _ => Err(anyhow::anyhow!(
                    "warm CP owner missing PeerMemoryTable or DualModeEpochState"
                )),
            };
            match seal_res {
                Ok((hydration, tx_row)) => (Some(hydration), Some(tx_row)),
                Err(error) => {
                    serve_err!(
                        "[  warn  ] DP-EP warm CP owner rank {}.  {graph} snapshot seal failed \
                         ({error:#}); falling back to zero-live",
                        self.rank
                    );
                    warm_cp_refused.insert((lane_uid, span.prompt_start));
                    world.cp_relay.publish_owner_chunk(
                        world_step,
                        self.rank,
                        CpOwnerPublish::TransientFallbackZeroLive,
                    );
                    let _ = world.cp_relay.vote_group_ready(
                        world_step,
                        self.rank,
                        plan.cp_group_size,
                        self.rank,
                        false,
                        timeout,
                    )?;
                    world.note_dp_ep_upcast_refused();
                    return self.launch_dp_ep_zero_live(graph);
                }
            }
        } else {
            (None, None)
        };
        let lane = &mut lives[idx];
        let tokens = span.prompt_end - span.prompt_start;
        // Computed AFTER optional `execute_rank_local_snapshot` so `cohort_seq`
        // stays strictly monotonic past the snapshot's submission sequence.
        let cohort_seq = self.submission.max(span.lane_seq).saturating_add(1).max(1);
        let next_cp_refused = span
            .next_cp_lookahead
            .as_ref()
            .is_some_and(|(g, _)| refused_upcast.contains(g));
        let chunk_next_cp_lookahead = (!next_cp_refused)
            .then(|| span.next_cp_lookahead.clone())
            .flatten();
        let owner_next_rung = (!next_cp_refused)
            .then(|| {
                span.next_rung.as_ref().map(|n| NextUpcastRung {
                    graph: n.graph.clone(),
                    sequence: n.sequence,
                    start: n.start,
                    end: n.end,
                })
            })
            .flatten();
        let chunk = CpOwnerChunk {
            lane_uid: lane.lane_uid,
            ids: Arc::clone(&lane.ids),
            prompt_start: span.prompt_start,
            prompt_end: span.prompt_end,
            owner_generation: lane.resume.generation,
            sampling: lane.sampling.clone(),
            budget: lane.budget,
            eos_count,
            execution_rows: span.execution_rows,
            cohort_seq,
            next_cp_lookahead: chunk_next_cp_lookahead,
            warm_hydration,
        };

        #[cfg(test)]
        if self.scripted.is_some() {
            world.cp_relay.publish_owner_chunk(
                world_step,
                self.rank,
                CpOwnerPublish::Chunk(chunk.clone()),
            );
            let committed = world.cp_relay.vote_group_ready(
                world_step,
                self.rank,
                plan.cp_group_size,
                self.rank,
                true,
                timeout,
            )?;
            if let Some(tx_row) = owner_tx_snap_row {
                tx_row.release(self);
            }
            if !committed {
                world.note_dp_ep_upcast_refused();
                if needs_warm_hydration {
                    warm_cp_refused.insert((lane_uid, span.prompt_start));
                } else {
                    refused_upcast.insert(graph.to_string());
                }
                return self.launch_dp_ep_zero_live(graph);
            }
            world.note_dp_ep_upcast_prefill();
            if self.is_dp_ep_world() {
                self.launch(0, graph)?;
            }
            crate::serve::sim4::sleep_prefill();
            crate::serve::sim4::note_prefill(lane.slot, graph);
            self.submission = cohort_seq;
            self.spec_ready_at = None;
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            if lane.per_request.prefill_started.is_none() {
                lane.per_request.prefill_started = Some(Instant::now());
            }
            let completion_frames = self.completion_frame_count();
            let frame = cohort_seq.rem_euclid(completion_frames.max(1)) as usize;
            world.cp_relay.record_committed_group_at_step(
                self.rank,
                lane.lane_uid,
                lane.resume.generation,
                span.prompt_end,
                plan.cp_group_size,
                world_step,
            );
            if span.consumed_reports == 0 {
                let (orig, _) = next_prefill_report(lane).expect("validated CP2 split");
                let rem_seq = cohort_seq.saturating_add(1);
                let rem = crate::contract_stage::Report {
                    graph: orig.graph.clone(),
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: false,
                    pending_input: false,
                    prompt_start: span.prompt_end,
                    prompt_end: orig.prompt_end,
                    frame: rem_seq.rem_euclid(completion_frames.max(1)) as usize,
                    sequence: rem_seq,
                    boundary: None,
                };
                let sub = crate::contract_stage::Report {
                    graph: graph.to_owned(),
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: false,
                    pending_input: false,
                    prompt_start: span.prompt_start,
                    prompt_end: span.prompt_end,
                    frame,
                    sequence: cohort_seq,
                    boundary: None,
                };
                commit_coexec_subchunk_remainder(
                    lane,
                    span.is_mtp,
                    sub,
                    rem,
                    ember_core::Frame::default(),
                    0,
                    0,
                    rem_seq,
                    completion_frames,
                );
            } else {
                advance_wide_cp_owner_reports(
                    lane,
                    graph,
                    &span,
                    cohort_seq,
                    frame,
                    completion_frames,
                );
            }
            return Ok(());
        }

        // Prove the restaged native remainder before publishing the chunk.
        // A failed owner stage or helper vote drops it without changing the lane.
        let prepared_remainder = if span.consumed_reports == 0 {
            let (orig, _) = next_prefill_report(lane).expect("validated CP2 split");
            let Some(prepared) = self.try_prepare_coexec_subchunk_remainder(
                lane,
                graph,
                &orig.graph,
                &orig.graph,
                span.is_mtp,
                false,
                tokens,
                orig.prompt_end - orig.prompt_start,
                span.prompt_end,
                orig.prompt_end,
                cohort_seq.saturating_add(1),
                span.execution_rows,
                eos_count,
                refused_upcast,
            ) else {
                if let Some(tx_row) = owner_tx_snap_row {
                    tx_row.release(self);
                }
                world.cp_relay.publish_owner_chunk(
                    world_step,
                    self.rank,
                    CpOwnerPublish::FallbackZeroLive,
                );
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    self.rank,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                return self.launch_dp_ep_zero_live(graph);
            };
            Some(prepared)
        } else {
            None
        };

        if prepared_remainder.is_none() && self.engram_full() && self.engram_consumes(graph) {
            if let Err(error) = self.engram_rows_for(graph) {
                if let Some(tx_row) = owner_tx_snap_row {
                    tx_row.release(self);
                }
                serve_err!(
                    "[  warn  ] DP-EP wide CP owner.  {graph} ({tokens} tokens) Engram rows check \
                     failed ({error:#}); falling back to zero-live"
                );
                world.cp_relay.publish_owner_chunk(
                    world_step,
                    self.rank,
                    CpOwnerPublish::FallbackZeroLive,
                );
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    self.rank,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                world.note_dp_ep_upcast_refused();
                refused_upcast.insert(graph.to_string());
                return self.launch_dp_ep_zero_live(graph);
            }
        }

        let lane_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: lane.slot,
            state_slot: lane.state_slot,
            generation: lane.resume.generation,
            consumed: span.prompt_start as i64,
            tokens: &lane.ids[span.prompt_start..span.prompt_end],
            pages: &lane.pages,
            sample: false,
            sampling: &lane.sampling,
            budget: lane.budget,
            eos_count,
        };
        let staged_res = self.stage_single_prefill_into_upload(
            graph,
            &lane_ref,
            &lane.ids,
            cohort_seq,
            span.execution_rows,
            true,
        );
        let (frame, rung_report) = match staged_res {
            Ok(staged) => staged,
            Err(error) => {
                if let Some(tx_row) = owner_tx_snap_row {
                    tx_row.release(self);
                }
                serve_err!(
                    "[  warn  ] DP-EP wide CP owner.  {graph} ({tokens} tokens) refused staging \
                     ({error:#}); falling back to zero-live"
                );
                world.cp_relay.publish_owner_chunk(
                    world_step,
                    self.rank,
                    CpOwnerPublish::FallbackZeroLive,
                );
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    self.rank,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                world.note_dp_ep_upcast_refused();
                refused_upcast.insert(graph.to_string());
                return self.launch_dp_ep_zero_live(graph);
            }
        };

        world
            .cp_relay
            .publish_owner_chunk(world_step, self.rank, CpOwnerPublish::Chunk(chunk));
        let group_ready = world.cp_relay.vote_group_ready(
            world_step,
            self.rank,
            plan.cp_group_size,
            self.rank,
            true,
            timeout,
        )?;
        // Every helper has finished reading `src_tx_snap_row` (or drained its
        // stream on error) before casting its `vote_group_ready` vote; on `Err`
        // (world abort / timeout), leave `tx_row` withheld fail-closed.
        if let Some(tx_row) = owner_tx_snap_row {
            tx_row.release(self);
        }
        if !group_ready {
            drop(frame);
            world.note_dp_ep_upcast_refused();
            if needs_warm_hydration {
                warm_cp_refused.insert((lane_uid, span.prompt_start));
            } else {
                refused_upcast.insert(graph.to_string());
            }
            return self.launch_dp_ep_zero_live(graph);
        }

        world.note_dp_ep_upcast_prefill();
        self.submission = cohort_seq;
        self.spec_ready_at = None;
        if lane.per_request.prefill_started.is_none() {
            lane.per_request.prefill_started = Some(Instant::now());
        }
        let mut raw_prearmed = upcast_engram::take_lane_prearmed_for_upcast(lane);
        if self.engram_full() && self.engram_consumes(graph) {
            let expected_cp_shard = self.engram_rows_for(graph).ok().and_then(|engram_tokens| {
                self.expected_cp_engram_shard(
                    graph,
                    engram_tokens,
                    span.prompt_end
                        .saturating_sub(span.prompt_start)
                        .min(engram_tokens),
                )
            });
            let matches_existing = matches!(
                raw_prearmed.as_ref(),
                Some(PrearmedEngram::Gathered { pending, .. })
                    if pending.matches_window(
                        span.prompt_start,
                        span.prompt_end,
                        crate::engram_delivery::engram_window_fingerprint(
                            &lane.ids,
                            span.prompt_start,
                            span.prompt_end,
                        ),
                    ) && pending.matches_cp_shard(expected_cp_shard)
            );
            if !matches_existing {
                raw_prearmed = None;
                let _ = self.prefetch_prefill_lookahead(
                    &lane.ids,
                    graph,
                    cohort_seq,
                    span.prompt_start,
                    span.prompt_end,
                    false,
                    &mut raw_prearmed,
                );
            }
        }
        self.prefill_launches = self.prefill_launches.saturating_add(1);

        let (enqueued_any, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "dp-ep wide cp owner staging");
        let mut staged_owner = match upload_res {
            Ok(owner_guard) => owner_guard,
            Err((mut owner_guard, error)) => {
                self.settle_abandoned_prefill_upload(&mut owner_guard, enqueued_any);
                return Err(error);
            }
        };
        let use_lane_attn = lane_prefill_selected(self.lane_attn_available, true, graph);
        let exec = match self.ensure_built(graph, use_lane_attn, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                return Err(error);
            }
        };
        let cp_spec = UpcastRungSpec {
            is_mtp: span.is_mtp,
            prompt_start: span.prompt_start,
            prompt_end: span.prompt_end,
            sample: false,
            lane_seq: span.lane_seq,
            execution_rows: span.execution_rows,
            next_rung: owner_next_rung,
        };
        let wall_us = upcast_engram::launch_and_drain_upcast_rung(
            self,
            lane,
            &cp_spec,
            graph,
            exec,
            cohort_seq,
            rung_report.frame,
            tokens,
            raw_prearmed,
            &mut staged_owner,
            enqueued_any,
        )?;
        drop(staged_owner);
        self.note_gap_prefill(lane.slot, wall_us);
        if self.s.session.is_some() && !self.deterministic {
            self.prefill_rung_costs.observe(tokens, wall_us);
        }
        let completion_frames = self.completion_frame_count();
        world.cp_relay.record_committed_group_at_step(
            self.rank,
            lane.lane_uid,
            lane.resume.generation,
            span.prompt_end,
            plan.cp_group_size,
            world_step,
        );
        if let Some((sub_rows, rem_rows, prepared)) = prepared_remainder {
            let (rem_frame, rem_report) = Self::into_coexec_subchunk_remainder(prepared);
            commit_coexec_subchunk_remainder(
                lane,
                span.is_mtp,
                rung_report,
                rem_report,
                rem_frame,
                sub_rows,
                rem_rows,
                cohort_seq.saturating_add(1),
                completion_frames,
            );
        } else {
            advance_wide_cp_owner_reports(
                lane,
                graph,
                &span,
                cohort_seq,
                rung_report.frame,
                completion_frames,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dp_ep_run_wide_cp_helper(
        &mut self,
        world: &RankWorld,
        dual_epoch: Option<&mut dual_mode_step::DualModeEpochState>,
        plan: &CpWavePlan,
        world_step: u64,
        owner: usize,
        lives: &[Live],
        helpers: &mut WideCpHelperPool,
        refused_upcast: &mut BTreeSet<String>,
    ) -> Result<()> {
        let graph = plan.graph.as_str();
        let timeout = world.cp_relay.timeout();
        let publish = world
            .cp_relay
            .wait_owner_chunk(world_step, owner, timeout)?;
        let chunk = match publish {
            CpOwnerPublish::Chunk(chunk) => chunk,
            CpOwnerPublish::FallbackZeroLive => {
                helpers.release_all(self, world);
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    owner,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                refused_upcast.insert(graph.to_string());
                return self.launch_dp_ep_zero_live(graph);
            }
            CpOwnerPublish::TransientFallbackZeroLive => {
                // Keep intact mirrors on unaffected sibling helpers (e.g. Rank 1
                // after Rank 3 pruned in CP4 or owner seal failed on a CP2->CP4
                // upjump, so the next wave stays in CP2 with zero recompute) and
                // never poison `refused_upcast`.
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    owner,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                return self.launch_dp_ep_zero_live(graph);
            }
        };
        let is_warm_hydrated = chunk.warm_hydration.is_some();
        let key = CpHelperLeaseKey {
            owner_rank: owner,
            lane_uid: chunk.lane_uid,
        };
        let pending = match helpers.prepare_for_chunk(self, world, dual_epoch, lives, key, &chunk) {
            Ok(p) => p,
            Err(error) => {
                if self.context_dead || self.abandoned_launch {
                    // Async warm-CP BAR1/D2D DMA on `self.stream` could not be
                    // drained: abort the world instead of voting `ready = false`
                    // so the owner never releases `src_tx_snap_row` into a live
                    // next wave while BAR1 P2P reads may still be in flight.
                    world.abort_in_wave(
                        self.rank,
                        self.generation,
                        format!("wide CP helper async DMA drain failed: {error:#}"),
                    );
                    return Err(error);
                }
                serve_err!(
                    "[  warn  ] DP-EP wide CP helper rank {}.  {graph} prepare failed ({error:#}); \
                     voting zero-live fallback",
                    self.rank
                );
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    owner,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                if !is_warm_hydrated {
                    refused_upcast.insert(graph.to_string());
                }
                return self.launch_dp_ep_zero_live(graph);
            }
        };

        #[cfg(test)]
        if self.scripted.is_some() && !self.built.contains_key(graph) {
            let committed = world.cp_relay.vote_group_ready(
                world_step,
                owner,
                plan.cp_group_size,
                self.rank,
                true,
                timeout,
            )?;
            if !committed {
                helpers.rollback_pending(self, pending);
                if !is_warm_hydrated {
                    refused_upcast.insert(graph.to_string());
                }
                return self.launch_dp_ep_zero_live(graph);
            }
            if self.is_dp_ep_world() {
                self.launch(0, graph)?;
            }
            crate::serve::sim4::sleep_prefill();
            crate::serve::sim4::note_prefill(pending.slot, graph);
            let page_tokens = self.page_tokens.max(1);
            helpers.commit_pending(
                pending,
                chunk.prompt_start,
                chunk.prompt_end,
                page_tokens,
                world_step,
                None,
            )?;
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            self.note_plan_progress();
            return Ok(());
        }

        let helper_seq = self
            .submission
            .saturating_add(1)
            .max(chunk.cohort_seq)
            .max(1);
        let tokens = chunk.prompt_end.saturating_sub(chunk.prompt_start);
        let helper_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: pending.slot,
            state_slot: pending.state_slot,
            generation: pending.generation,
            consumed: chunk.prompt_start as i64,
            tokens: &chunk.ids[chunk.prompt_start..chunk.prompt_end],
            pages: &pending.staging_pages,
            sample: false,
            sampling: &chunk.sampling,
            budget: chunk.budget,
            eos_count: chunk.eos_count,
        };
        let (frame, rung_report) = match self.stage_single_prefill_into_upload(
            graph,
            &helper_ref,
            &chunk.ids,
            helper_seq,
            chunk.execution_rows,
            true,
        ) {
            Ok(staged) => staged,
            Err(error) => {
                serve_err!(
                    "[  warn  ] DP-EP wide CP helper rank {}.  {graph} staging failed ({error:#}); \
                     voting zero-live fallback",
                    self.rank
                );
                helpers.rollback_pending(self, pending);
                let _ = world.cp_relay.vote_group_ready(
                    world_step,
                    owner,
                    plan.cp_group_size,
                    self.rank,
                    false,
                    timeout,
                )?;
                if !is_warm_hydrated {
                    refused_upcast.insert(graph.to_string());
                }
                return self.launch_dp_ep_zero_live(graph);
            }
        };

        let engram_tokens = if self.engram_full() && self.engram_consumes(graph) {
            match self.engram_rows_for(graph) {
                Ok(rows) => rows,
                Err(error) => {
                    serve_err!(
                        "[  warn  ] DP-EP wide CP helper rank {}.  {graph} Engram rows check \
                         failed ({error:#}); voting zero-live fallback",
                        self.rank
                    );
                    helpers.rollback_pending(self, pending);
                    let _ = world.cp_relay.vote_group_ready(
                        world_step,
                        owner,
                        plan.cp_group_size,
                        self.rank,
                        false,
                        timeout,
                    )?;
                    if !is_warm_hydrated {
                        refused_upcast.insert(graph.to_string());
                    }
                    return self.launch_dp_ep_zero_live(graph);
                }
            }
        } else {
            0
        };
        let engram_live = if engram_tokens > 0 {
            tokens.min(engram_tokens)
        } else {
            0
        };

        let group_ready = world.cp_relay.vote_group_ready(
            world_step,
            owner,
            plan.cp_group_size,
            self.rank,
            true,
            timeout,
        )?;
        if !group_ready {
            drop(frame);
            helpers.rollback_pending(self, pending);
            if !is_warm_hydrated {
                refused_upcast.insert(graph.to_string());
            }
            return self.launch_dp_ep_zero_live(graph);
        }

        self.submission = helper_seq;
        self.spec_ready_at = None;
        let expected_cp_shard = self.expected_cp_engram_shard(graph, engram_tokens, engram_live);
        let mut carried_prearmed = helpers.take_prearmed(key);
        let mut helper_pending = upcast_engram::take_upcast_prearmed_pending(
            &mut carried_prearmed,
            engram_tokens > 0,
            &chunk.ids,
            chunk.prompt_start,
            chunk.prompt_end,
            engram_tokens,
            expected_cp_shard,
        );
        drop(carried_prearmed);
        if helper_pending.is_none() && engram_tokens > 0 {
            let mut fresh_prearmed = None;
            let _ = self.prefetch_prefill_lookahead(
                &chunk.ids,
                graph,
                helper_seq,
                chunk.prompt_start,
                chunk.prompt_end,
                false,
                &mut fresh_prearmed,
            );
            helper_pending = upcast_engram::take_upcast_prearmed_pending(
                &mut fresh_prearmed,
                true,
                &chunk.ids,
                chunk.prompt_start,
                chunk.prompt_end,
                engram_tokens,
                expected_cp_shard,
            );
            drop(fresh_prearmed);
        }

        let (enqueued_any, upload_res) = {
            #[cfg(test)]
            let skip_empty_cpu_upload =
                self.s.session.is_none() && frame.as_ref().is_none_or(|f| f.writes.is_empty());
            #[cfg(not(test))]
            let skip_empty_cpu_upload = false;
            if skip_empty_cpu_upload {
                (
                    false,
                    Ok(crate::serve::mtp::wave_upload::PageableUploadOwner::empty()),
                )
            } else {
                self.enqueue_staged_prefill_or_direct(
                    frame.as_ref(),
                    "dp-ep wide cp helper staging",
                )
            }
        };
        let mut staged_owner = match upload_res {
            Ok(owner_guard) => owner_guard,
            Err((mut owner_guard, error)) => {
                drop(helper_pending);
                self.settle_abandoned_prefill_upload(&mut owner_guard, enqueued_any);
                helpers.rollback_pending(self, pending);
                return Err(error);
            }
        };
        let use_lane_attn = lane_prefill_selected(self.lane_attn_available, true, graph);
        let exec = match self.ensure_built(graph, use_lane_attn, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                drop(helper_pending);
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                helpers.rollback_pending(self, pending);
                return Err(error);
            }
        };

        // Overlap Chunk `k + 1`'s helper Zig-Zag Engram host gather: when
        // Chunk `k` already holds a deferred `PendingPrefetch`, arm `k + 1`
        // BEFORE `launch_with_engram_packed_prearmed` enters peer-copy
        // `LaunchGate::launch` (#1236); otherwise arm after launch while the
        // GPU executes Chunk `k`.
        let arm_helper_next =
            |serving: &mut Serving, next_prearmed: &mut Option<PrearmedEngram>| {
                if let Some((ref next_graph, next_end)) = chunk.next_cp_lookahead {
                    if !refused_upcast.contains(next_graph)
                        && next_end > chunk.prompt_end
                        && next_end <= chunk.ids.len()
                    {
                        let _ = serving.prefetch_prefill_lookahead(
                            &chunk.ids,
                            next_graph,
                            helper_seq.saturating_add(1),
                            chunk.prompt_end,
                            next_end,
                            false,
                            next_prearmed,
                        );
                    }
                }
            };
        let mut next_prearmed: Option<PrearmedEngram> = None;
        let prelaunched_lookahead = if helper_pending.is_some() && engram_tokens > 0 {
            arm_helper_next(self, &mut next_prearmed);
            next_prearmed.is_some()
        } else {
            false
        };
        let launch_res = match helper_pending {
            Some(p) => {
                self.launch_with_engram_packed_prearmed(exec, graph, helper_seq, engram_tokens, p)
            }
            None => self.launch_with_engram(exec, graph, helper_seq, engram_tokens, engram_live),
        };
        let ticket = match launch_res {
            Ok(ticket) => ticket,
            Err(error) => {
                drop(next_prearmed);
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                helpers.rollback_pending(self, pending);
                return Err(error);
            }
        };
        if !prelaunched_lookahead && ticket.is_some() && engram_tokens > 0 {
            arm_helper_next(self, &mut next_prearmed);
        }
        let sync_res = self.sync_stream_watched(
            "dp-ep wide cp helper drain",
            super::super::stall::RoundShape::prefill(Some((rung_report.frame, pending.slot))),
        );
        let final_res = if ticket.is_some() {
            self.finish_engram_after(sync_res)
        } else {
            sync_res
        };
        drop(ticket);
        if let Err(error) = final_res {
            drop(next_prearmed);
            self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
            helpers.rollback_pending(self, pending);
            return Err(error);
        }
        staged_owner.mark_drained();
        self.prefill_upload_synced();
        let page_tokens = self.page_tokens.max(1);
        helpers.commit_pending(
            pending,
            chunk.prompt_start,
            chunk.prompt_end,
            page_tokens,
            world_step,
            next_prearmed,
        )?;
        self.prefill_launches = self.prefill_launches.saturating_add(1);
        self.note_plan_progress();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::rank_group::cp_prefill::CpPrefillTopology;
    use crate::rank_group::DpEpStepKind;
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
    use crate::serve::NetConn;

    #[test]
    fn warm_helper_mirrors_cover_reserve_before_reprobing() {
        for (mirrors, cold) in [(73, 0), (72, 0), (70, 2)] {
            assert_eq!(
                warm_helper_offer(64, 8, mirrors, cold, |_| panic!("redundant warm probe")),
                64
            );
        }
        assert_eq!(
            warm_helper_offer(64, 8, 70, 1, |target| {
                assert_eq!(target, 2);
                1
            }),
            63
        );
    }

    fn cp_world() -> Arc<RankWorld> {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("4-rank world");
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp_ep contract")
        .with_cp_prefill(Some(
            ember_core::CpPrefillContract::new(16_384, &[2, 4], true).expect("cp contract"),
        ))
        .expect("with cp");
        world.install_parallelism(contract).expect("install");
        world
    }

    fn seed_wide_cp_graphs(serving: &mut Serving) {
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

    fn make_cold_32k_lane(conn: std::net::TcpStream, uid: u64, slot: i64) -> Live {
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = Arc::new((0u32..32_768).collect());
        let mut st = pending_prefill_ladder(0, 32_768);
        let mk_rep = |graph: &str, start: usize, end: usize, sample: bool, seq: i64| {
            crate::contract_stage::Report {
                graph: graph.to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample,
                pending_input: false,
                prompt_start: start,
                prompt_end: end,
                frame: (seq as usize) % 16,
                sequence: seq,
                boundary: None,
            }
        };
        st.reports = vec![
            mk_rep("prefill4096", 0, 4096, false, 1),
            mk_rep("prefill4096", 4096, 8192, false, 2),
            mk_rep("prefill4096", 8192, 12288, false, 3),
            mk_rep("prefill4096", 12288, 16384, false, 4),
            mk_rep("prefill4096", 16384, 20480, false, 5),
            mk_rep("prefill4096", 20480, 24576, false, 6),
            mk_rep("prefill4096", 24576, 28672, false, 7),
            mk_rep("terminal_prefill4096", 28672, 32768, true, 8),
        ];
        st.next = 0;
        lane.prefill = Some(Box::new(st));
        lane
    }

    fn make_hooks(
        world: &Arc<RankWorld>,
        rank: usize,
    ) -> (
        crate::serve::sim4::Hooks,
        Arc<Mutex<Vec<(u64, u64, String)>>>,
    ) {
        let launches = Arc::new(Mutex::new(Vec::new()));
        let hooks = crate::serve::sim4::Hooks {
            world: Arc::clone(world),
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
        (hooks, launches)
    }

    #[test]
    fn resolve_wide_cp_owner_span_coalesces_exact_fit_and_never_crosses_snapshot_or_terminal() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        seed_wide_cp_graphs(&mut serving);
        let idx = serving.dp_ep_graph_index();
        let (_peer, conn) = pair();
        let mut lane = make_cold_32k_lane(conn, 100, 0);

        let span16 = resolve_wide_cp_owner_span(&lane, "cp4_prefill16384", &idx)
            .expect("4 x 4096 coalesces to cp4_prefill16384");
        assert_eq!(
            (
                span16.prompt_start,
                span16.prompt_end,
                span16.consumed_reports
            ),
            (0, 16384, 4)
        );
        let span8 = resolve_wide_cp_owner_span(&lane, "cp2_prefill8192", &idx)
            .expect("2 x 4096 coalesces to cp2_prefill8192");
        assert_eq!(
            (span8.prompt_start, span8.prompt_end, span8.consumed_reports),
            (0, 8192, 2)
        );

        // Insert a dual-checkpoint `snapshot1` at boundary 4096: cp2_prefill8192 MUST fail closed,
        // while cp2_prefill4096 stays eligible without crossing snapshot1!
        lane.prefill.as_mut().unwrap().reports.insert(
            1,
            crate::contract_stage::Report {
                graph: "snapshot1".to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 2,
                boundary: Some(4096),
            },
        );
        assert!(resolve_wide_cp_owner_span(&lane, "cp2_prefill8192", &idx).is_none());
        let span4 = resolve_wide_cp_owner_span(&lane, "cp2_prefill4096", &idx)
            .expect("1 x 4096 before snapshot1 stays eligible");
        assert_eq!(
            (span4.prompt_start, span4.prompt_end, span4.consumed_reports),
            (0, 4096, 1)
        );
    }

    #[test]
    fn coexec_cp2_pair_splits_only_after_both_ranks_vote_and_joins_decode_gate() {
        use crate::contract_stage::kind;
        use crate::serve::tests::transfer_graph;

        const GRAPH: &str = "coexec_cp2_prefill1024";
        let contract = cp_world()
            .parallelism()
            .with_ep_hetero_recv_tokens(4096)
            .unwrap()
            .with_ep_coexec_prefill_max_tokens(4096)
            .unwrap();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        for fail_helper in [false, true] {
            let world =
                RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).unwrap();
            world.install_parallelism(contract).unwrap();
            std::thread::scope(|scope| {
                for rank in 0..4 {
                    let (world, cfg) = (&world, &cfg);
                    scope.spawn(move || {
                        let (hooks, launches) = make_hooks(world, rank);
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut srv = sim_serving(cfg, rank, world);
                            srv.begin_wave(1);
                            srv.contracts.model.graphs = vec![
                                transfer_graph("init1", kind::INIT),
                                transfer_graph("prefill4096", kind::PREFILL),
                                transfer_graph("terminal_prefill4096", kind::TERMINAL_PREFILL),
                                transfer_graph(GRAPH, kind::PREFILL),
                                transfer_graph("coexec_cp2_prefill1024-no-mtp", kind::PREFILL),
                                transfer_graph("decode1", kind::DECODE),
                            ];
                            let (_peer, conn) = pair();
                            let mut lives = if rank == 0 {
                                vec![make_cold_32k_lane(conn, 1000, 0)]
                            } else {
                                Vec::new()
                            };
                            let mut helpers = WideCpHelperPool::default();
                            let mut refused = BTreeSet::new();
                            let mut report = DpEpRankStepReport::default();
                            report.generation = 1;
                            report.continuous = true;
                            report.zero_live_encoder_graph = Some(Arc::from("prefill4096"));
                            report.zero_live_full_main_graph = Some(Arc::from("decode1"));
                            let mut seen = HashMap::new();
                            srv.kv_pool = Some(ember_core::PagePool::new(256));
                            if rank >= 2 {
                                report.decode_lanes = 1;
                                report.decode_graph = Some("decode1".into());
                            } else if rank == 0 {
                                let _ = srv.dp_ep_prefill_offers(
                                    &lives,
                                    &BTreeSet::new(),
                                    &refused,
                                    true,
                                    contract.ep_hetero_recv_tokens,
                                    &mut seen,
                                    1,
                                    &mut report,
                                );
                                assert!(report.prefill_candidates.iter().any(|c| {
                                    c.graph == "prefill4096" && c.native && !c.complete
                                }));
                            }
                            srv.prepare_wide_cp_prefill_report(
                                world,
                                None,
                                &lives,
                                &refused,
                                &BTreeSet::new(),
                                &helpers,
                                &seen,
                                1,
                                0,
                                &mut report,
                            );
                            assert!(report.cp_prefill_enabled && !report.cp_helper_blocked);
                            let coexec = report.coexec_cp2.as_deref().expect("coexec_cp2 report");
                            assert_eq!(coexec.graphs, [GRAPH, "coexec_cp2_prefill1024-no-mtp"]);
                            assert!(report.cp2_prefill_candidates.is_empty());
                            if rank == 0 {
                                let [c] = coexec.candidates.as_slice() else {
                                    panic!("one exact mixed CP2 offer expected");
                                };
                                assert_eq!(
                                    (c.graph.as_str(), c.capacity, c.tokens),
                                    (GRAPH, 1024, 1024)
                                );
                                assert!(c.complete);
                                assert_eq!(coexec.warm_needed_pages, [0]);
                            } else {
                                assert!(coexec.candidates.is_empty());
                            }
                            let (decision, _) = world.dp_ep_agree_step(rank, report).unwrap();
                            assert_eq!(decision.kind, DpEpStepKind::HeteroMain);
                            assert_eq!(decision.local_live_tokens, [512, 512, 1, 1]);
                            let plan = decision.cp_prefill.as_deref().expect("mixed pair");
                            assert_eq!(plan.graph, GRAPH);
                            assert_eq!(plan.per_rank_owner, [Some(0), Some(0), None, None]);
                            srv.launch_fingerprint = Some(decision.fingerprint);
                            srv.launch_gate_graph = Some(decision.graph.clone());
                            if rank >= 2 {
                                let action = &decision.per_rank_actions[rank];
                                assert_eq!(
                                    action,
                                    &crate::rank_group::DpEpRankAction::Decode("decode1".into())
                                );
                                srv.launch(0, action.graph()).unwrap();
                                return;
                            }
                            if rank == 1 && fail_helper {
                                // Headroom disappears between election and staging.
                                srv.kv_pool = Some(ember_core::PagePool::new(7));
                            }
                            srv.dp_ep_run_wide_cp_step(
                                world,
                                None,
                                plan,
                                decision.world_step,
                                &mut lives,
                                &mut helpers,
                                &mut refused,
                                &mut BTreeSet::new(),
                                PrefillSelectContext::continuous_with(&seen, 1),
                            )
                            .unwrap();
                            assert_eq!(launches.lock().unwrap()[0].2, decision.graph);
                            assert_eq!(refused.contains(GRAPH), fail_helper);
                            if rank == 0 {
                                let st = lives[0].prefill.as_ref().unwrap();
                                let next = &st.reports[st.next];
                                assert_eq!(next.graph, "prefill4096");
                                assert_eq!(next.prompt_start, if fail_helper { 0 } else { 1024 });
                                assert_eq!(next.prompt_end, 4096);
                                assert_eq!(st.next, usize::from(!fail_helper));
                                assert!(st
                                    .reports
                                    .windows(2)
                                    .all(|w| w[0].sequence < w[1].sequence));
                            } else {
                                assert_eq!(
                                    helpers.active_lease_pages(),
                                    if fail_helper { 0 } else { 8 }
                                );
                            }
                            helpers.release_all(&mut srv, world);
                            let pool = srv.kv_pool.as_ref().unwrap();
                            assert_eq!(pool.free_pages(), pool.capacity());
                            if fail_helper {
                                let mut report = DpEpRankStepReport::default();
                                srv.prepare_wide_cp_prefill_report(
                                    world,
                                    None,
                                    &lives,
                                    &refused,
                                    &BTreeSet::new(),
                                    &helpers,
                                    &seen,
                                    2,
                                    1,
                                    &mut report,
                                );
                                let coexec =
                                    report.coexec_cp2.as_deref().expect("coexec_cp2 report");
                                assert_eq!(coexec.graphs, ["coexec_cp2_prefill1024-no-mtp"]);
                                assert!(coexec.candidates.is_empty());
                                assert!(coexec.warm_needed_pages.is_empty());
                            }
                        });
                        assert_eq!(launches.lock().unwrap().len(), 1);
                    });
                }
            });
        }
    }

    #[test]
    fn four_rank_live_wide_cp4_then_cp2_downshift_executes_lockstep_and_reclaims_all_kv_pages() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };

        // 3 lockstep Wide CP waves across 4 ranks:
        // - Step 1 (C=1 on Rank 0): CP4-EP4 `cp4_prefill16384` [0..16384) -> all 4 ranks mirror 16k.
        // - Step 2 (C=2: Rank 2 joins cold 32k!): seamless CP4 -> CP2 downshift!
        //   Pair {0,1} continues Rank 0 [16384..24576) on `cp2_prefill8192` (0 recompute!),
        //   while Pair {2,3} starts Rank 2 [0..8192) on `cp2_prefill8192` (Rank 3 releases old Rank 0 lease!).
        // - Step 3 (Rank 2 drops out / finishes): Rank 0 is at 24576 with mirror mask 0b0011:
        //   CP4 MUST fail closed (Ranks 2 & 3 dropped Rank 0's KV), so Pair {0,1} finishes
        //   [24576..28672) on `cp2_prefill4096` while Pair {2,3} runs zero-live!
        // - Cleanup: release_all returns 100% of helper KV pages to pool (`free_pages == capacity`).
        let outcomes: Vec<(Vec<String>, usize, usize, Option<(usize, usize)>)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..4usize {
                    let world_r = Arc::clone(&world);
                    let cfg_r = cfg.clone();
                    handles.push(scope.spawn(move || {
                        let (hooks, launches) = make_hooks(&world_r, rank);
                        let mut final_free = 0usize;
                        let mut pool_cap = 0usize;
                        let mut owner_next_span = None;
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut serving = sim_serving(&cfg_r, rank, &world_r);
                            serving.begin_wave(1);
                            seed_wide_cp_graphs(&mut serving);
                            let pool = ember_core::PagePool::new(512);
                            pool_cap = pool.capacity();
                            serving.kv_pool = Some(pool.clone());
                            let mut helpers = WideCpHelperPool::default();
                            let mut refused = BTreeSet::new();
                            let mut lives: Vec<Live> = Vec::new();
                            let mut first_seen: HashMap<u64, u64> = HashMap::new();
                            let mut _peers = Vec::new();
                            if rank == 0 {
                                let (peer, conn) = pair();
                                _peers.push(peer);
                                lives.push(make_cold_32k_lane(conn, 1000, 0));
                                first_seen.insert(1000, 0);
                            }

                            for step in 1..=3u64 {
                                if step == 2 && rank == 2 {
                                    // Prompt B arrives cold on Rank 2!
                                    let (peer, conn) = pair();
                                    _peers.push(peer);
                                    lives.push(make_cold_32k_lane(conn, 2000, 0));
                                    first_seen.insert(2000, 1);
                                }
                                if step == 3 && rank == 2 {
                                    // Prompt B completes/leaves Rank 2 -> Rank 0 alone again.
                                    lives.clear();
                                }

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
                                    None,
                                    &lives,
                                    &refused,
                                    &BTreeSet::new(),
                                    &helpers,
                                    &first_seen,
                                    step,
                                    step.saturating_sub(1),
                                    &mut report,
                                );

                                let (decision, _) = world_r
                                    .dp_ep_agree_step(rank, report)
                                    .expect("agree CP step");
                                let cp_plan = decision
                                    .cp_prefill
                                    .as_deref()
                                    .expect("expected Wide CP plan");
                                match step {
                                    1 => {
                                        assert_eq!(
                                            cp_plan.topology,
                                            CpPrefillTopology::Cp4AllRanks
                                        );
                                        assert_eq!(cp_plan.graph, "cp4_prefill16384");
                                    }
                                    2 => {
                                        assert_eq!(
                                            cp_plan.topology,
                                            CpPrefillTopology::Dp2Cp2Pairs
                                        );
                                        assert_eq!(cp_plan.graph, "cp2_prefill8192");
                                        assert_eq!(cp_plan.active_prompt_groups(), 2);
                                    }
                                    3 => {
                                        // CP4 MUST NOT fire on step 3 because Ranks 2 & 3 dropped Rank 0's KV!
                                        assert_eq!(
                                            cp_plan.topology,
                                            CpPrefillTopology::Dp2Cp2Pairs
                                        );
                                        assert_eq!(cp_plan.graph, "cp2_prefill4096");
                                        assert_eq!(cp_plan.active_prompt_groups(), 1);
                                    }
                                    _ => unreachable!(),
                                }

                                serving.launch_fingerprint = Some(decision.fingerprint);
                                serving.launch_gate_graph = None;
                                let ctx = PrefillSelectContext::continuous_with(&first_seen, step);
                                serving
                                    .dp_ep_run_wide_cp_step(
                                        &world_r,
                                        None,
                                        cp_plan,
                                        decision.world_step,
                                        &mut lives,
                                        &mut helpers,
                                        &mut refused,
                                        &mut BTreeSet::new(),
                                        ctx,
                                    )
                                    .expect("wide CP step succeeds");

                                if step == 1 && rank > 0 {
                                    assert_eq!(helpers.active_lease_pages(), 128);
                                }
                                if step == 2 && rank == 1 {
                                    assert_eq!(helpers.active_lease_pages(), 192);
                                }
                                if step == 2 && rank == 3 {
                                    assert_eq!(helpers.active_lease_pages(), 64);
                                }
                            }

                            if rank == 0 {
                                let st = lives[0].prefill.as_ref().unwrap();
                                assert_eq!(st.next, 7, "all 7 x 4096 non-terminal rungs consumed");
                                let term = &st.reports[st.next];
                                assert_eq!(term.graph, "terminal_prefill4096");
                                owner_next_span = Some((term.prompt_start, term.prompt_end));
                            }
                            helpers.release_all(&mut serving, &world_r);
                            assert_eq!(helpers.active_lease_pages(), 0);
                            final_free = pool.free_pages();
                        });
                        let graphs: Vec<String> = launches
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|r| r.2.clone())
                            .collect();
                        (graphs, final_free, pool_cap, owner_next_span)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("rank thread panicked"))
                    .collect()
            });

        let expected_graphs = vec![
            "cp4_prefill16384".to_string(),
            "cp2_prefill8192".to_string(),
            "cp2_prefill4096".to_string(),
        ];
        for (rank, (graphs, free_after, cap, next_span)) in outcomes.into_iter().enumerate() {
            assert_eq!(
                graphs, expected_graphs,
                "rank {rank} lockstep launch sequence"
            );
            assert_eq!(
                free_after, cap,
                "rank {rank} leaked helper KV pages: free={free_after} != cap={cap}"
            );
            if rank == 0 {
                assert_eq!(next_span, Some((28_672, 32_768)));
            }
        }
        let tel = world.dp_ep_step_telemetry();
        assert_eq!(tel.cp4_prefill_steps, 1);
        assert_eq!(tel.cp2_prefill_steps, 2);
        assert_eq!(tel.cp_prefill_tokens, 16_384 + 16_384 + 4_096);
    }

    #[test]
    fn helper_kv_exhaustion_triggers_lockstep_zero_live_fallback_without_corrupting_owner() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let fp = crate::rank_group::dp_ep_step_fingerprint(
            6,
            1,
            "cp4_prefill16384",
            &[4096, 4096, 4096, 4096],
        );
        let plan = CpWavePlan {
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
                    let (hooks, launches) = make_hooks(&world_r, rank);
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        seed_wide_cp_graphs(&mut serving);
                        // Rank 3 has only 16 KV pages (< 128 needed for 16384 tok): must fail closed
                        // in 2-phase vote so ALL 4 ranks fall back to zero-live and Rank 0's lane
                        // stays at `next == 0` untouched!
                        let cap = if rank == 3 { 16 } else { 512 };
                        let pool = ember_core::PagePool::new(cap);
                        serving.kv_pool = Some(pool.clone());
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut lives = Vec::new();
                        let mut first_seen = HashMap::new();
                        let mut _peer = None;
                        if rank == 0 {
                            let (peer, conn) = pair();
                            _peer = Some(peer);
                            lives.push(make_cold_32k_lane(conn, 1000, 0));
                            first_seen.insert(1000, 0);
                        }
                        serving.launch_fingerprint = Some(fp);
                        serving.launch_gate_graph = None;
                        let ctx = PrefillSelectContext::continuous_with(&first_seen, 1);
                        serving
                            .dp_ep_run_wide_cp_step(
                                &world_r,
                                None,
                                &plan_r,
                                1,
                                &mut lives,
                                &mut helpers,
                                &mut refused,
                                &mut BTreeSet::new(),
                                ctx,
                            )
                            .expect("lockstep zero-live fallback succeeds");
                        assert!(refused.contains("cp4_prefill16384"));
                        assert_eq!(helpers.active_lease_pages(), 0);
                        assert_eq!(pool.free_pages(), cap, "zero KV pages leaked on rollback");
                        if rank == 0 {
                            assert_eq!(
                                lives[0].prefill.as_ref().unwrap().next,
                                0,
                                "owner lane must not advance when helper votes fallback"
                            );
                        }
                    });
                    assert_eq!(launches.lock().unwrap().len(), 1);
                }));
            }
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
    }

    #[test]
    fn release_all_preserves_owner_mirror_bit_for_cp2_continuation() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        seed_wide_cp_graphs(&mut serving);
        let pool = ember_core::PagePool::new(256);
        serving.kv_pool = Some(pool.clone());

        // Rank 0 owns lane 1000 (mirrored across CP2 pair {0, 1}) AND also
        // holds a stale helper lease for Rank 2's lane 2000 (mirrored on {0, 2, 3}).
        world.cp_relay.record_committed_group(0, 1000, 1, 8_192, 2);
        world.cp_relay.record_committed_group(2, 2000, 1, 8_192, 4);
        assert!(world.cp_relay.can_run_cp_chunk(0, 1000, 1, 8_192, 2));
        assert!(world.cp_relay.can_run_cp_chunk(2, 2000, 1, 8_192, 4));

        let mut helpers = WideCpHelperPool::default();
        let helper_key = CpHelperLeaseKey {
            owner_rank: 2,
            lane_uid: 2000,
        };
        let chunk = CpOwnerChunk {
            lane_uid: 2000,
            ids: Arc::new((0u32..8_192).collect()),
            prompt_start: 0,
            prompt_end: 8_192,
            owner_generation: 1,
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 1,
            execution_rows: 1,
            cohort_seq: 1,
            next_cp_lookahead: None,
            warm_hydration: None,
        };
        let pending = helpers
            .prepare_for_chunk(&mut serving, &world, None, &[], helper_key, &chunk)
            .expect("stage helper lease on rank 0");
        helpers
            .commit_pending(pending, 0, 8_192, 128, 1, None)
            .expect("commit helper lease");
        assert_eq!(helpers.active_lease_pages(), 64);

        // Releasing all helper leases on Rank 0 must reclaim all 64 helper pages
        // and clear Rank 0's bit on Rank 2's lane, while PRESERVING Rank 0's own
        // owner mirror bit on lane 1000 so CP2 continuation stays eligible!
        helpers.release_all(&mut serving, &world);
        assert_eq!(helpers.active_lease_pages(), 0);
        assert_eq!(pool.free_pages(), 256);
        assert!(
            !world.cp_relay.can_run_cp_chunk(2, 2000, 1, 8_192, 4),
            "rank 0 helper bit must be cleared on rank 2's lane"
        );
        assert!(
            world.cp_relay.can_run_cp_chunk(0, 1000, 1, 8_192, 2),
            "rank 0 owner mirror bit must stay intact for CP2 continuation"
        );
    }

    #[test]
    fn tight_kv_pool_helper_enables_cp_continuation_by_delta_pages() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 1, &world);
        seed_wide_cp_graphs(&mut serving);
        // Total pool = 160 pages (128 pages held by chunk 0 of 16,384 tokens,
        // leaving 32 free pages — strictly less than cp.max_tokens/128 = 128,
        // yet exact headroom for a 4,096-token CP continuation delta!).
        let pool = ember_core::PagePool::new(160);
        serving.kv_pool = Some(pool.clone());

        let mut helpers = WideCpHelperPool::default();
        let key = CpHelperLeaseKey {
            owner_rank: 0,
            lane_uid: 1000,
        };
        let chunk0 = CpOwnerChunk {
            lane_uid: 1000,
            ids: Arc::new((0u32..32_768).collect()),
            prompt_start: 0,
            prompt_end: 16_384,
            owner_generation: 1,
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 1,
            execution_rows: 1,
            cohort_seq: 1,
            next_cp_lookahead: None,
            warm_hydration: None,
        };
        let pending = helpers
            .prepare_for_chunk(&mut serving, &world, None, &[], key, &chunk0)
            .expect("stage 16k chunk 0");
        helpers
            .commit_pending(pending, 0, 16_384, 128, 1, None)
            .expect("commit 16k chunk 0");
        assert_eq!(pool.free_pages(), 32);

        let mut report = DpEpRankStepReport::default();
        report.generation = 1;
        report.continuous = true;
        serving.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &HashMap::new(),
            2,
            1,
            &mut report,
        );
        assert!(
            report.cp_prefill_enabled && !report.cp_helper_blocked,
            "helper with 32 free delta pages must remain helper-ready for 4096-token CP continuation"
        );

        // Both topologies must elect the fitting continuation rather than
        // agreeing to a 16K launch that will refuse during helper staging.
        for (group, mask) in [
            (4, ember_core::CP_GROUP_BIT_4),
            (2, ember_core::CP_GROUP_BIT_2),
        ] {
            let mut reports = vec![report.clone(); 4];
            for (rank, r) in reports.iter_mut().enumerate() {
                r.cp_group_sizes_mask = mask;
                r.cp_prefill_max_tokens = 16_384;
                if rank != 1 {
                    r.cp_helper_delta_tokens = None;
                }
            }
            let owner = &mut reports[0];
            let candidates = if group == 4 {
                &mut owner.cp4_prefill_candidates
            } else {
                &mut owner.cp2_prefill_candidates
            };
            for tokens in [4096, 16_384] {
                candidates.push(DpEpPrefillCandidate {
                    graph: format!("cp{group}_prefill{tokens}"),
                    capacity: tokens,
                    tokens,
                    native: true,
                    complete: false,
                });
            }
            let decision = crate::rank_group::cp_prefill::try_decide_cp_prefill(
                &reports,
                &[4096, 0, 0, 0],
                1,
                2,
            )
            .expect("smaller continuation fits");
            assert_eq!(decision.graph, format!("cp{group}_prefill4096"));
        }

        // Once pool drops below 32 delta pages, mark helper blocked up front.
        let _extra = pool.lease(1).expect("consume 1 page -> 31 free");
        assert_eq!(pool.free_pages(), 31);
        let mut tight_report = DpEpRankStepReport::default();
        tight_report.generation = 1;
        tight_report.continuous = true;
        serving.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &HashMap::new(),
            3,
            2,
            &mut tight_report,
        );
        assert!(
            tight_report.cp_prefill_enabled && tight_report.cp_helper_blocked,
            "helper with 31 free pages (< 32 min delta) must set cp_helper_blocked up front"
        );
        helpers.release_all(&mut serving, &world);
    }

    #[test]
    fn real_non_scripted_helper_path_executes_init_stage_launch_commit_and_metrics() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let plan = CpWavePlan {
            topology: CpPrefillTopology::Cp4AllRanks,
            graph: "cp4_prefill4096".to_string(),
            cp_group_size: 4,
            capacity: 4_096,
            zigzag: true,
            per_rank_owner: vec![Some(0); 4],
            per_rank_cp_rank: vec![0, 1, 2, 3],
            per_rank_chunk_tokens: vec![4_096; 4],
            per_rank_local_tokens: vec![1_024; 4],
        };
        let fp = crate::rank_group::dp_ep_step_fingerprint(
            6,
            1,
            "cp4_prefill4096",
            &[1_024, 1_024, 1_024, 1_024],
        );

        // Run all 4 ranks with `serving.scripted = None` on helper ranks (1..4)
        // so the real non-scripted helper stage/init_with_prompt/vote/launch/
        // commit path (lines 1274-1522) executes end-to-end on CPU!
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world_r = Arc::clone(&world);
                let cfg_r = cfg.clone();
                let plan_r = plan.clone();
                handles.push(scope.spawn(move || {
                    let (hooks, launches) = make_hooks(&world_r, rank);
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        seed_wide_cp_graphs(&mut serving);
                        let pool = ember_core::PagePool::new(256);
                        serving.kv_pool = Some(pool.clone());
                        if rank > 0 {
                            // Seeding `built` bypasses the test short-circuit so helper
                            // ranks execute the real `execute_rank_local_init_with_prompt` +
                            // staging + vote + `ensure_built` + `launch_with_engram` + drain +
                            // commit + metrics path while using `sim4` LaunchGate hooks.
                            serving.built.insert("cp4_prefill4096".to_string(), 42);
                        }
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut lives = Vec::new();
                        let mut first_seen = HashMap::new();
                        let mut _peer = None;
                        if rank == 0 {
                            let (peer, conn) = pair();
                            _peer = Some(peer);
                            lives.push(make_cold_32k_lane(conn, 7000, 0));
                            first_seen.insert(7000, 0);
                        }
                        serving.launch_fingerprint = Some(fp);
                        serving.launch_gate_graph = None;
                        let ctx = PrefillSelectContext::continuous_with(&first_seen, 1);
                        serving
                            .dp_ep_run_wide_cp_step(
                                &world_r,
                                None,
                                &plan_r,
                                1,
                                &mut lives,
                                &mut helpers,
                                &mut refused,
                                &mut BTreeSet::new(),
                                ctx,
                            )
                            .expect("non-scripted helper CP step succeeds");

                        assert_eq!(
                            serving.prefill_launches, 1,
                            "rank {rank} must increment prefill_launches on real CP step"
                        );
                        if rank > 0 {
                            assert!(
                                serving.submission >= 2,
                                "rank {rank} real helper must advance submission across init1 + cp4_prefill4096"
                            );
                            assert_eq!(helpers.active_lease_pages(), 32);
                            assert_eq!(pool.free_pages(), 256 - 32);
                        }
                        helpers.release_all(&mut serving, &world_r);
                        assert_eq!(pool.free_pages(), 256);
                    });
                    let launched: Vec<String> = launches
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|r| r.2.clone())
                        .collect();
                    assert_eq!(
                        launched,
                        vec!["cp4_prefill4096".to_string()],
                        "rank {rank} must launch cp4_prefill4096 through LaunchGate"
                    );
                }));
            }
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
    }

    fn make_cached_prefix_with_lease(
        slot: i64,
        seq: u64,
        lease: ember_core::PageLease,
        in_use: bool,
    ) -> crate::serve::CachedPrefix {
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let stored_pages = pages.len();
        crate::serve::CachedPrefix {
            key: crate::prefix_cache::PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
                tokens: vec![slot as u32 + 1; stored_pages * 128].into(),
                render: crate::prefix_cache::RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 128,
            }),
            slot,
            page_base: 0,
            pages,
            lease: Some(lease),
            stored_pages,
            page_count: stored_pages,
            snapshot_pages: 0..0,
            in_use,
            shared_readers: u32::from(in_use),
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: None,
        }
    }

    #[test]
    fn warm_prefix_cache_helper_reports_enabled_and_evicts_idle_prefixes_for_wide_cp4() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        // 1. Pinned vs idle warm prefix cache headroom check on a helper rank.
        let mut serving = sim_serving(&cfg, 3, &world);
        seed_wide_cp_graphs(&mut serving);
        let pool = ember_core::PagePool::new(256);
        serving.kv_pool = Some(pool.clone());
        let idle_a = pool.lease(128).expect("idle_a");
        let idle_b = pool.lease(128).expect("idle_b");
        assert_eq!(pool.free_pages(), 0, "warm cache fills 100% of raw VRAM");
        serving
            .cached
            .push_back(make_cached_prefix_with_lease(10, 1, idle_a, false));
        serving
            .cached
            .push_back(make_cached_prefix_with_lease(11, 2, idle_b, false));

        let helpers = WideCpHelperPool::default();
        let mut report = DpEpRankStepReport::default();
        report.generation = 1;
        report.continuous = true;
        serving.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &HashMap::new(),
            1,
            0,
            &mut report,
        );
        assert!(
            report.cp_prefill_enabled && !report.cp_helper_blocked,
            "helper with 0 raw free pages but 256 reclaimable idle prefix pages must stay helper-ready"
        );

        // Pinning both entries must fail closed (`cp_helper_blocked == true`).
        serving.cached[0].in_use = true;
        serving.cached[1].in_use = true;
        let mut pinned_report = DpEpRankStepReport::default();
        pinned_report.generation = 1;
        pinned_report.continuous = true;
        serving.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &HashMap::new(),
            2,
            1,
            &mut pinned_report,
        );
        assert!(
            pinned_report.cp_prefill_enabled && pinned_report.cp_helper_blocked,
            "helper with all cached pages pinned must fail closed (`cp_helper_blocked == true`)"
        );

        // Unpin and verify `alloc_helper_pages` evicts idle prefixes on demand
        // for a full 16,384-token (`128` pages) CP4 chunk without error!
        serving.cached[0].in_use = false;
        serving.cached[1].in_use = false;
        let (lease, pages) = alloc_helper_pages(&mut serving, None, 128)
            .expect("helper must reclaim idle cached prefixes on demand");
        assert_eq!(pages.len(), 128);
        assert_eq!(serving.cached.len(), 1, "only needed idle prefix evicted");
        drop(lease);
        serving.cached.clear();
        assert_eq!(pool.free_pages(), 256, "zero KV pages leaked");
    }

    #[test]
    fn vmm_tiered_helper_counts_and_reclaims_vram_pages_without_counting_host_vmm() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 2, &world);
        seed_wide_cp_graphs(&mut serving);
        let pool = ember_core::PagePool::with_tiers(
            128,
            256,
            ember_core::KvHygiene::default(),
            ember_core::PageAllocPolicy::default(),
        );
        serving.kv_pool = Some(pool.clone());

        // Fill all 128 VRAM pages with 2 cached prefixes (`64` each) and park
        // an extra `64`-page Host-NUMA VMM prefix (`host_vmm_free == 192`).
        let vram_a = pool
            .lease_in_tier(ember_core::PageTier::Vram, 64)
            .expect("vram_a");
        let vram_b = pool
            .lease_in_tier(ember_core::PageTier::Vram, 64)
            .expect("vram_b");
        let host_c = pool
            .lease_in_tier(ember_core::PageTier::HostVmm, 64)
            .expect("host_c");
        assert_eq!(pool.tier_stats().vram_free, 0);
        assert_eq!(pool.tier_stats().host_vmm_free, 192);

        // Host-VMM entry is oldest (seq=1), VRAM entries are newer (seq=2, 3)
        // and initially pinned: Host-VMM free pages must NEVER fool headroom!
        serving
            .cached
            .push_back(make_cached_prefix_with_lease(20, 1, host_c, false));
        serving
            .cached
            .push_back(make_cached_prefix_with_lease(21, 2, vram_a, true));
        serving
            .cached
            .push_back(make_cached_prefix_with_lease(22, 3, vram_b, true));
        assert_eq!(
            helper_vram_headroom_pages(&serving, &pool, 32),
            0,
            "Host-VMM free pages must not count toward CP helper VRAM headroom"
        );

        // Unpin VRAM entries (both `in_use` and `shared_readers`): headroom
        // reports reclaimable VRAM pages, and `alloc_helper_pages` reclaims
        // VRAM pages directly while leaving the older Host-VMM entry intact.
        serving.cached[1].in_use = false;
        serving.cached[1].shared_readers = 0;
        serving.cached[2].in_use = false;
        serving.cached[2].shared_readers = 0;
        assert!(helper_vram_headroom_pages(&serving, &pool, 32) >= 32);
        let (lease, pages) = alloc_helper_pages(&mut serving, None, 64)
            .expect("VMM-tiered helper must reclaim idle VRAM pages past older Host-VMM entries");
        assert_eq!(pages.len(), 64);
        assert_eq!(
            pool.stats().refusals,
            0,
            "warm VRAM reclamation for CP helpers must never probe with doomed leases"
        );
        assert!(
            serving.cached.iter().any(|e| e.slot == 20),
            "older idle Host-VMM prefix (slot 20) must remain intact when reclaiming VRAM"
        );
        assert!(
            pages.iter().all(|&p| p >= 0 && (p as usize) < 128),
            "every leased CP helper page must stay strictly in VRAM tier (< 128)"
        );
        // Requesting more than remaining VRAM headroom fails closed cleanly
        // without probing the pool or moving `pool.stats().refusals`.
        assert!(alloc_helper_pages(&mut serving, None, 128).is_err());
        assert_eq!(pool.stats().refusals, 0);
        drop(lease);
        serving.cached.clear();
        assert_eq!(pool.tier_stats().vram_free, 128);
        assert_eq!(pool.tier_stats().host_vmm_free, 256);
    }

    fn make_cold_chunks_lane(
        conn: std::net::TcpStream,
        uid: u64,
        slot: i64,
        chunks_4k: usize,
    ) -> Live {
        assert!(chunks_4k >= 2);
        let total_tokens = chunks_4k * 4096;
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.ids = Arc::new((0u32..total_tokens as u32).collect());
        let mut st = pending_prefill_ladder(0, total_tokens);
        st.reports = (0..chunks_4k)
            .map(|i| {
                let is_last = i + 1 == chunks_4k;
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
                    prompt_start: i * 4096,
                    prompt_end: (i + 1) * 4096,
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
    fn resolve_wide_cp_owner_span_arms_next_cp_chunk_lookahead_with_stepdown_and_terminal_tail() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        seed_wide_cp_graphs(&mut serving);
        let idx = serving.dp_ep_graph_index();
        let (_peer, conn) = pair();
        // 48k cold prompt = 11 x prefill4096 + 1 x terminal_prefill4096.
        let mut lane = make_cold_chunks_lane(conn, 500, 0, 12);

        // Chunk 0 [0..16384) -> same-size next CP chunk cp4_prefill16384 [16384..32768).
        let s0 = resolve_wide_cp_owner_span(&lane, "cp4_prefill16384", &idx).expect("chunk 0");
        assert_eq!(
            s0.next_cp_lookahead,
            Some(("cp4_prefill16384".to_string(), 32_768))
        );
        let n0 = s0.next_rung.expect("chunk 0 next_rung");
        assert_eq!(
            (n0.graph.as_str(), n0.start, n0.end),
            ("cp4_prefill16384", 16_384, 32_768)
        );

        // Chunk 1 [16384..32768) -> 12k non-terminal left -> step-down to cp4_prefill8192 [32768..40960).
        lane.prefill.as_mut().unwrap().next = 4;
        let s1 = resolve_wide_cp_owner_span(&lane, "cp4_prefill16384", &idx).expect("chunk 1");
        assert_eq!(
            s1.next_cp_lookahead,
            Some(("cp4_prefill8192".to_string(), 40_960))
        );
        let n1 = s1.next_rung.expect("chunk 1 next_rung");
        assert_eq!(
            (n1.graph.as_str(), n1.start, n1.end),
            ("cp4_prefill8192", 32_768, 40_960)
        );

        // Chunk 2 [32768..40960) -> 4k non-terminal left -> step-down to cp4_prefill4096 [40960..45056).
        lane.prefill.as_mut().unwrap().next = 8;
        let s2 = resolve_wide_cp_owner_span(&lane, "cp4_prefill8192", &idx).expect("chunk 2");
        assert_eq!(
            s2.next_cp_lookahead,
            Some(("cp4_prefill4096".to_string(), 45_056))
        );
        let n2 = s2.next_rung.expect("chunk 2 next_rung");
        assert_eq!(
            (n2.graph.as_str(), n2.start, n2.end),
            ("cp4_prefill4096", 40_960, 45_056)
        );

        // Chunk 3 [40960..45056) -> only terminal_prefill4096 left -> next_cp_lookahead is None
        // while owner next_rung prearms terminal_prefill4096 [45056..49152).
        lane.prefill.as_mut().unwrap().next = 10;
        let s3 = resolve_wide_cp_owner_span(&lane, "cp4_prefill4096", &idx).expect("chunk 3");
        assert_eq!(s3.next_cp_lookahead, None);
        let n3 = s3.next_rung.expect("chunk 3 terminal next_rung");
        assert_eq!(
            (n3.graph.as_str(), n3.start, n3.end),
            ("terminal_prefill4096", 45_056, 49_152)
        );
    }

    #[test]
    fn dp2_cp2_survives_interleaved_defer_cp_decode_waves_and_owner_snapshot1() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };

        // 4 ranks:
        // - Rank 0: cold 32k prompt with a mid-ladder `snapshot1` at boundary 8192.
        // - Rank 1: idle CP2 helper for Pair {0, 1}.
        // - Rank 2: parked active dense decode lane (`decode1`) so `defer_cp` fires after 1 CP chunk!
        // - Rank 3: idle.
        // Verify:
        //   Wave 1 (`prefill_streak=0`): `cp2_prefill8192` [0..8192) on {0, 1}.
        //   Wave 2 (`prefill_streak=1`): `defer_cp` elects `Decode` (`decode1`) on Rank 2;
        //     Rank 0 is paused at `snapshot1(boundary=8192)`; Rank 1 MUST retain its [0..8192) mirror!
        //   Local `snapshot1` completes on Rank 0 -> next report is `prefill4096 [8192..12288)`.
        //   Wave 3 (`prefill_streak=0`): `cp2_prefill8192` [8192..16384) CONTINUES on {0, 1}
        //     with zero recompute (`128` pages mirrored on Rank 1)!
        let outcomes: Vec<(Vec<(DpEpStepKind, String)>, usize, usize)> = std::thread::scope(
            |scope| {
                let mut handles = Vec::new();
                for rank in 0..4usize {
                    let world_r = Arc::clone(&world);
                    let cfg_r = cfg.clone();
                    handles.push(scope.spawn(move || {
                        let (hooks, _launches) = make_hooks(&world_r, rank);
                        let mut decisions = Vec::new();
                        let mut final_free = 0usize;
                        let mut pool_cap = 0usize;
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut serving = sim_serving(&cfg_r, rank, &world_r);
                            serving.begin_wave(1);
                            seed_wide_cp_graphs(&mut serving);
                            let pool = ember_core::PagePool::new(512);
                            pool_cap = pool.capacity();
                            serving.kv_pool = Some(pool.clone());
                            let mut helpers = WideCpHelperPool::default();
                            let mut refused = BTreeSet::new();
                            let mut lives: Vec<Live> = Vec::new();
                            let mut first_seen: HashMap<u64, u64> = HashMap::new();
                            let mut _peers = Vec::new();
                            if rank == 0 {
                                let (peer, conn) = pair();
                                _peers.push(peer);
                                let mut lane = make_cold_32k_lane(conn, 9001, 0);
                                // Insert local `snapshot1` right at boundary 8192 (after 2 x 4096).
                                lane.prefill.as_mut().unwrap().reports.insert(
                                    2,
                                    crate::contract_stage::Report {
                                        graph: "snapshot1".to_string(),
                                        bytes: 0,
                                        skipped: Vec::new(),
                                        sample: false,
                                        pending_input: false,
                                        prompt_start: 0,
                                        prompt_end: 0,
                                        frame: 0,
                                        sequence: 3,
                                        boundary: Some(8_192),
                                    },
                                );
                                lives.push(lane);
                                first_seen.insert(9001, 0);
                            }

                            let mut prefill_streak = 0usize;
                            let mut last_world_step = 0u64;
                            for step in 1..=3u64 {
                                if step == 3 && rank == 0 {
                                    // Simulate owner-local `advance_dp_ep_local_rungs` executing `snapshot1`.
                                    let st = lives[0].prefill.as_mut().unwrap();
                                    assert_eq!(st.reports[st.next].graph, "snapshot1");
                                    st.next += 1;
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
                                report.prefill_streak = prefill_streak;
                                if rank == 2 {
                                    report.decode_lanes = 1;
                                    report.decode_tokens = 1;
                                    report.decode_graph = Some("decode1".to_string());
                                }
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
                                    None,
                                    &lives,
                                    &refused,
                                    &BTreeSet::new(),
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
                                decisions.push((decision.kind, decision.graph.clone()));
                                prefill_streak = decision.next_prefill_streak(prefill_streak);

                                if let Some(cp_plan) = decision.cp_prefill.as_deref() {
                                    serving.launch_fingerprint = Some(decision.fingerprint);
                                    serving.launch_gate_graph = None;
                                    let ctx =
                                        PrefillSelectContext::continuous_with(&first_seen, step);
                                    serving
                                        .dp_ep_run_wide_cp_step(
                                            &world_r,
                                            None,
                                            cp_plan,
                                            decision.world_step,
                                            &mut lives,
                                            &mut helpers,
                                            &mut refused,
                                            &mut BTreeSet::new(),
                                            ctx,
                                        )
                                        .expect("CP2 wave succeeds");
                                } else {
                                    // Interleaved `defer_cp` decode wave: preserve helper mirrors!
                                    helpers.reconcile_and_prune(
                                        &mut serving,
                                        &world_r,
                                        &lives,
                                        last_world_step,
                                    );
                                }

                                if rank > 0 {
                                    match step {
                                        1 => assert_eq!(helpers.active_lease_pages(), 64),
                                        2 => assert_eq!(
                                            helpers.active_lease_pages(),
                                            64,
                                            "rank {rank} helper MUST preserve [0..8192) mirror across defer_cp Decode wave!"
                                        ),
                                        3 => assert_eq!(
                                            helpers.active_lease_pages(),
                                            128,
                                            "rank {rank} helper MUST continue [8192..16384) on CP4 after Decode + snapshot1!"
                                        ),
                                        _ => unreachable!(),
                                    }
                                }
                            }
                            helpers.release_all(&mut serving, &world_r);
                            assert_eq!(helpers.active_lease_pages(), 0);
                            final_free = pool.free_pages();
                        });
                        (decisions, final_free, pool_cap)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("rank thread panicked"))
                    .collect()
            },
        );

        let expected = vec![
            (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
            (DpEpStepKind::Decode, "decode1".to_string()),
            (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
        ];
        for (rank, (decisions, free_after, cap)) in outcomes.into_iter().enumerate() {
            assert_eq!(decisions, expected, "rank {rank} wave sequence");
            assert_eq!(free_after, cap, "rank {rank} leaked KV pages");
        }
        let tel = world.dp_ep_step_telemetry();
        assert_eq!(tel.cp4_prefill_steps, 2);
        assert_eq!(tel.cp_prefill_tokens, 16_384);
    }

    #[test]
    fn reconcile_and_prune_reclaims_on_owner_advance_slot_collision_decode_vram_pressure_and_ttl() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut owner_srv = sim_serving(&cfg, 0, &world);
        let mut helper_srv = sim_serving(&cfg, 1, &world);
        seed_wide_cp_graphs(&mut owner_srv);
        seed_wide_cp_graphs(&mut helper_srv);
        let helper_pool = ember_core::PagePool::new(128);
        helper_srv.kv_pool = Some(helper_pool.clone());

        let key = CpHelperLeaseKey {
            owner_rank: 0,
            lane_uid: 4242,
        };
        let ids = Arc::new((0u32..32_768).collect::<Vec<_>>());
        let mk_prearmed = || {
            Some(PrearmedEngram::Gathered {
                graph: "cp2_prefill8192".to_string(),
                sequence: 2,
                pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                    8192, 8192, &ids, 8192, 16384,
                ),
            })
        };
        let seed_mirror =
            |helper_srv: &mut Serving, helpers: &mut WideCpHelperPool, world_step: u64| {
                world
                    .cp_relay
                    .record_committed_group_at_step(0, 4242, 1, 8_192, 2, world_step);
                let chunk = CpOwnerChunk {
                    lane_uid: 4242,
                    ids: Arc::clone(&ids),
                    prompt_start: 0,
                    prompt_end: 8_192,
                    owner_generation: 1,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 32,
                    eos_count: 1,
                    execution_rows: 1,
                    cohort_seq: 1,
                    next_cp_lookahead: Some(("cp2_prefill8192".to_string(), 16_384)),
                    warm_hydration: None,
                };
                let pending = helpers
                    .prepare_for_chunk(helper_srv, &world, None, &[], key, &chunk)
                    .expect("prepare helper");
                helpers
                    .commit_pending(pending, 0, 8_192, 128, world_step, mk_prearmed())
                    .expect("commit helper");
                assert_eq!(helpers.active_lease_pages(), 64);
                assert!(helpers.has_prearmed(key));
            };

        let mut owner_helpers = WideCpHelperPool::default();
        let mut helpers = WideCpHelperPool::default();

        // (a) `clear_prearmed()` drops dormant helper Engram arm while keeping KV mirror intact.
        seed_mirror(&mut helper_srv, &mut helpers, 10);
        helpers.clear_prearmed();
        assert!(!helpers.has_prearmed(key));
        assert_eq!(helpers.active_lease_pages(), 64);
        assert_eq!(helper_pool.free_pages(), 64);

        // (b) Owner advancing non-CP (8192 -> 12288) invalidates mirror -> helper reclaims 100%.
        let (_peer_o, conn_o) = pair();
        let mut owner_lane = make_cold_32k_lane(conn_o, 4242, 0);
        owner_lane.resume.generation = 1;
        owner_lane.prefill.as_mut().unwrap().next = 2; // prompt_start = 8192
        owner_helpers.reconcile_and_prune(&mut owner_srv, &world, &[owner_lane], 11);
        assert!(world.cp_relay.is_rank_mirrored(1, key));
        let (_peer_o2, conn_o2) = pair();
        let mut advanced_lane = make_cold_32k_lane(conn_o2, 4242, 0);
        advanced_lane.resume.generation = 1;
        advanced_lane.prefill.as_mut().unwrap().next = 3; // prompt_start = 12288 != 8192
        owner_helpers.reconcile_and_prune(&mut owner_srv, &world, &[advanced_lane], 12);
        assert!(!world.cp_relay.is_rank_mirrored(1, key));
        helpers.reconcile_and_prune(&mut helper_srv, &world, &[], 12);
        assert_eq!(helpers.active_lease_pages(), 0);
        assert_eq!(helper_pool.free_pages(), 128);

        // (c) Slot collision on helper rank immediately reclaims KV pages + drops prearmed.
        seed_mirror(&mut helper_srv, &mut helpers, 20);
        let (_peer_c, conn_c) = pair();
        let mut colliding_lane = test_live(NetConn::new(conn_c));
        colliding_lane.slot = 0; // helper scratch slot is 0
        helpers.reconcile_and_prune(&mut helper_srv, &world, &[colliding_lane], 21);
        assert_eq!(helpers.active_lease_pages(), 0);
        assert!(!helpers.has_prearmed(key));
        assert_eq!(helper_pool.free_pages(), 128);

        // (d) Decode VRAM pressure (`free < 64` with active decode lane) immediately reclaims.
        seed_mirror(&mut helper_srv, &mut helpers, 30);
        let extra = helper_pool.lease(1).expect("63 free < 64 decode reserve");
        let (_peer_d, conn_d) = pair();
        let mut decode_lane = test_live(NetConn::new(conn_d));
        decode_lane.slot = 7; // non-colliding slot, active decode (prefill == None)
        helpers.reconcile_and_prune(&mut helper_srv, &world, &[decode_lane], 31);
        assert_eq!(helpers.active_lease_pages(), 0);
        assert!(!helpers.has_prearmed(key));
        drop(extra);
        assert_eq!(helper_pool.free_pages(), 128);

        // (d2) A lane waiting on a deferred host-tier restore is not active
        // decode demand: it must not trip `decode_vram_tight` or prune the
        // helper mirror while headroom is below the 64-page decode reserve.
        seed_mirror(&mut helper_srv, &mut helpers, 40);
        let extra_pending = helper_pool
            .lease(1)
            .expect("63 free < 64 active decode reserve");
        let (_peer_p, conn_p) = pair();
        let mut pending_lane = test_live(NetConn::new(conn_p));
        pending_lane.slot = 7;
        pending_lane.resume.prefix_slot = crate::serve::HOST_RETURN_PENDING_SLOT;
        assert!(pending_lane.host_return_pending());
        helpers.reconcile_and_prune(&mut helper_srv, &world, &[pending_lane], 41);
        assert_eq!(
            helpers.active_lease_pages(),
            64,
            "pending host-return lane must not consume the active-decode VRAM reserve"
        );
        assert!(helpers.has_prearmed(key));
        drop(extra_pending);
        helpers.release_all(&mut helper_srv, &world);
        assert_eq!(helpers.active_lease_pages(), 0);
        assert_eq!(helper_pool.free_pages(), 128);

        // (e) Idle TTL: retained at `+CP_HELPER_IDLE_TTL_STEPS`, reclaimed at `+CP_HELPER_IDLE_TTL_STEPS + 1`.
        seed_mirror(&mut helper_srv, &mut helpers, 100);
        helpers.reconcile_and_prune(&mut helper_srv, &world, &[], 100 + CP_HELPER_IDLE_TTL_STEPS);
        assert_eq!(helpers.active_lease_pages(), 64);
        assert!(helpers.has_prearmed(key));
        helpers.reconcile_and_prune(
            &mut helper_srv,
            &world,
            &[],
            100 + CP_HELPER_IDLE_TTL_STEPS + 1,
        );
        assert_eq!(helpers.active_lease_pages(), 0);
        assert!(!helpers.has_prearmed(key));
        assert_eq!(helper_pool.free_pages(), 128);

        // (f) A fresh join can take scratch slot 0 during ingestion itself,
        // before the post-settle retry has a chance to reclaim the mirror.
        helper_srv.begin_wave(1);
        seed_mirror(&mut helper_srv, &mut helpers, 200);
        let (server, _client) = pair();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut queue = crate::admission::Queue::new();
        let mut deferred = std::collections::VecDeque::new();
        let mut lives = Vec::new();
        let mut barriers = Vec::new();
        let mut ingest = |serving: &mut Serving, helpers: &mut WideCpHelperPool| {
            serving.ingest_dp_ep_joins_with_fleet(
                &world,
                &rx,
                &mut queue,
                &mut deferred,
                &mut lives,
                &mut barriers,
                true,
                helpers,
            );
        };
        ingest(&mut helper_srv, &mut helpers);
        assert_eq!(
            helpers.active_lease_pages(),
            64,
            "idle pass keeps the mirror"
        );
        tx.send(crate::serve::Job {
            stream: server.stream,
            request: Some((
                "POST".into(),
                "/v1/chat/completions".into(),
                serde_json::to_vec(&serde_json::json!({
                    "messages": [{"role": "user", "content": "join"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "min_p": 0.0,
                }))
                .unwrap(),
                format!(
                    "{}: {}\r\n",
                    super::super::DP_EP_JOIN_HEADER,
                    helper_srv.generation
                ),
            )),
            wave: None,
            wave_checked: true,
            permit: None,
            enqueued_at: std::time::Instant::now(),
        })
        .unwrap();
        ingest(&mut helper_srv, &mut helpers);
        assert_eq!(lives.len(), 1);
        assert_eq!(lives[0].slot, 0);
        assert_eq!(helpers.active_lease_pages(), 0);
        assert!(!helpers.has_prearmed(key));
        assert!(!world.cp_relay.is_rank_mirrored(1, key));
    }

    #[test]
    fn helper_prearmed_engram_reuses_matching_cp_shard_and_clears_on_rollback() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut helper_srv = sim_serving(&cfg, 1, &world);
        seed_wide_cp_graphs(&mut helper_srv);
        let pool = ember_core::PagePool::new(512);
        helper_srv.kv_pool = Some(pool.clone());

        let ids = Arc::new((0u32..32_768).collect::<Vec<_>>());
        let key = CpHelperLeaseKey {
            owner_rank: 0,
            lane_uid: 7777,
        };
        let cp_ctx = crate::engram_delivery::CpEngramContext {
            rank: 1,
            world_size: 4,
            contract: world.parallelism().cp_prefill.expect("cp contract"),
        };
        let cp4_shard = crate::engram_delivery::CpShardPlan::resolve(
            cp_ctx,
            "cp4_prefill16384",
            16_384,
            16_384,
        );
        let cp2_shard =
            crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp2_prefill8192", 8_192, 8_192);
        assert!(cp4_shard.is_some() && cp2_shard.is_some());
        let prearmed_cp4 = Some(PrearmedEngram::Gathered {
            graph: "cp4_prefill16384".to_string(),
            sequence: 2,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                16_384, 16_384, &ids, 16_384, 32_768,
            )
            .with_cp_shard_for_test(cp4_shard),
        });

        let mut helpers = WideCpHelperPool::default();
        let chunk0 = CpOwnerChunk {
            lane_uid: 7777,
            ids: Arc::clone(&ids),
            prompt_start: 0,
            prompt_end: 16_384,
            owner_generation: 1,
            sampling: ember_core::stage::Sampling::default(),
            budget: 32,
            eos_count: 1,
            execution_rows: 1,
            cohort_seq: 1,
            next_cp_lookahead: Some(("cp4_prefill16384".to_string(), 32_768)),
            warm_hydration: None,
        };
        let p0 = helpers
            .prepare_for_chunk(&mut helper_srv, &world, None, &[], key, &chunk0)
            .expect("chunk0 prepare");
        helpers
            .commit_pending(p0, 0, 16_384, 128, 1, prearmed_cp4)
            .expect("chunk0 commit");
        assert!(helpers.has_prearmed(key));

        // 1. Exact matching CP4 shard reuses the prearmed lookahead without re-gather.
        let mut taken = helpers.take_prearmed(key);
        assert!(!helpers.has_prearmed(key));
        let reused = upcast_engram::take_upcast_prearmed_pending(
            &mut taken, true, &ids, 16_384, 32_768, 16_384, cp4_shard,
        );
        assert!(
            reused.is_some(),
            "matching CP4 shard and window must hit prearmed Engram lookahead"
        );

        // 2. Topology downshift (CP4 prearmed vs CP2 expected shard) fails closed.
        let mut wrong_shard = Some(PrearmedEngram::Gathered {
            graph: "cp4_prefill16384".to_string(),
            sequence: 2,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                16_384, 16_384, &ids, 16_384, 32_768,
            )
            .with_cp_shard_for_test(cp4_shard),
        });
        assert!(
            upcast_engram::take_upcast_prearmed_pending(
                &mut wrong_shard,
                true,
                &ids,
                16_384,
                24_576,
                8_192,
                cp2_shard,
            )
            .is_none(),
            "mismatched CP shard must fail closed"
        );

        // 3. Rollback on continuation chunk returns delta pages and clears stale prearmed
        //    while preserving the committed 128-page prefix lease.
        helpers.slots.get_mut(&key).unwrap().prearmed = Some(PrearmedEngram::Gathered {
            graph: "cp4_prefill16384".to_string(),
            sequence: 2,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                16_384, 16_384, &ids, 16_384, 32_768,
            )
            .with_cp_shard_for_test(cp4_shard),
        });
        let chunk1 = CpOwnerChunk {
            lane_uid: 7777,
            ids: Arc::clone(&ids),
            prompt_start: 16_384,
            prompt_end: 32_768,
            owner_generation: 1,
            sampling: ember_core::stage::Sampling::default(),
            budget: 32,
            eos_count: 1,
            execution_rows: 1,
            cohort_seq: 2,
            next_cp_lookahead: None,
            warm_hydration: None,
        };
        let p1 = helpers
            .prepare_for_chunk(&mut helper_srv, &world, None, &[], key, &chunk1)
            .expect("chunk1 prepare");
        assert_eq!(pool.free_pages(), 512 - 256);
        helpers.rollback_pending(&mut helper_srv, p1);
        assert_eq!(pool.free_pages(), 512 - 128, "delta pages returned cleanly");
        assert_eq!(helpers.active_lease_pages(), 128, "prefix lease preserved");
        assert!(
            !helpers.has_prearmed(key),
            "stale prearm cleared on rollback"
        );

        helpers.release_all(&mut helper_srv, &world);
        assert_eq!(pool.free_pages(), 512);
    }

    #[test]
    fn async_helper_prune_between_offer_and_agree_falls_back_transiently_without_blacklisting_cp_graph(
    ) {
        use std::sync::Barrier;

        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };

        // Synchronize threads so Rank 0 deterministically calls
        // `prepare_wide_cp_prefill_report` BEFORE Rank 3 prunes its mirror on
        // step 2 (`decode_vram_tight`), reproducing the exact cross-rank race
        // between owner offer and helper `reconcile_and_prune` before
        // `dp_ep_agree_step`.
        let step2_owner_offered = Arc::new(Barrier::new(4));
        let step2_helper_pruned = Arc::new(Barrier::new(4));

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world_r = Arc::clone(&world);
                let cfg_r = cfg.clone();
                let offered_b = Arc::clone(&step2_owner_offered);
                let pruned_b = Arc::clone(&step2_helper_pruned);
                handles.push(scope.spawn(move || {
                    let (hooks, _launches) = make_hooks(&world_r, rank);
                    crate::serve::sim4::with_hooks(hooks, || {
                    let mut serving = sim_serving(&cfg_r, rank, &world_r);
                    serving.begin_wave(1);
                    seed_wide_cp_graphs(&mut serving);
                    // 192 pages per rank: enough for CP4 16k chunk 0 (128 pages)
                    // plus 64 free pages, so leasing 1 extra page on Rank 3 with
                    // a transient decode lane triggers `decode_vram_tight` (< 64).
                    let pool = ember_core::PagePool::new(192);
                    serving.kv_pool = Some(pool.clone());

                    let mut lives = Vec::new();
                    let mut _peers = Vec::new();
                    if rank == 0 {
                        let (peer, conn) = pair();
                        _peers.push(peer);
                        lives.push(make_cold_32k_lane(conn, 9001, 0));
                    }
                    let mut helpers = WideCpHelperPool::default();
                    let mut refused = BTreeSet::new();
                    let mut warm_refused = BTreeSet::new();
                    let mut first_seen = HashMap::new();
                    let mut last_world_step = 0u64;
                    let mut graphs_run = Vec::new();

                    // Step 1: CP4 commits [0..16384) across Ranks {0, 1, 2, 3}.
                    // Step 2: Rank 0 offers `cp4_prefill8192` at `prompt_start=16384`
                    //         BEFORE Rank 3 hits `decode_vram_tight` and prunes its
                    //         mirror before entering `dp_ep_agree_step`.
                    //         -> Elected `cp4_prefill8192` MUST fall back via
                    //            `TransientFallbackZeroLive` with `refused` EMPTY on
                    //            all 4 ranks, while preserving Rank 1's intact mirror!
                    // Step 3: Because Rank 1 kept its `[0..16384)` mirror and
                    //         `cp2_prefill8192` / `cp4_prefill16384` were NOT
                    //         blacklisted, `{0, 1}` immediately downshift cleanly to
                    //         `cp2_prefill8192` for `[16384..24576)`!
                    // Step 4: Owner offers past `CP_HELPER_IDLE_TTL_STEPS` ->
                    //         offer-time TTL rejects continuation deterministically
                    //         with zero candidates and empty `refused`.
                    for step in 1u64..=3 {
                        if step != 2 {
                            helpers.reconcile_and_prune(
                                &mut serving,
                                &world_r,
                                &lives,
                                last_world_step,
                            );
                        }
                        let mut report = DpEpRankStepReport::default();
                        report.generation = 1;
                        report.continuous = true;
                        report.kv_capacity_pages = pool.capacity();
                        report.kv_free_pages = pool.free_pages();

                        if step == 2 {
                            if rank == 0 {
                                // Rank 0 prepares its report BEFORE Rank 3 prunes.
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
                                    None,
                                    &lives,
                                    &refused,
                                    &warm_refused,
                                    &helpers,
                                    &first_seen,
                                    step,
                                    last_world_step,
                                    &mut report,
                                );
                                assert!(
                                    report
                                        .cp4_prefill_candidates
                                        .iter()
                                        .any(|c| c.graph == "cp4_prefill8192"),
                                    "Rank 0 must offer cp4_prefill8192 before Rank 3 prunes"
                                );
                            }
                            offered_b.wait();
                            if rank == 3 {
                                // Rank 3 hits transient `decode_vram_tight` and prunes
                                // its mirror, then its decode lane completes before
                                // `dp_ep_agree_step` so Rank 3 enters as idle helper!
                                let pressure = pool.lease(1).expect("63 free < 64 reserve");
                                let (_dp, dc) = pair();
                                let mut dec = test_live(NetConn::new(dc));
                                dec.slot = 7;
                                helpers.reconcile_and_prune(
                                    &mut serving,
                                    &world_r,
                                    &[dec],
                                    last_world_step,
                                );
                                drop(pressure);
                                assert_eq!(
                                    helpers.active_lease_pages(),
                                    0,
                                    "Rank 3 must prune its mirror under decode VRAM pressure"
                                );
                            } else if rank != 0 {
                                helpers.reconcile_and_prune(
                                    &mut serving,
                                    &world_r,
                                    &lives,
                                    last_world_step,
                                );
                            }
                            pruned_b.wait();
                            if rank != 0 {
                                report.kv_free_pages = pool.free_pages();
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
                                    None,
                                    &lives,
                                    &refused,
                                    &warm_refused,
                                    &helpers,
                                    &first_seen,
                                    step,
                                    last_world_step,
                                    &mut report,
                                );
                            }
                        } else {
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
                                None,
                                &lives,
                                &refused,
                                &warm_refused,
                                &helpers,
                                &first_seen,
                                step,
                                last_world_step,
                                &mut report,
                            );
                        }

                        let (decision, _) = world_r
                            .dp_ep_agree_step(rank, report)
                            .expect("agree CP wave");
                        last_world_step = decision.world_step;
                        let cp_plan = decision
                            .cp_prefill
                            .as_deref()
                            .expect("expected Wide CP wave");
                        graphs_run.push(cp_plan.graph.clone());

                        serving.launch_fingerprint = Some(decision.fingerprint);
                        serving.launch_gate_graph = None;
                        let ctx = PrefillSelectContext::continuous_with(&first_seen, step);
                        serving
                            .dp_ep_run_wide_cp_step(
                                &world_r,
                                None,
                                cp_plan,
                                decision.world_step,
                                &mut lives,
                                &mut helpers,
                                &mut refused,
                                &mut warm_refused,
                                ctx,
                            )
                            .expect("run Wide CP step");

                        assert!(
                            refused.is_empty(),
                            "rank {rank} step {step}: transient helper prune must NEVER poison refused_upcast ({refused:?})"
                        );
                        if step == 2 && rank == 1 {
                            assert_eq!(
                                helpers.active_lease_pages(),
                                128,
                                "Rank 1 must keep its intact [0..16384) mirror across TransientFallbackZeroLive"
                            );
                        }
                    }

                    assert_eq!(
                        graphs_run,
                        vec![
                            "cp4_prefill16384".to_string(),
                            "cp4_prefill8192".to_string(),
                            "cp2_prefill8192".to_string(),
                        ]
                    );
                    if rank == 0 {
                        // Step 1 committed 16384, Step 2 ran zero-live fallback,
                        // Step 3 downshifted cleanly to CP2 `[16384..24576)`!
                        let pf = lives[0].prefill.as_ref().unwrap();
                        assert_eq!(pf.reports[pf.next].prompt_start, 24_576);

                        // Offer-time TTL check rejects continuation past
                        // `CP_HELPER_IDLE_TTL_STEPS` deterministically.
                        let mut stale_report = DpEpRankStepReport::default();
                        stale_report.generation = 1;
                        stale_report.continuous = true;
                        serving.prepare_wide_cp_prefill_report(
                            &world_r,
                            None,
                            &lives,
                            &refused,
                            &warm_refused,
                            &helpers,
                            &first_seen,
                            100,
                            last_world_step + CP_HELPER_IDLE_TTL_STEPS + 1,
                            &mut stale_report,
                        );
                        assert!(stale_report.cp2_prefill_candidates.is_empty());
                        assert!(stale_report.cp4_prefill_candidates.is_empty());
                        assert!(refused.is_empty());
                    } else if rank == 1 {
                        assert_eq!(
                            helpers.active_lease_pages(),
                            192,
                            "Rank 1 mirror advanced cleanly 128 -> 192 pages on CP2 downshift"
                        );
                    }
                    helpers.release_all(&mut serving, &world_r);
                    assert_eq!(pool.free_pages(), 192);
                    });
                }));
            }
            for h in handles {
                h.join().expect("rank thread clean");
            }
        });
    }

    #[test]
    fn pending_host_return_lane_does_not_block_cp_helper_headroom() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut srv = sim_serving(&cfg, 1, &world);
        seed_wide_cp_graphs(&mut srv);
        srv.kv_pool = Some(ember_core::PagePool::new(64));

        let (_peer, conn) = pair();
        let mut pending = test_live(NetConn::new(conn));
        pending.slot = 0;
        pending.resume.prefix_slot = crate::serve::HOST_RETURN_PENDING_SLOT;
        assert!(pending.host_return_pending());

        let helpers = WideCpHelperPool::default();
        let mut report = DpEpRankStepReport::default();
        report.generation = 1;
        report.continuous = true;
        srv.prepare_wide_cp_prefill_report(
            &world,
            None,
            &[pending],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &helpers,
            &HashMap::new(),
            1,
            0,
            &mut report,
        );
        assert!(
            report.cp_prefill_enabled && !report.cp_helper_blocked,
            "pending host-return lane must not require a 64-page decode reserve"
        );
    }

    #[test]
    fn decode_coexisting_wide_cp4_and_cp2_protect_decode_reserve_and_disjoint_slots() {
        let world = cp_world();
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };

        // 1. Unit check: helper with active parked decode lane requires
        //    `64 (8k chunk) + 64 (decode reserve) = 128` VRAM pages to enable CP.
        {
            let mut srv = sim_serving(&cfg, 1, &world);
            seed_wide_cp_graphs(&mut srv);
            let pool = ember_core::PagePool::new(128);
            srv.kv_pool = Some(pool.clone());
            let (_p, c) = pair();
            let mut dec = test_live(NetConn::new(c));
            dec.slot = 0;
            let helpers = WideCpHelperPool::default();

            let mut rep_ok = DpEpRankStepReport::default();
            rep_ok.generation = 1;
            rep_ok.continuous = true;
            rep_ok.decode_lanes = 1;
            srv.prepare_wide_cp_prefill_report(
                &world,
                None,
                &[dec],
                &BTreeSet::new(),
                &BTreeSet::new(),
                &helpers,
                &HashMap::new(),
                1,
                0,
                &mut rep_ok,
            );
            assert!(
                rep_ok.cp_prefill_enabled && !rep_ok.cp_helper_blocked,
                "helper with 128 free pages (>= 64 chunk + 64 decode reserve) must be helper-ready"
            );

            let _used = pool.lease(1).expect("127 free < 128 required");
            let (_p2, c2) = pair();
            let mut dec2 = test_live(NetConn::new(c2));
            dec2.slot = 0;
            let mut rep_tight = DpEpRankStepReport::default();
            rep_tight.generation = 1;
            rep_tight.continuous = true;
            rep_tight.decode_lanes = 1;
            srv.prepare_wide_cp_prefill_report(
                &world,
                None,
                &[dec2],
                &BTreeSet::new(),
                &BTreeSet::new(),
                &helpers,
                &HashMap::new(),
                2,
                1,
                &mut rep_tight,
            );
            assert!(
                rep_tight.cp_prefill_enabled && rep_tight.cp_helper_blocked,
                "helper with 127 free pages (< 64 chunk + 64 decode reserve) must set cp_helper_blocked"
            );

            // Candidate-holding rank with active parked decode and 127 free pages MUST
            // ALSO set `cp_helper_blocked = true` (preventing Priority 3 / `enc_live == 0`
            // from drafting it as a helper) while keeping `cp_prefill_enabled = true` so
            // it can still own CP when its helpers are ready.
            let (_p3, c3) = pair();
            let mut dec3 = test_live(NetConn::new(c3));
            dec3.slot = 0;
            let (_p4, c4) = pair();
            let cand_lane = make_cold_32k_lane(c4, 5099, 1);
            let mut rep_cand_tight = DpEpRankStepReport::default();
            rep_cand_tight.generation = 1;
            rep_cand_tight.continuous = true;
            rep_cand_tight.decode_lanes = 1;
            srv.prepare_wide_cp_prefill_report(
                &world,
                None,
                &[dec3, cand_lane],
                &BTreeSet::new(),
                &BTreeSet::new(),
                &helpers,
                &HashMap::new(),
                3,
                2,
                &mut rep_cand_tight,
            );
            assert!(
                rep_cand_tight.cp_prefill_enabled
                    && !rep_cand_tight.cp4_prefill_candidates.is_empty()
                    && rep_cand_tight.cp_helper_blocked,
                "VRAM-tight candidate-holding rank must stay CP-enabled as owner but set cp_helper_blocked"
            );
        }

        // 2. Full 4-rank lockstep: ALL 4 ranks hold live parked decode lanes on slot 0!
        //    - Wave 1 (lone prefill on Rank 0 slot 1): elects ITL-capped `cp4_prefill8192`
        //      (all 4 GPUs active, helpers allocate non-colliding slot 1, parked decode slot 0 untouched).
        //    - Wave 2 (`defer_cp`): yields `decode1` while all 3 helpers retain [0..8192).
        //    - Wave 3 (2nd cold prefill joins Rank 2 slot 1!): seamless `CP4 -> CP2` downshift
        //      to compact `cp2_prefill4096` (2,048 local tok/GPU across all 4 GPUs, -42% ITL!).
        let outcomes: Vec<(Vec<(DpEpStepKind, String)>, usize, usize)> = std::thread::scope(
            |scope| {
                let mut handles = Vec::new();
                for rank in 0..4usize {
                    let world_r = Arc::clone(&world);
                    let cfg_r = cfg.clone();
                    handles.push(scope.spawn(move || {
                        let (hooks, _launches) = make_hooks(&world_r, rank);
                        let mut decisions = Vec::new();
                        let mut final_free = 0usize;
                        let mut pool_cap = 0usize;
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut serving = sim_serving(&cfg_r, rank, &world_r);
                            serving.begin_wave(1);
                            seed_wide_cp_graphs(&mut serving);
                            let pool = ember_core::PagePool::new(512);
                            pool_cap = pool.capacity();
                            serving.kv_pool = Some(pool.clone());
                            let mut helpers = WideCpHelperPool::default();
                            let mut refused = BTreeSet::new();
                            let mut warm_refused = BTreeSet::new();
                            let mut first_seen = HashMap::new();
                            let mut lives = Vec::new();
                            let mut _peers = Vec::new();

                            // Every rank holds a real parked decode lane on slot 0.
                            let (dp, dc) = pair();
                            _peers.push(dp);
                            let mut dec_lane = test_live(NetConn::new(dc));
                            dec_lane.slot = 0;
                            lives.push(dec_lane);

                            if rank == 0 {
                                let (p0, c0) = pair();
                                _peers.push(p0);
                                lives.push(make_cold_32k_lane(c0, 5001, 1));
                                first_seen.insert(5001, 0);
                            }

                            let mut prefill_streak = 0usize;
                            let mut last_world_step = 0u64;
                            for step in 1..=3u64 {
                                if step == 3 && rank == 2 {
                                    let (p2, c2) = pair();
                                    _peers.push(p2);
                                    lives.push(make_cold_32k_lane(c2, 5002, 1));
                                    first_seen.insert(5002, 2);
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
                                    None,
                                    &lives,
                                    &refused,
                                    &warm_refused,
                                    &helpers,
                                    &first_seen,
                                    step,
                                    last_world_step,
                                    &mut report,
                                );
                                assert!(
                                    report.cp_prefill_enabled && !report.cp_helper_blocked,
                                    "rank {rank} step {step} must be CP-enabled and helper-ready alongside parked decode lane"
                                );
                                let (decision, _) = world_r
                                    .dp_ep_agree_step(rank, report)
                                    .expect("agree wave");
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
                                            None,
                                            cp_plan,
                                            decision.world_step,
                                            &mut lives,
                                            &mut helpers,
                                            &mut refused,
                                            &mut warm_refused,
                                            ctx,
                                        )
                                        .expect("decode-coexisting CP step succeeds");
                                    assert!(refused.is_empty());
                                } else {
                                    helpers.reconcile_and_prune(
                                        &mut serving,
                                        &world_r,
                                        &lives,
                                        last_world_step,
                                    );
                                }
                                // Parked decode lane on slot 0 is NEVER touched!
                                assert_eq!(lives[0].slot, 0);
                                assert!(lives[0].prefill.is_none());
                            }
                            if rank == 1 {
                                // 64 pages [0..8192) from CP4 Wave 1 + 32 pages [8192..12288) from CP2 Wave 3!
                                assert_eq!(helpers.active_lease_pages(), 96);
                            } else if rank == 3 {
                                // Released Rank 0's 64-page CP4 mirror and leased Rank 2's 32-page CP2 chunk!
                                assert_eq!(helpers.active_lease_pages(), 32);
                            }
                            helpers.release_all(&mut serving, &world_r);
                            final_free = pool.free_pages();
                        });
                        (decisions, final_free, pool_cap)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("rank thread clean"))
                    .collect()
            },
        );

        let expected = vec![
            (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
            (DpEpStepKind::Decode, "decode1".to_string()),
            (DpEpStepKind::Prefill, "cp2_prefill4096".to_string()),
        ];
        for (rank, (decisions, free_after, cap)) in outcomes.into_iter().enumerate() {
            assert_eq!(
                decisions, expected,
                "rank {rank} decode-coexisting wave sequence"
            );
            assert_eq!(free_after, cap, "rank {rank} leaked KV pages");
        }
    }
}
