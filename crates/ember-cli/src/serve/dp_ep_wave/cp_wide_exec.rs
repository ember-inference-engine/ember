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
        prefill_first_seen: &super::prefill_select::FastU64Map<u64>,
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
mod tests;
