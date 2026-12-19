//! Multi-lane lockstep `narrow-resume*` execution across all `W` ranks in
//! Narrow dual-mode (`TP-Attention + EP-local-MoE`).
//!
//! When an exact full-prompt cache hit (`consumed == prompt_len`, either
//! owner-local or cross-rank parked) arrives on a package declaring
//! `narrow-resume{1,2,4,6,8,12,16,24,32}`, `NarrowJoin` hydrates the cached
//! blocks and snapshot row on all `W` ranks inside its single pipelined
//! `restore*` burst. This step then stages all ready exact-resume lanes into
//! one TP4-sharded `narrow-resume{B}` launch and synchronizes token-1 outcomes
//! via one `exchange_outcomes` barrier — eliminating wide unsharded `resume1`,
//! `snapshot1`, a second owner `restore1`, and serialized
//! `NarrowMirrorSingleLane` waves.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};

use super::{
    dual_mode_lane_id, lane_device_eos_count, lane_remaining_budget, next_prefill_report,
    DualModeEpochState, Live, ResolvedPageCopy, Serving,
};
use crate::dual_mode::live::{DualModeOutcomeReport, NarrowJoinAnnouncement, NarrowResumeLane};
use crate::dual_mode::peer_block_cache::PinnedBlockSource;
use crate::dual_mode::runtime::NarrowStepOutcome;
use crate::dual_mode::PeerPageCopy;
use crate::session_cache::BlockDigest;

/// Intra-wave deduplication state for `Serving::apply_narrow_joins`.
///
/// When multiple cold followers hydrate the same pioneer checkpoint in one
/// `NarrowJoin` wave (before `harvest_mirror_blocks` populates
/// `peer_block_cache`), copying each page and continuation snapshot row once
/// per peer rank instead of once per joining lane avoids `B - 1` duplicate
/// cross-GPU P2P transfers, redundant follower KV page leases, and avoidable
/// transfer-snapshot-row ring flushes.
#[derive(Default)]
pub(super) struct NarrowJoinWaveDedup {
    /// `(src_rank, src_page_id) -> local_phys_page_id` for copies already
    /// enqueued onto FIFO `self.stream` by an earlier assignment in this wave.
    local_src_pages: HashMap<(usize, u32), u32>,
    pending_src_pages: Vec<((usize, u32), u32)>,
    /// `(src_rank, src_page_id) -> digest` already inserted into
    /// `Serving::peer_block_cache` by an earlier mirror assignment in this wave.
    seeded_peer_pages: HashMap<(usize, u32), BlockDigest>,
    pending_peer_pages: Vec<((usize, u32), BlockDigest)>,
    /// All digests newly inserted into `Serving::peer_block_cache` during this
    /// wave so error unwind drops them after draining `self.stream`.
    seeded_digests: Vec<BlockDigest>,
    /// Lane IDs whose follower `LiveMirror` was inserted during this wave.
    inserted_mirrors: Vec<u64>,
    /// `(source_rank, src_snapshot_row) -> peer_tx_snap_row` for read-only
    /// transfer snapshot rows already copied in the current unflushed window.
    tx_snap_rows: HashMap<(usize, usize), usize>,
}

impl NarrowJoinWaveDedup {
    pub(super) fn commit_assignment_copies(&mut self) {
        for (src_key, pid) in self.pending_src_pages.drain(..) {
            self.local_src_pages.entry(src_key).or_insert(pid);
        }
        for (src_key, digest) in self.pending_peer_pages.drain(..) {
            self.seeded_peer_pages.entry(src_key).or_insert(digest);
        }
    }

    pub(super) fn clear_pending_copies(&mut self) {
        self.pending_src_pages.clear();
        self.pending_peer_pages.clear();
    }

    pub(super) fn tx_snap_row(&self, source_rank: usize, src_row: usize) -> Option<usize> {
        self.tx_snap_rows.get(&(source_rank, src_row)).copied()
    }

    pub(super) fn record_tx_snap_row(&mut self, source_rank: usize, src_row: usize, tx_row: usize) {
        self.tx_snap_rows.insert((source_rank, src_row), tx_row);
    }

    pub(super) fn clear_tx_snap_rows(&mut self) {
        self.tx_snap_rows.clear();
    }

    pub(super) fn record_inserted_mirror(&mut self, lane_id: u64) {
        self.inserted_mirrors.push(lane_id);
    }

    pub(super) fn rollback_on_error(self, serving: &mut Serving, epoch: &mut DualModeEpochState) {
        if crate::serve::shutdown::requested() {
            // The caller skips `stream_sync` during shutdown, so keep mirror
            // pins and eagerly seeded leases held until teardown instead of
            // returning destination pages while a queued P2P/D2D copy runs.
            return;
        }
        for lane_id in self.inserted_mirrors {
            if let Some(mirror) = epoch.mirrors.remove(&lane_id) {
                serving.release_pinned_blocks(&mirror.pinned_blocks);
            }
        }
        for digest in self.seeded_digests {
            serving.peer_block_cache.remove_if_unpinned(digest);
        }
    }
}

/// Compact precomputed lookup index over `Serving::snapshot_pages` for one
/// `plan_narrow_join_page_copies` call, avoiding repeated `O(|snapshot_pages|)`
/// linear scans per hydrated block.
enum SnapshotAliasIndex {
    Empty,
    InlineBitset {
        base: u32,
        end: u32,
        words: [u64; 64],
    },
    HeapBitset {
        base: u32,
        end: u32,
        words: Vec<u64>,
    },
    SortedIntervals(Vec<(u32, u32)>),
}

impl SnapshotAliasIndex {
    const INLINE_SPAN: u64 = 4096;
    const HEAP_SPAN: u64 = 65_536;

    fn from_ranges(ranges: &[std::ops::Range<u32>]) -> Self {
        let mut min_start = u32::MAX;
        let mut max_end = 0u32;
        let mut non_empty = 0usize;
        for r in ranges {
            if r.start < r.end {
                min_start = min_start.min(r.start);
                max_end = max_end.max(r.end);
                non_empty += 1;
            }
        }
        if non_empty == 0 {
            return Self::Empty;
        }
        let span = u64::from(max_end) - u64::from(min_start);
        if span <= Self::INLINE_SPAN {
            let mut words = [0u64; 64];
            for r in ranges {
                if r.start < r.end {
                    for p in r.start..r.end {
                        let off = (p - min_start) as usize;
                        words[off >> 6] |= 1u64 << (off & 63);
                    }
                }
            }
            return Self::InlineBitset {
                base: min_start,
                end: max_end,
                words,
            };
        }
        if span <= Self::HEAP_SPAN {
            let word_count = (span as usize).div_ceil(64);
            let mut words = vec![0u64; word_count];
            for r in ranges {
                if r.start < r.end {
                    for p in r.start..r.end {
                        let off = (p - min_start) as usize;
                        words[off >> 6] |= 1u64 << (off & 63);
                    }
                }
            }
            return Self::HeapBitset {
                base: min_start,
                end: max_end,
                words,
            };
        }
        let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(non_empty);
        for r in ranges {
            if r.start < r.end {
                intervals.push((r.start, r.end));
            }
        }
        intervals.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
        for (start, end) in intervals {
            if let Some(last) = merged.last_mut() {
                if start <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            merged.push((start, end));
        }
        Self::SortedIntervals(merged)
    }

    #[inline]
    fn contains(&self, pid: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::InlineBitset { base, end, words } => {
                if pid < *base || pid >= *end {
                    return false;
                }
                let off = (pid - *base) as usize;
                (words[off >> 6] & (1u64 << (off & 63))) != 0
            }
            Self::HeapBitset { base, end, words } => {
                if pid < *base || pid >= *end {
                    return false;
                }
                let off = (pid - *base) as usize;
                (words[off >> 6] & (1u64 << (off & 63))) != 0
            }
            Self::SortedIntervals(intervals) => {
                let pos = intervals.partition_point(|&(start, _)| start <= pid);
                pos > 0 && pid < intervals[pos - 1].1
            }
        }
    }
}

pub(super) struct NarrowJoinCopyLists<'a> {
    pub(super) local_copy_binds: &'a mut Vec<(usize, u32)>,
    pub(super) peer_copies: &'a mut Vec<ResolvedPageCopy>,
    pub(super) page_by_block: &'a mut BTreeMap<usize, (u32, Option<ember_core::PageLease>)>,
    pub(super) mirror_pinned_blocks: &'a mut Vec<PinnedBlockSource>,
    pub(super) fallback_page: &'a mut u32,
}

impl Serving {
    /// Plan KV page binds, intra-GPU D2D copies, and cross-GPU P2P copies for
    /// one assignment's `hyd.page_copies`, reusing pages already enqueued onto
    /// `self.stream` by earlier assignments in the same `NarrowJoin` wave.
    pub(super) fn plan_narrow_join_page_copies(
        &mut self,
        ann: &NarrowJoinAnnouncement,
        page_copies: &[PeerPageCopy],
        owner_lane_pages: &[i32],
        owner_local_whole: usize,
        has_memory: bool,
        dedup: &mut NarrowJoinWaveDedup,
        out: NarrowJoinCopyLists<'_>,
    ) -> Result<()> {
        let my_rank = self.rank;
        let mut alias_index: Option<SnapshotAliasIndex> = None;
        for copy in page_copies {
            if copy.dst_rank != my_rank {
                continue;
            }
            if ann.owner_rank == my_rank && copy.block_index < owner_local_whole {
                continue;
            }
            let src_key = (copy.src_rank, copy.src_page_id);
            let digest = ann.prompt_blocks.get(copy.block_index).copied();
            if ann.owner_rank == my_rank {
                let dst_pid = owner_lane_pages
                    .get(copy.block_index)
                    .copied()
                    .and_then(|p| u32::try_from(p).ok())
                    .with_context(|| {
                        format!(
                            "rank {my_rank} owner lane {} missing destination KV page for \
                             hydrated block {}",
                            ann.lane_id, copy.block_index
                        )
                    })?;
                out.page_by_block.insert(copy.block_index, (dst_pid, None));
                if let Some(&local_src_pid) = dedup.local_src_pages.get(&src_key) {
                    out.local_copy_binds.push((copy.block_index, local_src_pid));
                } else {
                    out.peer_copies.push(ResolvedPageCopy {
                        lane_id: ann.lane_id,
                        src_rank: copy.src_rank,
                        dst_rank: my_rank,
                        block_index: copy.block_index,
                        src_page_id: copy.src_page_id,
                        dst_page_id: dst_pid,
                    });
                    if has_memory {
                        dedup.pending_src_pages.push((src_key, dst_pid));
                    }
                }
                continue;
            }
            if let Some(d) = digest.filter(|d| dedup.seeded_peer_pages.get(&src_key) == Some(d)) {
                if let Some(pid) = self.peer_block_cache.pin(d) {
                    out.page_by_block.insert(copy.block_index, (pid, None));
                    out.mirror_pinned_blocks
                        .push(PinnedBlockSource::PeerBlock(d));
                    continue;
                }
            }
            let (dst_pid, lease) = self.alloc_rank_mirror_page(out.fallback_page)?;
            if let Some(&local_src_pid) = dedup.local_src_pages.get(&src_key) {
                out.local_copy_binds.push((copy.block_index, local_src_pid));
            } else {
                out.peer_copies.push(ResolvedPageCopy {
                    lane_id: ann.lane_id,
                    src_rank: copy.src_rank,
                    dst_rank: my_rank,
                    block_index: copy.block_index,
                    src_page_id: copy.src_page_id,
                    dst_page_id: dst_pid,
                });
                if has_memory {
                    dedup.pending_src_pages.push((src_key, dst_pid));
                }
            }
            let snapshot_aliased = if has_memory && digest.is_some() {
                if self.snapshot_pages.is_empty() {
                    false
                } else {
                    alias_index
                        .get_or_insert_with(|| {
                            SnapshotAliasIndex::from_ranges(&self.snapshot_pages)
                        })
                        .contains(dst_pid)
                }
            } else {
                false
            };
            if let Some(d) = digest.filter(|&d| {
                has_memory && !snapshot_aliased && self.peer_block_cache.lookup_page(d).is_none()
            }) {
                self.peer_block_cache.insert(d, dst_pid, lease);
                let pinned_pid = self
                    .peer_block_cache
                    .pin(d)
                    .expect("just inserted peer block");
                debug_assert_eq!(pinned_pid, dst_pid);
                out.mirror_pinned_blocks
                    .push(PinnedBlockSource::PeerBlock(d));
                out.page_by_block.insert(copy.block_index, (dst_pid, None));
                dedup.seeded_digests.push(d);
                dedup.pending_peer_pages.push((src_key, d));
            } else {
                out.page_by_block.insert(copy.block_index, (dst_pid, lease));
            }
        }
        Ok(())
    }
    /// Pre-pin transient source-checkpoint rows, mirror-lifetime source-rank
    /// prefix pages, and local `PeerCachedPageBind` entries for one `NarrowJoin`
    /// assignment before any page allocation can evict unpinned cache entries.
    ///
    /// `build_checkpoint_hydration_plan` omits `dst_rank == cp.owner_rank` from
    /// `cached_page_binds` and `page_copies`. On cross-rank hydrations
    /// (`hyd.source_rank != ann.owner_rank`), the checkpoint source rank joins
    /// as a follower `LiveMirror`, so without copying its resident `CachedPrefix`
    /// page IDs into `binds` (and claiming a separate mirror-lifetime reader
    /// pin), its mirror would lack `0..hyd.hit_blocks` and lose eviction safety
    /// once `source_pinned_slots` is released after `exchange_phase2_sync`.
    pub(super) fn pre_pin_narrow_join_assignment(
        &mut self,
        epoch: &DualModeEpochState,
        assign: &crate::dual_mode::live::NarrowJoinAssignment,
        source_pinned_slots: &mut Vec<i64>,
        source_reserved_rows: &mut Vec<usize>,
        binds: &mut Vec<(
            usize,
            u32,
            Option<crate::dual_mode::peer_block_cache::PinnedBlockSource>,
        )>,
    ) -> Result<()> {
        use crate::dual_mode::peer_block_cache::PinnedBlockSource;

        let Some(ref hyd) = assign.hydration else {
            return Ok(());
        };
        let my_rank = self.rank;
        let ann = &assign.announcement;
        if hyd.source_rank == my_rank {
            if let Some(src_row) = assign.hydration_src_snapshot_row {
                let slot_i64 = i64::try_from(src_row)
                    .context("hydration source snapshot row overflows i64")?;
                let matched_idx = match self
                    .resident_chain_index
                    .try_find_slot_deque_index(&self.cached, slot_i64)
                {
                    Some(Some(idx))
                        if !self.cached[idx].poisoned && !self.cached[idx].row_reuse_inflight =>
                    {
                        Some(idx)
                    }
                    Some(_) => None,
                    None => self
                        .cached
                        .iter()
                        .position(|e| !e.poisoned && !e.row_reuse_inflight && e.slot == slot_i64),
                };
                if let Some(idx) = matched_idx {
                    self.cached.mutate_metadata_at(
                        idx,
                        &mut self.resident_chain_index,
                        crate::serve::CachedPrefix::claim_reader,
                    );
                    source_pinned_slots.push(slot_i64);
                    if ann.owner_rank != my_rank && hyd.hit_blocks > 0 {
                        let entry = &self.cached[idx];
                        anyhow::ensure!(
                            entry.key.span() >= hyd.hit_tokens,
                            "rank {my_rank} source snapshot slot {slot_i64} spans {} token(s), \
                             fewer than hydrated {} for narrow mirror lane {}",
                            entry.key.span(),
                            hyd.hit_tokens,
                            ann.lane_id
                        );
                        let page_ids: Vec<u32> = if !entry.pages.is_empty() {
                            anyhow::ensure!(
                                entry.pages.len() >= hyd.hit_blocks,
                                "rank {my_rank} source snapshot slot {slot_i64} has {} page(s), \
                                 fewer than hydrated {} for narrow mirror lane {}",
                                entry.pages.len(),
                                hyd.hit_blocks,
                                ann.lane_id
                            );
                            entry
                                .pages
                                .iter()
                                .take(hyd.hit_blocks)
                                .map(|&p| {
                                    u32::try_from(p).with_context(|| {
                                        format!(
                                            "rank {my_rank} source snapshot slot {slot_i64} \
                                             holds negative KV page {p}"
                                        )
                                    })
                                })
                                .collect::<Result<Vec<u32>>>()?
                        } else {
                            anyhow::ensure!(
                                entry.stored_pages >= hyd.hit_blocks,
                                "rank {my_rank} source snapshot slot {slot_i64} stores {} \
                                 page(s), fewer than hydrated {} for narrow mirror lane {}",
                                entry.stored_pages,
                                hyd.hit_blocks,
                                ann.lane_id
                            );
                            (0..hyd.hit_blocks)
                                .map(|b| {
                                    entry
                                        .page_base
                                        .checked_add(b as i64)
                                        .and_then(|p| u32::try_from(p).ok())
                                        .with_context(|| {
                                            format!(
                                                "rank {my_rank} source snapshot slot {slot_i64} \
                                                 contiguous KV page offset {b} overflows u32"
                                            )
                                        })
                                })
                                .collect::<Result<Vec<u32>>>()?
                        };
                        self.cached.mutate_metadata_at(
                            idx,
                            &mut self.resident_chain_index,
                            crate::serve::CachedPrefix::claim_reader,
                        );
                        binds.reserve(page_ids.len());
                        for (b, pid) in page_ids.into_iter().enumerate() {
                            let pin = (b == 0).then_some(PinnedBlockSource::CacheSlot(slot_i64));
                            binds.push((b, pid, pin));
                        }
                    }
                } else if ann.owner_rank == my_rank {
                    if self.reserved_snapshots.insert(slot_i64) {
                        source_reserved_rows.push(src_row);
                    }
                } else {
                    anyhow::bail!(
                        "rank {my_rank} missing live cached source snapshot slot {slot_i64} \
                         for cross-rank narrow mirror lane {}",
                        ann.lane_id
                    );
                }
            } else if ann.owner_rank != my_rank && hyd.hit_blocks > 0 {
                anyhow::ensure!(
                    ann.prompt_blocks.len() >= hyd.hit_blocks,
                    "rank {my_rank} cross-rank mirror lane {} has {} prompt digest(s) for {} \
                     hydrated block(s)",
                    ann.lane_id,
                    ann.prompt_blocks.len(),
                    hyd.hit_blocks
                );
                binds.reserve(hyd.hit_blocks);
                for b in 0..hyd.hit_blocks {
                    let (phys, pin_src) = self
                        .pin_dual_mode_block(epoch, ann.prompt_blocks[b])
                        .with_context(|| {
                            format!(
                                "rank {my_rank} failed to pin source block {b}/{} for \
                                 snapshotless cross-rank narrow mirror lane {}",
                                hyd.hit_blocks, ann.lane_id
                            )
                        })?;
                    binds.push((b, phys, Some(pin_src)));
                }
            }
        }
        for bind in &hyd.cached_page_binds {
            if bind.dst_rank != my_rank {
                continue;
            }
            let (phys, pin_src) = self
                .pin_dual_mode_block(epoch, bind.block_digest)
                .with_context(|| {
                    format!(
                        "rank {my_rank} failed to pin cached block {} for narrow join lane {}",
                        bind.block_index, ann.lane_id
                    )
                })?;
            binds.push((bind.block_index, phys, Some(pin_src)));
        }
        Ok(())
    }

    /// Whether `lane`'s next staged prefill rung is a `RESUME` graph (`resume*`).
    #[inline]
    pub(super) fn next_rung_is_resume(&self, lane: &Live) -> bool {
        next_prefill_report(lane)
            .is_some_and(|(rep, _)| self.dp_ep_graph_index().is_resume_rung(&rep.graph))
    }

    /// Physical snapshot-ring row to seal right after `NarrowJoin`'s `restore*`
    /// when a cross-rank exact-prompt hydration enters `narrow-resume*`.
    ///
    /// Without a local `snapshot*` into `lane.resume.snapshot_slot`,
    /// `restage_owner_lane_for_narrow` keeps `lane.cache_boundary == 0` (to avoid
    /// publishing an unwritten ring slot), which suppresses local prompt-end
    /// publication at decode end and causes `--reply-continue` to discard the
    /// turn's decode-end checkpoint with `no_exact_parent`. Sealing the restored
    /// state row in the same rank-local burst preserves the exact Cacheguard
    /// writer stamp while giving the owner rank a genuine local parent row.
    pub(super) fn hydrated_exact_resume_snapshot_slot(
        &self,
        lane: &Live,
        state_slot: i64,
        prefix_slot: i64,
        local_prefix_slot_before: Option<i64>,
        hydrated_tokens: usize,
    ) -> Option<i64> {
        if hydrated_tokens == 0
            || hydrated_tokens != lane.ids.len()
            || !(lane.exact_end_ok || self.continue_allowed())
            || !self.session_cache
            || self.rank_local_snapshot_graph_name().is_none()
        {
            return None;
        }
        let snap_slot = lane.resume.snapshot_slot;
        if !self.snapshot_row_in_ring(snap_slot)
            || snap_slot == state_slot
            || snap_slot == prefix_slot
            || local_prefix_slot_before == Some(snap_slot)
            || self
                .cached
                .iter()
                .any(|entry| entry.slot == snap_slot && entry.in_use)
        {
            return None;
        }
        Some(snap_slot)
    }

    /// Record the prompt-end boundary sealed by `NarrowJoin`'s post-restore
    /// `snapshot*` so `install_mtp_prefill` and `publish_lane_prefix` publish
    /// `lane.resume.snapshot_slot` into the owner rank's local `SessionCache`.
    pub(super) fn mark_hydrated_exact_resume_checkpoint(lane: &mut Live, boundary: usize) {
        lane.cache_boundary = boundary;
        if let Some(st) = lane.mtp_prefill.as_mut() {
            st.cache_boundary = boundary;
        }
    }

    /// Dedup key for intra-wave partial cross-rank hydrated prefix retention.
    #[inline]
    pub(super) fn hydrated_partial_prefix_key(
        lane: &Live,
        hydrated_tokens: usize,
    ) -> (usize, u64, bool, bool) {
        let is_spec = if lane.mtp_prefill.is_some() {
            true
        } else {
            crate::serve::lane_state_arm(lane) == crate::prefix_cache::StateArm::Speculative
        };
        let digest = crate::serve::digest_shared_head_tokens_with_salt(
            &lane.ids[..hydrated_tokens],
            lane.cache_salt,
        );
        (hydrated_tokens, digest, is_spec, lane.reasoning_expected)
    }

    /// Allocate a free, non-evicting, alias-safe snapshot-ring row so a cold
    /// local-miss owner lane (`prev_local_prefix_len == 0`) that partially
    /// cross-rank hydrated a whole-page prefix (`0 < hydrated_tokens < prompt`)
    /// can seal and retain `hydrated_tokens` locally in `self.cached` right
    /// after `NarrowJoin`'s `restore*`, while keeping `lane.resume.snapshot_slot`
    /// free to chain its own prompt end later.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_alloc_hydrated_partial_prefix_snapshot_slot(
        &mut self,
        lane: &Live,
        state_slot: i64,
        prefix_slot: i64,
        local_prefix_slot_before: Option<i64>,
        hydrated_tokens: usize,
        state_pool_rows: Option<usize>,
        wave_retained_heads: &mut HashSet<(usize, u64, bool, bool)>,
    ) -> Option<i64> {
        let page = self.page_tokens.max(1);
        if hydrated_tokens == 0
            || hydrated_tokens >= lane.ids.len()
            || !hydrated_tokens.is_multiple_of(page)
            || !self.session_cache
            || self.kv_pool.is_none()
            || !self.can_keep_cut_checkpoint()
            || self.rank_local_snapshot_graph_name().is_none()
            || lane.cache_bypass()
            || lane.had_images
            || lane.pool_lease.is_none()
        {
            return None;
        }
        let stored_pages = hydrated_tokens / page;
        if stored_pages == 0 || lane.pages.len() < stored_pages {
            return None;
        }
        let boot = self.prefix_boot.as_ref()?;
        let state_arm = if lane.mtp_prefill.is_some() {
            crate::prefix_cache::StateArm::Speculative
        } else {
            crate::serve::lane_state_arm(lane)
        };
        let render = crate::serve::prefix_render(lane.reasoning_expected, &self.render);
        let head = &lane.ids[..hydrated_tokens];
        let last = head[hydrated_tokens - 1];
        let already_resident = self.cached.iter().any(|entry| {
            !entry.poisoned
                && entry.lease.is_some()
                && (entry.arm == state_arm || state_arm == crate::prefix_cache::StateArm::Dense)
                && entry.key.prefix.render == render
                && entry.key.cache_salt() == lane.cache_salt
                && entry.key.span() >= hydrated_tokens
                && entry.key.prefix.tokens.get(hydrated_tokens - 1) == Some(&last)
                && entry.key.prefix.tokens.starts_with(head)
        });
        if already_resident {
            return None;
        }
        let wave_key = Self::hydrated_partial_prefix_key(lane, hydrated_tokens);
        if wave_retained_heads.contains(&wave_key) {
            return None;
        }
        // Only retain directly from a cold miss when no shorter local chain
        // parent exists: `prefix_store_with_dense` would otherwise release the
        // duplicate leading pages from `lane.pool_lease` while `lane` still
        // reads them during narrow prefill and decode.
        let key = crate::serve::store_key_with_salt(
            boot,
            head,
            lane.reasoning_expected,
            &self.render,
            hydrated_tokens,
            lane.cache_salt,
        )?;
        let chain = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
            &self.prompt_tokens,
            key.prefix.tokens.as_slice(),
            page,
            key.domain_digest(),
        );
        if crate::serve::chain_parent_slot_with_chain(
            &self.cached,
            &key,
            head,
            state_arm,
            Some(chain.as_ref()),
        )
        .is_some()
        {
            return None;
        }
        if !self.has_snapshot_ring() {
            return None;
        }
        let live_end = self.live_state_slot(self.max_batch as i64);
        let ring_lo = self.slot_lo.max(live_end);
        let ring_hi = match state_pool_rows {
            Some(rows) if rows > 0 => self.slot_hi.min((rows - 1) as i64),
            _ => self.slot_hi,
        };
        if ring_lo <= 0 || ring_lo > ring_hi {
            return None;
        }
        let prefix_pages = &lane.pages[..stored_pages];
        for cand in ring_lo..=ring_hi {
            if cand == state_slot
                || cand == prefix_slot
                || cand == lane.resume.snapshot_slot
                || local_prefix_slot_before == Some(cand)
                || !self.snapshot_row_in_ring(cand)
                || self.reserved_snapshots.contains(&cand)
                || self.cached.iter().any(|entry| entry.slot == cand)
            {
                continue;
            }
            if let Some(alias) = self.snapshot_alias(cand) {
                if prefix_pages.iter().any(|&p| {
                    let pu = p as u32;
                    pu >= alias.start && pu < alias.end
                }) {
                    continue;
                }
            }
            self.reserved_snapshots.insert(cand);
            wave_retained_heads.insert(wave_key);
            return Some(cand);
        }
        None
    }

    /// Publish a partial cross-rank hydrated prefix sealed by `NarrowJoin`'s
    /// post-restore `snapshot*` into `self.cached` with zero duplicate KV
    /// pages and transition `lane` from a local miss to a pinned local chain
    /// reader on `hyd_snap_slot` while leaving `lane.resume.snapshot_slot`
    /// reserved for the turn's own prompt end.
    pub(super) fn publish_narrow_hydrated_prefix(
        &mut self,
        lane: &mut Live,
        hyd_snap_slot: i64,
        hydrated_tokens: usize,
    ) -> bool {
        let page = self.page_tokens.max(1);
        let stored_pages = hydrated_tokens / page;
        if lane.resume.prefix_len != 0
            || hydrated_tokens == 0
            || hydrated_tokens >= lane.ids.len()
            || !hydrated_tokens.is_multiple_of(page)
            || stored_pages == 0
            || lane.pages.len() < stored_pages
            || lane.pool_lease.is_none()
            || !self.session_cache
            || self.kv_pool.is_none()
            || !self.can_keep_cut_checkpoint()
        {
            self.reserved_snapshots.remove(&hyd_snap_slot);
            return false;
        }
        let state_arm = if lane.mtp_prefill.is_some() {
            crate::prefix_cache::StateArm::Speculative
        } else {
            crate::serve::lane_state_arm(lane)
        };
        let dense_structural =
            lane.prefill_cohort > 1 && state_arm == crate::prefix_cache::StateArm::Dense;
        let head = &lane.ids[..hydrated_tokens];
        let Some(boot) = self.prefix_boot.as_ref() else {
            self.reserved_snapshots.remove(&hyd_snap_slot);
            return false;
        };
        let Some(key) = crate::serve::store_key_with_salt(
            boot,
            head,
            lane.reasoning_expected,
            &self.render,
            hydrated_tokens,
            lane.cache_salt,
        ) else {
            self.reserved_snapshots.remove(&hyd_snap_slot);
            return false;
        };
        let chain = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
            &self.prompt_tokens,
            key.prefix.tokens.as_slice(),
            page,
            key.domain_digest(),
        );
        if crate::serve::chain_parent_slot_with_chain(
            &self.cached,
            &key,
            head,
            state_arm,
            Some(chain.as_ref()),
        )
        .is_some()
        {
            self.reserved_snapshots.remove(&hyd_snap_slot);
            return false;
        }
        let cache_owner = lane.per_request.cache_owner;
        if cache_owner != 0 {
            self.cache_events.set_owner(cache_owner);
        }
        self.cache_events.last_store_suppressed = None;
        let stored = self.prefix_store_with_dense_and_salt(
            &lane.ids,
            hydrated_tokens,
            lane.session_boundary.max(hydrated_tokens),
            lane.reasoning_expected,
            hyd_snap_slot,
            lane.resume.page_base,
            &lane.pages,
            lane.pool_lease.as_mut(),
            lane.pages.len(),
            state_arm,
            &[],
            false,
            dense_structural,
            lane.cache_salt,
        );
        self.reserved_snapshots.remove(&hyd_snap_slot);
        if stored {
            if let Some((tag, pages)) = self.cached.mutate_metadata_by_slot_ret(
                hyd_snap_slot,
                &mut self.resident_chain_index,
                |entry| {
                    entry.claim_reader();
                    (
                        entry.lease.as_ref().map_or(0, ember_core::PageLease::tag),
                        entry.pages.len(),
                    )
                },
            ) {
                lane.prefix_tag = tag;
                lane.published_prefix_pages = pages;
            }
            self.stamp_snapshot_writer(hyd_snap_slot, lane.slot, lane.resume.generation);
            if let Some(old_ticket) = lane.prefix_ticket.take() {
                let _ = self.prefix_hook.release(old_ticket);
                lane.prefix_ticket = Some(self.prefix_hook.grant_hit());
            }
            lane.resume.prefix_len = hydrated_tokens;
            lane.resume.prefix_slot = hyd_snap_slot;
            if let Some(st) = lane.mtp_prefill.as_mut() {
                st.resume.prefix_len = hydrated_tokens;
                st.resume.prefix_slot = hyd_snap_slot;
            }
        }
        if cache_owner != 0 {
            self.cache_events.end_owner(cache_owner);
        }
        stored
    }

    /// Resolve the admission grammar mask for a dual-mode owner rank-local
    /// `init*`/`restore*` launch. Explicit `lane.grammar` masks always win; when
    /// none is set and width-1 DSML overlap is attested, arm `admission_grammar_enabled = 1`
    /// with an unconstrained `AllOnes` row so `NarrowJoin` and `CommitMirror`
    /// owner lanes stay ready for `SpecWidthOne` immediately after a
    /// `Narrow -> Wide` widen.
    pub(super) fn dual_mode_owner_admission_grammar(
        &self,
        lane: &Live,
    ) -> (Option<Vec<u32>>, bool) {
        if let Some(grammar) = lane.grammar.as_ref() {
            return (Some(grammar.launch_mask().to_vec()), false);
        }
        if let Some(mask) = self
            .packed_masks
            .as_ref()
            .and_then(|pm| pm.dual_mode_width_one_admission_mask(lane))
        {
            return (Some(mask), true);
        }
        (None, false)
    }

    /// Record width-1 DSML arming for owner `(slot, generation)` pairs whose
    /// dual-mode `init*`/`restore*` burst succeeded on device.
    pub(super) fn note_dual_mode_width_one_armed(&mut self, armed: &[(i64, i64)]) {
        if let Some(pm) = self.packed_masks.as_mut() {
            for &(slot, generation) in armed {
                pm.note_width_one_armed(slot, generation);
            }
        }
    }

    /// Execute one lockstep multi-lane `narrow-resume*` launch across all `W`
    /// ranks and synchronize post-resume token-1 state via a single
    /// `exchange_outcomes` barrier.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn run_narrow_resume_step(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        graph: &str,
        lanes: &[NarrowResumeLane],
        fingerprint: ember_cuda::BatchFingerprint,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        self.launch_gate_graph = None;
        self.launch_fingerprint = Some(fingerprint);
        let mut my_outcomes = Vec::new();
        let mut my_masks = Vec::new();

        #[cfg(test)]
        if self.s.session.is_none() {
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
                        true,
                        item.is_mtp,
                        cohort_seq,
                        cohort_frame,
                        completion_frames,
                    )?;
                    let lane = &lives[lane_idx];
                    let pending = lane
                        .mtp
                        .as_ref()
                        .and_then(|s| s.lane.pending)
                        .or_else(|| u32::try_from(lane.pending).ok());
                    my_outcomes.push(NarrowStepOutcome {
                        lane_id: item.lane_id,
                        accepted_tokens: 0,
                        new_pending_token: pending,
                        finished: lane.done,
                        newly_completed_blocks: Vec::new(),
                        spec_offered: 0,
                        spec_accepted: 0,
                    });
                    let mask = lane
                        .grammar
                        .as_ref()
                        .map(|g| Arc::<[u32]>::from(g.launch_mask()));
                    my_masks.push((item.lane_id, mask));
                }
            }
            self.sweep_done_lanes(lives, first_error);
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

        // Real CUDA multi-lane lockstep `narrow-resume*`: build the executable
        // BEFORE enqueueing pageable DMA writes (`#563` upload-safety), stage
        // owned `Live` + follower `LiveMirror` rows (and any per-lane
        // `sampling_grammar_mask` rows) directly into `self.prefill_upload`'s
        // pinned arena in ascending VA order, and synchronize token-1 state in
        // one `exchange_outcomes` barrier.
        let execution_rows = self
            .dp_ep_graph_index()
            .state_rows_per_request(graph, &self.contracts.model.graphs)
            .unwrap_or(1)
            .max(u64::try_from(self.state_block_rows.max(1)).unwrap_or(1));
        let exec = self.ensure_built(graph, false, None, None)?;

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
        let owned_index_map: Option<HashMap<u64, usize>> = if owned_count > 2 && lives.len() > 16 {
            let mut map = HashMap::with_capacity(lives.len());
            for (idx, lane) in lives.iter().enumerate() {
                if !lane.done {
                    map.entry(dual_mode_lane_id(self.rank, lane.lane_uid))
                        .or_insert(idx);
                }
            }
            Some(map)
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
                        "rank {} missing owned lane {} for narrow resume {graph}",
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

        let cohort_seq = self.submission.saturating_add(1).max(1);
        let grammar_words = self
            .grammar
            .as_ref()
            .map(|b| b.mask_words)
            .filter(|&w| w > 0);
        let skip_grammar_slots = if grammar_words.is_some() {
            ember_core::stage_contract::SlotMask::ALL
        } else {
            ember_core::stage_contract::SlotMask::EMPTY
        };
        let (frame, cohort_report) = {
            let mut batch_lanes: Vec<crate::contract_stage::ResumeBatchLaneRef<'_>> =
                Vec::with_capacity(lanes.len());
            let mut stack_gram = [(
                0usize,
                ember_core::stage_contract::DirectGrammarRow::Disabled,
            ); INLINE_LANES];
            let mut heap_gram: Vec<(usize, ember_core::stage_contract::DirectGrammarRow<'_>)> =
                if grammar_words.is_some() && lanes.len() > INLINE_LANES {
                    Vec::with_capacity(lanes.len())
                } else {
                    Vec::new()
                };
            let mut gram_len = 0usize;
            for (item, owner_idx) in lanes.iter().zip(owner_indices.iter()) {
                if let Some(idx) = *owner_idx {
                    let lane = &lives[idx];
                    batch_lanes.push(crate::contract_stage::ResumeBatchLaneRef {
                        slot: lane.slot,
                        state_slot: lane.state_slot,
                        generation: lane.resume.generation,
                        consumed: lane.ids.len() as i64,
                        pages: &lane.pages,
                        sampling: &lane.sampling,
                        budget: lane_remaining_budget(lane),
                        eos_count: lane_device_eos_count(lane, self.eos.len()),
                    });
                    if grammar_words.is_some() {
                        let row_entry = match lane.grammar.as_ref() {
                            Some(grammar) => ember_core::stage_contract::DirectGrammarRow::Mask(
                                grammar.launch_mask(),
                            ),
                            None => ember_core::stage_contract::DirectGrammarRow::Disabled,
                        };
                        if lanes.len() <= INLINE_LANES {
                            stack_gram[gram_len] = (item.narrow_slot, row_entry);
                        } else {
                            heap_gram.push((item.narrow_slot, row_entry));
                        }
                        gram_len += 1;
                    }
                } else {
                    let mirror = epoch.mirrors.get(&item.lane_id).with_context(|| {
                        format!(
                            "rank {} missing LiveMirror {} for narrow resume {graph}",
                            self.rank, item.lane_id
                        )
                    })?;
                    batch_lanes.push(crate::contract_stage::ResumeBatchLaneRef {
                        slot: item.narrow_slot as i64,
                        state_slot: mirror.state_slot,
                        generation: mirror.generation,
                        consumed: mirror.consumed_tokens as i64,
                        pages: &mirror.pages,
                        sampling: &mirror.sampling,
                        budget: mirror.budget,
                        eos_count: mirror.eos_count.min(self.eos.len()),
                    });
                    if grammar_words.is_some() {
                        let row_entry = match mirror.grammar_mask.as_deref() {
                            Some(mask) => ember_core::stage_contract::DirectGrammarRow::Mask(mask),
                            None => ember_core::stage_contract::DirectGrammarRow::Disabled,
                        };
                        if lanes.len() <= INLINE_LANES {
                            stack_gram[gram_len] = (item.narrow_slot, row_entry);
                        } else {
                            heap_gram.push((item.narrow_slot, row_entry));
                        }
                        gram_len += 1;
                    }
                }
            }
            let grammar_override = grammar_words.map(|words| {
                let rows = if lanes.len() <= INLINE_LANES {
                    &stack_gram[..gram_len]
                } else {
                    heap_gram.as_slice()
                };
                ember_core::stage_contract::DirectGrammarOverride {
                    words,
                    rows,
                    report_bytes: ember_core::stage_contract::DirectGrammarReportBytes::Exclude,
                }
            });
            self.stage_resume_batch_into_upload(
                graph,
                &batch_lanes,
                cohort_seq,
                execution_rows,
                skip_grammar_slots,
                grammar_override,
                true,
            )?
        };

        self.submission = cohort_seq;
        self.prefill_launches = self.prefill_launches.saturating_add(1);
        let (enqueued, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "narrow resume");
        let mut staged = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };
        let launched_at = Instant::now();
        let launch_res = (|| -> Result<()> {
            let ticket = self.launch_with_engram(exec, graph, cohort_seq, 0, 0)?;
            let sync_res = self.s.cuda.stream_sync(self.stream);
            let final_res = if ticket.is_some() {
                self.finish_engram_after(sync_res)
            } else {
                sync_res
            };
            drop(ticket);
            final_res
        })();
        if let Err(err) = launch_res {
            self.settle_abandoned_prefill_upload(&mut staged, enqueued);
            return Err(err);
        }
        staged.mark_drained();
        self.prefill_upload_synced();
        let wall_us = u64::try_from(launched_at.elapsed().as_micros()).unwrap_or(u64::MAX);

        let completion_frames = self.completion_frame_count();
        for (item, owner_idx) in lanes.iter().zip(owner_indices.iter()) {
            let Some(idx) = *owner_idx else {
                continue;
            };
            self.note_gap_prefill(lives[idx].slot, wall_us);
            self.finish_packed_lane_post_launch(
                &mut lives[idx],
                graph,
                true,
                item.is_mtp,
                cohort_seq,
                cohort_report.frame,
                completion_frames,
            )?;
            let lane = &lives[idx];
            let pending = lane
                .mtp
                .as_ref()
                .and_then(|s| s.lane.pending)
                .or_else(|| u32::try_from(lane.pending).ok());
            my_outcomes.push(NarrowStepOutcome {
                lane_id: item.lane_id,
                accepted_tokens: 0,
                new_pending_token: pending,
                finished: lane.done,
                newly_completed_blocks: Vec::new(),
                spec_offered: 0,
                spec_accepted: 0,
            });
            let mask = lane
                .grammar
                .as_ref()
                .map(|g| Arc::<[u32]>::from(g.launch_mask()));
            my_masks.push((item.lane_id, mask));
        }
        self.sweep_done_lanes(lives, first_error);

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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use super::*;
    use crate::dual_mode::live::{
        DualModeLaneReport, DualModeRankReport, DualModeStepDecision, NarrowGraphMenu,
        NarrowJoinAnnouncement, NarrowResumeLane,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;
    use crate::session_cache::BlockChain;

    #[test]
    fn resume_batch_stages_multi_lane_narrow_resume_and_sentinels() {
        use ember_core::stage_contract::{indexing, SlotMask};

        let concurrency = 16u64;
        let mut offset = 0u64;
        let mut buffers = Vec::new();
        let mut add_buf = |name: &str, dtype: &str, shape: Vec<u64>| {
            let width: u64 = match dtype {
                "int64" => 8,
                "int32" | "float32" => 4,
                _ => 1,
            };
            let cap = shape.iter().product::<u64>() * width;
            let cur = offset;
            offset += (cap + 255) & !255;
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
            cur
        };
        add_buf("live_rows", "int32", vec![1]);
        add_buf("row_slot_ids", "int32", vec![concurrency]);
        add_buf("row_generations", "int64", vec![concurrency]);
        let state_rows_off = add_buf("request_state_rows", "int64", vec![concurrency, 1]);
        add_buf("sampling_grammar_mask", "int32", vec![concurrency, 4]);
        add_buf("submission_sequence", "int64", vec![1]);
        add_buf("frame_index", "int32", vec![1]);
        add_buf("request_pending_token", "int64", vec![concurrency]);
        add_buf("completion_records", "int64", vec![2, concurrency, 24]);

        let make_input =
            |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
                name: name.to_string(),
                tensor: None,
                source,
                indexing: idx,
                padding,
                value_offset: 0,
            };
        let contract = ember_core::GraphContract {
            name: "narrow-resume4".to_string(),
            kind: crate::contract_stage::kind::RESUME,
            pending_token: None,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                make_input("live_rows", 4, indexing::SCALAR, 0),
                make_input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
                make_input("row_generations", 3, indexing::SUBMISSION_ROW, 0),
                make_input("request_state_rows", 15, indexing::REQUEST_ROW, 0),
                make_input("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
            ],
        };
        let pkg = crate::contract_stage::PackageContracts {
            path: "narrow-resume-test.safetensors".into(),
            model: ember_core::ModelContract {
                version: 1,
                vocabulary: 128,
                vision: Default::default(),
                audio: Default::default(),
                cache: ember_core::contract::CacheContract {
                    page_tokens: 16,
                    ..Default::default()
                },
                graphs: vec![contract],
                frontend: Default::default(),
            },
            frontend: Default::default(),
            max_sequence_tokens: 4096,
            serving_page_tokens: 16,
            serving_concurrency: concurrency,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 16,
        };
        let plan = ember_core::LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "state".to_string(),
                va: 0x1000_0000,
                size: offset,
                declared: offset,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let sampling = ember_core::stage::Sampling::default();
        let lanes = [
            crate::contract_stage::ResumeBatchLaneRef {
                slot: 3,
                state_slot: 4,
                generation: 11,
                consumed: 40,
                pages: &[0, 1, 2],
                sampling: &sampling,
                budget: 64,
                eos_count: 1,
            },
            crate::contract_stage::ResumeBatchLaneRef {
                slot: 7,
                state_slot: 8,
                generation: 22,
                consumed: 64,
                pages: &[3, 4, 5, 6],
                sampling: &sampling,
                budget: 32,
                eos_count: 1,
            },
        ];

        let (frame, report) = crate::contract_stage::resume_batch(
            &pkg,
            &plan,
            "narrow-resume4",
            &lanes,
            &[2],
            17,
            1,
            SlotMask::ALL,
        )
        .expect("resume_batch stages narrow-resume4");
        assert_eq!(report.graph, "narrow-resume4");
        assert!(report.sample);
        assert_eq!(report.sequence, 17);
        assert_eq!(report.frame, 1);

        let read_i32s = |name: &str| -> Vec<i32> {
            let w = frame
                .writes
                .iter()
                .find(|w| w.buffer == name)
                .unwrap_or_else(|| panic!("missing write for {name}"));
            w.data
                .as_ref()
                .unwrap()
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let read_i64s = |name: &str| -> Vec<i64> {
            let w = frame
                .writes
                .iter()
                .find(|w| w.buffer == name)
                .unwrap_or_else(|| panic!("missing write for {name}"));
            w.data
                .as_ref()
                .unwrap()
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(read_i32s("live_rows"), vec![2]);
        let slots = read_i32s("row_slot_ids");
        assert_eq!(slots.len(), concurrency as usize);
        assert_eq!(&slots[..4], &[3, 7, -1, -1]);
        assert!(slots[2..].iter().all(|&s| s == -1));
        let gens = read_i64s("row_generations");
        assert_eq!(gens.len(), concurrency as usize);
        assert_eq!(&gens[..4], &[11, 22, 0, 0]);
        assert!(gens[2..].iter().all(|&g| g == 0));
        assert_eq!(read_i64s("submission_sequence"), vec![17]);
        assert_eq!(read_i32s("frame_index"), vec![1]);
        assert!(
            !frame
                .writes
                .iter()
                .any(|w| w.buffer == "sampling_grammar_mask"),
            "SlotMask::ALL must skip default grammar mask writes so caller supplies per-slot masks"
        );
        let state_writes: Vec<(u64, i64)> = frame
            .writes
            .iter()
            .filter(|w| w.buffer == "request_state_rows")
            .map(|w| {
                let v = i64::from_le_bytes(w.data.as_ref().unwrap()[..8].try_into().unwrap());
                (w.offset - state_rows_off, v)
            })
            .collect();
        assert_eq!(state_writes, vec![(3 * 8, 4), (7 * 8, 8)]);
        let pending_sentinels: Vec<(u64, i64)> = frame
            .writes
            .iter()
            .filter(|w| w.buffer == "request_pending_token")
            .map(|w| {
                let v = i64::from_le_bytes(w.data.as_ref().unwrap()[..8].try_into().unwrap());
                (w.offset, v)
            })
            .collect();
        assert_eq!(pending_sentinels, vec![(3 * 8, -1), (7 * 8, -1)]);
    }

    #[test]
    fn narrow_resume_hydrates_in_join_and_batches_lockstep_without_single_lane_mirror() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
        let epoch_sync = world.dp_ep_epoch_sync();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 8,
        )));

        // Prompt A (40 tokens, 2 whole blocks + 8-token partial tail): owner-local
        // exact hit on rank 0, with block 0 already cached on rank 1.
        let prompt_a: Vec<u32> = (0..40u32).map(|i| 100 + i).collect();
        let chain_a = BlockChain::new(16, [0u8; 32], &prompt_a);
        let b0_a = chain_a.hashes()[0];
        let lane_a = dual_mode_lane_id(0, 101);

        // Prompt B (32 tokens, 2 whole blocks): cross-rank parked exact checkpoint
        // held on rank 3 while request arrives on rank 2 (`owner_local_prefix_len == 0`).
        let prompt_b: Vec<u32> = (0..32u32).map(|i| 500 + i).collect();
        let chain_b = BlockChain::new(16, [0u8; 32], &prompt_b);
        let lane_b = dual_mode_lane_id(2, 202);
        dm.register_parked_checkpoint(
            3,
            32,
            chain_b.hashes().to_vec(),
            Vec::new(),
            vec![70, 71],
            Some(55),
        );

        let menu = Arc::new(NarrowGraphMenu {
            resume_graphs: vec![
                (1, "narrow-resume1".to_string()),
                (2, "narrow-resume2".to_string()),
                (4, "narrow-resume4".to_string()),
            ],
            has_narrow_prefill: true,
            ..Default::default()
        });

        // Step 1: `NarrowJoin` hydrates BOTH the owner-local exact hit (rank 0) AND
        // the cross-rank parked exact hit (rank 2 from rank 3) in one join wave!
        let join_decisions: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    let menu = Arc::clone(&menu);
                    let epoch_sync = Arc::clone(&epoch_sync);
                    let pa = prompt_a.clone();
                    let pb = prompt_b.clone();
                    let ba: Arc<[_]> = Arc::from(chain_a.hashes().to_vec());
                    let bb: Arc<[_]> = Arc::from(chain_b.hashes().to_vec());
                    scope.spawn(move || {
                        let mut cached = BTreeSet::new();
                        if r == 1 {
                            cached.insert(b0_a);
                        }
                        let mut new_joins = Vec::new();
                        if r == 0 {
                            new_joins.push(NarrowJoinAnnouncement {
                                lane_id: lane_a,
                                owner_rank: 0,
                                owner_local_slot: 0,
                                generation: 1,
                                prompt_tokens: Arc::new(pa),
                                prompt_blocks: ba,
                                sampling: ember_core::stage::Sampling::default(),
                                budget: 32,
                                eos_count: 1,
                                penalties_active: false,
                                is_mtp: true,
                                grammar_mask: None,
                                has_narrow_prefill: true,
                                owner_local_prefix_len: 40,
                                owner_local_snapshot_row: Some(41),
                                owner_local_prefix_pages: vec![10, 11],
                                owner_exact_resume: true,
                            });
                        } else if r == 2 {
                            new_joins.push(NarrowJoinAnnouncement {
                                lane_id: lane_b,
                                owner_rank: 2,
                                owner_local_slot: 0,
                                generation: 1,
                                prompt_tokens: Arc::new(pb),
                                prompt_blocks: bb,
                                sampling: ember_core::stage::Sampling::default(),
                                budget: 32,
                                eos_count: 1,
                                penalties_active: false,
                                is_mtp: true,
                                grammar_mask: None,
                                has_narrow_prefill: true,
                                owner_local_prefix_len: 0,
                                owner_local_snapshot_row: None,
                                owner_local_prefix_pages: Vec::new(),
                                owner_exact_resume: false,
                            });
                        }
                        let report = DualModeRankReport {
                            rank: r,
                            generation: 1,
                            world_step: 1,
                            continuous: true,
                            pages_per_rank: 128,
                            free_pages: 64,
                            slot_capacity: 8,
                            page_tokens: 16,
                            cached_blocks: Arc::new(cached),
                            new_joins,
                            narrow_menu: menu,
                            exact_resume_enabled: true,
                            ..Default::default()
                        };
                        dm.agree_step(r, report, epoch_sync).expect("agree_step")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let DualModeStepDecision::NarrowJoin { assignments, .. } = join_decisions[0].as_ref()
        else {
            panic!("expected NarrowJoin, got {:?}", join_decisions[0]);
        };
        assert_eq!(assignments.len(), 2);
        let a0 = assignments
            .iter()
            .find(|a| a.announcement.lane_id == lane_a)
            .expect("lane_a assignment");
        let a2 = assignments
            .iter()
            .find(|a| a.announcement.lane_id == lane_b)
            .expect("lane_b assignment");
        let hyd_a = a0
            .hydration
            .as_ref()
            .expect("owner-local exact resume must hydrate peers in NarrowJoin");
        assert_eq!(hyd_a.source_rank, 0);
        assert_eq!(hyd_a.hit_tokens, 40);
        assert_eq!(hyd_a.hit_blocks, 2);
        assert_eq!(hyd_a.prefix_reused_pages, 1);
        assert_eq!(a0.hydration_src_snapshot_row, Some(41));

        let hyd_b = a2
            .hydration
            .as_ref()
            .expect("cross-rank parked exact resume must hydrate when exact_resume_enabled=true");
        assert_eq!(hyd_b.source_rank, 3);
        assert_eq!(hyd_b.hit_tokens, 32);
        assert_eq!(a2.hydration_src_snapshot_row, Some(55));

        // Step 2: both lanes report `next_narrow_resume = Some(true)` and
        // `mirrored_on_peers = true` -> packed into ONE lockstep `narrow-resume2`
        // launch (zero `NarrowMirrorSingleLane`!).
        let resume_decisions: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    let menu = Arc::clone(&menu);
                    let epoch_sync = Arc::clone(&epoch_sync);
                    let slot_a = a0.narrow_slot;
                    let slot_b = a2.narrow_slot;
                    scope.spawn(move || {
                        let lanes = if r == 0 {
                            vec![DualModeLaneReport {
                                lane_id: lane_a,
                                owner_rank: 0,
                                slot: slot_a,
                                narrow_slot: Some(slot_a),
                                generation: a0.narrow_generation,
                                consumed_tokens: 40,
                                pending_token: None,
                                penalties_active: false,
                                sampling: None,
                                budget: 32,
                                eos_count: 1,
                                grammar_mask: None,
                                is_prefill: false,
                                next_narrow_prefill: None,
                                next_narrow_resume: Some(true),
                                next_wide_prefill_graph: None,
                                mirrored_on_peers: true,
                                is_spec_ready: false,
                                is_dense_ready: false,
                                spec_ceiling: 1,
                                width_one: false,
                                mask: None,
                                block_digests: Arc::from([]),
                                page_ids: Vec::new(),
                            }]
                        } else if r == 2 {
                            vec![DualModeLaneReport {
                                lane_id: lane_b,
                                owner_rank: 2,
                                slot: slot_b,
                                narrow_slot: Some(slot_b),
                                generation: a2.narrow_generation,
                                consumed_tokens: 32,
                                pending_token: None,
                                penalties_active: false,
                                sampling: None,
                                budget: 32,
                                eos_count: 1,
                                grammar_mask: None,
                                is_prefill: false,
                                next_narrow_prefill: None,
                                next_narrow_resume: Some(true),
                                next_wide_prefill_graph: None,
                                mirrored_on_peers: true,
                                is_spec_ready: false,
                                is_dense_ready: false,
                                spec_ceiling: 1,
                                width_one: false,
                                mask: None,
                                block_digests: Arc::from([]),
                                page_ids: Vec::new(),
                            }]
                        } else {
                            Vec::new()
                        };
                        let report = DualModeRankReport {
                            rank: r,
                            generation: 1,
                            world_step: 2,
                            continuous: true,
                            pages_per_rank: 128,
                            free_pages: 64,
                            slot_capacity: 8,
                            page_tokens: 16,
                            lanes,
                            narrow_menu: menu,
                            exact_resume_enabled: true,
                            ..Default::default()
                        };
                        dm.agree_step(r, report, epoch_sync).expect("agree_step 2")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let DualModeStepDecision::NarrowResume { graph, lanes, .. } = resume_decisions[0].as_ref()
        else {
            panic!("expected NarrowResume, got {:?}", resume_decisions[0]);
        };
        assert_eq!(graph, "narrow-resume2");
        assert_eq!(
            lanes,
            &vec![
                NarrowResumeLane {
                    lane_id: lane_a,
                    owner_rank: 0,
                    narrow_slot: a0.narrow_slot,
                    is_mtp: true,
                },
                NarrowResumeLane {
                    lane_id: lane_b,
                    owner_rank: 2,
                    narrow_slot: a2.narrow_slot,
                    is_mtp: true,
                },
            ]
        );
    }

    #[test]
    fn resume_batch_stages_page_table_and_rejects_conflicting_shared_sampling() {
        use ember_core::stage_contract::{indexing, SlotMask};

        let concurrency = 8u64;
        let mut offset = 0u64;
        let mut buffers = Vec::new();
        let mut add_buf = |name: &str, dtype: &str, shape: Vec<u64>| {
            let width: u64 = match dtype {
                "int64" => 8,
                "int32" | "float32" => 4,
                _ => 1,
            };
            let cap = shape.iter().product::<u64>() * width;
            let cur = offset;
            offset += (cap + 255) & !255;
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
            cur
        };
        add_buf("live_rows", "int32", vec![1]);
        add_buf("row_slot_ids", "int32", vec![concurrency]);
        add_buf("row_generations", "int64", vec![concurrency]);
        add_buf("request_state_rows", "int64", vec![concurrency, 1]);
        let page_table_off = add_buf("page_table", "int32", vec![concurrency, 8]);
        add_buf("sampling_parameters", "float32", vec![6]);
        add_buf("submission_sequence", "int64", vec![1]);
        add_buf("frame_index", "int32", vec![1]);
        add_buf("completion_records", "int64", vec![2, concurrency, 24]);

        let make_input =
            |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
                name: name.to_string(),
                tensor: None,
                source,
                indexing: idx,
                padding,
                value_offset: 0,
            };
        let contract = ember_core::GraphContract {
            name: "narrow-resume2".to_string(),
            kind: crate::contract_stage::kind::RESUME,
            pending_token: None,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                make_input("live_rows", 4, indexing::SCALAR, 0),
                make_input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
                make_input("row_generations", 3, indexing::SUBMISSION_ROW, 0),
                make_input("request_state_rows", 15, indexing::REQUEST_ROW, 0),
                make_input("page_table", 14, indexing::REQUEST_ROW, 0),
                make_input("sampling_parameters", 23, indexing::SCALAR, 0),
            ],
        };
        let pkg = crate::contract_stage::PackageContracts {
            path: "narrow-resume-shared-test.safetensors".into(),
            model: ember_core::ModelContract {
                version: 1,
                vocabulary: 128,
                vision: Default::default(),
                audio: Default::default(),
                cache: ember_core::contract::CacheContract {
                    page_tokens: 16,
                    ..Default::default()
                },
                graphs: vec![contract],
                frontend: Default::default(),
            },
            frontend: Default::default(),
            max_sequence_tokens: 128,
            serving_page_tokens: 16,
            serving_concurrency: concurrency,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 16,
        };
        let plan = ember_core::LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "state".to_string(),
                va: 0x1000_0000,
                size: offset,
                declared: offset,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };

        let s_a = ember_core::stage::Sampling {
            temperature: 0.7,
            ..Default::default()
        };
        let s_b = ember_core::stage::Sampling {
            temperature: 0.2,
            ..Default::default()
        };
        // Compatible settings: succeeds and stages `page_table` rows from `pages`.
        let matching = [
            crate::contract_stage::ResumeBatchLaneRef {
                slot: 1,
                state_slot: 2,
                generation: 5,
                consumed: 32,
                pages: &[10, 11],
                sampling: &s_a,
                budget: 32,
                eos_count: 1,
            },
            crate::contract_stage::ResumeBatchLaneRef {
                slot: 3,
                state_slot: 4,
                generation: 6,
                consumed: 48,
                pages: &[20, 21, 22],
                sampling: &s_a,
                budget: 32,
                eos_count: 1,
            },
        ];
        let (frame, _) = crate::contract_stage::resume_batch(
            &pkg,
            &plan,
            "narrow-resume2",
            &matching,
            &[2],
            9,
            1,
            SlotMask::ALL,
        )
        .expect("matching shared sampling + page_table must succeed");
        let pt_writes: Vec<(u64, Vec<i32>)> = frame
            .writes
            .iter()
            .filter(|w| w.buffer == "page_table")
            .map(|w| {
                let vals = w
                    .data
                    .as_ref()
                    .unwrap()
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                (w.offset - page_table_off, vals)
            })
            .collect();
        assert_eq!(pt_writes.len(), 2);
        assert_eq!(pt_writes[0].0, 8 * 4);
        assert_eq!(&pt_writes[0].1[..2], &[10, 11]);
        assert_eq!(pt_writes[1].0, 3 * 8 * 4);
        assert_eq!(&pt_writes[1].1[..3], &[20, 21, 22]);

        // Mismatched temperature with shared scalar sampling must be refused.
        let mismatched_temp = [
            matching[0],
            crate::contract_stage::ResumeBatchLaneRef {
                sampling: &s_b,
                ..matching[1]
            },
        ];
        let err = crate::contract_stage::resume_batch(
            &pkg,
            &plan,
            "narrow-resume2",
            &mismatched_temp,
            &[2],
            10,
            1,
            SlotMask::ALL,
        )
        .expect_err("conflicting shared sampling temperature must be rejected");
        assert!(
            err.to_string()
                .contains("lanes disagree on sampling or budget"),
            "unexpected error: {err:#}"
        );

        // Mismatched budget with shared scalar sampling must also be refused.
        let mismatched_budget = [
            matching[0],
            crate::contract_stage::ResumeBatchLaneRef {
                budget: 64,
                ..matching[1]
            },
        ];
        let err = crate::contract_stage::resume_batch(
            &pkg,
            &plan,
            "narrow-resume2",
            &mismatched_budget,
            &[2],
            11,
            1,
            SlotMask::ALL,
        )
        .expect_err("conflicting shared sampling budget must be rejected");
        assert!(
            err.to_string()
                .contains("lanes disagree on sampling or budget"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn narrow_resume_groups_compatible_sampling_when_shared_sampling_enabled() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
        let epoch_sync = world.dp_ep_epoch_sync();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 4,
        )));
        let menu = Arc::new(NarrowGraphMenu {
            resume_graphs: vec![
                (1, "narrow-resume1".to_string()),
                (2, "narrow-resume2".to_string()),
            ],
            resume_shared_sampling: true,
            ..Default::default()
        });
        let lane0 = dual_mode_lane_id(0, 1);
        let lane1 = dual_mode_lane_id(1, 2);
        let s0 = ember_core::stage::Sampling {
            temperature: 0.7,
            ..Default::default()
        };
        let s1 = ember_core::stage::Sampling {
            temperature: 0.2,
            ..Default::default()
        };

        let decisions: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    let menu = Arc::clone(&menu);
                    let sync = Arc::clone(&epoch_sync);
                    let samp = if r == 0 { s0.clone() } else { s1.clone() };
                    scope.spawn(move || {
                        let lane = DualModeLaneReport {
                            lane_id: if r == 0 { lane0 } else { lane1 },
                            owner_rank: r,
                            slot: r,
                            narrow_slot: Some(r),
                            generation: 1,
                            consumed_tokens: 32,
                            pending_token: None,
                            penalties_active: false,
                            sampling: Some(samp),
                            budget: 32,
                            eos_count: 1,
                            grammar_mask: None,
                            is_prefill: false,
                            next_narrow_prefill: None,
                            next_narrow_resume: Some(true),
                            next_wide_prefill_graph: None,
                            mirrored_on_peers: true,
                            is_spec_ready: false,
                            is_dense_ready: false,
                            spec_ceiling: 1,
                            width_one: false,
                            mask: None,
                            block_digests: Arc::from([]),
                            page_ids: Vec::new(),
                        };
                        let report = DualModeRankReport {
                            rank: r,
                            generation: 1,
                            world_step: 1,
                            continuous: true,
                            pages_per_rank: 64,
                            free_pages: 32,
                            slot_capacity: 4,
                            page_tokens: 16,
                            lanes: vec![lane],
                            narrow_menu: menu,
                            exact_resume_enabled: true,
                            ..Default::default()
                        };
                        dm.agree_step(r, report, sync).expect("agree_step")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let DualModeStepDecision::NarrowResume { graph, lanes, .. } = decisions[0].as_ref() else {
            panic!("expected NarrowResume, got {:?}", decisions[0]);
        };
        assert_eq!(
            graph, "narrow-resume1",
            "shared-sampling narrow-resume must NOT pack incompatible temperatures into narrow-resume2"
        );
        assert_eq!(lanes.len(), 1);
        assert_eq!(lanes[0].lane_id, lane0);
    }

    #[test]
    fn narrow_join_wave_dedup_avoids_aliasing_distinct_sources_and_rolls_back() {
        let mut serving = crate::serve::tests::session_store_serving(16);
        serving.rank = 1;
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            3, 8,
        )));
        let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());
        let dup_digest = [0x5Au8; 16];
        let ann = NarrowJoinAnnouncement {
            lane_id: 101,
            owner_rank: 0,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(vec![1u32; 32]),
            prompt_blocks: Arc::from(vec![dup_digest, dup_digest]),
            sampling: ember_core::stage::Sampling::default(),
            budget: 8,
            eos_count: 0,
            penalties_active: false,
            is_mtp: true,
            grammar_mask: None,
            has_narrow_prefill: true,
            owner_local_prefix_len: 0,
            owner_local_snapshot_row: None,
            owner_local_prefix_pages: Vec::new(),
            owner_exact_resume: false,
        };
        let copies = vec![
            PeerPageCopy {
                lane_id: 101,
                src_rank: 0,
                dst_rank: 1,
                block_index: 0,
                src_page_id: 10,
                bytes: 64,
            },
            PeerPageCopy {
                lane_id: 101,
                src_rank: 0,
                dst_rank: 1,
                block_index: 1,
                src_page_id: 11,
                bytes: 64,
            },
        ];
        let mut dedup = NarrowJoinWaveDedup::default();
        let mut local_binds = Vec::new();
        let mut peer_copies = Vec::new();
        let mut pages = BTreeMap::new();
        let mut pinned = Vec::new();
        let mut fallback = 20u32;
        serving
            .plan_narrow_join_page_copies(
                &ann,
                &copies,
                &[],
                0,
                true,
                &mut dedup,
                NarrowJoinCopyLists {
                    local_copy_binds: &mut local_binds,
                    peer_copies: &mut peer_copies,
                    page_by_block: &mut pages,
                    mirror_pinned_blocks: &mut pinned,
                    fallback_page: &mut fallback,
                },
            )
            .expect("plan page copies");
        assert_eq!(peer_copies.len(), 2);
        assert_ne!(pages[&0].0, pages[&1].0);
        assert!(local_binds.is_empty());
        dedup.commit_assignment_copies();
        dedup.record_tx_snap_row(0, 9, 12);
        assert_eq!(dedup.tx_snap_row(0, 9), Some(12));
        dedup.clear_tx_snap_rows();
        assert_eq!(dedup.tx_snap_row(0, 9), None);

        serving.insert_mirror(
            &mut epoch,
            101,
            crate::serve::dp_ep_wave::dual_mode_step::LiveMirror {
                state_slot: 0,
                generation: 1,
                ids: Arc::new(vec![1u32; 32]),
                sampling: Default::default(),
                budget: 8,
                eos_count: 0,
                consumed_tokens: 32,
                pending_token: -1,
                pages: vec![pages[&0].0 as i32, pages[&1].0 as i32],
                page_leases: vec![None, None],
                pinned_blocks: pinned,
                prompt_blocks: Arc::clone(&ann.prompt_blocks),
                block_digests: vec![dup_digest, dup_digest],
                grammar_mask: None,
            },
        );
        dedup.record_inserted_mirror(101);
        assert_eq!(serving.peer_block_cache.lookup_page(dup_digest), Some(20));
        dedup.rollback_on_error(&mut serving, &mut epoch);
        assert!(!epoch.mirrors.contains_key(&101));
        assert_eq!(serving.peer_block_cache.lookup_page(dup_digest), None);
    }

    #[test]
    fn narrow_join_wave_dedup_skips_seeding_snapshot_aliased_pages() {
        let mut serving = crate::serve::tests::session_store_serving(16);
        serving.rank = 1;
        serving.snapshot_pages.push(20..21);
        let d0 = [0x11u8; 16];
        let d1 = [0x22u8; 16];
        let ann = NarrowJoinAnnouncement {
            lane_id: 202,
            owner_rank: 0,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(vec![2u32; 32]),
            prompt_blocks: Arc::from(vec![d0, d1]),
            sampling: ember_core::stage::Sampling::default(),
            budget: 8,
            eos_count: 0,
            penalties_active: false,
            is_mtp: true,
            grammar_mask: None,
            has_narrow_prefill: true,
            owner_local_prefix_len: 0,
            owner_local_snapshot_row: None,
            owner_local_prefix_pages: Vec::new(),
            owner_exact_resume: false,
        };
        let copies = vec![
            PeerPageCopy {
                lane_id: 202,
                src_rank: 0,
                dst_rank: 1,
                block_index: 0,
                src_page_id: 30,
                bytes: 64,
            },
            PeerPageCopy {
                lane_id: 202,
                src_rank: 0,
                dst_rank: 1,
                block_index: 1,
                src_page_id: 31,
                bytes: 64,
            },
        ];
        let mut dedup = NarrowJoinWaveDedup::default();
        let mut local_binds = Vec::new();
        let mut peer_copies = Vec::new();
        let mut pages = BTreeMap::new();
        let mut pinned = Vec::new();
        let mut fallback = 20u32;
        serving
            .plan_narrow_join_page_copies(
                &ann,
                &copies,
                &[],
                0,
                true,
                &mut dedup,
                NarrowJoinCopyLists {
                    local_copy_binds: &mut local_binds,
                    peer_copies: &mut peer_copies,
                    page_by_block: &mut pages,
                    mirror_pinned_blocks: &mut pinned,
                    fallback_page: &mut fallback,
                },
            )
            .expect("plan page copies");
        assert_eq!(pages[&0].0, 20);
        assert_eq!(pages[&1].0, 21);
        assert_eq!(serving.peer_block_cache.lookup_page(d0), None);
        assert_eq!(serving.peer_block_cache.lookup_page(d1), Some(21));
        assert_eq!(pinned, vec![PinnedBlockSource::PeerBlock(d1)]);
    }

    #[test]
    fn snapshot_alias_index_randomized_differential_parity() {
        // Frozen verbatim pre-change oracle: `ranges.iter().any(|r| r.contains(&pid))`
        // (commit 14482bb4, narrow_resume.rs:193-196).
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

        // Explicit edge cases: empty, degenerate ranges, boundary spans (4096, 65536, u32::MAX),
        // overlapping and adjacent ranges.
        #[allow(clippy::reversed_empty_ranges)]
        let edge_sets: Vec<Vec<std::ops::Range<u32>>> = vec![
            vec![],
            vec![0..0, 5..5, 10..2],
            vec![20..21],
            vec![100..104, 104..108, 102..110],
            vec![10..20, 4090..4106], // InlineBitset exact 4096 boundary
            vec![10..20, 4100..4107], // HeapBitset 4097
            vec![100..110, 65_600..65_636], // HeapBitset 65536
            vec![0..3, 70_000..70_010, (u32::MAX - 2)..u32::MAX],
        ];
        for ranges in &edge_sets {
            let idx = SnapshotAliasIndex::from_ranges(ranges);
            for probe in [
                0u32,
                1,
                2,
                3,
                5,
                10,
                19,
                20,
                21,
                100,
                104,
                109,
                110,
                4090,
                4105,
                4106,
                65_600,
                65_635,
                65_636,
                70_000,
                70_009,
                70_010,
                u32::MAX - 3,
                u32::MAX - 2,
                u32::MAX - 1,
                u32::MAX,
            ] {
                assert_eq!(
                    idx.contains(probe),
                    ranges.iter().any(|r| r.contains(&probe)),
                    "edge mismatch ranges={ranges:?} probe={probe}"
                );
            }
        }

        let mut rng = SplitMix64(0x9876_5432_10fe_dcba);
        for trial in 0..400usize {
            let n_ranges = (rng.next() % 24) as usize;
            let scale: u32 = match trial % 4 {
                0 => 500,
                1 => 4_000,
                2 => 60_000,
                _ => 500_000,
            };
            let base = (rng.next() % 1000) as u32;
            let mut ranges = Vec::with_capacity(n_ranges);
            for _ in 0..n_ranges {
                let s = base.wrapping_add((rng.next() as u32) % scale);
                let len = (rng.next() % 12) as u32;
                let e = s.saturating_add(len);
                ranges.push(s..e);
            }
            let idx = SnapshotAliasIndex::from_ranges(&ranges);
            for _ in 0..64 {
                let probe = if rng.next().is_multiple_of(3) && !ranges.is_empty() {
                    let r = &ranges[(rng.next() as usize) % ranges.len()];
                    r.start
                        .saturating_add((rng.next() % 16) as u32)
                        .saturating_sub(2)
                } else {
                    base.wrapping_add((rng.next() as u32) % (scale + 32))
                };
                assert_eq!(
                    idx.contains(probe),
                    ranges.iter().any(|r| r.contains(&probe)),
                    "randomized mismatch trial={trial} probe={probe}"
                );
            }
        }
    }

    /// Host-specific, non-gating CPU microbenchmark for `plan_narrow_join_page_copies`
    /// snapshot-alias checking across `B=256` hydrated blocks and `S=256` snapshot ranges.
    #[test]
    #[ignore = "host-specific non-gating CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_narrow_resume_plan_page_copies_ab() {
        const BLOCKS: usize = 256;
        let digests: Vec<[u8; 16]> = (0..BLOCKS)
            .map(|i| {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
                d
            })
            .collect();
        let ann = NarrowJoinAnnouncement {
            lane_id: 901,
            owner_rank: 0,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(vec![1u32; BLOCKS * 16]),
            prompt_blocks: Arc::from(digests),
            sampling: ember_core::stage::Sampling::default(),
            budget: 8,
            eos_count: 0,
            penalties_active: false,
            is_mtp: true,
            grammar_mask: None,
            has_narrow_prefill: true,
            owner_local_prefix_len: 0,
            owner_local_snapshot_row: None,
            owner_local_prefix_pages: Vec::new(),
            owner_exact_resume: false,
        };
        let copies: Vec<PeerPageCopy> = (0..BLOCKS)
            .map(|b| PeerPageCopy {
                lane_id: 901,
                src_rank: 0,
                dst_rank: 1,
                block_index: b,
                src_page_id: 1000 + b as u32,
                bytes: 64,
            })
            .collect();

        // Case 1: 256 dense snapshot_pages ranges (span <= 4096).
        let mut serving_dense = crate::serve::tests::session_store_serving(16);
        serving_dense.rank = 1;
        serving_dense.snapshot_pages = (0..256u32).map(|i| (i * 8)..(i * 8 + 2)).collect();
        let t0 = Instant::now();
        let mut crc_dense = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..800 {
            let _ = std::mem::take(&mut serving_dense.peer_block_cache);
            let mut dedup = NarrowJoinWaveDedup::default();
            let mut local_binds = Vec::new();
            let mut peer_copies = Vec::new();
            let mut pages = BTreeMap::new();
            let mut pinned = Vec::new();
            let mut fallback = 0u32;
            serving_dense
                .plan_narrow_join_page_copies(
                    &ann,
                    &copies,
                    &[],
                    0,
                    true,
                    &mut dedup,
                    NarrowJoinCopyLists {
                        local_copy_binds: &mut local_binds,
                        peer_copies: &mut peer_copies,
                        page_by_block: &mut pages,
                        mirror_pinned_blocks: &mut pinned,
                        fallback_page: &mut fallback,
                    },
                )
                .unwrap();
            crc_dense = crc_dense.wrapping_mul(0x1000_0000_01b3)
                ^ ((pinned.len() as u64) << 16 | (pages.len() as u64));
        }
        let dense_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH plan_page_copies_dense_s256: {dense_ms:.3} ms (800 iters, crc=0x{crc_dense:016x})"
        );

        // Case 2: 256 wide-span snapshot_pages ranges (span > 65536).
        let mut serving_wide = crate::serve::tests::session_store_serving(16);
        serving_wide.rank = 1;
        serving_wide.snapshot_pages = (0..256u32)
            .map(|i| {
                let start = if i.is_multiple_of(2) {
                    i * 2
                } else {
                    100_000 + i * 300
                };
                start..(start + 2)
            })
            .collect();
        let t1 = Instant::now();
        let mut crc_wide = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..800 {
            let _ = std::mem::take(&mut serving_wide.peer_block_cache);
            let mut dedup = NarrowJoinWaveDedup::default();
            let mut local_binds = Vec::new();
            let mut peer_copies = Vec::new();
            let mut pages = BTreeMap::new();
            let mut pinned = Vec::new();
            let mut fallback = 0u32;
            serving_wide
                .plan_narrow_join_page_copies(
                    &ann,
                    &copies,
                    &[],
                    0,
                    true,
                    &mut dedup,
                    NarrowJoinCopyLists {
                        local_copy_binds: &mut local_binds,
                        peer_copies: &mut peer_copies,
                        page_by_block: &mut pages,
                        mirror_pinned_blocks: &mut pinned,
                        fallback_page: &mut fallback,
                    },
                )
                .unwrap();
            crc_wide = crc_wide.wrapping_mul(0x1000_0000_01b3)
                ^ ((pinned.len() as u64) << 16 | (pages.len() as u64));
        }
        let wide_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH plan_page_copies_wide_s256: {wide_ms:.3} ms (800 iters, crc=0x{crc_wide:016x})"
        );
    }

    /// Mirrors `primer-1/2/3` (`p=1334`, cross-rank hydrated `1280` from Rank 1):
    /// a cold follower rank hydrating a whole-page partial prefix (`64 < 80`)
    /// retains `64` locally in `self.cached` with an exact Cacheguard writer
    /// stamp, chains prompt-end `80` onto `64` with zero duplicate KV pages,
    /// closes its prefix ticket with zero hook faults, and serves a later
    /// Turn-2 request diverging at token 64 as a local 64-token hit.
    #[test]
    fn partial_cross_rank_hydration_retains_prefix_locally_chains_prompt_end_and_serves_turn2_hit()
    {
        use crate::dual_mode::live::NarrowJoinAssignment;
        use crate::dual_mode::CheckpointHydrationPlan;

        let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
        let contract = ember_core::ParallelismContract::dp_ep(
            2,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP-EP contract")
        .with_dp_ep_narrow_lanes(4)
        .expect("narrow lanes");
        world
            .install_parallelism(contract)
            .expect("install DP-EP parallelism");
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 4,
        )));
        let page_tokens = 16usize;
        let prompt: Vec<u32> = (0..80u32).map(|i| 1_200 + i).collect(); // 64 hydrated + 16 suffix
        let chain = BlockChain::new(page_tokens, [0u8; 32], &prompt);
        let lane_id = dual_mode_lane_id(1, 501);
        let assignment = NarrowJoinAssignment {
            announcement: NarrowJoinAnnouncement {
                lane_id,
                owner_rank: 1,
                owner_local_slot: 0,
                generation: 1,
                prompt_tokens: Arc::new(prompt.clone()),
                prompt_blocks: Arc::from(chain.hashes().to_vec().into_boxed_slice()),
                owner_local_prefix_len: 0,
                owner_local_snapshot_row: None,
                owner_local_prefix_pages: Vec::new(),
                owner_exact_resume: false,
                sampling: ember_core::stage::Sampling::default(),
                budget: 32,
                eos_count: 1,
                penalties_active: false,
                is_mtp: true,
                has_narrow_prefill: true,
                grammar_mask: None,
            },
            narrow_slot: 1,
            narrow_generation: 5,
            hydration: Some(CheckpointHydrationPlan {
                checkpoint_id: lane_id,
                source_rank: 0,
                hit_blocks: 4,
                hit_tokens: 64,
                prefix_reused_pages: 0,
                cached_page_binds: Vec::new(),
                page_copies: (0..4)
                    .map(|b| PeerPageCopy {
                        lane_id,
                        src_rank: 0,
                        dst_rank: 1,
                        block_index: b,
                        src_page_id: (b + 1) as u32,
                        bytes: 64,
                    })
                    .collect(),
                snapshot_copies: 1,
                total_bytes: 512,
                bottleneck_bytes: 512,
                estimated_us: 10,
            }),
            hydration_src_snapshot_row: Some(9),
        };

        let make_serving = |rank: usize| {
            let mut s = crate::serve::sim4::sim::sim_serving(
                &crate::serve::sim4::sim::SimConfig {
                    page_tokens,
                    mtp: true,
                    ..Default::default()
                },
                rank,
                &world,
            );
            s.generation = 1;
            s.page_tokens = page_tokens;
            s.max_batch = 4;
            s.state_block_rows = 1;
            s.slot_lo = 9;
            s.slot_hi = 15;
            s.snapshot_row_lo = 9;
            s.next_slot = 9;
            s.prefix_cache = true;
            s.session_cache = true;
            s.exact_resume = true;
            s.exact_continue = true;
            s.reply_continue = true;
            for (name, kind) in [
                ("resume1", crate::contract_stage::kind::RESUME),
                ("narrow-prefill256", crate::contract_stage::kind::PREFILL),
                (
                    "narrow-terminal_prefill256",
                    crate::contract_stage::kind::TERMINAL_PREFILL,
                ),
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
        };

        std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let mut s0 = make_serving(0);
                s0.cached.push_back(crate::serve::CachedPrefix {
                    key: crate::prefix_cache::PackageIdentity::new(
                        crate::prefix_cache::PrefixIdentity {
                            tokens: prompt[..64].to_vec(),
                            render: crate::prefix_cache::RenderIdentity {
                                style: 0,
                                thinking: false,
                            },
                            images: Vec::new(),
                            page_tokens: page_tokens as u32,
                        },
                    ),
                    slot: 9,
                    page_base: 0,
                    stored_pages: 4,
                    page_count: 4,
                    pages: vec![1, 2, 3, 4],
                    lease: None,
                    snapshot_pages: 0..0,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                    poisoned: false,
                    last_used: 1,
                    last_active_ms: 0,
                    seq: 1,
                    arm: crate::prefix_cache::StateArm::Speculative,
                    writer: None,
                    chain: None,
                    link: None,
                    host_origin: None,
                });
                let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                let mut lives0 = Vec::new();
                s0.apply_narrow_joins(&mut e0, std::slice::from_ref(&assignment), &mut lives0)
                    .expect("rank 0 apply_narrow_joins");
            });
            let h1 = scope.spawn(|| {
                let mut s1 = make_serving(1);
                let pool = s1.kv_pool.as_ref().expect("kv_pool").clone();
                let (conn, _client) = crate::serve::tests::deferred_pair();
                let mut live1 = crate::serve::tests::test_live(conn);
                live1.lane_uid = 501;
                live1.slot = 0;
                live1.state_slot = s1.live_state_slot(0);
                live1.ids = Arc::new(prompt.clone());
                live1.budget = 32;
                live1.sampling = ember_core::stage::Sampling {
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    ..Default::default()
                };
                live1.session_boundary = 64;
                live1.exact_end_ok = true;
                live1.cold_reply_head = true;
                live1.resume = crate::contract_stage::Resume {
                    generation: 1,
                    prefix_len: 0,
                    prefix_slot: 0,
                    snapshot_slot: 10,
                    page_base: 0,
                };
                s1.reserved_snapshots.insert(10);
                let lease = pool.lease(5).expect("lease 5 prompt pages");
                live1.pages = lease.pages().iter().map(|&p| p as i32).collect();
                live1.pool_lease = Some(lease);
                live1.prefix_ticket = Some(s1.prefix_hook.grant_fresh());

                let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                let mut lives1 = vec![live1];
                s1.apply_narrow_joins(&mut e1, std::slice::from_ref(&assignment), &mut lives1)
                    .expect("rank 1 apply_narrow_joins");

                let lane = &mut lives1[0];
                let hyd_slot = lane.resume.prefix_slot;
                assert_ne!(
                    hyd_slot, 10,
                    "retained hydrated row must differ from lane snapshot_slot"
                );
                assert_eq!(lane.resume.prefix_len, 64);
                assert_eq!(lane.reported_cached_tokens(), 64);
                assert_eq!(
                    lane.cache_boundary, 0,
                    "unwritten slot 10 boundary must remain 0"
                );
                assert_eq!(
                    pool.in_use(),
                    5,
                    "retaining 64 tokens locally must transfer 4 pages with zero duplication"
                );
                let hyd_entry = s1
                    .cached
                    .iter()
                    .find(|e| e.slot == hyd_slot)
                    .expect("hydrated 64-token entry must be resident");
                assert_eq!(hyd_entry.key.span(), 64);
                assert_eq!(hyd_entry.writer, Some((lane.slot, lane.resume.generation)));
                assert!(
                    hyd_entry.in_use,
                    "hydrated parent must be reader-pinned during prefill"
                );

                // Finish suffix prefill + trailing `snapshot1(80 -> 10)` and publish.
                let _ = lane.mtp_prefill.take();
                lane.cache_boundary = prompt.len();
                lane.state_arm = crate::prefix_cache::StateArm::Speculative;
                assert!(s1.publish_early_prefill_prefix(lane));
                assert_eq!(lane.early_prefix_slot, Some(10));
                s1.publish_lane_prefix(lane);
                drop(lives1);

                // Both `64` (parent) and `80` (child) must stay resident, unpinned,
                // sharing pages 0..4 with 0 duplicate KV pages and 0 hook faults!
                assert_eq!(s1.prefix_hook.metrics().hook_faults, 0);
                assert!(s1.reserved_snapshots.is_empty());
                assert_eq!(
                    pool.in_use(),
                    5,
                    "chained 64 -> 80 must occupy exactly 5 KV pages total"
                );
                let child = s1
                    .cached
                    .iter()
                    .find(|e| e.slot == 10)
                    .expect("prompt-end 80 entry");
                assert_eq!(child.key.span(), 80);
                assert_eq!(child.parent_slot(), Some(hyd_slot));
                assert!(!child.in_use);
                let parent = s1
                    .cached
                    .iter()
                    .find(|e| e.slot == hyd_slot)
                    .expect("retained 64 parent entry");
                assert!(!parent.in_use);

                // Turn-2 prompt sharing `0..64` and diverging at token 64 hits `64` locally!
                let mut turn2 = prompt[..64].to_vec();
                turn2.extend((0..32u32).map(|i| 9_000 + i));
                let matched = s1.cached.iter().find(|e| {
                    !e.poisoned
                        && e.key.span() <= turn2.len()
                        && turn2.starts_with(e.key.prefix.tokens.as_slice())
                });
                assert_eq!(
                    matched.map(|e| (e.slot, e.key.span())),
                    Some((hyd_slot, 64)),
                    "Turn-2 diverging after 64 must match retained hydrated prefix locally"
                );
            });
            h0.join().expect("rank 0");
            h1.join().expect("rank 1");
        });
    }

    #[test]
    fn partial_cross_rank_hydration_dedups_same_wave_and_skips_when_ring_full() {
        let mut s = crate::serve::tests::session_store_serving(16);
        let pool = ember_core::PagePool::new(32);
        s.kv_pool = Some(pool.clone());
        s.max_batch = 4;
        s.state_block_rows = 1;
        s.slot_lo = 9;
        s.slot_hi = 11;
        s.snapshot_row_lo = 9;
        s.prefix_cache = true;
        s.session_cache = true;
        s.exact_resume = true;
        s.exact_continue = true;
        if !s
            .contracts
            .model
            .graphs
            .iter()
            .any(|g| g.kind == crate::contract_stage::kind::SNAPSHOT)
        {
            s.contracts.model.graphs.push(ember_core::GraphContract {
                name: "snapshot1".to_string(),
                kind: crate::contract_stage::kind::SNAPSHOT,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
        }
        let prompt: Vec<u32> = (0..80u32).map(|i| 2_000 + i).collect();

        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.ids = Arc::new(prompt);
        lane.session_boundary = 64;
        lane.state_arm = crate::prefix_cache::StateArm::Speculative;
        lane.resume = crate::contract_stage::Resume {
            generation: 1,
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 10,
            page_base: 0,
        };
        s.reserved_snapshots.insert(10);
        let lease = pool.lease(5).expect("lease 5 pages");
        lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
        lane.pool_lease = Some(lease);

        let mut wave_retained = HashSet::new();
        // First cold lane allocates free slot 11 (skipping transfer row 9 and snapshot_slot 10).
        let first = s.try_alloc_hydrated_partial_prefix_snapshot_slot(
            &lane,
            1,
            9,
            None,
            64,
            Some(16),
            &mut wave_retained,
        );
        assert_eq!(first, Some(11));
        assert!(s.reserved_snapshots.contains(&11));

        // Second lane in the same wave with identical prefix deduplicates to None.
        let dup = s.try_alloc_hydrated_partial_prefix_snapshot_slot(
            &lane,
            2,
            9,
            None,
            64,
            Some(16),
            &mut wave_retained,
        );
        assert_eq!(dup, None);

        // Distinct prefix when no free ring row remains (9=prefix_slot, 10=snap, 11=reserved)
        // gracefully returns None without evicting.
        let mut other_wave = HashSet::new();
        let full = s.try_alloc_hydrated_partial_prefix_snapshot_slot(
            &lane,
            2,
            9,
            None,
            64,
            Some(16),
            &mut other_wave,
        );
        assert_eq!(full, None);
        s.reserved_snapshots.remove(&11);
        s.reserved_snapshots.remove(&10);
    }
}
