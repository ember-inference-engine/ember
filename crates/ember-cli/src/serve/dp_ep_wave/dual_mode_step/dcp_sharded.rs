//! Per-rank execution of Row 8 CP sharded-KV decode (`CP4-EP4` / `CP2-EP4`,
//! `--dp-ep-cp-sharded-kv-decode`, `Refs #2479`) inside `handle_dp_ep_wave`.
//!
//! Keeps `dual_mode_step.rs` comfortably under the 5,000-line file-size limit
//! while cleanly encapsulating:
//! 1. Building the static `CpShardedKvGraphMenu` (`cp4_decode*`,
//!    `cp4_speculative*x1`, `cp4_packed-proposal*` + `cp4_packed-verify*`).
//! 2. Zero-copy `0 ms` replicated -> `1 / W` sharded-KV entry
//!    (`apply_enter_sharded_kv_decode`), immediately releasing `(W - 1) / W`
//!    KV VRAM pages back to each rank's `PagePool`.
//! 3. Owner-only decode page growth (`grow_sharded_kv_pages`), allocating 1
//!    VRAM page strictly on rank `g % W` and `0` pages on the other `W - 1`
//!    ranks.
//! 4. Zero-recompute BAR1 P2P reassembly (`apply_reassemble_sharded_kv`),
//!    restoring canonical `[0..P)` page tables on `owner_rank` (before
//!    `WidenImmediate`) or all `W` ranks (before unsharded Narrow fallback)
//!    with a post-DMA world barrier before followers release shard pages.

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};

use super::super::parse_prefill_capacity;
use super::narrow_split_proposal_matches_verify;
use super::transfer_index::SnapshotPageAliasIndex;
use super::{
    dual_mode_lane_id, narrow_lookahead_tokens, run_peer_copy_op, DualModeEpochState, Live,
    LiveMirror, Serving,
};
use crate::dual_mode::live::NarrowSplitMenuEntry;
use crate::dual_mode::sharded_kv::{
    sharded_kv_min_context_tokens_for_package, sharded_local_col, sharded_local_page_count,
    sharded_logical_page, sharded_page_owner, CpShardedKvGraphMenu, ShardedKvLanePages,
    ShardedKvPageExchangeReport, ShardedKvReassemblyDoneReport,
};
use crate::dual_mode::transfer::{coalesce_peer_page_copies, ResolvedPageCopy};

/// Per-rank sharded-KV metadata tracked in [`DualModeEpochState::sharded_kv_lanes`]
/// while a lane is actively decoding under `owner(g) = g % group_size`.
#[derive(Debug)]
pub(in crate::serve) struct ShardedKvLaneState {
    pub(in crate::serve) owner_rank: usize,
    pub(in crate::serve) group_size: usize,
    /// Total canonical logical pages represented across all `W` ranks (`>= group_size`).
    /// This rank's `pages` vector holds exactly
    /// `sharded_local_page_count(logical_pages, group_size, self.rank)` entries.
    pub(in crate::serve) logical_pages: usize,
    /// Leading logical pages (`0..shared_prefix_logical_pages`) backed by
    /// `SessionCache` rather than `lane.pool_lease` on `owner_rank`, saved in
    /// canonical order so BAR1 P2P reassembly avoids re-copying cached prefix
    /// pages and reconstructs exact `lane.pages` + `lane.pool_lease`.
    pub(in crate::serve) saved_owner_shared_prefix: Vec<i32>,
}

/// Locate an owned lane named by a world-agreed [`DualModeStepDecision`],
/// preferring a live (`!l.done`) entry and falling back to an un-swept
/// client-cancelled (`l.done && l.gone`) entry whose KV pages and leases remain
/// resident until the next sweep.
#[inline]
pub(super) fn find_owned_lane_for_agreed_step(
    rank: usize,
    lives: &[Live],
    lane_id: u64,
) -> Option<&Live> {
    let mut gone_fallback = None;
    for lane in lives {
        if dual_mode_lane_id(rank, lane.lane_uid) == lane_id {
            if !lane.done {
                return Some(lane);
            }
            if lane.gone && gone_fallback.is_none() {
                gone_fallback = Some(lane);
            }
        }
    }
    gone_fallback
}

/// Mutable twin of [`find_owned_lane_for_agreed_step`].
#[inline]
pub(super) fn find_owned_lane_mut_for_agreed_step(
    rank: usize,
    lives: &mut [Live],
    lane_id: u64,
) -> Option<&mut Live> {
    let idx = lives
        .iter()
        .position(|l| !l.done && dual_mode_lane_id(rank, l.lane_uid) == lane_id)
        .or_else(|| {
            lives
                .iter()
                .position(|l| l.done && l.gone && dual_mode_lane_id(rank, l.lane_uid) == lane_id)
        })?;
    Some(&mut lives[idx])
}

/// Build a `lane_id -> lives index` map for a world-agreed decision, preferring
/// live (`!l.done`) entries and falling back to un-swept client-cancelled
/// (`l.done && l.gone`) entries.
pub(super) fn build_agreed_live_index(rank: usize, lives: &[Live]) -> super::FastU64Map<usize> {
    let mut map = super::fast_u64_map(lives.len());
    for (idx, lane) in lives.iter().enumerate() {
        if !lane.done || lane.gone {
            let lid = dual_mode_lane_id(rank, lane.lane_uid);
            if !lane.done {
                map.insert(lid, idx);
            } else {
                map.entry(lid).or_insert(idx);
            }
        }
    }
    map
}

impl Serving {
    /// Resolve the speculative catalog governing `graph` (`cp_decode_mtp_catalog`
    /// for `cp{2,4}_*` graphs, `narrow_mtp_catalog` for `narrow-*` graphs).
    #[inline]
    pub(super) fn narrow_catalog_for(
        &self,
        graph: &str,
    ) -> Option<&crate::mtp_serve::SpeculativeCatalog> {
        if ember_core::is_cp_decode_graph_name(graph) {
            self.cp_decode_mtp_catalog.as_ref()
        } else {
            self.narrow_mtp_catalog.as_ref()
        }
    }

    /// Build the static `cp{G}_*` sharded-KV decode graph menu from this boot's
    /// signed `ParallelismContract`, `cp_decode_mtp_catalog`, and model graphs.
    pub(in crate::serve) fn build_cp_sharded_kv_menu(
        &self,
        world_size: usize,
    ) -> Option<CpShardedKvGraphMenu> {
        let cp_contract = self.rank_world_ref().and_then(|w| {
            let p = w.parallelism();
            p.supports_cp_sharded_kv_decode()
                .then_some(p.cp_sharded_kv_decode)
                .flatten()
        })?;
        if cp_contract.group_size != world_size {
            return None;
        }
        let group_size = cp_contract.group_size;
        let capacities = cp_contract.capacities();
        let enabled = true;
        let sa_extended = crate::serve::phase_metrics::sa_tail_boot_supported(
            self.s.staging.sa_extension.is_some(),
            self.mtp_catalog
                .as_ref()
                .map_or(0, |c| c.sa_extension_depth()),
            self.narrow_mtp_catalog
                .as_ref()
                .map_or(0, |c| c.sa_extension_depth()),
            self.cp_decode_mtp_catalog
                .as_ref()
                .map_or(0, |c| c.sa_extension_depth()),
        );
        let min_context_tokens = sharded_kv_min_context_tokens_for_package(
            group_size,
            self.page_tokens.max(1),
            sa_extended,
        );

        let mut split_pairs = Vec::new();
        let mut width1_graphs = Vec::new();
        if let Some(cat) = self.cp_decode_mtp_catalog.as_ref() {
            let plan = self.s.session.as_ref().map(|s| &s.plan);
            #[cfg(test)]
            let plan = self.plan_override.as_ref().or(plan);
            let split_requires_packed_mask = plan.is_some_and(|plan| {
                plan.buffers
                    .iter()
                    .any(|buffer| buffer.name == "packed_grammar_mask")
            });
            let allow_split = self.packed_masks.is_some() || !split_requires_packed_mask;
            let max_packed = self.mtp_policy.max_verification_tokens;
            if allow_split {
                for verify in cat.split_verifiers() {
                    if max_packed > 0 && verify.graph.packed > max_packed {
                        continue;
                    }
                    if let Some(proposal) = cat
                        .split_proposals()
                        .iter()
                        .find(|p| narrow_split_proposal_matches_verify(p.graph, verify.graph))
                    {
                        split_pairs.push(NarrowSplitMenuEntry {
                            batch: verify.graph.batch,
                            proposal_width: proposal.graph.width,
                            width: verify.graph.width,
                            drafts: verify.graph.drafts,
                            packed: verify.graph.packed,
                            proposal_graph: proposal.name.clone(),
                            verify_graph: verify.name.clone(),
                        });
                    }
                }
            }
            for g in cat.graphs() {
                if g.graph.width == 1 {
                    width1_graphs.push((g.graph.batch, g.name.clone()));
                }
            }
        }
        let mut dense_graphs = Vec::new();
        for g in &self.contracts.model.graphs {
            let Some((g_size, tail)) = ember_core::strip_cp_decode_graph_prefix(&g.name) else {
                continue;
            };
            if g_size != group_size {
                continue;
            }
            if g.kind == crate::contract_stage::kind::DECODE {
                let width = crate::decode_batch::graph_width(tail)
                    .map_or_else(|| parse_prefill_capacity(tail), |w| w as usize);
                if width > 0 {
                    dense_graphs.push((width, g.name.clone()));
                }
            }
        }
        dense_graphs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        width1_graphs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        Some(CpShardedKvGraphMenu {
            enabled,
            group_size,
            capacities,
            min_context_tokens,
            single_rank_page_table_width: usize::try_from(self.page_table_reach).unwrap_or(0),
            split_pairs,
            width1_graphs,
            dense_graphs,
        })
    }

    /// Whether the Narrow speculative catalog can execute `lane`'s sampling
    /// parameters unchanged.
    ///
    /// On DP4-EP4 + Narrow TP4 packages, Wide (`self.mtp_catalog`) uses
    /// gathered logits (`SpecSampler::GatheredLogits`) while Narrow TP4
    /// (`self.narrow_mtp_catalog`) uses vocabulary-parallel verification
    /// (`SpecSampler::VocabularyUnfiltered`), whose `_score_tiles` rejects
    /// `0 < top_k < vocab` (including `--greedy` and client `temperature: 0`
    /// via `make_greedy()`), `top_p != 1.0`, and `min_p != 0.0` with device
    /// `INVALID_DISTRIBUTION` (`device error 1`). Non-speculative lanes
    /// (`mtp.is_none() && mtp_prefill.is_none()`) never execute the Narrow
    /// speculative verifier and return `true`.
    #[must_use]
    pub(super) fn narrow_mtp_lane_sampling_supported(&self, lane: &Live) -> bool {
        if lane.mtp.is_none() && lane.mtp_prefill.is_none() {
            return true;
        }
        self.narrow_mtp_catalog.as_ref().is_none_or(|cat| {
            cat.supports_sampling(&lane.sampling, self.contracts.model.vocabulary)
        })
    }

    /// True when any live owned speculative lane on this rank carries sampling
    /// parameters unsupported by `self.cp_decode_mtp_catalog` (e.g. a
    /// `SpecSampler::VocabularyUnfiltered` CP4 sharded-KV verifier seeing
    /// `--greedy` / `top_k in (0, vocab)` / `top_p != 1.0` / `min_p != 0.0`).
    #[must_use]
    pub(super) fn any_narrow_lane_blocks_cp_sharded_kv_sampling(&self, lives: &[Live]) -> bool {
        let Some(cat) = self.cp_decode_mtp_catalog.as_ref() else {
            return false;
        };
        let vocab = self.contracts.model.vocabulary;
        lives.iter().any(|l| {
            !l.done
                && !l.host_return_pending()
                && (l.mtp.is_some() || l.mtp_prefill.is_some())
                && !cat.supports_sampling(&l.sampling, vocab)
        })
    }

    /// True when any live lane or mirror on this rank blocks CP sharded-KV
    /// decode entry (either sampling parameters unsupported by
    /// `self.cp_decode_mtp_catalog` or Host-VMM pages), reusing the caller's
    /// already-fetched `(host_vmm_in_use, vram_limit)` to avoid an extra
    /// `PagePool` lock and skipping the `O(B * pages)` page-table scan whenever
    /// zero Host-VMM pages are leased on this rank.
    #[must_use]
    pub(super) fn any_narrow_lane_blocks_sharded_kv_with_vmm(
        &self,
        host_vmm_in_use: usize,
        vram_limit: Option<u32>,
        epoch: &DualModeEpochState,
        lives: &[Live],
    ) -> bool {
        self.any_narrow_lane_blocks_cp_sharded_kv_sampling(lives)
            || (host_vmm_in_use > 0
                && vram_limit.is_some_and(|limit| {
                    Self::any_narrow_lane_has_host_vmm_pages_with_limit(limit, epoch, lives)
                }))
    }

    /// True when Two-Tier Host-VMM is active and any live owned Narrow lane or
    /// follower mirror on this rank currently holds a Host-tier KV page
    /// (`pid >= vram_limit`), which must not enter BAR1-only CP sharded-KV
    /// decode. Fast `false` when no Host-VMM tier is configured or zero
    /// Host-VMM pages are currently leased on this rank.
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(super) fn any_narrow_lane_has_host_vmm_pages(
        &self,
        epoch: &DualModeEpochState,
        lives: &[Live],
    ) -> bool {
        let Some(pool) = self.kv_pool.as_ref().filter(|p| p.has_host_vmm_tier()) else {
            return false;
        };
        let Ok(vram_limit) = u32::try_from(pool.vram_boundary()) else {
            return false;
        };
        if pool.tier_stats().host_vmm_in_use == 0 {
            return false;
        }
        Self::any_narrow_lane_has_host_vmm_pages_with_limit(vram_limit, epoch, lives)
    }

    /// Page-table scan helper for [`Self::any_narrow_lane_has_host_vmm_pages`]
    /// when the caller has already established `host_vmm_in_use > 0` and
    /// `vram_limit`.
    #[must_use]
    pub(super) fn any_narrow_lane_has_host_vmm_pages_with_limit(
        vram_limit: u32,
        epoch: &DualModeEpochState,
        lives: &[Live],
    ) -> bool {
        let has_host_page =
            |pages: &[i32]| pages.iter().any(|&p| p >= 0 && (p as u32) >= vram_limit);
        lives
            .iter()
            .any(|l| !l.done && !l.host_return_pending() && has_host_page(&l.pages))
            || epoch.mirrors.values().any(|m| has_host_page(&m.pages))
    }

    /// Execute `DualModeStepDecision::EnterShardedKvDecode`: zero-copy `0 ms`
    /// transition from replicated Narrow KV pages to `1 / W` page-striped KV
    /// (`owner(g) = g % group_size`) over the world-agreed canonical page count
    /// `canonical_logical_pages` per lane, immediately releasing all non-owned
    /// and excess unpopulated lookahead/quantum tail pages back to `kv_pool`.
    pub(super) fn apply_enter_sharded_kv_decode(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        group_size: usize,
        entries: &[(u64, usize)],
    ) -> Result<()> {
        ensure!(
            group_size >= 2 && self.rank < group_size,
            "invalid sharded-KV group_size {group_size} for rank {}",
            self.rank
        );
        self.wave_resident.invalidate();
        let vram_limit = self.vmm_vram_page_limit();
        let mut total_freed = 0u64;
        let mut entered_count = 0u64;

        for &(lane_id, target_logical) in entries {
            if epoch.sharded_kv_lanes.contains_key(&lane_id) {
                continue;
            }
            let canonical_logical = target_logical.max(group_size);
            if let Some(lane) = find_owned_lane_mut_for_agreed_step(self.rank, lives, lane_id) {
                let cur_pages = lane.pages.len();
                ensure!(
                    cur_pages >= canonical_logical,
                    "rank {} owned lane {lane_id:#x} has only {cur_pages} page(s), \
                     fewer than canonical sharded entry pages {canonical_logical}",
                    self.rank
                );
                if let Some(lim) = vram_limit {
                    ensure!(
                        lane.pages
                            .iter()
                            .take(canonical_logical)
                            .all(|&p| p < 0 || (p as u32) < lim),
                        "rank {} owned lane {lane_id:#x} holds Host-VMM page >= vram_limit {lim}; \
                         refusing BAR1-only CP sharded-KV entry",
                        self.rank
                    );
                }
                let leased_len = lane
                    .pool_lease
                    .as_ref()
                    .map_or(0, ember_core::PageLease::len);
                let shared_prefix = cur_pages.saturating_sub(leased_len);
                let kept_shared_prefix = shared_prefix.min(canonical_logical);
                let saved_owner_shared_prefix = lane.pages[..kept_shared_prefix].to_vec();

                // Verify pool_lease 1:1 alignment with `lane.pages[shared_prefix..]`
                // before partitioning so we never release an unowned or misindexed page.
                // Also drops any excess unpopulated lookahead/quantum tail pages
                // (`g >= canonical_logical`) so all `W` ranks start at the exact
                // same `logical_pages == canonical_logical`.
                if let Some(lease) = lane.pool_lease.as_mut() {
                    let tail_slice = &lane.pages[shared_prefix..];
                    ensure!(
                        lease.len() == tail_slice.len()
                            && lease
                                .pages()
                                .iter()
                                .zip(tail_slice.iter())
                                .all(|(&lp, &p)| i32::try_from(lp).ok() == Some(p)),
                        "rank {} owned lane {lane_id:#x} pool_lease out of sync with lane.pages \
                         before sharded-KV entry",
                        self.rank
                    );
                    let rank = self.rank;
                    let dropped = lease
                        .partition_by_index(|tail_idx, _| {
                            let g = shared_prefix + tail_idx;
                            g < canonical_logical && sharded_page_owner(g, group_size) == rank
                        })
                        .context("partitioning owned PageLease for sharded-KV decode")?;
                    let freed = dropped.len() as u64;
                    if !dropped.is_empty() {
                        self.release_leased_pages(dropped);
                    }
                    total_freed = total_freed.saturating_add(freed);
                } else {
                    let kept_count =
                        sharded_local_page_count(canonical_logical, group_size, self.rank);
                    total_freed =
                        total_freed.saturating_add((cur_pages.saturating_sub(kept_count)) as u64);
                }

                let mut local_pages = Vec::with_capacity(sharded_local_page_count(
                    canonical_logical,
                    group_size,
                    self.rank,
                ));
                for (g, &pid) in lane.pages.iter().enumerate().take(canonical_logical) {
                    if sharded_page_owner(g, group_size) == self.rank {
                        local_pages.push(pid);
                    }
                }
                lane.pages = local_pages;
                lane.sharded_kv_active = true;
                epoch.sharded_kv_lanes.insert(
                    lane_id,
                    ShardedKvLaneState {
                        owner_rank: self.rank,
                        group_size,
                        logical_pages: canonical_logical,
                        saved_owner_shared_prefix,
                    },
                );
                entered_count = entered_count.saturating_add(1);
            } else if let Some(mirror) = epoch.mirrors.get_mut(&lane_id) {
                let cur_pages = mirror.pages.len();
                ensure!(
                    cur_pages >= canonical_logical,
                    "rank {} follower mirror {lane_id:#x} has only {cur_pages} page(s), \
                     fewer than canonical sharded entry pages {canonical_logical}",
                    self.rank
                );
                if let Some(lim) = vram_limit {
                    ensure!(
                        mirror
                            .pages
                            .iter()
                            .take(canonical_logical)
                            .all(|&p| p < 0 || (p as u32) < lim),
                        "rank {} follower mirror {lane_id:#x} holds Host-VMM page >= vram_limit {lim}; \
                         refusing BAR1-only CP sharded-KV entry",
                        self.rank
                    );
                }
                let owner_rank = ((lane_id >> 48) & 0xffff) as usize;
                let kept_cap = sharded_local_page_count(canonical_logical, group_size, self.rank);
                let mut local_pages = Vec::with_capacity(kept_cap);
                let mut local_leases = Vec::with_capacity(kept_cap);
                let mut to_release = Vec::new();
                let old_pages = std::mem::take(&mut mirror.pages);
                let mut old_leases = std::mem::take(&mut mirror.page_leases);
                old_leases.resize_with(old_pages.len(), || None);
                for (g, (pid, lease)) in old_pages.into_iter().zip(old_leases).enumerate() {
                    if g < canonical_logical && sharded_page_owner(g, group_size) == self.rank {
                        local_pages.push(pid);
                        local_leases.push(lease);
                    } else if let Some(l) = lease {
                        total_freed = total_freed.saturating_add(l.len() as u64);
                        to_release.push(l);
                    } else {
                        total_freed = total_freed.saturating_add(1);
                    }
                }
                mirror.pages = local_pages;
                mirror.page_leases = local_leases;
                for lease in to_release {
                    self.release_leased_pages(lease);
                }
                epoch.sharded_kv_lanes.insert(
                    lane_id,
                    ShardedKvLaneState {
                        owner_rank,
                        group_size,
                        logical_pages: canonical_logical,
                        saved_owner_shared_prefix: Vec::new(),
                    },
                );
                entered_count = entered_count.saturating_add(1);
            } else {
                bail!(
                    "rank {} missing lane/mirror {lane_id:#x} during EnterShardedKvDecode",
                    self.rank
                );
            }
        }

        if self.rank == 0 {
            let ids: Vec<u64> = entries.iter().map(|&(id, _)| id).collect();
            epoch.dual_mode.cp_sharded_kv().mark_entered(&ids);
        }
        epoch
            .dual_mode
            .cp_sharded_kv()
            .record_entry_freed_pages(if self.rank == 0 { entered_count } else { 0 }, total_freed);
        Ok(())
    }

    /// Gracefully retire sharded-KV lanes that hit VRAM page exhaustion on any
    /// rank (`finish_reason = "length"`, `kv_pool_pages_exhausted`), harvesting
    /// follower shards under global digests without triggering an OOM-widen crash.
    pub(super) fn apply_retire_sharded_kv_oom(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        lane_ids: &[u64],
        first_error: &mut Option<anyhow::Error>,
    ) {
        self.wave_resident.invalidate();
        let mut alias_index = None;
        let mut swept_owned = false;
        for &lane_id in lane_ids {
            if let Some(lane) = find_owned_lane_mut_for_agreed_step(self.rank, lives, lane_id) {
                if !lane.done {
                    lane.done = true;
                    lane.stopped = false;
                    lane.finish_detail = Some("kv_pool_pages_exhausted");
                }
                swept_owned = true;
            }
            if let Some(mirror) = epoch.mirrors.remove(&lane_id) {
                self.harvest_retired_mirror_auto(epoch, lane_id, mirror, &mut alias_index);
            }
            epoch.sharded_kv_lanes.remove(&lane_id);
            epoch.narrow_slots_by_lane.remove(&lane_id);
            epoch.enrolled_lanes.remove(&lane_id);
            epoch.mirrored_lanes.remove(&lane_id);
            epoch.pending_seed_by_lane.remove(&lane_id);
            epoch.dual_mode.cp_sharded_kv().remove_lane(lane_id);
        }
        if swept_owned {
            self.sweep_done_lanes(lives, first_error);
        }
    }

    /// Grow KV pages strictly on the owning shard rank (`g % group_size == self.rank`)
    /// for every active sharded-KV lane (both owned `Live` and follower `LiveMirror`).
    ///
    /// Non-owning ranks lease `0` pages when a logical page boundary is crossed.
    /// Returns the list of sharded `lane_id`s that hit `kv_pool` exhaustion on
    /// this rank so the coordinator retires them gracefully (`RetireShardedKvOom`)
    /// rather than triggering a fatal OOM-widen reassembly.
    pub(super) fn grow_sharded_kv_pages(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
    ) -> Vec<u64> {
        if epoch.sharded_kv_lanes.is_empty() {
            return Vec::new();
        }
        let page_tokens = self.page_tokens.max(1);
        let lookahead = narrow_lookahead_tokens(self.mtp_policy.draft_tokens, &epoch.narrow_menu)
            .max(
                self.cp_decode_mtp_catalog
                    .as_ref()
                    .map_or(1, |c| c.max_width()),
            );
        let lane_ids: Vec<u64> = epoch.sharded_kv_lanes.keys().copied().collect();
        let mut fallback_page = 900u32;
        let mut allocs = 0u64;
        let mut skips = 0u64;
        let mut exhausted = Vec::new();

        for lane_id in lane_ids {
            let Some(state) = epoch.sharded_kv_lanes.get(&lane_id) else {
                continue;
            };
            let group_size = state.group_size;
            let prev_logical = state.logical_pages;

            if let Some(lane) = lives
                .iter_mut()
                .find(|l| !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == lane_id)
            {
                let consumed = lane.mtp.as_ref().map_or_else(
                    || lane.ids.len().saturating_add(lane.generated),
                    |s| s.lane.consumed,
                );
                let needed_logical = consumed
                    .saturating_add(lookahead)
                    .div_ceil(page_tokens)
                    .max(prev_logical)
                    .max(group_size);
                let needed_local = sharded_local_page_count(needed_logical, group_size, self.rank);
                let missing = needed_local.saturating_sub(lane.pages.len());
                if missing > 0 {
                    if !self.grow_sharded_owner_pages(lane, missing, &mut fallback_page) {
                        exhausted.push(lane_id);
                        continue;
                    }
                    allocs = allocs.saturating_add(missing as u64);
                } else if needed_logical > prev_logical {
                    skips = skips.saturating_add(1);
                }
                if let Some(st) = epoch.sharded_kv_lanes.get_mut(&lane_id) {
                    st.logical_pages = needed_logical;
                }
            } else if let Some(mirror) = epoch.mirrors.get_mut(&lane_id) {
                let needed_logical = mirror
                    .consumed_tokens
                    .saturating_add(lookahead)
                    .div_ceil(page_tokens)
                    .max(prev_logical)
                    .max(group_size);
                let needed_local = sharded_local_page_count(needed_logical, group_size, self.rank);
                let missing = needed_local.saturating_sub(mirror.pages.len());
                if missing > 0 {
                    let Ok(newly_leased) =
                        self.alloc_rank_mirror_pages_for_write(missing, &mut fallback_page)
                    else {
                        exhausted.push(lane_id);
                        continue;
                    };
                    for (pid, lease) in newly_leased {
                        if let Some(m) = epoch.mirrors.get_mut(&lane_id) {
                            m.pages.push(pid as i32);
                            m.page_leases.push(lease);
                        }
                    }
                    allocs = allocs.saturating_add(missing as u64);
                } else if needed_logical > prev_logical {
                    skips = skips.saturating_add(1);
                }
                if let Some(st) = epoch.sharded_kv_lanes.get_mut(&lane_id) {
                    st.logical_pages = needed_logical;
                }
            }
        }
        if allocs > 0 || skips > 0 {
            epoch.dual_mode.cp_sharded_kv().record_growth(allocs, skips);
        }
        exhausted
    }

    /// Allocate `missing` fresh VRAM-safe pages for an owned sharded-KV `Live` lane.
    fn grow_sharded_owner_pages(
        &mut self,
        lane: &mut Live,
        missing: usize,
        fallback_page: &mut u32,
    ) -> bool {
        if self.kv_pool.is_none() {
            if self.s.session.is_some() {
                return false;
            }
            for _ in 0..missing {
                lane.pages.push(*fallback_page as i32);
                *fallback_page = fallback_page.saturating_add(1);
            }
            return true;
        }
        // Allocate strictly VRAM-tier pages and clear any reused dirty pages
        // immediately via `clear_lease_pages` (Narrow / CP4 decode waves do not
        // run Wide `stage_batch` reuse-async clears, so leaving a newly grown
        // owner shard page dirty in `lane.pool_lease.clear_list()` would cause
        // `stage_batch` on a subsequent Widen to zero-wipe the populated page).
        // Also adopts `lane.pool_lease` when `None` (100% prefix-cache-hit lane).
        let mut combined: Option<ember_core::PageLease> = None;
        for _ in 0..missing {
            let Ok((_, Some(mut one))) = self.alloc_rank_mirror_page_vram_for_write(fallback_page)
            else {
                if let Some(c) = combined {
                    self.release_leased_pages(c);
                }
                return false;
            };
            match combined.as_mut() {
                Some(acc) => {
                    if acc.append(&mut one).is_err() {
                        self.release_leased_pages(one);
                        if let Some(c) = combined.take() {
                            self.release_leased_pages(c);
                        }
                        return false;
                    }
                }
                None => combined = Some(one),
            }
        }
        let Some(mut tail_lease) = combined else {
            return true;
        };
        let ids: Vec<i32> = tail_lease.pages().iter().map(|&p| p as i32).collect();
        if let Some(owner) = lane.pool_lease.as_mut() {
            if owner.append(&mut tail_lease).is_err() {
                self.release_leased_pages(tail_lease);
                return false;
            }
        } else {
            lane.pool_lease = Some(tail_lease);
        }
        lane.pages.extend_from_slice(&ids);
        true
    }

    /// Execute `DualModeStepDecision::ReassembleShardedKv`: zero-recompute
    /// BAR1 P2P reassembly restoring canonical `[0..P)` page tables on
    /// `owner_rank` (`widen_only = true`, right before `WidenImmediate`) or on
    /// all `W` ranks (`widen_only = false`, returning to unsharded Narrow).
    ///
    /// Enforces a lockstep post-DMA barrier BEFORE any follower rank drops its
    /// sharded pages so peer BAR1 reads never race page reclamation.
    pub(super) fn apply_reassemble_sharded_kv(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        lane_ids: &[u64],
        widen_only: bool,
    ) -> Result<()> {
        if lane_ids.is_empty() {
            return Ok(());
        }
        self.wave_resident.invalidate();
        // Synchronize the serving compute stream before exchanging page IDs and
        // issuing peer BAR1 reads on `p2p_stream` so any prior async page clears
        // or decode KV writes on `self.stream` are globally visible first.
        if self.s.session.is_some() {
            self.sync_serving_stream()?;
        }
        let world_size = epoch.dual_mode.policy().world_size.max(1);

        // Step 1: Exchange every rank's local shard physical page IDs.
        let mut local_entries = Vec::with_capacity(lane_ids.len());
        for &lane_id in lane_ids {
            if let Some(st) = epoch.sharded_kv_lanes.get(&lane_id) {
                let pages_slice: &[i32] = if st.owner_rank == self.rank {
                    find_owned_lane_for_agreed_step(self.rank, lives, lane_id)
                        .map_or(&[][..], |l| l.pages.as_slice())
                } else {
                    epoch
                        .mirrors
                        .get(&lane_id)
                        .map_or(&[][..], |m| m.pages.as_slice())
                };
                let local_pages: Vec<u32> = pages_slice
                    .iter()
                    .filter_map(|&p| u32::try_from(p).ok())
                    .collect();
                local_entries.push(ShardedKvLanePages {
                    lane_id,
                    owner_rank: st.owner_rank,
                    group_size: st.group_size,
                    logical_pages: st.logical_pages,
                    local_pages,
                });
            }
        }
        if !local_entries.is_empty() && self.has_unsettled_vmm_promotions() {
            self.settle_vmm_promotions_for_peer_read()?;
        }
        let batch = epoch.dual_mode.cp_sharded_kv().exchange_pages(
            self.rank,
            ShardedKvPageExchangeReport {
                rank: self.rank,
                lanes: local_entries,
            },
        )?;

        // Step 2: Allocate destination VRAM pages and execute BAR1 P2P copies
        // WITHOUT mutating any local `lane`/`mirror` state until Step 3's
        // world barrier proves all `W` ranks succeeded cleanly.
        let mut rank_err: Option<String> = None;
        let mut total_p2p_bytes = 0u64;
        let mut fallback_page = 12_000u32;
        let mut pending_owner_commits: Vec<(u64, Vec<i32>, usize, Option<ember_core::PageLease>)> =
            Vec::new();
        let mut pending_mirror_commits: Vec<(u64, Vec<i32>, Vec<Option<ember_core::PageLease>>)> =
            Vec::new();
        let mut reassembly_p2p_stream: Option<u64> = None;

        let reassemble_res: Result<()> = (|| -> Result<()> {
            let mut resolved_copies: Vec<ResolvedPageCopy> = Vec::new();

            for &lane_id in lane_ids {
                let Some(st) = epoch.sharded_kv_lanes.get(&lane_id) else {
                    continue;
                };
                let group_size = st.group_size;
                let need_full = !widen_only || st.owner_rank == self.rank;
                if !need_full {
                    continue;
                }
                let Some(&(_, logical_pages, _)) = batch.lanes.get(&lane_id) else {
                    bail!(
                        "rank {} missing page-exchange metadata for sharded lane {lane_id:#x}",
                        self.rank
                    );
                };

                if st.owner_rank == self.rank {
                    let lane = find_owned_lane_for_agreed_step(self.rank, lives, lane_id)
                        .with_context(|| {
                            format!(
                                "rank {} missing owned sharded lane {lane_id:#x} for reassembly",
                                self.rank
                            )
                        })?;
                    let shared_prefix = st.saved_owner_shared_prefix.len();
                    let mut full_pages = vec![-1i32; logical_pages];
                    let mut fresh_lease: Option<ember_core::PageLease> = None;

                    let build_owner_res: Result<()> = (|| {
                        for (g, page_slot) in full_pages.iter_mut().enumerate().take(logical_pages)
                        {
                            if g < shared_prefix {
                                *page_slot = st.saved_owner_shared_prefix[g];
                                continue;
                            }
                            if sharded_page_owner(g, group_size) == self.rank {
                                let col = sharded_local_col(g, group_size);
                                *page_slot = *lane.pages.get(col).with_context(|| {
                                    format!(
                                        "rank {} owned sharded lane {lane_id:#x} missing local col {col}",
                                        self.rank
                                    )
                                })?;
                            } else {
                                let (src_rank, src_page) = batch
                                    .locate_page(lane_id, g, group_size)
                                    .with_context(|| {
                                        format!(
                                            "rank {} cannot locate logical page {g} of lane {lane_id:#x}",
                                            self.rank
                                        )
                                    })?;
                                let (dst_pid, lease_opt) =
                                    self.alloc_rank_mirror_page_vram_or_pool(&mut fallback_page)?;
                                if let Some(mut one) = lease_opt {
                                    match fresh_lease.as_mut() {
                                        Some(acc) => acc.append(&mut one).context(
                                            "appending reassembled VRAM page lease on owner",
                                        )?,
                                        None => fresh_lease = Some(one),
                                    }
                                }
                                *page_slot = dst_pid as i32;
                                resolved_copies.push(ResolvedPageCopy {
                                    lane_id,
                                    block_index: g,
                                    src_rank,
                                    src_page_id: src_page,
                                    dst_rank: self.rank,
                                    dst_page_id: dst_pid,
                                });
                            }
                        }
                        if let Some(owner_lease) = lane.pool_lease.as_ref() {
                            let prefix_used = shared_prefix.min(logical_pages);
                            let expected_tail = logical_pages.saturating_sub(prefix_used);
                            let owned_in_tail =
                                sharded_local_page_count(logical_pages, group_size, self.rank)
                                    .saturating_sub(sharded_local_page_count(
                                        prefix_used,
                                        group_size,
                                        self.rank,
                                    ));
                            let extra_len =
                                fresh_lease.as_ref().map_or(0, ember_core::PageLease::len);
                            ensure!(
                                owner_lease.len() >= owned_in_tail
                                    && owned_in_tail.saturating_add(extra_len) == expected_tail,
                                "rank {} owned sharded lane {lane_id:#x} lease count {} (owned_in_tail {owned_in_tail}) + {extra_len} != tail {expected_tail}",
                                self.rank,
                                owner_lease.len(),
                            );
                        }
                        Ok(())
                    })();
                    if let Err(err) = build_owner_res {
                        if let Some(l) = fresh_lease {
                            self.release_leased_pages(l);
                        }
                        return Err(err);
                    }
                    pending_owner_commits.push((lane_id, full_pages, shared_prefix, fresh_lease));
                } else {
                    let mirror = epoch.mirrors.get(&lane_id).with_context(|| {
                        format!(
                            "rank {} missing follower sharded mirror {lane_id:#x} for reassembly",
                            self.rank
                        )
                    })?;
                    let mut full_pages = vec![-1i32; logical_pages];
                    let mut new_leases_by_g: Vec<Option<ember_core::PageLease>> =
                        (0..logical_pages).map(|_| None).collect();
                    let build_mirror_res: Result<()> = (|| {
                        for (g, (page_slot, lease_slot)) in full_pages
                            .iter_mut()
                            .zip(new_leases_by_g.iter_mut())
                            .enumerate()
                        {
                            if sharded_page_owner(g, group_size) == self.rank {
                                let col = sharded_local_col(g, group_size);
                                *page_slot = *mirror.pages.get(col).with_context(|| {
                                    format!(
                                        "rank {} follower mirror {lane_id:#x} missing local col {col}",
                                        self.rank
                                    )
                                })?;
                            } else {
                                let (src_rank, src_page) = batch
                                    .locate_page(lane_id, g, group_size)
                                    .with_context(|| {
                                        format!(
                                            "rank {} cannot locate logical page {g} of mirror {lane_id:#x}",
                                            self.rank
                                        )
                                    })?;
                                let (dst_pid, lease_opt) =
                                    self.alloc_rank_mirror_page_vram_or_pool(&mut fallback_page)?;
                                *page_slot = dst_pid as i32;
                                *lease_slot = lease_opt;
                                resolved_copies.push(ResolvedPageCopy {
                                    lane_id,
                                    block_index: g,
                                    src_rank,
                                    src_page_id: src_page,
                                    dst_rank: self.rank,
                                    dst_page_id: dst_pid,
                                });
                            }
                        }
                        Ok(())
                    })();
                    if let Err(err) = build_mirror_res {
                        for lease in new_leases_by_g.into_iter().flatten() {
                            self.release_leased_pages(lease);
                        }
                        return Err(err);
                    }
                    pending_mirror_commits.push((lane_id, full_pages, new_leases_by_g));
                }
            }

            if !resolved_copies.is_empty() {
                if let Some(table) = epoch.dual_mode.peer_memory_table() {
                    let (p2p_stream, _) = self.ensure_p2p_stream_and_event(epoch)?;
                    let ops = coalesce_peer_page_copies(&resolved_copies, &table)?;
                    // Once any peer copy is attempted, the p2p stream may hold
                    // an in-flight DMA writing into the freshly allocated
                    // destination leases, so every later error path must drain
                    // it before releasing those leases.
                    reassembly_p2p_stream = Some(p2p_stream);
                    for op in &ops {
                        run_peer_copy_op(
                            self,
                            &epoch.dual_mode,
                            p2p_stream,
                            op.dst_va,
                            op.dst_ctx,
                            op.src_va,
                            op.src_ctx,
                            op.bytes,
                        )?;
                        total_p2p_bytes = total_p2p_bytes.saturating_add(op.bytes as u64);
                    }
                    self.sync_reassembly_p2p_stream(&epoch.dual_mode, p2p_stream)?;
                } else {
                    let bytes_per_page: u64 = if self.kv_planes.is_empty() {
                        crate::dual_mode::DEFAULT_PAGE_BYTES as u64
                    } else {
                        self.kv_planes
                            .iter()
                            .map(|p| p.page_bytes)
                            .sum::<u64>()
                            .max(1)
                    };
                    total_p2p_bytes = total_p2p_bytes.saturating_add(
                        (resolved_copies.len() as u64).saturating_mul(bytes_per_page),
                    );
                }
                // BAR1 P2P has now overwritten every KV plane of every freshly
                // allocated destination page (and `stream_sync(p2p_stream)`
                // completed). Mark those fresh leases cleared so production
                // default `KvHygiene::ReuseAsync` does NOT `cuMemsetD8Async(0)`
                // over 75% of the freshly reassembled KV cache on the next step!
                for (_, _, _, fresh_lease) in &mut pending_owner_commits {
                    if let Some(l) = fresh_lease.as_mut() {
                        l.mark_cleared();
                    }
                }
                for (_, _, new_leases_by_g) in &mut pending_mirror_commits {
                    for l in new_leases_by_g.iter_mut().flatten() {
                        l.mark_cleared();
                    }
                }
            }
            Ok(())
        })();

        let mut reassembly_drain_failed = false;
        if reassemble_res.is_err() {
            if let Some(p2p_stream) = reassembly_p2p_stream {
                if self
                    .sync_reassembly_p2p_stream(&epoch.dual_mode, p2p_stream)
                    .is_err()
                {
                    reassembly_drain_failed = true;
                    if let Some(pool) = &self.kv_pool {
                        pool.freeze();
                    }
                    self.abandoned_launch = true;
                }
            }
        }
        if let Err(ref e) = reassemble_res {
            rank_err = Some(format!("{e:#}"));
        }

        // Step 3: Post-DMA lockstep barrier BEFORE mutating any rank's local
        // lane/mirror state or dropping follower shards (guarantees peer BAR1
        // reads finished cleanly and keeps all ranks atomic on partial error!).
        let done_batch = match epoch.dual_mode.cp_sharded_kv().exchange_reassembly_done(
            self.rank,
            lane_ids,
            ShardedKvReassemblyDoneReport {
                rank: self.rank,
                ok: reassemble_res.is_ok(),
                error: rank_err,
            },
        ) {
            Ok(b) => b,
            Err(err) => {
                for (_, _, _, fresh_lease) in pending_owner_commits {
                    if let Some(l) = fresh_lease {
                        if reassembly_drain_failed {
                            std::mem::forget(l);
                        } else {
                            self.release_leased_pages(l);
                        }
                    }
                }
                for (_, _, new_leases_by_g) in pending_mirror_commits {
                    for l in new_leases_by_g.into_iter().flatten() {
                        if reassembly_drain_failed {
                            std::mem::forget(l);
                        } else {
                            self.release_leased_pages(l);
                        }
                    }
                }
                return Err(err);
            }
        };
        if !done_batch.all_ok || reassemble_res.is_err() {
            for (_, _, _, fresh_lease) in pending_owner_commits {
                if let Some(l) = fresh_lease {
                    if reassembly_drain_failed {
                        std::mem::forget(l);
                    } else {
                        self.release_leased_pages(l);
                    }
                }
            }
            for (_, _, new_leases_by_g) in pending_mirror_commits {
                for l in new_leases_by_g.into_iter().flatten() {
                    if reassembly_drain_failed {
                        std::mem::forget(l);
                    } else {
                        self.release_leased_pages(l);
                    }
                }
            }
            if !done_batch.all_ok {
                let detail = done_batch.first_error.as_ref().map_or_else(
                    || "unknown error".to_string(),
                    |(r, e)| format!("rank {r}: {e}"),
                );
                bail!("CP sharded-KV BAR1 P2P reassembly failed ({detail})");
            }
            return Err(reassemble_res.expect_err("checked is_err above"));
        }

        // Step 4: Atomically commit reconstructed canonical page tables, leases,
        // and world sharded state now that every rank passed the post-DMA barrier.
        for (lane_id, full_pages, shared_prefix, fresh_lease) in pending_owner_commits {
            let group_size = epoch
                .sharded_kv_lanes
                .get(&lane_id)
                .map_or(world_size.max(1), |st| st.group_size);
            if let Some(lane) = find_owned_lane_mut_for_agreed_step(self.rank, lives, lane_id) {
                let prefix_used = shared_prefix.min(full_pages.len());
                if let Some(owner_lease) = lane.pool_lease.as_mut() {
                    let owned_in_tail =
                        sharded_local_page_count(full_pages.len(), group_size, self.rank)
                            .saturating_sub(sharded_local_page_count(
                                prefix_used,
                                group_size,
                                self.rank,
                            ));
                    if owner_lease.len() > owned_in_tail {
                        let excess = owner_lease
                            .partition_by_index(|idx, _| idx < owned_in_tail)
                            .context("trimming excess lookahead tail before reassembly")?;
                        if !excess.is_empty() {
                            self.release_leased_pages(excess);
                        }
                    }
                }
                if let Some(mut extra) = fresh_lease {
                    if let Some(owner_lease) = lane.pool_lease.as_mut() {
                        let canonical_tail: Vec<u64> = full_pages[prefix_used..]
                            .iter()
                            .map(|&p| u64::try_from(p).unwrap_or(0))
                            .collect();
                        owner_lease
                            .append_ordered(&mut extra, &canonical_tail)
                            .context("reordering owner PageLease after sharded-KV reassembly")?;
                    } else {
                        lane.pool_lease = Some(extra);
                    }
                } else if lane
                    .pool_lease
                    .as_ref()
                    .is_some_and(ember_core::PageLease::is_empty)
                {
                    lane.pool_lease = None;
                }
                lane.pages = full_pages;
                lane.sharded_kv_active = false;
            } else if let Some(l) = fresh_lease {
                self.release_leased_pages(l);
            }
        }
        for (lane_id, full_pages, mut new_leases_by_g) in pending_mirror_commits {
            let Some(st) = epoch.sharded_kv_lanes.get(&lane_id) else {
                for l in new_leases_by_g.into_iter().flatten() {
                    self.release_leased_pages(l);
                }
                continue;
            };
            let group_size = st.group_size;
            if let Some(mirror) = epoch.mirrors.get_mut(&lane_id) {
                let mut old_leases = std::mem::take(&mut mirror.page_leases);
                for (g, lease_slot) in new_leases_by_g
                    .iter_mut()
                    .enumerate()
                    .take(full_pages.len())
                {
                    if sharded_page_owner(g, group_size) == self.rank {
                        let col = sharded_local_col(g, group_size);
                        if col < old_leases.len() {
                            *lease_slot = old_leases[col].take();
                        }
                    }
                }
                // Release any excess unpopulated lookahead leases beyond `full_pages.len()`.
                for unused in old_leases.into_iter().flatten() {
                    self.release_leased_pages(unused);
                }
                mirror.pages = full_pages;
                mirror.page_leases = new_leases_by_g;
            } else {
                for l in new_leases_by_g.into_iter().flatten() {
                    self.release_leased_pages(l);
                }
            }
        }
        // On `widen_only = true`, follower ranks kept their mirrors in `1/W`
        // sharded layout until the post-DMA barrier finished. Harvest and remove
        // those sharded follower mirrors now under exact global `col * W + rank`
        // digests so `clear_all_mirrors` in `apply_widen_immediate` can never
        // mislabel sharded follower pages under canonical `block_digests` indices!
        let mut widen_alias_index = None;
        for &lane_id in lane_ids {
            if widen_only {
                let is_follower = epoch
                    .sharded_kv_lanes
                    .get(&lane_id)
                    .is_some_and(|st| st.owner_rank != self.rank);
                if is_follower {
                    if let Some(mirror) = epoch.mirrors.remove(&lane_id) {
                        self.harvest_retired_mirror_auto(
                            epoch,
                            lane_id,
                            mirror,
                            &mut widen_alias_index,
                        );
                        continue;
                    }
                }
            }
            epoch.sharded_kv_lanes.remove(&lane_id);
        }
        if self.rank == 0 {
            epoch
                .dual_mode
                .cp_sharded_kv()
                .record_reassembly(total_p2p_bytes);
        } else if total_p2p_bytes > 0 {
            epoch
                .dual_mode
                .cp_sharded_kv()
                .record_reassembly_bytes(total_p2p_bytes);
        }
        if total_p2p_bytes > 0 {
            epoch.dual_mode.record_p2p_bytes(total_p2p_bytes);
        }
        let _ = world_size;
        Ok(())
    }

    /// Synchronize the BAR1 reassembly P2P stream on both the success and
    /// rollback paths. CPU tests install a mock backend, so route through it
    /// there to observe the drain; production always has a CUDA session.
    fn sync_reassembly_p2p_stream(
        &self,
        dm: &crate::dual_mode::runtime::DualModeWorldState,
        stream: u64,
    ) -> Result<()> {
        #[cfg(test)]
        if let Some(mock) = dm.test_backend() {
            use crate::dual_mode::transfer::PeerCopyBackend;
            return mock.stream_sync(self.rank, stream);
        }
        let _ = dm;
        if self.s.session.is_some() {
            if stream == self.stream {
                self.sync_serving_stream()?;
            } else {
                self.s.cuda.stream_sync(stream)?;
            }
        }
        Ok(())
    }

    /// Allocate one BAR1-safe VRAM page for P2P reassembly (strictly `PageTier::Vram`
    /// under Host-VMM, otherwise normal mirror page pool allocation).
    fn alloc_rank_mirror_page_vram_or_pool(
        &mut self,
        fallback_next: &mut u32,
    ) -> Result<(u32, Option<ember_core::PageLease>)> {
        if self
            .kv_pool
            .as_ref()
            .is_some_and(ember_core::PagePool::has_host_vmm_tier)
        {
            self.alloc_rank_mirror_page_vram()
        } else {
            self.alloc_rank_mirror_page(fallback_next)
        }
    }

    /// Allocate one BAR1-safe VRAM page destined for GPU graph writes (strictly
    /// `PageTier::Vram` under Host-VMM, clearing reused dirty pages before write).
    fn alloc_rank_mirror_page_vram_for_write(
        &mut self,
        fallback_next: &mut u32,
    ) -> Result<(u32, Option<ember_core::PageLease>)> {
        let (pid, mut lease) = self.alloc_rank_mirror_page_vram_or_pool(fallback_next)?;
        if let Some(ref mut l) = lease {
            self.clear_lease_pages(l);
        }
        Ok((pid, lease))
    }

    /// Harvest completed whole KV blocks from a retiring sharded follower
    /// `LiveMirror`, mapping each `local_col` to its exact global logical block
    /// `g = local_col * group_size + self.rank` so `peer_block_cache` stores
    /// exact `BlockDigest`s.
    pub(super) fn harvest_sharded_mirror_blocks_with_alias_index(
        &mut self,
        mut mirror: LiveMirror,
        group_size: usize,
        alias_index: &mut Option<SnapshotPageAliasIndex>,
    ) {
        self.release_pinned_blocks(&mirror.pinned_blocks);
        if self.context_dead || self.abandoned_launch {
            return;
        }
        let page_tokens = self.page_tokens.max(1);
        let vram_limit = self.vmm_vram_page_limit();
        let complete_logical =
            (mirror.consumed_tokens / page_tokens).min(mirror.block_digests.len());
        let local_len = mirror.pages.len().min(mirror.page_leases.len());
        for col in 0..local_len {
            let g = sharded_logical_page(col, group_size, self.rank);
            if g >= complete_logical {
                break;
            }
            let Some(lease) = mirror.page_leases[col].take() else {
                continue;
            };
            let Ok(pid) = u32::try_from(mirror.pages[col]) else {
                continue;
            };
            if vram_limit.is_some_and(|limit| pid >= limit) {
                continue;
            }
            if lease.pages().first().copied() != Some(u64::from(pid)) {
                continue;
            }
            if !self.snapshot_pages.is_empty()
                && alias_index
                    .get_or_insert_with(|| {
                        SnapshotPageAliasIndex::from_ranges(&self.snapshot_pages)
                    })
                    .contains(pid)
            {
                continue;
            }
            self.peer_block_cache
                .insert(mirror.block_digests[g], pid, Some(lease));
        }
    }

    /// Harvest a retiring follower mirror using sharded or replicated logical
    /// block mapping depending on whether `lane_id` was in `epoch.sharded_kv_lanes`.
    pub(super) fn harvest_retired_mirror_auto(
        &mut self,
        epoch: &mut DualModeEpochState,
        lane_id: u64,
        mirror: LiveMirror,
        alias_index: &mut Option<SnapshotPageAliasIndex>,
    ) {
        if let Some(st) = epoch.sharded_kv_lanes.remove(&lane_id) {
            epoch.dual_mode.cp_sharded_kv().remove_lane(lane_id);
            self.harvest_sharded_mirror_blocks_with_alias_index(mirror, st.group_size, alias_index);
        } else {
            self.harvest_mirror_blocks_with_alias_index(mirror, alias_index);
        }
    }

    /// Grow a follower `LiveMirror` after applying a Narrow/CP step outcome.
    ///
    /// For sharded-KV lanes, includes `cp_decode_mtp_catalog.max_width()` in
    /// lookahead, allocates strictly VRAM-tier pages under Host-VMM, rolls back
    /// partial allocations on OOM, and ONLY advances `st.logical_pages` AFTER
    /// every required local shard page succeeds (preventing `logical_pages` from
    /// ever getting ahead of allocated shard pages).
    pub(super) fn grow_mirror_after_outcome(
        &mut self,
        epoch: &mut DualModeEpochState,
        lane_id: u64,
        consumed_tokens: usize,
        base_lookahead: usize,
        fallback_page: &mut u32,
    ) {
        let page_tokens = self.page_tokens.max(1);
        if let Some(st) = epoch.sharded_kv_lanes.get(&lane_id) {
            let group_size = st.group_size;
            let prev_logical = st.logical_pages;
            let lookahead = base_lookahead.max(
                self.cp_decode_mtp_catalog
                    .as_ref()
                    .map_or(1, |c| c.max_width()),
            );
            let needed_logical = consumed_tokens
                .saturating_add(lookahead)
                .div_ceil(page_tokens)
                .max(prev_logical)
                .max(group_size);
            let needed_local = sharded_local_page_count(needed_logical, group_size, self.rank);
            let cur_pages = epoch.mirrors.get(&lane_id).map_or(0, |m| m.pages.len());
            let missing = needed_local.saturating_sub(cur_pages);
            if missing > 0 {
                let Ok(added) = self.alloc_rank_mirror_pages_for_write(missing, fallback_page)
                else {
                    return;
                };
                if let Some(mirror) = epoch.mirrors.get_mut(&lane_id) {
                    for (pid, lease) in added {
                        mirror.pages.push(pid as i32);
                        mirror.page_leases.push(lease);
                    }
                }
                epoch
                    .dual_mode
                    .cp_sharded_kv()
                    .record_growth(missing as u64, 0);
            } else if needed_logical > prev_logical {
                epoch.dual_mode.cp_sharded_kv().record_growth(0, 1);
            }
            if let Some(st) = epoch.sharded_kv_lanes.get_mut(&lane_id) {
                st.logical_pages = needed_logical;
            }
            return;
        }
        let needed_logical = consumed_tokens
            .saturating_add(base_lookahead)
            .div_ceil(page_tokens);
        let cur_pages = epoch.mirrors.get(&lane_id).map_or(0, |m| m.pages.len());
        let needed_pages = needed_logical.saturating_sub(cur_pages);
        if needed_pages > 0 {
            let mut added = Vec::with_capacity(needed_pages);
            for _ in 0..needed_pages {
                if let Ok(pair) = self.alloc_rank_mirror_page_for_write(fallback_page) {
                    added.push(pair);
                } else {
                    break;
                }
            }
            if let Some(mirror) = epoch.mirrors.get_mut(&lane_id) {
                for (pid, lease) in added {
                    mirror.pages.push(pid as i32);
                    mirror.page_leases.push(lease);
                }
            }
        }
    }

    /// Prune retired owned lane IDs out of `epoch.sharded_kv_lanes` and the
    /// world `CpShardedKvCoordinator`.
    pub(super) fn retain_sharded_kv_lanes(
        epoch: &mut DualModeEpochState,
        active_owned_ids: &BTreeSet<u64>,
        rank: usize,
    ) {
        if epoch.sharded_kv_lanes.is_empty() {
            return;
        }
        let mut removed = Vec::new();
        epoch.sharded_kv_lanes.retain(|&id, st| {
            let keep = if st.owner_rank == rank {
                active_owned_ids.contains(&id)
            } else {
                epoch.mirrors.contains_key(&id)
            };
            if !keep {
                removed.push(id);
            }
            keep
        });
        for id in removed {
            epoch.dual_mode.cp_sharded_kv().remove_lane(id);
        }
    }

    /// Prune retired owned lanes on steady Wide steps where
    /// [`can_skip_steady_wide_dual_mode_turn`] bypasses `dual_mode_step_turn`
    /// (and therefore `prune_retired_dual_mode_lanes`), while
    /// `try_wide_rebalance_step` continues populating `epoch.digests.lanes`.
    ///
    /// Keeps `epoch.digests.lanes` bounded by live concurrency (releasing each
    /// retired request's `ids: Arc<Vec<u32>>`, `BlockChain`, and cached digest
    /// slice immediately and preventing `build_chain_reusing_prefix` from
    /// scanning dead lanes) with zero heap allocation for `<= 64` active lanes.
    pub(in crate::serve) fn prune_retired_wide_digest_lanes(
        &self,
        epoch: &mut DualModeEpochState,
        lives: &[Live],
    ) {
        if !epoch.narrow_slots_by_lane.is_empty()
            || !epoch.enrolled_lanes.is_empty()
            || !epoch.mirrored_lanes.is_empty()
            || !epoch.pending_seed_by_lane.is_empty()
            || !epoch.narrow_mask_cache.is_empty()
            || !epoch.sharded_kv_lanes.is_empty()
        {
            let _ = self.prune_retired_dual_mode_lanes(epoch, lives);
            return;
        }
        if !epoch.digests.has_lanes() {
            return;
        }
        let mut stack_ids = [0u64; 64];
        let mut count = 0usize;
        let mut heap_ids: Option<Vec<u64>> = None;
        for lane in lives {
            if lane.done {
                continue;
            }
            let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
            if let Some(vec) = heap_ids.as_mut() {
                vec.push(lid);
            } else if count < stack_ids.len() {
                stack_ids[count] = lid;
                count += 1;
            } else {
                let mut vec = Vec::with_capacity(lives.len());
                vec.extend_from_slice(&stack_ids);
                vec.push(lid);
                heap_ids = Some(vec);
            }
        }
        match heap_ids.as_deref() {
            Some(ids) => {
                epoch.digests.retain_live_slice(ids);
            }
            None => {
                epoch.digests.retain_live_slice(&stack_ids[..count]);
            }
        }
    }
}

#[cfg(test)]
#[path = "dcp_sharded_tests.rs"]
mod tests;

#[cfg(test)]
mod owner_trim_tests {
    use std::sync::Arc;

    use super::*;
    use crate::dual_mode::live::NarrowGraphMenu;
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::DualModePolicy;
    use crate::session::KvPlane;

    fn make_world_and_dm(
        world_size: usize,
    ) -> (Arc<crate::rank_group::RankWorld>, Arc<DualModeWorldState>) {
        let ranks: Vec<i32> = (0..world_size as i32).collect();
        let world = crate::rank_group::RankWorld::new(ranks).expect("world");
        let cp = ember_core::CpPrefillContract::new(16_384, &[2, 4], true).expect("cp");
        let sharded =
            ember_core::CpShardedKvDecodeContract::new(world_size, &[1, 2, 4]).expect("sharded");
        let contract = ember_core::ParallelismContract::dp_ep(
            world_size,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp_ep")
        .with_cp_prefill(Some(cp))
        .expect("cp_prefill")
        .with_dp_ep_narrow_lanes(32)
        .expect("narrow")
        .with_cp_sharded_kv_decode(Some(sharded))
        .expect("cp_sharded");
        world.install_parallelism(contract).expect("install");

        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            world_size, 32,
        )));
        for r in 0..world_size {
            let base = ((r as u64) + 1) << 36;
            dm.register_peer_memory(PeerRankMemory {
                rank: r,
                context: 0xE000 + r as u64,
                kv_planes: vec![KvPlane {
                    va: base + 0x0100_0000,
                    page_bytes: 32,
                    pages: 256,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + 0x2000_0000,
                    row_stride: 128,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .expect("register peer memory");
        }
        let table = dm.peer_memory_table().expect("peer table");
        let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
        dm.install_test_backend(vram);
        (world, dm)
    }

    fn run_asymmetric_owner_trim_scenario(
        owner_extra_pages: usize,
        peer_reported_logical: usize,
        expected_contiguous: usize,
        expected_kept_owner_tail: usize,
    ) {
        const W: usize = 4;
        const OWNER_RANK: usize = 0;
        const SHARED_PREFIX: usize = 8;
        const PAGE_TOKENS: usize = 128;
        const LANE_UID: u64 = 99;

        let (world, dm) = make_world_and_dm(W);
        let lane_id = dual_mode_lane_id(OWNER_RANK, LANE_UID);

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..W {
                let world = Arc::clone(&world);
                let dm = Arc::clone(&dm);
                handles.push(scope.spawn(move || {
                    let mut serving = crate::serve::sim4::sim::sim_serving(
                        &crate::serve::sim4::sim::SimConfig {
                            page_tokens: PAGE_TOKENS,
                            ..Default::default()
                        },
                        rank,
                        &world,
                    );
                    serving.page_tokens = PAGE_TOKENS;
                    let pool =
                        ember_core::PagePool::with_hygiene(256, ember_core::KvHygiene::ReuseAsync);
                    serving.kv_pool = Some(pool.clone());

                    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
                    let mut lives: Vec<Live> = Vec::new();
                    let mut _held_prefix_lease = None;
                    let mut saved_prefix_ids = Vec::new();

                    if rank == OWNER_RANK {
                        // Simulate a 100% cached-prefix lane: `shared_prefix` pages are backed
                        // by `SessionCache` (held outside `lane.pool_lease`), so `pool_lease`
                        // starts as `None`.
                        let prefix_lease = pool.lease(SHARED_PREFIX).expect("prefix lease");
                        saved_prefix_ids =
                            prefix_lease.pages().iter().map(|&p| p as i32).collect();
                        _held_prefix_lease = Some(prefix_lease);
                        let (conn, _client) = crate::serve::tests::deferred_pair();
                        let mut live = crate::serve::tests::test_live(conn);
                        live.slot = 0;
                        live.state_slot = serving.live_state_slot(0);
                        live.lane_uid = LANE_UID;
                        live.ids = Arc::new(vec![7u32; SHARED_PREFIX * PAGE_TOKENS]);
                        live.budget = 256;
                        live.resume.generation = 1;
                        live.pages = saved_prefix_ids.clone();
                        live.pool_lease = None;
                        lives.push(live);
                    } else {
                        let mut pages = Vec::with_capacity(SHARED_PREFIX);
                        let mut leases = Vec::with_capacity(SHARED_PREFIX);
                        for _ in 0..SHARED_PREFIX {
                            let l = pool.lease(1).expect("follower lease");
                            pages.push(l.pages()[0] as i32);
                            leases.push(Some(l));
                        }
                        epoch.mirrors.insert(
                            lane_id,
                            LiveMirror {
                                state_slot: 0,
                                generation: 1,
                                ids: Arc::new(vec![7u32; SHARED_PREFIX * PAGE_TOKENS]),
                                sampling: ember_core::stage::Sampling::default(),
                                budget: 256,
                                eos_count: 1,
                                consumed_tokens: SHARED_PREFIX * PAGE_TOKENS,
                                pending_token: 42,
                                pages,
                                page_leases: leases,
                                pinned_blocks: Vec::new(),
                                prompt_blocks: Arc::from([]),
                                block_digests: Vec::new(),
                                grammar_mask: None,
                            },
                        );
                    }

                    serving
                        .apply_enter_sharded_kv_decode(
                            &mut epoch,
                            &mut lives,
                            W,
                            &[(lane_id, SHARED_PREFIX)],
                        )
                        .expect("initial EnterShardedKvDecode");

                    if rank == OWNER_RANK {
                        // Owner grows `owner_extra_pages` owner-shard lookahead pages
                        // (`g = 8, 12, ...`), while rank 1 fails to allocate `g = 9`.
                        let mut fallback = 900u32;
                        assert!(serving.grow_sharded_owner_pages(
                            &mut lives[0],
                            owner_extra_pages,
                            &mut fallback,
                        ));
                        let st = epoch.sharded_kv_lanes.get_mut(&lane_id).unwrap();
                        st.logical_pages = SHARED_PREFIX + (owner_extra_pages - 1) * W + 1;
                        assert_eq!(
                            lives[0].pool_lease.as_ref().unwrap().len(),
                            owner_extra_pages
                        );
                    } else {
                        let st = epoch.sharded_kv_lanes.get_mut(&lane_id).unwrap();
                        st.logical_pages = peer_reported_logical;
                    }

                    let kept_owner_page = if rank == OWNER_RANK && expected_kept_owner_tail == 1 {
                        Some(lives[0].pool_lease.as_ref().unwrap().pages()[0])
                    } else {
                        None
                    };

                    // Reassemble into unsharded Narrow (`widen_only = false`): contiguous
                    // prefix has zero non-owner tail pages, so `fresh_lease` is `None`.
                    serving
                        .apply_reassemble_sharded_kv(&mut epoch, &mut lives, &[lane_id], false)
                        .expect("ReassembleShardedKv must trim excess owner lookahead pages");

                    if rank == OWNER_RANK {
                        assert_eq!(lives[0].pages.len(), expected_contiguous);
                        assert_eq!(&lives[0].pages[..SHARED_PREFIX], saved_prefix_ids.as_slice());
                        assert!(!lives[0].sharded_kv_active);
                        if expected_kept_owner_tail == 0 {
                            assert!(
                                lives[0].pool_lease.is_none(),
                                "excess owner lookahead lease must be trimmed and cleared when logical_pages == shared_prefix"
                            );
                        } else {
                            let lease = lives[0]
                                .pool_lease
                                .as_ref()
                                .expect("kept owner tail page lease");
                            assert_eq!(lease.len(), expected_kept_owner_tail);
                            assert_eq!(lease.pages()[0], kept_owner_page.unwrap());
                            assert_eq!(
                                lives[0].pages[SHARED_PREFIX],
                                kept_owner_page.unwrap() as i32
                            );
                        }
                        assert_eq!(
                            pool.in_use(),
                            SHARED_PREFIX + expected_kept_owner_tail,
                            "trimmed excess owner lookahead pages must return to PagePool"
                        );
                    }

                    // Re-entering sharded-KV decode proves `lane.pages` and `lane.pool_lease`
                    // remain strictly 1:1 aligned (would fail `ensure!` before this fix).
                    serving
                        .apply_enter_sharded_kv_decode(
                            &mut epoch,
                            &mut lives,
                            W,
                            &[(lane_id, expected_contiguous)],
                        )
                        .expect("subsequent EnterShardedKvDecode must succeed with aligned lease");
                }));
            }
            for h in handles {
                h.join().expect("rank thread");
            }
        });
    }

    #[test]
    fn reassemble_trims_excess_owner_lookahead_lease_when_contiguous_equals_shared_prefix() {
        // Owner grew `g = 8` (`pool_lease = [P8]`), peers report `logical_pages = 8`
        // -> `contiguous = 8 == shared_prefix`, `fresh_lease = None`, `owned_in_tail = 0`.
        run_asymmetric_owner_trim_scenario(1, 8, 8, 0);
    }

    #[test]
    fn reassemble_trims_excess_owner_lookahead_lease_when_tail_is_owner_only() {
        // Owner grew `g = 8, 12` (`pool_lease = [P8, P12]`), peers report `logical_pages = 9`
        // (rank 1 missing `g = 9`) -> `contiguous = 9`, `fresh_lease = None`, `owned_in_tail = 1`.
        run_asymmetric_owner_trim_scenario(2, 9, 9, 1);
    }
}
