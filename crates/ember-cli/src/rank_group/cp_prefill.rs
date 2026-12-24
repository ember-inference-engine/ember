//! Context-parallel prefill (`CP4-EP4` and `DP2-CP2-EP4`, `Refs #2334`)
//! lockstep wave election, Zig-Zag causal shard planning, helper KV lease
//! tracking, Narrow `C=1` upgrade selection, and Super PCIe Gen4 timing model.
//!
//! DeepSeek-V4.1 DP4-EP4 packages already replicate all 64 attention heads and
//! shared-MLP weights on every GPU (`0 B` extra weight VRAM, `0 B` extra EP
//! slab VRAM). Context-parallel prefill splits a single cold prompt across all
//! 4 GPUs (`cp4_prefill{T}`, `T` up to `16,384` = `4,096` local tokens/GPU) or
//! two concurrent cold prompts across fixed contiguous rank pairs `{0, 1}` and
//! `{2, 3}` (`cp2_prefill{T}`, `T` up to `8,192` = `4,096` local tokens/GPU)
//! over the shared 4-rank EP4 MoE collective.
//!
//! Because every rank in a CP group gathers the compact MLA KV/window tensors
//! (`DcpAllToAll`) and commits identical KV + index pages on layers
//! `[2, 8, 14, 20]`, `CP4-EP4` hands off in `0 ms` straight into
//! `narrow-terminal_prefill` and Narrow TP4 decode.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::{
    dp_ep_step_fingerprint, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport,
    DpEpStepDecision, DpEpStepKind,
};

/// Measured unidirectional PCIe Gen4 x16 P2P bandwidth on 4× RTX PRO 6000
/// Blackwell (`docs/runbooks/super-hardware.md`: `28.0–28.2 GB/s` across all
/// 12 ordered pairs).
pub(crate) const SUPER_PCIE_GEN4_PEER_GB_S: f64 = 28.1;

/// Out-of-line full-main CP2 (`coexec_cp2_prefill*`) offers and helper graph
/// catalog carried on [`DpEpRankStepReport`] so the report stays under 1 KiB.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DpEpCoexecCp2Report {
    /// Full-main CP2 prefixes, never eligible for homogeneous encoder election.
    pub(crate) candidates: Vec<DpEpPrefillCandidate>,
    pub(crate) warm_needed_pages: Vec<usize>,
    /// Non-refused signed graphs available even when this rank is only a helper.
    pub(crate) graphs: Vec<String>,
}

/// Execution topology elected for one context-parallel prefill wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpPrefillTopology {
    /// All 4 GPUs collaborate on one prompt chunk (`cp4_prefill{T}`).
    Cp4AllRanks,
    /// Fixed contiguous rank pairs (`{0, 1}` and `{2, 3}` on `W=4`, or `{0, 1}`
    /// on `W=2`) collaborate on up to two concurrent prompt chunks over shared
    /// `EP4`/`EP2` MoE (`cp2_prefill{T}`).
    Dp2Cp2Pairs,
}

/// World-agreed plan attached to a [`DpEpStepDecision`] when context-parallel
/// prefill (`CP4-EP4` or `DP2-CP2-EP4`) is elected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CpWavePlan {
    pub(crate) topology: CpPrefillTopology,
    pub(crate) graph: String,
    pub(crate) cp_group_size: usize,
    pub(crate) capacity: usize,
    pub(crate) zigzag: bool,
    /// For each global rank `r`, the owner rank whose prompt chunk `r`
    /// co-computes (`None` when an entire `CP2` pair is idle).
    pub(crate) per_rank_owner: Vec<Option<usize>>,
    /// Rank-local index inside its CP group (`r % cp_group_size`).
    pub(crate) per_rank_cp_rank: Vec<usize>,
    /// Full chunk token count processed by rank `r`'s CP group (`0` if idle).
    pub(crate) per_rank_chunk_tokens: Vec<usize>,
    /// Rank-local EP token count dispatched by rank `r`.
    /// Mixed pairs run exact-fit prefixes, so each participant charges `T/2`.
    pub(crate) per_rank_local_tokens: Vec<usize>,
}

impl CpWavePlan {
    /// Number of distinct prompt chunks actively advancing in this CP wave
    /// (`1` for `CP4-EP4` or 1-pair `CP2`; `2` for full `DP2-CP2-EP4`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn active_prompt_groups(&self) -> usize {
        if self.cp_group_size == 0 {
            return 0;
        }
        self.per_rank_owner
            .chunks(self.cp_group_size)
            .filter(|grp| grp.first().copied().flatten().is_some())
            .count()
    }
}

/// Per-rank half-chunk row ranges for Zig-Zag balanced context-parallel
/// attention (`half_a` normal, `half_b` flipped `(cp_group_size - 1 - cp_rank)`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ZigZagShardPlan {
    pub(crate) chunk_tokens: usize,
    pub(crate) half_tokens: usize,
    pub(crate) shard_tokens: usize,
    pub(crate) cp_group_size: usize,
    pub(crate) cp_rank: usize,
    pub(crate) zigzag: bool,
    pub(crate) half_a_start: usize,
    pub(crate) half_a_end: usize,
    pub(crate) half_b_start: usize,
    pub(crate) half_b_end: usize,
}

#[allow(dead_code)]
impl ZigZagShardPlan {
    /// Compute the exact `[start, end)` token slices owned by `cp_rank` inside
    /// a `chunk_tokens`-token CP chunk (`chunk_tokens` must be positive and
    /// divisible by `2 * cp_group_size`).
    #[must_use]
    pub(crate) fn compute(
        chunk_tokens: usize,
        cp_group_size: usize,
        cp_rank: usize,
        zigzag: bool,
    ) -> Option<Self> {
        let align = cp_group_size.checked_mul(2)?;
        if cp_group_size < 2
            || cp_rank >= cp_group_size
            || chunk_tokens == 0
            || !chunk_tokens.is_multiple_of(align)
        {
            return None;
        }
        let half_tokens = chunk_tokens / 2;
        let shard_tokens = half_tokens / cp_group_size;
        let half_a_start = cp_rank * shard_tokens;
        let half_a_end = half_a_start + shard_tokens;
        let b_slot = if zigzag {
            cp_group_size - 1 - cp_rank
        } else {
            cp_rank
        };
        let half_b_start = half_tokens + b_slot * shard_tokens;
        let half_b_end = half_b_start + shard_tokens;
        Some(Self {
            chunk_tokens,
            half_tokens,
            shard_tokens,
            cp_group_size,
            cp_rank,
            zigzag,
            half_a_start,
            half_a_end,
            half_b_start,
            half_b_end,
        })
    }

    /// Chronological block index permutation applied to `half_b`'s gathered
    /// `[cp_group_size, shard_tokens, cols]` tensor to restore exact
    /// chronological `[0..half_tokens)` order before `window_writer` and
    /// `global_kv.run_half(ratio=2)` commit.
    #[must_use]
    pub(crate) fn unflip_half_b_order(cp_group_size: usize, zigzag: bool) -> Vec<usize> {
        if zigzag {
            (0..cp_group_size).rev().collect()
        } else {
            (0..cp_group_size).collect()
        }
    }

    /// Exact causal DSA indexer FLOP skew `(max_rank - mean) / mean` in basis
    /// points across all `cp_group_size` ranks for a chunk starting at
    /// `prefix_len`. With `zigzag = true`, every rank's pair `(r, 2W-1-r)` sums
    /// to an identical mean position (`0 bps` skew even at `prefix_len == 0`).
    #[must_use]
    pub(crate) fn causal_dsa_flop_skew_bps(
        prefix_len: usize,
        chunk_tokens: usize,
        cp_group_size: usize,
        zigzag: bool,
    ) -> Option<u32> {
        let mut work = Vec::with_capacity(cp_group_size);
        for r in 0..cp_group_size {
            let plan = Self::compute(chunk_tokens, cp_group_size, r, zigzag)?;
            // Sum of (prefix_len + t + 1) across half_a and half_b rows.
            let sum_range = |start: usize, end: usize| -> u128 {
                let n = (end - start) as u128;
                let first = (prefix_len + start + 1) as u128;
                let last = (prefix_len + end) as u128;
                n * (first + last) / 2
            };
            work.push(
                sum_range(plan.half_a_start, plan.half_a_end)
                    + sum_range(plan.half_b_start, plan.half_b_end),
            );
        }
        let total: u128 = work.iter().sum();
        if total == 0 {
            return Some(0);
        }
        let max_w = *work.iter().max()?;
        let mean_num = total;
        let scaled_max = max_w.saturating_mul(cp_group_size as u128);
        let excess = scaled_max.saturating_sub(mean_num);
        let bps = excess.saturating_mul(10_000) / mean_num;
        u32::try_from(bps).ok()
    }
}

/// Key identifying a remote owner lane whose KV history is temporarily mirrored
/// on a CP helper rank across consecutive non-terminal Wide CP chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct CpHelperLeaseKey {
    pub(crate) owner_rank: usize,
    pub(crate) lane_uid: u64,
}

/// Active helper-side KV mirror state for one Wide CP prefill lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpHelperLeaseEntry {
    /// Number of prompt tokens committed into the helper rank's local KV pool.
    pub(crate) committed_tokens: usize,
    /// Number of local KV pages pinned by this helper lease.
    pub(crate) leased_pages: usize,
    /// Last world step that advanced this helper lease (for stale-lease GC).
    pub(crate) last_world_step: u64,
}

/// Fail-closed helper KV lease tracker ensuring multi-chunk Wide `CP4-EP4` /
/// `DP2-CP2-EP4` retains coherent history pages (`0..k*chunk`) on helper ranks
/// across chunks and deterministically reclaims pages on completion or abort.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpHelperLeaseTable {
    entries: BTreeMap<CpHelperLeaseKey, CpHelperLeaseEntry>,
    total_leased_pages: usize,
}

impl CpHelperLeaseTable {
    /// Committed prompt tokens currently mirrored on this helper rank for `key`
    /// (`0` if `key` is not leased).
    #[must_use]
    pub(crate) fn committed_tokens(&self, key: CpHelperLeaseKey) -> usize {
        self.entries.get(&key).map_or(0, |e| e.committed_tokens)
    }

    /// Record or advance a helper lease for `(owner_rank, lane_uid)` from
    /// `chunk_start..chunk_end`. Returns `Err` if `chunk_start` skips past the
    /// helper's `committed_tokens` (preventing silent missing-KV corruption).
    pub(crate) fn advance_chunk(
        &mut self,
        key: CpHelperLeaseKey,
        chunk_start: usize,
        chunk_end: usize,
        page_tokens: usize,
        world_step: u64,
    ) -> Result<usize, String> {
        if page_tokens == 0 || chunk_end <= chunk_start {
            return Err(format!(
                "invalid CP helper chunk [{chunk_start}..{chunk_end}) with page_tokens={page_tokens}"
            ));
        }
        let existing_committed = self.entries.get(&key).map_or(0, |e| e.committed_tokens);
        if chunk_start > existing_committed {
            return Err(format!(
                "CP helper lease gap for owner={} lane={}: chunk_start={chunk_start} > committed={existing_committed}",
                key.owner_rank, key.lane_uid
            ));
        }
        let new_committed = existing_committed.max(chunk_end);
        let new_pages = new_committed.div_ceil(page_tokens);
        let prev_pages = self.entries.get(&key).map_or(0, |e| e.leased_pages);
        let delta_pages = new_pages.saturating_sub(prev_pages);
        self.total_leased_pages = self.total_leased_pages.saturating_add(delta_pages);
        self.entries.insert(
            key,
            CpHelperLeaseEntry {
                committed_tokens: new_committed,
                leased_pages: new_pages,
                last_world_step: world_step,
            },
        );
        Ok(delta_pages)
    }

    /// Release one helper lease (on terminal handoff, completion, or abort) and
    /// return the number of reclaimed pages.
    pub(crate) fn release(&mut self, key: CpHelperLeaseKey) -> usize {
        if let Some(entry) = self.entries.remove(&key) {
            self.total_leased_pages = self.total_leased_pages.saturating_sub(entry.leased_pages);
            entry.leased_pages
        } else {
            0
        }
    }

    /// Reclaim all helper leases whose `last_world_step + stale_steps < now_step`
    /// (defensive leak guard if an owner lane aborted without an explicit release).
    #[cfg(test)]
    pub(crate) fn reclaim_stale(&mut self, now_step: u64, stale_steps: u64) -> usize {
        let mut reclaimed = 0usize;
        self.entries.retain(|_, entry| {
            let stale = entry.last_world_step.saturating_add(stale_steps) < now_step;
            if stale {
                reclaimed = reclaimed.saturating_add(entry.leased_pages);
            }
            !stale
        });
        self.total_leased_pages = self.total_leased_pages.saturating_sub(reclaimed);
        reclaimed
    }

    /// Total pages currently pinned across all active helper leases.
    #[must_use]
    pub(crate) fn total_leased_pages(&self) -> usize {
        self.total_leased_pages
    }

    /// Active lease count.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Sealed BAR1 P2P prefix hydration descriptor published by a Wide CP owner
/// when bootstrapping a warm prompt (`prompt_start > 0`) onto CP helper ranks
/// that do not yet mirror `[0..prompt_start)`.
#[derive(Clone, Debug)]
pub(crate) struct CpWarmPrefixHydration {
    pub(crate) src_rank: usize,
    pub(crate) src_slot: usize,
    /// Temporary snapshot-ring transfer row sealed on `src_rank` via rank-local
    /// `snapshot*` (`stream_sync`ed before publication, released only after
    /// `vote_group_ready` completes so every helper read finishes safely).
    pub(crate) src_tx_snap_row: usize,
    /// Owner's VRAM physical page IDs covering `[0..prompt_start)`
    /// (`prompt_start.div_ceil(page_tokens)` pages).
    pub(crate) src_pages: Vec<u32>,
    /// Whole-block `BlockDigest`s for `[0..prompt_start)` enabling helper-side
    /// local GDDR7 D2D dedup against resident `SessionCache` / `peer_block_cache`
    /// pages before pulling missing pages over PCIe BAR1 P2P.
    pub(crate) block_digests: Vec<crate::session_cache::BlockDigest>,
}

/// Immutable prompt slice metadata published by an active Wide CP owner rank to
/// its CP helper rank(s) inside [`CpWorldRelay`] (zero token copy via `Arc`).
#[derive(Clone, Debug)]
pub(crate) struct CpOwnerChunk {
    pub(crate) lane_uid: u64,
    pub(crate) ids: Arc<Vec<u32>>,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
    pub(crate) owner_generation: i64,
    pub(crate) sampling: ember_core::stage::Sampling,
    pub(crate) budget: u32,
    pub(crate) eos_count: usize,
    pub(crate) execution_rows: u64,
    pub(crate) cohort_seq: i64,
    /// Next exact-fit contiguous non-terminal Wide CP chunk `(graph, next_prompt_end)`
    /// immediately following `prompt_end`, enabling helper ranks to overlap
    /// Chunk `k + 1`'s Zig-Zag Engram gather while the GPU executes Chunk `k`.
    pub(crate) next_cp_lookahead: Option<(String, usize)>,
    /// Present on the first Wide CP chunk of a warm prompt (`prompt_start > 0`)
    /// so helpers pull `[0..prompt_start)` + sealed continuation state via BAR1
    /// P2P + `restore*` before voting ready. `None` for cold starts and all
    /// subsequent continuation chunks.
    pub(crate) warm_hydration: Option<CpWarmPrefixHydration>,
}

/// Maximum consecutive non-CP wide waves a helper retains an idle remote KV
/// mirror before releasing its VRAM pages (`32` waves easily spans
/// `defer_cp` interleaved `Decode`/`Speculative` waves while bounding
/// retention if a paused owner is delayed). Shared between `CpWorldRelay`
/// offer-time TTL gating and `WideCpHelperPool::reconcile_and_prune`.
pub(crate) const CP_HELPER_IDLE_TTL_STEPS: u64 = 32;

/// Owner publication for one `(world_step, owner_rank)` CP group step.
#[derive(Clone, Debug)]
pub(crate) enum CpOwnerPublish {
    /// Owner staged `[prompt_start..prompt_end)` and is ready to enter the
    /// 2-phase group commit vote.
    Chunk(CpOwnerChunk),
    /// Owner could not stage the elected CP graph (permanent graph/contract
    /// error); every rank in the CP group falls back in lockstep to
    /// `launch_dp_ep_zero_live` and marks the graph refused for the epoch.
    FallbackZeroLive,
    /// Owner detected a transient mirror loss or warm-prefix hydration seal
    /// failure (e.g. a helper pruned its mirror between offer and agree, or
    /// owner could not seal a warm `tx_snap_row`). Every rank in the CP group
    /// falls back in lockstep to `launch_dp_ep_zero_live` WITHOUT blacklisting
    /// the CP graph in `refused_upcast` and WITHOUT dropping intact sibling
    /// helper mirrors (preserving e.g. `CP4 -> CP2` downshift on the next wave).
    TransientFallbackZeroLive,
}

/// Per-lane committed KV mirror state across global ranks inside [`CpWorldRelay`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpWorldMirror {
    pub(crate) owner_generation: i64,
    pub(crate) committed_tokens: usize,
    /// Bitmask of global ranks (`1u8 << rank`) currently holding committed KV
    /// pages covering `[0..committed_tokens)`.
    pub(crate) mirrored_ranks_mask: u8,
    /// `world_step` when this mirror was last committed (`record_committed_group_at_step`).
    pub(crate) last_world_step: u64,
}

#[derive(Default)]
struct CpGroupVote {
    voted_mask: u8,
    all_ready: bool,
}

#[derive(Default)]
struct CpRelayInner {
    aborted: bool,
    mirrors: BTreeMap<CpHelperLeaseKey, CpWorldMirror>,
    publishes: BTreeMap<(u64, usize), CpOwnerPublish>,
    votes: BTreeMap<(u64, usize), CpGroupVote>,
}

/// Compute the global rank bitmask required to run a `cp_group_size` wave owned
/// by `owner_rank` in a `world_size`-rank world (`0` if invalid).
#[inline]
#[must_use]
pub(crate) fn cp_group_ranks_mask(
    owner_rank: usize,
    cp_group_size: usize,
    world_size: usize,
) -> u8 {
    if cp_group_size < 2
        || world_size > 8
        || owner_rank >= world_size
        || !world_size.is_multiple_of(cp_group_size)
    {
        return 0;
    }
    let group_base = (owner_rank / cp_group_size) * cp_group_size;
    let mut mask = 0u8;
    for r in group_base..(group_base + cp_group_size) {
        mask |= 1u8 << r;
    }
    mask
}

/// Same-process Wide `CP4-EP4` / `DP2-CP2-EP4` rendezvous & mirror-continuity
/// coordinator owned by [`super::RankWorld`].
///
/// Guarantees three invariants without any `unsafe` or cross-GPU P2P copies:
/// 1. **Bitmask mirror continuity:** a chunk starting at `prompt_start > 0` may
///    enter `cp_group_size` iff every rank in that group already holds committed
///    KV pages for `[0..prompt_start)` (`(mirrored_ranks_mask & req) == req`).
///    This allows zero-recompute `CP4 -> CP2` downshift while fail-closing
///    `CP2 -> CP4` when Ranks `{2, 3}` do not hold the prefix.
/// 2. **2-phase lockstep commit vote:** every rank in a CP group stages before
///    voting ready; if ANY rank fails staging or KV allocation, every rank in
///    that group receives `Ok(false)` and falls back together to
///    `launch_dp_ep_zero_live` so `DcpAllToAll` never gathers uninitialized KV.
/// 3. **Zero deadlock on abort:** `RankWorld::record_abort` calls
///    [`Self::notify_abort`] to wake every waiting helper immediately.
pub(crate) struct CpWorldRelay {
    world_size: usize,
    timeout: Duration,
    inner: Mutex<CpRelayInner>,
    cv: Condvar,
    /// Lock-free bitmask (`1u8 << r`) of ranks that currently own at least one
    /// active mirror entry in `inner.mirrors`.
    owner_mirror_mask: AtomicU8,
    /// Lock-free bitmask (`1u8 << r`) of ranks that currently hold at least one
    /// helper mirror bit for a lane owned by a DIFFERENT rank.
    helper_mirror_mask: AtomicU8,
}

impl CpWorldRelay {
    #[must_use]
    pub(crate) fn new(world_size: usize, timeout: Duration) -> Self {
        Self {
            world_size,
            timeout,
            inner: Mutex::new(CpRelayInner::default()),
            cv: Condvar::new(),
            owner_mirror_mask: AtomicU8::new(0),
            helper_mirror_mask: AtomicU8::new(0),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    fn refresh_mirror_masks(&self, g: &CpRelayInner) {
        let mut owners = 0u8;
        let mut helpers = 0u8;
        for (key, m) in &g.mirrors {
            if key.owner_rank < 8 {
                let owner_bit = 1u8 << key.owner_rank;
                owners |= owner_bit;
                helpers |= m.mirrored_ranks_mask & !owner_bit;
            }
        }
        self.owner_mirror_mask.store(owners, Ordering::Release);
        self.helper_mirror_mask.store(helpers, Ordering::Release);
    }

    /// Wake every helper waiting in [`Self::wait_owner_chunk`] or
    /// [`Self::vote_group_ready`] on world abort.
    pub(crate) fn notify_abort(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.aborted = true;
            g.publishes.clear();
            g.votes.clear();
            g.mirrors.clear();
            self.refresh_mirror_masks(&g);
            self.cv.notify_all();
        }
    }

    /// True iff `(owner_rank, lane_uid, owner_generation)` starting at
    /// `prompt_start` has full KV history across all `cp_group_size` ranks in
    /// its CP group (`prompt_start == 0` is always valid; `prompt_start > 0`
    /// requires exact committed token match and rank-mask superset).
    #[must_use]
    pub(crate) fn can_run_cp_chunk(
        &self,
        owner_rank: usize,
        lane_uid: u64,
        owner_generation: i64,
        prompt_start: usize,
        cp_group_size: usize,
    ) -> bool {
        self.can_run_cp_chunk_at_step(
            owner_rank,
            lane_uid,
            owner_generation,
            prompt_start,
            cp_group_size,
            None,
        )
    }

    /// Like [`Self::can_run_cp_chunk`], optionally gating `prompt_start > 0`
    /// offers on [`CP_HELPER_IDLE_TTL_STEPS`] against `current_world_step`
    /// (`Some(last_wide_world_step)` at offer time before `dp_ep_agree_step`;
    /// `None` after the agree barrier where every helper has already run
    /// `reconcile_and_prune`).
    #[must_use]
    pub(crate) fn can_run_cp_chunk_at_step(
        &self,
        owner_rank: usize,
        lane_uid: u64,
        owner_generation: i64,
        prompt_start: usize,
        cp_group_size: usize,
        current_world_step: Option<u64>,
    ) -> bool {
        self.can_run_cp_groups_at_step(
            owner_rank,
            lane_uid,
            owner_generation,
            prompt_start,
            [cp_group_size],
            current_world_step,
        )[0]
    }

    /// Check all offered group sizes against one committed prefix. The launch
    /// path still rechecks the selected group after the agreement barrier.
    #[must_use]
    pub(crate) fn can_run_cp_groups_at_step<const N: usize>(
        &self,
        owner_rank: usize,
        lane_uid: u64,
        owner_generation: i64,
        prompt_start: usize,
        groups: [usize; N],
        current_world_step: Option<u64>,
    ) -> [bool; N] {
        let required = groups.map(|group| cp_group_ranks_mask(owner_rank, group, self.world_size));
        if prompt_start == 0 {
            return required.map(|mask| mask != 0);
        }
        if required.iter().all(|&mask| mask == 0) {
            return [false; N];
        }
        let Ok(g) = self.inner.lock() else {
            return [false; N];
        };
        let key = CpHelperLeaseKey {
            owner_rank,
            lane_uid,
        };
        let Some(m) = g.mirrors.get(&key) else {
            return [false; N];
        };
        if g.aborted
            || m.owner_generation != owner_generation
            || m.committed_tokens != prompt_start
            || current_world_step.is_some_and(|step| {
                step.saturating_sub(m.last_world_step) > CP_HELPER_IDLE_TTL_STEPS
            })
        {
            return [false; N];
        }
        required.map(|mask| mask != 0 && (m.mirrored_ranks_mask & mask) == mask)
    }

    /// Record that all ranks in `(owner_rank, cp_group_size)` successfully
    /// committed `[0..committed_tokens)` for `(owner_rank, lane_uid)`.
    ///
    /// Live Wide execution uses [`Self::record_committed_group_at_step`] so
    /// offer-time TTL checks agree deterministically with helper pruning.
    pub(crate) fn record_committed_group(
        &self,
        owner_rank: usize,
        lane_uid: u64,
        owner_generation: i64,
        committed_tokens: usize,
        cp_group_size: usize,
    ) {
        self.record_committed_group_at_step(
            owner_rank,
            lane_uid,
            owner_generation,
            committed_tokens,
            cp_group_size,
            0,
        );
    }

    /// Record that all ranks in `(owner_rank, cp_group_size)` successfully
    /// committed `[0..committed_tokens)` for `(owner_rank, lane_uid)` at
    /// `world_step`.
    pub(crate) fn record_committed_group_at_step(
        &self,
        owner_rank: usize,
        lane_uid: u64,
        owner_generation: i64,
        committed_tokens: usize,
        cp_group_size: usize,
        world_step: u64,
    ) {
        let group_mask = cp_group_ranks_mask(owner_rank, cp_group_size, self.world_size);
        if group_mask == 0 || committed_tokens == 0 {
            return;
        }
        if let Ok(mut g) = self.inner.lock() {
            let key = CpHelperLeaseKey {
                owner_rank,
                lane_uid,
            };
            g.mirrors.insert(
                key,
                CpWorldMirror {
                    owner_generation,
                    committed_tokens,
                    mirrored_ranks_mask: group_mask,
                    last_world_step: world_step,
                },
            );
            self.refresh_mirror_masks(&g);
        }
    }

    /// Clear `rank`'s mirror bit from `key` when `rank` releases its helper
    /// lease, removing the entry once no helper rank remains mirrored.
    pub(crate) fn clear_rank_mirror(&self, rank: usize, key: CpHelperLeaseKey) {
        if rank >= 8 {
            return;
        }
        let bit = 1u8 << rank;
        let owner_bit = if key.owner_rank < 8 {
            1u8 << key.owner_rank
        } else {
            0
        };
        if let Ok(mut g) = self.inner.lock() {
            if let Some(m) = g.mirrors.get_mut(&key) {
                m.mirrored_ranks_mask &= !bit;
                if (m.mirrored_ranks_mask & !owner_bit) == 0 {
                    g.mirrors.remove(&key);
                }
                self.refresh_mirror_masks(&g);
            }
        }
    }

    /// Clear `rank`'s helper mirror bit from every tracked lane owned by OTHER
    /// ranks (called when `rank` releases all helper leases on non-CP steps,
    /// mode switch, or admission). Never clears `rank`'s own owner bit so a
    /// rank releasing stale helper leases for another owner retains CP
    /// continuation continuity on lanes it owns itself.
    pub(crate) fn clear_all_for_rank(&self, rank: usize) {
        if rank >= 8 {
            return;
        }
        if !self.has_any_helper_mirror(rank) {
            return;
        }
        let bit = 1u8 << rank;
        if let Ok(mut g) = self.inner.lock() {
            g.mirrors.retain(|key, m| {
                if key.owner_rank == rank {
                    return true;
                }
                m.mirrored_ranks_mask &= !bit;
                let owner_bit = if key.owner_rank < 8 {
                    1u8 << key.owner_rank
                } else {
                    0
                };
                (m.mirrored_ranks_mask & !owner_bit) != 0
            });
            self.refresh_mirror_masks(&g);
        }
    }

    /// Remove the tracked mirror entry for `(owner_rank, lane_uid)` once the
    /// owner advances that lane on a non-CP step, transitions to decode, or
    /// retires the lane. Helpers polling [`Self::is_rank_mirrored`] drop
    /// their stale mirror bindings immediately.
    pub(crate) fn invalidate_owner_lane(&self, owner_rank: usize, lane_uid: u64) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mirrors
                .remove(&CpHelperLeaseKey {
                    owner_rank,
                    lane_uid,
                })
                .is_some()
            {
                self.refresh_mirror_masks(&g);
            }
        }
    }

    /// Lock-free check: true iff `owner_rank` currently owns at least one
    /// tracked CP mirror entry.
    #[inline]
    #[must_use]
    pub(crate) fn has_owner_mirror(&self, owner_rank: usize) -> bool {
        owner_rank < 8
            && (self.owner_mirror_mask.load(Ordering::Acquire) & (1u8 << owner_rank)) != 0
    }

    /// Reconcile every mirror entry owned by `owner_rank` against its live
    /// lane cursor `(lane_uid, owner_generation, committed_tokens)`, evicting
    /// any entry where `still_at_cursor` returns `false`. Lock-free fast-path
    /// returns `0` immediately when `owner_rank` owns no mirrors.
    pub(crate) fn reconcile_owner_lanes<F>(
        &self,
        owner_rank: usize,
        mut still_at_cursor: F,
    ) -> usize
    where
        F: FnMut(u64, i64, usize) -> bool,
    {
        if !self.has_owner_mirror(owner_rank) {
            return 0;
        }
        let Ok(mut g) = self.inner.lock() else {
            return 0;
        };
        let before = g.mirrors.len();
        g.mirrors.retain(|key, m| {
            if key.owner_rank != owner_rank {
                return true;
            }
            still_at_cursor(key.lane_uid, m.owner_generation, m.committed_tokens)
        });
        let removed = before.saturating_sub(g.mirrors.len());
        if removed > 0 {
            self.refresh_mirror_masks(&g);
        }
        removed
    }

    /// Lock-free check: true iff `rank` currently holds at least one live
    /// helper mirror bit for a lane owned by a DIFFERENT rank.
    #[inline]
    #[must_use]
    pub(crate) fn has_any_helper_mirror(&self, rank: usize) -> bool {
        rank < 8 && (self.helper_mirror_mask.load(Ordering::Acquire) & (1u8 << rank)) != 0
    }

    /// True iff `rank` is still recorded as a live helper mirror for `key`
    /// (`key.owner_rank != rank` and `(mirrored_ranks_mask & (1u8 << rank)) != 0`).
    #[must_use]
    pub(crate) fn is_rank_mirrored(&self, rank: usize, key: CpHelperLeaseKey) -> bool {
        if rank >= 8 || key.owner_rank == rank || !self.has_any_helper_mirror(rank) {
            return false;
        }
        let bit = 1u8 << rank;
        let Ok(g) = self.inner.lock() else {
            return false;
        };
        !g.aborted
            && g.mirrors
                .get(&key)
                .is_some_and(|m| (m.mirrored_ranks_mask & bit) != 0)
    }

    /// Publish owner's chunk (or zero-live fallback) for `(world_step, owner_rank)`
    /// and prune stale entries older than `world_step.saturating_sub(4)`.
    pub(crate) fn publish_owner_chunk(
        &self,
        world_step: u64,
        owner_rank: usize,
        publish: CpOwnerPublish,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            if g.aborted {
                return;
            }
            let min_keep = world_step.saturating_sub(4);
            g.publishes.retain(|&(step, _), _| step >= min_keep);
            g.votes.retain(|&(step, _), _| step >= min_keep);
            g.publishes.insert((world_step, owner_rank), publish);
            self.cv.notify_all();
        }
    }

    /// Helper wait for owner's publication on `(world_step, owner_rank)`,
    /// bounded by `timeout` and immediately woken on [`Self::notify_abort`].
    pub(crate) fn wait_owner_chunk(
        &self,
        world_step: u64,
        owner_rank: usize,
        timeout: Duration,
    ) -> anyhow::Result<CpOwnerPublish> {
        let deadline = Instant::now() + timeout;
        let mut g = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("CP relay mutex poisoned"))?;
        loop {
            if g.aborted {
                anyhow::bail!("world aborted while waiting for CP owner {owner_rank} chunk");
            }
            if let Some(pub_val) = g.publishes.get(&(world_step, owner_rank)) {
                return Ok(pub_val.clone());
            }
            let now = Instant::now();
            if now >= deadline {
                anyhow::bail!(
                    "timed out waiting for CP owner {owner_rank} chunk at world_step={world_step}"
                );
            }
            let (guard, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .map_err(|_| anyhow::anyhow!("CP relay condvar poisoned"))?;
            g = guard;
        }
    }

    /// 2-phase lockstep commit vote across all `cp_group_size` ranks in
    /// `(world_step, owner_rank)`. Returns `Ok(true)` iff every rank in the CP
    /// group voted `ready == true`; returns `Ok(false)` if any rank failed
    /// staging so every rank falls back together to `launch_dp_ep_zero_live`.
    pub(crate) fn vote_group_ready(
        &self,
        world_step: u64,
        owner_rank: usize,
        cp_group_size: usize,
        rank: usize,
        ready: bool,
        timeout: Duration,
    ) -> anyhow::Result<bool> {
        let req_mask = cp_group_ranks_mask(owner_rank, cp_group_size, self.world_size);
        anyhow::ensure!(
            req_mask != 0 && rank < 8 && (req_mask & (1u8 << rank)) != 0,
            "invalid CP group vote rank={rank} owner={owner_rank} group={cp_group_size}"
        );
        let deadline = Instant::now() + timeout;
        let mut g = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("CP relay mutex poisoned"))?;
        if g.aborted {
            anyhow::bail!("world aborted during CP group ready vote");
        }
        let vote = g
            .votes
            .entry((world_step, owner_rank))
            .or_insert(CpGroupVote {
                voted_mask: 0,
                all_ready: true,
            });
        vote.voted_mask |= 1u8 << rank;
        vote.all_ready &= ready;
        self.cv.notify_all();
        loop {
            if g.aborted {
                anyhow::bail!("world aborted during CP group ready vote");
            }
            if let Some(v) = g.votes.get(&(world_step, owner_rank)) {
                if (v.voted_mask & req_mask) == req_mask {
                    return Ok(v.all_ready);
                }
            }
            let now = Instant::now();
            if now >= deadline {
                anyhow::bail!(
                    "timed out waiting for CP group vote owner={owner_rank} step={world_step}"
                );
            }
            let (guard, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .map_err(|_| anyhow::anyhow!("CP relay condvar poisoned"))?;
            g = guard;
        }
    }
}

/// Calibrated PCIe P2P KV-gather overhead in microseconds for one
/// `chunk_tokens` `CP4-EP4` or `DP2-CP2-EP4` encoder + layer-20 boundary wave.
///
/// Matches `deepseek41/decoder.py` (`17` non-source SWA encoder layers at
/// `512` bf16 = `1,024 B/tok`, `3` KV source layers `[2, 8, 14]` at `2,560`
/// bf16 = `5,120 B/tok`, and layer-20 YOCO boundary at `512` bf16 =
/// `1,024 B/tok`) over `DcpAllToAll` (`42` half-chunk launches × `8 µs`), or
/// optional Phase-2 post-compress KV (`178 B/tok` × 3 + `356 B/tok` boundary)
/// plus `128`-token SWA halos (`128 * 1,024 B * 2` per non-source layer).
#[must_use]
pub(crate) fn cp_prefill_kv_gather_us(
    chunk_tokens: usize,
    cp_group_size: usize,
    pcie_gb_s: f64,
    post_compress_halo: bool,
) -> f64 {
    if chunk_tokens == 0 || cp_group_size < 2 || !pcie_gb_s.is_finite() || pcie_gb_s <= 0.0 {
        return 0.0;
    }
    let peer_frac = (cp_group_size - 1) as f64 / cp_group_size as f64;
    let total_bytes_all_ranks = if post_compress_halo {
        let swa_halo_bytes = 17.0 * 2.0 * 128.0 * 1_024.0;
        let enc_kv_bytes = 3.0 * 178.0 * chunk_tokens as f64;
        let boundary_kv_bytes = 356.0 * chunk_tokens as f64;
        swa_halo_bytes + enc_kv_bytes + boundary_kv_bytes
    } else {
        // 17 non-source (512 bf16) + 3 kv_source (2560 bf16) + 1 layer-20 boundary (512 bf16)
        // = (17 * 1024 + 3 * 5120 + 1 * 1024) = 33,792 B/tok full-chunk volume.
        33_792.0 * chunk_tokens as f64
    };
    let wire_bytes_per_rank = total_bytes_all_ranks * peer_frac;
    let transfer_us = wire_bytes_per_rank / (pcie_gb_s * 1_000.0);
    let launch_us = 42.0 * 8.0;
    transfer_us + launch_us
}

/// Maximum per-GPU local query tokens for Wide `CP4-EP4` / `DP2-CP2-EP4` when
/// at least one rank holds parked active decode/speculative lanes (`Refs #2516`):
/// - `CP4`: `<= 4 * 2,048 = 8,192` (`cp4_prefill8192` ~185 ms or
///   `cp4_prefill4096` ~95 ms — strictly shorter per-wave ITL pause than
///   baseline 1-GPU `prefill4096` ~310 ms, while retiring 1–2× tokens at ~3.3×
///   throughput instead of idling 3 GPUs `ZeroLive`).
/// - `CP2`: prefers `<= 2 * 2,048 = 4,096` (`cp2_prefill4096` ~180 ms, -42%
///   ITL pause vs 1-GPU `prefill4096`), falling back to `cp2_prefill8192`
///   (~320 ms, matching `prefill4096`'s 4,096 local tokens/GPU) only when no
///   compact `<= 4,096` CP2 graph is offered.
pub(crate) const WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS: usize = 2_048;

fn helper_fits(helper: &DpEpRankStepReport, tokens: usize, warm_pages: usize) -> bool {
    if warm_pages > 0 {
        helper.cp_warm_helper_vram_pages >= warm_pages
    } else {
        helper
            .cp_helper_delta_tokens
            .is_none_or(|limit| tokens <= limit)
    }
}

fn best_cp4_candidate(
    reports: &[DpEpRankStepReport],
    owner: usize,
    max_tokens: usize,
) -> Option<&DpEpPrefillCandidate> {
    let mut delta_limit = usize::MAX;
    let mut warm_limit = usize::MAX;
    for (rank, helper) in reports.iter().enumerate() {
        if rank == owner {
            continue;
        }
        if helper.cp_helper_blocked {
            return None;
        }
        delta_limit = delta_limit.min(helper.cp_helper_delta_tokens.unwrap_or(usize::MAX));
        warm_limit = warm_limit.min(helper.cp_warm_helper_vram_pages);
    }
    let warm_needed_pages = &reports[owner].cp4_warm_needed_pages;
    reports[owner]
        .cp4_prefill_candidates
        .iter()
        .enumerate()
        .filter(|&(idx, c)| {
            let warm_need = warm_needed_pages.get(idx).copied().unwrap_or(0);
            crate::prefill_policy::cp_encoder_prefill_spec(&c.graph) == Some((4, c.capacity))
                && c.capacity <= max_tokens
                && c.tokens > 0
                && c.tokens <= c.capacity
                && if warm_need == 0 {
                    c.tokens <= delta_limit
                } else {
                    warm_need <= warm_limit
                }
        })
        .map(|(_, c)| c)
        .max_by(|a, b| {
            (a.tokens, a.capacity, a.graph.as_str()).cmp(&(b.tokens, b.capacity, b.graph.as_str()))
        })
}

/// Replace a lone encoder owner with one fixed CP2 pair. The other pair
/// participates only in the full-main EP exchange, never in the CP relay.
pub(super) fn try_decide_coexec_cp2(
    reports: &[DpEpRankStepReport],
    elected: &crate::dp_ep_schedule::ElectedDpEpPrefill,
    baseline: Option<&DpEpStepDecision>,
    generation: u64,
    world_step: u64,
    budget: usize,
    strips: super::dp_ep_prefill::EpStripPolicy,
) -> Option<DpEpStepDecision> {
    let crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
        complete: false,
        local_live_tokens: native,
        ..
    } = elected
    else {
        return None;
    };
    if reports.len() != 4 || strips.ep_coexec_prefill_max_tokens == 0 {
        return None;
    }
    let mut owners = native.iter().enumerate().filter(|(_, n)| **n > 0);
    let (owner, _) = owners.next()?;
    let source = &reports[owner];
    let helper = &reports[owner ^ 1];
    let source_coexec = source.coexec_cp2.as_deref()?;
    let helper_coexec = helper.coexec_cp2.as_deref()?;
    if source_coexec.candidates.is_empty()
        || owners.next().is_some()
        || helper.cp_helper_blocked
        || [source, helper]
            .iter()
            .any(|r| r.decode_lanes > 0 || r.spec_lanes > 0)
        || reports.iter().any(|r| {
            !r.cp_prefill_enabled
                || r.cp_group_sizes_mask & ember_core::CP_GROUP_BIT_2 == 0
                || r.cp_prefill_zigzag != source.cp_prefill_zigzag
        })
        || baseline.is_some_and(|b| {
            b.per_rank_actions.iter().enumerate().any(|(rank, a)| {
                rank != owner
                    && matches!(
                        a,
                        DpEpRankAction::Prefill(_)
                            | DpEpRankAction::PackedPrefill(_)
                            | DpEpRankAction::SplitVerify { .. }
                    )
            })
        })
    {
        return None;
    }

    let mut remaining = budget;
    let mut local = vec![0; 4];
    let mut actions = Vec::with_capacity(4);
    for (rank, r) in reports.iter().enumerate() {
        if rank / 2 == owner / 2 {
            continue;
        }
        let (action, tokens) = if r.decode_lanes > 0 {
            (
                DpEpRankAction::Decode(r.decode_graph.as_deref()?.to_owned()),
                r.decode_tokens.max(r.decode_lanes),
            )
        } else if r.spec_lanes > 0 {
            if r.native_masked_spec && !r.width_one_masked_ok {
                return None;
            }
            (
                DpEpRankAction::SpecWidthOne(r.spec_width_one_graph.as_deref()?.to_owned()),
                r.spec_lanes,
            )
        } else {
            (
                DpEpRankAction::ZeroLive(r.zero_live_full_main_graph.as_deref()?.to_owned()),
                0,
            )
        };
        if tokens > 0 && !strips.is_single_strip_non_prefill(tokens) {
            return None;
        }
        remaining = remaining.checked_sub(tokens)?;
        local[rank] = tokens;
        actions.push(action);
    }
    if remaining == budget {
        return None;
    }
    let max_cp = reports.iter().map(|r| r.cp_prefill_max_tokens).min()?;
    let cand = source_coexec
        .candidates
        .iter()
        .zip(&source_coexec.warm_needed_pages)
        .filter(|(c, pages)| {
            c.complete
                && c.tokens == c.capacity
                && c.tokens <= remaining
                && c.capacity <= max_cp
                && c.capacity / 2 <= WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS
                && c.capacity / 2 <= strips.ep_coexec_prefill_max_tokens
                && crate::prefill_policy::is_coexec_cp2_prefill(&c.graph)
                && crate::prefill_policy::cp_prefill_spec(&c.graph) == Some((2, c.capacity))
                && helper_coexec.graphs.contains(&c.graph)
                && helper_fits(helper, c.tokens, **pages)
        })
        .map(|(c, _)| c)
        .max_by_key(|c| c.tokens)?;
    let mut plan = CpWavePlan {
        topology: CpPrefillTopology::Dp2Cp2Pairs,
        graph: cand.graph.clone(),
        cp_group_size: 2,
        capacity: cand.capacity,
        zigzag: source.cp_prefill_zigzag,
        per_rank_owner: vec![None; 4],
        per_rank_cp_rank: vec![0, 1, 0, 1],
        per_rank_chunk_tokens: vec![0; 4],
        per_rank_local_tokens: vec![0; 4],
    };
    for rank in [owner & !1, owner | 1] {
        let tokens = cand.capacity / 2;
        local[rank] = tokens;
        plan.per_rank_owner[rank] = Some(owner);
        plan.per_rank_chunk_tokens[rank] = cand.tokens;
        plan.per_rank_local_tokens[rank] = tokens;
        actions.insert(rank, DpEpRankAction::Prefill(cand.graph.clone()));
    }
    let graph = format!(
        "hetero:{}",
        actions
            .iter()
            .map(DpEpRankAction::graph)
            .collect::<Vec<_>>()
            .join("|")
    );
    Some(DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation,
        world_step,
        fingerprint: dp_ep_step_fingerprint(5, world_step, &graph, &local),
        graph,
        per_rank_actions: actions,
        active_ranks: local.iter().map(|&t| t > 0).collect(),
        local_live_tokens: local,
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: Some(Box::new(plan)),
    })
}

/// Owners are in rank order, with at most one per pair. A compact common
/// graph wins over every larger graph when decode is parked, even if it
/// appears later in the catalog.
fn best_common_cp2<'a>(
    reports: &'a [DpEpRankStepReport],
    owners: &[usize],
    cap_limit: usize,
    parked: bool,
) -> Option<&'a DpEpPrefillCandidate> {
    let first = owners[0];
    let mut best = None;
    for (idx, cand) in reports[first].cp2_prefill_candidates.iter().enumerate() {
        let compact = parked && cand.capacity <= 2 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS;
        if cand.capacity > cap_limit
            || cand.tokens == 0
            || cand.tokens > cand.capacity
            || crate::prefill_policy::cp2_prefill_capacity(&cand.graph) != Some(cand.capacity)
        {
            continue;
        }
        let fits = |owner: usize, idx: usize, tokens: usize| {
            let warm = reports[owner]
                .cp2_warm_needed_pages
                .get(idx)
                .copied()
                .unwrap_or(0);
            helper_fits(&reports[owner ^ 1], tokens, warm)
        };
        if !fits(first, idx, cand.tokens) {
            continue;
        }
        let mut total = cand.tokens;
        if let Some(&other) = owners.get(1) {
            let Some((_, peer)) = reports[other]
                .cp2_prefill_candidates
                .iter()
                .enumerate()
                .find(|(i, c)| {
                    c.graph == cand.graph
                        && c.tokens > 0
                        && c.tokens <= c.capacity
                        && fits(other, *i, c.tokens)
                })
            else {
                continue;
            };
            total = total.saturating_add(peer.tokens);
        }
        let score = (compact, total, cand.graph.as_str());
        if best.is_none_or(|(previous, _)| score > previous) {
            best = Some((score, cand));
        }
    }
    best.map(|(_, cand)| cand)
}

/// Elect a lockstep `CP4-EP4` or `DP2-CP2-EP4` wave when the baseline
/// `EncoderOnly` wave would otherwise leave 50–75% of GPUs `ZeroLive` idle.
///
/// Safe with parked active decode/speculative lanes (`Refs #2516`):
/// - Only called on already-elected `EncoderOnly` prefill waves where decoders
///   are already parked (and `rank_group.rs` `defer_cp` yields back to decode
///   after one CP wave).
/// - Every CP-wired rank unconditionally computes helper readiness (non-colliding
///   scratch slot plus VRAM headroom strictly above `needed + max(64, 4 * D)`)
///   into `report.cp_helper_blocked`, and [`try_decide_cp_prefill`] enforces
///   `!reports[h].cp_helper_blocked` on every assigned helper rank (`h != owner`
///   for `CP4`, `owner ^ 1` for `DP2-CP2`). Thus VRAM-tight owners can still run
///   CP when their helpers are ready, while candidate-holding ranks can never be
///   drafted as helpers unsafely.
/// - When any rank has parked decoders, caps `CP4` at
///   `4 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS` (`8,192`) and `CP2` at
///   `<= 4 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS` (`8,192`, preferring
///   compact `<= 2 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS` = `4,096`) so
///   per-wave ITL stays bounded and matches helper headroom unconditionally.
///
/// Fail-closed guard: returns `None` unless every rank explicitly sets
/// `report.cp_prefill_enabled == true` (ensuring live callers never elect a CP
/// wave without helper-side chunk staging and VRAM headroom wired).
pub(crate) fn try_decide_cp_prefill(
    reports: &[DpEpRankStepReport],
    enc_live: &[usize],
    generation: u64,
    world_step: u64,
) -> Option<DpEpStepDecision> {
    let world = reports.len();
    if world != 2 && world != 4 {
        return None;
    }
    if !reports.iter().all(|r| r.cp_prefill_enabled) {
        return None;
    }
    let max_tokens = reports
        .iter()
        .map(|r| r.cp_prefill_max_tokens)
        .min()
        .unwrap_or(0);
    let group_mask = reports
        .iter()
        .fold(u8::MAX, |acc, r| acc & r.cp_group_sizes_mask);
    if max_tokens == 0 || group_mask == 0 {
        return None;
    }
    let zigzag = reports.iter().all(|r| r.cp_prefill_zigzag);

    // Three active owners already occupy at least 75% of the fleet.
    let mut owners = [0usize; 2];
    let mut count = 0;
    for (rank, &tokens) in enc_live.iter().take(world).enumerate() {
        if tokens > 0 {
            *owners.get_mut(count)? = rank;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let active_owners = &owners[..count];
    let parked_decode: usize = reports
        .iter()
        .map(|r| r.decode_lanes.saturating_add(r.spec_lanes))
        .sum();
    let any_rank_has_decode = parked_decode > 0;
    let cp4_max_tokens = if any_rank_has_decode {
        max_tokens.min(4 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS)
    } else {
        max_tokens
    };

    let supports_cp4 = (group_mask & ember_core::CP_GROUP_BIT_4) != 0;
    let supports_cp2 = (group_mask & ember_core::CP_GROUP_BIT_2) != 0;

    // Priority 1: `CP4-EP4` when a single lone prompt owns the `EncoderOnly`
    // wave on W=4. Uncapped (`16,384`) when decode-free; ITL-capped to
    // `<= 8,192` (`<= 2,048` local tok/GPU, ~95-185 ms vs ~310 ms 1-GPU
    // `prefill4096`) when any rank holds parked decoders.
    if world == 4 && supports_cp4 && active_owners.len() == 1 {
        let owner = active_owners[0];
        if let Some(cand) = best_cp4_candidate(reports, owner, cp4_max_tokens) {
            let chunk_tokens = cand.tokens.max(1);
            let local_tokens = chunk_tokens.div_ceil(4).min(cand.capacity / 4).max(1);
            let local_live_tokens = vec![local_tokens; 4];
            let active_ranks = vec![true; 4];
            let plan = CpWavePlan {
                topology: CpPrefillTopology::Cp4AllRanks,
                graph: cand.graph.clone(),
                cp_group_size: 4,
                capacity: cand.capacity,
                zigzag,
                per_rank_owner: vec![Some(owner); 4],
                per_rank_cp_rank: vec![0, 1, 2, 3],
                per_rank_chunk_tokens: vec![chunk_tokens; 4],
                per_rank_local_tokens: local_live_tokens.clone(),
            };
            let fingerprint =
                dp_ep_step_fingerprint(6, world_step, &cand.graph, &local_live_tokens);
            return Some(DpEpStepDecision {
                kind: DpEpStepKind::Prefill,
                generation,
                world_step,
                graph: cand.graph.clone(),
                per_rank_actions: Vec::new(),
                local_live_tokens,
                active_ranks,
                fingerprint,
                split_midpoint_verify: None,
                hetero_parked_decode: parked_decode,
                fleet_live_lanes: 0,
                hetero_split: None,
                cp_prefill: Some(Box::new(plan)),
            });
        }
    }

    // Priority 2: `DP2-CP2-EP4` (W=4 fixed contiguous pairs `{0,1}` & `{2,3}`,
    // or W=2 single pair `{0,1}`). Partner helper slot & decode-VRAM-reserve
    // safety is enforced per assigned partner via `!reports[owner ^ 1].cp_helper_blocked`;
    // when decoders are active, prefer compact `<= 4,096` (`2,048` local tok/GPU,
    // ~180 ms) before falling back to `<= cp4_max_tokens` (`<= 8,192`, matching
    // helper headroom unconditionally).
    let mut same_pair_collision = false;
    let mut cp2_blocked = false;
    if supports_cp2 {
        for (idx, &owner) in active_owners.iter().enumerate() {
            if idx > 0 && owner / 2 == active_owners[0] / 2 {
                // Two owners inside the same pair `{0,1}` or `{2,3}` cannot run
                // simultaneously in one CP2 group.
                same_pair_collision = true;
                cp2_blocked = true;
                break;
            }
            let helper = owner ^ 1;
            if reports[helper].cp_helper_blocked {
                cp2_blocked = true;
                break;
            }
        }

        if !cp2_blocked {
            if let Some(cand) =
                best_common_cp2(reports, active_owners, cp4_max_tokens, any_rank_has_decode)
            {
                let mut per_rank_owner = vec![None; world];
                let mut per_rank_chunk_tokens = vec![0usize; world];
                let mut local_live_tokens = vec![0usize; world];
                let mut all_found = true;
                for &owner in active_owners {
                    // Preserve the first matching row for each owner at replay.
                    let Some(row) = reports[owner]
                        .cp2_prefill_candidates
                        .iter()
                        .find(|c| c.graph == cand.graph)
                    else {
                        all_found = false;
                        break;
                    };
                    let chunk = row.tokens.max(1);
                    let local = chunk.div_ceil(2).min(cand.capacity / 2).max(1);
                    for rank in [owner, owner ^ 1] {
                        per_rank_owner[rank] = Some(owner);
                        per_rank_chunk_tokens[rank] = chunk;
                        local_live_tokens[rank] = local;
                    }
                }
                if all_found {
                    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
                    let plan = CpWavePlan {
                        topology: CpPrefillTopology::Dp2Cp2Pairs,
                        graph: cand.graph.clone(),
                        cp_group_size: 2,
                        capacity: cand.capacity,
                        zigzag,
                        per_rank_owner,
                        per_rank_cp_rank: (0..world).map(|r| r % 2).collect(),
                        per_rank_chunk_tokens,
                        per_rank_local_tokens: local_live_tokens.clone(),
                    };
                    let fingerprint =
                        dp_ep_step_fingerprint(6, world_step, &cand.graph, &local_live_tokens);
                    return Some(DpEpStepDecision {
                        kind: DpEpStepKind::Prefill,
                        generation,
                        world_step,
                        graph: cand.graph.clone(),
                        per_rank_actions: Vec::new(),
                        local_live_tokens,
                        active_ranks,
                        fingerprint,
                        split_midpoint_verify: None,
                        hetero_parked_decode: parked_decode,
                        fleet_live_lanes: 0,
                        hetero_split: None,
                        cp_prefill: Some(Box::new(plan)),
                    });
                }
            }
        }
    }

    // Priority 3: If 2 owners collided in the same CP2 pair (e.g., prefix
    // affinity pinned both to `{0, 1}` while `{2, 3}` are idle), upgrade to
    // `CP4-EP4` ONLY when a single `cp4_prefill{T}` step (respecting
    // `cp4_max_tokens`) carries strictly more tokens than the combined native
    // 2-rank step (`T > sum_native`), selecting the longest-waited owner for
    // fair round-robin progress.
    if same_pair_collision && world == 4 && supports_cp4 && active_owners.len() == 2 {
        let native_sum: usize = active_owners.iter().map(|&r| enc_live[r]).sum();
        let best_owner = active_owners
            .iter()
            .filter_map(|&owner| {
                let cand = best_cp4_candidate(reports, owner, cp4_max_tokens)?;
                if cand.tokens <= native_sum {
                    return None;
                }
                let max_wait = reports[owner]
                    .prefill_candidate_waits
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0);
                Some((max_wait, cand.tokens, std::cmp::Reverse(owner), owner, cand))
            })
            .max_by_key(|&(w, t, rev_o, _, _)| (w, t, rev_o));
        if let Some((_, _, _, owner, cand)) = best_owner {
            let chunk_tokens = cand.tokens.max(1);
            let local_tokens = chunk_tokens.div_ceil(4).min(cand.capacity / 4).max(1);
            let local_live_tokens = vec![local_tokens; 4];
            let active_ranks = vec![true; 4];
            let plan = CpWavePlan {
                topology: CpPrefillTopology::Cp4AllRanks,
                graph: cand.graph.clone(),
                cp_group_size: 4,
                capacity: cand.capacity,
                zigzag,
                per_rank_owner: vec![Some(owner); 4],
                per_rank_cp_rank: vec![0, 1, 2, 3],
                per_rank_chunk_tokens: vec![chunk_tokens; 4],
                per_rank_local_tokens: local_live_tokens.clone(),
            };
            let fingerprint =
                dp_ep_step_fingerprint(6, world_step, &cand.graph, &local_live_tokens);
            return Some(DpEpStepDecision {
                kind: DpEpStepKind::Prefill,
                generation,
                world_step,
                graph: cand.graph.clone(),
                per_rank_actions: Vec::new(),
                local_live_tokens,
                active_ranks,
                fingerprint,
                split_midpoint_verify: None,
                hetero_parked_decode: parked_decode,
                fleet_live_lanes: 0,
                hetero_split: None,
                cp_prefill: Some(Box::new(plan)),
            });
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cp_report(_rank: usize) -> DpEpRankStepReport {
        let mut r = DpEpRankStepReport {
            cp_prefill_enabled: true,
            cp_prefill_max_tokens: 16_384,
            cp_group_sizes_mask: ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4,
            cp_prefill_zigzag: true,
            ..DpEpRankStepReport::default()
        };
        r.continuous = true;
        r
    }

    fn mixed_reports(owner: usize) -> Vec<DpEpRankStepReport> {
        let mut reports: Vec<_> = (0..4).map(base_cp_report).collect();
        let graph = "coexec_cp2_prefill4096-no-mtp";
        for r in &mut reports {
            r.ep_hetero_recv_tokens = 4104;
            r.ep_coexec_prefill_max_tokens = 2048;
            r.ep_prefill_tbo_min_tokens = 1024;
            r.ep_max_local_tokens = 1023;
            r.zero_live_encoder_graph = Some(Arc::from("prefill128"));
            r.zero_live_full_main_graph = Some(Arc::from("decode1"));
            r.coexec_cp2
                .get_or_insert_with(Default::default)
                .graphs
                .push(graph.into());
        }
        reports[owner]
            .prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "prefill4096-no-mtp".into(),
                capacity: 4096,
                tokens: 4096,
                native: true,
                complete: false,
            });
        let owner_coexec = reports[owner]
            .coexec_cp2
            .get_or_insert_with(Default::default);
        owner_coexec.candidates.push(DpEpPrefillCandidate {
            graph: graph.into(),
            capacity: 4096,
            tokens: 4096,
            native: false,
            complete: true,
        });
        owner_coexec.warm_needed_pages.push(0);
        reports[owner ^ 2].decode_graph = Some("decode8".into());
        reports[owner ^ 2].decode_lanes = 8;
        reports
    }

    #[test]
    fn coexec_cp2_elects_fixed_pair_and_preserves_sibling_decode() {
        for owner in 0..4 {
            let reports = mixed_reports(owner);
            let d = super::super::decide_dp_ep_step(&reports);
            assert_eq!(d.kind, DpEpStepKind::HeteroMain);
            assert_eq!(d.hetero_prefill_tokens(), (4096, 4096));
            let (mut waited, mut bypassed) = (2, 1);
            crate::dp_ep_schedule::update_hetero_prefill_counters(
                &d,
                owner ^ 1,
                true,
                &mut waited,
                &mut bypassed,
            );
            assert_eq!((waited, bypassed), (2, 2));
            let cp = d.cp_prefill.unwrap();
            assert_eq!(cp.active_prompt_groups(), 1);
            for rank in [owner, owner ^ 1] {
                assert_eq!(cp.per_rank_owner[rank], Some(owner));
                assert_eq!(cp.per_rank_cp_rank[rank], rank % 2);
                assert_eq!(d.local_live_tokens[rank], 2048);
                assert_eq!(
                    d.per_rank_actions[rank],
                    DpEpRankAction::Prefill(cp.graph.clone())
                );
            }
            assert_eq!(d.local_live_tokens.iter().sum::<usize>(), 4104);
            assert_eq!(
                d.per_rank_actions[owner ^ 2],
                DpEpRankAction::Decode("decode8".into())
            );
            assert_eq!(
                d.per_rank_actions[owner ^ 3],
                DpEpRankAction::ZeroLive("decode1".into())
            );
        }
    }

    #[test]
    fn coexec_cp2_checks_live_shards_warm_headroom_and_signed_limits() {
        let elect = |reports: &[DpEpRankStepReport]| {
            let elected = crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
                graph: "prefill4096-no-mtp".into(),
                capacity: 4096,
                complete: false,
                local_live_tokens: vec![4096, 0, 0, 0],
            };
            try_decide_coexec_cp2(
                reports,
                &elected,
                None,
                7,
                11,
                4104,
                super::super::dp_ep_prefill::EpStripPolicy::from_reports(reports),
            )
        };
        let mut r = mixed_reports(0);
        r[0].coexec_cp2.as_deref_mut().unwrap().candidates[0].tokens = 3072;
        assert!(elect(&r).is_none());
        r[0].coexec_cp2.as_deref_mut().unwrap().candidates[0].tokens = 4096;
        assert_eq!(elect(&r).unwrap().local_live_tokens, [2048, 2048, 8, 0]);
        r[0].coexec_cp2.as_deref_mut().unwrap().warm_needed_pages[0] = 10;
        r[1].cp_warm_helper_vram_pages = 9;
        assert!(elect(&r).is_none());
        r[1].cp_warm_helper_vram_pages = 10;
        assert!(elect(&r).is_some());
        r[3].spec_lanes = 1;
        r[3].spec_width_one_graph = Some("speculative1x1".into());
        assert!(elect(&r).is_none());
        r[2].decode_lanes -= 1;
        assert!(matches!(
            elect(&r).unwrap().per_rank_actions[3],
            DpEpRankAction::SpecWidthOne(_)
        ));
        r[3].native_masked_spec = true;
        r[3].width_one_masked_ok = false;
        assert!(elect(&r).is_none());
        r[3].native_masked_spec = false;
        r[1].cp_helper_blocked = true;
        assert!(elect(&r).is_none());
        r[1].cp_helper_blocked = false;
        r[2].ep_coexec_prefill_max_tokens = 2047;
        assert!(elect(&r).is_none());
        r[2].ep_coexec_prefill_max_tokens = 2048;
        r[1].coexec_cp2.as_deref_mut().unwrap().graphs.clear();
        assert!(elect(&r).is_none());
        r[0].coexec_cp2.as_deref_mut().unwrap().candidates.clear();
        assert!(elect(&r).is_none());
    }

    #[test]
    fn zigzag_shard_plan_balances_dsa_causal_flops_and_reconstructs_chronologically() {
        for (chunk, cp) in [(4096, 4), (8192, 4), (16_384, 4), (4096, 2), (8192, 2)] {
            // Exact bijective coverage of [0..chunk) across all cp ranks.
            let mut seen = vec![false; chunk];
            let half = chunk / 2;
            let st = half / cp;
            let mut gathered_b: Vec<Vec<usize>> = Vec::with_capacity(cp);
            for r in 0..cp {
                let plan = ZigZagShardPlan::compute(chunk, cp, r, true).unwrap();
                assert_eq!(plan.half_a_end - plan.half_a_start, st);
                assert_eq!(plan.half_b_end - plan.half_b_start, st);
                for slot in &mut seen[plan.half_a_start..plan.half_a_end] {
                    assert!(!*slot);
                    *slot = true;
                }
                let mut b_block = Vec::with_capacity(st);
                for (offset, slot) in seen[plan.half_b_start..plan.half_b_end]
                    .iter_mut()
                    .enumerate()
                {
                    assert!(!*slot);
                    *slot = true;
                    b_block.push(plan.half_b_start + offset);
                }
                gathered_b.push(b_block);
            }
            assert!(seen.iter().all(|&x| x));

            // Un-flipping gathered half_b blocks restores exact [half..chunk) order.
            let unflip = ZigZagShardPlan::unflip_half_b_order(cp, true);
            let reconstructed: Vec<usize> = unflip
                .into_iter()
                .flat_map(|slot| gathered_b[slot].iter().copied())
                .collect();
            let expected: Vec<usize> = (half..chunk).collect();
            assert_eq!(reconstructed, expected);

            // Causal DSA FLOP skew: exact 0 bps with Zig-Zag vs large skew without.
            let zz_skew = ZigZagShardPlan::causal_dsa_flop_skew_bps(0, chunk, cp, true).unwrap();
            let linear_skew =
                ZigZagShardPlan::causal_dsa_flop_skew_bps(0, chunk, cp, false).unwrap();
            assert_eq!(
                zz_skew, 0,
                "Zig-Zag must yield 0 bps skew for ({chunk}, CP{cp})"
            );
            assert!(
                linear_skew >= 2_400,
                "un-zig-zagged causal skew should be ~25%+, got {linear_skew} bps"
            );
        }
    }

    #[test]
    fn cp4_elects_for_lone_owner_and_dp2_cp2_elects_for_two_pair_owners() {
        // Case 1: Lone cold prompt on rank 0 -> CP4-EP4 (all 4 ranks active).
        let mut r_cp4: Vec<DpEpRankStepReport> = (0..4).map(base_cp_report).collect();
        r_cp4[0].cp4_prefill_candidates.push(DpEpPrefillCandidate {
            graph: "cp4_prefill16384".to_string(),
            capacity: 16_384,
            tokens: 16_384,
            complete: false,
            native: true,
        });
        let dec = try_decide_cp_prefill(&r_cp4, &[4096, 0, 0, 0], 1, 10)
            .expect("lone owner elects CP4-EP4");
        assert_eq!(dec.kind, DpEpStepKind::Prefill);
        assert_eq!(dec.graph, "cp4_prefill16384");
        assert_eq!(dec.local_live_tokens, vec![4096, 4096, 4096, 4096]);
        let plan = dec.cp_prefill.expect("cp_prefill plan");
        assert_eq!(plan.topology, CpPrefillTopology::Cp4AllRanks);
        assert_eq!(plan.per_rank_owner, vec![Some(0); 4]);
        assert_eq!(plan.active_prompt_groups(), 1);

        // With parked decode lanes, `cp4_prefill16384` (~358 ms) is ITL-capped
        // out of CP4, while `cp4_prefill8192` (~185 ms, 2,048 local tok/GPU)
        // coexists with parked decoders across all 4 GPUs!
        r_cp4[2].decode_lanes = 4;
        assert!(
            try_decide_cp_prefill(&r_cp4, &[4096, 0, 0, 0], 1, 11).is_none(),
            "cp4_prefill16384 alone must be ITL-capped when active decoders are parked"
        );
        r_cp4[0].cp4_prefill_candidates.push(DpEpPrefillCandidate {
            graph: "cp4_prefill8192".to_string(),
            capacity: 8_192,
            tokens: 8_192,
            complete: false,
            native: true,
        });
        let dec_coexist = try_decide_cp_prefill(&r_cp4, &[4096, 0, 0, 0], 1, 11)
            .expect("cp4_prefill8192 coexists with parked decoders");
        assert_eq!(dec_coexist.graph, "cp4_prefill8192");
        assert_eq!(dec_coexist.local_live_tokens, vec![2048, 2048, 2048, 2048]);
        assert_eq!(dec_coexist.hetero_parked_decode, 4);
        r_cp4[0].decode_lanes = 1;
        let dec_owner_decode = try_decide_cp_prefill(&r_cp4, &[4096, 0, 0, 0], 1, 13)
            .expect("owner with parked decode lane also coexists on cp4_prefill8192");
        assert_eq!(dec_owner_decode.graph, "cp4_prefill8192");
        assert_eq!(dec_owner_decode.hetero_parked_decode, 5);
        r_cp4[0].decode_lanes = 0;

        // Fail-closed: if cp_prefill_enabled is false on any rank (e.g. tight decode VRAM reserve),
        // CP4 must refuse!
        r_cp4[2].decode_lanes = 0;
        r_cp4[3].cp_prefill_enabled = false;
        assert!(try_decide_cp_prefill(&r_cp4, &[4096, 0, 0, 0], 1, 12).is_none());

        // Case 2: Two concurrent cold prompts across pairs {0,1} (owner 0) and {2,3} (owner 3)
        // -> DP2-CP2-EP4!
        let mut r_cp2: Vec<DpEpRankStepReport> = (0..4).map(base_cp_report).collect();
        for owner in [0usize, 3usize] {
            r_cp2[owner]
                .cp2_prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: "cp2_prefill8192".to_string(),
                    capacity: 8_192,
                    tokens: 8_192,
                    complete: false,
                    native: true,
                });
        }
        let dec2 = try_decide_cp_prefill(&r_cp2, &[4096, 0, 0, 4096], 1, 20)
            .expect("2 pair owners elect DP2-CP2-EP4");
        assert_eq!(dec2.graph, "cp2_prefill8192");
        assert_eq!(dec2.local_live_tokens, vec![4096, 4096, 4096, 4096]);
        let plan2 = dec2.cp_prefill.expect("cp2 plan");
        assert_eq!(plan2.topology, CpPrefillTopology::Dp2Cp2Pairs);
        assert_eq!(
            plan2.per_rank_owner,
            vec![Some(0), Some(0), Some(3), Some(3)]
        );
        assert_eq!(plan2.per_rank_cp_rank, vec![0, 1, 0, 1]);
        assert_eq!(plan2.active_prompt_groups(), 2);

        // Two owners inside the SAME pair {0, 1} without a wider CP4 upgrade must NOT elect CP2.
        assert!(try_decide_cp_prefill(&r_cp2, &[4096, 4096, 0, 0], 1, 21).is_none());
        // If one of those same-pair owners has a strictly wider CP4 candidate (16384 > 4096+4096),
        // Priority 3 upgrades to CP4-EP4 (2x step tokens across all 4 GPUs) rather than idling {2,3}.
        r_cp2[0].cp4_prefill_candidates.push(DpEpPrefillCandidate {
            graph: "cp4_prefill16384".to_string(),
            capacity: 16_384,
            tokens: 16_384,
            complete: false,
            native: true,
        });
        let dec_fallback = try_decide_cp_prefill(&r_cp2, &[4096, 4096, 0, 0], 1, 23)
            .expect("same-pair 2-owner wave upgrades to wider CP4-EP4");
        assert_eq!(dec_fallback.graph, "cp4_prefill16384");
        assert_eq!(
            dec_fallback.cp_prefill.expect("cp4 fallback").topology,
            CpPrefillTopology::Cp4AllRanks
        );
        // Decode-coexisting CP2: prefers compact `cp2_prefill4096` (2,048 local tok/GPU,
        // ~180 ms, -42% ITL vs `prefill4096`) when offered, and falls back to `cp2_prefill8192`
        // only when no compact CP2 graph is offered; `cp_prefill_enabled = false` still fails closed.
        let mut r_cp2_mixed = r_cp2.clone();
        r_cp2_mixed[0].cp4_prefill_candidates.clear();
        r_cp2_mixed[2].decode_lanes = 2;
        r_cp2_mixed[1].decode_lanes = 2;
        let dec_pair_fallback = try_decide_cp_prefill(&r_cp2_mixed, &[4096, 0, 0, 0], 1, 24)
            .expect("falls back to cp2_prefill8192 when no compact cp2_prefill4096 is offered");
        assert_eq!(dec_pair_fallback.graph, "cp2_prefill8192");
        assert_eq!(dec_pair_fallback.hetero_parked_decode, 4);
        let p_only = dec_pair_fallback.cp_prefill.expect("pair-only cp2");
        assert_eq!(p_only.topology, CpPrefillTopology::Dp2Cp2Pairs);
        assert_eq!(p_only.per_rank_owner, vec![Some(0), Some(0), None, None]);
        for owner in [0usize, 3usize] {
            r_cp2_mixed[owner]
                .cp2_prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: "cp2_prefill4096".to_string(),
                    capacity: 4_096,
                    tokens: 4_096,
                    complete: false,
                    native: true,
                });
        }
        let dec_compact = try_decide_cp_prefill(&r_cp2_mixed, &[4096, 0, 0, 4096], 1, 25)
            .expect("2 cross-pair owners with parked decoders prefer compact cp2_prefill4096");
        assert_eq!(dec_compact.graph, "cp2_prefill4096");
        assert_eq!(dec_compact.local_live_tokens, vec![2048, 2048, 2048, 2048]);
        assert_eq!(dec_compact.hetero_parked_decode, 4);
        // An offered compact graph does not preempt a larger common graph
        // when only its warm-prefix budget fails on the second helper.
        r_cp2_mixed[3].cp2_warm_needed_pages = vec![0, 12];
        r_cp2_mixed[2].cp_warm_helper_vram_pages = 11;
        let wide = try_decide_cp_prefill(&r_cp2_mixed, &[4096, 0, 0, 4096], 1, 25).unwrap();
        assert_eq!(wide.graph, "cp2_prefill8192");
        r_cp2_mixed[2].cp_warm_helper_vram_pages = 12;
        let compact = try_decide_cp_prefill(&r_cp2_mixed, &[4096, 0, 0, 4096], 1, 25).unwrap();
        assert_eq!(compact.graph, "cp2_prefill4096");
        r_cp2_mixed[1].cp_prefill_enabled = false;
        assert!(try_decide_cp_prefill(&r_cp2_mixed, &[4096, 0, 0, 4096], 1, 26).is_none());
        r_cp2_mixed[1].cp_prefill_enabled = true;

        // `cp_helper_blocked` strictly protects assigned helpers across all 3 priorities:
        // (a) Priority 1 (CP4) with non-partner rank 2 blocked gracefully downgrades to
        //     Priority 2 (`DP2-CP2`) on pair `{0, 1}` because rank 1 is helper-ready and
        //     pair `{2, 3}` runs `ZeroLive` (0 helper slots / 0 KV pages).
        let mut r_blk = r_cp2_mixed.clone();
        r_blk[0].cp4_prefill_candidates.push(DpEpPrefillCandidate {
            graph: "cp4_prefill8192".to_string(),
            capacity: 8_192,
            tokens: 8_192,
            complete: false,
            native: true,
        });
        r_blk[2].cp_helper_blocked = true;
        let dec_downgrade = try_decide_cp_prefill(&r_blk, &[4096, 0, 0, 0], 1, 27)
            .expect("blocked non-partner rank 2 blocks CP4 but allows pair {0,1} DP2-CP2");
        assert_eq!(dec_downgrade.graph, "cp2_prefill4096");
        assert_eq!(
            dec_downgrade
                .cp_prefill
                .expect("cp2 downgrade")
                .per_rank_owner,
            vec![Some(0), Some(0), None, None]
        );
        // (b) Blocking rank 1 (owner 0's partner helper) fails closed on BOTH CP4 and CP2.
        r_blk[1].cp_helper_blocked = true;
        assert!(try_decide_cp_prefill(&r_blk, &[4096, 0, 0, 0], 1, 28).is_none());

        // (c) Priority 3 (`same_pair_collision` CP4): when rank 0 is VRAM-tight
        //     (`cp_helper_blocked = true`) while rank 1 is helper-ready (`false`),
        //     rank 1 cannot draft rank 0 as a helper, so rank 0 wins CP4 ownership
        //     (its helpers 1, 2, 3 are all unblocked!). If BOTH are blocked, decline.
        let mut r_p3 = (0..4).map(base_cp_report).collect::<Vec<_>>();
        r_p3[0].decode_lanes = 2;
        r_p3[1].decode_lanes = 2;
        for owner in [0usize, 1usize] {
            r_p3[owner]
                .cp4_prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: "cp4_prefill8192".to_string(),
                    capacity: 8_192,
                    tokens: 8_192,
                    complete: false,
                    native: true,
                });
        }
        r_p3[1].prefill_candidate_waits = vec![100]; // higher wait on rank 1
        r_p3[0].cp_helper_blocked = true; // rank 0 cannot act as helper, CAN own!
        let dec_p3 = try_decide_cp_prefill(&r_p3, &[4096, 2048, 0, 0], 1, 29).expect(
            "Priority 3 must pick VRAM-tight rank 0 as owner instead of drafting it as helper",
        );
        assert_eq!(dec_p3.graph, "cp4_prefill8192");
        assert_eq!(
            dec_p3.cp_prefill.expect("p3 cp4").per_rank_owner,
            vec![Some(0); 4]
        );
        r_p3[1].cp_helper_blocked = true;
        assert!(
            try_decide_cp_prefill(&r_p3, &[4096, 2048, 0, 0], 1, 30).is_none(),
            "Priority 3 must fail closed when both colliding owners are helper-blocked"
        );

        // (d) Active-decode CP2 fallback MUST stay capped at `4 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS`
        //     (`8,192`), refusing `cp2_prefill16384` even when `max_tokens == 16,384`.
        let mut r_cp2_huge = (0..4).map(base_cp_report).collect::<Vec<_>>();
        r_cp2_huge[1].decode_lanes = 1;
        r_cp2_huge[0]
            .cp2_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "cp2_prefill16384".to_string(),
                capacity: 16_384,
                tokens: 16_384,
                complete: false,
                native: true,
            });
        assert!(
            try_decide_cp_prefill(&r_cp2_huge, &[4096, 0, 0, 0], 1, 31).is_none(),
            "active-decode CP2 fallback must never exceed 4 * WIDE_ACTIVE_DECODE_CP_MAX_LOCAL_TOKENS (8,192)"
        );

        // 3 or 4 owners must keep native Wide DP4-EP4.
        assert!(try_decide_cp_prefill(&r_cp2, &[4096, 4096, 4096, 0], 1, 22).is_none());
    }

    #[test]
    fn helper_lease_table_enforces_contiguous_chunks_and_reclaims_cleanly() {
        let mut table = CpHelperLeaseTable::default();
        let key = CpHelperLeaseKey {
            owner_rank: 0,
            lane_uid: 42,
        };
        assert_eq!(table.advance_chunk(key, 0, 16_384, 128, 1).unwrap(), 128);
        assert_eq!(table.total_leased_pages(), 128);
        assert_eq!(
            table.advance_chunk(key, 16_384, 32_768, 128, 2).unwrap(),
            128
        );
        assert_eq!(table.total_leased_pages(), 256);
        // Skipping a chunk fails closed to prevent silent missing KV history.
        assert!(table.advance_chunk(key, 49_152, 65_536, 128, 3).is_err());
        assert_eq!(table.release(key), 256);
        assert_eq!(table.total_leased_pages(), 0);
        assert_eq!(table.len(), 0);

        // Stale lease GC guard.
        let stale_key = CpHelperLeaseKey {
            owner_rank: 2,
            lane_uid: 99,
        };
        table.advance_chunk(stale_key, 0, 8_192, 128, 10).unwrap();
        assert_eq!(table.reclaim_stale(15, 8), 0);
        assert_eq!(table.reclaim_stale(20, 8), 64);
        assert_eq!(table.total_leased_pages(), 0);
    }

    #[test]
    fn super_pcie_gen4_kv_gather_timing_stays_compact_at_16k() {
        let p1_16k = cp_prefill_kv_gather_us(16_384, 4, SUPER_PCIE_GEN4_PEER_GB_S, false);
        let p2_16k = cp_prefill_kv_gather_us(16_384, 4, SUPER_PCIE_GEN4_PEER_GB_S, true);
        // Phase 1 DcpAllToAll: 33,792 B/tok * 16,384 * 0.75 = 415.23 MB / 28.1 GB/s + 0.34 ms = 15.11 ms.
        // Phase 2 post-compress KV + SWA-128 halo: ~0.72 ms (well below 1% of compute).
        assert!(p1_16k > 10_000.0 && p1_16k < 20_000.0, "p1_16k={p1_16k}");
        assert!(p2_16k > 400.0 && p2_16k < 1_500.0, "p2_16k={p2_16k}");
        assert!(p2_16k * 10.0 < p1_16k);
    }

    #[test]
    fn decide_dp_ep_step_upgrades_zero_live_hetero_encoder_waves_to_cp2_and_cp4() {
        // Production packages set `ep_hetero_recv_tokens = 8192` + `zero_live_encoder_graph =
        // "prefill128"`, so `try_decide_hetero_prefill` produces a `HeteroMain` with
        // `ZeroLive("prefill128")` helpers even when zero decode lanes exist. Verify
        // `decide_dp_ep_step` still upgrades those idle-helper waves to `DP2-CP2-EP4` / `CP4-EP4`.
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| {
                let mut rep = base_cp_report(r);
                rep.ep_hetero_recv_tokens = 8_192;
                rep.zero_live_encoder_graph = Some(std::sync::Arc::from("prefill128"));
                rep.zero_live_full_main_graph = Some(std::sync::Arc::from("speculative1x1"));
                rep
            })
            .collect();
        for owner in [0usize, 2usize] {
            reports[owner]
                .prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: "prefill4096".to_string(),
                    capacity: 4_096,
                    tokens: 4_096,
                    complete: false,
                    native: true,
                });
            reports[owner]
                .cp2_prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: "cp2_prefill8192".to_string(),
                    capacity: 8_192,
                    tokens: 8_192,
                    complete: false,
                    native: true,
                });
        }
        let dec = crate::rank_group::decide_dp_ep_step(&reports);
        assert_eq!(dec.kind, DpEpStepKind::Prefill);
        assert_eq!(dec.graph, "cp2_prefill8192");
        assert_eq!(
            dec.cp_prefill.expect("dp2-cp2 plan").topology,
            CpPrefillTopology::Dp2Cp2Pairs
        );
    }

    #[test]
    fn cp_world_relay_enforces_bitmask_continuity_two_phase_vote_and_abort_wakeup() {
        let relay = Arc::new(CpWorldRelay::new(4, Duration::from_secs(5)));
        // Fresh cold start at 0 is valid for both CP4 and CP2.
        assert!(relay.can_run_cp_chunk(0, 42, 1, 0, 4));
        assert!(relay.can_run_cp_chunk(0, 42, 1, 0, 2));
        // Warm prompt_start > 0 without prior mirror fails closed.
        assert!(!relay.can_run_cp_chunk(0, 42, 1, 4096, 4));
        assert!(!relay.can_run_cp_chunk(0, 42, 1, 4096, 2));

        // After committing CP4 [0..16384), ALL 4 ranks hold the mirror (0b1111):
        // both CP4 and seamless CP4 -> CP2 downshift on {0,1} are valid!
        relay.record_committed_group(0, 42, 1, 16_384, 4);
        assert!(relay.can_run_cp_chunk(0, 42, 1, 16_384, 4));
        assert!(relay.can_run_cp_chunk(0, 42, 1, 16_384, 2));
        // Wrong generation or non-contiguous prompt_start fails closed.
        assert!(!relay.can_run_cp_chunk(0, 42, 2, 16_384, 2));
        assert!(!relay.can_run_cp_chunk(0, 42, 1, 8_192, 2));

        // Ranks 2 and 3 release their mirror -> pair {0,1} (0b0011) STILL supports CP2,
        // while CP2 -> CP4 upshift MUST fail closed (Ranks 2 & 3 dropped KV)!
        let key = CpHelperLeaseKey {
            owner_rank: 0,
            lane_uid: 42,
        };
        relay.clear_rank_mirror(2, key);
        relay.clear_rank_mirror(3, key);
        assert!(relay.can_run_cp_chunk(0, 42, 1, 16_384, 2));
        assert!(!relay.can_run_cp_chunk(0, 42, 1, 16_384, 4));

        // Clearing helper bits for rank 0 itself must NOT erase rank 0's own owner bit.
        relay.clear_all_for_rank(0);
        assert!(relay.can_run_cp_chunk(0, 42, 1, 16_384, 2));

        // Clearing rank 1 leaves only owner bit -> entry evicted -> CP2 also fails closed.
        relay.clear_all_for_rank(1);
        assert!(!relay.can_run_cp_chunk(0, 42, 1, 16_384, 2));

        // 2-phase vote: if one helper votes false, BOTH owner and helper see Ok(false).
        let relay_v = Arc::clone(&relay);
        let h = std::thread::spawn(move || {
            let pub_val = relay_v
                .wait_owner_chunk(7, 0, Duration::from_secs(2))
                .expect("helper receives chunk");
            assert!(matches!(pub_val, CpOwnerPublish::Chunk(_)));
            relay_v
                .vote_group_ready(7, 0, 2, 1, false, Duration::from_secs(2))
                .expect("vote completes")
        });
        relay.publish_owner_chunk(
            7,
            0,
            CpOwnerPublish::Chunk(CpOwnerChunk {
                lane_uid: 42,
                ids: Arc::new(vec![1u32; 8192]),
                prompt_start: 0,
                prompt_end: 8192,
                owner_generation: 1,
                sampling: ember_core::stage::Sampling::default(),
                budget: 32,
                eos_count: 1,
                execution_rows: 1,
                cohort_seq: 1,
                next_cp_lookahead: None,
                warm_hydration: None,
            }),
        );
        let owner_res = relay
            .vote_group_ready(7, 0, 2, 0, true, Duration::from_secs(2))
            .expect("owner vote completes");
        let helper_res = h.join().expect("helper thread");
        assert!(!owner_res && !helper_res);

        // Abort wakes blocked waiter immediately.
        let relay_a = Arc::clone(&relay);
        let waiter =
            std::thread::spawn(move || relay_a.wait_owner_chunk(99, 2, Duration::from_secs(10)));
        std::thread::sleep(Duration::from_millis(10));
        relay.notify_abort();
        assert!(waiter.join().expect("waiter thread").is_err());
    }

    #[test]
    fn invalidate_owner_lane_and_has_any_helper_mirror_preserve_other_owners() {
        let relay = CpWorldRelay::new(4, Duration::from_secs(2));
        // Pair {0,1} commits owner 0 lane 10; Pair {2,3} commits owner 2 lane 20.
        relay.record_committed_group(0, 10, 1, 8_192, 2);
        relay.record_committed_group(2, 20, 1, 8_192, 2);
        assert!(relay.has_any_helper_mirror(1));
        assert!(relay.has_any_helper_mirror(3));
        assert!(!relay.has_any_helper_mirror(0));
        assert!(!relay.has_any_helper_mirror(2));

        // Owner 0 advances outside CP (e.g. terminal_prefill4096) and invalidates lane 10:
        // Rank 1's helper mirror drops immediately, while Pair {2,3} remains 100% intact.
        relay.invalidate_owner_lane(0, 10);
        assert!(!relay.has_any_helper_mirror(1));
        assert!(!relay.can_run_cp_chunk(0, 10, 1, 8_192, 2));
        assert!(relay.has_any_helper_mirror(3));
        assert!(relay.can_run_cp_chunk(2, 20, 1, 8_192, 2));
    }

    #[test]
    fn reconcile_owner_lanes_and_atomic_masks_track_live_mirrors_lock_free() {
        let relay = CpWorldRelay::new(4, Duration::from_secs(2));
        let key0 = CpHelperLeaseKey {
            owner_rank: 0,
            lane_uid: 100,
        };
        let key2 = CpHelperLeaseKey {
            owner_rank: 2,
            lane_uid: 200,
        };
        assert!(!relay.has_owner_mirror(0));
        assert!(!relay.has_any_helper_mirror(1));
        assert!(!relay.is_rank_mirrored(1, key0));
        // Lock-free fast-path when rank owns no mirrors.
        assert_eq!(relay.reconcile_owner_lanes(0, |_, _, _| false), 0);

        relay.record_committed_group(0, 100, 1, 8_192, 2);
        relay.record_committed_group(2, 200, 3, 8_192, 2);
        assert!(relay.has_owner_mirror(0));
        assert!(relay.has_owner_mirror(2));
        assert!(relay.has_any_helper_mirror(1));
        assert!(relay.has_any_helper_mirror(3));
        assert!(relay.is_rank_mirrored(1, key0));
        assert!(!relay.is_rank_mirrored(0, key0));
        assert!(relay.is_rank_mirrored(3, key2));

        // Reconciling owner 0 while lane 100 stays paused at cursor 8192 (e.g.
        // across interleaved defer_cp decode waves or local snapshot1) retains
        // both pairs cleanly.
        assert_eq!(
            relay.reconcile_owner_lanes(0, |uid, gen, committed| {
                uid == 100 && gen == 1 && committed == 8_192
            }),
            0
        );
        assert!(relay.is_rank_mirrored(1, key0));
        assert!(relay.can_run_cp_chunk(0, 100, 1, 8_192, 2));

        // Once owner 0 advances lane 100 non-CP to 12288, owner reconcile drops
        // key0 immediately while leaving owner 2 / helper 3 untouched.
        assert_eq!(
            relay.reconcile_owner_lanes(0, |uid, gen, committed| {
                uid == 100 && gen == 1 && committed == 12_288
            }),
            1
        );
        assert!(!relay.has_owner_mirror(0));
        assert!(!relay.has_any_helper_mirror(1));
        assert!(!relay.is_rank_mirrored(1, key0));
        assert!(!relay.can_run_cp_chunk(0, 100, 1, 8_192, 2));
        assert!(relay.has_owner_mirror(2));
        assert!(relay.has_any_helper_mirror(3));
        assert!(relay.is_rank_mirrored(3, key2));
    }

    #[test]
    fn joint_cp_offers_distinguish_pair_coverage_from_fleet_coverage() {
        let relay = CpWorldRelay::new(4, Duration::from_secs(2));
        let offers = |generation, start, step| {
            relay.can_run_cp_groups_at_step(2, 77, generation, start, [4, 2, 3], Some(step))
        };
        assert_eq!(offers(1, 0, 10), [true, true, false]);
        relay.record_committed_group_at_step(2, 77, 1, 8192, 4, 10);
        assert_eq!(offers(1, 8192, 10), [true, true, false]);
        relay.clear_rank_mirror(
            0,
            CpHelperLeaseKey {
                owner_rank: 2,
                lane_uid: 77,
            },
        );
        assert_eq!(
            offers(1, 8192, 10 + CP_HELPER_IDLE_TTL_STEPS),
            [false, true, false]
        );
        assert_eq!(offers(1, 8192, 11 + CP_HELPER_IDLE_TTL_STEPS), [false; 3]);
        assert_eq!(offers(2, 8192, 10), [false; 3]);
        assert_eq!(offers(1, 4096, 10), [false; 3]);
    }

    #[test]
    fn can_run_cp_chunk_at_step_enforces_idle_ttl_deterministically() {
        let relay = CpWorldRelay::new(4, Duration::from_secs(2));
        relay.record_committed_group_at_step(0, 77, 1, 8_192, 2, 10);

        // Within idle TTL (inclusive): eligible.
        assert!(relay.can_run_cp_chunk_at_step(
            0,
            77,
            1,
            8_192,
            2,
            Some(10 + CP_HELPER_IDLE_TTL_STEPS)
        ));
        // Strictly past idle TTL: rejected deterministically at offer time so
        // the owner never offers a continuation whose helper will prune at TTL.
        assert!(!relay.can_run_cp_chunk_at_step(
            0,
            77,
            1,
            8_192,
            2,
            Some(10 + CP_HELPER_IDLE_TTL_STEPS + 1)
        ));
        // Cold chunk (`prompt_start == 0`) is always eligible regardless of step.
        assert!(relay.can_run_cp_chunk_at_step(
            0,
            77,
            1,
            0,
            2,
            Some(10 + CP_HELPER_IDLE_TTL_STEPS + 100)
        ));
        // Subsequent commit refreshes `last_world_step`.
        relay.record_committed_group_at_step(0, 77, 1, 16_384, 2, 10 + CP_HELPER_IDLE_TTL_STEPS);
        assert!(relay.can_run_cp_chunk_at_step(
            0,
            77,
            1,
            16_384,
            2,
            Some(10 + 2 * CP_HELPER_IDLE_TTL_STEPS)
        ));
        assert!(!relay.can_run_cp_chunk_at_step(
            0,
            77,
            1,
            16_384,
            2,
            Some(10 + 2 * CP_HELPER_IDLE_TTL_STEPS + 1)
        ));
    }

    #[test]
    fn try_decide_cp_prefill_gates_warm_prefix_hydration_on_helper_vram_and_falls_back_to_cp2() {
        let mut reports = vec![DpEpRankStepReport::default(); 4];
        for r in &mut reports {
            r.cp_prefill_enabled = true;
            r.cp_prefill_max_tokens = 16_384;
            r.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4;
            r.cp_prefill_zigzag = true;
        }
        reports[0]
            .cp4_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "cp4_prefill16384".to_string(),
                tokens: 16_384,
                capacity: 16_384,
                native: true,
                complete: false,
            });
        reports[0]
            .cp2_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "cp2_prefill8192".to_string(),
                tokens: 8_192,
                capacity: 8_192,
                native: true,
                complete: false,
            });
        reports[0].cp4_warm_needed_pages = vec![300];
        reports[0].cp2_warm_needed_pages = vec![240];

        // 1. All 3 helpers have >= 300 VRAM pages -> elects CP4-EP4!
        reports[1].cp_warm_helper_vram_pages = 400;
        reports[2].cp_warm_helper_vram_pages = 400;
        reports[3].cp_warm_helper_vram_pages = 400;
        let dec = try_decide_cp_prefill(&reports, &[4096, 0, 0, 0], 1, 1)
            .expect("CP4 elected when all helpers fit warm prefix");
        assert_eq!(dec.graph, "cp4_prefill16384");
        assert_eq!(
            dec.cp_prefill.unwrap().topology,
            CpPrefillTopology::Cp4AllRanks
        );

        // 2. Rank 3 is tight (< 300) while Pair {0, 1} helper Rank 1 has 400 >= 240
        //    -> cleanly falls through from CP4 to DP2-CP2 on {0, 1}!
        reports[3].cp_warm_helper_vram_pages = 100;
        let dec2 = try_decide_cp_prefill(&reports, &[4096, 0, 0, 0], 1, 2)
            .expect("falls back to DP2-CP2 when pair helper fits warm prefix");
        assert_eq!(dec2.graph, "cp2_prefill8192");
        assert_eq!(
            dec2.cp_prefill.unwrap().topology,
            CpPrefillTopology::Dp2Cp2Pairs
        );

        // 3. Pair helper Rank 1 is also tight (< 240) -> fails closed to None (normal 1-GPU prefill).
        reports[1].cp_warm_helper_vram_pages = 100;
        assert!(
            try_decide_cp_prefill(&reports, &[4096, 0, 0, 0], 1, 3).is_none(),
            "must fail closed when pair helper lacks VRAM for warm prefix"
        );

        // 4. Per-candidate warm gating: a rank offering BOTH a warm `cp4_prefill16384`
        //    (needs 300 warm pages) AND a cold `cp4_prefill8192` (needs 0 warm pages)
        //    still elects cold `cp4_prefill8192` even when helpers only have 100 warm pages!
        reports[0]
            .cp4_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "cp4_prefill8192".to_string(),
                tokens: 8_192,
                capacity: 8_192,
                native: true,
                complete: false,
            });
        reports[0].cp4_warm_needed_pages.push(0);
        let dec4 = try_decide_cp_prefill(&reports, &[4096, 0, 0, 0], 1, 4)
            .expect("cold cp4_prefill8192 must not be suppressed by tight warm cp4_prefill16384");
        assert_eq!(dec4.graph, "cp4_prefill8192");
        assert_eq!(
            dec4.cp_prefill.unwrap().topology,
            CpPrefillTopology::Cp4AllRanks
        );

        // 5. Under active parked decoders (`cp4_max_tokens = 8,192`), a warm lane
        //    offering BOTH `cp4_prefill16384` (needs 300) AND `cp4_prefill8192`
        //    (needs 236) MUST elect `cp4_prefill8192` when helper VRAM fits 236
        //    (`250`) even though un-electable `cp4_prefill16384` needs 300!
        reports[0].cp4_warm_needed_pages = vec![300, 236];
        reports[1].decode_lanes = 1;
        reports[1].cp_warm_helper_vram_pages = 250;
        reports[2].cp_warm_helper_vram_pages = 250;
        reports[3].cp_warm_helper_vram_pages = 250;
        let dec5 = try_decide_cp_prefill(&reports, &[4096, 0, 0, 0], 1, 5)
            .expect("ITL-capped warm cp4_prefill8192 must elect when helpers fit 236 < 250 < 300");
        assert_eq!(dec5.graph, "cp4_prefill8192");
        assert_eq!(
            dec5.cp_prefill.unwrap().topology,
            CpPrefillTopology::Cp4AllRanks
        );
    }
}
