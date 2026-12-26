//! Live wave-boundary DSA sparse Host-VMM prefetch scheduler and GDDR7 staging
//! page-table remapper.
//!
//! Bridges active decode lanes' Host-NUMA VMM KV page sets into
//! [`crate::session::vmm_controller::VmmTierRuntime::prefetch_dsa_sparse_async`]
//! with **zero `unsafe`** and **zero steady-state heap allocations**:
//!
//! 1. **Priority-Ranked Candidate Fan-In (`DsaWavePrefetcher::collect_wave_candidates`):**
//!    Inspects every active lane's logical KV page table and optional DSA top-k
//!    feedback list, ignoring pages already resident in GDDR7 (`pid < vram_boundary`).
//!    For Host-VMM pages (`pid >= vram_boundary`), scores and merges duplicates
//!    across lanes (so shared-prefix / CoW-forked pages read by many active
//!    coding agents immediately rise to top priority) across four signals:
//!    - explicit DSA top-k index hits,
//!    - attention-sink head pages (`0..sink_pages`),
//!    - hot recency tail pages (`len - recent_tail_pages..len`),
//!    - interactive-lane QoS priority boost (`interactive_weight_boost`).
//! 2. **Transactional Event-Fenced Async Staging (`step_wave_prefetch`):**
//!    Issues latent-only H2D copies on `copy_stream` bounded by
//!    `DsaPrefetchConfig::max_prefetch_bytes()`, orders `compute_stream` behind
//!    the copy event via GPU-only `cuStreamWaitEvent` (zero host sync), and
//!    harvests repeated-hit `promote_candidates` for permanent VRAM promotion.
//! 3. **Zero-Stall Logical-to-GDDR7 Page-Table Remapping (`remap_page_table_into`):**
//!    Rewrites an active lane's logical page slice so any Host-VMM page warm in
//!    [`crate::session::vmm_migrate::DsaStagingRing`] redirects directly to its
//!    pinned GDDR7 staging page ID (`< vram_boundary`).

#![allow(dead_code)]

use std::cmp::Reverse;
use std::collections::HashMap;

use anyhow::Result;
use ember_core::PagePool;

use crate::session::vmm_controller::VmmTierRuntime;
use crate::session::vmm_migrate::{
    DsaSparsePrefetchPlan, SeededU64BuildHasher, SeededU64Map, VmmCopyBackend,
};

/// Default number of leading attention-sink pages prioritized per active lane
/// whenever those pages reside in Host-NUMA VMM.
pub(crate) const DEFAULT_DSA_SINK_PAGES: usize = 2;
/// Default number of trailing recency-window pages prioritized per active lane.
pub(crate) const DEFAULT_DSA_RECENT_TAIL_PAGES: usize = 8;
/// Default maximum explicit DSA top-k page nominations consumed per active lane.
pub(crate) const DEFAULT_DSA_TOPK_PER_LANE: usize = 16;
/// Default cap on deduplicated Host-VMM candidate pages submitted per wave.
pub(crate) const DEFAULT_DSA_MAX_CANDIDATES_PER_WAVE: usize = 128;
/// Default priority multiplier granted to interactive QoS lanes.
pub(crate) const DEFAULT_DSA_INTERACTIVE_BOOST: u32 = 4;

/// Weight awarded to an explicit DSA top-k index hit per lane.
const SCORE_DSA_TOPK: u32 = 64;
/// Weight awarded to a hot recency-tail page per lane.
const SCORE_RECENT_TAIL: u32 = 24;
/// Weight awarded to a leading attention-sink page per lane.
const SCORE_SINK_PAGE: u32 = 16;

/// Per-(lane, page) dedup signal bit for attention-sink pages.
const SIGNAL_SINK: u8 = 1 << 0;
/// Per-(lane, page) dedup signal bit for recency-tail pages.
const SIGNAL_TAIL: u8 = 1 << 1;
/// Per-(lane, page) dedup signal bit for explicit DSA top-k hits.
const SIGNAL_TOPK: u8 = 1 << 2;

/// Policy governing wave-boundary active-lane DSA sparse Host-VMM prefetching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DsaWavePrefetchPolicy {
    pub(crate) sink_pages: usize,
    pub(crate) recent_tail_pages: usize,
    pub(crate) max_dsa_topk_pages_per_lane: usize,
    pub(crate) max_candidates_per_wave: usize,
    pub(crate) interactive_weight_boost: u32,
}

impl Default for DsaWavePrefetchPolicy {
    fn default() -> Self {
        Self {
            sink_pages: DEFAULT_DSA_SINK_PAGES,
            recent_tail_pages: DEFAULT_DSA_RECENT_TAIL_PAGES,
            max_dsa_topk_pages_per_lane: DEFAULT_DSA_TOPK_PER_LANE,
            max_candidates_per_wave: DEFAULT_DSA_MAX_CANDIDATES_PER_WAVE,
            interactive_weight_boost: DEFAULT_DSA_INTERACTIVE_BOOST,
        }
    }
}

/// Borrowed active-lane KV page inventory for one wave-boundary prefetch pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DsaLanePrefetchInput<'a> {
    pub(crate) lane_uid: u64,
    pub(crate) is_interactive: bool,
    /// Full ordered physical KV page table for this active lane.
    pub(crate) kv_pages: &'a [u64],
    /// Optional DSA top-k sparse page IDs selected on the previous layer/step.
    pub(crate) dsa_selected_pages: &'a [u64],
}

/// Summary of one [`DsaWavePrefetcher::step_wave_prefetch`] wave pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct DsaWavePrefetchOutcome {
    /// Whether an async prefetch plan was evaluated against an active ring.
    pub(crate) active: bool,
    /// Step ID assigned to this wave pass (`0` when bypassed).
    pub(crate) step_id: u64,
    /// Deduplicated Host-VMM candidate pages submitted to the staging ring.
    pub(crate) submitted_candidates: usize,
    /// Deduplicated unique Host-VMM candidate pages across active lanes in this
    /// wave (bounded by scanned sink + recency-tail + DSA top-k working set;
    /// never multiplied by batch concurrency `B`).
    pub(crate) unique_host_vmm_candidates: usize,
    /// Host-VMM pages already warm in the GDDR7 staging ring (`0 B` PCIe).
    pub(crate) staging_ring_hits: usize,
    /// Newly staged Host-VMM pages copied over PCIe on `copy_stream`.
    pub(crate) staged_pages: usize,
    /// Candidate misses deferred because the per-step PCIe budget was full.
    pub(crate) skipped_over_budget_pages: usize,
    /// Latent-only PCIe bytes scheduled in this wave.
    pub(crate) pcie_prefetch_bytes: u64,
    /// Dense full-reload PCIe bytes avoided by sparse staging.
    pub(crate) dense_reload_bytes_avoided: u64,
    /// Host-VMM pages whose repeated staging hit streak crossed the permanent
    /// VRAM promotion threshold.
    pub(crate) promote_candidates: Vec<u64>,
}

/// Cumulative counters retained by [`DsaWavePrefetcher`] for diagnostics/tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DsaWavePrefetchStats {
    pub(crate) waves_executed: u64,
    pub(crate) waves_bypassed_no_ring: u64,
    pub(crate) waves_bypassed_all_vram: u64,
    pub(crate) total_ring_hits: u64,
    pub(crate) total_staged_pages: u64,
    pub(crate) total_over_budget_skips: u64,
    pub(crate) total_pcie_bytes: u64,
    pub(crate) total_dense_bytes_avoided: u64,
    pub(crate) total_promote_signals: u64,
    pub(crate) total_invalidated_pages: u64,
    pub(crate) total_deferred_invalidations: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RankedCandidate {
    score: u32,
    lane_refs: u32,
    pid: u64,
}

/// Stateful per-rank wave-boundary DSA sparse Host-VMM prefetcher with
/// reusable scratch buffers (`0` `unsafe`, zero steady-state allocations).
#[derive(Debug)]
pub(crate) struct DsaWavePrefetcher {
    policy: DsaWavePrefetchPolicy,
    step_seq: u64,
    /// Maps `host_pid -> (score, unique_lane_refs, last_lane_tag, lane_signal_mask)`.
    score_map: SeededU64Map<(u32, u32, usize, u8)>,
    ranked_scratch: Vec<RankedCandidate>,
    selected_ids: Vec<u64>,
    invalidation_scratch: Vec<u64>,
    stats: DsaWavePrefetchStats,
}

impl Default for DsaWavePrefetcher {
    fn default() -> Self {
        Self::new(DsaWavePrefetchPolicy::default())
    }
}

impl DsaWavePrefetcher {
    #[must_use]
    pub(crate) fn new(policy: DsaWavePrefetchPolicy) -> Self {
        Self {
            policy,
            step_seq: 0,
            score_map: HashMap::with_capacity_and_hasher(
                policy.max_candidates_per_wave.max(64),
                SeededU64BuildHasher::default(),
            ),
            ranked_scratch: Vec::with_capacity(policy.max_candidates_per_wave.max(64)),
            selected_ids: Vec::with_capacity(policy.max_candidates_per_wave.max(64)),
            invalidation_scratch: Vec::new(),
            stats: DsaWavePrefetchStats::default(),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn policy(&self) -> DsaWavePrefetchPolicy {
        self.policy
    }

    #[inline]
    #[must_use]
    pub(crate) fn stats(&self) -> DsaWavePrefetchStats {
        self.stats
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn candidate_score_and_refs(&self, pid: u64) -> Option<(u32, u32)> {
        self.score_map
            .get(&pid)
            .map(|&(score, lane_refs, _, _)| (score, lane_refs))
    }

    #[inline]
    fn add_candidate_score(&mut self, pid: u64, delta: u32, lane_tag: usize, signal_bit: u8) {
        let entry = self.score_map.entry(pid).or_insert((0, 0, 0, 0));
        if entry.2 != lane_tag {
            entry.1 = entry.1.saturating_add(1);
            entry.2 = lane_tag;
            entry.3 = 0;
        }
        if (entry.3 & signal_bit) == 0 {
            entry.0 = entry.0.saturating_add(delta);
            entry.3 |= signal_bit;
        }
    }

    /// Collect and rank active lanes' Host-VMM KV pages (`pid >= vram_boundary`)
    /// into `self.selected_ids`, returning
    /// `(selected_host_pages, unique_host_vmm_candidates)`.
    ///
    /// Scans ONLY each lane's bounded `[..sink_pages]`, `[len - recent_tail_pages..]`,
    /// and `dsa_selected_pages[..max_dsa_topk_pages_per_lane]` windows — strictly
    /// `O(B * (sink + tail + topk))`, independent of sequence length — and
    /// deduplicates per lane so duplicate appearances within one lane never
    /// inflate `lane_refs` or double-score the same signal.
    pub(crate) fn collect_wave_candidates(
        &mut self,
        vram_boundary: u64,
        lanes: &[DsaLanePrefetchInput<'_>],
    ) -> (&[u64], usize) {
        self.score_map.clear();
        self.ranked_scratch.clear();
        self.selected_ids.clear();

        if lanes.is_empty() || self.policy.max_candidates_per_wave == 0 {
            return (&self.selected_ids, 0);
        }

        for (lane_idx, lane) in lanes.iter().enumerate() {
            let lane_tag = lane_idx + 1;
            let boost = if lane.is_interactive {
                self.policy.interactive_weight_boost.max(1)
            } else {
                1
            };

            let len = lane.kv_pages.len();
            let sink_end = self.policy.sink_pages.min(len);
            let tail_start = len.saturating_sub(self.policy.recent_tail_pages);

            for &pid in &lane.kv_pages[..sink_end] {
                if pid < vram_boundary {
                    continue;
                }
                self.add_candidate_score(
                    pid,
                    SCORE_SINK_PAGE.saturating_mul(boost),
                    lane_tag,
                    SIGNAL_SINK,
                );
            }

            for (offset, &pid) in lane.kv_pages[tail_start..].iter().enumerate() {
                if pid < vram_boundary {
                    continue;
                }
                // Newer tail pages receive a small monotonic recency tie-breaker.
                let recency = (offset + 1).min(16) as u32;
                let weight = SCORE_RECENT_TAIL.saturating_add(recency);
                self.add_candidate_score(pid, weight.saturating_mul(boost), lane_tag, SIGNAL_TAIL);
            }

            for &pid in lane
                .dsa_selected_pages
                .iter()
                .take(self.policy.max_dsa_topk_pages_per_lane)
            {
                if pid < vram_boundary {
                    continue;
                }
                self.add_candidate_score(
                    pid,
                    SCORE_DSA_TOPK.saturating_mul(boost),
                    lane_tag,
                    SIGNAL_TOPK,
                );
            }
        }

        let unique_host_vmm_candidates = self.score_map.len();
        if unique_host_vmm_candidates == 0 {
            return (&self.selected_ids, 0);
        }

        self.ranked_scratch.extend(self.score_map.iter().map(
            |(&pid, &(score, lane_refs, _, _))| RankedCandidate {
                score,
                lane_refs,
                pid,
            },
        ));
        self.ranked_scratch
            .sort_unstable_by_key(|c| (Reverse(c.score), Reverse(c.lane_refs), c.pid));

        let limit = self
            .policy
            .max_candidates_per_wave
            .min(self.ranked_scratch.len());
        self.selected_ids
            .extend(self.ranked_scratch[..limit].iter().map(|c| c.pid));

        (&self.selected_ids, unique_host_vmm_candidates)
    }

    /// Record a `compute_stream` wave-completion event on `runtime` after the
    /// active wave's attention kernels have been launched, fencing subsequent
    /// `copy_stream` staging writes/evictions and unlocking deferred staging
    /// invalidations with zero host synchronization.
    pub(crate) fn record_compute_wave_fence<B: VmmCopyBackend>(
        &self,
        runtime: &mut VmmTierRuntime,
        compute_stream: u64,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        runtime.record_dsa_compute_wave_complete(compute_stream, backend)
    }

    /// Live CUDA convenience wrapper for [`Self::record_compute_wave_fence`].
    pub(crate) fn record_compute_wave_fence_cuda(
        &self,
        runtime: &mut VmmTierRuntime,
        compute_stream: u64,
    ) -> Result<Option<u64>> {
        runtime.record_dsa_compute_wave_complete_cuda(compute_stream)
    }

    /// Non-blocking poll that frees deferred unreferenced staging-ring slots
    /// once `compute_stream`'s wave-completion event has signaled on the GPU.
    pub(crate) fn poll_deferred_invalidations<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        backend: &mut B,
    ) -> Result<usize> {
        let freed = runtime.flush_deferred_dsa_invalidations(backend)?;
        self.stats.total_invalidated_pages = self
            .stats
            .total_invalidated_pages
            .saturating_add(freed as u64);
        Ok(freed)
    }

    /// Live CUDA convenience wrapper for [`Self::poll_deferred_invalidations`].
    pub(crate) fn poll_deferred_invalidations_cuda(
        &mut self,
        runtime: &mut VmmTierRuntime,
    ) -> Result<usize> {
        let freed = runtime.flush_deferred_dsa_invalidations_cuda()?;
        self.stats.total_invalidated_pages = self
            .stats
            .total_invalidated_pages
            .saturating_add(freed as u64);
        Ok(freed)
    }

    /// Execute one wave-boundary asynchronous DSA sparse prefetch pass against
    /// `runtime` using `backend`, enforcing both `compute_stream -> copy_stream`
    /// and `copy_stream -> compute_stream` GPU event barriers with zero host sync.
    pub(crate) fn step_wave_prefetch<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        lanes: &[DsaLanePrefetchInput<'_>],
        compute_stream: Option<u64>,
        backend: &mut B,
    ) -> Result<DsaWavePrefetchOutcome> {
        if runtime.staging_ring_capacity() == 0 {
            self.stats.waves_bypassed_no_ring = self.stats.waves_bypassed_no_ring.saturating_add(1);
            return Ok(DsaWavePrefetchOutcome::default());
        }

        let vram_boundary = runtime.vram_pages();
        let (_, unique_host_vmm_candidates) = self.collect_wave_candidates(vram_boundary, lanes);
        if self.selected_ids.is_empty() {
            self.stats.waves_bypassed_all_vram =
                self.stats.waves_bypassed_all_vram.saturating_add(1);
            return Ok(DsaWavePrefetchOutcome {
                active: false,
                unique_host_vmm_candidates,
                ..DsaWavePrefetchOutcome::default()
            });
        }

        self.step_seq = self.step_seq.saturating_add(1);
        let step_id = self.step_seq;
        let submitted_candidates = self.selected_ids.len();
        let seq_host_pages = unique_host_vmm_candidates;

        let plan_opt = runtime.prefetch_dsa_sparse_async(
            &self.selected_ids,
            seq_host_pages,
            step_id,
            compute_stream,
            backend,
        )?;
        let Some(plan) = plan_opt else {
            self.stats.waves_bypassed_no_ring = self.stats.waves_bypassed_no_ring.saturating_add(1);
            return Ok(DsaWavePrefetchOutcome::default());
        };

        Ok(self.record_plan_outcome(submitted_candidates, unique_host_vmm_candidates, plan))
    }

    /// Live CUDA convenience wrapper for [`Self::step_wave_prefetch`].
    pub(crate) fn step_wave_prefetch_cuda(
        &mut self,
        runtime: &mut VmmTierRuntime,
        lanes: &[DsaLanePrefetchInput<'_>],
        compute_stream: Option<u64>,
    ) -> Result<DsaWavePrefetchOutcome> {
        if runtime.staging_ring_capacity() == 0 {
            self.stats.waves_bypassed_no_ring = self.stats.waves_bypassed_no_ring.saturating_add(1);
            return Ok(DsaWavePrefetchOutcome::default());
        }
        let vram_boundary = runtime.vram_pages();
        let (_, unique_host_vmm_candidates) = self.collect_wave_candidates(vram_boundary, lanes);
        if self.selected_ids.is_empty() {
            self.stats.waves_bypassed_all_vram =
                self.stats.waves_bypassed_all_vram.saturating_add(1);
            return Ok(DsaWavePrefetchOutcome {
                active: false,
                unique_host_vmm_candidates,
                ..DsaWavePrefetchOutcome::default()
            });
        }
        self.step_seq = self.step_seq.saturating_add(1);
        let step_id = self.step_seq;
        let submitted_candidates = self.selected_ids.len();
        let seq_host_pages = unique_host_vmm_candidates;
        let plan_opt = runtime.prefetch_dsa_sparse_cuda(
            &self.selected_ids,
            seq_host_pages,
            step_id,
            compute_stream,
        )?;
        let Some(plan) = plan_opt else {
            self.stats.waves_bypassed_no_ring = self.stats.waves_bypassed_no_ring.saturating_add(1);
            return Ok(DsaWavePrefetchOutcome::default());
        };
        Ok(self.record_plan_outcome(submitted_candidates, unique_host_vmm_candidates, plan))
    }

    fn record_plan_outcome(
        &mut self,
        submitted_candidates: usize,
        unique_host_vmm_candidates: usize,
        plan: DsaSparsePrefetchPlan,
    ) -> DsaWavePrefetchOutcome {
        self.stats.waves_executed = self.stats.waves_executed.saturating_add(1);
        self.stats.total_ring_hits = self
            .stats
            .total_ring_hits
            .saturating_add(plan.staging_ring_hits as u64);
        self.stats.total_staged_pages = self
            .stats
            .total_staged_pages
            .saturating_add(plan.staged_pages as u64);
        self.stats.total_over_budget_skips = self
            .stats
            .total_over_budget_skips
            .saturating_add(plan.skipped_over_budget_pages as u64);
        self.stats.total_pcie_bytes = self
            .stats
            .total_pcie_bytes
            .saturating_add(plan.pcie_prefetch_bytes);
        self.stats.total_dense_bytes_avoided = self
            .stats
            .total_dense_bytes_avoided
            .saturating_add(plan.dense_reload_bytes_avoided);
        self.stats.total_promote_signals = self
            .stats
            .total_promote_signals
            .saturating_add(plan.promote_candidates.len() as u64);

        DsaWavePrefetchOutcome {
            active: true,
            step_id: plan.step_id,
            submitted_candidates,
            unique_host_vmm_candidates,
            staging_ring_hits: plan.staging_ring_hits,
            staged_pages: plan.staged_pages,
            skipped_over_budget_pages: plan.skipped_over_budget_pages,
            pcie_prefetch_bytes: plan.pcie_prefetch_bytes,
            dense_reload_bytes_avoided: plan.dense_reload_bytes_avoided,
            promote_candidates: plan.promote_candidates,
        }
    }

    /// Rewrite one active lane's logical KV page table into `staged_out`,
    /// redirecting every Host-VMM page currently resident in `runtime`'s
    /// [`crate::session::vmm_migrate::DsaStagingRing`] onto its pinned GDDR7
    /// staging page ID (`< vram_boundary`).
    ///
    /// Returns `(vram_direct_pages, staging_remapped_pages, host_unremapped_pages)`.
    pub(crate) fn remap_page_table_into(
        &self,
        runtime: &VmmTierRuntime,
        logical_pages: &[u64],
        staged_out: &mut Vec<u64>,
    ) -> (usize, usize, usize) {
        staged_out.clear();
        staged_out.reserve(logical_pages.len());
        let vram_boundary = runtime.vram_pages();
        let has_ring = runtime.staging_ring_capacity() > 0;
        let mut vram_direct = 0usize;
        let mut remapped = 0usize;
        let mut unremapped_host = 0usize;

        for &pid in logical_pages {
            if pid < vram_boundary {
                staged_out.push(pid);
                vram_direct += 1;
            } else if has_ring {
                if let Some(staging_pid) = runtime.lookup_staged_vram_page(pid) {
                    debug_assert!(staging_pid < vram_boundary);
                    staged_out.push(staging_pid);
                    remapped += 1;
                } else {
                    staged_out.push(pid);
                    unremapped_host += 1;
                }
            } else {
                staged_out.push(pid);
                unremapped_host += 1;
            }
        }
        (vram_direct, remapped, unremapped_host)
    }

    /// Invalidate Host-VMM pages belonging to finished or evicted sequences
    /// ONLY when:
    /// 1. `pool` confirms the page is unreferenced (`tag == 0`, zero live
    ///    leases — shared-prefix and CoW-forked pages still held by sibling
    ///    lanes or resident cache entries are strictly preserved), AND
    /// 2. `compute_stream` has finished reading any active staging wave
    ///    (otherwise invalidation is deferred until `compute_done_event`
    ///    signals or the next wave fences `copy_stream` behind `compute_stream`).
    ///
    /// Returns `(invalidated_now, deferred_until_compute_done)`.
    pub(crate) fn on_lanes_finished<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        released_host_pages: &[u64],
        backend: &mut B,
    ) -> Result<(usize, usize)> {
        if released_host_pages.is_empty() || runtime.staging_ring_capacity() == 0 {
            return Ok((0, 0));
        }
        let vram_boundary = runtime.vram_pages();
        self.invalidation_scratch.clear();
        pool.filter_free_pages(released_host_pages, &mut self.invalidation_scratch);
        self.invalidation_scratch
            .retain(|&pid| pid >= vram_boundary);
        if self.invalidation_scratch.is_empty() {
            return Ok((0, 0));
        }
        let (freed, deferred) = runtime
            .invalidate_staged_host_pages_after_compute(&self.invalidation_scratch, backend)?;
        self.stats.total_invalidated_pages = self
            .stats
            .total_invalidated_pages
            .saturating_add(freed as u64);
        self.stats.total_deferred_invalidations = self
            .stats
            .total_deferred_invalidations
            .saturating_add(deferred as u64);
        Ok((freed, deferred))
    }

    /// Live CUDA convenience wrapper for [`Self::on_lanes_finished`].
    pub(crate) fn on_lanes_finished_cuda(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        released_host_pages: &[u64],
    ) -> Result<(usize, usize)> {
        if released_host_pages.is_empty() || runtime.staging_ring_capacity() == 0 {
            return Ok((0, 0));
        }
        let vram_boundary = runtime.vram_pages();
        self.invalidation_scratch.clear();
        pool.filter_free_pages(released_host_pages, &mut self.invalidation_scratch);
        self.invalidation_scratch
            .retain(|&pid| pid >= vram_boundary);
        if self.invalidation_scratch.is_empty() {
            return Ok((0, 0));
        }
        let (freed, deferred) =
            runtime.invalidate_staged_host_pages_after_compute_cuda(&self.invalidation_scratch)?;
        self.stats.total_invalidated_pages = self
            .stats
            .total_invalidated_pages
            .saturating_add(freed as u64);
        self.stats.total_deferred_invalidations = self
            .stats
            .total_deferred_invalidations
            .saturating_add(deferred as u64);
        Ok((freed, deferred))
    }
}

#[cfg(test)]
#[path = "dsa_prefetch/tests.rs"]
mod tests;
