//! Event-fenced asynchronous Two-Tier VMM runtime controller (`Refs #2334`).
//!
//! Bridges boot-time two-tier VMM mapping ([`super::vmm_tier`], `#2348`) and
//! transactional migration / DSA sparse prefetch primitives
//! ([`super::vmm_migrate`], `#2363`) into a live, zero-`unsafe` controller
//! attached to [`crate::Session`] whenever `EMBER_KV_HOST_VMM_BYTES` or
//! `EMBER_KV_HOST_VMM_GIB` enables a non-zero host VMM budget:
//!
//! 1. **Event-Fenced Deferred Retirement ([`VmmInFlightRetirementQueue`]):**
//!    Asynchronous `RecordEvent` migrations transfer ownership of displaced
//!    source [`PageLease`]s into a FIFO stream-ordered queue. Displaced pages
//!    stay withheld from [`PagePool`] until `cuEventQuery` observes GPU
//!    completion (or `cuEventSynchronize` drains on shutdown / VRAM emergency),
//!    eliminating source-overwrite races without stalling the host thread.
//! 2. **Closed-Loop Watermark Rebalancing ([`VmmTierRuntime::step_rebalance_leases`]):**
//!    Drains newly completed retirements, evaluates [`plan_vmm_tier_rebalance`],
//!    selects tier-eligible page runs per candidate lease, issues bounded async
//!    multi-plane migrations on the dedicated `copy_stream`, and invalidates
//!    promoted pages from any active [`DsaStagingRing`].
//! 3. **Transactional 1-Layer-Ahead DSA Sparse Prefetch
//!    ([`VmmTierRuntime::prefetch_dsa_sparse_async`]):**
//!    Holds a dedicated VRAM [`PageLease`] backing a [`DsaStagingRing`],
//!    executes latent-only H2D staging copies on `copy_stream`, commits
//!    residency strictly on success (rolling back targeted victim slots on
//!    error), orders the compute stream behind the copy event via
//!    `cuStreamWaitEvent`, and updates lock-free atomic telemetry.

use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ember_core::{PageLease, PagePool, PageTier};

use super::vmm_migrate::{
    execute_vmm_lease_migration, page_tier_from_bounds, plan_vmm_tier_rebalance,
    CudaVmmCopyBackend, DsaPrefetchConfig, DsaSparsePrefetchPlan, DsaStagingRing,
    RebalanceCandidate, SeededU64BuildHasher, SeededU64Map, VmmCopyBackend, VmmCopySync,
    VmmMigrationOutcome, VmmMigrationReceipt, VmmTierRebalancePolicy,
};
use super::vmm_tier::VmmPlaneDescriptor;

type SeededSlotMap<V> = HashMap<i64, V, SeededU64BuildHasher>;
type SeededSlotSet = HashSet<i64, SeededU64BuildHasher>;

const DEFAULT_MAX_EVENT_POOL: usize = 64;
const MAX_STAGING_RING_PAGES: usize = 65_536;
/// Minimum GDDR7 VRAM pool size required before auto-sizing a dedicated
/// [`DsaStagingRing`] (`512` pages = `65,536` tokens on 128-token pages).
const AUTO_DSA_MIN_VRAM_PAGES: u64 = 512;
/// Minimum auto-sized [`DsaStagingRing`] capacity (`64` pages = `8,192` tokens).
const AUTO_DSA_RING_MIN_PAGES: usize = 64;
/// Maximum auto-sized [`DsaStagingRing`] capacity (`512` pages = `65,536` tokens;
/// `0.63%` of an 80,539-page RTX PRO 6000 GDDR7 pool).
const AUTO_DSA_RING_MAX_PAGES: usize = 512;
/// Share of GDDR7 VRAM pages reserved for auto-sized [`DsaStagingRing`] (`1.0%`).
const AUTO_DSA_RING_VRAM_BPS: u64 = 100;

/// Compute a safe default dedicated GDDR7 [`DsaStagingRing`] reservation for a
/// two-tier `(vram_pages, host_vmm_pages)` pool.
///
/// Returns `0` when Host-NUMA VMM is disabled, when VRAM is smaller than
/// [`AUTO_DSA_MIN_VRAM_PAGES`], or when the host tier holds fewer than
/// [`AUTO_DSA_RING_MIN_PAGES`] pages (preserving exact zero-reservation
/// behavior on small test pools and pure-VRAM boots).
#[must_use]
#[allow(dead_code)]
pub(crate) fn auto_dsa_staging_ring_pages(vram_pages: u64, host_vmm_pages: u64) -> usize {
    if vram_pages < AUTO_DSA_MIN_VRAM_PAGES || host_vmm_pages < AUTO_DSA_RING_MIN_PAGES as u64 {
        return 0;
    }
    let scaled = vram_pages.saturating_mul(AUTO_DSA_RING_VRAM_BPS) / 10_000;
    let host_cap = usize::try_from(host_vmm_pages).unwrap_or(AUTO_DSA_RING_MAX_PAGES);
    let clamped = usize::try_from(scaled)
        .unwrap_or(AUTO_DSA_RING_MAX_PAGES)
        .clamp(AUTO_DSA_RING_MIN_PAGES, AUTO_DSA_RING_MAX_PAGES);
    clamped.min(host_cap)
}
/// Number of timing-disabled CUDA events pre-created at boot alongside
/// [`VmmCopyStream`] strictly before `map_boot_cache_planes` claims remaining
/// VRAM down to `POST_GRAPH_FREE_MARGIN`. Avoids lazy post-boot
/// `cuEventCreate: out of memory` under tight VRAM budgets (`#2525` / `#2531`).
/// With wave-coalesced 1-event-per-wave retirement (`#2616`), 32 pre-created
/// events cover 32 simultaneous in-flight maintenance waves with zero lazy
/// `cuEventCreate` calls.
pub(crate) const PRECREATED_VMM_EVENTS: usize = 32;

/// Runtime policy & staging-ring configuration for [`VmmTierRuntime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VmmTierRuntimeConfig {
    pub(crate) policy: VmmTierRebalancePolicy,
    pub(crate) prefetch: DsaPrefetchConfig,
    /// Optional dedicated VRAM page count reserved at boot for the 1-layer-ahead
    /// [`DsaStagingRing`] (`0` disables the staging ring).
    pub(crate) staging_ring_pages: usize,
    /// Upper bound on recycled disable-timing CUDA event handles kept pooled.
    pub(crate) max_event_pool: usize,
}

impl Default for VmmTierRuntimeConfig {
    fn default() -> Self {
        Self {
            policy: VmmTierRebalancePolicy::default(),
            prefetch: DsaPrefetchConfig::default(),
            staging_ring_pages: 0,
            max_event_pool: DEFAULT_MAX_EVENT_POOL,
        }
    }
}

impl VmmTierRuntimeConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.policy.demote_high_water_bps >= 1 && self.policy.demote_high_water_bps <= 10_000,
            "demote_high_water_bps ({}) must be in 1..=10000",
            self.policy.demote_high_water_bps
        );
        ensure!(
            self.policy.demote_low_water_bps < self.policy.demote_high_water_bps,
            "demote_low_water_bps ({}) must be strictly less than demote_high_water_bps ({})",
            self.policy.demote_low_water_bps,
            self.policy.demote_high_water_bps
        );
        ensure!(
            self.policy.promote_min_vram_free_bps <= 10_000,
            "promote_min_vram_free_bps ({}) must be <= 10000",
            self.policy.promote_min_vram_free_bps
        );
        ensure!(
            self.policy.steady_demote_bytes_per_step > 0
                && self.policy.max_demote_bytes_per_step > 0
                && self.policy.max_promote_bytes_per_step > 0,
            "per-step VMM migration byte budgets must be positive"
        );
        ensure!(
            self.policy.demote_urgent_water_bps <= 10_000,
            "demote_urgent_water_bps ({}) must be <= 10000",
            self.policy.demote_urgent_water_bps
        );
        ensure!(
            self.staging_ring_pages <= MAX_STAGING_RING_PAGES,
            "staging_ring_pages ({}) must be <= {MAX_STAGING_RING_PAGES}",
            self.staging_ring_pages
        );
        ensure!(self.max_event_pool >= 1, "max_event_pool must be >= 1");
        Ok(())
    }
}

/// Lock-free atomic telemetry for live Two-Tier VMM migration and DSA sparse
/// prefetch.
#[derive(Debug, Default)]
pub(crate) struct VmmTierMetrics {
    demoted_pages: AtomicU64,
    promoted_pages: AtomicU64,
    demoted_pcie_bytes: AtomicU64,
    promoted_pcie_bytes: AtomicU64,
    gddr7_d2d_bytes: AtomicU64,
    async_migrations_started: AtomicU64,
    displaced_leases_retired: AtomicU64,
    migration_failures: AtomicU64,
    vram_capacity_pages: AtomicU64,
    vram_used_pages: AtomicU64,
    host_capacity_pages: AtomicU64,
    host_used_pages: AtomicU64,
    dsa_vram_hits: AtomicU64,
    dsa_staging_ring_hits: AtomicU64,
    dsa_staged_pages: AtomicU64,
    dsa_over_budget_skips: AtomicU64,
    dsa_prefetch_pcie_bytes: AtomicU64,
    dsa_dense_reload_bytes_avoided: AtomicU64,
    dsa_prefetch_failures: AtomicU64,
}

/// Consistent snapshot of [`VmmTierMetrics`] for `/metrics` and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VmmTierMetricsSnapshot {
    pub(crate) demoted_pages: u64,
    pub(crate) promoted_pages: u64,
    pub(crate) demoted_pcie_bytes: u64,
    pub(crate) promoted_pcie_bytes: u64,
    pub(crate) gddr7_d2d_bytes: u64,
    pub(crate) async_migrations_started: u64,
    pub(crate) displaced_leases_retired: u64,
    pub(crate) migration_failures: u64,
    pub(crate) vram_capacity_pages: u64,
    pub(crate) vram_used_pages: u64,
    pub(crate) host_capacity_pages: u64,
    pub(crate) host_used_pages: u64,
    pub(crate) dsa_vram_hits: u64,
    pub(crate) dsa_staging_ring_hits: u64,
    pub(crate) dsa_staged_pages: u64,
    pub(crate) dsa_over_budget_skips: u64,
    pub(crate) dsa_prefetch_pcie_bytes: u64,
    pub(crate) dsa_dense_reload_bytes_avoided: u64,
    pub(crate) dsa_prefetch_failures: u64,
}

impl VmmTierMetricsSnapshot {
    /// Returns `true` once any DSA sparse Host-VMM prefetch counter is non-zero.
    #[inline]
    #[must_use]
    pub(crate) const fn has_dsa_activity(&self) -> bool {
        self.dsa_vram_hits != 0
            || self.dsa_staging_ring_hits != 0
            || self.dsa_staged_pages != 0
            || self.dsa_over_budget_skips != 0
            || self.dsa_prefetch_pcie_bytes != 0
            || self.dsa_dense_reload_bytes_avoided != 0
            || self.dsa_prefetch_failures != 0
    }
}

impl VmmTierMetrics {
    #[must_use]
    pub(crate) fn snapshot(&self) -> VmmTierMetricsSnapshot {
        VmmTierMetricsSnapshot {
            demoted_pages: self.demoted_pages.load(Ordering::Relaxed),
            promoted_pages: self.promoted_pages.load(Ordering::Relaxed),
            demoted_pcie_bytes: self.demoted_pcie_bytes.load(Ordering::Relaxed),
            promoted_pcie_bytes: self.promoted_pcie_bytes.load(Ordering::Relaxed),
            gddr7_d2d_bytes: self.gddr7_d2d_bytes.load(Ordering::Relaxed),
            async_migrations_started: self.async_migrations_started.load(Ordering::Relaxed),
            displaced_leases_retired: self.displaced_leases_retired.load(Ordering::Relaxed),
            migration_failures: self.migration_failures.load(Ordering::Relaxed),
            vram_capacity_pages: self.vram_capacity_pages.load(Ordering::Relaxed),
            vram_used_pages: self.vram_used_pages.load(Ordering::Relaxed),
            host_capacity_pages: self.host_capacity_pages.load(Ordering::Relaxed),
            host_used_pages: self.host_used_pages.load(Ordering::Relaxed),
            dsa_vram_hits: self.dsa_vram_hits.load(Ordering::Relaxed),
            dsa_staging_ring_hits: self.dsa_staging_ring_hits.load(Ordering::Relaxed),
            dsa_staged_pages: self.dsa_staged_pages.load(Ordering::Relaxed),
            dsa_over_budget_skips: self.dsa_over_budget_skips.load(Ordering::Relaxed),
            dsa_prefetch_pcie_bytes: self.dsa_prefetch_pcie_bytes.load(Ordering::Relaxed),
            dsa_dense_reload_bytes_avoided: self
                .dsa_dense_reload_bytes_avoided
                .load(Ordering::Relaxed),
            dsa_prefetch_failures: self.dsa_prefetch_failures.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn record_tier_stats(&self, stats: ember_core::PagePoolTierStats) {
        self.vram_capacity_pages
            .store(stats.vram_capacity as u64, Ordering::Relaxed);
        self.vram_used_pages
            .store(stats.vram_in_use as u64, Ordering::Relaxed);
        self.host_capacity_pages
            .store(stats.host_vmm_capacity as u64, Ordering::Relaxed);
        self.host_used_pages
            .store(stats.host_vmm_in_use as u64, Ordering::Relaxed);
    }

    fn record_migration(&self, receipt: VmmMigrationReceipt) {
        self.async_migrations_started
            .fetch_add(1, Ordering::Relaxed);
        self.gddr7_d2d_bytes
            .fetch_add(receipt.gddr7_d2d_bytes, Ordering::Relaxed);
        match receipt.target_tier {
            PageTier::HostVmm => {
                self.demoted_pages
                    .fetch_add(receipt.pages_migrated as u64, Ordering::Relaxed);
                self.demoted_pcie_bytes
                    .fetch_add(receipt.pcie_bytes, Ordering::Relaxed);
            }
            PageTier::Vram => {
                self.promoted_pages
                    .fetch_add(receipt.pages_migrated as u64, Ordering::Relaxed);
                self.promoted_pcie_bytes
                    .fetch_add(receipt.pcie_bytes, Ordering::Relaxed);
            }
        }
    }

    fn record_prefetch(&self, plan: &DsaSparsePrefetchPlan) {
        self.dsa_vram_hits
            .fetch_add(plan.vram_resident_hits as u64, Ordering::Relaxed);
        self.dsa_staging_ring_hits
            .fetch_add(plan.staging_ring_hits as u64, Ordering::Relaxed);
        self.dsa_staged_pages
            .fetch_add(plan.staged_pages as u64, Ordering::Relaxed);
        self.dsa_over_budget_skips
            .fetch_add(plan.skipped_over_budget_pages as u64, Ordering::Relaxed);
        self.dsa_prefetch_pcie_bytes
            .fetch_add(plan.pcie_prefetch_bytes, Ordering::Relaxed);
        self.dsa_dense_reload_bytes_avoided
            .fetch_add(plan.dense_reload_bytes_avoided, Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct PendingStreamEvent {
    /// Strictly monotonic FIFO sequence number assigned when this event is
    /// enqueued on `copy_stream` (`1, 2, ...`).
    seq: u64,
    event: u64,
    /// Displaced source leases held alive until `event` signals complete on the
    /// GPU (empty for sparse-prefetch completion events; one or more leases
    /// when a wave event fences a batch of migrations).
    displaced: Vec<PageLease>,
    /// Cached-prefix slots (root + idle descendants) whose pages were promoted
    /// into GDDR7 VRAM by this async copy and MUST remain hidden from
    /// cross-rank BAR1 P2P advertisements until `event` signals complete on
    /// the GPU (empty for demotions and sparse prefetches).
    promoted_slots: Vec<i64>,
    /// Exact GDDR7 destination page ids written by this promotion event.
    /// `None` means the enqueue path could not prove the destination page set
    /// and report-overlap checks must fail closed for any non-empty report.
    promoted_pages: Option<Vec<u32>>,
    /// Cached-prefix slots (root + idle descendants) whose pages were demoted
    /// into Host-NUMA VMM by this async copy and require `compute_stream` to
    /// wait on `event` before reading, strict-clearing, parking, or releasing
    /// their `HostVmm` pages while `event` has not yet signaled (empty for
    /// promotions and sparse prefetches).
    demoted_slots: Vec<i64>,
    /// Displaced GDDR7 VRAM pages (`pid < vram_boundary`) held by this
    /// event's `displaced` leases, snapshotted once at push time so the
    /// wave-boundary in-flight VRAM count never rescans lease page lists.
    displaced_vram_pages: usize,
    displaced_pages: usize,
}

/// FIFO stream-ordered retirement queue holding in-flight GPU completion events
/// and their displaced [`PageLease`]s until `cuEventQuery` reports completion.
#[derive(Debug)]
pub(crate) struct VmmInFlightRetirementQueue {
    pending: VecDeque<PendingStreamEvent>,
    free_events: Vec<u64>,
    max_free_events: usize,
    /// Immutable owning-GPU VRAM page boundary (`0..vram_boundary`), captured
    /// from the runtime so push-time accounting needs no per-query scan.
    vram_boundary: u64,
    /// Sum of `PendingStreamEvent::displaced_vram_pages` across `pending`.
    in_flight_displaced_vram_pages: usize,
    held_displaced_pages: usize,
    /// Strictly monotonic counter assigning [`PendingStreamEvent::seq`].
    next_event_seq: u64,
    /// `(compute_stream, max_seq)` of the highest `copy_stream` event sequence
    /// number that `compute_stream` has already been ordered behind via
    /// `cuStreamWaitEvent`. Because both streams execute in strict FIFO order,
    /// any event with `seq <= max_seq` is already visible to all subsequent
    /// operations on the same `compute_stream`.
    fenced_compute_stream: Option<(u64, u64)>,
    /// Reference count of in-flight Host-VMM -> VRAM promotions per resident
    /// cached-prefix slot. A slot stays excluded from cross-rank BAR1 P2P
    /// publication until every promotion event touching it has completed on
    /// the GPU.
    unsettled_promoted_counts: SeededSlotMap<u32>,
    /// Slots whose promotion wave failed both event synchronization/recording
    /// and fallback recovery (fail-closed permanent taint forcing synchronous
    /// copy-stream drain on any future targeted fence).
    permanently_unsettled_promoted_slots: SeededSlotSet,
    /// Reference count of in-flight VRAM -> Host-VMM demotions per resident
    /// cached-prefix slot. Cold L2 evictions and hit reads only fence
    /// `compute_stream` when a targeted slot is still unsettled here.
    unsettled_demoted_counts: SeededSlotMap<u32>,
    /// Slots whose demotion wave failed both event synchronization/recording
    /// and fallback recovery (fail-closed permanent taint forcing synchronous
    /// copy-stream drain on any future targeted fence).
    permanently_unsettled_demoted_slots: SeededSlotSet,
}

impl VmmInFlightRetirementQueue {
    #[must_use]
    pub(crate) fn with_precreated_events(
        max_free_events: usize,
        vram_boundary: u64,
        precreated_events: Vec<u64>,
    ) -> Self {
        let max_free = max_free_events.max(precreated_events.len()).max(1);
        Self {
            pending: VecDeque::new(),
            free_events: precreated_events,
            max_free_events: max_free,
            vram_boundary,
            in_flight_displaced_vram_pages: 0,
            held_displaced_pages: 0,
            next_event_seq: 0,
            fenced_compute_stream: None,
            unsettled_promoted_counts: SeededSlotMap::default(),
            permanently_unsettled_promoted_slots: SeededSlotSet::default(),
            unsettled_demoted_counts: SeededSlotMap::default(),
            permanently_unsettled_demoted_slots: SeededSlotSet::default(),
        }
    }

    #[inline]
    fn alloc_event_seq(&mut self) -> u64 {
        self.next_event_seq = self.next_event_seq.saturating_add(1);
        self.next_event_seq
    }

    #[inline]
    fn is_compute_stream_fenced_through(&self, compute_stream: u64, seq: u64) -> bool {
        matches!(
            self.fenced_compute_stream,
            Some((s, fenced_seq)) if s == compute_stream && seq <= fenced_seq
        )
    }

    #[inline]
    fn record_compute_stream_fenced(&mut self, compute_stream: u64, seq: u64) {
        match self.fenced_compute_stream {
            Some((s, prev_seq)) if s == compute_stream => {
                self.fenced_compute_stream = Some((s, prev_seq.max(seq)));
            }
            _ => {
                self.fenced_compute_stream = Some((compute_stream, seq));
            }
        }
    }

    #[inline]
    fn pop_pending(&mut self) -> Option<PendingStreamEvent> {
        let event = self.pending.pop_front()?;
        // Even a failed sync permanently withholds its displaced leases:
        // they are no longer pending returns that reclaim can credit.
        self.in_flight_displaced_vram_pages -= event.displaced_vram_pages;
        self.held_displaced_pages -= event.displaced_pages;
        Some(event)
    }

    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn in_flight_events(&self) -> usize {
        self.pending.len()
    }

    #[must_use]
    pub(crate) fn held_displaced_pages(&self) -> usize {
        self.held_displaced_pages
    }

    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn pooled_events(&self) -> usize {
        self.free_events.len()
    }

    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn latest_event(&self) -> Option<u64> {
        self.pending.back().map(|p| p.event)
    }

    /// O(1) check whether any in-flight copy event currently holds a displaced
    /// GDDR7 VRAM lease (`pid < vram_boundary`) that draining would return to
    /// [`PagePool`].
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_in_flight_displaced_vram(&self) -> bool {
        self.in_flight_displaced_vram_pages > 0
    }

    /// O(1) count of displaced GDDR7 VRAM pages (`pid < vram_boundary`) held by
    /// in-flight copy events that draining would return to [`PagePool`].
    #[must_use]
    pub(crate) fn in_flight_displaced_vram_pages(&self) -> usize {
        self.in_flight_displaced_vram_pages
    }

    /// Record that the most recently enqueued in-flight copy event promotes
    /// pages referenced by `slots` into GDDR7 VRAM, hiding those slots from
    /// sibling-rank BAR1 P2P reads until the GPU event completes.
    pub(crate) fn attach_promoted_slots_to_latest(&mut self, slots: &[i64]) {
        if slots.is_empty() {
            return;
        }
        let Some(back) = self.pending.back_mut() else {
            return;
        };
        // This legacy helper carries slot ids only; without exact destination
        // page ids, report-overlap checks conservatively fail closed.
        back.promoted_pages = None;
        back.promoted_slots.reserve(slots.len());
        for &slot in slots {
            back.promoted_slots.push(slot);
            let count = self.unsettled_promoted_counts.entry(slot).or_insert(0);
            *count = count.saturating_add(1);
        }
    }

    /// O(1) check whether any async Host-VMM -> VRAM promotion is currently
    /// unsettled on the GPU copy stream.
    #[inline]
    #[must_use]
    pub(crate) fn has_unsettled_promotions(&self) -> bool {
        !self.unsettled_promoted_counts.is_empty()
    }

    /// Snapshot of the resident cached-prefix slots whose async Host-VMM ->
    /// VRAM promotion has not yet settled on the copy stream. Order is
    /// unspecified; callers that need deterministic diagnostics sort it.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn unsettled_promoted_slots(&self) -> Vec<i64> {
        self.unsettled_promoted_counts.keys().copied().collect()
    }

    /// Snapshot of exact GDDR7 destination page ids written by unsettled
    /// Host-VMM -> VRAM promotion events, plus whether the evidence is
    /// complete for every unsettled promotion.
    ///
    /// `complete == false` means at least one unsettled promotion lacks exact
    /// destination page ids (legacy slot-only attach or failed copy event) or
    /// a permanent `event_sync` taint exists; callers must fail closed and
    /// settle the copy stream for any non-empty peer-read report.
    #[must_use]
    pub(crate) fn unsettled_promoted_page_ids(&self) -> (std::borrow::Cow<'_, [u32]>, bool) {
        use std::borrow::Cow;
        if self.unsettled_promoted_counts.is_empty() {
            return (Cow::Borrowed(&[]), true);
        }
        // Borrow a single wave's already sorted evidence. Only overlapping
        // promotion waves need a temporary union at the report boundary.
        let mut pages: Cow<'_, [u32]> = Cow::Borrowed(&[]);
        let mut complete = self.permanently_unsettled_promoted_slots.is_empty();
        for pending in &self.pending {
            if pending.promoted_slots.is_empty() {
                continue;
            }
            match pending.promoted_pages.as_deref() {
                Some(ids) if pages.is_empty() => pages = Cow::Borrowed(ids),
                Some(ids) => pages.to_mut().extend_from_slice(ids),
                None => complete = false,
            }
        }
        if let Cow::Owned(ids) = &mut pages {
            ids.sort_unstable();
            ids.dedup();
        }
        let complete = complete && !pages.is_empty();
        (pages, complete)
    }

    /// O(1) check whether `slot` has any in-flight Host-VMM -> VRAM promotion
    /// whose GPU completion event has not yet signaled.
    #[inline]
    #[must_use]
    pub(crate) fn is_slot_promotion_unsettled(&self, slot: i64) -> bool {
        !self.unsettled_promoted_counts.is_empty()
            && self.unsettled_promoted_counts.contains_key(&slot)
    }

    /// O(1) check whether any promoted slot is permanently unsettled after a
    /// prior copy-stream failure.
    #[inline]
    #[must_use]
    pub(crate) fn has_permanently_unsettled_promotions(&self) -> bool {
        !self.permanently_unsettled_promoted_slots.is_empty()
    }

    #[must_use]
    pub(crate) fn unsettled_promoted_slot_count(&self) -> usize {
        self.unsettled_promoted_counts.len()
    }

    /// Transfer unsettled-promotion tracking when `snapshot_overflow` rekeys a
    /// physical state-pool row `old_slot` onto virtual slot `new_slot`.
    pub(crate) fn rekey_unsettled_promoted_slot(&mut self, old_slot: i64, new_slot: i64) {
        if old_slot == new_slot {
            return;
        }
        if self.permanently_unsettled_promoted_slots.remove(&old_slot) {
            self.permanently_unsettled_promoted_slots.insert(new_slot);
        }
        if self.unsettled_promoted_counts.is_empty() {
            return;
        }
        let Some(count) = self.unsettled_promoted_counts.remove(&old_slot) else {
            return;
        };
        let entry = self.unsettled_promoted_counts.entry(new_slot).or_insert(0);
        *entry = entry.saturating_add(count);
        for pending in &mut self.pending {
            for slot in &mut pending.promoted_slots {
                if *slot == old_slot {
                    *slot = new_slot;
                }
            }
        }
    }

    /// O(1) check whether any async VRAM -> Host-VMM demotion is currently
    /// unsettled on the GPU copy stream.
    #[inline]
    #[must_use]
    pub(crate) fn has_unsettled_demotions(&self) -> bool {
        !self.unsettled_demoted_counts.is_empty()
    }

    /// O(1) check whether any demoted slot is permanently unsettled after a
    /// prior copy-stream failure.
    #[inline]
    #[must_use]
    pub(crate) fn has_permanently_unsettled_demotions(&self) -> bool {
        !self.permanently_unsettled_demoted_slots.is_empty()
    }

    /// O(1) check whether `slot` has any in-flight VRAM -> Host-VMM demotion
    /// whose GPU completion event has not yet signaled.
    #[inline]
    #[must_use]
    pub(crate) fn is_slot_demotion_unsettled(&self, slot: i64) -> bool {
        !self.unsettled_demoted_counts.is_empty()
            && self.unsettled_demoted_counts.contains_key(&slot)
    }

    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn unsettled_demoted_slot_count(&self) -> usize {
        self.unsettled_demoted_counts.len()
    }

    /// Transfer unsettled-demotion tracking when `snapshot_overflow` rekeys a
    /// physical state-pool row `old_slot` onto virtual slot `new_slot`.
    pub(crate) fn rekey_unsettled_demoted_slot(&mut self, old_slot: i64, new_slot: i64) {
        if old_slot == new_slot {
            return;
        }
        if self.permanently_unsettled_demoted_slots.remove(&old_slot) {
            self.permanently_unsettled_demoted_slots.insert(new_slot);
        }
        if self.unsettled_demoted_counts.is_empty() {
            return;
        }
        let Some(count) = self.unsettled_demoted_counts.remove(&old_slot) else {
            return;
        };
        let entry = self.unsettled_demoted_counts.entry(new_slot).or_insert(0);
        *entry = entry.saturating_add(count);
        for pending in &mut self.pending {
            for slot in &mut pending.demoted_slots {
                if *slot == old_slot {
                    *slot = new_slot;
                }
            }
        }
    }

    fn settle_demoted_slots(&mut self, demoted_slots: &[i64]) {
        for &slot in demoted_slots {
            if let Some(count) = self.unsettled_demoted_counts.get_mut(&slot) {
                if *count <= 1 {
                    self.unsettled_demoted_counts.remove(&slot);
                } else {
                    *count -= 1;
                }
            }
        }
    }

    fn settle_promoted_slots(&mut self, promoted_slots: &[i64]) -> usize {
        let mut fully_settled = 0usize;
        for &slot in promoted_slots {
            if let Some(count) = self.unsettled_promoted_counts.get_mut(&slot) {
                if *count <= 1 {
                    self.unsettled_promoted_counts.remove(&slot);
                    fully_settled += 1;
                } else {
                    *count -= 1;
                }
            }
        }
        fully_settled
    }

    pub(crate) fn acquire_event<B: VmmCopyBackend>(&mut self, backend: &mut B) -> Result<u64> {
        if let Some(event) = self.free_events.pop() {
            return Ok(event);
        }
        backend.event_create_disable_timing()
    }

    pub(crate) fn return_unused_event<B: VmmCopyBackend>(&mut self, event: u64, backend: &mut B) {
        if self.free_events.len() < self.max_free_events {
            self.free_events.push(event);
        } else {
            let _ = backend.event_destroy(event);
        }
    }

    pub(crate) fn push_in_flight(&mut self, event: u64, displaced: Option<PageLease>) {
        self.push_in_flight_wave(
            event,
            displaced.into_iter().collect(),
            Vec::new(),
            None,
            Vec::new(),
        );
    }

    /// Push one coalesced wave event fencing every displaced source lease,
    /// promoted cached-prefix slot, and demoted cached-prefix slot queued
    /// during a single maintenance wave on `copy_stream`.
    pub(crate) fn push_in_flight_wave(
        &mut self,
        event: u64,
        displaced: Vec<PageLease>,
        promoted_slots: Vec<i64>,
        promoted_pages: Option<Vec<u32>>,
        demoted_slots: Vec<i64>,
    ) {
        let mut displaced_pages = 0;
        let mut displaced_vram_pages = 0;
        for lease in &displaced {
            let pages = lease.pages();
            displaced_pages += pages.len();
            displaced_vram_pages += pages
                .iter()
                .filter(|&&pid| pid < self.vram_boundary)
                .count();
        }
        self.held_displaced_pages += displaced_pages;
        self.in_flight_displaced_vram_pages += displaced_vram_pages;
        for &slot in &promoted_slots {
            let count = self.unsettled_promoted_counts.entry(slot).or_insert(0);
            *count = count.saturating_add(1);
        }
        for &slot in &demoted_slots {
            let count = self.unsettled_demoted_counts.entry(slot).or_insert(0);
            *count = count.saturating_add(1);
        }
        let seq = self.alloc_event_seq();
        let mut promoted_pages =
            promoted_pages.filter(|pages| !promoted_slots.is_empty() && !pages.is_empty());
        if let Some(pages) = &mut promoted_pages {
            pages.sort_unstable();
            pages.dedup();
        }
        self.pending.push_back(PendingStreamEvent {
            seq,
            event,
            displaced,
            promoted_slots,
            promoted_pages,
            demoted_slots,
            displaced_vram_pages,
            displaced_pages,
        });
    }

    /// Permanently withhold `slots` from cross-rank BAR1 P2P publication after
    /// both wave-event commit and synchronous `stream_sync` fallback failed.
    pub(crate) fn mark_slots_permanently_unsettled(&mut self, slots: &[i64]) {
        for &slot in slots {
            let count = self.unsettled_promoted_counts.entry(slot).or_insert(0);
            *count = count.saturating_add(1);
            self.permanently_unsettled_promoted_slots.insert(slot);
        }
    }

    /// Permanently mark `slots` as having an unsettled `HostVmm` demotion after
    /// both wave-event commit and synchronous `stream_sync` fallback failed.
    pub(crate) fn mark_demoted_slots_permanently_unsettled(&mut self, slots: &[i64]) {
        for &slot in slots {
            let count = self.unsettled_demoted_counts.entry(slot).or_insert(0);
            *count = count.saturating_add(1);
            self.permanently_unsettled_demoted_slots.insert(slot);
        }
    }

    /// Non-blocking FIFO poll of `pending` events. Drops every completed
    /// `displaced` lease back to [`PagePool`], settles promoted/demoted slots
    /// whose refcount reaches zero, and recycles completed CUDA events. Returns
    /// `(retired_leases, fully_settled_promoted_slots, result)` so partial
    /// completions prior to a `cuEventQuery` error are still accounted for.
    pub(crate) fn poll_retirements_with_promotions<B: VmmCopyBackend>(
        &mut self,
        backend: &mut B,
    ) -> (usize, usize, Result<()>) {
        let mut retired_leases = 0usize;
        let mut settled_promoted_slots = 0usize;
        while let Some(front) = self.pending.front() {
            match backend.event_query(front.event) {
                Ok(true) => {}
                Ok(false) => {
                    // Single copy stream executes events in strict FIFO order.
                    break;
                }
                Err(err) => return (retired_leases, settled_promoted_slots, Err(err)),
            }
            let done = self.pop_pending().expect("checked non-empty");
            if !done.promoted_slots.is_empty() {
                settled_promoted_slots += self.settle_promoted_slots(&done.promoted_slots);
            }
            if !done.demoted_slots.is_empty() {
                self.settle_demoted_slots(&done.demoted_slots);
            }
            retired_leases += done.displaced.len();
            drop(done.displaced);
            self.return_unused_event(done.event, backend);
        }
        (retired_leases, settled_promoted_slots, Ok(()))
    }

    /// Blocking FIFO drain of all in-flight events (for shutdown or VRAM
    /// pressure recovery). Returns `(retired_leases, settled_promoted_slots, result)`.
    ///
    /// Fail-closed: if `event_sync` fails on an entry, its displaced leases are
    /// withheld (forgotten), its `promoted_slots` remain marked unsettled so
    /// sibling ranks can never read unproven VRAM pages, and its `demoted_slots`
    /// are permanently tainted so future targeted fences fail closed.
    pub(crate) fn drain_all_with_promotions<B: VmmCopyBackend>(
        &mut self,
        backend: &mut B,
    ) -> (usize, usize, Result<()>) {
        let mut retired_leases = 0usize;
        let mut settled_promoted_slots = 0usize;
        while let Some(front) = self.pop_pending() {
            if let Err(err) = backend.event_sync(front.event) {
                // Fail-closed: if `event_sync` fails, DMA reading `displaced`
                // or writing migrated pages may still be active; withhold
                // every displaced lease and keep promoted/demoted slots unsettled.
                for displaced in front.displaced {
                    std::mem::forget(displaced);
                }
                self.permanently_unsettled_promoted_slots
                    .extend(front.promoted_slots.iter().copied());
                self.permanently_unsettled_demoted_slots
                    .extend(front.demoted_slots.iter().copied());
                let _ = backend.event_destroy(front.event);
                return (retired_leases, settled_promoted_slots, Err(err));
            }
            if !front.promoted_slots.is_empty() {
                settled_promoted_slots += self.settle_promoted_slots(&front.promoted_slots);
            }
            if !front.demoted_slots.is_empty() {
                self.settle_demoted_slots(&front.demoted_slots);
            }
            retired_leases += front.displaced.len();
            drop(front.displaced);
            self.return_unused_event(front.event, backend);
        }
        (retired_leases, settled_promoted_slots, Ok(()))
    }

    /// Blocking FIFO drain of all in-flight events up through the latest
    /// unsettled Host-VMM -> VRAM promotion event so a sibling GPU issuing
    /// cross-rank BAR1 `cuMemcpyPeerAsync` on its own stream never reads
    /// unsettled VRAM pages.
    ///
    /// Fast paths:
    /// - Returns `(0, 0, Ok(()))` immediately when `unsettled_promoted_counts`
    ///   is empty (zero CUDA calls).
    /// - Runs a non-blocking `poll_retirements_with_promotions` pass first so
    ///   already-completed promotions settle without calling `event_sync`.
    /// - Stops immediately after the last pending promotion event so trailing
    ///   demotions queued behind it keep executing asynchronously.
    ///
    /// Fail-closed: on `event_sync` error, forgets every displaced lease and
    /// leaves `promoted_slots` / `demoted_slots` marked unsettled. Subsequent
    /// calls stay fail-closed (`Err`) as long as any orphaned slot remains
    /// permanently unsettled in `unsettled_promoted_counts`, even after healthy
    /// newer promotion events drain cleanly.
    pub(crate) fn drain_unsettled_promotions_with_promotions<B: VmmCopyBackend>(
        &mut self,
        backend: &mut B,
    ) -> (usize, usize, Result<()>) {
        if self.unsettled_promoted_counts.is_empty() {
            return (0, 0, Ok(()));
        }
        let (mut retired_leases, mut settled_promoted_slots, poll_res) =
            self.poll_retirements_with_promotions(backend);
        if poll_res.is_err() || self.unsettled_promoted_counts.is_empty() {
            return (retired_leases, settled_promoted_slots, poll_res);
        }
        if let Some(last_promo_idx) = self
            .pending
            .iter()
            .rposition(|entry| !entry.promoted_slots.is_empty())
        {
            for _ in 0..=last_promo_idx {
                let Some(front) = self.pop_pending() else {
                    break;
                };
                if let Err(err) = backend.event_sync(front.event) {
                    for displaced in front.displaced {
                        std::mem::forget(displaced);
                    }
                    self.permanently_unsettled_promoted_slots
                        .extend(front.promoted_slots.iter().copied());
                    self.permanently_unsettled_demoted_slots
                        .extend(front.demoted_slots.iter().copied());
                    let _ = backend.event_destroy(front.event);
                    return (retired_leases, settled_promoted_slots, Err(err));
                }
                if !front.promoted_slots.is_empty() {
                    settled_promoted_slots += self.settle_promoted_slots(&front.promoted_slots);
                }
                if !front.demoted_slots.is_empty() {
                    self.settle_demoted_slots(&front.demoted_slots);
                }
                retired_leases += front.displaced.len();
                drop(front.displaced);
                self.return_unused_event(front.event, backend);
            }
        }
        if !self.unsettled_promoted_counts.is_empty() {
            return (
                retired_leases,
                settled_promoted_slots,
                Err(anyhow::anyhow!(
                    "{} VMM promoted slot(s) remain permanently unsettled after a prior event_sync failure",
                    self.unsettled_promoted_counts.len()
                )),
            );
        }
        (retired_leases, settled_promoted_slots, Ok(()))
    }

    /// Blocking FIFO drain of all in-flight events (for shutdown or VRAM
    /// pressure recovery). Returns the number of displaced leases retired.
    pub(crate) fn drain_all<B: VmmCopyBackend>(&mut self, backend: &mut B) -> Result<usize> {
        let (retired, _, res) = self.drain_all_with_promotions(backend);
        res.map(|()| retired)
    }

    /// Order `compute_stream` behind the most recently recorded copy-stream
    /// event without stalling the host thread (skipping redundant waits when
    /// `compute_stream` is already ordered at or past that event).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn fence_compute_stream<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        let Some(back) = self.pending.back() else {
            return Ok(None);
        };
        let target_seq = back.seq;
        let target_event = back.event;
        if self.is_compute_stream_fenced_through(compute_stream, target_seq) {
            return Ok(None);
        }
        backend.stream_wait_event(compute_stream, target_event)?;
        self.record_compute_stream_fenced(compute_stream, target_seq);
        Ok(Some(target_event))
    }

    /// Order `compute_stream` behind ONLY the latest unsettled `copy_stream`
    /// demotion event that wrote any slot in `slots`, skipping
    /// `stream_wait_event` completely when no targeted slot has an unsettled
    /// demotion or `compute_stream` is already ordered past that event.
    pub(crate) fn fence_compute_stream_for_demoted_slots<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        slots: &[i64],
        backend: &mut B,
    ) -> Result<Option<u64>> {
        if slots.is_empty() || self.unsettled_demoted_counts.is_empty() {
            return Ok(None);
        }
        let mut has_unsettled = false;
        for &slot in slots {
            if self.permanently_unsettled_demoted_slots.contains(&slot) {
                bail!(
                    "VMM demoted slot {slot} remains permanently unsettled after a prior copy-stream failure"
                );
            }
            if self.unsettled_demoted_counts.contains_key(&slot) {
                has_unsettled = true;
            }
        }
        if !has_unsettled {
            return Ok(None);
        }
        let already_fenced_seq = match self.fenced_compute_stream {
            Some((s, seq)) if s == compute_stream => seq,
            _ => 0,
        };
        let mut target: Option<(u64, u64)> = None;
        for pending in self.pending.iter().rev() {
            if pending.seq <= already_fenced_seq {
                break;
            }
            if pending.demoted_slots.is_empty() {
                continue;
            }
            if slots
                .iter()
                .any(|slot| pending.demoted_slots.contains(slot))
            {
                target = Some((pending.seq, pending.event));
                break;
            }
        }
        let Some((target_seq, target_event)) = target else {
            return Ok(None);
        };
        backend.stream_wait_event(compute_stream, target_event)?;
        self.record_compute_stream_fenced(compute_stream, target_seq);
        Ok(Some(target_event))
    }

    /// Order `compute_stream` behind ONLY the latest unsettled `copy_stream`
    /// promotion event that wrote any slot in `slots`, skipping
    /// `stream_wait_event` completely when no targeted slot has an unsettled
    /// promotion or `compute_stream` is already ordered past that event.
    pub(crate) fn fence_compute_stream_for_promoted_slots<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        slots: &[i64],
        backend: &mut B,
    ) -> Result<Option<u64>> {
        if slots.is_empty() || self.unsettled_promoted_counts.is_empty() {
            return Ok(None);
        }
        let mut has_unsettled = false;
        for &slot in slots {
            if self.permanently_unsettled_promoted_slots.contains(&slot) {
                bail!(
                    "VMM promoted slot {slot} remains permanently unsettled after a prior copy-stream failure"
                );
            }
            if self.unsettled_promoted_counts.contains_key(&slot) {
                has_unsettled = true;
            }
        }
        if !has_unsettled {
            return Ok(None);
        }
        let already_fenced_seq = match self.fenced_compute_stream {
            Some((s, seq)) if s == compute_stream => seq,
            _ => 0,
        };
        let mut target: Option<(u64, u64)> = None;
        for pending in self.pending.iter().rev() {
            if pending.seq <= already_fenced_seq {
                break;
            }
            if pending.promoted_slots.is_empty() {
                continue;
            }
            if slots
                .iter()
                .any(|slot| pending.promoted_slots.contains(slot))
            {
                target = Some((pending.seq, pending.event));
                break;
            }
        }
        let Some((target_seq, target_event)) = target else {
            return Ok(None);
        };
        backend.stream_wait_event(compute_stream, target_event)?;
        self.record_compute_stream_fenced(compute_stream, target_seq);
        Ok(Some(target_event))
    }

    /// Order `compute_stream` behind the latest unsettled `copy_stream`
    /// demotion event (used for standalone `HostVmm` [`PageLease`] releases
    /// that carry no cached slot ID), skipping when no demotion is unsettled or
    /// `compute_stream` is already ordered past it.
    pub(crate) fn fence_compute_stream_for_demotions<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        if !self.permanently_unsettled_demoted_slots.is_empty() {
            bail!(
                "{} VMM demoted slot(s) remain permanently unsettled after a prior copy-stream failure",
                self.permanently_unsettled_demoted_slots.len()
            );
        }
        if self.unsettled_demoted_counts.is_empty() {
            return Ok(None);
        }
        let already_fenced_seq = match self.fenced_compute_stream {
            Some((s, seq)) if s == compute_stream => seq,
            _ => 0,
        };
        let mut target: Option<(u64, u64)> = None;
        for pending in self.pending.iter().rev() {
            if pending.seq <= already_fenced_seq {
                break;
            }
            if !pending.demoted_slots.is_empty() {
                target = Some((pending.seq, pending.event));
                break;
            }
        }
        let Some((target_seq, target_event)) = target else {
            return Ok(None);
        };
        backend.stream_wait_event(compute_stream, target_event)?;
        self.record_compute_stream_fenced(compute_stream, target_seq);
        Ok(Some(target_event))
    }

    /// Leak all in-flight displaced leases and clear event handles without
    /// calling CUDA sync/destroy APIs during operator stop or runtime world
    /// abort (`#2530` parity).
    pub(crate) fn leak_for_abort(&mut self) {
        while let Some(front) = self.pop_pending() {
            for displaced in front.displaced {
                std::mem::forget(displaced);
            }
        }
        self.free_events.clear();
        self.fenced_compute_stream = None;
        self.unsettled_promoted_counts.clear();
        self.permanently_unsettled_promoted_slots.clear();
        self.unsettled_demoted_counts.clear();
        self.permanently_unsettled_demoted_slots.clear();
    }

    /// Drain all in-flight events and destroy every pooled CUDA event handle.
    pub(crate) fn shutdown<B: VmmCopyBackend>(&mut self, backend: &mut B) -> Result<usize> {
        let drain_res = self.drain_all(backend);
        while let Some(event) = self.free_events.pop() {
            let _ = backend.event_destroy(event);
        }
        drain_res
    }
}

/// Owned VRAM staging lease paired with its [`DsaStagingRing`] so [`PagePool`]
/// never re-allocates dedicated sparse-prefetch staging slots while active.
#[derive(Debug)]
struct ActiveDsaStagingRing {
    _staging_lease: PageLease,
    ring: DsaStagingRing,
    /// Reusable timing-disabled CUDA event recorded on `compute_stream` to
    /// fence `copy_stream` writes behind prior attention reads from staging slots.
    compute_done_event: Option<u64>,
    /// Compute stream that observed resident staging-ring slots on the latest
    /// wave and has not yet had `compute_done_event` recorded after its kernels.
    exposed_compute_stream: Option<u64>,
    /// Whether `compute_done_event` was recorded on `compute_stream` and must
    /// be awaited by `copy_stream` before overwriting any staging slot.
    pending_copy_wait_on_compute: bool,
    /// Unreferenced (`PagePool` tag == 0) Host-VMM pages waiting for the active
    /// `compute_stream` wave to complete (or `copy_stream` to be fenced behind
    /// it) before releasing their GDDR7 staging-ring slots.
    pending_invalidations: Vec<u64>,
}

/// Summary returned by one closed-loop [`VmmTierRuntime::step_rebalance_leases`]
/// step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct VmmRebalanceStepReport {
    pub(crate) retired_leases_before_step: usize,
    pub(crate) migrations_issued: usize,
    pub(crate) pages_demoted: usize,
    pub(crate) pages_promoted: usize,
    pub(crate) pcie_bytes: u64,
    pub(crate) gddr7_d2d_bytes: u64,
    pub(crate) last_event: Option<u64>,
}

/// Outcome of committing ONE coalesced wave-end retirement event on
/// `copy_stream` via [`VmmTierRuntime::commit_wave_event`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VmmWaveCommitOutcome {
    /// No displaced leases or promoted slots needed fencing.
    Empty,
    /// One non-timing CUDA event recorded on `copy_stream` and pushed into
    /// [`VmmInFlightRetirementQueue`].
    Recorded(u64),
    /// Event acquisition or recording failed, so `copy_stream` was drained
    /// synchronously (`stream_sync`) and all displaced leases retired safely.
    SyncedFallback { retired: usize },
}

/// Live asynchronous Two-Tier VMM runtime controller attached to
/// [`crate::Session`] when `declared.host_vmm_pages > 0`.
pub(crate) struct VmmTierRuntime {
    planes: Vec<VmmPlaneDescriptor>,
    vram_pages: u64,
    host_vmm_pages: u64,
    latent_bytes_per_page: u64,
    copy_stream: u64,
    config: VmmTierRuntimeConfig,
    retirements: VmmInFlightRetirementQueue,
    staging_ring: Option<ActiveDsaStagingRing>,
    metrics: Arc<VmmTierMetrics>,
    /// Monotonic resync counter bumped when a subtree's parked DualMode
    /// checkpoints were partially retired before a later descendant aborted
    /// migration (`PinnedByPeer`, zero-page, or DMA rollback), forcing the next
    /// `sync_parked_checkpoints_filtered` to re-publish the untouched slots.
    parked_resync_epoch: u64,
    cuda: Option<Rc<ember_cuda::Cuda>>,
}

impl std::fmt::Debug for VmmTierRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmmTierRuntime")
            .field("planes", &self.planes.len())
            .field("vram_pages", &self.vram_pages)
            .field("host_vmm_pages", &self.host_vmm_pages)
            .field("latent_bytes_per_page", &self.latent_bytes_per_page)
            .field("copy_stream", &self.copy_stream)
            .field("config", &self.config)
            .field("in_flight_events", &self.retirements.pending.len())
            .field(
                "staging_ring_capacity",
                &self.staging_ring.as_ref().map_or(0, |s| s.ring.capacity()),
            )
            .finish()
    }
}

impl Drop for VmmTierRuntime {
    fn drop(&mut self) {
        if crate::serve::shutdown::stop_or_world_aborted() {
            // Mirror `#2530` / `HostPinGuard::drop`: never invoke unbounded
            // blocking `cuEventSynchronize` / `cuEventDestroy` /
            // `cuStreamDestroy` during operator stop or runtime world abort.
            self.leak_for_abort();
            return;
        }
        if let Some(cuda) = self.cuda.take() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            if let Some(active) = self.staging_ring.as_mut() {
                if let Some(ev) = active.compute_done_event.take() {
                    let _ = backend.event_destroy(ev);
                }
                active.exposed_compute_stream = None;
                active.pending_copy_wait_on_compute = false;
                active.pending_invalidations.clear();
            }
            let _ = self.retirements.shutdown(&mut backend);
            let _ = cuda.stream_destroy(self.copy_stream);
        }
    }
}

/// RAII owner for a boot-time pre-created CUDA stream and timing-disabled
/// retirement event pool handed into [`VmmTierRuntime::new_cuda_with_precreated`]
/// before `map_boot_cache_planes` claims remaining VRAM down to
/// `POST_GRAPH_FREE_MARGIN`.
///
/// Destroyed automatically on [`Drop`] if two-tier VMM does not activate or
/// boot aborts early (leaked without blocking CUDA teardown on operator stop
/// or runtime world abort).
pub(crate) struct VmmCopyStream {
    cuda: Rc<ember_cuda::Cuda>,
    stream: Option<u64>,
    events: Vec<u64>,
}

impl VmmCopyStream {
    pub(crate) fn create(cuda: Rc<ember_cuda::Cuda>) -> Result<Self> {
        let stream = cuda
            .stream_create()
            .context("pre-creating async VMM tier migration stream")?;
        let mut events = Vec::with_capacity(PRECREATED_VMM_EVENTS);
        for idx in 0..PRECREATED_VMM_EVENTS {
            match cuda.event_create_disable_timing() {
                Ok(ev) => events.push(ev),
                Err(err) => {
                    for ev in events.drain(..) {
                        let _ = cuda.event_destroy(ev);
                    }
                    let _ = cuda.stream_destroy(stream);
                    return Err(err).with_context(|| {
                        format!(
                            "pre-creating async VMM retirement event {idx}/{PRECREATED_VMM_EVENTS}"
                        )
                    });
                }
            }
        }
        Ok(Self {
            cuda,
            stream: Some(stream),
            events,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn into_raw(mut self) -> u64 {
        for ev in self.events.drain(..) {
            let _ = self.cuda.event_destroy(ev);
        }
        self.stream.take().expect("VmmCopyStream already taken")
    }

    pub(crate) fn into_parts(mut self) -> (u64, Vec<u64>) {
        let stream = self.stream.take().expect("VmmCopyStream already taken");
        let events = std::mem::take(&mut self.events);
        (stream, events)
    }
}

impl Drop for VmmCopyStream {
    fn drop(&mut self) {
        if crate::serve::shutdown::stop_or_world_aborted() {
            self.stream.take();
            self.events.clear();
            return;
        }
        for ev in self.events.drain(..) {
            let _ = self.cuda.event_destroy(ev);
        }
        if let Some(stream) = self.stream.take() {
            let _ = self.cuda.stream_destroy(stream);
        }
    }
}

impl VmmTierRuntime {
    /// Construct a live CUDA-backed [`VmmTierRuntime`] for a two-tier VMM
    /// session, creating a dedicated async `copy_stream` and optionally
    /// reserving VRAM staging pages from `pool` when `config.staging_ring_pages > 0`.
    #[allow(dead_code)]
    pub(crate) fn new_cuda(
        cuda: Rc<ember_cuda::Cuda>,
        planes: Vec<VmmPlaneDescriptor>,
        vram_pages: u64,
        host_vmm_pages: u64,
        pool: Option<&PagePool>,
        config: VmmTierRuntimeConfig,
    ) -> Result<Self> {
        Self::new_cuda_with_precreated(cuda, planes, vram_pages, host_vmm_pages, None, pool, config)
    }

    /// Construct a live CUDA-backed [`VmmTierRuntime`] adopting a boot-time
    /// pre-created `precreated_stream` (avoiding post-`kv_pool_boot`
    /// `cuStreamCreate: out of memory`), or creating one lazily if `None`.
    #[allow(dead_code)]
    pub(crate) fn new_cuda_with_stream(
        cuda: Rc<ember_cuda::Cuda>,
        planes: Vec<VmmPlaneDescriptor>,
        vram_pages: u64,
        host_vmm_pages: u64,
        precreated_stream: Option<u64>,
        pool: Option<&PagePool>,
        config: VmmTierRuntimeConfig,
    ) -> Result<Self> {
        Self::new_cuda_with_precreated(
            cuda,
            planes,
            vram_pages,
            host_vmm_pages,
            precreated_stream.map(|stream| (stream, Vec::new())),
            pool,
            config,
        )
    }

    /// Construct a live CUDA-backed [`VmmTierRuntime`] adopting both the
    /// boot-time pre-created `copy_stream` and its pre-created timing-disabled
    /// retirement event pool (avoiding post-`kv_pool_boot` `cuStreamCreate` /
    /// `cuEventCreate: out of memory`).
    pub(crate) fn new_cuda_with_precreated(
        cuda: Rc<ember_cuda::Cuda>,
        planes: Vec<VmmPlaneDescriptor>,
        vram_pages: u64,
        host_vmm_pages: u64,
        precreated: Option<(u64, Vec<u64>)>,
        pool: Option<&PagePool>,
        config: VmmTierRuntimeConfig,
    ) -> Result<Self> {
        let (copy_stream, mut precreated_events) = match precreated {
            Some((stream, events)) => (stream, events),
            None => (
                cuda.stream_create()
                    .context("creating async VMM tier migration stream")?,
                Vec::new(),
            ),
        };
        match Self::new_inner(
            planes,
            vram_pages,
            host_vmm_pages,
            copy_stream,
            &mut precreated_events,
            pool,
            config,
            Some(Rc::clone(&cuda)),
        ) {
            Ok(runtime) => Ok(runtime),
            Err(err) => {
                for ev in precreated_events.drain(..) {
                    let _ = cuda.event_destroy(ev);
                }
                let _ = cuda.stream_destroy(copy_stream);
                Err(err)
            }
        }
    }

    /// Construct a CPU-testable [`VmmTierRuntime`] without a live CUDA driver.
    #[cfg(test)]
    pub(crate) fn new_mock(
        planes: Vec<VmmPlaneDescriptor>,
        vram_pages: u64,
        host_vmm_pages: u64,
        copy_stream: u64,
        pool: Option<&PagePool>,
        config: VmmTierRuntimeConfig,
    ) -> Result<Self> {
        Self::new_mock_with_events(
            planes,
            vram_pages,
            host_vmm_pages,
            copy_stream,
            Vec::new(),
            pool,
            config,
        )
    }

    /// Construct a CPU-testable [`VmmTierRuntime`] seeded with pre-created
    /// retirement event handles.
    #[cfg(test)]
    pub(crate) fn new_mock_with_events(
        planes: Vec<VmmPlaneDescriptor>,
        vram_pages: u64,
        host_vmm_pages: u64,
        copy_stream: u64,
        mut precreated_events: Vec<u64>,
        pool: Option<&PagePool>,
        config: VmmTierRuntimeConfig,
    ) -> Result<Self> {
        Self::new_inner(
            planes,
            vram_pages,
            host_vmm_pages,
            copy_stream,
            &mut precreated_events,
            pool,
            config,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        planes: Vec<VmmPlaneDescriptor>,
        vram_pages: u64,
        host_vmm_pages: u64,
        copy_stream: u64,
        precreated_events: &mut Vec<u64>,
        pool: Option<&PagePool>,
        config: VmmTierRuntimeConfig,
        cuda: Option<Rc<ember_cuda::Cuda>>,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(
            !planes.is_empty(),
            "VmmTierRuntime requires at least one VmmPlaneDescriptor"
        );
        ensure!(
            vram_pages > 0 && host_vmm_pages > 0,
            "VmmTierRuntime requires both vram_pages ({vram_pages}) and host_vmm_pages ({host_vmm_pages}) > 0"
        );
        let latent_bytes_per_page: u64 = planes
            .iter()
            .filter(|p| !p.pinned_in_vram)
            .map(|p| p.page_bytes)
            .sum();
        ensure!(
            latent_bytes_per_page > 0,
            "VmmTierRuntime requires at least one non-pinned latent plane with positive page_bytes"
        );

        let staging_ring = if config.staging_ring_pages > 0 {
            let Some(pool) = pool else {
                bail!("staging_ring_pages > 0 requires an active tiered PagePool");
            };
            let max_reservable = pool.tier_stats().vram_free.saturating_sub(1);
            let want = config.staging_ring_pages.min(max_reservable);
            if want > 0 {
                let lease = pool
                    .lease_in_tier(PageTier::Vram, want)
                    .context("reserving VRAM pages for DsaStagingRing")?;
                let ring = DsaStagingRing::new(vram_pages, lease.pages())?;
                Some(ActiveDsaStagingRing {
                    _staging_lease: lease,
                    ring,
                    compute_done_event: None,
                    exposed_compute_stream: None,
                    pending_copy_wait_on_compute: false,
                    pending_invalidations: Vec::new(),
                })
            } else {
                None
            }
        } else {
            None
        };

        let metrics = Arc::new(VmmTierMetrics::default());
        if let Some(pool) = pool {
            metrics.record_tier_stats(pool.tier_stats());
        } else {
            metrics.record_tier_stats(ember_core::PagePoolTierStats {
                vram_capacity: usize::try_from(vram_pages).unwrap_or(usize::MAX),
                vram_in_use: 0,
                vram_free: usize::try_from(vram_pages).unwrap_or(usize::MAX),
                vram_reserved: 0,
                host_vmm_capacity: usize::try_from(host_vmm_pages).unwrap_or(usize::MAX),
                host_vmm_in_use: 0,
                host_vmm_free: usize::try_from(host_vmm_pages).unwrap_or(usize::MAX),
                host_vmm_reserved: 0,
            });
        }

        let retirements = VmmInFlightRetirementQueue::with_precreated_events(
            config.max_event_pool,
            vram_pages,
            std::mem::take(precreated_events),
        );

        Ok(Self {
            planes,
            vram_pages,
            host_vmm_pages,
            latent_bytes_per_page,
            copy_stream,
            config,
            retirements,
            staging_ring,
            metrics,
            parked_resync_epoch: 0,
            cuda,
        })
    }

    #[must_use]
    pub(crate) fn config(&self) -> VmmTierRuntimeConfig {
        self.config
    }

    #[must_use]
    pub(crate) fn staging_ring_capacity(&self) -> usize {
        self.staging_ring.as_ref().map_or(0, |s| s.ring.capacity())
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn vram_pages(&self) -> u64 {
        self.vram_pages
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn host_vmm_pages(&self) -> u64 {
        self.host_vmm_pages
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn staging_ring_resident_count(&self) -> usize {
        self.staging_ring
            .as_ref()
            .map_or(0, |s| s.ring.resident_count())
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn lookup_staged_vram_page(&self, host_page_id: u64) -> Option<u64> {
        let active = self.staging_ring.as_ref()?;
        if !active.pending_invalidations.is_empty()
            && active.pending_invalidations.contains(&host_page_id)
        {
            return None;
        }
        active.ring.lookup_staging_page(host_page_id)
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn staged_hit_streak(&self, host_page_id: u64) -> u32 {
        self.staging_ring
            .as_ref()
            .map_or(0, |s| s.ring.hit_streak_of(host_page_id))
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn pending_dsa_invalidations_count(&self) -> usize {
        self.staging_ring
            .as_ref()
            .map_or(0, |s| s.pending_invalidations.len())
    }

    #[allow(dead_code)]
    pub(crate) fn invalidate_staged_host_pages(&mut self, host_page_ids: &[u64]) -> usize {
        self.staging_ring
            .as_mut()
            .map_or(0, |s| s.ring.invalidate_host_pages(host_page_ids))
    }

    /// Record a non-timing CUDA event on `compute_stream` marking completion
    /// of the active wave's attention reads from [`DsaStagingRing`] slots.
    ///
    /// Subsequent staging copies on `self.copy_stream` wait on this event via
    /// `cuStreamWaitEvent(copy_stream, compute_done_event)` before writing or
    /// evicting any staging slot, preventing `compute_stream -> copy_stream`
    /// write-after-read hazards with zero host synchronization.
    #[allow(dead_code)]
    pub(crate) fn record_dsa_compute_wave_complete<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        if self.staging_ring.is_none() {
            return Ok(None);
        }
        let existing = self
            .staging_ring
            .as_ref()
            .and_then(|s| s.compute_done_event);
        let ev = match existing {
            Some(ev) => ev,
            None => {
                let ev = self.retirements.acquire_event(backend)?;
                if let Some(active) = self.staging_ring.as_mut() {
                    active.compute_done_event = Some(ev);
                }
                ev
            }
        };
        backend.event_record(ev, compute_stream)?;
        if let Some(active) = self.staging_ring.as_mut() {
            active.exposed_compute_stream = None;
            active.pending_copy_wait_on_compute = true;
        }
        Ok(Some(ev))
    }

    /// Live CUDA convenience wrapper for [`Self::record_dsa_compute_wave_complete`].
    #[allow(dead_code)]
    pub(crate) fn record_dsa_compute_wave_complete_cuda(
        &mut self,
        compute_stream: u64,
    ) -> Result<Option<u64>> {
        let Some(cuda) = self.cuda.as_ref().map(Rc::clone) else {
            return Ok(None);
        };
        let mut backend = CudaVmmCopyBackend::new(&cuda);
        self.record_dsa_compute_wave_complete(compute_stream, &mut backend)
    }

    /// Ensure `self.copy_stream` is strictly ordered after any active or
    /// recently recorded `compute_stream` wave that read [`DsaStagingRing`]
    /// slots, preventing write-after-read overwrite hazards with zero host sync.
    fn ensure_copy_stream_fenced_after_compute<B: VmmCopyBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        let exposed_cs = self
            .staging_ring
            .as_ref()
            .and_then(|s| s.exposed_compute_stream);
        if let Some(prev_cs) = exposed_cs {
            let _ = self.record_dsa_compute_wave_complete(prev_cs, backend)?;
        }
        let pending_ev = self.staging_ring.as_ref().and_then(|s| {
            if s.pending_copy_wait_on_compute {
                s.compute_done_event
            } else {
                None
            }
        });
        if let Some(ev) = pending_ev {
            backend.stream_wait_event(self.copy_stream, ev)?;
            if let Some(active) = self.staging_ring.as_mut() {
                active.pending_copy_wait_on_compute = false;
            }
            return Ok(Some(ev));
        }
        Ok(None)
    }

    /// Poll `compute_done_event` and release deferred unreferenced staging
    /// entries once `compute_stream` has finished reading them.
    #[allow(dead_code)]
    pub(crate) fn flush_deferred_dsa_invalidations<B: VmmCopyBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<usize> {
        let Some(active) = self.staging_ring.as_mut() else {
            return Ok(0);
        };
        if active.pending_invalidations.is_empty() || active.exposed_compute_stream.is_some() {
            return Ok(0);
        }
        if let Some(ev) = active.compute_done_event {
            if !backend.event_query(ev)? {
                return Ok(0);
            }
            active.pending_copy_wait_on_compute = false;
        }
        let to_invalidate = std::mem::take(&mut active.pending_invalidations);
        Ok(active.ring.invalidate_host_pages(&to_invalidate))
    }

    /// Live CUDA convenience wrapper for [`Self::flush_deferred_dsa_invalidations`].
    #[allow(dead_code)]
    pub(crate) fn flush_deferred_dsa_invalidations_cuda(&mut self) -> Result<usize> {
        let Some(cuda) = self.cuda.as_ref().map(Rc::clone) else {
            return Ok(0);
        };
        let mut backend = CudaVmmCopyBackend::new(&cuda);
        self.flush_deferred_dsa_invalidations(&mut backend)
    }

    /// Invalidate unreferenced (`PagePool` refcount == 0) Host-VMM pages from
    /// [`DsaStagingRing`] strictly after `compute_stream` finishes reading them.
    ///
    /// If a `compute_stream` wave is still active (either no compute-complete
    /// event has been recorded yet, or `cuEventQuery` reports not-ready), the
    /// pages are hidden from future lookups immediately while keeping their
    /// GDDR7 staging slots protected from premature eviction until the compute
    /// wave finishes or `copy_stream` is fenced behind it.
    ///
    /// Returns `(invalidated_now, deferred_until_compute_done)`.
    #[allow(dead_code)]
    pub(crate) fn invalidate_staged_host_pages_after_compute<B: VmmCopyBackend>(
        &mut self,
        unreferenced_host_page_ids: &[u64],
        backend: &mut B,
    ) -> Result<(usize, usize)> {
        if unreferenced_host_page_ids.is_empty() || self.staging_ring.is_none() {
            return Ok((0, 0));
        }
        let compute_idle = {
            let active = self.staging_ring.as_mut().expect("checked above");
            if active.exposed_compute_stream.is_some() {
                false
            } else if let Some(ev) = active.compute_done_event {
                if backend.event_query(ev)? {
                    active.pending_copy_wait_on_compute = false;
                    true
                } else {
                    false
                }
            } else {
                true
            }
        };
        let active = self.staging_ring.as_mut().expect("checked above");
        if compute_idle {
            let mut freed = 0usize;
            if !active.pending_invalidations.is_empty() {
                let queued = std::mem::take(&mut active.pending_invalidations);
                freed += active.ring.invalidate_host_pages(&queued);
            }
            freed += active
                .ring
                .invalidate_host_pages(unreferenced_host_page_ids);
            Ok((freed, 0))
        } else {
            let mut deferred = 0usize;
            for &pid in unreferenced_host_page_ids {
                if active.ring.lookup_staging_page(pid).is_some()
                    && !active.pending_invalidations.contains(&pid)
                {
                    active.pending_invalidations.push(pid);
                    deferred += 1;
                }
            }
            Ok((0, deferred))
        }
    }

    /// Live CUDA convenience wrapper for
    /// [`Self::invalidate_staged_host_pages_after_compute`].
    #[allow(dead_code)]
    pub(crate) fn invalidate_staged_host_pages_after_compute_cuda(
        &mut self,
        unreferenced_host_page_ids: &[u64],
    ) -> Result<(usize, usize)> {
        let Some(cuda) = self.cuda.as_ref().map(Rc::clone) else {
            return Ok((0, 0));
        };
        let mut backend = CudaVmmCopyBackend::new(&cuda);
        self.invalidate_staged_host_pages_after_compute(unreferenced_host_page_ids, &mut backend)
    }

    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn planes(&self) -> &[VmmPlaneDescriptor] {
        &self.planes
    }

    #[must_use]
    pub(crate) fn latent_bytes_per_page(&self) -> u64 {
        self.latent_bytes_per_page
    }

    #[must_use]
    pub(crate) fn cuda_handle(&self) -> Option<Rc<ember_cuda::Cuda>> {
        self.cuda.as_ref().map(Rc::clone)
    }

    #[must_use]
    pub(crate) fn metrics(&self) -> Arc<VmmTierMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Monotonic count of committed async VMM tier migrations whose physical
    /// page IDs actually moved in `CachedPrefix::pages` (excludes
    /// settled-promotion and partial-retire `parked_resync_epoch` bumps that
    /// changed no page IDs).
    #[must_use]
    pub(crate) fn page_swap_epoch(&self) -> u64 {
        self.metrics
            .async_migrations_started
            .load(Ordering::Relaxed)
    }

    /// Monotonic epoch combining committed async migrations and partial-retire
    /// or settled-promotion resync bumps so `DualModeDigestCache::sync_vmm_tier_state`
    /// refreshes parked checkpoint advertisements immediately on the next wave.
    #[must_use]
    pub(crate) fn migration_epoch(&self) -> u64 {
        self.page_swap_epoch()
            .saturating_add(self.parked_resync_epoch)
    }

    /// Force the next DualMode parked-checkpoint sync to re-publish slots
    /// after an aborted subtree migration partially retired earlier entries or
    /// after an async Host-VMM -> VRAM promotion settled on the GPU.
    pub(crate) fn note_parked_checkpoint_resync(&mut self) {
        self.parked_resync_epoch = self.parked_resync_epoch.saturating_add(1);
    }

    /// Monotonic count of parked-checkpoint resync triggers (settled promotions
    /// or partial-retire subtree rollbacks), excluding pure cold demotions.
    #[inline]
    #[must_use]
    pub(crate) fn parked_resync_epoch(&self) -> u64 {
        self.parked_resync_epoch
    }

    /// Attach `slots` (root + idle descendants) to the latest in-flight copy
    /// event so cross-rank BAR1 P2P publication hides them until the async
    /// Host-VMM -> VRAM copy completes on the GPU.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn note_latest_event_promoted_slots(&mut self, slots: &[i64]) {
        self.retirements.attach_promoted_slots_to_latest(slots);
    }

    /// Dedicated async copy-stream handle owned by this runtime.
    #[inline]
    #[must_use]
    pub(crate) fn copy_stream(&self) -> u64 {
        self.copy_stream
    }

    /// O(1) check whether this rank has any unsettled async Host-VMM -> VRAM
    /// promotion whose GPU copy event has not yet signaled.
    #[inline]
    #[must_use]
    pub(crate) fn has_unsettled_promotions(&self) -> bool {
        self.retirements.has_unsettled_promotions()
    }

    /// O(1) count of resident slots currently covered by an unsettled async
    /// Host-VMM -> VRAM promotion.
    #[inline]
    #[must_use]
    pub(crate) fn unsettled_promoted_slot_count(&self) -> usize {
        self.retirements.unsettled_promoted_slot_count()
    }

    /// O(1) check whether any promoted slot is permanently unsettled after a
    /// prior copy-stream failure.
    #[inline]
    #[must_use]
    pub(crate) fn has_permanently_unsettled_promotions(&self) -> bool {
        self.retirements.has_permanently_unsettled_promotions()
    }

    /// O(1) check whether this rank has any unsettled async VRAM -> Host-VMM
    /// demotion whose GPU copy event has not yet signaled.
    #[inline]
    #[must_use]
    pub(crate) fn has_unsettled_demotions(&self) -> bool {
        self.retirements.has_unsettled_demotions()
    }

    /// O(1) check whether any demoted slot is permanently unsettled after a
    /// prior copy-stream failure.
    #[inline]
    #[must_use]
    pub(crate) fn has_permanently_unsettled_demotions(&self) -> bool {
        self.retirements.has_permanently_unsettled_demotions()
    }

    /// Whether any in-flight copy event holds displaced GDDR7 VRAM pages that
    /// draining would immediately return to [`PagePool`].
    #[inline]
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_in_flight_displaced_vram(&self) -> bool {
        self.retirements.has_in_flight_displaced_vram()
    }

    /// Exact number of displaced GDDR7 VRAM pages held by in-flight copy
    /// events that draining would immediately return to [`PagePool`].
    #[inline]
    #[must_use]
    pub(crate) fn in_flight_displaced_vram_pages(&self) -> usize {
        self.retirements.in_flight_displaced_vram_pages()
    }

    /// O(1) check whether `slot` has an unsettled async Host-VMM -> VRAM
    /// promotion whose GPU copy event has not yet signaled.
    #[inline]
    #[must_use]
    pub(crate) fn is_slot_promotion_unsettled(&self, slot: i64) -> bool {
        self.retirements.is_slot_promotion_unsettled(slot)
    }

    /// Snapshot of the resident cached-prefix slots whose async Host-VMM ->
    /// VRAM promotion has not yet settled on this rank's copy stream. Used to
    /// prove a dual-mode report references none of their pages before skipping
    /// the blocking peer-read fence.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn unsettled_promoted_slots(&self) -> Vec<i64> {
        self.retirements.unsettled_promoted_slots()
    }

    /// Snapshot exact GDDR7 destination page ids written by unsettled
    /// Host-VMM -> VRAM promotions, plus whether the evidence is complete.
    #[must_use]
    pub(crate) fn unsettled_promoted_page_ids(&self) -> (std::borrow::Cow<'_, [u32]>, bool) {
        self.retirements.unsettled_promoted_page_ids()
    }

    /// O(1) check whether `slot` has an unsettled async VRAM -> Host-VMM
    /// demotion whose GPU copy event has not yet signaled.
    #[inline]
    #[must_use]
    pub(crate) fn is_slot_demotion_unsettled(&self, slot: i64) -> bool {
        self.retirements.is_slot_demotion_unsettled(slot)
    }

    /// Transfer unsettled-promotion tracking when `snapshot_overflow` rekeys a
    /// physical state-pool row `old_slot` onto virtual slot `new_slot`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rekey_unsettled_promoted_slot(&mut self, old_slot: i64, new_slot: i64) {
        self.retirements
            .rekey_unsettled_promoted_slot(old_slot, new_slot);
    }

    /// Transfer both unsettled-promotion and unsettled-demotion tracking when
    /// `snapshot_overflow` rekeys a physical state-pool row `old_slot` onto
    /// virtual slot `new_slot`.
    pub(crate) fn rekey_unsettled_slot(&mut self, old_slot: i64, new_slot: i64) {
        self.retirements
            .rekey_unsettled_promoted_slot(old_slot, new_slot);
        self.retirements
            .rekey_unsettled_demoted_slot(old_slot, new_slot);
    }

    /// Leak in-flight displaced leases and detach CUDA teardown handles for
    /// operator stop / runtime world abort (`#2530` parity).
    pub(crate) fn leak_for_abort(&mut self) {
        self.retirements.leak_for_abort();
        if let Some(active) = self.staging_ring.as_mut() {
            active.compute_done_event = None;
            active.exposed_compute_stream = None;
            active.pending_copy_wait_on_compute = false;
            active.pending_invalidations.clear();
        }
        self.cuda = None;
    }

    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn retirements(&self) -> &VmmInFlightRetirementQueue {
        &self.retirements
    }

    /// Non-blocking poll of completed async migrations, returning displaced
    /// leases back to [`PagePool`] as soon as their GPU events signal and
    /// advancing `migration_epoch` whenever promoted slots fully settle.
    pub(crate) fn poll_retirements<B: VmmCopyBackend>(&mut self, backend: &mut B) -> Result<usize> {
        let (retired, settled_promoted, res) =
            self.retirements.poll_retirements_with_promotions(backend);
        if retired > 0 {
            self.metrics
                .displaced_leases_retired
                .fetch_add(retired as u64, Ordering::Relaxed);
        }
        if settled_promoted > 0 {
            self.note_parked_checkpoint_resync();
        }
        res.map(|()| retired)
    }

    /// Blocking drain of all in-flight async migrations.
    pub(crate) fn drain_all<B: VmmCopyBackend>(&mut self, backend: &mut B) -> Result<usize> {
        let (retired, settled_promoted, res) = self.retirements.drain_all_with_promotions(backend);
        if retired > 0 {
            self.metrics
                .displaced_leases_retired
                .fetch_add(retired as u64, Ordering::Relaxed);
        }
        if settled_promoted > 0 {
            self.note_parked_checkpoint_resync();
        }
        res.map(|()| retired)
    }

    /// Settle all in-flight async Host-VMM -> VRAM promotions up through the
    /// latest promoted event (using a non-blocking poll fast path and leaving
    /// any trailing demotions running asynchronously).
    pub(crate) fn drain_unsettled_promotions<B: VmmCopyBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<usize> {
        let (retired, settled_promoted, res) = self
            .retirements
            .drain_unsettled_promotions_with_promotions(backend);
        if retired > 0 {
            self.metrics
                .displaced_leases_retired
                .fetch_add(retired as u64, Ordering::Relaxed);
        }
        if settled_promoted > 0 {
            self.note_parked_checkpoint_resync();
        }
        res.map(|()| retired)
    }

    /// Order `compute_stream` behind the latest in-flight copy-stream event
    /// (skipping redundant waits when `compute_stream` is already ordered past
    /// it).
    pub(crate) fn fence_compute_stream<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        self.retirements
            .fence_compute_stream(compute_stream, backend)
    }

    /// Order `compute_stream` behind ONLY the latest unsettled `copy_stream`
    /// demotion event targeting any slot in `slots`.
    pub(crate) fn fence_compute_stream_for_demoted_slots<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        slots: &[i64],
        backend: &mut B,
    ) -> Result<Option<u64>> {
        self.retirements
            .fence_compute_stream_for_demoted_slots(compute_stream, slots, backend)
    }

    /// Order `compute_stream` behind ONLY the latest unsettled `copy_stream`
    /// promotion event targeting any slot in `slots`.
    pub(crate) fn fence_compute_stream_for_promoted_slots<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        slots: &[i64],
        backend: &mut B,
    ) -> Result<Option<u64>> {
        self.retirements
            .fence_compute_stream_for_promoted_slots(compute_stream, slots, backend)
    }

    /// Order `compute_stream` behind the latest unsettled `copy_stream`
    /// demotion event (for standalone `HostVmm` leases carrying no slot ID).
    pub(crate) fn fence_compute_stream_for_demotions<B: VmmCopyBackend>(
        &mut self,
        compute_stream: u64,
        backend: &mut B,
    ) -> Result<Option<u64>> {
        self.retirements
            .fence_compute_stream_for_demotions(compute_stream, backend)
    }

    /// Migrate the selected logical `positions` of `lease` asynchronously on
    /// `self.copy_stream`, keeping the displaced source lease alive in
    /// [`VmmInFlightRetirementQueue`] until its recorded GPU event completes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn migrate_lease_async<B: VmmCopyBackend>(
        &mut self,
        pool: &PagePool,
        lease: &mut PageLease,
        positions: &[usize],
        target_tier: PageTier,
        backend: &mut B,
    ) -> Result<(VmmMigrationReceipt, Option<u64>)> {
        let _ = self.poll_retirements(backend)?;
        if positions.is_empty() {
            return Ok((
                VmmMigrationReceipt {
                    target_tier,
                    pages_migrated: 0,
                    coalesced_runs: 0,
                    copy_ops_issued: 0,
                    dirty_dst_pages_cleared: 0,
                    pcie_bytes: 0,
                    gddr7_d2d_bytes: 0,
                },
                None,
            ));
        }

        // Capture old Host-VMM page IDs before promotion only when a staging
        // ring is active so promotions without a staging ring avoid allocation.
        let promoted_host_ids: Vec<u64> =
            if target_tier == PageTier::Vram && self.staging_ring.is_some() {
                positions
                    .iter()
                    .filter_map(|&pos| lease.pages().get(pos).copied())
                    .filter(|&pid| pid >= self.vram_pages)
                    .collect()
            } else {
                Vec::new()
            };

        let event = self.retirements.acquire_event(backend)?;
        match execute_vmm_lease_migration(
            pool,
            lease,
            positions,
            target_tier,
            &self.planes,
            self.copy_stream,
            VmmCopySync::RecordEvent(event),
            backend,
        ) {
            Ok(VmmMigrationOutcome::InFlight {
                receipt,
                event,
                displaced,
            }) => {
                self.retirements.push_in_flight(event, Some(displaced));
                self.metrics.record_migration(receipt);
                if let Some(active) = self.staging_ring.as_mut() {
                    for host_pid in promoted_host_ids {
                        active.ring.invalidate_host_page(host_pid);
                    }
                }
                Ok((receipt, Some(event)))
            }
            Ok(VmmMigrationOutcome::Completed { receipt }) => {
                self.retirements.return_unused_event(event, backend);
                Ok((receipt, None))
            }
            Ok(VmmMigrationOutcome::Queued { .. }) => {
                unreachable!("RecordEvent sync never produces Queued outcome")
            }
            Err(err) => {
                self.retirements.return_unused_event(event, backend);
                self.metrics
                    .migration_failures
                    .fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Queue one entry's async migration onto `self.copy_stream` WITHOUT
    /// recording a per-entry CUDA event; callers collect the returned displaced
    /// [`PageLease`]s across the wave and fence all of them with ONE coalesced
    /// event via [`Self::commit_wave_event`].
    pub(crate) fn migrate_lease_wave_queued<B: VmmCopyBackend>(
        &mut self,
        pool: &PagePool,
        lease: &mut PageLease,
        positions: &[usize],
        target_tier: PageTier,
        backend: &mut B,
    ) -> Result<(VmmMigrationReceipt, Option<PageLease>)> {
        if positions.is_empty() {
            return Ok((
                VmmMigrationReceipt {
                    target_tier,
                    pages_migrated: 0,
                    coalesced_runs: 0,
                    copy_ops_issued: 0,
                    dirty_dst_pages_cleared: 0,
                    pcie_bytes: 0,
                    gddr7_d2d_bytes: 0,
                },
                None,
            ));
        }

        let promoted_host_ids: Vec<u64> =
            if target_tier == PageTier::Vram && self.staging_ring.is_some() {
                positions
                    .iter()
                    .filter_map(|&pos| lease.pages().get(pos).copied())
                    .filter(|&pid| pid >= self.vram_pages)
                    .collect()
            } else {
                Vec::new()
            };

        match execute_vmm_lease_migration(
            pool,
            lease,
            positions,
            target_tier,
            &self.planes,
            self.copy_stream,
            VmmCopySync::DeferredWave,
            backend,
        ) {
            Ok(VmmMigrationOutcome::Queued { receipt, displaced }) => {
                self.metrics.record_migration(receipt);
                if let Some(active) = self.staging_ring.as_mut() {
                    for host_pid in promoted_host_ids {
                        active.ring.invalidate_host_page(host_pid);
                    }
                }
                Ok((receipt, Some(displaced)))
            }
            Ok(VmmMigrationOutcome::Completed { receipt }) => Ok((receipt, None)),
            Ok(VmmMigrationOutcome::InFlight { .. }) => {
                unreachable!("DeferredWave sync never produces InFlight outcome")
            }
            Err(err) => {
                self.metrics
                    .migration_failures
                    .fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Record ONE coalesced non-timing CUDA event on `self.copy_stream`
    /// covering every displaced lease, promoted slot, and demoted slot queued
    /// during a maintenance wave.
    ///
    /// Fail-closed fallback: if acquiring or recording the event fails, drains
    /// `self.copy_stream` synchronously (`stream_sync`) and retires `displaced`
    /// safely; if `stream_sync` ALSO fails, withholds (forgets) every displaced
    /// lease and permanently marks `promoted_slots` and `demoted_slots`
    /// unsettled.
    pub(crate) fn commit_wave_event<B: VmmCopyBackend>(
        &mut self,
        displaced: Vec<PageLease>,
        promoted_slots: Vec<i64>,
        promoted_pages: Option<Vec<u32>>,
        demoted_slots: Vec<i64>,
        backend: &mut B,
    ) -> Result<VmmWaveCommitOutcome> {
        if displaced.is_empty() && promoted_slots.is_empty() && demoted_slots.is_empty() {
            return Ok(VmmWaveCommitOutcome::Empty);
        }
        let event_res = self.retirements.acquire_event(backend).and_then(|event| {
            match backend.event_record(event, self.copy_stream) {
                Ok(()) => Ok(event),
                Err(err) => {
                    self.retirements.return_unused_event(event, backend);
                    Err(err)
                }
            }
        });
        match event_res {
            Ok(event) => {
                self.retirements.push_in_flight_wave(
                    event,
                    displaced,
                    promoted_slots,
                    promoted_pages,
                    demoted_slots,
                );
                Ok(VmmWaveCommitOutcome::Recorded(event))
            }
            Err(event_err) => {
                if let Err(sync_err) = backend.stream_sync(self.copy_stream) {
                    for lease in displaced {
                        std::mem::forget(lease);
                    }
                    self.retirements
                        .mark_slots_permanently_unsettled(&promoted_slots);
                    self.retirements
                        .mark_demoted_slots_permanently_unsettled(&demoted_slots);
                    return Err(event_err.context(format!(
                        "VMM wave-end event commit failed and stream_sync fallback failed ({sync_err}); displaced leases withheld"
                    )));
                }
                let retired = displaced.len();
                drop(displaced);
                if retired > 0 {
                    self.metrics
                        .displaced_leases_retired
                        .fetch_add(retired as u64, Ordering::Relaxed);
                }
                Ok(VmmWaveCommitOutcome::SyncedFallback { retired })
            }
        }
    }

    /// Run one closed-loop bounded watermark rebalance step over `candidates`
    /// and their corresponding mutable `leases` `(id, &mut PageLease)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn step_rebalance_leases<B: VmmCopyBackend>(
        &mut self,
        pool: &PagePool,
        candidates: &[RebalanceCandidate],
        leases: &mut [(u64, &mut PageLease)],
        backend: &mut B,
    ) -> Result<VmmRebalanceStepReport> {
        let retired_before = self.poll_retirements(backend)?;
        let tier_stats = pool.tier_stats();
        let decision = plan_vmm_tier_rebalance(
            tier_stats,
            self.latent_bytes_per_page,
            candidates,
            self.config.policy,
            || self.in_flight_displaced_vram_pages(),
        );
        let mut report = VmmRebalanceStepReport {
            retired_leases_before_step: retired_before,
            ..VmmRebalanceStepReport::default()
        };
        if decision.actions.is_empty() {
            return Ok(report);
        }

        let vram_boundary = tier_stats.vram_capacity as u64;
        let total_capacity = tier_stats
            .vram_capacity
            .saturating_add(tier_stats.host_vmm_capacity) as u64;
        let lease_index: Option<SeededU64Map<usize>> =
            if decision.actions.len() > 1 && leases.len() > 16 {
                let mut map = SeededU64Map::with_capacity_and_hasher(
                    leases.len(),
                    SeededU64BuildHasher::default(),
                );
                for (idx, (id, _)) in leases.iter().enumerate() {
                    map.entry(*id).or_insert(idx);
                }
                Some(map)
            } else {
                None
            };
        let mut positions: Vec<usize> = Vec::new();
        let mut wave_displaced: Vec<PageLease> = Vec::with_capacity(decision.actions.len());
        let mut loop_err: Option<anyhow::Error> = None;

        for action in decision.actions {
            let lease_idx = if let Some(ref index) = lease_index {
                let Some(&idx) = index.get(&action.id) else {
                    continue;
                };
                idx
            } else {
                let Some(idx) = leases.iter().position(|(id, _)| *id == action.id) else {
                    continue;
                };
                idx
            };
            let lease = &mut *leases[lease_idx].1;
            // Select up to `action.pages` logical positions currently residing
            // in the opposite tier, keeping ascending logical order to preserve
            // Buddy contiguous runs.
            positions.clear();
            for (pos, &pid) in lease.pages().iter().enumerate() {
                if page_tier_from_bounds(pid, vram_boundary, total_capacity)
                    .is_some_and(|tier| tier != action.target_tier)
                {
                    positions.push(pos);
                    if positions.len() == action.pages {
                        break;
                    }
                }
            }
            if positions.is_empty() {
                continue;
            }
            match self.migrate_lease_wave_queued(
                pool,
                lease,
                &positions,
                action.target_tier,
                backend,
            ) {
                Ok((receipt, displaced)) => {
                    if let Some(d) = displaced {
                        wave_displaced.push(d);
                    }
                    report.migrations_issued += 1;
                    match receipt.target_tier {
                        PageTier::HostVmm => report.pages_demoted += receipt.pages_migrated,
                        PageTier::Vram => report.pages_promoted += receipt.pages_migrated,
                    }
                    report.pcie_bytes = report.pcie_bytes.saturating_add(receipt.pcie_bytes);
                    report.gddr7_d2d_bytes = report
                        .gddr7_d2d_bytes
                        .saturating_add(receipt.gddr7_d2d_bytes);
                }
                Err(err) => {
                    loop_err = Some(err);
                    break;
                }
            }
        }
        let commit_res =
            self.commit_wave_event(wave_displaced, Vec::new(), None, Vec::new(), backend);
        if let Some(err) = loop_err {
            return Err(err);
        }
        if let VmmWaveCommitOutcome::Recorded(ev) = commit_res? {
            report.last_event = Some(ev);
        }
        Ok(report)
    }

    /// Execute one transactional 1-layer-ahead DSA sparse prefetch round on
    /// `self.copy_stream`, enforcing BOTH stream ordering hazards with zero
    /// host sync:
    /// 1. Reverse (`compute_stream -> copy_stream`): before `copy_stream`
    ///    writes or evicts any GDDR7 staging-ring slot, fences `copy_stream`
    ///    behind the previous wave's `compute_stream` completion event.
    /// 2. Forward (`copy_stream -> compute_stream`): commits ring residency
    ///    ONLY on DMA success and orders `compute_stream` behind the copy
    ///    completion event via `cuStreamWaitEvent`.
    #[allow(dead_code)]
    pub(crate) fn prefetch_dsa_sparse_async<B: VmmCopyBackend>(
        &mut self,
        selected_page_ids: &[u64],
        sequence_host_vmm_pages: usize,
        step_id: u64,
        compute_stream: Option<u64>,
        backend: &mut B,
    ) -> Result<Option<DsaSparsePrefetchPlan>> {
        let _ = self.poll_retirements(backend)?;
        if self.staging_ring.is_none() {
            return Ok(None);
        }

        // Flush deferred invalidations from prior finished lanes strictly after
        // ensuring Wave t's compute_stream has finished (or copy_stream is
        // fenced behind it via cuStreamWaitEvent).
        if self
            .staging_ring
            .as_ref()
            .is_some_and(|s| !s.pending_invalidations.is_empty())
        {
            let _ = self.flush_deferred_dsa_invalidations(backend)?;
            if self
                .staging_ring
                .as_ref()
                .is_some_and(|s| !s.pending_invalidations.is_empty())
            {
                let _ = self.ensure_copy_stream_fenced_after_compute(backend)?;
                if let Some(active) = self.staging_ring.as_mut() {
                    let to_invalidate = std::mem::take(&mut active.pending_invalidations);
                    active.ring.invalidate_host_pages(&to_invalidate);
                }
            }
        }

        let plan = {
            let active = self.staging_ring.as_ref().expect("checked above");
            active.ring.plan_sparse_prefetch(
                selected_page_ids,
                sequence_host_vmm_pages,
                &self.planes,
                step_id,
                self.config.prefetch,
            )?
        };
        if plan.latent_copy_ops.is_empty() {
            if let Some(active) = self.staging_ring.as_mut() {
                active.ring.commit_sparse_prefetch(&plan);
            }
            if let Some(cs) = compute_stream.filter(|_| plan.staging_ring_hits > 0) {
                let switching_stream = self
                    .staging_ring
                    .as_ref()
                    .and_then(|s| s.exposed_compute_stream)
                    .is_some_and(|prev| prev != cs);
                if switching_stream {
                    let _ = self.ensure_copy_stream_fenced_after_compute(backend)?;
                }
                if let Some(active) = self.staging_ring.as_mut() {
                    active.exposed_compute_stream = Some(cs);
                }
            }
            self.metrics.record_prefetch(&plan);
            return Ok(Some(plan));
        }

        // Reverse hazard barrier (`compute_stream -> copy_stream`) before
        // overwriting/evicting any GDDR7 staging-ring slot.
        let _ = self.ensure_copy_stream_fenced_after_compute(backend)?;

        let event = self.retirements.acquire_event(backend)?;
        match DsaStagingRing::execute_sparse_prefetch(
            &plan,
            self.copy_stream,
            VmmCopySync::RecordEvent(event),
            backend,
        ) {
            Ok(()) => {
                if let Some(active) = self.staging_ring.as_mut() {
                    active.ring.commit_sparse_prefetch(&plan);
                    if compute_stream.is_some() {
                        active.exposed_compute_stream = compute_stream;
                    }
                }
                self.retirements.push_in_flight(event, None);
                self.metrics.record_prefetch(&plan);
                if let Some(cs) = compute_stream {
                    backend.stream_wait_event(cs, event)?;
                }
                Ok(Some(plan))
            }
            Err(err) => {
                if let Some(active) = self.staging_ring.as_mut() {
                    active.ring.rollback_failed_prefetch(&plan);
                }
                self.retirements.return_unused_event(event, backend);
                self.metrics
                    .dsa_prefetch_failures
                    .fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Live CUDA convenience wrapper for [`Self::prefetch_dsa_sparse_async`].
    #[allow(dead_code)]
    pub(crate) fn prefetch_dsa_sparse_cuda(
        &mut self,
        selected_page_ids: &[u64],
        sequence_host_vmm_pages: usize,
        step_id: u64,
        compute_stream: Option<u64>,
    ) -> Result<Option<DsaSparsePrefetchPlan>> {
        let Some(cuda) = self.cuda.as_ref().map(Rc::clone) else {
            return Ok(None);
        };
        let mut backend = CudaVmmCopyBackend::new(&cuda);
        self.prefetch_dsa_sparse_async(
            selected_page_ids,
            sequence_host_vmm_pages,
            step_id,
            compute_stream,
            &mut backend,
        )
    }

    /// Live CUDA convenience wrapper for [`Self::poll_retirements`].
    #[allow(dead_code)]
    pub(crate) fn poll_retirements_cuda(&mut self) -> Result<usize> {
        let Some(cuda) = self.cuda.as_ref().map(Rc::clone) else {
            return Ok(0);
        };
        let mut backend = CudaVmmCopyBackend::new(&cuda);
        self.poll_retirements(&mut backend)
    }

    /// Live CUDA convenience wrapper for [`Self::drain_all`].
    #[allow(dead_code)]
    pub(crate) fn drain_all_cuda(&mut self) -> Result<usize> {
        let Some(cuda) = self.cuda.as_ref().map(Rc::clone) else {
            return Ok(0);
        };
        let mut backend = CudaVmmCopyBackend::new(&cuda);
        self.drain_all(&mut backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::vmm_migrate::tests::{dsv41_mock_planes, MockVmmBackend};
    use ember_core::{KvHygiene, PageAllocPolicy};

    #[test]
    fn runtime_config_defaults_and_validation() {
        let defaults = VmmTierRuntimeConfig::default();
        defaults.validate().unwrap();
        assert_eq!(defaults.policy.demote_high_water_bps, 9_000);
        assert_eq!(defaults.policy.demote_urgent_water_bps, 9_750);
        assert_eq!(defaults.policy.demote_low_water_bps, 8_200);
        assert_eq!(defaults.policy.promote_min_vram_free_bps, 3_000);
        assert_eq!(defaults.staging_ring_pages, 0);

        // Inverted watermarks rejected fail-closed.
        let mut bad = defaults;
        bad.policy.demote_high_water_bps = 6_000;
        bad.policy.demote_low_water_bps = 6_000;
        assert!(bad.validate().is_err());

        // Out-of-range promotion floor rejected fail-closed.
        let mut bad_floor = defaults;
        bad_floor.policy.promote_min_vram_free_bps = 10_001;
        assert!(bad_floor.validate().is_err());

        // Oversized staging ring rejected fail-closed.
        let mut bad_ring = defaults;
        bad_ring.staging_ring_pages = MAX_STAGING_RING_PAGES + 1;
        assert!(bad_ring.validate().is_err());
    }

    #[test]
    fn event_fenced_retirement_holds_displaced_pages_until_gpu_signals_and_recycles_events() {
        let planes = dsv41_mock_planes(64);
        let mut backend = MockVmmBackend::new(&planes);
        backend.auto_ready_events = false;
        let pool = PagePool::with_tiers(24, 40, KvHygiene::ReuseAsync, PageAllocPolicy::Buddy);

        let mut rt = VmmTierRuntime::new_mock(
            planes.clone(),
            24,
            40,
            11,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();
        assert_eq!(rt.planes().len(), planes.len());

        let mut lease = pool.lease(8).unwrap();
        let (receipt, ev1) = rt
            .migrate_lease_async(
                &pool,
                &mut lease,
                &[0, 1, 2, 3],
                PageTier::HostVmm,
                &mut backend,
            )
            .unwrap();
        let ev1 = ev1.expect("async migration records completion event");
        assert_eq!(receipt.pages_migrated, 4);
        assert_eq!(rt.retirements().in_flight_events(), 1);
        assert_eq!(rt.retirements().held_displaced_pages(), 4);
        // Old 4 VRAM pages MUST stay held while event 1 is not ready!
        assert_eq!(pool.tier_stats().vram_in_use, 8);
        assert_eq!(pool.tier_stats().host_vmm_in_use, 4);
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 0);
        assert_eq!(pool.tier_stats().vram_in_use, 8);

        // Compute stream fences behind `ev1` without blocking the host.
        assert_eq!(rt.fence_compute_stream(2, &mut backend).unwrap(), Some(ev1));
        assert_eq!(backend.waited_events, vec![(2, ev1)]);

        // Mark `ev1` complete on GPU -> poll immediately returns the 4 VRAM
        // pages to `PagePool` and recycles `ev1` into the event pool.
        backend.ready_events.insert(ev1);
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 1);
        assert_eq!(rt.retirements().in_flight_events(), 0);
        assert_eq!(rt.retirements().pooled_events(), 1);
        assert_eq!(pool.tier_stats().vram_in_use, 4);
        assert_eq!(pool.tier_stats().vram_free, 20);

        // Next migration reuses recycled event handle `ev1` (0 new event creates!).
        let (_, ev2) = rt
            .migrate_lease_async(
                &pool,
                &mut lease,
                &[4, 5, 6, 7],
                PageTier::HostVmm,
                &mut backend,
            )
            .unwrap();
        assert_eq!(ev2, Some(ev1));
        assert_eq!(rt.retirements().in_flight_events(), 1);

        // Blocking `drain_all` syncs `ev1`, releases displaced pages, and updates metrics.
        assert_eq!(rt.drain_all(&mut backend).unwrap(), 1);
        assert_eq!(backend.synced_events, vec![ev1]);
        assert_eq!(pool.tier_stats().vram_free, 24);
        assert_eq!(rt.metrics().snapshot().displaced_leases_retired, 2);

        // Clean shutdown destroys every pooled event handle cleanly.
        assert_eq!(rt.retirements.shutdown(&mut backend).unwrap(), 0);
        assert_eq!(backend.destroyed_events, vec![ev1]);
    }

    #[test]
    fn in_flight_displaced_vram_pages_are_accounted_incrementally_across_events() {
        let planes = dsv41_mock_planes(64);
        let mut backend = MockVmmBackend::new(&planes);
        backend.auto_ready_events = false;
        let pool = PagePool::with_tiers(24, 40, KvHygiene::ReuseAsync, PageAllocPolicy::Buddy);
        let mut rt = VmmTierRuntime::new_mock(
            planes.clone(),
            24,
            40,
            13,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();
        assert_eq!(rt.in_flight_displaced_vram_pages(), 0);
        assert!(!rt.has_in_flight_displaced_vram());

        // 3 VRAM pages demoted -> exactly 3 displaced VRAM pages in flight.
        let mut lease = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
        rt.migrate_lease_async(
            &pool,
            &mut lease,
            &[0, 1, 2],
            PageTier::HostVmm,
            &mut backend,
        )
        .unwrap();
        assert_eq!(rt.in_flight_displaced_vram_pages(), 3);
        assert!(rt.has_in_flight_displaced_vram());

        // A second event promoting 2 Host-VMM pages displaces only Host-VMM
        // pages, so the incremental VRAM count stays 3 until event 1 retires.
        let mut host_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        rt.migrate_lease_async(
            &pool,
            &mut host_lease,
            &[0, 1],
            PageTier::Vram,
            &mut backend,
        )
        .unwrap();
        assert_eq!(rt.retirements().in_flight_events(), 2);
        assert_eq!(rt.in_flight_displaced_vram_pages(), 3);
        assert_eq!(rt.retirements().held_displaced_pages(), 5);
        assert!(rt.has_in_flight_displaced_vram());
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 0);
        assert_eq!(rt.in_flight_displaced_vram_pages(), 3);

        // Draining both events subtracts each event's recorded displaced count.
        assert_eq!(rt.drain_all(&mut backend).unwrap(), 2);
        assert_eq!(rt.in_flight_displaced_vram_pages(), 0);
        assert!(!rt.has_in_flight_displaced_vram());

        // Wave-queued migration records its displaced VRAM count on commit.
        let mut wave_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let (_, displaced) = rt
            .migrate_lease_wave_queued(
                &pool,
                &mut wave_lease,
                &[0],
                PageTier::HostVmm,
                &mut backend,
            )
            .unwrap();
        let displaced = displaced.expect("wave migration displaces one lease");
        assert!(
            matches!(
                rt.commit_wave_event(vec![displaced], Vec::new(), None, Vec::new(), &mut backend)
                    .unwrap(),
                VmmWaveCommitOutcome::Recorded(_)
            ),
            "wave event must record even when auto-ready is disabled"
        );
        assert_eq!(rt.in_flight_displaced_vram_pages(), 1);
        assert!(rt.has_in_flight_displaced_vram());
        assert_eq!(rt.drain_all(&mut backend).unwrap(), 1);
        assert_eq!(rt.in_flight_displaced_vram_pages(), 0);
        assert_eq!(rt.retirements().held_displaced_pages(), 0);
    }

    #[test]
    fn failed_event_sync_revokes_only_the_withheld_events_vram_credit() {
        let planes = dsv41_mock_planes(40);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = FaultInjectingVmmBackend {
            inner,
            fail_event_create: false,
            fail_event_sync: true,
            event_create_calls: 0,
        };
        let pool = PagePool::with_tiers(16, 24, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut rt = VmmTierRuntime::new_mock(
            planes.clone(),
            16,
            24,
            17,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();

        let mut first_lease = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
        rt.migrate_lease_async(
            &pool,
            &mut first_lease,
            &[0, 1, 2],
            PageTier::HostVmm,
            &mut backend,
        )
        .unwrap();
        let mut second_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        rt.migrate_lease_async(
            &pool,
            &mut second_lease,
            &[0, 1],
            PageTier::HostVmm,
            &mut backend,
        )
        .unwrap();
        assert_eq!(rt.in_flight_displaced_vram_pages(), 5);
        let vram_used_before_failure = pool.tier_stats().vram_in_use;
        assert_eq!(vram_used_before_failure, 5);

        // The first event's sync fails: its displaced lease is withheld forever
        // (fail-closed), while the second event remains pending and keeps its
        // 2-page VRAM credit.
        assert!(rt.drain_all(&mut backend).is_err());
        assert_eq!(rt.retirements().in_flight_events(), 1);
        assert_eq!(rt.in_flight_displaced_vram_pages(), 2);
        assert_eq!(rt.retirements().held_displaced_pages(), 2);
        assert!(rt.has_in_flight_displaced_vram());
        assert_eq!(pool.tier_stats().vram_in_use, vram_used_before_failure);

        // Retiring the second event clears the remaining credit; the forgotten
        // 3 pages stay unavailable in the pool.
        backend.fail_event_sync = false;
        assert_eq!(rt.drain_all(&mut backend).unwrap(), 1);
        assert_eq!(rt.in_flight_displaced_vram_pages(), 0);
        assert!(!rt.has_in_flight_displaced_vram());
        assert_eq!(rt.retirements().held_displaced_pages(), 0);
        assert_eq!(pool.tier_stats().vram_in_use, 3);
    }

    #[test]
    fn repeated_rebalance_credits_pending_returns_before_the_wave_cap() {
        let planes = dsv41_mock_planes(64);
        let mut backend = MockVmmBackend::new(&planes);
        backend.auto_ready_events = false;
        let pool = PagePool::with_tiers(32, 32, KvHygiene::Off, PageAllocPolicy::FirstFit);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 8_000;
        cfg.policy.demote_low_water_bps = 5_000;
        cfg.policy.max_demote_bytes_per_step = 5 * 90_624;
        let mut rt = VmmTierRuntime::new_mock(planes, 32, 32, 9, Some(&pool), cfg).unwrap();
        let mut cold = pool.lease_in_tier(PageTier::Vram, 28).unwrap();

        // Until retirement the pool still reports 28 used. Twelve pages
        // total, not five on every poll, suffice to reach 16/32.
        for expected in [5, 5, 2, 0] {
            let (vram_pages, host_vmm_pages) = cold.tier_counts();
            let candidate = RebalanceCandidate {
                id: 1,
                active_readers: 0,
                is_live_decode: false,
                hit_count: 0,
                last_access_step: 1,
                vram_pages,
                host_vmm_pages,
            };
            let step = rt
                .step_rebalance_leases(&pool, &[candidate], &mut [(1, &mut cold)], &mut backend)
                .unwrap();
            assert_eq!(step.pages_demoted, expected);
            assert_eq!(step.last_event.is_some(), expected != 0);
            assert_eq!(pool.tier_stats().vram_in_use, 28);
        }
        assert_eq!(rt.drain_all(&mut backend).unwrap(), 3);
        assert_eq!(pool.tier_stats().vram_in_use, 16);
        assert_eq!(cold.tier_counts(), (16, 12));
    }

    #[test]
    fn closed_loop_rebalance_demotes_cold_then_promotes_hot_preserving_bit_exact_kv() {
        let planes = dsv41_mock_planes(128);
        let mut backend = MockVmmBackend::new(&planes);
        // 32 VRAM + 96 Host-VMM pages.
        let pool = PagePool::with_tiers(32, 96, KvHygiene::ReuseAsync, PageAllocPolicy::Buddy);

        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 8_000;
        cfg.policy.demote_low_water_bps = 5_000;
        cfg.policy.promote_min_vram_free_bps = 2_500;
        let mut rt = VmmTierRuntime::new_mock(planes.clone(), 32, 96, 5, Some(&pool), cfg).unwrap();

        // Fill 28/32 VRAM pages (87.5% > 80% high-water):
        // - lease 1 (cold prefix): 16 VRAM pages
        // - lease 2 (live decode): 12 VRAM pages + 6 Host-VMM pages
        let mut cold_lease = pool.lease_in_tier(PageTier::Vram, 16).unwrap();
        let mut live_lease = pool.lease_in_tier(PageTier::Vram, 12).unwrap();
        let mut extra_host = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
        extra_host.mark_cleared();
        // Append extra host pages to a second live decode lease for clean promotion test.
        let mut live_host_lease = extra_host;

        // Stamp bit-exact patterns on both leases across all 8 DSV4.1 planes.
        let mut cold_expected = Vec::new();
        let mut live_expected = Vec::new();
        for (p_idx, plane) in planes.iter().enumerate() {
            let mut ce = Vec::new();
            for (i, &pg) in cold_lease.pages().iter().enumerate() {
                backend.write_page_pattern(p_idx, pg, plane.page_bytes, (p_idx * 7 + i + 3) as u8);
                ce.push(
                    backend
                        .page_bytes_slice(p_idx, pg, plane.page_bytes)
                        .to_vec(),
                );
            }
            cold_expected.push(ce);

            let mut le = Vec::new();
            for (i, &pg) in live_host_lease.pages().iter().enumerate() {
                backend.write_page_pattern(
                    p_idx,
                    pg,
                    plane.page_bytes,
                    (p_idx * 13 + i + 91) as u8,
                );
                le.push(
                    backend
                        .page_bytes_slice(p_idx, pg, plane.page_bytes)
                        .to_vec(),
                );
            }
            live_expected.push(le);
        }

        let candidates = vec![
            RebalanceCandidate {
                id: 1,
                active_readers: 0,
                is_live_decode: false,
                hit_count: 1,
                last_access_step: 5,
                vram_pages: 16,
                host_vmm_pages: 0,
            },
            RebalanceCandidate {
                id: 2,
                active_readers: 1,
                is_live_decode: true,
                hit_count: 8,
                last_access_step: 100,
                vram_pages: 12,
                host_vmm_pages: 0,
            },
            RebalanceCandidate {
                id: 3,
                active_readers: 1,
                is_live_decode: true,
                hit_count: 12,
                last_access_step: 101,
                vram_pages: 0,
                host_vmm_pages: 6,
            },
        ];

        // Step 1: High VRAM pressure (87.5%) demotes 12 pages from cold_lease
        // down toward 50% low-water (`16/32`), never touching live_lease.
        let r1 = {
            let mut lease_refs: [(u64, &mut PageLease); 3] = [
                (1, &mut cold_lease),
                (2, &mut live_lease),
                (3, &mut live_host_lease),
            ];
            rt.step_rebalance_leases(&pool, &candidates, &mut lease_refs, &mut backend)
                .unwrap()
        };
        assert_eq!(r1.migrations_issued, 1);
        assert_eq!(r1.pages_demoted, 12);
        assert_eq!(r1.pages_promoted, 0);
        assert_eq!(cold_lease.tier_counts(), (4, 12));
        assert_eq!(live_lease.tier_counts(), (12, 0));

        // Step 2: Poll retires the 12 displaced VRAM pages (VRAM now 16/32 = 50%
        // free >= 25% promotion floor!) -> promotes all 6 Host-VMM pages of live
        // decode candidate 3 into VRAM!
        let candidates_step2 = vec![
            RebalanceCandidate {
                vram_pages: 4,
                host_vmm_pages: 12,
                ..candidates[0]
            },
            candidates[1],
            candidates[2],
        ];
        let r2 = {
            let mut lease_refs: [(u64, &mut PageLease); 3] = [
                (1, &mut cold_lease),
                (2, &mut live_lease),
                (3, &mut live_host_lease),
            ];
            rt.step_rebalance_leases(&pool, &candidates_step2, &mut lease_refs, &mut backend)
                .unwrap()
        };
        assert_eq!(r2.retired_leases_before_step, 1);
        assert_eq!(r2.migrations_issued, 1);
        assert_eq!(r2.pages_promoted, 6);
        assert_eq!(live_host_lease.tier_counts(), (6, 0));

        // Verify bit-exact KV bytes across ALL 8 planes after both demote + promote!
        for (p_idx, plane) in planes.iter().enumerate() {
            for (i, &pg) in cold_lease.pages().iter().enumerate() {
                assert_eq!(
                    backend.page_bytes_slice(p_idx, pg, plane.page_bytes),
                    cold_expected[p_idx][i].as_slice()
                );
            }
            for (i, &pg) in live_host_lease.pages().iter().enumerate() {
                assert_eq!(
                    backend.page_bytes_slice(p_idx, pg, plane.page_bytes),
                    live_expected[p_idx][i].as_slice()
                );
            }
        }

        let snap = rt.metrics().snapshot();
        assert_eq!(snap.demoted_pages, 12);
        assert_eq!(snap.promoted_pages, 6);
        assert_eq!(snap.demoted_pcie_bytes, 12 * 90_624);
        assert_eq!(snap.promoted_pcie_bytes, 6 * 90_624);
        assert_eq!(snap.gddr7_d2d_bytes, 18 * 23_296);
    }

    #[test]
    fn sparse_prefetch_runtime_fences_compute_stream_handles_fault_and_invalidates_on_promote() {
        let planes = dsv41_mock_planes(128);
        let mut backend = MockVmmBackend::new(&planes);
        let pool = PagePool::with_tiers(32, 96, KvHygiene::Off, PageAllocPolicy::FirstFit);

        let cfg = VmmTierRuntimeConfig {
            staging_ring_pages: 4,
            ..VmmTierRuntimeConfig::default()
        };
        let mut rt = VmmTierRuntime::new_mock(planes.clone(), 32, 96, 9, Some(&pool), cfg).unwrap();
        assert_eq!(rt.staging_ring_capacity(), 4);
        // 4 VRAM staging pages reserved exclusively from `PagePool`.
        assert_eq!(pool.tier_stats().vram_in_use, 4);

        let mut host_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let h0 = host_lease.pages()[0];
        let h1 = host_lease.pages()[1];
        for (p_idx, plane) in planes.iter().enumerate() {
            backend.write_page_pattern(p_idx, h0, plane.page_bytes, 55);
            backend.write_page_pattern(p_idx, h1, plane.page_bytes, 77);
        }

        // Fault on first attempt: must roll back and record failure without poisoning ring.
        backend.fail_after_copies = Some(1);
        assert!(rt
            .prefetch_dsa_sparse_async(&[h0], 64, 1, Some(3), &mut backend)
            .is_err());
        assert_eq!(rt.metrics().snapshot().dsa_prefetch_failures, 1);

        // Clear fault and retry: stages `h0` bit-exact and fences compute stream 3.
        backend.fail_after_copies = None;
        let pf1 = rt
            .prefetch_dsa_sparse_async(&[h0], 64, 2, Some(3), &mut backend)
            .unwrap()
            .expect("staging ring active");
        assert_eq!(pf1.staged_pages, 1);
        assert_eq!(pf1.staging_ring_hits, 0);
        assert_eq!(backend.waited_events.len(), 1);
        assert_eq!(backend.waited_events[0].0, 3);

        // Next step hits the staging ring with 0 B PCIe!
        let pf2 = rt
            .prefetch_dsa_sparse_async(&[h0], 64, 3, Some(3), &mut backend)
            .unwrap()
            .unwrap();
        assert_eq!(pf2.staging_ring_hits, 1);
        assert_eq!(pf2.pcie_prefetch_bytes, 0);

        // Promoting `h0` permanently to VRAM invalidates its staging slot cleanly.
        let (_, _) = rt
            .migrate_lease_async(&pool, &mut host_lease, &[0], PageTier::Vram, &mut backend)
            .unwrap();
        let pf3 = rt
            .prefetch_dsa_sparse_async(&[h0], 64, 4, Some(3), &mut backend)
            .unwrap()
            .unwrap();
        assert_eq!(
            pf3.staging_ring_hits, 0,
            "promoted Host-VMM page must be invalidated from staging ring"
        );
    }

    #[test]
    fn step_rebalance_leases_many_leases_index_path() {
        let vram_pages = 64usize;
        let host_pages = 128usize;
        let pool = PagePool::with_tiers(
            vram_pages,
            host_pages,
            KvHygiene::Off,
            PageAllocPolicy::Buddy,
        );
        let planes = dsv41_mock_planes((vram_pages + host_pages) as u64);
        let mut backend = MockVmmBackend::new(&planes);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 7_500;
        cfg.policy.demote_low_water_bps = 5_000;
        cfg.policy.max_demote_bytes_per_step = 10 * 90_624;
        let mut rt = VmmTierRuntime::new_mock(
            planes,
            vram_pages as u64,
            host_pages as u64,
            0x2222,
            None,
            cfg,
        )
        .unwrap();

        // Allocate 24 leases (>16 threshold for `SeededU64Map` index path) of 2 VRAM pages each (48/64 = 75%).
        let mut leases: Vec<(u64, PageLease)> = (0..24u64)
            .map(|id| (1000 + id, pool.lease_in_tier(PageTier::Vram, 2).unwrap()))
            .collect();
        let candidates: Vec<RebalanceCandidate> = (0..24u64)
            .map(|id| RebalanceCandidate {
                id: 1000 + id,
                active_readers: 0,
                is_live_decode: false,
                hit_count: (23 - id) as u32, // highest IDs are coldest -> selected first
                last_access_step: 100 - id,
                vram_pages: 2,
                host_vmm_pages: 0,
            })
            .collect();

        let step = {
            let mut lease_refs: Vec<(u64, &mut PageLease)> =
                leases.iter_mut().map(|(id, lease)| (*id, lease)).collect();
            rt.step_rebalance_leases(&pool, &candidates, &mut lease_refs, &mut backend)
                .unwrap()
        };
        assert_eq!(step.migrations_issued, 5);
        assert_eq!(step.pages_demoted, 10);
        // Coldest 5 leases (indices 19..24) must have moved to HostVmm; warmer 0..19 stay in VRAM.
        for (idx, (_, lease)) in leases.iter().enumerate() {
            let expected = if idx >= 19 {
                PageTier::HostVmm
            } else {
                PageTier::Vram
            };
            assert!(
                lease
                    .pages()
                    .iter()
                    .all(|&p| pool.page_tier(p) == Some(expected)),
                "lease idx={idx} expected {expected:?}"
            );
        }
    }

    struct FaultInjectingVmmBackend {
        inner: MockVmmBackend,
        fail_event_create: bool,
        fail_event_sync: bool,
        event_create_calls: usize,
    }

    impl VmmCopyBackend for FaultInjectingVmmBackend {
        fn copy_dtod_async(
            &mut self,
            stream: u64,
            dst_va: u64,
            src_va: u64,
            bytes: usize,
        ) -> Result<()> {
            self.inner.copy_dtod_async(stream, dst_va, src_va, bytes)
        }

        fn event_create_disable_timing(&mut self) -> Result<u64> {
            self.event_create_calls += 1;
            if self.fail_event_create {
                bail!("injected post-boot cuEventCreate OOM");
            }
            self.inner.event_create_disable_timing()
        }

        fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
            self.inner.event_record(event, stream)
        }

        fn event_query(&mut self, event: u64) -> Result<bool> {
            self.inner.event_query(event)
        }

        fn event_sync(&mut self, event: u64) -> Result<()> {
            if self.fail_event_sync {
                bail!("injected event_sync failure on event {event}");
            }
            self.inner.event_sync(event)
        }

        fn event_destroy(&mut self, event: u64) -> Result<()> {
            self.inner.event_destroy(event)
        }

        fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
            self.inner.stream_wait_event(stream, event)
        }

        fn stream_sync(&mut self, stream: u64) -> Result<()> {
            self.inner.stream_sync(stream)
        }
    }

    #[test]
    fn precreated_event_pool_serves_async_migrations_with_zero_lazy_event_creates() {
        let planes = dsv41_mock_planes(64);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = FaultInjectingVmmBackend {
            inner,
            fail_event_create: true, // Post-boot `cuEventCreate` would OOM!
            fail_event_sync: false,
            event_create_calls: 0,
        };
        let pool = PagePool::with_tiers(24, 40, KvHygiene::Off, PageAllocPolicy::Buddy);
        let precreated: Vec<u64> = (900..900 + PRECREATED_VMM_EVENTS as u64).collect();
        let mut rt = VmmTierRuntime::new_mock_with_events(
            planes,
            24,
            40,
            7,
            precreated,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();
        assert_eq!(rt.retirements().pooled_events(), PRECREATED_VMM_EVENTS);

        let mut lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        // Run 4 concurrent in-flight migrations without completing any event yet.
        let mut events = Vec::new();
        for pos in 0..4 {
            let (receipt, ev) = rt
                .migrate_lease_async(&pool, &mut lease, &[pos], PageTier::HostVmm, &mut backend)
                .expect("pre-created event pool must prevent lazy cuEventCreate OOM");
            assert_eq!(receipt.pages_migrated, 1);
            events.push(ev.expect("event recorded"));
        }
        assert_eq!(backend.event_create_calls, 0);
        assert_eq!(rt.retirements().in_flight_events(), 4);
        assert_eq!(rt.retirements().pooled_events(), PRECREATED_VMM_EVENTS - 4);

        // Complete all 4 -> events recycle back to full capacity, still 0 lazy creates.
        for ev in events {
            backend.inner.ready_events.insert(ev);
        }
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 4);
        assert_eq!(rt.retirements().pooled_events(), PRECREATED_VMM_EVENTS);
        assert_eq!(backend.event_create_calls, 0);
    }

    #[test]
    fn unsettled_promoted_slots_refcount_rekey_fail_closed_drain_and_abort_leak() {
        let planes = dsv41_mock_planes(64);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = FaultInjectingVmmBackend {
            inner,
            fail_event_create: false,
            fail_event_sync: false,
            event_create_calls: 0,
        };
        let pool = PagePool::with_tiers(24, 40, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut rt = VmmTierRuntime::new_mock_with_events(
            planes,
            24,
            40,
            7,
            vec![700, 701, 702, 703],
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();

        let mut lease = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        // Pipelined promotion 1 touches slots [10, 11].
        let (_, ev1) = rt
            .migrate_lease_async(&pool, &mut lease, &[0], PageTier::Vram, &mut backend)
            .unwrap();
        let ev1 = ev1.unwrap();
        rt.note_latest_event_promoted_slots(&[10, 11]);
        // Pipelined promotion 2 touches slot [10] again before ev1 finishes.
        let (_, ev2) = rt
            .migrate_lease_async(&pool, &mut lease, &[1], PageTier::Vram, &mut backend)
            .unwrap();
        let ev2 = ev2.unwrap();
        rt.note_latest_event_promoted_slots(&[10]);

        assert!(rt.is_slot_promotion_unsettled(10));
        assert!(rt.is_slot_promotion_unsettled(11));
        assert!(!rt.is_slot_promotion_unsettled(99));
        assert_eq!(rt.retirements().unsettled_promoted_slot_count(), 2);

        // Overflow demotion rekeys physical row 11 -> virtual slot 10_768.
        rt.rekey_unsettled_promoted_slot(11, 10_768);
        assert!(!rt.is_slot_promotion_unsettled(11));
        assert!(rt.is_slot_promotion_unsettled(10_768));

        // Completing ev1 settles virtual slot 10_768 (1 -> 0) and bumps migration_epoch,
        // while slot 10 stays unsettled (2 -> 1) until ev2 finishes!
        let epoch_before_ev1 = rt.migration_epoch();
        backend.inner.ready_events.insert(ev1);
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 1);
        assert!(!rt.is_slot_promotion_unsettled(10_768));
        assert!(rt.is_slot_promotion_unsettled(10));
        assert_eq!(rt.migration_epoch(), epoch_before_ev1 + 1);

        // Completing ev2 settles slot 10 (1 -> 0) and bumps migration_epoch again.
        let epoch_before_ev2 = rt.migration_epoch();
        backend.inner.ready_events.insert(ev2);
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 1);
        assert!(!rt.is_slot_promotion_unsettled(10));
        assert_eq!(rt.retirements().unsettled_promoted_slot_count(), 0);
        assert_eq!(rt.migration_epoch(), epoch_before_ev2 + 1);

        // Fail-closed `drain_all`: when `event_sync` errors, displaced pages stay
        // withheld from `PagePool` AND promoted slot 42 stays marked unsettled!
        let (_, _ev3) = rt
            .migrate_lease_async(&pool, &mut lease, &[2], PageTier::Vram, &mut backend)
            .unwrap();
        rt.note_latest_event_promoted_slots(&[42]);
        let host_in_use_before_failed_drain = pool.tier_stats().host_vmm_in_use;
        backend.fail_event_sync = true;
        assert!(rt.drain_all(&mut backend).is_err());
        assert_eq!(rt.retirements().held_displaced_pages(), 0);
        assert_eq!(
            pool.tier_stats().host_vmm_in_use,
            host_in_use_before_failed_drain,
            "failed event_sync must keep displaced Host-VMM page withheld"
        );
        assert!(
            rt.is_slot_promotion_unsettled(42),
            "failed event_sync must fail closed and keep promoted slot unsettled"
        );

        // `leak_for_abort` withholds in-flight displaced pages without calling
        // `event_sync` or `event_destroy`.
        backend.fail_event_sync = false;
        let synced_before = backend.inner.synced_events.len();
        let destroyed_before = backend.inner.destroyed_events.len();
        let (_, _ev4) = rt
            .migrate_lease_async(&pool, &mut lease, &[3], PageTier::Vram, &mut backend)
            .unwrap();
        rt.note_latest_event_promoted_slots(&[55]);
        let host_in_use_before_abort = pool.tier_stats().host_vmm_in_use;
        rt.leak_for_abort();
        assert_eq!(rt.retirements().held_displaced_pages(), 0);
        assert_eq!(rt.retirements().in_flight_events(), 0);
        assert_eq!(rt.retirements().pooled_events(), 0);
        assert_eq!(rt.retirements().unsettled_promoted_slot_count(), 0);
        assert_eq!(
            pool.tier_stats().host_vmm_in_use,
            host_in_use_before_abort,
            "leak_for_abort must withhold displaced pages rather than freeing under live DMA"
        );
        assert_eq!(backend.inner.synced_events.len(), synced_before);
        assert_eq!(backend.inner.destroyed_events.len(), destroyed_before);
    }

    #[test]
    fn drain_unsettled_promotions_fast_path_skips_trailing_demotions_and_fails_closed() {
        let vram_pages = 16usize;
        let host_pages = 16usize;
        let pool = PagePool::with_tiers(
            vram_pages,
            host_pages,
            KvHygiene::Off,
            PageAllocPolicy::Buddy,
        );
        let planes = dsv41_mock_planes((vram_pages + host_pages) as u64);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = FaultInjectingVmmBackend {
            inner,
            fail_event_create: false,
            fail_event_sync: false,
            event_create_calls: 0,
        };

        let mut rt = VmmTierRuntime::new_mock(
            planes,
            vram_pages as u64,
            host_pages as u64,
            0x4444,
            None,
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();

        // 1. Empty fast path: zero promotions -> no event_sync calls.
        assert!(!rt.has_unsettled_promotions());
        assert_eq!(rt.drain_unsettled_promotions(&mut backend).unwrap(), 0);
        assert!(backend.inner.synced_events.is_empty());

        // 2. Non-blocking fast path: promotion already signaled -> settles with 0 event_sync.
        let mut lease = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let (_, ev_fast) = rt
            .migrate_lease_async(&pool, &mut lease, &[0], PageTier::Vram, &mut backend)
            .unwrap();
        let ev_fast = ev_fast.unwrap();
        rt.note_latest_event_promoted_slots(&[10]);
        assert!(rt.has_unsettled_promotions());
        backend.inner.ready_events.insert(ev_fast);
        let epoch_before = rt.migration_epoch();
        assert_eq!(rt.drain_unsettled_promotions(&mut backend).unwrap(), 1);
        assert!(!rt.has_unsettled_promotions());
        assert!(backend.inner.synced_events.is_empty());
        assert_eq!(rt.migration_epoch(), epoch_before + 1);

        // 3. Pipelined [demote_pre, promo_mid, demote_tail]: drains ONLY through promo_mid,
        //    leaving demote_tail in flight asynchronously!
        let mut vram_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let (_, ev_d1) = rt
            .migrate_lease_async(
                &pool,
                &mut vram_lease,
                &[0],
                PageTier::HostVmm,
                &mut backend,
            )
            .unwrap();
        let ev_d1 = ev_d1.unwrap();
        let (_, ev_p2) = rt
            .migrate_lease_async(&pool, &mut lease, &[1], PageTier::Vram, &mut backend)
            .unwrap();
        let ev_p2 = ev_p2.unwrap();
        rt.note_latest_event_promoted_slots(&[20, 21]);
        let (_, ev_d3) = rt
            .migrate_lease_async(
                &pool,
                &mut vram_lease,
                &[1],
                PageTier::HostVmm,
                &mut backend,
            )
            .unwrap();
        let ev_d3 = ev_d3.unwrap();
        assert_eq!(rt.retirements().in_flight_events(), 3);

        let retired = rt.drain_unsettled_promotions(&mut backend).unwrap();
        assert_eq!(retired, 2, "must retire demote_pre + promo_mid only");
        assert!(!rt.has_unsettled_promotions());
        assert!(!rt.is_slot_promotion_unsettled(20));
        assert!(!rt.is_slot_promotion_unsettled(21));
        assert_eq!(backend.inner.synced_events, vec![ev_d1, ev_p2]);
        assert!(
            !backend.inner.synced_events.contains(&ev_d3),
            "trailing demotion must remain async and not be synced"
        );
        assert_eq!(rt.retirements().in_flight_events(), 1);

        // 4. Fail-closed on event_sync failure: keeps displaced lease withheld & slot unsettled,
        //    and stays sticky fail-closed on every subsequent drain call (both when pending is
        //    empty and after a newer healthy promotion drains cleanly).
        let (_, _ev_fail) = rt
            .migrate_lease_async(&pool, &mut lease, &[2], PageTier::Vram, &mut backend)
            .unwrap();
        rt.note_latest_event_promoted_slots(&[30]);
        backend.inner.ready_events.insert(ev_d3); // flush trailing demotion via poll first
        let host_in_use_before = pool.tier_stats().host_vmm_in_use;
        backend.fail_event_sync = true;
        assert!(rt.drain_unsettled_promotions(&mut backend).is_err());
        assert!(rt.has_unsettled_promotions());
        assert!(rt.is_slot_promotion_unsettled(30));
        assert_eq!(
            pool.tier_stats().host_vmm_in_use,
            host_in_use_before,
            "failed promotion event_sync must keep displaced HostVmm page withheld"
        );

        // Case A: subsequent drain with no pending events still fails closed while slot 30 is orphaned.
        backend.fail_event_sync = false;
        assert!(
            rt.drain_unsettled_promotions(&mut backend).is_err(),
            "sticky fail-closed fence must reject retry when orphaned unsettled slot remains"
        );
        assert!(rt.is_slot_promotion_unsettled(30));

        // Case B: a newer healthy promotion drains & settles its own slot (40), yet the BAR1
        // fence STILL returns Err because slot 30 remains permanently unsettled.
        let (_, _ev_healthy) = rt
            .migrate_lease_async(&pool, &mut lease, &[3], PageTier::Vram, &mut backend)
            .unwrap();
        rt.note_latest_event_promoted_slots(&[40]);
        let epoch_before_healthy = rt.migration_epoch();
        assert!(
            rt.drain_unsettled_promotions(&mut backend).is_err(),
            "sticky fail-closed fence must still reject after draining a newer healthy promotion"
        );
        assert!(
            !rt.is_slot_promotion_unsettled(40),
            "healthy newer promotion slot 40 must still settle cleanly"
        );
        assert!(
            rt.is_slot_promotion_unsettled(30),
            "orphaned slot 30 must remain permanently unsettled"
        );
        assert_eq!(rt.migration_epoch(), epoch_before_healthy + 1);
    }

    #[test]
    fn wave_coalesced_retirement_uses_one_event_for_many_leases_and_fails_closed_on_commit_error() {
        struct WaveFaultBackend {
            inner: MockVmmBackend,
            fail_event_create: bool,
            fail_event_record: bool,
            fail_stream_sync: bool,
            event_create_calls: usize,
            event_record_calls: usize,
            stream_sync_calls: usize,
        }
        impl VmmCopyBackend for WaveFaultBackend {
            fn copy_dtod_async(
                &mut self,
                stream: u64,
                dst_va: u64,
                src_va: u64,
                bytes: usize,
            ) -> Result<()> {
                self.inner.copy_dtod_async(stream, dst_va, src_va, bytes)
            }
            fn event_create_disable_timing(&mut self) -> Result<u64> {
                self.event_create_calls += 1;
                if self.fail_event_create {
                    bail!("injected cuEventCreate OOM");
                }
                self.inner.event_create_disable_timing()
            }
            fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
                self.event_record_calls += 1;
                if self.fail_event_record {
                    bail!("injected cuEventRecord failure");
                }
                self.inner.event_record(event, stream)
            }
            fn event_query(&mut self, event: u64) -> Result<bool> {
                self.inner.event_query(event)
            }
            fn event_sync(&mut self, event: u64) -> Result<()> {
                self.inner.event_sync(event)
            }
            fn event_destroy(&mut self, event: u64) -> Result<()> {
                self.inner.event_destroy(event)
            }
            fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
                self.inner.stream_wait_event(stream, event)
            }
            fn stream_sync(&mut self, stream: u64) -> Result<()> {
                self.stream_sync_calls += 1;
                if self.fail_stream_sync {
                    bail!("injected cuStreamSynchronize failure");
                }
                self.inner.stream_sync(stream)
            }
        }

        // 1. 25 small leases demoted in ONE rebalance wave consume ONLY 1 precreated event
        //    (zero lazy cuEventCreate, 1 cuEventRecord, 25 displaced leases held until signal).
        assert_eq!(PRECREATED_VMM_EVENTS, 32);
        let planes = dsv41_mock_planes(128);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = WaveFaultBackend {
            inner,
            fail_event_create: true,
            fail_event_record: false,
            fail_stream_sync: false,
            event_create_calls: 0,
            event_record_calls: 0,
            stream_sync_calls: 0,
        };
        let pool = PagePool::with_tiers(32, 96, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 8_000;
        cfg.policy.demote_low_water_bps = 1_000;
        cfg.policy.steady_demote_bytes_per_step = 32 * 90_624;
        cfg.policy.max_demote_bytes_per_step = 32 * 90_624;
        let precreated: Vec<u64> = (1000..1000 + PRECREATED_VMM_EVENTS as u64).collect();
        let mut rt = VmmTierRuntime::new_mock_with_events(
            planes,
            32,
            96,
            0x77,
            precreated,
            Some(&pool),
            cfg,
        )
        .unwrap();

        let mut leases: Vec<(u64, PageLease)> = (0..28u64)
            .map(|id| (id + 1, pool.lease_in_tier(PageTier::Vram, 1).unwrap()))
            .collect();
        let candidates: Vec<RebalanceCandidate> = (0..28u64)
            .map(|id| RebalanceCandidate {
                id: id + 1,
                active_readers: 0,
                is_live_decode: false,
                hit_count: 1,
                last_access_step: id,
                vram_pages: 1,
                host_vmm_pages: 0,
            })
            .collect();
        let step = {
            let mut refs: Vec<(u64, &mut PageLease)> =
                leases.iter_mut().map(|(id, l)| (*id, l)).collect();
            rt.step_rebalance_leases(&pool, &candidates, &mut refs, &mut backend)
                .unwrap()
        };
        assert_eq!(step.migrations_issued, 25);
        assert_eq!(step.pages_demoted, 25);
        assert_eq!(backend.event_create_calls, 0);
        assert_eq!(backend.event_record_calls, 1);
        assert_eq!(rt.retirements().in_flight_events(), 1);
        assert_eq!(rt.retirements().held_displaced_pages(), 25);
        assert_eq!(rt.retirements().pooled_events(), PRECREATED_VMM_EVENTS - 1);

        let wave_ev = step.last_event.expect("single coalesced wave event");
        backend.inner.ready_events.insert(wave_ev);
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 25);
        assert_eq!(rt.retirements().in_flight_events(), 0);
        assert_eq!(rt.retirements().held_displaced_pages(), 0);
        assert_eq!(rt.retirements().pooled_events(), PRECREATED_VMM_EVENTS);
        assert_eq!(rt.metrics().snapshot().displaced_leases_retired, 25);

        // 2. Fallback when `event_record` fails but `stream_sync` succeeds:
        //    retires displaced leases synchronously and does NOT leave promoted slots unsettled.
        backend.fail_event_record = true;
        let d_ok = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let host_in_use_before = pool.tier_stats().host_vmm_in_use;
        let out = rt
            .commit_wave_event(vec![d_ok], vec![55], None, Vec::new(), &mut backend)
            .unwrap();
        assert_eq!(out, VmmWaveCommitOutcome::SyncedFallback { retired: 1 });
        assert_eq!(backend.stream_sync_calls, 1);
        assert_eq!(pool.tier_stats().host_vmm_in_use, host_in_use_before - 2);
        assert!(!rt.is_slot_promotion_unsettled(55));
        assert_eq!(rt.retirements().pooled_events(), PRECREATED_VMM_EVENTS);

        // 3. Fail-closed when BOTH `event_record` AND `stream_sync` fail:
        //    withholds displaced leases and marks promoted slots permanently unsettled.
        backend.fail_stream_sync = true;
        let d_leak = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let host_in_use_leak = pool.tier_stats().host_vmm_in_use;
        assert!(rt
            .commit_wave_event(vec![d_leak], vec![77], None, vec![88], &mut backend)
            .is_err());
        assert_eq!(
            pool.tier_stats().host_vmm_in_use,
            host_in_use_leak,
            "failed commit + failed stream_sync must withhold displaced pages"
        );
        assert!(
            rt.is_slot_promotion_unsettled(77),
            "failed commit + failed stream_sync must keep promoted slot unsettled"
        );
        assert!(
            rt.is_slot_demotion_unsettled(88),
            "failed commit + failed stream_sync must keep demoted slot unsettled"
        );
        assert!(
            rt.has_permanently_unsettled_demotions(),
            "failed commit + failed stream_sync must permanently taint demoted slot"
        );
        assert!(
            rt.has_permanently_unsettled_promotions(),
            "failed commit + failed stream_sync must permanently taint promoted slot"
        );
        assert!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[77], &mut backend)
                .is_err(),
            "permanently tainted promoted slot must fail closed on targeted promotion fence"
        );
    }

    #[test]
    fn unsettled_demoted_slots_targeted_fence_rekey_fifo_skip_and_fail_closed() {
        let planes = dsv41_mock_planes(64);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = FaultInjectingVmmBackend {
            inner,
            fail_event_create: false,
            fail_event_sync: false,
            event_create_calls: 0,
        };
        let pool = PagePool::with_tiers(24, 40, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut rt = VmmTierRuntime::new_mock_with_events(
            planes,
            24,
            40,
            7,
            vec![800, 801, 802, 803, 804],
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();

        // Wave 1: demotes slots [10, 11] -> ev1
        let d1 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(ev1) = rt
            .commit_wave_event(vec![d1], Vec::new(), None, vec![10, 11], &mut backend)
            .unwrap()
        else {
            panic!("expected recorded wave event 1");
        };
        // Wave 2: demotes slot [20] -> ev2
        let d2 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(ev2) = rt
            .commit_wave_event(vec![d2], Vec::new(), None, vec![20], &mut backend)
            .unwrap()
        else {
            panic!("expected recorded wave event 2");
        };
        // Wave 3: promotes slot [30] -> ev3
        let d3 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(ev3) = rt
            .commit_wave_event(vec![d3], vec![30], None, Vec::new(), &mut backend)
            .unwrap()
        else {
            panic!("expected recorded wave event 3");
        };
        assert_ne!(ev2, ev3);

        assert!(rt.has_unsettled_demotions());
        assert!(rt.is_slot_demotion_unsettled(10));
        assert!(rt.is_slot_demotion_unsettled(11));
        assert!(rt.is_slot_demotion_unsettled(20));
        assert!(!rt.is_slot_demotion_unsettled(99));
        assert_eq!(rt.retirements().unsettled_demoted_slot_count(), 3);

        // Unrelated settled slot 99 emits ZERO stream waits.
        assert_eq!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[99], &mut backend)
                .unwrap(),
            None
        );
        assert!(backend.inner.waited_events.is_empty());

        // Overflow rekey moves unsettled demotion tracking from 11 -> 10_768.
        rt.rekey_unsettled_slot(11, 10_768);
        assert!(!rt.is_slot_demotion_unsettled(11));
        assert!(rt.is_slot_demotion_unsettled(10_768));

        // Fencing for rekeyed slot 10_768 waits ONLY on ev1 (NOT newer ev2/ev3!).
        assert_eq!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[10_768], &mut backend)
                .unwrap(),
            Some(ev1)
        );
        assert_eq!(backend.inner.waited_events, vec![(0xBEEF, ev1)]);

        // Fencing for sibling slot 10 (same ev1, already fenced on 0xBEEF) emits 0 redundant waits.
        assert_eq!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[10], &mut backend)
                .unwrap(),
            None
        );
        assert_eq!(backend.inner.waited_events.len(), 1);

        // Fencing for slot 20 advances 0xBEEF to ev2 (still NOT ev3!).
        assert_eq!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[20], &mut backend)
                .unwrap(),
            Some(ev2)
        );
        assert_eq!(
            backend.inner.waited_events,
            vec![(0xBEEF, ev1), (0xBEEF, ev2)]
        );

        // `drain_unsettled_promotions` drains FIFO through ev3 (including ev1/ev2)
        // and MUST also settle all demoted slots popped ahead of ev3!
        assert_eq!(rt.drain_unsettled_promotions(&mut backend).unwrap(), 3);
        assert!(!rt.has_unsettled_promotions());
        assert!(!rt.has_unsettled_demotions());
        assert_eq!(rt.retirements().unsettled_demoted_slot_count(), 0);

        // Fail-closed `drain_all` on a demotion wave permanently taints slot 42
        // even after popping the event from `pending`, and rekey transfers the taint.
        let d4 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(_ev4) = rt
            .commit_wave_event(vec![d4], Vec::new(), None, vec![42], &mut backend)
            .unwrap()
        else {
            panic!("expected recorded wave event 4");
        };
        backend.fail_event_sync = true;
        assert!(rt.drain_all(&mut backend).is_err());
        assert!(rt.is_slot_demotion_unsettled(42));
        assert!(rt.has_permanently_unsettled_demotions());
        assert!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[99], &mut backend)
                .unwrap()
                .is_none(),
            "unrelated slot must not trip permanent taint on slot 42"
        );
        assert!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[42], &mut backend)
                .is_err(),
            "permanently tainted demoted slot must fail closed"
        );
        rt.rekey_unsettled_slot(42, 10_800);
        assert!(
            rt.fence_compute_stream_for_demoted_slots(0xBEEF, &[10_800], &mut backend)
                .is_err(),
            "rekey must preserve permanent demotion taint on virtual overflow slot"
        );

        // `leak_for_abort` clears all demotion tracking cleanly.
        rt.leak_for_abort();
        assert!(!rt.has_unsettled_demotions());
        assert!(!rt.has_permanently_unsettled_demotions());
    }

    #[test]
    fn fence_compute_stream_for_promoted_slots_targets_only_matching_slots_and_fails_closed() {
        let planes = dsv41_mock_planes(64);
        let mut inner = MockVmmBackend::new(&planes);
        inner.auto_ready_events = false;
        let mut backend = FaultInjectingVmmBackend {
            inner,
            fail_event_create: false,
            fail_event_sync: false,
            event_create_calls: 0,
        };
        let pool = PagePool::with_tiers(24, 40, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut rt = VmmTierRuntime::new_mock_with_events(
            planes,
            24,
            40,
            7,
            vec![900, 901, 902, 903, 904],
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .unwrap();

        // Wave 1 promotes slots [10, 11] (`ev1`).
        let d1 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(ev1) = rt
            .commit_wave_event(vec![d1], vec![10, 11], None, Vec::new(), &mut backend)
            .unwrap()
        else {
            panic!("expected recorded promotion wave event 1");
        };
        // Wave 2 promotes slot [20] (`ev2`).
        let d2 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(ev2) = rt
            .commit_wave_event(vec![d2], vec![20], None, Vec::new(), &mut backend)
            .unwrap()
        else {
            panic!("expected recorded promotion wave event 2");
        };
        // Wave 3 demotes slot [30] (`ev3`).
        let d3 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(_ev3) = rt
            .commit_wave_event(vec![d3], Vec::new(), None, vec![30], &mut backend)
            .unwrap()
        else {
            panic!("expected recorded demotion wave event 3");
        };

        assert_eq!(rt.unsettled_promoted_slot_count(), 3);
        assert!(rt.is_slot_promotion_unsettled(10));
        assert!(rt.is_slot_promotion_unsettled(11));
        assert!(rt.is_slot_promotion_unsettled(20));
        assert!(!rt.is_slot_promotion_unsettled(30));

        // Unrelated slot 99 emits ZERO stream waits.
        assert_eq!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[99], &mut backend)
                .unwrap(),
            None
        );
        assert!(backend.inner.waited_events.is_empty());

        // Rekey moves unsettled promotion tracking from 11 -> 10_768.
        rt.rekey_unsettled_slot(11, 10_768);
        assert!(!rt.is_slot_promotion_unsettled(11));
        assert!(rt.is_slot_promotion_unsettled(10_768));

        // Fencing rekeyed slot 10_768 waits ONLY on `ev1` (NOT newer `ev2`/`ev3`!).
        assert_eq!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[10_768], &mut backend)
                .unwrap(),
            Some(ev1)
        );
        assert_eq!(backend.inner.waited_events, vec![(0xBEEF, ev1)]);

        // Sibling slot 10 on already-fenced `ev1` emits 0 redundant waits.
        assert_eq!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[10], &mut backend)
                .unwrap(),
            None
        );
        assert_eq!(backend.inner.waited_events.len(), 1);

        // Slot 20 advances `0xBEEF` to `ev2` (still NOT `ev3`).
        assert_eq!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[20], &mut backend)
                .unwrap(),
            Some(ev2)
        );
        assert_eq!(
            backend.inner.waited_events,
            vec![(0xBEEF, ev1), (0xBEEF, ev2)]
        );

        // Completing `ev1` + `ev2` settles all 3 promoted slots via non-blocking poll.
        backend.inner.ready_events.insert(ev1);
        backend.inner.ready_events.insert(ev2);
        assert_eq!(rt.poll_retirements(&mut backend).unwrap(), 2);
        assert_eq!(rt.unsettled_promoted_slot_count(), 0);
        assert!(!rt.has_unsettled_promotions());
        assert!(rt.has_unsettled_demotions());

        // Drain `ev3`, then verify fail-closed permanent promotion taint on `drain_all` failure
        // and rekey transfer + `leak_for_abort` reset.
        backend.inner.auto_ready_events = true;
        assert_eq!(rt.drain_all(&mut backend).unwrap(), 1);
        backend.inner.auto_ready_events = false;

        let d4 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let VmmWaveCommitOutcome::Recorded(_ev4) = rt
            .commit_wave_event(vec![d4], vec![42], None, Vec::new(), &mut backend)
            .unwrap()
        else {
            panic!("expected recorded promotion wave event 4");
        };
        backend.fail_event_sync = true;
        assert!(rt.drain_all(&mut backend).is_err());
        assert!(rt.is_slot_promotion_unsettled(42));
        assert!(rt.has_permanently_unsettled_promotions());
        assert!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[99], &mut backend)
                .unwrap()
                .is_none(),
            "unrelated slot must not trip permanent promotion taint on slot 42"
        );
        assert!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[42], &mut backend)
                .is_err(),
            "permanently tainted promoted slot must fail closed"
        );
        rt.rekey_unsettled_slot(42, 10_800);
        assert!(
            rt.fence_compute_stream_for_promoted_slots(0xBEEF, &[10_800], &mut backend)
                .is_err(),
            "rekey must preserve permanent promotion taint on virtual overflow slot"
        );

        rt.leak_for_abort();
        assert!(!rt.has_unsettled_promotions());
        assert!(!rt.has_permanently_unsettled_promotions());
    }
}
