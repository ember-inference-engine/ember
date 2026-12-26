//! DSA-directed online VMM hot/cold tier migrator and 1-layer-ahead
//! sparse-page-on-demand prefetch engine (`Refs #2334`).
//!
//! Builds directly on [`super::vmm_tier`] (`#2348`, Two-Tier Online VRAM +
//! Host-NUMA CUDA VMM with Pinned DSA Index) and [`ember_core::PagePool`]'s
//! explicit-tier allocation & atomic lease swap primitives:
//!
//! 1. **Coalesced Multi-Plane VMM Page Migration
//!    ([`execute_vmm_lease_migration`]):** Moves cold dormant prefix pages from
//!    hot GDDR7 VRAM (`0..vram_boundary`) into Host-NUMA VMM
//!    (`vram_boundary..capacity`), or promotes hot active pages back into
//!    VRAM, coalescing contiguous Buddy runs into bulk `cuMemcpyDtoDAsync`
//!    transfers. Pinned DSA `*.index_page` planes copy at `1.8 TB/s` GDDR7 D2D
//!    while bulky `*.latent_page` planes (`79.55%` on DSV4.1) stream across
//!    PCIe Gen4 on an async copy stream, with fail-closed transactional
//!    rollback and zero new `unsafe`.
//! 2. **Watermark Hot/Cold Tier Rebalancer ([`plan_vmm_tier_rebalance`]):**
//!    Proactively demotes unreferenced cold prefix checkpoints once VRAM
//!    occupancy crosses `demote_high_water_bps` (bounded by a per-step PCIe
//!    DMA byte budget so decode ITL stays flat) and promotes hot active decode
//!    lanes when VRAM headroom returns.
//! 3. **DSA-Directed 1-Layer-Ahead Sparse-Page-On-Demand Prefetch
//!    ([`DsaStagingRing`]):** Because `#2348` keeps `.index_page` pinned 100%
//!    in GDDR7 VRAM and DeepSeek-V4.1 DSA only attends to `index_topk = 512`
//!    tokens (`~360 KiB/req` = `~13 µs` on PCIe Gen4), this planner stages
//!    only the DSA-selected Host-VMM `.latent_page` misses into a bounded
//!    GDDR7 staging ring (0 B copied for VRAM pages, 0 B for `.index_page`,
//!    0 B for ring hits) and detects repeatedly-attended pages that cross the
//!    prefetch-vs-promote threshold — enabling `5x-10x` live context capacity
//!    without ever migrating full `500k`-token histories back to VRAM.

// Foundation primitives extending merged `#2348` (`vmm_tier.rs`); checked
// strictly under `test` and ready for live cache/scheduler wiring.
#![cfg_attr(not(test), allow(dead_code))]

use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::hash_map::RandomState;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use anyhow::{bail, ensure, Context, Result};
use ember_core::{PageLease, PagePool, PagePoolTierStats, PageTier};

use super::vmm_tier::VmmPlaneDescriptor;

/// Per-process randomly seeded SplitMix64 hasher for internal `u64` page-ID
/// maps (`DsaStagingRing::host_to_slot`, overflow validation tables, and
/// `step_rebalance_leases` lease indices), eliminating SipHash overhead while
/// resisting collision grinding with zero `unsafe`.
#[derive(Clone, Copy)]
pub(crate) struct SeededU64BuildHasher(u64);

impl Default for SeededU64BuildHasher {
    #[inline]
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        let seed = *SEED.get_or_init(|| RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64));
        Self(seed)
    }
}

pub(crate) struct SeededU64Hasher(u64);

#[inline(always)]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Hasher for SeededU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = splitmix64(h ^ word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            h = splitmix64(h ^ u64::from_le_bytes(tail));
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = splitmix64(self.0 ^ i);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = splitmix64(self.0 ^ (i as u64));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = splitmix64(self.0 ^ (i as u64));
    }
}

impl BuildHasher for SeededU64BuildHasher {
    type Hasher = SeededU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededU64Hasher(self.0)
    }
}

pub(crate) type SeededU64Map<V> = HashMap<u64, V, SeededU64BuildHasher>;

/// Lock-free equivalent of [`PagePool::page_tier`] computed from a single
/// [`PagePool::tier_stats`] snapshot (`vram_boundary = stats.vram_capacity`,
/// `total_capacity = stats.vram_capacity + stats.host_vmm_capacity`), avoiding
/// per-page `PagePool` mutex acquisitions across large prefix caches and leases.
#[inline(always)]
pub(crate) const fn page_tier_from_bounds(
    page_id: u64,
    vram_boundary: u64,
    total_capacity: u64,
) -> Option<PageTier> {
    if page_id >= total_capacity {
        None
    } else if page_id < vram_boundary {
        Some(PageTier::Vram)
    } else {
        Some(PageTier::HostVmm)
    }
}

/// One generation and one pair of bits per page in each 32-page word.
/// A full 2M-page tier therefore needs at most 768 KiB of lazily grown
/// validation scratch, covering live 1.4M-page Two-Tier Host-VMM pools
/// (`> 1 << 20` pages) without spilling into `SeededU64Map` heap allocations.
const VMM_WORD_PAGES: usize = 32;
const VMM_DENSE_PAGE_LIMIT: usize = 1 << 21;
const VMM_DENSE_RETAIN_LEN: usize = 8_192;
const VMM_DENSE_SHRINK_STREAK: u32 = 32;
const VMM_AUX_RETAIN_CAP: usize = 2_048;

const FLAG_SRC: u8 = 1 << 0;
const FLAG_DST: u8 = 1 << 1;

const HEAP_NONE: u32 = u32::MAX;

/// Reusable per-thread scratch for zero-allocation VMM op validation,
/// bounded top-K rebalancing, and read-only
/// [`DsaStagingRing::plan_sparse_prefetch`] planning.
struct VmmMigrateScratch {
    page_gen_cur: u32,
    page_small_streak: u32,
    page_gen: Vec<u32>,
    page_flags: Vec<u64>,
    used_gen_cur: u32,
    used_small_streak: u32,
    used_gen: Vec<u32>,
    vram_pages: Vec<u64>,
    host_pages: Vec<u64>,
    misses: Vec<u64>,
    staged_pairs: Vec<(u64, u64)>,
    runs: Vec<(u64, u64, u64)>,
    frontier: BinaryHeap<(Reverse<(u64, u32, u32)>, u32)>,
    demote_heap: BinaryHeap<(u32, u64, Reverse<usize>, u64, usize)>,
    promote_heap: BinaryHeap<(Reverse<u32>, Reverse<u64>, u64, usize, usize)>,
    ops_pool: Vec<VmmPlaneCopyOp>,
}

impl VmmMigrateScratch {
    const fn new() -> Self {
        Self {
            page_gen_cur: 0,
            page_small_streak: 0,
            page_gen: Vec::new(),
            page_flags: Vec::new(),
            used_gen_cur: 0,
            used_small_streak: 0,
            used_gen: Vec::new(),
            vram_pages: Vec::new(),
            host_pages: Vec::new(),
            misses: Vec::new(),
            staged_pairs: Vec::new(),
            runs: Vec::new(),
            frontier: BinaryHeap::new(),
            demote_heap: BinaryHeap::new(),
            promote_heap: BinaryHeap::new(),
            ops_pool: Vec::new(),
        }
    }

    #[inline]
    fn next_page_gen(&mut self) -> u32 {
        let next = self.page_gen_cur.wrapping_add(1);
        if next == 0 {
            self.page_gen.fill(0);
            self.page_gen_cur = 1;
        } else {
            self.page_gen_cur = next;
        }
        self.page_gen_cur
    }

    #[inline]
    fn mark_page(&mut self, idx: usize, g: u32, flag: u8) -> u8 {
        let word = idx / VMM_WORD_PAGES;
        if word >= self.page_gen.len() {
            let new_len = (word + 1).next_power_of_two().max(8);
            self.page_gen.resize(new_len, 0);
            self.page_flags.resize(new_len, 0);
        }
        if self.page_gen[word] != g {
            self.page_gen[word] = g;
            self.page_flags[word] = 0;
        }
        let shift = 2 * (idx % VMM_WORD_PAGES);
        let bits = &mut self.page_flags[word];
        let previous = (*bits >> shift) as u8 & (FLAG_SRC | FLAG_DST);
        *bits |= u64::from(flag) << shift;
        previous
    }

    #[inline]
    fn trim_page_table(&mut self, max_idx: usize) {
        const RETAIN_WORDS: usize = VMM_DENSE_RETAIN_LEN / VMM_WORD_PAGES;
        if self.page_gen.len() > RETAIN_WORDS && max_idx < VMM_DENSE_RETAIN_LEN {
            self.page_small_streak = self.page_small_streak.saturating_add(1);
            if self.page_small_streak >= VMM_DENSE_SHRINK_STREAK {
                self.page_gen.truncate(RETAIN_WORDS);
                self.page_gen.shrink_to_fit();
                self.page_flags.truncate(RETAIN_WORDS);
                self.page_flags.shrink_to_fit();
                self.page_small_streak = 0;
            }
        } else {
            self.page_small_streak = 0;
        }
    }

    #[inline]
    fn prepare_used_gen(&mut self, slots_len: usize) -> u32 {
        if slots_len > self.used_gen.len() {
            let new_len = slots_len.next_power_of_two().max(256);
            self.used_gen.resize(new_len, 0);
        }
        let next = self.used_gen_cur.wrapping_add(1);
        if next == 0 {
            self.used_gen.fill(0);
            self.used_gen_cur = 1;
        } else {
            self.used_gen_cur = next;
        }
        self.used_gen_cur
    }

    #[inline]
    fn trim_used_and_aux(&mut self, slots_len: usize) {
        self.vram_pages.clear();
        if self.vram_pages.capacity() > VMM_AUX_RETAIN_CAP {
            self.vram_pages.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        self.host_pages.clear();
        if self.host_pages.capacity() > VMM_AUX_RETAIN_CAP {
            self.host_pages.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        self.misses.clear();
        if self.misses.capacity() > VMM_AUX_RETAIN_CAP {
            self.misses.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        self.staged_pairs.clear();
        if self.staged_pairs.capacity() > VMM_AUX_RETAIN_CAP {
            self.staged_pairs.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        self.runs.clear();
        if self.runs.capacity() > VMM_AUX_RETAIN_CAP {
            self.runs.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        self.frontier.clear();
        if self.frontier.capacity() > VMM_AUX_RETAIN_CAP {
            self.frontier.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        if self.used_gen.len() > VMM_DENSE_RETAIN_LEN && slots_len <= VMM_DENSE_RETAIN_LEN {
            self.used_small_streak = self.used_small_streak.saturating_add(1);
            if self.used_small_streak >= VMM_DENSE_SHRINK_STREAK {
                self.used_gen.truncate(VMM_DENSE_RETAIN_LEN);
                self.used_gen.shrink_to_fit();
                self.used_small_streak = 0;
            }
        } else {
            self.used_small_streak = 0;
        }
    }
}

thread_local! {
    static VMM_MIGRATE_SCRATCH: RefCell<VmmMigrateScratch> =
        const { RefCell::new(VmmMigrateScratch::new()) };
}

#[inline]
fn with_vmm_scratch<R>(f: impl FnOnce(&mut VmmMigrateScratch) -> R) -> R {
    VMM_MIGRATE_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            f(&mut scratch)
        } else {
            let mut local = VmmMigrateScratch::new();
            f(&mut local)
        }
    })
}

/// Coalesce adjacent `(src_page + i, dst_page + i)` pairs into `out` without
/// reallocating when a reusable buffer is supplied.
fn coalesce_page_runs_into(pairs: &[(u64, u64)], out: &mut Vec<(u64, u64, u64)>) {
    out.clear();
    if pairs.is_empty() {
        return;
    }
    let mut cur_src = pairs[0].0;
    let mut cur_dst = pairs[0].1;
    let mut cur_len = 1u64;
    for &(src, dst) in &pairs[1..] {
        if cur_src.checked_add(cur_len) == Some(src) && cur_dst.checked_add(cur_len) == Some(dst) {
            cur_len += 1;
        } else {
            out.push((cur_src, cur_dst, cur_len));
            cur_src = src;
            cur_dst = dst;
            cur_len = 1;
        }
    }
    out.push((cur_src, cur_dst, cur_len));
}

/// Default high-water VRAM utilization (`90%`) triggering proactive cold-prefix
/// demotion to Host-NUMA VMM. Leaves a 20-point hysteresis deadband above
/// [`DEFAULT_PROMOTE_MIN_VRAM_FREE_BPS`] (`<= 70%` VRAM used) so steady-state
/// traffic never ping-pongs pages across PCIe and hot multi-turn agent sessions
/// stay resident in GDDR7 across short tool-call pauses.
pub(crate) const DEFAULT_DEMOTE_HIGH_WATER_BPS: u32 = 9_000;
/// Default urgent-pressure VRAM utilization (`97.5%`) where per-step background
/// demotion lifts from [`DEFAULT_STEADY_DEMOTE_BYTES_PER_STEP`] (`64 MiB`) up
/// to the full [`DEFAULT_MAX_DEMOTE_BYTES_PER_STEP`] (`256 MiB`) ceiling so
/// sudden multi-rank prompt bursts demote cold prefixes before active lanes spill,
/// while providing a `7.5%` (`90% -> 97.5%`, `~797 MiB` / `~895k` DSV41 tokens
/// per rank) zero-sync hit-promotion burst cushion, unlocking `+2.34 GiB` of
/// active GDDR7 working-set headroom above the prior `92%` wall, and preserving
/// a `2.5%` (`~265 MiB`/rank) live decode-growth reserve.
pub(crate) const DEFAULT_DEMOTE_URGENT_WATER_BPS: u32 = 9_750;
/// Default low-water VRAM utilization target (`82%`) for proactive demotion
/// (stays well inside the `[70%, 90%)` deadband rather than overshooting into
/// background promotion).
pub(crate) const DEFAULT_DEMOTE_LOW_WATER_BPS: u32 = 8_200;
/// Default minimum free VRAM fraction (`30%`, i.e. `<= 70%` VRAM used) required
/// before background maintenance promotes idle Host-VMM pages back into GDDR7
/// VRAM. Strictly separated from [`DEFAULT_DEMOTE_HIGH_WATER_BPS`] (`90%`) by
/// a 20-point deadband.
pub(crate) const DEFAULT_PROMOTE_MIN_VRAM_FREE_BPS: u32 = 3_000;
/// Default steady-state per-step PCIe DMA pacing for background demotion
/// (`64 MiB` ≈ `2.29 ms` at `28.0 GB/s` PCIe Gen4, `1.28 ms` on Gen5, overlapped
/// asynchronously behind GPU compute waves via lazy demotion fencing so VRAM
/// drains back to `90%` between returning-hit bursts instead of pinning against
/// the urgent watermark).
pub(crate) const DEFAULT_STEADY_DEMOTE_BYTES_PER_STEP: u64 = 64 * 1024 * 1024;
/// Default maximum per-step PCIe DMA ceiling for urgent background demotion
/// (`256 MiB` ≈ `9.14 ms` at `28.0 GB/s` PCIe Gen4, `5.12 ms` on Gen5).
pub(crate) const DEFAULT_MAX_DEMOTE_BYTES_PER_STEP: u64 = 256 * 1024 * 1024;
/// Default per-step PCIe DMA ceiling for active-lane promotion (`8 MiB` ≈
/// `0.28 ms` at `28.0 GB/s`).
pub(crate) const DEFAULT_MAX_PROMOTE_BYTES_PER_STEP: u64 = 8 * 1024 * 1024;
/// Default PCIe Gen4 x16 unidirectional DMA bandwidth on the reference host (`28.0 GB/s`).
pub(crate) const DEFAULT_PCIE_GEN4_BW_GB_S: f64 = 28.0;
/// Default per-step DSA sparse-prefetch latency budget (`500 µs` ≈ `14 MiB`).
pub(crate) const DEFAULT_DSA_PREFETCH_MAX_US: u64 = 500;
/// Default consecutive/repeated DSA selection count before recommending a
/// Host-VMM page for permanent promotion into GDDR7 VRAM.
pub(crate) const DEFAULT_DSA_PROMOTE_HIT_STREAK: u32 = 3;

/// Completion synchronization mode for VMM migration copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VmmCopySync {
    /// Block the host thread until `copy_stream` finishes all queued copies.
    StreamSync,
    /// Record a non-timing CUDA event on `copy_stream` (zero host sync); the
    /// compute stream orders behind it via `stream_wait_event`.
    RecordEvent(u64),
    /// Queue async copies on `copy_stream` without recording a per-migration
    /// event; the caller records ONE coalesced CUDA event at wave end and
    /// holds all returned `displaced` leases alive until that event completes.
    DeferredWave,
}

/// Safe device copy/memset/event/sync abstraction for VMM tier migration and
/// DSA sparse staging (0 `unsafe`).
pub(crate) trait VmmCopyBackend {
    fn copy_dtod_async(
        &mut self,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()>;

    fn event_create_disable_timing(&mut self) -> Result<u64>;

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;

    fn event_query(&mut self, event: u64) -> Result<bool>;

    fn event_sync(&mut self, event: u64) -> Result<()>;

    fn event_destroy(&mut self, event: u64) -> Result<()>;

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()>;

    fn stream_sync(&mut self, stream: u64) -> Result<()>;
}

impl<B: VmmCopyBackend + ?Sized> VmmCopyBackend for &mut B {
    fn copy_dtod_async(
        &mut self,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()> {
        (**self).copy_dtod_async(stream, dst_va, src_va, bytes)
    }

    fn event_create_disable_timing(&mut self) -> Result<u64> {
        (**self).event_create_disable_timing()
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        (**self).event_record(event, stream)
    }

    fn event_query(&mut self, event: u64) -> Result<bool> {
        (**self).event_query(event)
    }

    fn event_sync(&mut self, event: u64) -> Result<()> {
        (**self).event_sync(event)
    }

    fn event_destroy(&mut self, event: u64) -> Result<()> {
        (**self).event_destroy(event)
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        (**self).stream_wait_event(stream, event)
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        (**self).stream_sync(stream)
    }
}

/// Production [`VmmCopyBackend`] backed by safe [`ember_cuda::Cuda`] wrappers.
pub(crate) struct CudaVmmCopyBackend<'a> {
    cuda: &'a ember_cuda::Cuda,
}

impl<'a> CudaVmmCopyBackend<'a> {
    #[must_use]
    pub(crate) const fn new(cuda: &'a ember_cuda::Cuda) -> Self {
        Self { cuda }
    }
}

impl VmmCopyBackend for CudaVmmCopyBackend<'_> {
    fn copy_dtod_async(
        &mut self,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()> {
        self.cuda.copy_dtod_async(stream, dst_va, src_va, bytes)
    }

    fn event_create_disable_timing(&mut self) -> Result<u64> {
        self.cuda.event_create_disable_timing()
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.cuda.event_record(event, stream)
    }

    fn event_query(&mut self, event: u64) -> Result<bool> {
        self.cuda.event_query(event)
    }

    fn event_sync(&mut self, event: u64) -> Result<()> {
        self.cuda.event_sync(event)
    }

    fn event_destroy(&mut self, event: u64) -> Result<()> {
        self.cuda.event_destroy(event)
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        self.cuda.stream_wait_event(stream, event)
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        self.cuda.stream_sync(stream)
    }
}

/// One coalesced VA-to-VA plane copy emitted by the VMM migrator or DSA sparse
/// prefetch planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VmmPlaneCopyOp {
    pub(crate) plane_index: usize,
    pub(crate) dst_va: u64,
    pub(crate) src_va: u64,
    pub(crate) bytes: u64,
    /// `true` when both endpoints live in GDDR7 VRAM (`*.index_page` D2D);
    /// `false` when the transfer crosses PCIe between VRAM and Host-NUMA VMM.
    pub(crate) is_pinned_index: bool,
}

/// Validated, run-coalesced multi-plane copy plan for migrating a set of
/// `(src_page, dst_page)` pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VmmMigrationCopyPlan {
    pub(crate) ops: Vec<VmmPlaneCopyOp>,
    pub(crate) page_count: usize,
    pub(crate) coalesced_runs: usize,
    /// Total bytes crossing PCIe (spilled latent planes).
    pub(crate) pcie_bytes: u64,
    /// Total bytes staying inside GDDR7 D2D (pinned DSA index planes).
    pub(crate) gddr7_d2d_bytes: u64,
}

/// Receipt returned after an atomic lease tier migration commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VmmMigrationReceipt {
    pub(crate) target_tier: PageTier,
    pub(crate) pages_migrated: usize,
    pub(crate) coalesced_runs: usize,
    pub(crate) copy_ops_issued: usize,
    pub(crate) dirty_dst_pages_cleared: usize,
    pub(crate) pcie_bytes: u64,
    pub(crate) gddr7_d2d_bytes: u64,
}

/// Outcome of [`execute_vmm_lease_migration`], enforcing event-fenced lifetime
/// for displaced source pages in asynchronous mode.
#[must_use]
#[derive(Debug)]
pub(crate) enum VmmMigrationOutcome {
    /// Synchronous (`VmmCopySync::StreamSync`) or empty migration: `stream` has
    /// completed and any displaced source pages were returned to the pool.
    Completed { receipt: VmmMigrationReceipt },
    /// Asynchronous (`VmmCopySync::RecordEvent(event)`): `displaced` owns the
    /// old source pages and MUST remain live until `event` signals complete on
    /// the GPU so no concurrent allocator can overwrite pages still being read
    /// by `copy_stream`.
    InFlight {
        receipt: VmmMigrationReceipt,
        event: u64,
        displaced: PageLease,
    },
    /// Wave-batched asynchronous (`VmmCopySync::DeferredWave`): copies are
    /// queued on `copy_stream` and `displaced` MUST be attached to a single
    /// wave-end event (or drained via `stream_sync`) before being dropped.
    Queued {
        receipt: VmmMigrationReceipt,
        displaced: PageLease,
    },
}

impl VmmMigrationOutcome {
    #[must_use]
    pub(crate) const fn receipt(&self) -> VmmMigrationReceipt {
        match self {
            Self::Completed { receipt }
            | Self::InFlight { receipt, .. }
            | Self::Queued { receipt, .. } => *receipt,
        }
    }
}

/// Emit one or more [`VmmPlaneCopyOp`]s covering `[src_va, src_va + bytes) ->
/// [dst_va, dst_va + bytes)` on `plane`, splitting whenever either endpoint
/// reaches a `cuMemMap` backing-segment boundary (`DEVICE <-> HOST_NUMA` or
/// adjacent `2 GiB` `HOST_NUMA` chunks).
fn emit_segment_split_copy_ops(
    ops: &mut Vec<VmmPlaneCopyOp>,
    plane_index: usize,
    plane: &VmmPlaneDescriptor,
    mut src_va: u64,
    mut dst_va: u64,
    mut rem: u64,
) -> Result<()> {
    while rem > 0 {
        let src_seg = plane.segment_remaining_bytes(src_va);
        let dst_seg = plane.segment_remaining_bytes(dst_va);
        let chunk = rem.min(src_seg).min(dst_seg);
        ensure!(
            chunk > 0,
            "VMM segment boundary split produced zero-byte chunk on plane {}",
            plane.name
        );
        ops.push(VmmPlaneCopyOp {
            plane_index,
            dst_va,
            src_va,
            bytes: chunk,
            is_pinned_index: plane.pinned_in_vram,
        });
        rem -= chunk;
        if rem > 0 {
            src_va = src_va
                .checked_add(chunk)
                .with_context(|| format!("src VA overflow on plane {}", plane.name))?;
            dst_va = dst_va
                .checked_add(chunk)
                .with_context(|| format!("dst VA overflow on plane {}", plane.name))?;
        }
    }
    Ok(())
}

/// Coalesce adjacent `(src_page + i, dst_page + i)` pairs into contiguous
/// `(src_start, dst_start, run_pages)` runs.
#[must_use]
pub(crate) fn coalesce_page_runs(pairs: &[(u64, u64)]) -> Vec<(u64, u64, u64)> {
    let mut runs = Vec::with_capacity(pairs.len());
    coalesce_page_runs_into(pairs, &mut runs);
    runs
}

/// Validate `(src_page, dst_page)` pairs against `planes` and build a
/// run-coalesced multi-plane copy plan.
pub(crate) fn build_vmm_migration_ops(
    planes: &[VmmPlaneDescriptor],
    page_pairs: &[(u64, u64)],
) -> Result<VmmMigrationCopyPlan> {
    build_vmm_migration_ops_with(planes, page_pairs.len(), page_pairs.iter().copied())
}

#[cfg(test)]
thread_local! {
    static VMM_OVERFLOW_MAP_SPILLS: Cell<usize> = const { Cell::new(0) };
    static VMM_COPY_OPS_POOL_HITS: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn note_vmm_overflow_map_spill() {
    #[cfg(test)]
    VMM_OVERFLOW_MAP_SPILLS.with(|c| c.set(c.get() + 1));
}

#[inline]
fn note_vmm_copy_ops_pool_hit() {
    #[cfg(test)]
    VMM_COPY_OPS_POOL_HITS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn reset_vmm_migrate_alloc_counters() {
    VMM_OVERFLOW_MAP_SPILLS.with(|c| c.set(0));
    VMM_COPY_OPS_POOL_HITS.with(|c| c.set(0));
}

#[cfg(test)]
fn vmm_overflow_map_spills() -> usize {
    VMM_OVERFLOW_MAP_SPILLS.with(Cell::get)
}

#[cfg(test)]
fn vmm_copy_ops_pool_hits() -> usize {
    VMM_COPY_OPS_POOL_HITS.with(Cell::get)
}

/// RAII owner of a [`VmmMigrationCopyPlan`] that recycles its `ops` buffer back
/// into `VMM_MIGRATE_SCRATCH.ops_pool` on drop (both `Ok` and `Err`).
struct PooledCopyPlan(VmmMigrationCopyPlan);

impl std::ops::Deref for PooledCopyPlan {
    type Target = VmmMigrationCopyPlan;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for PooledCopyPlan {
    fn drop(&mut self) {
        let mut ops = std::mem::take(&mut self.0.ops);
        if ops.capacity() == 0 {
            return;
        }
        ops.clear();
        if ops.capacity() > VMM_AUX_RETAIN_CAP {
            ops.shrink_to(VMM_AUX_RETAIN_CAP);
        }
        let _ = VMM_MIGRATE_SCRATCH.try_with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                if ops.capacity() > scratch.ops_pool.capacity() {
                    scratch.ops_pool = ops;
                }
            }
        });
    }
}

/// Iterator-based copy-plan builder: validates and coalesces `page_count`
/// `(src_page, dst_page)` pairs in one pass without materializing an
/// intermediate pair vector, so split `src`/`dst` slices can be planned
/// directly.
fn build_vmm_migration_ops_with<I>(
    planes: &[VmmPlaneDescriptor],
    page_count: usize,
    page_pairs: I,
) -> Result<VmmMigrationCopyPlan>
where
    I: Iterator<Item = (u64, u64)>,
{
    build_vmm_migration_ops_inner(planes, page_count, page_pairs, false)
}

fn build_vmm_migration_ops_pooled<I>(
    planes: &[VmmPlaneDescriptor],
    page_count: usize,
    page_pairs: I,
) -> Result<PooledCopyPlan>
where
    I: Iterator<Item = (u64, u64)>,
{
    build_vmm_migration_ops_inner(planes, page_count, page_pairs, true).map(PooledCopyPlan)
}

fn build_vmm_migration_ops_inner<I>(
    planes: &[VmmPlaneDescriptor],
    page_count: usize,
    page_pairs: I,
    reuse_ops: bool,
) -> Result<VmmMigrationCopyPlan>
where
    I: Iterator<Item = (u64, u64)>,
{
    ensure!(
        !planes.is_empty(),
        "VMM migration requires at least one KV plane"
    );
    if page_count == 0 {
        return Ok(VmmMigrationCopyPlan {
            ops: Vec::new(),
            page_count: 0,
            coalesced_runs: 0,
            pcie_bytes: 0,
            gddr7_d2d_bytes: 0,
        });
    }
    let min_pages = planes.iter().map(|p| p.total_pages).min().unwrap_or(0);
    with_vmm_scratch(|scratch| {
        let g = scratch.next_page_gen();
        let mut overflow: Option<SeededU64Map<u8>> = None;
        let mut max_dense = 0usize;
        let mut min_alias = u64::MAX;
        scratch.runs.clear();
        let mut current_run: Option<(u64, u64, u64)> = None;
        let mut seen_pairs = 0usize;

        for (src, dst) in page_pairs {
            seen_pairs += 1;
            ensure!(
                src < min_pages && dst < min_pages,
                "VMM migration page pair ({src}, {dst}) exceeds mapped plane capacity {min_pages}"
            );
            ensure!(
                src != dst,
                "VMM migration source and destination page must differ (got {src})"
            );
            let src_flags = if src < VMM_DENSE_PAGE_LIMIT as u64 {
                max_dense = max_dense.max(src as usize);
                let prev = scratch.mark_page(src as usize, g, FLAG_SRC);
                ensure!(
                    (prev & FLAG_SRC) == 0,
                    "VMM migration contains duplicate source page {src}"
                );
                prev | FLAG_SRC
            } else {
                let map = overflow.get_or_insert_with(|| {
                    note_vmm_overflow_map_spill();
                    SeededU64Map::default()
                });
                let entry = map.entry(src).or_insert(0);
                ensure!(
                    (*entry & FLAG_SRC) == 0,
                    "VMM migration contains duplicate source page {src}"
                );
                *entry |= FLAG_SRC;
                *entry
            };
            if src_flags == (FLAG_SRC | FLAG_DST) && src < min_alias {
                min_alias = src;
            }

            let dst_flags = if dst < VMM_DENSE_PAGE_LIMIT as u64 {
                max_dense = max_dense.max(dst as usize);
                let prev = scratch.mark_page(dst as usize, g, FLAG_DST);
                ensure!(
                    (prev & FLAG_DST) == 0,
                    "VMM migration contains duplicate destination page {dst}"
                );
                prev | FLAG_DST
            } else {
                let map = overflow.get_or_insert_with(|| {
                    note_vmm_overflow_map_spill();
                    SeededU64Map::default()
                });
                let entry = map.entry(dst).or_insert(0);
                ensure!(
                    (*entry & FLAG_DST) == 0,
                    "VMM migration contains duplicate destination page {dst}"
                );
                *entry |= FLAG_DST;
                *entry
            };
            if dst_flags == (FLAG_SRC | FLAG_DST) && dst < min_alias {
                min_alias = dst;
            }
            if let Some((cur_src, cur_dst, cur_len)) = current_run {
                if cur_src.checked_add(cur_len) == Some(src)
                    && cur_dst.checked_add(cur_len) == Some(dst)
                {
                    current_run = Some((cur_src, cur_dst, cur_len + 1));
                } else {
                    scratch.runs.push((cur_src, cur_dst, cur_len));
                    current_run = Some((src, dst, 1));
                }
            } else {
                current_run = Some((src, dst, 1));
            }
        }
        debug_assert_eq!(seen_pairs, page_count);
        if let Some(run) = current_run {
            scratch.runs.push(run);
        }
        scratch.trim_page_table(max_dense);

        // Destination pages come from a fresh exclusive lease, so they cannot alias
        // live source pages; fail closed if a caller violates that contract.
        if min_alias != u64::MAX {
            bail!("VMM migration destination page {min_alias} aliases an active source page");
        }

        let run_count = scratch.runs.len();
        let needed_ops = planes.len().saturating_mul(run_count);
        let mut ops = if reuse_ops {
            let mut buf = std::mem::take(&mut scratch.ops_pool);
            buf.clear();
            if buf.capacity() >= needed_ops && needed_ops > 0 {
                note_vmm_copy_ops_pool_hit();
            } else {
                buf.reserve(needed_ops);
            }
            buf
        } else {
            Vec::with_capacity(needed_ops)
        };
        let mut pcie_bytes = 0u64;
        let mut gddr7_d2d_bytes = 0u64;

        for (plane_index, plane) in planes.iter().enumerate() {
            ensure!(
                plane.page_bytes > 0,
                "VMM plane {} has zero page_bytes",
                plane.name
            );
            for &(src_start, dst_start, run_pages) in &scratch.runs {
                let bytes = run_pages
                    .checked_mul(plane.page_bytes)
                    .with_context(|| format!("byte length overflow on plane {}", plane.name))?;
                let src_va = plane
                    .va
                    .checked_add(
                        src_start
                            .checked_mul(plane.page_bytes)
                            .with_context(|| format!("src VA overflow on plane {}", plane.name))?,
                    )
                    .with_context(|| format!("src VA overflow on plane {}", plane.name))?;
                let dst_va = plane
                    .va
                    .checked_add(
                        dst_start
                            .checked_mul(plane.page_bytes)
                            .with_context(|| format!("dst VA overflow on plane {}", plane.name))?,
                    )
                    .with_context(|| format!("dst VA overflow on plane {}", plane.name))?;
                if plane.pinned_in_vram {
                    gddr7_d2d_bytes = gddr7_d2d_bytes.saturating_add(bytes);
                } else {
                    pcie_bytes = pcie_bytes.saturating_add(bytes);
                }
                emit_segment_split_copy_ops(&mut ops, plane_index, plane, src_va, dst_va, bytes)?;
            }
        }

        scratch.runs.clear();
        if scratch.runs.capacity() > VMM_AUX_RETAIN_CAP {
            scratch.runs.shrink_to(VMM_AUX_RETAIN_CAP);
        }

        Ok(VmmMigrationCopyPlan {
            ops,
            page_count: seen_pairs,
            coalesced_runs: run_count,
            pcie_bytes,
            gddr7_d2d_bytes,
        })
    })
}

/// Execute a transactional hot/cold VMM tier migration on `lease` for the
/// selected logical `positions`.
///
/// Allocates destination pages strictly in `target_tier`, validates the entire
/// multi-plane copy plan before queuing any DMA, clears any dirty destination
/// pages under the pool's hygiene policy on `stream`, copies every KV plane
/// (GDDR7 D2D for pinned `.index_page`, PCIe copy engine for spilled
/// `.latent_page`), synchronizes via `sync`, and commits the atomic page-ID
/// swap on `lease`.
///
/// Safety guarantees:
/// - In [`VmmCopySync::StreamSync`] mode, the host waits `stream_sync(stream)`
///   before committing and immediately frees the displaced source pages.
/// - In [`VmmCopySync::RecordEvent`] mode, returns
///   [`VmmMigrationOutcome::InFlight`] transferring ownership of `displaced` to
///   the caller (e.g., [`super::vmm_controller::VmmInFlightRetirementQueue`])
///   so displaced source pages are never re-leased while `stream` is still
///   reading them.
/// - On any failure after at least one async DMA operation was queued on
///   `stream`, drains `stream_sync(stream)` before dropping `dst_lease`. If
///   that drain itself fails, `dst_lease` is withheld fail-closed rather than
///   returning destination pages under potentially active DMA back to `pool`.
pub(crate) fn execute_vmm_lease_migration<B: VmmCopyBackend>(
    pool: &PagePool,
    lease: &mut PageLease,
    positions: &[usize],
    target_tier: PageTier,
    planes: &[VmmPlaneDescriptor],
    stream: u64,
    sync: VmmCopySync,
    backend: &mut B,
) -> Result<VmmMigrationOutcome> {
    if positions.is_empty() {
        return Ok(VmmMigrationOutcome::Completed {
            receipt: VmmMigrationReceipt {
                target_tier,
                pages_migrated: 0,
                coalesced_runs: 0,
                copy_ops_issued: 0,
                dirty_dst_pages_cleared: 0,
                pcie_bytes: 0,
                gddr7_d2d_bytes: 0,
            },
        });
    }
    // swap_migrated_pages consumes (and on error drops) the destination.
    // Reject a foreign source before a deferred copy can outlive that lease.
    ensure!(
        lease.belongs_to(pool),
        ember_core::PagePoolError::ForeignLease
    );
    let lease_pages = lease.pages();
    // Pool tier geometry is immutable after construction; read the cached
    // lock-free bounds instead of taking the PagePool mutex for `tier_stats`
    // once per migrated entry on the wave boundary.
    let vram_boundary = pool.vram_boundary() as u64;
    let total_capacity = pool.capacity() as u64;

    // Fast path: live callers always pass strictly ascending `positions`, so a
    // single `prev_pos` comparison proves uniqueness with zero table overhead;
    // unsorted callers fall back lazily to a generation-stamped dense table.
    let mut prev_pos: Option<usize> = None;
    let mut unsorted_at: Option<usize> = None;
    for (idx, &pos) in positions.iter().enumerate() {
        ensure!(
            pos < lease_pages.len(),
            "migration position {pos} out of bounds for {}-page lease",
            lease_pages.len()
        );
        if let Some(prev) = prev_pos {
            if pos == prev {
                bail!("duplicate migration position {pos}");
            }
            if pos < prev {
                unsorted_at = Some(idx);
                break;
            }
        }
        prev_pos = Some(pos);
        let src = lease_pages[pos];
        let src_tier = page_tier_from_bounds(src, vram_boundary, total_capacity)
            .with_context(|| format!("source page {src} out of range for pool"))?;
        ensure!(
            src_tier != target_tier,
            "source page {src} at position {pos} is already resident in {target_tier:?}"
        );
    }
    if let Some(start_idx) = unsorted_at {
        with_vmm_scratch(|scratch| -> Result<()> {
            let g = scratch.next_page_gen();
            let mut overflow: Option<SeededU64Map<()>> = None;
            let mut max_dense = 0usize;
            for &prev_p in &positions[..start_idx] {
                if prev_p < VMM_DENSE_PAGE_LIMIT {
                    max_dense = max_dense.max(prev_p);
                    scratch.mark_page(prev_p, g, FLAG_SRC);
                } else {
                    overflow
                        .get_or_insert_with(SeededU64Map::default)
                        .insert(prev_p as u64, ());
                }
            }
            for &pos in &positions[start_idx..] {
                ensure!(
                    pos < lease_pages.len(),
                    "migration position {pos} out of bounds for {}-page lease",
                    lease_pages.len()
                );
                let fresh = if pos < VMM_DENSE_PAGE_LIMIT {
                    max_dense = max_dense.max(pos);
                    scratch.mark_page(pos, g, FLAG_SRC) == 0
                } else {
                    overflow
                        .get_or_insert_with(SeededU64Map::default)
                        .insert(pos as u64, ())
                        .is_none()
                };
                ensure!(fresh, "duplicate migration position {pos}");
                let src = lease_pages[pos];
                let src_tier = page_tier_from_bounds(src, vram_boundary, total_capacity)
                    .with_context(|| format!("source page {src} out of range for pool"))?;
                ensure!(
                    src_tier != target_tier,
                    "source page {src} at position {pos} is already resident in {target_tier:?}"
                );
            }
            scratch.trim_page_table(max_dense);
            Ok(())
        })?;
    }

    let mut dst_lease = pool
        .lease_in_tier(target_tier, positions.len())
        .with_context(|| {
            format!(
                "failed to allocate {} destination page(s) in {target_tier:?}",
                positions.len()
            )
        })?;

    // Validate the full copy plan BEFORE queuing any async clear or copy so
    // geometry/overflow errors roll back immediately with zero DMA queued.
    let dst_pages = dst_lease.pages();
    let pair_count = positions.len().min(dst_pages.len());
    let copy_plan = build_vmm_migration_ops_pooled(
        planes,
        pair_count,
        positions
            .iter()
            .map(|&pos| lease_pages[pos])
            .zip(dst_pages.iter().copied()),
    )?;

    // Track whether any async DMA has been submitted to `stream` targeting
    // `dst_lease` so rollback fences the stream before releasing `dst_lease`.
    let mut queued_dma = false;
    // `copy_plan.ops` overwrites
    // 100% of every plane of every page in `dst_lease` via `copy_dtod_async`,
    // so issuing per-page `cuMemsetD8Async` beforehand is both redundant and
    // rejected by the CUDA driver on recycled `CU_MEM_LOCATION_TYPE_HOST_NUMA`
    // VMM allocations. Record the dirty destination count for the receipt and
    // mark `dst_lease` cleared strictly AFTER `dma_result` succeeds so a copy
    // failure rollback never clears uncopied dirty pages in `PagePool`.
    let dirty_dst_pages_cleared = dst_lease.clear_list().len();

    let dma_result: Result<()> = (|| {
        for op in &copy_plan.ops {
            let bytes = usize::try_from(op.bytes).context("VMM copy byte count exceeds usize")?;
            backend.copy_dtod_async(stream, op.dst_va, op.src_va, bytes)?;
            queued_dma = true;
        }

        match sync {
            VmmCopySync::StreamSync => backend.stream_sync(stream)?,
            VmmCopySync::RecordEvent(event) => backend.event_record(event, stream)?,
            VmmCopySync::DeferredWave => {}
        }
        Ok(())
    })();

    if let Err(err) = dma_result {
        if queued_dma {
            if let Err(sync_err) = backend.stream_sync(stream) {
                // Fail-closed: queued DMA may still write into `dst_lease`;
                // withhold pages rather than returning them to `PagePool`.
                std::mem::forget(dst_lease);
                return Err(err.context(format!(
                    "VMM rollback stream_sync failed ({sync_err}); destination lease withheld"
                )));
            }
        }
        drop(dst_lease);
        return Err(err);
    }
    if dirty_dst_pages_cleared > 0 {
        dst_lease.mark_cleared();
    }

    let displaced = lease
        .swap_migrated_pages(positions, dst_lease)
        .context("failed to commit atomic VMM page tier swap")?;
    let receipt = VmmMigrationReceipt {
        target_tier,
        pages_migrated: copy_plan.page_count,
        coalesced_runs: copy_plan.coalesced_runs,
        copy_ops_issued: copy_plan.ops.len(),
        dirty_dst_pages_cleared,
        pcie_bytes: copy_plan.pcie_bytes,
        gddr7_d2d_bytes: copy_plan.gddr7_d2d_bytes,
    };

    match sync {
        VmmCopySync::StreamSync => {
            drop(displaced);
            Ok(VmmMigrationOutcome::Completed { receipt })
        }
        VmmCopySync::RecordEvent(event) => Ok(VmmMigrationOutcome::InFlight {
            receipt,
            event,
            displaced,
        }),
        VmmCopySync::DeferredWave => Ok(VmmMigrationOutcome::Queued { receipt, displaced }),
    }
}

/// Policy parameters governing proactive VRAM <-> Host-NUMA VMM tier
/// rebalancing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VmmTierRebalancePolicy {
    pub(crate) demote_high_water_bps: u32,
    pub(crate) demote_urgent_water_bps: u32,
    pub(crate) demote_low_water_bps: u32,
    pub(crate) promote_min_vram_free_bps: u32,
    pub(crate) steady_demote_bytes_per_step: u64,
    pub(crate) max_demote_bytes_per_step: u64,
    pub(crate) max_promote_bytes_per_step: u64,
}

impl Default for VmmTierRebalancePolicy {
    fn default() -> Self {
        Self {
            demote_high_water_bps: DEFAULT_DEMOTE_HIGH_WATER_BPS,
            demote_urgent_water_bps: DEFAULT_DEMOTE_URGENT_WATER_BPS,
            demote_low_water_bps: DEFAULT_DEMOTE_LOW_WATER_BPS,
            promote_min_vram_free_bps: DEFAULT_PROMOTE_MIN_VRAM_FREE_BPS,
            steady_demote_bytes_per_step: DEFAULT_STEADY_DEMOTE_BYTES_PER_STEP,
            max_demote_bytes_per_step: DEFAULT_MAX_DEMOTE_BYTES_PER_STEP,
            max_promote_bytes_per_step: DEFAULT_MAX_PROMOTE_BYTES_PER_STEP,
        }
    }
}

impl VmmTierRebalancePolicy {
    /// Effective per-step demotion byte budget at `vram_used_bps`: paces at
    /// `steady_demote_bytes_per_step.min(max_demote_bytes_per_step)` under
    /// normal pressure (`[demote_high_water_bps, demote_urgent_water_bps)`) and
    /// opens up to the full `max_demote_bytes_per_step` ceiling once VRAM
    /// occupancy reaches `demote_urgent_water_bps`. Always strictly `<= max_demote_bytes_per_step`.
    #[inline]
    #[must_use]
    pub(crate) fn effective_max_demote_bytes_per_step(&self, vram_used_bps: u32) -> u64 {
        if vram_used_bps >= self.demote_urgent_water_bps {
            self.max_demote_bytes_per_step
        } else {
            self.steady_demote_bytes_per_step
                .min(self.max_demote_bytes_per_step)
        }
    }
}

/// Metadata describing one resident prefix checkpoint or live decode lane
/// considered by [`plan_vmm_tier_rebalance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RebalanceCandidate {
    pub(crate) id: u64,
    /// Number of active readers/lanes currently referencing this entry. Only
    /// entries with `active_readers == 0 && !is_live_decode` are eligible for
    /// cold demotion.
    pub(crate) active_readers: usize,
    pub(crate) is_live_decode: bool,
    pub(crate) hit_count: u32,
    pub(crate) last_access_step: u64,
    pub(crate) vram_pages: usize,
    pub(crate) host_vmm_pages: usize,
}

/// One planned tier-migration action for a specific entry/lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RebalanceAction {
    pub(crate) id: u64,
    pub(crate) target_tier: PageTier,
    pub(crate) pages: usize,
    pub(crate) estimated_pcie_bytes: u64,
}

/// Step-level output of [`plan_vmm_tier_rebalance`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VmmRebalanceDecision {
    pub(crate) actions: Vec<RebalanceAction>,
    pub(crate) total_pages: usize,
    pub(crate) estimated_pcie_bytes: u64,
}

/// Compute the active rebalance direction (`HostVmm` demotion or `Vram`
/// promotion) and exact page budget for one watermark step, returning `None`
/// when neither watermark triggers or the per-step budget rounds to zero.
#[must_use]
pub(crate) fn vmm_rebalance_page_budget(
    stats: PagePoolTierStats,
    latent_bytes_per_page: u64,
    policy: VmmTierRebalancePolicy,
) -> Option<(PageTier, usize)> {
    // Live maintenance applies its own credit across peer eviction.
    budget_with_pending_returns(stats, latent_bytes_per_page, policy, || 0)
}

fn budget_with_pending_returns(
    stats: PagePoolTierStats,
    latent_bytes_per_page: u64,
    policy: VmmTierRebalancePolicy,
    pending_vram: impl FnOnce() -> usize,
) -> Option<(PageTier, usize)> {
    if stats.vram_capacity == 0 || stats.host_vmm_capacity == 0 || latent_bytes_per_page == 0 {
        return None;
    }
    let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
    if usable_vram == 0 {
        return None;
    }

    let vram_used_bps =
        ((u128::from(stats.vram_in_use as u64) * 10_000) / u128::from(usable_vram as u64)) as u32;
    let vram_free_bps =
        ((u128::from(stats.vram_free as u64) * 10_000) / u128::from(usable_vram as u64)) as u32;

    if vram_used_bps >= policy.demote_high_water_bps && stats.host_vmm_free > 0 {
        let target_in_use = ((u128::from(usable_vram as u64)
            * u128::from(policy.demote_low_water_bps))
            / 10_000) as usize;
        // Pending D2H sources are still charged to the pool. Discount them
        // from the excess, not from the next wave's transfer budget. They are
        // not allocatable yet, so never add them to promotion headroom.
        let need_pages = stats
            .vram_in_use
            .saturating_sub(target_in_use)
            .saturating_sub(pending_vram());
        let budget_pages = (policy.effective_max_demote_bytes_per_step(vram_used_bps)
            / latent_bytes_per_page) as usize;
        let remaining = need_pages.min(budget_pages).min(stats.host_vmm_free);
        return (remaining > 0).then_some((PageTier::HostVmm, remaining));
    }

    if vram_free_bps >= policy.promote_min_vram_free_bps && stats.host_vmm_in_use > 0 {
        // Round the floor UP: `vram_free_bps` itself truncates the ratio, so a
        // floored page reserve can promote one extra page and leave the pool
        // just below `promote_min_vram_free_bps` (e.g. 30/101 pages = 2970 bps
        // against a 3000 bps floor).
        let reserve_free = (u128::from(usable_vram as u64)
            * u128::from(policy.promote_min_vram_free_bps))
        .div_ceil(10_000) as usize;
        // Strictly preserve at least `reserve_free` VRAM pages free so promotion
        // never drains VRAM below `promote_min_vram_free_bps`, and never plan
        // more promotions than the Host-VMM pages actually in use (symmetric
        // with the demotion branch's `host_vmm_free` cap).
        let headroom = stats.vram_free.saturating_sub(reserve_free);
        let budget_pages = (policy.max_promote_bytes_per_step / latent_bytes_per_page) as usize;
        let remaining = headroom.min(budget_pages).min(stats.host_vmm_in_use);
        return (remaining > 0).then_some((PageTier::Vram, remaining));
    }

    None
}

/// Reverse planned actions into deterministic rank order and truncate them to
/// the exact page budget, attributing PCIe bytes only to the pages taken.
fn finalize_rebalance_actions(
    mut actions: Vec<RebalanceAction>,
    mut remaining: usize,
    latent_bytes_per_page: u64,
) -> VmmRebalanceDecision {
    actions.reverse();
    let mut total_pages = 0usize;
    let mut total_bytes = 0u64;
    let mut keep = 0usize;
    for action in &mut actions {
        if remaining == 0 {
            break;
        }
        let take = action.pages.min(remaining);
        let bytes = (take as u64).saturating_mul(latent_bytes_per_page);
        action.pages = take;
        action.estimated_pcie_bytes = bytes;
        total_pages += take;
        total_bytes = total_bytes.saturating_add(bytes);
        remaining -= take;
        keep += 1;
    }
    actions.truncate(keep);
    VmmRebalanceDecision {
        actions,
        total_pages,
        estimated_pcie_bytes: total_bytes,
    }
}

/// Plan one bounded, deterministic step of proactive cold-prefix demotion
/// (`Vram -> HostVmm`) or hot active-lane promotion (`HostVmm -> Vram`).
///
/// Uses a single-pass bounded top-K max-heap in thread-local scratch (`O(N)`
/// fast rejection with zero full-candidate buffer allocation when the per-step
/// PCIe DMA budget selects a small prefix of `candidates`), preserving exact
/// deterministic stable-sort tie-breaking bit-for-bit.
#[must_use]
pub(crate) fn plan_vmm_tier_rebalance(
    stats: PagePoolTierStats,
    latent_bytes_per_page: u64,
    candidates: &[RebalanceCandidate],
    policy: VmmTierRebalancePolicy,
    pending_vram: impl FnOnce() -> usize,
) -> VmmRebalanceDecision {
    let Some((target_tier, remaining)) =
        budget_with_pending_returns(stats, latent_bytes_per_page, policy, pending_vram)
    else {
        return VmmRebalanceDecision {
            actions: Vec::new(),
            total_pages: 0,
            estimated_pcie_bytes: 0,
        };
    };

    let remaining_u128 = remaining as u128;
    with_vmm_scratch(|scratch| match target_tier {
        PageTier::HostVmm => {
            let heap = &mut scratch.demote_heap;
            heap.clear();
            let mut heap_pages = 0u128;
            for (idx, c) in candidates.iter().enumerate() {
                if c.active_readers != 0 || c.is_live_decode || c.vram_pages == 0 {
                    continue;
                }
                if heap_pages >= remaining_u128 {
                    if let Some(&(w_hits, w_step, w_rev_pages, w_id, w_idx)) = heap.peek() {
                        if c.hit_count > w_hits {
                            continue;
                        }
                        if c.hit_count == w_hits
                            && (c.last_access_step, Reverse(c.vram_pages), c.id, idx)
                                >= (w_step, w_rev_pages, w_id, w_idx)
                        {
                            continue;
                        }
                    }
                }
                heap.push((
                    c.hit_count,
                    c.last_access_step,
                    Reverse(c.vram_pages),
                    c.id,
                    idx,
                ));
                heap_pages += c.vram_pages as u128;
                while let Some(&(_, _, Reverse(wp), _, _)) = heap.peek() {
                    if heap_pages - (wp as u128) >= remaining_u128 {
                        heap_pages -= wp as u128;
                        heap.pop();
                    } else {
                        break;
                    }
                }
            }
            let mut actions = Vec::with_capacity(heap.len());
            while let Some((_, _, Reverse(avail_pages), id, _)) = heap.pop() {
                actions.push(RebalanceAction {
                    id,
                    target_tier: PageTier::HostVmm,
                    pages: avail_pages,
                    estimated_pcie_bytes: 0,
                });
            }
            if heap.capacity() > VMM_AUX_RETAIN_CAP {
                heap.shrink_to(VMM_AUX_RETAIN_CAP);
            }
            finalize_rebalance_actions(actions, remaining, latent_bytes_per_page)
        }
        PageTier::Vram => {
            let heap = &mut scratch.promote_heap;
            heap.clear();
            let mut heap_pages = 0u128;
            for (idx, c) in candidates.iter().enumerate() {
                if !c.is_live_decode || c.host_vmm_pages == 0 {
                    continue;
                }
                if heap_pages >= remaining_u128 {
                    if let Some(&(Reverse(w_hits), Reverse(w_step), w_id, w_idx, _)) = heap.peek() {
                        if c.hit_count < w_hits {
                            continue;
                        }
                        if c.hit_count == w_hits
                            && (Reverse(c.last_access_step), c.id, idx)
                                >= (Reverse(w_step), w_id, w_idx)
                        {
                            continue;
                        }
                    }
                }
                heap.push((
                    Reverse(c.hit_count),
                    Reverse(c.last_access_step),
                    c.id,
                    idx,
                    c.host_vmm_pages,
                ));
                heap_pages += c.host_vmm_pages as u128;
                while let Some(&(_, _, _, _, wp)) = heap.peek() {
                    if heap_pages - (wp as u128) >= remaining_u128 {
                        heap_pages -= wp as u128;
                        heap.pop();
                    } else {
                        break;
                    }
                }
            }
            let mut actions = Vec::with_capacity(heap.len());
            while let Some((_, _, id, _, avail_pages)) = heap.pop() {
                actions.push(RebalanceAction {
                    id,
                    target_tier: PageTier::Vram,
                    pages: avail_pages,
                    estimated_pcie_bytes: 0,
                });
            }
            if heap.capacity() > VMM_AUX_RETAIN_CAP {
                heap.shrink_to(VMM_AUX_RETAIN_CAP);
            }
            finalize_rebalance_actions(actions, remaining, latent_bytes_per_page)
        }
    })
}

/// Bandwidth and promotion parameters for DSA-directed 1-layer-ahead sparse
/// Host-VMM page staging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DsaPrefetchConfig {
    /// Maximum PCIe prefetch time budget per step in microseconds.
    pub(crate) max_prefetch_us: u64,
    /// Effective PCIe H2D bandwidth in GB/s (`28.0` for Super PCIe Gen4 x16).
    pub(crate) pcie_bw_gb_s: f64,
    /// Repeated DSA selections before flagging a Host-VMM page for permanent
    /// VRAM promotion.
    pub(crate) promote_hit_streak: u32,
}

impl Default for DsaPrefetchConfig {
    fn default() -> Self {
        Self {
            max_prefetch_us: DEFAULT_DSA_PREFETCH_MAX_US,
            pcie_bw_gb_s: DEFAULT_PCIE_GEN4_BW_GB_S,
            promote_hit_streak: DEFAULT_DSA_PROMOTE_HIT_STREAK,
        }
    }
}

impl DsaPrefetchConfig {
    #[must_use]
    pub(crate) fn max_prefetch_bytes(&self) -> u64 {
        if self.max_prefetch_us == 0 || self.pcie_bw_gb_s <= 0.0 {
            return 0;
        }
        // GB/s * us = 1e9 * 1e-6 = 1e3 bytes/us.
        (self.pcie_bw_gb_s * 1_000.0 * self.max_prefetch_us as f64) as u64
    }

    #[must_use]
    pub(crate) fn estimate_us(&self, bytes: u64) -> f64 {
        if bytes == 0 || self.pcie_bw_gb_s <= 0.0 {
            return 0.0;
        }
        (bytes as f64) / (self.pcie_bw_gb_s * 1_000.0)
    }
}

/// Pending ring-hit touch recorded during read-only planning and applied on
/// [`DsaStagingRing::commit_sparse_prefetch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HitSlotTouch {
    slot_index: usize,
    host_page_id: u64,
}

/// Pending victim-slot assignment recorded during read-only planning and
/// applied ONLY after [`DsaStagingRing::execute_sparse_prefetch`] succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StagedSlotCommit {
    pub(crate) slot_index: usize,
    pub(crate) host_page_id: u64,
    pub(crate) staging_page_id: u64,
}

/// Output of one DSA-directed 1-layer-ahead sparse Host-VMM prefetch round.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DsaSparsePrefetchPlan {
    /// Step sequence number for which this plan was computed.
    pub(crate) step_id: u64,
    /// Selected pages already resident in GDDR7 VRAM (`page_id < vram_boundary`).
    pub(crate) vram_resident_hits: usize,
    /// Selected Host-VMM pages already warm in the GDDR7 [`DsaStagingRing`] (`0 B` PCIe).
    pub(crate) staging_ring_hits: usize,
    /// Selected Host-VMM pages scheduled for 1-layer-ahead latent-only H2D copy.
    pub(crate) staged_pages: usize,
    /// Selected Host-VMM misses deferred because the per-step latency budget filled.
    pub(crate) skipped_over_budget_pages: usize,
    /// Exact `(host_vmm_page_id, staging_vram_page_id)` mapping for every hit/staged page.
    pub(crate) resolved_staging_slots: Vec<(u64, u64)>,
    /// Coalesced latent-plane-only H2D copy operations (`*.index_page` skipped = `0 B`!).
    pub(crate) latent_copy_ops: Vec<VmmPlaneCopyOp>,
    /// Host-VMM pages whose repeated DSA selection crossed `promote_hit_streak`.
    pub(crate) promote_candidates: Vec<u64>,
    /// Total PCIe bytes scheduled by this sparse prefetch round.
    pub(crate) pcie_prefetch_bytes: u64,
    /// Estimated PCIe transfer duration in microseconds.
    pub(crate) estimated_prefetch_us: f64,
    /// Bytes saved relative to migrating the sequence's full Host-VMM history.
    pub(crate) dense_reload_bytes_avoided: u64,
    hit_touches: Vec<HitSlotTouch>,
    staged_commits: Vec<StagedSlotCommit>,
    next_alloc_cursor: usize,
    /// Set by [`DsaStagingRing::execute_sparse_prefetch`] when a post-error
    /// rollback `stream_sync` failed and the targeted victim slots must be
    /// withheld fail-closed instead of returned to the free pool.
    drain_failed: Cell<bool>,
}

/// Failure marker for a DSA sparse prefetch whose post-error rollback
/// `stream_sync` also failed, so the targeted victim staging slots may
/// still be under active DMA and must be withheld from the free pool.
#[derive(Debug)]
pub(crate) struct DsaPrefetchDrainFailure {
    copy_error: String,
    drain_error: String,
}

impl std::fmt::Display for DsaPrefetchDrainFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DSA sparse prefetch copy failed ({}); rollback stream_sync failed ({}); \
             staged slots withheld",
            self.copy_error, self.drain_error
        )
    }
}

impl std::error::Error for DsaPrefetchDrainFailure {}

#[derive(Debug, Clone, Copy)]
struct StagingSlotEntry {
    staging_page_id: u64,
    resident_host_page: Option<u64>,
    last_touch_step: u64,
    hit_streak: u32,
}

/// Bounded GDDR7 sparse-staging ring holding a tiny hot cache of DSA-selected
/// Host-VMM `.latent_page` slices (`0 B` copied for VRAM pages, `0 B` for
/// `.index_page` which `#2348` already pins in GDDR7).
///
/// Maintains a free-slot bitset (`free_bits`) and a persistent indexed 4-ary
/// min-heap (`lru_heap`) ordered strictly by `(last_touch_step, hit_streak, slot_idx)`.
/// Read-only planning (`plan_sparse_prefetch(&self)`) queries `lru_heap` via
/// best-first implicit-heap traversal in `O((M + H) log(M + H))` without
/// mutating ring state or scanning all `N` slots per miss.
#[derive(Debug)]
pub(crate) struct DsaStagingRing {
    vram_boundary: u64,
    max_staging_page_id: u64,
    slots: Vec<StagingSlotEntry>,
    host_to_slot: SeededU64Map<usize>,
    next_alloc_cursor: usize,
    free_bits: Vec<u64>,
    free_count: usize,
    lru_heap: Vec<u32>,
    slot_heap_pos: Vec<u32>,
}

impl DsaStagingRing {
    /// Construct a staging ring backed by dedicated physical VRAM `staging_page_ids`
    /// (every id must be `< vram_boundary` and unique).
    pub(crate) fn new(vram_boundary: u64, staging_page_ids: &[u64]) -> Result<Self> {
        ensure!(
            !staging_page_ids.is_empty(),
            "DsaStagingRing requires at least one VRAM staging page"
        );
        ensure!(
            u32::try_from(staging_page_ids.len()).is_ok_and(|n| n < HEAP_NONE),
            "DsaStagingRing capacity {} exceeds u32 index limit",
            staging_page_ids.len()
        );
        let mut slots = Vec::with_capacity(staging_page_ids.len());
        let mut max_staging_page_id = 0u64;
        with_vmm_scratch(|scratch| -> Result<()> {
            let g = scratch.next_page_gen();
            let mut overflow: Option<SeededU64Map<()>> = None;
            let mut max_dense = 0usize;
            for &pid in staging_page_ids {
                ensure!(
                    pid < vram_boundary,
                    "staging page {pid} must reside in VRAM (< {vram_boundary})"
                );
                let fresh = if pid < VMM_DENSE_PAGE_LIMIT as u64 {
                    max_dense = max_dense.max(pid as usize);
                    scratch.mark_page(pid as usize, g, FLAG_SRC) == 0
                } else {
                    overflow
                        .get_or_insert_with(SeededU64Map::default)
                        .insert(pid, ())
                        .is_none()
                };
                ensure!(fresh, "duplicate staging page {pid} in DsaStagingRing");
                if pid > max_staging_page_id {
                    max_staging_page_id = pid;
                }
                slots.push(StagingSlotEntry {
                    staging_page_id: pid,
                    resident_host_page: None,
                    last_touch_step: 0,
                    hit_streak: 0,
                });
            }
            scratch.trim_page_table(max_dense);
            Ok(())
        })?;
        let n = slots.len();
        let num_words = n.div_ceil(64);
        let mut free_bits = vec![u64::MAX; num_words];
        let rem_bits = n & 63;
        if rem_bits != 0 {
            free_bits[num_words - 1] = (1u64 << rem_bits) - 1;
        }
        Ok(Self {
            vram_boundary,
            max_staging_page_id,
            slots,
            host_to_slot: SeededU64Map::with_capacity_and_hasher(
                n,
                SeededU64BuildHasher::default(),
            ),
            next_alloc_cursor: 0,
            free_bits,
            free_count: n,
            lru_heap: Vec::with_capacity(n),
            slot_heap_pos: vec![HEAP_NONE; n],
        })
    }

    #[must_use]
    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub(crate) fn resident_count(&self) -> usize {
        self.host_to_slot.len()
    }

    #[inline(always)]
    fn slot_lru_key(&self, slot_idx: u32) -> (u64, u32, u32) {
        let s = &self.slots[slot_idx as usize];
        (s.last_touch_step, s.hit_streak, slot_idx)
    }

    #[inline]
    fn set_free(&mut self, slot_idx: usize) {
        let word = &mut self.free_bits[slot_idx >> 6];
        let mask = 1u64 << (slot_idx & 63);
        if (*word & mask) == 0 {
            *word |= mask;
            self.free_count += 1;
        }
    }

    #[inline]
    fn clear_free(&mut self, slot_idx: usize) {
        let word = &mut self.free_bits[slot_idx >> 6];
        let mask = 1u64 << (slot_idx & 63);
        if (*word & mask) != 0 {
            *word &= !mask;
            self.free_count -= 1;
        }
    }

    #[inline]
    fn heap_sift_up(&mut self, mut pos: usize) -> usize {
        let moved = self.lru_heap[pos];
        let moved_key = self.slot_lru_key(moved);
        while pos > 0 {
            let parent = (pos - 1) >> 2;
            let p_slot = self.lru_heap[parent];
            if moved_key >= self.slot_lru_key(p_slot) {
                break;
            }
            self.lru_heap[pos] = p_slot;
            self.slot_heap_pos[p_slot as usize] = pos as u32;
            pos = parent;
        }
        self.lru_heap[pos] = moved;
        self.slot_heap_pos[moved as usize] = pos as u32;
        pos
    }

    #[inline]
    fn heap_sift_down(&mut self, mut pos: usize) {
        let len = self.lru_heap.len();
        let moved = self.lru_heap[pos];
        let moved_key = self.slot_lru_key(moved);
        loop {
            let first_child = (pos << 2) + 1;
            if first_child >= len {
                break;
            }
            let end_child = (first_child + 4).min(len);
            let mut best_pos = first_child;
            let mut best_slot = self.lru_heap[first_child];
            let mut best_key = self.slot_lru_key(best_slot);
            for c in (first_child + 1)..end_child {
                let c_slot = self.lru_heap[c];
                let c_key = self.slot_lru_key(c_slot);
                if c_key < best_key {
                    best_pos = c;
                    best_slot = c_slot;
                    best_key = c_key;
                }
            }
            if moved_key <= best_key {
                break;
            }
            self.lru_heap[pos] = best_slot;
            self.slot_heap_pos[best_slot as usize] = pos as u32;
            pos = best_pos;
        }
        self.lru_heap[pos] = moved;
        self.slot_heap_pos[moved as usize] = pos as u32;
    }

    #[inline]
    fn heap_insert(&mut self, slot_idx: usize) {
        debug_assert_eq!(self.slot_heap_pos[slot_idx], HEAP_NONE);
        let pos = self.lru_heap.len();
        self.lru_heap.push(slot_idx as u32);
        self.slot_heap_pos[slot_idx] = pos as u32;
        self.heap_sift_up(pos);
    }

    #[inline]
    fn heap_update(&mut self, slot_idx: usize) {
        let pos = self.slot_heap_pos[slot_idx];
        if pos == HEAP_NONE {
            self.heap_insert(slot_idx);
            return;
        }
        let pos = pos as usize;
        let new_pos = self.heap_sift_up(pos);
        if new_pos == pos {
            self.heap_sift_down(pos);
        }
    }

    #[inline]
    fn heap_remove(&mut self, slot_idx: usize) {
        let pos = self.slot_heap_pos[slot_idx];
        if pos == HEAP_NONE {
            return;
        }
        let pos = pos as usize;
        self.slot_heap_pos[slot_idx] = HEAP_NONE;
        let last = self.lru_heap.pop().expect("non-empty lru_heap");
        if pos < self.lru_heap.len() {
            self.lru_heap[pos] = last;
            self.slot_heap_pos[last as usize] = pos as u32;
            let new_pos = self.heap_sift_up(pos);
            if new_pos == pos {
                self.heap_sift_down(pos);
            }
        }
    }

    /// Find the first free slot clockwise from `cursor` that has not been
    /// claimed in the current planning pass (`used_gen[idx] != g`).
    #[inline]
    fn find_next_free_clockwise(&self, cursor: usize, used_gen: &[u32], g: u32) -> Option<usize> {
        let n = self.slots.len();
        if self.free_count == 0 || n == 0 {
            return None;
        }
        let start_word = cursor >> 6;
        let start_bit = cursor & 63;
        let num_words = self.free_bits.len();

        let mut w = self.free_bits[start_word] & (u64::MAX << start_bit);
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let idx = (start_word << 6) + bit;
            if idx < n && used_gen[idx] != g {
                return Some(idx);
            }
            w &= w - 1;
        }
        for wi in (start_word + 1)..num_words {
            let mut w = self.free_bits[wi];
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let idx = (wi << 6) + bit;
                if idx < n && used_gen[idx] != g {
                    return Some(idx);
                }
                w &= w - 1;
            }
        }
        for wi in 0..start_word {
            let mut w = self.free_bits[wi];
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let idx = (wi << 6) + bit;
                if used_gen[idx] != g {
                    return Some(idx);
                }
                w &= w - 1;
            }
        }
        if start_bit > 0 {
            let mut w = self.free_bits[start_word] & ((1u64 << start_bit) - 1);
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let idx = (start_word << 6) + bit;
                if used_gen[idx] != g {
                    return Some(idx);
                }
                w &= w - 1;
            }
        }
        None
    }

    /// O(1) lookup of the dedicated GDDR7 VRAM staging page ID currently
    /// mirroring `host_page_id` in this ring (`None` on ring miss).
    #[inline]
    #[must_use]
    pub(crate) fn lookup_staging_page(&self, host_page_id: u64) -> Option<u64> {
        let &slot_idx = self.host_to_slot.get(&host_page_id)?;
        Some(self.slots[slot_idx].staging_page_id)
    }

    /// Current consecutive DSA selection hit streak for `host_page_id` (`0` on
    /// ring miss).
    #[inline]
    #[must_use]
    pub(crate) fn hit_streak_of(&self, host_page_id: u64) -> u32 {
        self.host_to_slot
            .get(&host_page_id)
            .map_or(0, |&slot_idx| self.slots[slot_idx].hit_streak)
    }

    /// Invalidate a Host-VMM page from the staging ring (e.g. after permanent
    /// promotion to VRAM or sequence eviction).
    pub(crate) fn invalidate_host_page(&mut self, host_page_id: u64) -> bool {
        let Some(slot_idx) = self.host_to_slot.remove(&host_page_id) else {
            return false;
        };
        let slot = &mut self.slots[slot_idx];
        slot.resident_host_page = None;
        slot.last_touch_step = 0;
        slot.hit_streak = 0;
        self.heap_remove(slot_idx);
        self.set_free(slot_idx);
        true
    }

    /// Batch-invalidate a slice of Host-VMM page IDs from the staging ring,
    /// returning the number of resident slots freed.
    pub(crate) fn invalidate_host_pages(&mut self, host_page_ids: &[u64]) -> usize {
        let mut invalidated = 0usize;
        for &pid in host_page_ids {
            if self.invalidate_host_page(pid) {
                invalidated += 1;
            }
        }
        invalidated
    }

    /// Plan a 1-layer-ahead sparse-page-on-demand prefetch batch for one lane's
    /// DSA-selected physical page IDs.
    ///
    /// Strictly read-only (`&self`): validates every staging and selected page
    /// ID against all latent plane capacities up front and does NOT mutate ring
    /// residency until [`Self::commit_sparse_prefetch`] is called after
    /// [`Self::execute_sparse_prefetch`] succeeds.
    ///
    /// - Pages `< vram_boundary` are counted as `vram_resident_hits` (`0 B` PCIe).
    /// - Host-VMM pages already warm in this ring are counted as
    ///   `staging_ring_hits` (`0 B` PCIe) and increment their `hit_streak` upon
    ///   commit.
    /// - Host-VMM misses emit coalesced copy ops strictly for **non-pinned
    ///   latent planes** (`!plane.pinned_in_vram`) up to `config.max_prefetch_bytes()`.
    pub(crate) fn plan_sparse_prefetch(
        &self,
        selected_page_ids: &[u64],
        sequence_host_vmm_pages: usize,
        planes: &[VmmPlaneDescriptor],
        step_id: u64,
        config: DsaPrefetchConfig,
    ) -> Result<DsaSparsePrefetchPlan> {
        let mut latent_plane_count = 0usize;
        let mut min_latent_pages = u64::MAX;
        let mut latent_bytes_per_page = 0u64;
        for plane in planes {
            if plane.pinned_in_vram {
                continue;
            }
            latent_plane_count += 1;
            ensure!(
                plane.page_bytes > 0,
                "DSA sparse prefetch latent plane {} has zero page_bytes",
                plane.name
            );
            if plane.total_pages < min_latent_pages {
                min_latent_pages = plane.total_pages;
            }
            latent_bytes_per_page = latent_bytes_per_page.saturating_add(plane.page_bytes);
        }
        ensure!(
            latent_plane_count > 0,
            "DSA sparse prefetch requires at least one non-pinned latent plane"
        );
        // O(1) fast check on immutable `max_staging_page_id`; only scan on the
        // cold failure path to name the exact first violating staging slot.
        if self.max_staging_page_id >= min_latent_pages {
            for slot in &self.slots {
                ensure!(
                    slot.staging_page_id < min_latent_pages,
                    "DSA staging slot page {} exceeds latent plane capacity {min_latent_pages}",
                    slot.staging_page_id
                );
            }
        }
        ensure!(
            latent_bytes_per_page > 0,
            "latent_bytes_per_page must be positive"
        );
        let max_budget_bytes = config.max_prefetch_bytes();

        with_vmm_scratch(|scratch| {
            scratch.vram_pages.clear();
            scratch.host_pages.clear();
            let mut vram_strictly_asc = true;
            let mut host_strictly_asc = true;
            let mut prev_vram = 0u64;
            let mut prev_host = 0u64;
            let vram_boundary = self.vram_boundary;

            // Validate bounds and split selected pages in a single pass.
            for &pid in selected_page_ids {
                ensure!(
                    pid < min_latent_pages,
                    "DSA selected page {pid} exceeds latent plane capacity {min_latent_pages}"
                );
                if pid < vram_boundary {
                    if !scratch.vram_pages.is_empty() && pid <= prev_vram {
                        vram_strictly_asc = false;
                    }
                    prev_vram = pid;
                    scratch.vram_pages.push(pid);
                } else {
                    if !scratch.host_pages.is_empty() && pid <= prev_host {
                        host_strictly_asc = false;
                    }
                    prev_host = pid;
                    scratch.host_pages.push(pid);
                }
            }

            if !vram_strictly_asc && scratch.vram_pages.len() > 1 {
                scratch.vram_pages.sort_unstable();
                scratch.vram_pages.dedup();
            }
            let vram_resident_hits = scratch.vram_pages.len();

            // Deduplicate Host-VMM candidates in-place while preserving caller
            // priority order (e.g. `DsaWavePrefetcher`'s Interactive QoS and
            // shared-prefix ranking) so per-step PCIe budget and staging-ring
            // capacity always admit highest-priority misses first.
            if !host_strictly_asc && scratch.host_pages.len() > 1 {
                let seen_gen = scratch.next_page_gen();
                let mut overflow: Option<SeededU64Map<()>> = None;
                let mut max_dense = 0usize;
                let mut write = 0usize;
                for read in 0..scratch.host_pages.len() {
                    let pid = scratch.host_pages[read];
                    let fresh = if pid < VMM_DENSE_PAGE_LIMIT as u64 {
                        max_dense = max_dense.max(pid as usize);
                        scratch.mark_page(pid as usize, seen_gen, FLAG_SRC) == 0
                    } else {
                        overflow
                            .get_or_insert_with(SeededU64Map::default)
                            .insert(pid, ())
                            .is_none()
                    };
                    if fresh {
                        scratch.host_pages[write] = pid;
                        write += 1;
                    }
                }
                scratch.host_pages.truncate(write);
                scratch.trim_page_table(max_dense);
            }

            let g = scratch.prepare_used_gen(self.slots.len());
            let mut staging_ring_hits = 0usize;
            let mut resolved_staging_slots = Vec::with_capacity(scratch.host_pages.len());
            let mut promote_candidates = Vec::new();
            let mut hit_touches = Vec::new();
            scratch.misses.clear();

            // Pass 1: record all ring hits first so Pass 2 LRU eviction never displaces
            // another page needed by the very same step.
            for &host_pid in &scratch.host_pages {
                if let Some(&slot_idx) = self.host_to_slot.get(&host_pid) {
                    let slot = &self.slots[slot_idx];
                    scratch.used_gen[slot_idx] = g;
                    let next_streak = slot.hit_streak.saturating_add(1);
                    staging_ring_hits += 1;
                    hit_touches.push(HitSlotTouch {
                        slot_index: slot_idx,
                        host_page_id: host_pid,
                    });
                    resolved_staging_slots.push((host_pid, slot.staging_page_id));
                    if config.promote_hit_streak > 0 && next_streak >= config.promote_hit_streak {
                        promote_candidates.push(host_pid);
                    }
                } else {
                    scratch.misses.push(host_pid);
                }
            }

            // Pass 2: select victim slots for misses within the per-step PCIe latency
            // budget without mutating `self`.
            scratch.staged_pairs.clear();
            let mut staged_commits = Vec::new();
            let mut skipped_over_budget_pages = 0usize;
            let mut pcie_prefetch_bytes = 0u64;
            let mut alloc_cursor = self.next_alloc_cursor;

            if !scratch.misses.is_empty() {
                let n = self.slots.len();
                let mut remaining_free = self.free_count;
                let mut frontier_seeded = false;
                scratch.frontier.clear();
                let heap_len = self.lru_heap.len();
                let total_misses = scratch.misses.len();

                for mi in 0..total_misses {
                    let host_pid = scratch.misses[mi];
                    let next_bytes = pcie_prefetch_bytes.saturating_add(latent_bytes_per_page);
                    if next_bytes > max_budget_bytes {
                        skipped_over_budget_pages += total_misses - mi;
                        break;
                    }
                    let victim = if remaining_free > 0 {
                        if let Some(idx) =
                            self.find_next_free_clockwise(alloc_cursor, &scratch.used_gen, g)
                        {
                            alloc_cursor = (idx + 1) % n;
                            remaining_free -= 1;
                            Some(idx)
                        } else {
                            remaining_free = 0;
                            None
                        }
                    } else {
                        None
                    };

                    let slot_idx = match victim {
                        Some(idx) => idx,
                        None => {
                            if !frontier_seeded {
                                frontier_seeded = true;
                                if heap_len > 0 {
                                    let root_slot = self.lru_heap[0];
                                    let root_key = self.slot_lru_key(root_slot);
                                    if root_key.0 < step_id {
                                        scratch.frontier.push((Reverse(root_key), 0));
                                    }
                                }
                            }
                            let mut picked = None;
                            while let Some((Reverse((_, _, cand_slot)), heap_pos)) =
                                scratch.frontier.pop()
                            {
                                let first_child = ((heap_pos as usize) << 2) + 1;
                                if first_child < heap_len {
                                    let end_child = (first_child + 4).min(heap_len);
                                    for c in first_child..end_child {
                                        let c_slot = self.lru_heap[c];
                                        let c_key = self.slot_lru_key(c_slot);
                                        if c_key.0 < step_id {
                                            scratch.frontier.push((Reverse(c_key), c as u32));
                                        }
                                    }
                                }
                                let idx = cand_slot as usize;
                                if scratch.used_gen[idx] != g {
                                    picked = Some(idx);
                                    break;
                                }
                            }
                            match picked {
                                Some(idx) => idx,
                                None => {
                                    skipped_over_budget_pages += total_misses - mi;
                                    break;
                                }
                            }
                        }
                    };

                    scratch.used_gen[slot_idx] = g;
                    let staging_pid = self.slots[slot_idx].staging_page_id;
                    staged_commits.push(StagedSlotCommit {
                        slot_index: slot_idx,
                        host_page_id: host_pid,
                        staging_page_id: staging_pid,
                    });
                    scratch.staged_pairs.push((host_pid, staging_pid));
                    resolved_staging_slots.push((host_pid, staging_pid));
                    pcie_prefetch_bytes = next_bytes;
                }
            }

            let staged_pages = scratch.staged_pairs.len();
            // Build coalesced latent-only H2D copy ops (`pinned_in_vram` index planes = 0 B!).
            let mut latent_copy_ops = if staged_pages == 0 {
                Vec::new()
            } else {
                coalesce_page_runs_into(&scratch.staged_pairs, &mut scratch.runs);
                Vec::with_capacity(latent_plane_count * scratch.runs.len())
            };
            if staged_pages > 0 {
                for (plane_index, plane) in planes.iter().enumerate() {
                    if plane.pinned_in_vram {
                        continue;
                    }
                    for &(src_start, dst_start, run_pages) in &scratch.runs {
                        ensure!(
                            src_start.saturating_add(run_pages) <= plane.total_pages
                                && dst_start.saturating_add(run_pages) <= plane.total_pages,
                            "DSA sparse prefetch run ({src_start}->{dst_start}, len {run_pages}) \
                             exceeds plane {} capacity {}",
                            plane.name,
                            plane.total_pages
                        );
                        let bytes = run_pages
                            .checked_mul(plane.page_bytes)
                            .context("DSA prefetch byte length overflow")?;
                        let src_va = plane
                            .va
                            .checked_add(
                                src_start
                                    .checked_mul(plane.page_bytes)
                                    .context("DSA prefetch src VA overflow")?,
                            )
                            .context("DSA prefetch src VA overflow")?;
                        let dst_va = plane
                            .va
                            .checked_add(
                                dst_start
                                    .checked_mul(plane.page_bytes)
                                    .context("DSA prefetch dst VA overflow")?,
                            )
                            .context("DSA prefetch dst VA overflow")?;
                        emit_segment_split_copy_ops(
                            &mut latent_copy_ops,
                            plane_index,
                            plane,
                            src_va,
                            dst_va,
                            bytes,
                        )?;
                    }
                }
            }

            scratch.trim_used_and_aux(self.slots.len());

            let dense_full_bytes =
                (sequence_host_vmm_pages as u64).saturating_mul(latent_bytes_per_page);
            let dense_reload_bytes_avoided = dense_full_bytes.saturating_sub(pcie_prefetch_bytes);
            let estimated_prefetch_us = config.estimate_us(pcie_prefetch_bytes);

            Ok(DsaSparsePrefetchPlan {
                step_id,
                vram_resident_hits,
                staging_ring_hits,
                staged_pages,
                skipped_over_budget_pages,
                resolved_staging_slots,
                latent_copy_ops,
                promote_candidates,
                pcie_prefetch_bytes,
                estimated_prefetch_us,
                dense_reload_bytes_avoided,
                hit_touches,
                staged_commits,
                next_alloc_cursor: alloc_cursor,
                drain_failed: Cell::new(false),
            })
        })
    }

    /// Commit hit streaks and newly staged slot residency into the ring ONLY
    /// after [`Self::execute_sparse_prefetch`] has succeeded.
    pub(crate) fn commit_sparse_prefetch(&mut self, plan: &DsaSparsePrefetchPlan) {
        for touch in &plan.hit_touches {
            if let Some(slot) = self.slots.get_mut(touch.slot_index) {
                if slot.resident_host_page == Some(touch.host_page_id) {
                    slot.last_touch_step = plan.step_id;
                    slot.hit_streak = slot.hit_streak.saturating_add(1);
                    self.heap_update(touch.slot_index);
                }
            }
        }
        for commit in &plan.staged_commits {
            if let Some(slot) = self.slots.get_mut(commit.slot_index) {
                let had_resident = if let Some(evicted) = slot.resident_host_page.take() {
                    self.host_to_slot.remove(&evicted);
                    true
                } else {
                    false
                };
                slot.resident_host_page = Some(commit.host_page_id);
                slot.last_touch_step = plan.step_id;
                slot.hit_streak = 1;
                self.host_to_slot
                    .insert(commit.host_page_id, commit.slot_index);
                if had_resident {
                    self.heap_update(commit.slot_index);
                } else {
                    self.clear_free(commit.slot_index);
                    self.heap_insert(commit.slot_index);
                }
            }
        }
        self.next_alloc_cursor = plan.next_alloc_cursor % self.slots.len();
    }

    /// Invalidate any victim staging slots targeted by a failed
    /// [`Self::execute_sparse_prefetch`] so neither partially overwritten old
    /// residents nor incomplete new residents can ever be served as ring hits.
    /// When the rollback `stream_sync` itself failed, withhold the slots from
    /// both the LRU heap and free pool instead of freeing them under possibly
    /// active DMA.
    pub(crate) fn rollback_failed_prefetch(&mut self, plan: &DsaSparsePrefetchPlan) {
        if plan.drain_failed.get() {
            self.withhold_failed_prefetch(plan);
            return;
        }
        for commit in &plan.staged_commits {
            if let Some(slot) = self.slots.get_mut(commit.slot_index) {
                let had_resident = if let Some(evicted) = slot.resident_host_page.take() {
                    self.host_to_slot.remove(&evicted);
                    true
                } else {
                    false
                };
                slot.last_touch_step = 0;
                slot.hit_streak = 0;
                if had_resident {
                    self.heap_remove(commit.slot_index);
                    self.set_free(commit.slot_index);
                }
            }
        }
    }

    /// Remove victim slots from both the LRU heap and free pool so in-flight
    /// DMA from an undrained rollback can never alias a later allocation.
    fn withhold_failed_prefetch(&mut self, plan: &DsaSparsePrefetchPlan) {
        for commit in &plan.staged_commits {
            if let Some(slot) = self.slots.get_mut(commit.slot_index) {
                let had_resident = if let Some(evicted) = slot.resident_host_page.take() {
                    self.host_to_slot.remove(&evicted);
                    true
                } else {
                    false
                };
                slot.last_touch_step = 0;
                slot.hit_streak = 0;
                if had_resident {
                    self.heap_remove(commit.slot_index);
                }
                self.clear_free(commit.slot_index);
            }
        }
    }

    /// Execute the latent-plane-only copies emitted by [`Self::plan_sparse_prefetch`]
    /// on `copy_stream`. If a copy fails after at least one async copy was
    /// queued, drains `stream_sync(copy_stream)` before returning the error.
    /// A failed drain is surfaced as [`DsaPrefetchDrainFailure`] and recorded on
    /// the plan so [`Self::rollback_failed_prefetch`] withholds the victim slots
    /// fail-closed instead of freeing them under potentially active DMA.
    pub(crate) fn execute_sparse_prefetch<B: VmmCopyBackend>(
        plan: &DsaSparsePrefetchPlan,
        copy_stream: u64,
        sync: VmmCopySync,
        backend: &mut B,
    ) -> Result<()> {
        if plan.latent_copy_ops.is_empty() {
            return Ok(());
        }
        let mut queued = false;
        let run_res: Result<()> = (|| {
            for op in &plan.latent_copy_ops {
                let bytes =
                    usize::try_from(op.bytes).context("DSA sparse prefetch copy exceeds usize")?;
                backend.copy_dtod_async(copy_stream, op.dst_va, op.src_va, bytes)?;
                queued = true;
            }
            match sync {
                VmmCopySync::StreamSync => backend.stream_sync(copy_stream)?,
                VmmCopySync::RecordEvent(event) => backend.event_record(event, copy_stream)?,
                VmmCopySync::DeferredWave => {}
            }
            Ok(())
        })();
        if let Err(err) = run_res {
            if queued {
                if let Err(drain_err) = backend.stream_sync(copy_stream) {
                    plan.drain_failed.set(true);
                    return Err(anyhow::Error::new(DsaPrefetchDrainFailure {
                        copy_error: format!("{err:#}"),
                        drain_error: format!("{drain_err:#}"),
                    }));
                }
            }
            return Err(err);
        }
        Ok(())
    }

    /// Transactional plan -> execute -> commit/rollback helper: plans read-only,
    /// issues latent-only copies on `copy_stream`, commits residency ONLY on
    /// `Ok(())`, and invalidates targeted victim slots on error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefetch_and_execute<B: VmmCopyBackend>(
        &mut self,
        selected_page_ids: &[u64],
        sequence_host_vmm_pages: usize,
        planes: &[VmmPlaneDescriptor],
        step_id: u64,
        config: DsaPrefetchConfig,
        copy_stream: u64,
        sync: VmmCopySync,
        backend: &mut B,
    ) -> Result<DsaSparsePrefetchPlan> {
        let plan = self.plan_sparse_prefetch(
            selected_page_ids,
            sequence_host_vmm_pages,
            planes,
            step_id,
            config,
        )?;
        match Self::execute_sparse_prefetch(&plan, copy_stream, sync, backend) {
            Ok(()) => {
                self.commit_sparse_prefetch(&plan);
                Ok(plan)
            }
            Err(err) => {
                self.rollback_failed_prefetch(&plan);
                Err(err)
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ember_core::{KvHygiene, PageAllocPolicy, PageTagCheck};
    use std::collections::BTreeSet;

    /// Byte-exact in-memory VMM mock backend supporting multi-plane VRAM +
    /// Host-NUMA VA spaces, dirty clear verification, event lifecycle, and
    /// fault injection.
    pub(crate) struct MockVmmBackend {
        planes: Vec<(u64, Vec<u8>)>,
        pub(crate) copy_calls: usize,
        pub(crate) synced_streams: Vec<u64>,
        pub(crate) recorded_events: Vec<(u64, u64)>,
        pub(crate) waited_events: Vec<(u64, u64)>,
        pub(crate) synced_events: Vec<u64>,
        pub(crate) destroyed_events: Vec<u64>,
        next_event_id: u64,
        pub(crate) ready_events: BTreeSet<u64>,
        pub(crate) auto_ready_events: bool,
        pub(crate) fail_after_copies: Option<usize>,
        pub(crate) fail_stream_sync: bool,
    }

    impl MockVmmBackend {
        pub(crate) fn new(descriptors: &[VmmPlaneDescriptor]) -> Self {
            let planes = descriptors
                .iter()
                .map(|d| (d.va, vec![0u8; (d.page_bytes * d.total_pages) as usize]))
                .collect();
            Self {
                planes,
                copy_calls: 0,
                synced_streams: Vec::new(),
                recorded_events: Vec::new(),
                waited_events: Vec::new(),
                synced_events: Vec::new(),
                destroyed_events: Vec::new(),
                next_event_id: 1,
                ready_events: BTreeSet::new(),
                auto_ready_events: true,
                fail_after_copies: None,
                fail_stream_sync: false,
            }
        }

        fn locate(&self, va: u64, bytes: usize) -> Option<(usize, usize)> {
            for (idx, (base, buf)) in self.planes.iter().enumerate() {
                if va >= *base {
                    let off = (va - *base) as usize;
                    if off.checked_add(bytes).is_some_and(|end| end <= buf.len()) {
                        return Some((idx, off));
                    }
                }
            }
            None
        }

        pub(crate) fn write_page_pattern(
            &mut self,
            plane_idx: usize,
            page: u64,
            page_bytes: u64,
            seed: u8,
        ) {
            let off = (page * page_bytes) as usize;
            let len = page_bytes as usize;
            for i in 0..len {
                self.planes[plane_idx].1[off + i] = seed.wrapping_add((i % 251) as u8);
            }
        }

        pub(crate) fn page_bytes_slice(
            &self,
            plane_idx: usize,
            page: u64,
            page_bytes: u64,
        ) -> &[u8] {
            let off = (page * page_bytes) as usize;
            &self.planes[plane_idx].1[off..off + page_bytes as usize]
        }
    }

    impl VmmCopyBackend for MockVmmBackend {
        fn copy_dtod_async(
            &mut self,
            _stream: u64,
            dst_va: u64,
            src_va: u64,
            bytes: usize,
        ) -> Result<()> {
            if self
                .fail_after_copies
                .is_some_and(|limit| self.copy_calls >= limit)
            {
                bail!("injected VMM copy failure at call {}", self.copy_calls);
            }
            let (si, soff) = self
                .locate(src_va, bytes)
                .context("mock src VA out of mapped planes")?;
            let (di, doff) = self
                .locate(dst_va, bytes)
                .context("mock dst VA out of mapped planes")?;
            let data = self.planes[si].1[soff..soff + bytes].to_vec();
            self.planes[di].1[doff..doff + bytes].copy_from_slice(&data);
            self.copy_calls += 1;
            Ok(())
        }

        fn event_create_disable_timing(&mut self) -> Result<u64> {
            let id = self.next_event_id;
            self.next_event_id += 1;
            Ok(id)
        }

        fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
            self.recorded_events.push((event, stream));
            if self.auto_ready_events {
                self.ready_events.insert(event);
            } else {
                self.ready_events.remove(&event);
            }
            Ok(())
        }

        fn event_query(&mut self, event: u64) -> Result<bool> {
            Ok(self.ready_events.contains(&event))
        }

        fn event_sync(&mut self, event: u64) -> Result<()> {
            self.synced_events.push(event);
            self.ready_events.insert(event);
            Ok(())
        }

        fn event_destroy(&mut self, event: u64) -> Result<()> {
            self.destroyed_events.push(event);
            self.ready_events.remove(&event);
            Ok(())
        }

        fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
            self.waited_events.push((stream, event));
            Ok(())
        }

        fn stream_sync(&mut self, stream: u64) -> Result<()> {
            if self.fail_stream_sync {
                bail!("injected stream_sync failure on stream {stream}");
            }
            self.synced_streams.push(stream);
            Ok(())
        }
    }

    pub(crate) fn dsv41_mock_planes(total_pages: u64) -> Vec<VmmPlaneDescriptor> {
        let specs = [
            ("layer2.latent_page", 22_656u64, false),
            ("layer2.index_page", 5_824u64, true),
            ("layer8.latent_page", 22_656u64, false),
            ("layer8.index_page", 5_824u64, true),
            ("layer14.latent_page", 22_656u64, false),
            ("layer14.index_page", 5_824u64, true),
            ("layer20.latent_page", 22_656u64, false),
            ("layer20.index_page", 5_824u64, true),
        ];
        let mut va = 0x10_0000_0000u64;
        specs
            .into_iter()
            .map(|(name, page_bytes, pinned_in_vram)| {
                let desc = VmmPlaneDescriptor {
                    name: name.to_string(),
                    va,
                    page_bytes,
                    total_pages,
                    pinned_in_vram,
                    vmm_vram_bytes: 0,
                    vmm_host_chunk_bytes: 0,
                };
                va += (page_bytes * total_pages).div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
                desc
            })
            .collect()
    }

    #[test]
    fn transactional_demote_and_promote_copies_bit_exact_and_coalesces_buddy_runs() {
        // 8-plane DSV4.1 geometry: 90,624 B latent + 23,296 B pinned index = 113,920 B/page.
        let planes = dsv41_mock_planes(64);
        let mut backend = MockVmmBackend::new(&planes);
        let pool = PagePool::with_tiers(24, 40, KvHygiene::ReuseAsync, PageAllocPolicy::Buddy);

        let mut lease = pool.lease(8).unwrap();
        let orig_tag = lease.tag();
        assert_eq!(lease.tier_counts(), (8, 0));

        // Stamp unique deterministic byte patterns across all 8 planes & 8 pages.
        let mut expected: Vec<Vec<Vec<u8>>> = Vec::new();
        for (p_idx, plane) in planes.iter().enumerate() {
            let mut per_page = Vec::new();
            for (i, &page) in lease.pages().iter().enumerate() {
                let seed = ((p_idx * 31 + i * 17 + 7) & 0xFF) as u8;
                backend.write_page_pattern(p_idx, page, plane.page_bytes, seed);
                per_page.push(
                    backend
                        .page_bytes_slice(p_idx, page, plane.page_bytes)
                        .to_vec(),
                );
            }
            expected.push(per_page);
        }

        // Demote all 8 Buddy-contiguous VRAM pages to Host-NUMA VMM in 1 coalesced run/plane!
        let pos_all: Vec<usize> = (0..8).collect();
        let demote_outcome = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &pos_all,
            PageTier::HostVmm,
            &planes,
            7,
            VmmCopySync::RecordEvent(99),
            &mut backend,
        )
        .unwrap();

        let demote_receipt = demote_outcome.receipt();
        let (demote, displaced_vram) = match demote_outcome {
            VmmMigrationOutcome::InFlight {
                receipt,
                event,
                displaced,
            } => {
                assert_eq!(event, 99);
                assert_eq!(receipt, demote_receipt);
                (receipt, displaced)
            }
            other => panic!("expected InFlight outcome for RecordEvent, got {other:?}"),
        };
        assert_eq!(demote.pages_migrated, 8);
        assert_eq!(
            demote.coalesced_runs, 1,
            "Buddy run coalesces 8 pages -> 1 run"
        );
        assert_eq!(
            demote.copy_ops_issued, 8,
            "1 bulk op per plane across 8 planes"
        );
        assert_eq!(demote.pcie_bytes, 8 * 90_624);
        assert_eq!(demote.gddr7_d2d_bytes, 8 * 23_296);
        assert_eq!(backend.recorded_events, vec![(99, 7)]);
        assert_eq!(lease.tier_counts(), (0, 8));
        // While `displaced_vram` is held across event 99, those 8 VRAM pages
        // remain unavailable to concurrent allocators.
        assert_eq!(pool.tier_stats().vram_free, 16);
        assert_eq!(pool.tier_stats().host_vmm_in_use, 8);
        drop(displaced_vram);
        assert_eq!(pool.tier_stats().vram_free, 24);

        // Verify bit-exact bytes in Host-NUMA VMM + intact tag epoch.
        for (p_idx, plane) in planes.iter().enumerate() {
            for (i, &page) in lease.pages().iter().enumerate() {
                assert_eq!(
                    backend.page_bytes_slice(p_idx, page, plane.page_bytes),
                    expected[p_idx][i].as_slice()
                );
            }
        }
        let checks: Vec<PageTagCheck> = lease
            .pages()
            .iter()
            .enumerate()
            .map(|(i, &page)| PageTagCheck {
                row: 0,
                slot: i as i64,
                page,
                expected: orig_tag,
            })
            .collect();
        assert!(pool.verify_all(&checks).is_empty());

        // Promote 4 pages back into VRAM (which are now dirty -> ReuseAsync clears them first!).
        let promote_outcome = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[0, 1, 6, 7],
            PageTier::Vram,
            &planes,
            7,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();
        let promote = match promote_outcome {
            VmmMigrationOutcome::Completed { receipt } => receipt,
            other => panic!("expected Completed outcome for StreamSync, got {other:?}"),
        };
        assert_eq!(promote.pages_migrated, 4);
        assert_eq!(promote.dirty_dst_pages_cleared, 4);
        assert_eq!(promote.pcie_bytes, 4 * 90_624);
        assert_eq!(promote.gddr7_d2d_bytes, 4 * 23_296);
        assert_eq!(backend.synced_streams, vec![7]);
        assert_eq!(lease.tier_counts(), (4, 4));
        for (p_idx, plane) in planes.iter().enumerate() {
            for (i, &page) in lease.pages().iter().enumerate() {
                assert_eq!(
                    backend.page_bytes_slice(p_idx, page, plane.page_bytes),
                    expected[p_idx][i].as_slice()
                );
            }
        }
    }

    #[test]
    fn foreign_lease_is_rejected_before_vmm_allocation_or_dma() {
        let planes = dsv41_mock_planes(8);
        let mut backend = MockVmmBackend::new(&planes);
        let make_pool = || PagePool::with_tiers(4, 4, KvHygiene::Off, PageAllocPolicy::FirstFit);
        let owner = make_pool();
        let foreign = make_pool();
        let mut lease = owner.lease(2).unwrap();
        let before = lease.pages().to_vec();
        let stats = foreign.stats();
        for sync in [
            VmmCopySync::DeferredWave,
            VmmCopySync::RecordEvent(7),
            VmmCopySync::StreamSync,
        ] {
            let err = execute_vmm_lease_migration(
                &foreign,
                &mut lease,
                &[0],
                PageTier::HostVmm,
                &planes,
                1,
                sync,
                &mut backend,
            )
            .unwrap_err();
            assert!(matches!(
                err.downcast_ref::<ember_core::PagePoolError>(),
                Some(ember_core::PagePoolError::ForeignLease)
            ));
            assert_eq!(lease.pages(), before.as_slice());
            assert_eq!(foreign.stats(), stats);
            assert_eq!(backend.copy_calls, 0);
            assert!(backend.recorded_events.is_empty());
            assert!(backend.synced_streams.is_empty());
        }
        let _ = execute_vmm_lease_migration(
            &owner.clone(),
            &mut lease,
            &[0],
            PageTier::HostVmm,
            &planes,
            1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();
        assert_eq!(lease.tier_counts(), (1, 1));
        assert_eq!(backend.synced_streams, [1]);
    }

    #[test]
    fn failed_copy_syncs_stream_before_rollback_and_withholds_on_drain_failure() {
        let planes = dsv41_mock_planes(32);
        let mut backend = MockVmmBackend::new(&planes);
        backend.fail_after_copies = Some(2);
        let pool = PagePool::with_tiers(12, 20, KvHygiene::Off, PageAllocPolicy::FirstFit);

        let mut lease = pool.lease(4).unwrap();
        let before_pages = lease.pages().to_vec();
        let before_stats = pool.tier_stats();

        let err = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[0, 1, 2, 3],
            PageTier::HostVmm,
            &planes,
            1,
            VmmCopySync::RecordEvent(7),
            &mut backend,
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected VMM copy failure"));
        // Stream 1 MUST have been synced before returning `dst_lease` to the pool.
        assert_eq!(backend.synced_streams, vec![1]);
        assert_eq!(lease.pages(), before_pages.as_slice());
        assert_eq!(pool.tier_stats(), before_stats);

        // If the rollback `stream_sync` itself fails after DMA was already
        // queued, `dst_lease` is withheld fail-closed rather than returned.
        backend.copy_calls = 0;
        backend.fail_after_copies = Some(1);
        backend.fail_stream_sync = true;
        let drain_err = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[0, 1],
            PageTier::HostVmm,
            &planes,
            2,
            VmmCopySync::RecordEvent(8),
            &mut backend,
        )
        .unwrap_err();
        assert!(drain_err.to_string().contains("destination lease withheld"));
        assert_eq!(lease.pages(), before_pages.as_slice());
        assert_eq!(
            pool.tier_stats().host_vmm_in_use,
            2,
            "destination pages stay withheld when DMA drain fails"
        );
    }

    #[test]
    fn watermark_rebalancer_demotes_cold_prefixes_and_promotes_hot_active_lanes() {
        let policy = VmmTierRebalancePolicy::default();
        let latent_b = 90_624u64;

        // 92% VRAM used (>= 90% high-water) -> triggers demotion down toward
        // 82%, strictly skipping live decode lanes and reader-pinned prefixes.
        let high_stats = PagePoolTierStats {
            vram_capacity: 1_000,
            vram_in_use: 920,
            vram_free: 80,
            vram_reserved: 0,
            host_vmm_capacity: 4_000,
            host_vmm_in_use: 500,
            host_vmm_free: 3_500,
            host_vmm_reserved: 0,
        };
        let candidates = vec![
            RebalanceCandidate {
                id: 1,
                active_readers: 1,
                is_live_decode: false,
                hit_count: 0,
                last_access_step: 1,
                vram_pages: 100,
                host_vmm_pages: 0,
            },
            RebalanceCandidate {
                id: 2,
                active_readers: 0,
                is_live_decode: true,
                hit_count: 1,
                last_access_step: 2,
                vram_pages: 100,
                host_vmm_pages: 80,
            },
            RebalanceCandidate {
                id: 3,
                active_readers: 0,
                is_live_decode: false,
                hit_count: 5,
                last_access_step: 100,
                vram_pages: 120,
                host_vmm_pages: 0,
            },
            RebalanceCandidate {
                id: 4,
                active_readers: 0,
                is_live_decode: false,
                hit_count: 1,
                last_access_step: 10,
                vram_pages: 120,
                host_vmm_pages: 0,
            },
        ];
        let dec = plan_vmm_tier_rebalance(high_stats, latent_b, &candidates, policy, || 0);
        assert!(dec.estimated_pcie_bytes <= policy.max_demote_bytes_per_step);
        assert_eq!(
            dec.actions[0].id, 4,
            "coldest unreferenced prefix demoted first"
        );
        assert_eq!(dec.actions[0].target_tier, PageTier::HostVmm);
        assert!(dec.actions.iter().all(|a| a.id != 1 && a.id != 2));

        // 40% VRAM free -> promotes hot active decode lane 2 back into VRAM.
        let low_stats = PagePoolTierStats {
            vram_capacity: 1_000,
            vram_in_use: 600,
            vram_free: 400,
            vram_reserved: 0,
            host_vmm_capacity: 4_000,
            host_vmm_in_use: 800,
            host_vmm_free: 3_200,
            host_vmm_reserved: 0,
        };
        let pdec = plan_vmm_tier_rebalance(low_stats, latent_b, &candidates, policy, || 0);
        assert_eq!(pdec.actions.len(), 1);
        assert_eq!(pdec.actions[0].id, 2);
        assert_eq!(pdec.actions[0].target_tier, PageTier::Vram);
        assert_eq!(pdec.actions[0].pages, 80);
        assert!(pdec.estimated_pcie_bytes <= policy.max_promote_bytes_per_step);
    }

    #[test]
    fn dsa_sparse_prefetch_stages_latent_only_and_detects_hot_promotion_crossover() {
        // Simulate a 500k-token sequence (3,907 pages) living in Host-NUMA VMM
        // (`vram_boundary = 128`, total pages = 4,096) with a 64-page GDDR7 staging ring.
        let planes = dsv41_mock_planes(4_096);
        let staging_ids: Vec<u64> = (64..128).collect();
        let mut ring = DsaStagingRing::new(128, &staging_ids).unwrap();
        assert_eq!(ring.capacity(), 64);
        let cfg = DsaPrefetchConfig::default();

        // Step 1: DSA top-k selects 4 hot VRAM pages + 16 Host-VMM pages (including a
        // contiguous 8-page run 1_000..1_008).
        let mut step1_selected: Vec<u64> = vec![2, 5, 10, 12];
        step1_selected.extend(1_000..1_008);
        step1_selected.extend([1_500, 1_501, 2_200, 2_201, 3_100, 3_200, 3_300, 3_400]);

        let p1 = ring
            .plan_sparse_prefetch(&step1_selected, 3_907, &planes, 1, cfg)
            .unwrap();
        assert_eq!(
            ring.resident_count(),
            0,
            "planning alone must not commit residency before DMA executes"
        );
        ring.commit_sparse_prefetch(&p1);
        assert_eq!(ring.resident_count(), 16);
        assert_eq!(p1.vram_resident_hits, 4);
        assert_eq!(p1.staging_ring_hits, 0);
        assert_eq!(p1.staged_pages, 16);
        assert_eq!(p1.skipped_over_budget_pages, 0);
        assert_eq!(p1.pcie_prefetch_bytes, 16 * 90_624);
        // Strictly latent-only ops: ZERO `.index_page` copies!
        assert!(p1.latent_copy_ops.iter().all(|op| !op.is_pinned_index));
        assert!(p1.estimated_prefetch_us < 60.0);
        // Over 99.5% of dense 337.7 MiB (354 MB) full-sequence reload avoided!
        assert!(p1.dense_reload_bytes_avoided > 335 * 1024 * 1024);

        // Steps 2 & 3: re-selecting `1_000..1_004` hits the GDDR7 staging ring (0 B PCIe!)
        // and triggers permanent VRAM promotion recommendation on step 3 (`streak == 3`).
        let p2 = ring
            .plan_sparse_prefetch(&[1_000, 1_001, 1_002, 1_003], 3_907, &planes, 2, cfg)
            .unwrap();
        ring.commit_sparse_prefetch(&p2);
        assert_eq!(p2.staging_ring_hits, 4);
        assert_eq!(p2.staged_pages, 0);
        assert_eq!(p2.pcie_prefetch_bytes, 0);
        assert!(p2.promote_candidates.is_empty());

        let p3 = ring
            .plan_sparse_prefetch(&[1_000, 1_001, 1_002, 1_003], 3_907, &planes, 3, cfg)
            .unwrap();
        ring.commit_sparse_prefetch(&p3);
        assert_eq!(p3.staging_ring_hits, 4);
        assert_eq!(p3.pcie_prefetch_bytes, 0);
        assert_eq!(p3.promote_candidates, vec![1_000, 1_001, 1_002, 1_003]);

        // Executing latent-only copy plan on a small mock verifies exact byte staging.
        let small_planes = dsv41_mock_planes(256);
        let mut mock = MockVmmBackend::new(&small_planes);
        let mut small_ring = DsaStagingRing::new(64, &(32..64).collect::<Vec<_>>()).unwrap();
        for (p_idx, pl) in small_planes.iter().enumerate() {
            mock.write_page_pattern(p_idx, 100, pl.page_bytes, (p_idx as u8) + 41);
        }
        let plan = small_ring
            .prefetch_and_execute(
                &[100],
                128,
                &small_planes,
                1,
                cfg,
                3,
                VmmCopySync::RecordEvent(5),
                &mut mock,
            )
            .unwrap();
        assert_eq!(plan.resolved_staging_slots, vec![(100, 32)]);
        assert_eq!(mock.recorded_events, vec![(5, 3)]);
        assert_eq!(small_ring.resident_count(), 1);
        for (p_idx, pl) in small_planes.iter().enumerate() {
            if pl.pinned_in_vram {
                // Index plane was NOT touched by sparse prefetch (remains zero in mock).
                assert!(mock
                    .page_bytes_slice(p_idx, 32, pl.page_bytes)
                    .iter()
                    .all(|&b| b == 0));
            } else {
                // Latent plane bytes arrived bit-exact in staging slot 32.
                assert_eq!(
                    mock.page_bytes_slice(p_idx, 32, pl.page_bytes),
                    mock.page_bytes_slice(p_idx, 100, pl.page_bytes)
                );
            }
        }
        assert!(small_ring.invalidate_host_page(100));
        assert_eq!(small_ring.resident_count(), 0);
    }

    #[test]
    fn watermark_rebalancer_strictly_respects_promote_min_vram_free_floor() {
        let policy = VmmTierRebalancePolicy::default(); // promote_min_vram_free_bps = 2000 (20%)
        let latent_b = 90_624u64;
        let candidates = vec![RebalanceCandidate {
            id: 1,
            active_readers: 0,
            is_live_decode: true,
            hit_count: 10,
            last_access_step: 50,
            vram_pages: 100,
            host_vmm_pages: 50,
        }];

        // Exactly at the 30% floor (300 free of 1000) -> 0 pages promoted.
        let at_floor = PagePoolTierStats {
            vram_capacity: 1_000,
            vram_in_use: 700,
            vram_free: 300,
            vram_reserved: 0,
            host_vmm_capacity: 4_000,
            host_vmm_in_use: 200,
            host_vmm_free: 3_800,
            host_vmm_reserved: 0,
        };
        let dec_floor = plan_vmm_tier_rebalance(at_floor, latent_b, &candidates, policy, || 0);
        assert_eq!(dec_floor.total_pages, 0);

        // 31.5% free (315 free of 1000) -> promotes at most 15 pages so free
        // VRAM never drops below the 300-page (30%) floor.
        let just_above = PagePoolTierStats {
            vram_in_use: 685,
            vram_free: 315,
            ..at_floor
        };
        let dec_above = plan_vmm_tier_rebalance(just_above, latent_b, &candidates, policy, || 0);
        assert_eq!(dec_above.total_pages, 15);
        assert_eq!(dec_above.actions[0].target_tier, PageTier::Vram);
    }

    #[test]
    fn promotion_floor_rounds_up_so_free_bps_never_drops_below_min() {
        let policy = VmmTierRebalancePolicy {
            promote_min_vram_free_bps: 3_000,
            ..VmmTierRebalancePolicy::default()
        };
        let candidates = vec![RebalanceCandidate {
            id: 1,
            active_readers: 0,
            is_live_decode: true,
            hit_count: 1,
            last_access_step: 1,
            vram_pages: 0,
            host_vmm_pages: 10,
        }];
        let stats = PagePoolTierStats {
            vram_capacity: 101,
            vram_in_use: 70,
            vram_free: 31,
            vram_reserved: 0,
            host_vmm_capacity: 101,
            host_vmm_in_use: 10,
            host_vmm_free: 91,
            host_vmm_reserved: 0,
        };
        // 31/101 pages is 3069 bps, just above the 3000 bps floor, but promoting
        // even one page leaves 30/101 = 2970 bps below the floor.
        assert_eq!(vmm_rebalance_page_budget(stats, 1, policy), None);
        let decision = plan_vmm_tier_rebalance(stats, 1, &candidates, policy, || 0);
        assert_eq!(decision.total_pages, 0);

        // 32/101 pages gives exactly one page of headroom above the rounded-up
        // 31-page floor (leaving 31/101 = 3069 bps >= 3000 bps).
        let one_headroom = PagePoolTierStats {
            vram_in_use: 69,
            vram_free: 32,
            ..stats
        };
        let decision = plan_vmm_tier_rebalance(one_headroom, 1, &candidates, policy, || 0);
        assert_eq!(decision.total_pages, 1);
        assert_eq!(decision.actions[0].target_tier, PageTier::Vram);
    }

    #[test]
    fn promotion_page_budget_capped_by_host_vmm_in_use() {
        let policy = VmmTierRebalancePolicy::default();
        let stats = PagePoolTierStats {
            vram_capacity: 1_000,
            vram_in_use: 100,
            vram_free: 900,
            vram_reserved: 0,
            host_vmm_capacity: 1_000,
            host_vmm_in_use: 7,
            host_vmm_free: 993,
            host_vmm_reserved: 0,
        };
        assert_eq!(
            vmm_rebalance_page_budget(stats, 1024, policy),
            Some((PageTier::Vram, 7))
        );
    }

    #[test]
    fn coalesce_page_runs_does_not_merge_across_u64_overflow() {
        let pairs: [(u64, u64); 2] = [(u64::MAX, 0), (u64::MAX, 1)];
        let expected = vec![(u64::MAX, 0u64, 1u64), (u64::MAX, 1u64, 1u64)];
        assert_eq!(coalesce_page_runs(&pairs), expected);
        let mut runs = Vec::new();
        coalesce_page_runs_into(&pairs, &mut runs);
        assert_eq!(runs, expected);
    }

    #[test]
    fn dsa_staging_ring_validation_error_never_mutates_state() {
        let planes = dsv41_mock_planes(256);
        let mut ring = DsaStagingRing::new(64, &(32..40).collect::<Vec<_>>()).unwrap();
        let cfg = DsaPrefetchConfig::default();

        // Seed page 100 as resident with streak 1.
        let seed = ring
            .plan_sparse_prefetch(&[100], 128, &planes, 1, cfg)
            .unwrap();
        ring.commit_sparse_prefetch(&seed);
        assert_eq!(ring.resident_count(), 1);

        // Include one out-of-range selected page (999 >= 256) alongside valid
        // hit 100 and valid miss 101: planning must fail WITHOUT mutating the
        // ring or incrementing hit_streak.
        let err = ring
            .plan_sparse_prefetch(&[100, 101, 999], 128, &planes, 2, cfg)
            .unwrap_err();
        assert!(err.to_string().contains("exceeds latent plane capacity"));
        assert_eq!(ring.resident_count(), 1);

        // Subsequent valid step sees streak 2 (not 3), proving hit_streak was
        // untouched by the failed call.
        let next = ring
            .plan_sparse_prefetch(&[100], 128, &planes, 2, cfg)
            .unwrap();
        assert_eq!(next.staging_ring_hits, 1);
        assert!(next.promote_candidates.is_empty());

        // Oversized staging slot ID also rejected cleanly before mutating state.
        let tiny_planes = dsv41_mock_planes(36);
        let slot_err = ring
            .plan_sparse_prefetch(&[20], 4, &tiny_planes, 3, cfg)
            .unwrap_err();
        assert!(slot_err
            .to_string()
            .contains("DSA staging slot page 36 exceeds latent plane capacity 36"));
        assert_eq!(ring.resident_count(), 1);
    }

    #[test]
    fn dsa_staging_ring_two_phase_commit_and_rollback_prevents_stale_hits() {
        let planes = dsv41_mock_planes(256);
        let mut mock = MockVmmBackend::new(&planes);
        // Single-slot ring so second prefetch must evict the first resident.
        let mut ring = DsaStagingRing::new(64, &[32]).unwrap();
        let cfg = DsaPrefetchConfig::default();

        // Step 1 succeeds: page 100 is committed in slot 32.
        for (p_idx, pl) in planes.iter().enumerate() {
            mock.write_page_pattern(p_idx, 100, pl.page_bytes, 11);
            mock.write_page_pattern(p_idx, 101, pl.page_bytes, 22);
        }
        ring.prefetch_and_execute(
            &[100],
            128,
            &planes,
            1,
            cfg,
            4,
            VmmCopySync::StreamSync,
            &mut mock,
        )
        .unwrap();
        assert_eq!(ring.resident_count(), 1);

        // Step 2 injects a mid-copy failure while evicting page 100 to stage 101.
        // Slot 32 may hold partial bytes: rollback must invalidate slot 32 so
        // NEITHER 100 NOR 101 reports a bogus ring hit on step 3.
        mock.copy_calls = 0;
        mock.fail_after_copies = Some(2);
        let err = ring
            .prefetch_and_execute(
                &[101],
                128,
                &planes,
                2,
                cfg,
                4,
                VmmCopySync::RecordEvent(12),
                &mut mock,
            )
            .unwrap_err();
        assert!(err.to_string().contains("injected VMM copy failure"));
        assert_eq!(
            ring.resident_count(),
            0,
            "failed prefetch must roll back overwritten victim slot"
        );
        assert!(
            mock.synced_streams.contains(&4),
            "failed async prefetch must sync copy_stream"
        );

        // Step 3 retries 101 after clearing fault: sees 0 bogus hits and copies cleanly.
        mock.fail_after_copies = None;
        let retry = ring
            .prefetch_and_execute(
                &[101],
                128,
                &planes,
                3,
                cfg,
                4,
                VmmCopySync::StreamSync,
                &mut mock,
            )
            .unwrap();
        assert_eq!(retry.staging_ring_hits, 0);
        assert_eq!(retry.staged_pages, 1);
        assert_eq!(ring.resident_count(), 1);
    }

    #[test]
    fn dsa_failed_prefetch_drain_failure_withholds_victim_slots() {
        let planes = dsv41_mock_planes(256);
        let mut mock = MockVmmBackend::new(&planes);
        let mut ring = DsaStagingRing::new(64, &[32]).unwrap();
        let cfg = DsaPrefetchConfig::default();
        ring.prefetch_and_execute(
            &[100],
            128,
            &planes,
            1,
            cfg,
            4,
            VmmCopySync::StreamSync,
            &mut mock,
        )
        .unwrap();
        assert_eq!(ring.resident_count(), 1);
        assert_eq!(ring.free_count, 0);

        mock.copy_calls = 0;
        mock.fail_after_copies = Some(1);
        mock.fail_stream_sync = true;
        let err = ring
            .prefetch_and_execute(
                &[101],
                128,
                &planes,
                2,
                cfg,
                4,
                VmmCopySync::RecordEvent(9),
                &mut mock,
            )
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("injected VMM copy failure"),
            "unexpected error: {msg}"
        );
        assert!(
            msg.contains("rollback stream_sync failed"),
            "drain failure must surface: {msg}"
        );
        assert!(err.downcast_ref::<DsaPrefetchDrainFailure>().is_some());
        assert_eq!(ring.resident_count(), 0);
        assert_eq!(
            ring.free_count, 0,
            "victim slot must be withheld, not returned to the free pool"
        );

        mock.fail_after_copies = None;
        mock.fail_stream_sync = false;
        let retry = ring
            .prefetch_and_execute(
                &[101],
                128,
                &planes,
                3,
                cfg,
                4,
                VmmCopySync::StreamSync,
                &mut mock,
            )
            .unwrap();
        assert_eq!(retry.skipped_over_budget_pages, 1);
        assert_eq!(ring.resident_count(), 0);
    }

    #[test]
    fn two_tier_vmm_plan_descriptors_bridge_into_migrator_and_dsa_prefetch() {
        use super::super::layout::PlaneEntry;
        use super::super::vmm_tier::{plan_two_tier_vmm_extension, HostVmmTierConfig};

        const GRAN: u64 = 2 * 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut entries = Vec::new();
        let mut va = 0x2000_0000_0000u64;
        for layer in 0..4u32 {
            let latent_decl = 2 * GIB;
            entries.push(PlaneEntry {
                name: format!("l{layer}.latent_page"),
                va,
                size: 128 * 1024 * 1024,
                declared: latent_decl,
                unit_bytes: 90_624,
                maps: true,
            });
            va += latent_decl;
            let index_decl = 512 * 1024 * 1024;
            entries.push(PlaneEntry {
                name: format!("l{layer}.index_page"),
                va,
                size: 32 * 1024 * 1024,
                declared: index_decl,
                unit_bytes: 23_296,
                maps: true,
            });
            va += index_decl;
        }
        let vram_budget: u64 = entries.iter().map(|e| e.size).sum();
        let cfg = HostVmmTierConfig {
            host_budget_bytes: 2 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: 2_500,
        };
        let tier_plan = plan_two_tier_vmm_extension(&entries, vram_budget, 16_384, cfg, GRAN)
            .unwrap()
            .expect("two-tier VMM plan must be produced");
        let descs = tier_plan.plane_descriptors();
        assert_eq!(descs.len(), 8);
        assert_eq!(descs.iter().filter(|d| d.pinned_in_vram).count(), 4);
        assert_eq!(descs.iter().filter(|d| !d.pinned_in_vram).count(), 4);

        // Migration plan separates pinned D2D index bytes from PCIe latent bytes
        // and splits any page straddling the `DEVICE | HOST_NUMA` `cuMemMap` boundary
        // so no single `cuMemcpyDtoDAsync` spans two allocation handles.
        let pairs = vec![
            (0u64, tier_plan.vram_pages),
            (1u64, tier_plan.vram_pages + 1),
        ];
        let copy_plan = build_vmm_migration_ops(&descs, &pairs).unwrap();
        assert_eq!(copy_plan.pcie_bytes, 2 * 4 * 90_624);
        assert_eq!(copy_plan.gddr7_d2d_bytes, 2 * 4 * 23_296);
        assert!(copy_plan.ops.len() >= 8);
        assert_eq!(
            copy_plan.ops.iter().map(|op| op.bytes).sum::<u64>(),
            copy_plan.pcie_bytes + copy_plan.gddr7_d2d_bytes
        );
        for op in &copy_plan.ops {
            let desc = &descs[op.plane_index];
            assert!(
                op.bytes <= desc.segment_remaining_bytes(op.src_va),
                "src copy op crosses cuMemMap boundary on {}",
                desc.name
            );
            assert!(
                op.bytes <= desc.segment_remaining_bytes(op.dst_va),
                "dst copy op crosses cuMemMap boundary on {}",
                desc.name
            );
        }

        // DSA sparse prefetch skips all 4 pinned index planes and stages only latent planes,
        // splitting any straddling Host-VMM source page cleanly at cuMemMap boundaries.
        let staging_ids: Vec<u64> = (0..16).collect();
        let mut ring = DsaStagingRing::new(tier_plan.vram_pages, &staging_ids).unwrap();
        let pf = ring
            .plan_sparse_prefetch(
                &[tier_plan.vram_pages, tier_plan.vram_pages + 1],
                tier_plan.host_vmm_pages as usize,
                &descs,
                1,
                DsaPrefetchConfig::default(),
            )
            .unwrap();
        ring.commit_sparse_prefetch(&pf);
        assert_eq!(pf.staged_pages, 2);
        assert_eq!(pf.pcie_prefetch_bytes, 2 * 4 * 90_624);
        assert!(pf.latent_copy_ops.iter().all(|op| !op.is_pinned_index));
        assert_eq!(
            pf.latent_copy_ops.iter().map(|op| op.bytes).sum::<u64>(),
            pf.pcie_prefetch_bytes
        );
        for op in &pf.latent_copy_ops {
            let desc = &descs[op.plane_index];
            assert!(op.bytes <= desc.segment_remaining_bytes(op.src_va));
            assert!(op.bytes <= desc.segment_remaining_bytes(op.dst_va));
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for DSV4.1 500k-context DSA sparse prefetch planning"]
    fn bench_dsa_sparse_prefetch_500k_dsv41() {
        let planes = dsv41_mock_planes(8_192);
        let staging_ids: Vec<u64> = (256..768).collect();
        let mut ring = DsaStagingRing::new(1_024, &staging_ids).unwrap();
        let cfg = DsaPrefetchConfig::default();

        let iters = 2_000usize;
        let t0 = std::time::Instant::now();
        let mut total_pcie = 0u64;
        let mut total_avoided = 0u64;
        let mut total_hits = 0usize;
        for step in 1..=iters {
            // 64 DSA-selected Host-VMM pages per step with 75% temporal locality.
            let base = 2_000 + ((step / 4) as u64 * 16) % 4_000;
            let selected: Vec<u64> = (0..64).map(|i| base + i).collect();
            let p = ring
                .plan_sparse_prefetch(&selected, 3_907, &planes, step as u64, cfg)
                .unwrap();
            ring.commit_sparse_prefetch(&p);
            total_pcie += p.pcie_prefetch_bytes;
            total_avoided += p.dense_reload_bytes_avoided;
            total_hits += p.staging_ring_hits;
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let us_per_step = elapsed_us / iters as f64;
        let avg_pcie_kib = (total_pcie as f64 / iters as f64) / 1024.0;
        let avg_avoided_mib = (total_avoided as f64 / iters as f64) / (1024.0 * 1024.0);
        println!(
            "DSA sparse prefetch 500k DSV4.1 ({iters} steps): {us_per_step:.2} us/step, \
             avg PCIe={avg_pcie_kib:.1} KiB/step, avoided={avg_avoided_mib:.1} MiB/step, \
             ring_hits={total_hits}"
        );
    }

    #[test]
    #[ignore = "CPU release microbenchmark suite for VMM migration and DSA staging ring"]
    fn bench_vmm_migrate_suite() {
        fn mix(h: u64, v: u64) -> u64 {
            let z = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z ^ (z >> 32)
        }

        // 1. dsa_ring512_sel64_steady (2000 steps)
        {
            let planes = dsv41_mock_planes(8_192);
            let staging_ids: Vec<u64> = (256..768).collect();
            let cfg = DsaPrefetchConfig::default();
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ring = DsaStagingRing::new(1_024, &staging_ids).unwrap();
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for step in 1..=2_000u64 {
                    let base = 2_000 + ((step / 4) * 16) % 4_000;
                    let selected: Vec<u64> = (0..64).map(|i| base + i).collect();
                    let p = ring
                        .plan_sparse_prefetch(&selected, 3_907, &planes, step, cfg)
                        .unwrap();
                    ring.commit_sparse_prefetch(&p);
                    ck = mix(ck, p.pcie_prefetch_bytes);
                    ck = mix(ck, p.staging_ring_hits as u64);
                    ck = mix(ck, p.staged_pages as u64);
                    for &(hp, sp) in &p.resolved_staging_slots {
                        ck = mix(mix(ck, hp), sp);
                    }
                    for &pc in &p.promote_candidates {
                        ck = mix(ck, pc);
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 2_000.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH dsa_ring512_sel64_steady: median={:.3} us/step runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 2. dsa_ring4096_sel128_churn (500 steps, 50% miss steady LRU churn)
        {
            let planes = dsv41_mock_planes(65_536);
            let staging_ids: Vec<u64> = (0..4_096).collect();
            let cfg = DsaPrefetchConfig {
                max_prefetch_us: 2_000, // allow up to ~56 MiB (~600 pages) so all misses stage
                ..Default::default()
            };
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ring = DsaStagingRing::new(4_096, &staging_ids).unwrap();
                // Pre-fill all 4096 slots
                for chunk in 0..32u64 {
                    let sel: Vec<u64> = (0..128).map(|i| 4_096 + chunk * 128 + i).collect();
                    let p = ring
                        .plan_sparse_prefetch(&sel, 32_768, &planes, chunk + 1, cfg)
                        .unwrap();
                    ring.commit_sparse_prefetch(&p);
                }
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for step in 0..500u64 {
                    let mut sel = Vec::with_capacity(128);
                    // 64 hits + 64 misses
                    let hit_base = 4_096 + ((step * 17) % 3_900);
                    for i in 0..64u64 {
                        sel.push(hit_base + i);
                    }
                    let miss_base = 10_000 + step * 64;
                    for i in 0..64u64 {
                        sel.push(miss_base + i);
                    }
                    let p = ring
                        .plan_sparse_prefetch(&sel, 32_768, &planes, 100 + step, cfg)
                        .unwrap();
                    ring.commit_sparse_prefetch(&p);
                    ck = mix(ck, p.pcie_prefetch_bytes);
                    ck = mix(ck, p.staging_ring_hits as u64);
                    ck = mix(ck, p.staged_pages as u64);
                    for &(hp, sp) in &p.resolved_staging_slots {
                        ck = mix(mix(ck, hp), sp);
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 500.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH dsa_ring4096_sel128_churn: median={:.3} us/step runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 3. dsa_ring16384_sel128_churn (100 steps, 50% miss steady LRU churn)
        {
            let planes = dsv41_mock_planes(65_536);
            let staging_ids: Vec<u64> = (0..16_384).collect();
            let cfg = DsaPrefetchConfig {
                max_prefetch_us: 2_000,
                ..Default::default()
            };
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ring = DsaStagingRing::new(16_384, &staging_ids).unwrap();
                for chunk in 0..64u64 {
                    let sel: Vec<u64> = (0..256).map(|i| 16_384 + chunk * 256 + i).collect();
                    let p = ring
                        .plan_sparse_prefetch(&sel, 40_000, &planes, chunk + 1, cfg)
                        .unwrap();
                    ring.commit_sparse_prefetch(&p);
                }
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for step in 0..100u64 {
                    let mut sel = Vec::with_capacity(128);
                    let hit_base = 16_384 + ((step * 37) % 15_000);
                    for i in 0..64u64 {
                        sel.push(hit_base + i);
                    }
                    let miss_base = 40_000 + step * 64;
                    for i in 0..64u64 {
                        sel.push(miss_base + i);
                    }
                    let p = ring
                        .plan_sparse_prefetch(&sel, 40_000, &planes, 200 + step, cfg)
                        .unwrap();
                    ring.commit_sparse_prefetch(&p);
                    ck = mix(ck, p.pcie_prefetch_bytes);
                    ck = mix(ck, p.staging_ring_hits as u64);
                    ck = mix(ck, p.staged_pages as u64);
                    for &(hp, sp) in &p.resolved_staging_slots {
                        ck = mix(mix(ck, hp), sp);
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH dsa_ring16384_sel128_churn: median={:.3} us/step runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 4. dsa_ring4096_all_hits (1000 steps, 128 hits/step)
        {
            let planes = dsv41_mock_planes(65_536);
            let staging_ids: Vec<u64> = (0..4_096).collect();
            let cfg = DsaPrefetchConfig {
                max_prefetch_us: 2_000,
                ..Default::default()
            };
            let mut ring = DsaStagingRing::new(4_096, &staging_ids).unwrap();
            for chunk in 0..32u64 {
                let sel: Vec<u64> = (0..128).map(|i| 4_096 + chunk * 128 + i).collect();
                let p = ring
                    .plan_sparse_prefetch(&sel, 32_768, &planes, chunk + 1, cfg)
                    .unwrap();
                ring.commit_sparse_prefetch(&p);
            }
            let sel: Vec<u64> = (0..128u64).map(|i| 4_096 + i * 29).collect();
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for step in 0..1_000u64 {
                    let p = ring
                        .plan_sparse_prefetch(&sel, 32_768, &planes, 100 + step, cfg)
                        .unwrap();
                    ring.commit_sparse_prefetch(&p);
                    ck = mix(ck, p.staging_ring_hits as u64);
                    ck = mix(ck, p.promote_candidates.len() as u64);
                    for &(hp, sp) in &p.resolved_staging_slots {
                        ck = mix(mix(ck, hp), sp);
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 1_000.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH dsa_ring4096_all_hits: median={:.3} us/step runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 5. build_ops_256pages_8planes (1000 iters)
        {
            let planes = dsv41_mock_planes(8_192);
            let pairs: Vec<(u64, u64)> = (0..256u64)
                .map(|i| (100 + (i / 8) * 16 + (i % 8), 4_096 + i))
                .collect();
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _ in 0..1_000 {
                    let plan = build_vmm_migration_ops(&planes, &pairs).unwrap();
                    ck = mix(ck, plan.ops.len() as u64);
                    ck = mix(ck, plan.pcie_bytes);
                    ck = mix(ck, plan.gddr7_d2d_bytes);
                    ck = mix(ck, plan.ops.last().map_or(0, |o| o.dst_va ^ o.src_va));
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 1_000.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH build_ops_256pages_8planes: median={:.3} us/op runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 6. plan_rebalance_4096cands (500 iters)
        {
            let stats = PagePoolTierStats {
                vram_capacity: 16_384,
                vram_in_use: 14_000,
                vram_free: 2_384,
                vram_reserved: 0,
                host_vmm_capacity: 65_536,
                host_vmm_in_use: 8_000,
                host_vmm_free: 57_536,
                host_vmm_reserved: 0,
            };
            let policy = VmmTierRebalancePolicy::default();
            let cands: Vec<RebalanceCandidate> = (0..4_096u64)
                .map(|i| RebalanceCandidate {
                    id: i,
                    active_readers: usize::from(i % 17 == 0),
                    is_live_decode: i % 13 == 0,
                    hit_count: ((i.wrapping_mul(2654435761)) % 32) as u32,
                    last_access_step: (i.wrapping_mul(11400714819323198485)) % 10_000,
                    vram_pages: ((i % 16) + 1) as usize,
                    host_vmm_pages: 0,
                })
                .collect();
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _ in 0..500 {
                    let dec = plan_vmm_tier_rebalance(stats, 90_624, &cands, policy, || 0);
                    ck = mix(ck, dec.total_pages as u64);
                    ck = mix(ck, dec.estimated_pcie_bytes);
                    for a in &dec.actions {
                        ck = mix(mix(ck, a.id), a.pages as u64);
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 500.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH plan_rebalance_4096cands: median={:.3} us/op runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }
    }

    /// Verify internal consistency of `DsaStagingRing`'s indexed 4-ary heap,
    /// free bitset, and `host_to_slot` map after any mutation.
    fn assert_dsa_ring_invariants(ring: &DsaStagingRing) {
        let mut expected_free = 0usize;
        let mut expected_occupied = 0usize;
        for (idx, slot) in ring.slots.iter().enumerate() {
            let bit = (ring.free_bits[idx >> 6] >> (idx & 63)) & 1;
            match slot.resident_host_page {
                None => {
                    expected_free += 1;
                    assert_eq!(bit, 1, "free slot {idx} must have free_bits=1");
                    assert_eq!(
                        ring.slot_heap_pos[idx], HEAP_NONE,
                        "free slot {idx} must not be in lru_heap"
                    );
                }
                Some(hp) => {
                    expected_occupied += 1;
                    assert_eq!(bit, 0, "occupied slot {idx} must have free_bits=0");
                    assert_eq!(
                        ring.host_to_slot.get(&hp).copied(),
                        Some(idx),
                        "host_to_slot mismatch for host page {hp}"
                    );
                    let pos = ring.slot_heap_pos[idx] as usize;
                    assert!(
                        pos < ring.lru_heap.len(),
                        "slot {idx} heap pos out of range"
                    );
                    assert_eq!(
                        ring.lru_heap[pos] as usize, idx,
                        "lru_heap[{pos}] backlink mismatch"
                    );
                }
            }
        }
        assert_eq!(ring.free_count, expected_free, "free_count mismatch");
        assert_eq!(
            ring.host_to_slot.len(),
            expected_occupied,
            "host_to_slot len mismatch"
        );
        assert_eq!(
            ring.lru_heap.len(),
            expected_occupied,
            "lru_heap len mismatch"
        );
        for pos in 1..ring.lru_heap.len() {
            let parent = (pos - 1) >> 2;
            let pk = ring.slot_lru_key(ring.lru_heap[parent]);
            let ck = ring.slot_lru_key(ring.lru_heap[pos]);
            assert!(
                pk <= ck,
                "4-ary min-heap violated at parent={parent} ({pk:?}) > child={pos} ({ck:?})"
            );
        }
    }

    #[test]
    fn dsa_staging_ring_differential_oracle_and_heap_invariants() {
        #[derive(Clone)]
        struct RefSlot {
            staging_page: u64,
            resident_host_page: Option<u64>,
            last_touch_step: u64,
            hit_streak: u32,
        }
        struct RefRing {
            vram_boundary: u64,
            slots: Vec<RefSlot>,
            clock_hand: usize,
            host_to_slot: HashMap<u64, usize>,
        }
        impl RefRing {
            fn new(vram_boundary: u64, staging_ids: &[u64]) -> Self {
                Self {
                    vram_boundary,
                    slots: staging_ids
                        .iter()
                        .map(|&p| RefSlot {
                            staging_page: p,
                            resident_host_page: None,
                            last_touch_step: 0,
                            hit_streak: 0,
                        })
                        .collect(),
                    clock_hand: 0,
                    host_to_slot: HashMap::new(),
                }
            }
            fn plan(
                &self,
                selected: &[u64],
                total_context_pages: usize,
                planes: &[VmmPlaneDescriptor],
                step_id: u64,
                cfg: DsaPrefetchConfig,
            ) -> DsaSparsePrefetchPlan {
                let mut seen = std::collections::HashSet::new();
                let mut vram_pages = Vec::new();
                let mut host_pages = Vec::new();
                for &pid in selected {
                    if !seen.insert(pid) {
                        continue;
                    }
                    if pid < self.vram_boundary {
                        vram_pages.push(pid);
                    } else {
                        host_pages.push(pid);
                    }
                }
                let mut latent_bytes = 0u64;
                for p in planes {
                    if !p.pinned_in_vram {
                        latent_bytes = latent_bytes.saturating_add(p.page_bytes);
                    }
                }
                let max_bytes = cfg.max_prefetch_bytes();

                let mut used = vec![false; self.slots.len()];
                let mut resolved = Vec::new();
                let mut promote = Vec::new();
                let mut hit_touches = Vec::new();
                let mut misses = Vec::new();
                let mut hits = 0usize;

                for &hp in &host_pages {
                    if let Some(&s) = self.host_to_slot.get(&hp) {
                        used[s] = true;
                        hits += 1;
                        hit_touches.push(HitSlotTouch {
                            slot_index: s,
                            host_page_id: hp,
                        });
                        resolved.push((hp, self.slots[s].staging_page));
                        if cfg.promote_hit_streak > 0
                            && self.slots[s].hit_streak.saturating_add(1) >= cfg.promote_hit_streak
                        {
                            promote.push(hp);
                        }
                    } else {
                        misses.push(hp);
                    }
                }

                let mut staged_pairs = Vec::new();
                let mut staged_commits = Vec::new();
                let mut skipped = 0usize;
                let mut pcie_bytes = 0u64;
                let mut hand = self.clock_hand;
                for (mi, &hp) in misses.iter().enumerate() {
                    let next_bytes = pcie_bytes.saturating_add(latent_bytes);
                    if next_bytes > max_bytes {
                        skipped += misses.len() - mi;
                        break;
                    }
                    let mut chosen = None;
                    for off in 0..self.slots.len() {
                        let idx = (hand + off) % self.slots.len();
                        if !used[idx] && self.slots[idx].resident_host_page.is_none() {
                            chosen = Some(idx);
                            hand = (idx + 1) % self.slots.len();
                            break;
                        }
                    }
                    if chosen.is_none() {
                        chosen = (0..self.slots.len())
                            .filter(|&i| !used[i] && self.slots[i].last_touch_step < step_id)
                            .min_by_key(|&i| {
                                (self.slots[i].last_touch_step, self.slots[i].hit_streak, i)
                            });
                    }
                    if let Some(s) = chosen {
                        used[s] = true;
                        let sp = self.slots[s].staging_page;
                        staged_commits.push(StagedSlotCommit {
                            slot_index: s,
                            host_page_id: hp,
                            staging_page_id: sp,
                        });
                        staged_pairs.push((hp, sp));
                        resolved.push((hp, sp));
                        pcie_bytes = next_bytes;
                    } else {
                        skipped += misses.len() - mi;
                        break;
                    }
                }
                let runs = coalesce_page_runs(&staged_pairs);
                let mut latent_copy_ops = Vec::new();
                for (plane_index, plane) in planes.iter().enumerate() {
                    if plane.pinned_in_vram {
                        continue;
                    }
                    for &(src_start, dst_start, run_pages) in &runs {
                        latent_copy_ops.push(VmmPlaneCopyOp {
                            plane_index,
                            src_va: plane.va + src_start * plane.page_bytes,
                            dst_va: plane.va + dst_start * plane.page_bytes,
                            bytes: run_pages * plane.page_bytes,
                            is_pinned_index: false,
                        });
                    }
                }
                let dense_reload = (total_context_pages as u64).saturating_mul(latent_bytes);
                DsaSparsePrefetchPlan {
                    step_id,
                    vram_resident_hits: vram_pages.len(),
                    staging_ring_hits: hits,
                    staged_pages: staged_pairs.len(),
                    skipped_over_budget_pages: skipped,
                    resolved_staging_slots: resolved,
                    latent_copy_ops,
                    promote_candidates: promote,
                    pcie_prefetch_bytes: pcie_bytes,
                    estimated_prefetch_us: cfg.estimate_us(pcie_bytes),
                    dense_reload_bytes_avoided: dense_reload.saturating_sub(pcie_bytes),
                    hit_touches,
                    staged_commits,
                    next_alloc_cursor: hand,
                    drain_failed: Cell::new(false),
                }
            }
            fn commit(&mut self, plan: &DsaSparsePrefetchPlan) {
                for touch in &plan.hit_touches {
                    let s = &mut self.slots[touch.slot_index];
                    if s.resident_host_page == Some(touch.host_page_id) {
                        s.last_touch_step = plan.step_id;
                        s.hit_streak = s.hit_streak.saturating_add(1);
                    }
                }
                for commit in &plan.staged_commits {
                    let s = &mut self.slots[commit.slot_index];
                    if let Some(old) = s.resident_host_page.take() {
                        self.host_to_slot.remove(&old);
                    }
                    s.resident_host_page = Some(commit.host_page_id);
                    s.last_touch_step = plan.step_id;
                    s.hit_streak = 1;
                    self.host_to_slot
                        .insert(commit.host_page_id, commit.slot_index);
                }
                self.clock_hand = plan.next_alloc_cursor % self.slots.len();
            }
            fn rollback(&mut self, plan: &DsaSparsePrefetchPlan) {
                for commit in &plan.staged_commits {
                    let s = &mut self.slots[commit.slot_index];
                    if let Some(old) = s.resident_host_page.take() {
                        self.host_to_slot.remove(&old);
                    }
                    s.last_touch_step = 0;
                    s.hit_streak = 0;
                }
            }
            fn invalidate(&mut self, hp: u64) -> bool {
                let Some(idx) = self.host_to_slot.remove(&hp) else {
                    return false;
                };
                self.slots[idx].resident_host_page = None;
                self.slots[idx].last_touch_step = 0;
                self.slots[idx].hit_streak = 0;
                true
            }
        }

        let planes = dsv41_mock_planes(4_096);
        let mut rng = 0x5eed_cafe_1234_5678u64;
        let mut next_u64 = || {
            rng = splitmix64(rng);
            rng
        };

        for &ring_cap in &[1usize, 5, 17, 64] {
            let vram_boundary = 512u64;
            let staging_ids: Vec<u64> = (100..100 + ring_cap as u64).collect();
            let mut fast = DsaStagingRing::new(vram_boundary, &staging_ids).unwrap();
            let mut oracle = RefRing::new(vram_boundary, &staging_ids);
            assert_dsa_ring_invariants(&fast);

            let mut step = 1u64;
            for iter in 0..160usize {
                // Mix monotonic, repeated, and occasionally backwards step IDs to
                // stress `last_touch_step < step_id` protection and tie-breaks!
                step = match iter % 13 {
                    0 => step, // repeated step_id
                    5 => step.saturating_sub(1).max(1),
                    _ => step + 1,
                };
                let cfg = DsaPrefetchConfig {
                    max_prefetch_us: if iter % 7 == 0 { 10 } else { 500 },
                    pcie_bw_gb_s: 28.0,
                    promote_hit_streak: 3,
                };
                let sel_len = (next_u64() as usize % (ring_cap * 2 + 4)).max(1);
                let mut selected = Vec::with_capacity(sel_len);
                for _ in 0..sel_len {
                    let r = next_u64();
                    let pid = if r % 6 == 0 {
                        r % vram_boundary // VRAM direct page
                    } else {
                        vram_boundary + (r % (ring_cap as u64 * 3 + 12))
                    };
                    selected.push(pid);
                }

                let p_fast = fast
                    .plan_sparse_prefetch(&selected, 2_048, &planes, step, cfg)
                    .unwrap();
                let p_ref = oracle.plan(&selected, 2_048, &planes, step, cfg);
                assert_eq!(
                    p_fast, p_ref,
                    "plan mismatch ring_cap={ring_cap} iter={iter}"
                );

                if iter % 11 == 0 {
                    // Rollback path: victim staging slots must be invalidated identically.
                    fast.rollback_failed_prefetch(&p_fast);
                    oracle.rollback(&p_ref);
                } else {
                    fast.commit_sparse_prefetch(&p_fast);
                    oracle.commit(&p_ref);
                }
                assert_dsa_ring_invariants(&fast);
                assert_eq!(fast.resident_count(), oracle.host_to_slot.len());

                if iter % 4 == 0 {
                    let victim = vram_boundary + (next_u64() % (ring_cap as u64 * 3 + 12));
                    assert_eq!(
                        fast.invalidate_host_page(victim),
                        oracle.invalidate(victim),
                        "invalidate mismatch"
                    );
                    assert_dsa_ring_invariants(&fast);
                }
            }
        }
    }

    #[test]
    fn dsa_plan_sparse_prefetch_preserves_caller_priority_order_on_dedup_and_budget_cap() {
        let planes = dsv41_mock_planes(1_024);
        let mut ring = DsaStagingRing::new(64, &(32..40).collect::<Vec<_>>()).unwrap();
        // Latent bytes per page = 90_624; budget 200 KiB fits strictly 2 pages (181_248 B).
        let cfg = DsaPrefetchConfig {
            max_prefetch_us: 10,
            pcie_bw_gb_s: 20.0,
            promote_hit_streak: 3,
        };

        // Highest-priority page `500` has a larger physical ID than `100` and `200`,
        // with duplicates mixed in. Deduplication must preserve `[500, 100, 200]`
        // so the 2-page PCIe budget stages `500` and `100` (skipping `200`), NOT
        // `[100, 200]`.
        let plan = ring
            .plan_sparse_prefetch(&[500, 100, 500, 200, 100, 300], 1_024, &planes, 1, cfg)
            .unwrap();
        assert_eq!(plan.staged_pages, 2);
        assert_eq!(plan.skipped_over_budget_pages, 2);
        let staged_hosts: Vec<u64> = plan
            .resolved_staging_slots
            .iter()
            .map(|&(hp, _)| hp)
            .collect();
        assert_eq!(staged_hosts, vec![500, 100]);
        ring.commit_sparse_prefetch(&plan);
        assert!(ring.lookup_staging_page(500).is_some());
        assert!(ring.lookup_staging_page(100).is_some());
        assert!(ring.lookup_staging_page(200).is_none());
        assert!(ring.lookup_staging_page(300).is_none());
    }

    #[test]
    fn packed_migration_words_reset_on_generation_wrap_and_regrowth() {
        let mut scratch = VmmMigrateScratch::new();
        let last = VMM_DENSE_PAGE_LIMIT - 1;
        let g = scratch.next_page_gen();
        assert_eq!(scratch.mark_page(last, g, FLAG_DST), 0);
        assert_eq!(scratch.mark_page(last - 1, g, FLAG_SRC), 0);
        assert_eq!(scratch.mark_page(last, g, FLAG_SRC), FLAG_DST);
        scratch.page_gen_cur = u32::MAX;
        let wrapped = scratch.next_page_gen();
        assert_eq!(scratch.mark_page(last - 1, wrapped, FLAG_SRC), 0);
        assert_eq!(scratch.mark_page(last, wrapped, FLAG_DST), 0);
        for _ in 0..VMM_DENSE_SHRINK_STREAK {
            scratch.trim_page_table(0);
        }
        assert_eq!(
            scratch.page_flags.len() * VMM_WORD_PAGES,
            VMM_DENSE_RETAIN_LEN
        );
        let next = scratch.next_page_gen();
        assert_eq!(scratch.mark_page(last, next, FLAG_DST), 0);
        assert_eq!(scratch.mark_page(last, next, FLAG_SRC), FLAG_DST);
    }

    #[test]
    fn build_vmm_migration_ops_edge_cases_and_overflow_path() {
        let planes = dsv41_mock_planes(VMM_DENSE_PAGE_LIMIT as u64 + 2_000);

        // Multiple aliases in unsorted order: must report the exact MINIMUM
        // aliased page ID identically to `BTreeSet::intersection().next()`.
        let err = build_vmm_migration_ops(&planes, &[(30, 50), (50, 10), (10, 30)])
            .expect_err("alias cycle must fail");
        assert!(
            err.to_string().contains("aliases an active source page"),
            "unexpected error: {err:#}"
        );
        assert!(
            err.to_string().contains("page 10"),
            "expected smallest aliased page 10 in error, got: {err:#}"
        );

        // Duplicate src & duplicate dst errors take precedence before alias error.
        let dup_src = build_vmm_migration_ops(&planes, &[(20, 30), (20, 40)])
            .expect_err("duplicate src must fail");
        assert!(dup_src.to_string().contains("duplicate source page 20"));

        let dup_dst = build_vmm_migration_ops(&planes, &[(20, 30), (21, 30)])
            .expect_err("duplicate dst must fail");
        assert!(dup_dst
            .to_string()
            .contains("duplicate destination page 30"));

        // A distinct pair on either side of a word boundary must not
        // collide. Reusing either side in the same plan must still fail.
        for edge in [32, 262_144, 747_008, VMM_DENSE_PAGE_LIMIT as u64] {
            let pairs = [(edge - 1, edge + 1), (edge, edge + 2)];
            assert_eq!(
                build_vmm_migration_ops(&planes, &pairs)
                    .unwrap()
                    .coalesced_runs,
                1
            );
            let err = build_vmm_migration_ops(&planes, &[pairs[0], (edge, edge + 1)]).unwrap_err();
            assert!(err.to_string().contains("duplicate destination"));
            let err = build_vmm_migration_ops(&planes, &[(edge, edge - 1), (edge - 1, edge)])
                .unwrap_err();
            assert!(err
                .to_string()
                .contains(&format!("page {} aliases", edge - 1)));
            assert!(DsaStagingRing::new(edge + 1, &[edge, edge - 1, edge]).is_err());
        }

        // High page IDs >= VMM_DENSE_PAGE_LIMIT exercise overflow map path
        // and slice-order run coalescing: `(+2)` is 1 run and `(+0, +1)` coalesces into 1 run.
        let high_base = (VMM_DENSE_PAGE_LIMIT as u64) + 1_000;
        let pairs = vec![
            (high_base + 2, high_base + 102),
            (high_base, high_base + 100),
            (high_base + 1, high_base + 101),
        ];
        let plan = build_vmm_migration_ops(&planes, &pairs).unwrap();
        assert_eq!(plan.page_count, 3);
        assert_eq!(plan.coalesced_runs, 2);

        // Overflow alias detection must also report exact minimum aliased page.
        let ov_err = build_vmm_migration_ops(
            &planes,
            &[
                (high_base + 5, high_base + 1),
                (high_base + 1, high_base + 5),
            ],
        )
        .expect_err("overflow alias must fail");
        assert!(
            ov_err
                .to_string()
                .contains(&format!("page {}", high_base + 1)),
            "expected minimum aliased overflow page, got: {ov_err:#}"
        );
    }

    #[test]
    fn split_pair_builder_matches_slice_builder_without_intermediate_pairs() {
        let planes = dsv41_mock_planes(128);
        let src_pages: Vec<u64> = [3u64, 4, 5, 10, 11].into_iter().chain(28u64..40).collect();
        let dst_pages: Vec<u64> = [20u64, 21, 22, 50, 51]
            .into_iter()
            .chain(60u64..72)
            .collect();
        let pairs: Vec<(u64, u64)> = src_pages
            .iter()
            .copied()
            .zip(dst_pages.iter().copied())
            .collect();
        let want = build_vmm_migration_ops(&planes, &pairs).unwrap();
        let got = build_vmm_migration_ops_with(
            &planes,
            pairs.len(),
            src_pages.iter().copied().zip(dst_pages.iter().copied()),
        )
        .unwrap();
        assert_eq!(got, want);
        assert_eq!(got.page_count, pairs.len());
        assert_eq!(got.coalesced_runs, 3);
    }

    #[test]
    fn live_1402358_page_pool_avoids_overflow_map_and_reuses_copy_ops_pool() {
        // 1. Live package geometry (314,755 VRAM + 1,087,603 Host-VMM = 1,402,358 pages):
        //    descriptor-only plan (zero payload memory) must stay 100% inside the dense
        //    table with zero SeededU64Map overflow allocations (base spills twice).
        const LIVE_TOTAL_PAGES: u64 = 1_402_358;
        let live_planes = dsv41_mock_planes(LIVE_TOTAL_PAGES);
        let demote_pairs: Vec<(u64, u64)> =
            (0..64u64).map(|i| (1_000 + i, 1_350_000 + i)).collect();
        let promote_pairs: Vec<(u64, u64)> = demote_pairs.iter().map(|&(s, d)| (d, s)).collect();
        reset_vmm_migrate_alloc_counters();
        let demote_plan = build_vmm_migration_ops(&live_planes, &demote_pairs).unwrap();
        let promote_plan = build_vmm_migration_ops(&live_planes, &promote_pairs).unwrap();
        assert_eq!(demote_plan.page_count, 64);
        assert_eq!(demote_plan.coalesced_runs, 1);
        assert_eq!(promote_plan.page_count, 64);
        assert_eq!(promote_plan.coalesced_runs, 1);
        assert_eq!(
            vmm_overflow_map_spills(),
            0,
            "live 1,402,358-page pool must fit in dense validation table without HashMap overflow"
        );

        // 2. Pages >= VMM_DENSE_PAGE_LIMIT still exercise overflow fallback cleanly.
        let huge_planes = dsv41_mock_planes(VMM_DENSE_PAGE_LIMIT as u64 + 256);
        let hi = VMM_DENSE_PAGE_LIMIT as u64 + 16;
        reset_vmm_migrate_alloc_counters();
        let hi_plan =
            build_vmm_migration_ops(&huge_planes, &[(hi, hi + 64), (hi + 1, hi + 65)]).unwrap();
        assert_eq!(hi_plan.coalesced_runs, 1);
        assert_eq!(vmm_overflow_map_spills(), 1);

        // 3. End-to-end execute_vmm_lease_migration without src_pages Vec + ops_pool reuse
        //    across demote, promote, unsorted positions, and copy-failure rollback.
        let pool = PagePool::with_tiers(32, 32, KvHygiene::Off, PageAllocPolicy::Buddy);
        let planes = dsv41_mock_planes(64);
        let mut backend = MockVmmBackend::new(&planes);
        let mut lease = pool.lease_in_tier(PageTier::Vram, 6).unwrap();
        let mut expected: Vec<Vec<Vec<u8>>> = Vec::new();
        for (p_idx, plane) in planes.iter().enumerate() {
            let mut per_page = Vec::new();
            for (i, &page) in lease.pages().iter().enumerate() {
                let seed = ((p_idx * 29 + i * 13 + 5) & 0xFF) as u8;
                backend.write_page_pattern(p_idx, page, plane.page_bytes, seed);
                per_page.push(
                    backend
                        .page_bytes_slice(p_idx, page, plane.page_bytes)
                        .to_vec(),
                );
            }
            expected.push(per_page);
        }

        // Warm ops_pool with 3 non-adjacent positions (3 runs * 8 planes = 24 ops capacity).
        let _ = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[0, 2, 4],
            PageTier::HostVmm,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();

        reset_vmm_migrate_alloc_counters();
        // Promote [0, 2, 4] back -> reuses pooled ops buffer.
        let promote_out = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[0, 2, 4],
            PageTier::Vram,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();
        assert_eq!(promote_out.receipt().pages_migrated, 3);
        assert_eq!(vmm_copy_ops_pool_hits(), 1);

        // Unsorted positions [3, 1] -> streams lease_pages[pos] directly and reuses ops_pool.
        let unsorted_out = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[3, 1],
            PageTier::HostVmm,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();
        assert_eq!(unsorted_out.receipt().pages_migrated, 2);
        assert_eq!(vmm_copy_ops_pool_hits(), 2);
        for (p_idx, plane) in planes.iter().enumerate() {
            for (i, &page) in lease.pages().iter().enumerate() {
                assert_eq!(
                    backend.page_bytes_slice(p_idx, page, plane.page_bytes),
                    expected[p_idx][i].as_slice(),
                    "byte mismatch on plane {p_idx} logical page {i}"
                );
            }
        }

        // Fault-injected copy failure must roll back lease unchanged AND still recycle ops_pool.
        let before_err = lease.pages().to_vec();
        backend.fail_after_copies = Some(backend.copy_calls + 1);
        assert!(execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[3, 1],
            PageTier::Vram,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .is_err());
        assert_eq!(lease.pages(), before_err.as_slice());
        assert_eq!(vmm_copy_ops_pool_hits(), 3);

        // Recovery after error still reuses the recycled ops_pool buffer.
        backend.fail_after_copies = None;
        let recovered = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[3, 1],
            PageTier::Vram,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();
        assert_eq!(recovered.receipt().pages_migrated, 2);
        assert_eq!(vmm_copy_ops_pool_hits(), 4);
    }

    #[test]
    fn execute_vmm_lease_migration_unsorted_and_duplicate_positions() {
        let pool = PagePool::with_tiers(32, 32, KvHygiene::Off, PageAllocPolicy::Buddy);
        let planes = dsv41_mock_planes(64);
        let mut backend = MockVmmBackend::new(&planes);
        let mut lease = pool.lease_in_tier(PageTier::Vram, 6).unwrap();

        // Duplicate non-adjacent unsorted positions must fail cleanly.
        let err = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[4, 1, 4],
            PageTier::HostVmm,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .expect_err("duplicate position must fail");
        assert!(err.to_string().contains("duplicate migration position 4"));

        // Valid unsorted positions `[4, 1, 3]` must succeed and swap exact indices.
        let orig = lease.pages().to_vec();
        let outcome = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[4, 1, 3],
            PageTier::HostVmm,
            &planes,
            0x1,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap();
        let VmmMigrationOutcome::Completed { receipt } = outcome else {
            panic!("expected synchronous completion");
        };
        assert_eq!(receipt.pages_migrated, 3);
        for &untouched in &[0usize, 2, 5] {
            assert_eq!(lease.pages()[untouched], orig[untouched]);
            assert_eq!(
                pool.page_tier(lease.pages()[untouched]),
                Some(PageTier::Vram)
            );
        }
        for &moved in &[1usize, 3, 4] {
            assert_eq!(
                pool.page_tier(lease.pages()[moved]),
                Some(PageTier::HostVmm)
            );
        }
    }

    #[test]
    fn plan_vmm_tier_rebalance_differential_oracle_demote_and_promote() {
        fn ref_plan(
            stats: PagePoolTierStats,
            latent_bytes_per_page: u64,
            candidates: &[RebalanceCandidate],
            policy: VmmTierRebalancePolicy,
        ) -> VmmRebalanceDecision {
            let Some((tier, mut remaining)) =
                vmm_rebalance_page_budget(stats, latent_bytes_per_page, policy)
            else {
                return VmmRebalanceDecision {
                    actions: Vec::new(),
                    total_pages: 0,
                    estimated_pcie_bytes: 0,
                };
            };
            let mut actions = Vec::new();
            let mut total_pages = 0usize;
            let mut total_bytes = 0u64;
            match tier {
                PageTier::HostVmm => {
                    let mut cold: Vec<&RebalanceCandidate> = candidates
                        .iter()
                        .filter(|c| c.active_readers == 0 && !c.is_live_decode && c.vram_pages > 0)
                        .collect();
                    cold.sort_by_key(|c| {
                        (c.hit_count, c.last_access_step, Reverse(c.vram_pages), c.id)
                    });
                    for c in cold {
                        if remaining == 0 {
                            break;
                        }
                        let take = c.vram_pages.min(remaining);
                        let bytes = (take as u64).saturating_mul(latent_bytes_per_page);
                        actions.push(RebalanceAction {
                            id: c.id,
                            target_tier: PageTier::HostVmm,
                            pages: take,
                            estimated_pcie_bytes: bytes,
                        });
                        total_pages += take;
                        total_bytes = total_bytes.saturating_add(bytes);
                        remaining -= take;
                    }
                }
                PageTier::Vram => {
                    let mut hot: Vec<&RebalanceCandidate> = candidates
                        .iter()
                        .filter(|c| c.is_live_decode && c.host_vmm_pages > 0)
                        .collect();
                    hot.sort_by_key(|c| (Reverse(c.hit_count), Reverse(c.last_access_step), c.id));
                    for c in hot {
                        if remaining == 0 {
                            break;
                        }
                        let take = c.host_vmm_pages.min(remaining);
                        let bytes = (take as u64).saturating_mul(latent_bytes_per_page);
                        actions.push(RebalanceAction {
                            id: c.id,
                            target_tier: PageTier::Vram,
                            pages: take,
                            estimated_pcie_bytes: bytes,
                        });
                        total_pages += take;
                        total_bytes = total_bytes.saturating_add(bytes);
                        remaining -= take;
                    }
                }
            }
            VmmRebalanceDecision {
                actions,
                total_pages,
                estimated_pcie_bytes: total_bytes,
            }
        }

        let mut cands = Vec::with_capacity(512);
        for i in 0..512u64 {
            cands.push(RebalanceCandidate {
                id: i / 2, // intentional duplicate IDs to verify exact stable-sort tie-breaking!
                active_readers: usize::from(i % 19 == 0),
                is_live_decode: i % 3 == 0,
                hit_count: ((i.wrapping_mul(37)) % 7) as u32,
                last_access_step: (i.wrapping_mul(13)) % 23,
                vram_pages: ((i % 9) + 1) as usize,
                host_vmm_pages: ((i % 7) + 1) as usize,
            });
        }
        let demote_stats = PagePoolTierStats {
            vram_capacity: 4_096,
            vram_in_use: 3_700,
            vram_free: 396,
            vram_reserved: 0,
            host_vmm_capacity: 8_192,
            host_vmm_in_use: 1_000,
            host_vmm_free: 7_192,
            host_vmm_reserved: 0,
        };
        let promote_stats = PagePoolTierStats {
            vram_capacity: 4_096,
            vram_in_use: 1_000,
            vram_free: 3_096,
            vram_reserved: 0,
            host_vmm_capacity: 8_192,
            host_vmm_in_use: 4_000,
            host_vmm_free: 4_192,
            host_vmm_reserved: 0,
        };
        for &budget_pages in &[5u64, 40, 220, 2_000] {
            let pol = VmmTierRebalancePolicy {
                max_demote_bytes_per_step: budget_pages * 65_536,
                max_promote_bytes_per_step: budget_pages * 65_536,
                ..Default::default()
            };
            assert_eq!(
                plan_vmm_tier_rebalance(demote_stats, 65_536, &cands, pol, || 0),
                ref_plan(demote_stats, 65_536, &cands, pol),
                "demote mismatch for budget_pages={budget_pages}"
            );
            assert_eq!(
                plan_vmm_tier_rebalance(promote_stats, 65_536, &cands, pol, || 0),
                ref_plan(promote_stats, 65_536, &cands, pol),
                "promote mismatch for budget_pages={budget_pages}"
            );
        }
    }

    #[test]
    fn urgent_vram_pressure_scales_demote_budget_above_urgent_watermark() {
        let policy = VmmTierRebalancePolicy::default();
        let latent_b = 92_160u64;
        // 90% and 97% used (< 97.5% urgent threshold) -> steady 64 MiB/step pacing.
        let normal_stats = PagePoolTierStats {
            vram_capacity: 10_000,
            vram_in_use: 9_000,
            vram_free: 1_000,
            vram_reserved: 0,
            host_vmm_capacity: 20_000,
            host_vmm_in_use: 0,
            host_vmm_free: 20_000,
            host_vmm_reserved: 0,
        };
        let (tier_norm, pages_norm) =
            vmm_rebalance_page_budget(normal_stats, latent_b, policy).expect("demote at 90%");
        assert_eq!(tier_norm, PageTier::HostVmm);
        assert_eq!(
            pages_norm,
            (DEFAULT_STEADY_DEMOTE_BYTES_PER_STEP / latent_b) as usize
        );
        let pre_urgent_stats = PagePoolTierStats {
            vram_in_use: 9_700,
            vram_free: 300,
            ..normal_stats
        };
        assert_eq!(
            vmm_rebalance_page_budget(pre_urgent_stats, latent_b, policy),
            Some((
                PageTier::HostVmm,
                (DEFAULT_STEADY_DEMOTE_BYTES_PER_STEP / latent_b) as usize
            ))
        );

        // 97.5% used (>= 97.5% urgent threshold) -> full 256 MiB/step urgent ceiling
        // (need_pages = 48_750 - 41_000 = 7_750 > 256 MiB / 92_160 = 2_912).
        let big_urgent_stats = PagePoolTierStats {
            vram_capacity: 50_000,
            vram_in_use: 48_750,
            vram_free: 1_250,
            vram_reserved: 0,
            host_vmm_capacity: 50_000,
            host_vmm_in_use: 0,
            host_vmm_free: 50_000,
            host_vmm_reserved: 0,
        };
        let (tier_urg, pages_urg) =
            vmm_rebalance_page_budget(big_urgent_stats, latent_b, policy).expect("demote at 97.5%");
        assert_eq!(tier_urg, PageTier::HostVmm);
        assert_eq!(
            pages_urg,
            (DEFAULT_MAX_DEMOTE_BYTES_PER_STEP / latent_b) as usize
        );
        assert!(pages_urg > pages_norm);
        // An explicit caller ceiling smaller than steady still acts as a strict upper bound.
        let capped = VmmTierRebalancePolicy {
            max_demote_bytes_per_step: 4 * latent_b,
            ..policy
        };
        assert_eq!(
            vmm_rebalance_page_budget(normal_stats, latent_b, capped),
            Some((PageTier::HostVmm, 4))
        );
        assert_eq!(
            vmm_rebalance_page_budget(big_urgent_stats, latent_b, capped),
            Some((PageTier::HostVmm, 4))
        );
    }

    #[test]
    fn default_vmm_policy_has_20_point_deadband_and_copy_failure_preserves_dirty_dst_pages() {
        let policy = VmmTierRebalancePolicy::default();
        assert_eq!(policy.demote_high_water_bps, 9_000);
        assert_eq!(policy.demote_urgent_water_bps, 9_750);
        assert_eq!(policy.demote_low_water_bps, 8_200);
        assert_eq!(policy.promote_min_vram_free_bps, 3_000);
        assert_eq!(policy.steady_demote_bytes_per_step, 64 * 1024 * 1024);
        assert_eq!(policy.max_demote_bytes_per_step, 256 * 1024 * 1024);
        let latent_b = 113_920u64;
        // Across the [71%, 89%] deadband, background maintenance must neither demote nor promote.
        for used_pct in [71usize, 75, 80, 85, 89] {
            let stats = PagePoolTierStats {
                vram_capacity: 10_000,
                vram_in_use: used_pct * 100,
                vram_free: (100 - used_pct) * 100,
                vram_reserved: 0,
                host_vmm_capacity: 20_000,
                host_vmm_in_use: 2_000,
                host_vmm_free: 18_000,
                host_vmm_reserved: 0,
            };
            assert_eq!(
                vmm_rebalance_page_budget(stats, latent_b, policy),
                None,
                "VRAM {used_pct}% must sit inside the [70%, 85%) deadband"
            );
        }

        // Dirty recycled Host-NUMA pages must stay dirty in PagePool if copy_dtod_async fails
        // (and never issue cuMemsetD8Async).
        let planes = dsv41_mock_planes(32);
        let pool = PagePool::with_tiers(12, 20, KvHygiene::ReuseAsync, PageAllocPolicy::FirstFit);
        // Dirty Host-NUMA pages by leasing & dropping once.
        let warm_host = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        drop(warm_host);
        let mut lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let mut backend = MockVmmBackend::new(&planes);
        backend.fail_after_copies = Some(1);
        let err = execute_vmm_lease_migration(
            &pool,
            &mut lease,
            &[0, 1, 2, 3],
            PageTier::HostVmm,
            &planes,
            7,
            VmmCopySync::StreamSync,
            &mut backend,
        )
        .unwrap_err();
        assert!(!err.to_string().is_empty());
        // Re-leasing those same rolled-back Host-NUMA pages must still report them dirty.
        let check_dirty = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        assert_eq!(
            check_dirty.clear_list().len(),
            4,
            "rolled-back destination pages must remain dirty in PagePool"
        );
    }

    #[test]
    fn super_dsv41_straddling_device_and_2gib_host_numa_segments_split_every_copy_op() {
        use super::super::layout::PlaneEntry;
        use super::super::vmm_tier::{plan_two_tier_vmm_extension, HostVmmTierConfig};

        // Exact DSV4.1 8-plane geometry (4 × 22,656 B latent + 4 × 5,824 B pinned index = 113,920 B/page)
        // at 2 MiB VMM granularity and 2 GiB Host-NUMA chunk cap, scaled to ~253k pages so both the
        // `DEVICE | HOST_NUMA seg 0` boundary and the `HOST_NUMA seg 0 | seg 1` 2 GiB boundary fall
        // strictly inside a single KV page (`22,656` does not divide `2 MiB` or `2 GiB`).
        const GRAN: u64 = 2 * 1024 * 1024;
        const GIB: u64 = 1 << 30;
        let mut entries = Vec::new();
        let mut va = 0x100_0000_0000u64;
        let latent_decl = 8 * GIB;
        let index_decl = 2 * GIB;
        for layer in 0..4u64 {
            entries.push(PlaneEntry {
                name: format!("l{layer}.latent_page"),
                va,
                size: 2_300 * 1024 * 1024,
                declared: latent_decl,
                unit_bytes: 22_656,
                maps: true,
            });
            va += latent_decl;
            entries.push(PlaneEntry {
                name: format!("l{layer}.index_page"),
                va,
                size: 600 * 1024 * 1024,
                declared: index_decl,
                unit_bytes: 5_824,
                maps: true,
            });
            va += index_decl;
        }
        let vram_budget: u64 = entries.iter().map(|e| e.size).sum();
        let cfg = HostVmmTierConfig {
            host_budget_bytes: 16 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: 2_500,
        };
        let plan = plan_two_tier_vmm_extension(&entries, vram_budget, 300_000, cfg, GRAN)
            .unwrap()
            .expect("two-tier VMM plan must be produced");
        let descs = plan.plane_descriptors();
        let latent0 = &descs[0];
        assert!(!latent0.pinned_in_vram);
        assert!(latent0.vmm_vram_bytes > 0);
        assert_eq!(latent0.vmm_host_chunk_bytes, 2 * GIB);

        // Compute the exact straddling page at `DEVICE | HOST_NUMA seg 0` and at `HOST_NUMA seg 0 | seg 1`.
        let straddle_dev_host = latent0.vmm_vram_bytes / latent0.page_bytes;
        assert_ne!(latent0.vmm_vram_bytes % latent0.page_bytes, 0);
        assert!(straddle_dev_host >= plan.vram_pages && straddle_dev_host < plan.total_pages);

        let seg1_off = latent0.vmm_vram_bytes + latent0.vmm_host_chunk_bytes;
        let straddle_host_01 = seg1_off / latent0.page_bytes;
        assert_ne!(seg1_off % latent0.page_bytes, 0);
        assert!(straddle_host_01 < plan.total_pages);

        let assert_in_single_segment = |plane_name: &str, start_va: u64, bytes: u64| {
            let end_va = start_va + bytes;
            let containing = plan
                .segments
                .iter()
                .filter(|seg| {
                    seg.plane_name == plane_name
                        && start_va >= seg.va
                        && end_va <= seg.va + seg.bytes
                })
                .count();
            assert_eq!(
                containing, 1,
                "transfer [{start_va:#x}, {end_va:#x}) ({bytes} B) on {plane_name} must lie inside exactly one cuMemMap segment"
            );
        };

        // 1. Demote multi-page coalesced run straddling `DEVICE | HOST_NUMA seg 0` AND a single
        //    straddling page across `HOST_NUMA seg 0 | seg 1`, then promote both back to VRAM.
        let demote_pairs = vec![
            (10, straddle_dev_host - 1),
            (11, straddle_dev_host),
            (12, straddle_dev_host + 1),
            (20, straddle_host_01),
        ];
        let demote_plan = build_vmm_migration_ops(&descs, &demote_pairs).unwrap();
        assert_eq!(demote_plan.pcie_bytes, 4 * 4 * 22_656);
        assert_eq!(demote_plan.gddr7_d2d_bytes, 4 * 4 * 5_824);
        assert_eq!(
            demote_plan.ops.iter().map(|op| op.bytes).sum::<u64>(),
            demote_plan.pcie_bytes + demote_plan.gddr7_d2d_bytes
        );
        // Each of the 4 latent planes splits BOTH the 3-page coalesced run (2 ops) and the
        // 2 GiB straddling page (2 ops) -> 4*4 = 16 latent ops; 4 pinned index planes stay 4*2 = 8 ops.
        assert_eq!(demote_plan.ops.len(), 24);
        for op in &demote_plan.ops {
            let plane_name = &descs[op.plane_index].name;
            assert_in_single_segment(plane_name, op.src_va, op.bytes);
            assert_in_single_segment(plane_name, op.dst_va, op.bytes);
        }

        let promote_pairs: Vec<(u64, u64)> = demote_pairs.iter().map(|&(s, d)| (d, s)).collect();
        let promote_plan = build_vmm_migration_ops(&descs, &promote_pairs).unwrap();
        assert_eq!(promote_plan.ops.len(), 24);
        assert_eq!(
            promote_plan.ops.iter().map(|op| op.bytes).sum::<u64>(),
            demote_plan.pcie_bytes + demote_plan.gddr7_d2d_bytes
        );
        for op in &promote_plan.ops {
            let plane_name = &descs[op.plane_index].name;
            assert_in_single_segment(plane_name, op.src_va, op.bytes);
            assert_in_single_segment(plane_name, op.dst_va, op.bytes);
        }

        // 2. DSA sparse prefetch over both straddling Host-VMM pages also splits every latent op.
        let staging_ids: Vec<u64> = (0..8).collect();
        let ring = DsaStagingRing::new(plan.vram_pages, &staging_ids).unwrap();
        let pf = ring
            .plan_sparse_prefetch(
                &[straddle_dev_host, straddle_host_01],
                plan.host_vmm_pages as usize,
                &descs,
                1,
                DsaPrefetchConfig::default(),
            )
            .unwrap();
        assert_eq!(pf.staged_pages, 2);
        assert_eq!(pf.latent_copy_ops.len(), 16); // 4 latent planes × 2 straddling pages × 2 splits
        assert_eq!(
            pf.latent_copy_ops.iter().map(|op| op.bytes).sum::<u64>(),
            2 * 4 * 22_656
        );
        for op in &pf.latent_copy_ops {
            let plane_name = &descs[op.plane_index].name;
            assert_in_single_segment(plane_name, op.src_va, op.bytes);
            assert_in_single_segment(plane_name, op.dst_va, op.bytes);
        }
    }
}
