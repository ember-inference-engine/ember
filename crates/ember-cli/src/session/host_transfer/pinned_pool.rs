//! Rank-local bounded arena of recyclable page-locked slabs backing
//! [`super::HostImage`] payloads so hot parked checkpoints bypass the H2D
//! staging bounce copy and avoid `cuMemFreeHost` on the serving hot path.

use anyhow::Result;
use ember_cuda::Pinned;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// Backoff window after a transient pinned-slab allocation `Err` (e.g.
/// `RLIMIT_MEMLOCK` or temporary host memory pressure). Avoids repeated
/// failing `cuMemHostAlloc` syscalls on the hot path while allowing automatic
/// recovery once pressure subsides (or immediately when [`PinnedSlabPool::trim_idle_slabs`]
/// reclaims idle slabs).
const PINNED_ALLOC_RETRY_COOLDOWN: Duration = Duration::from_secs(30);

/// Maximum total bytes of page-locked host slabs one rank's
/// [`super::HostTransfer`] may allocate for pinned [`super::HostImage`]
/// storage (`512 MiB`/rank = `2 GiB` across 4 ranks). When this cap is reached
/// or CUDA pinned allocation fails (e.g. tight `RLIMIT_MEMLOCK`), images
/// transparently fall back to THP-advised heap `Vec<u8>`.
pub(super) const DEFAULT_PINNED_IMAGE_POOL_BYTES: usize = 512 << 20;

/// Minimum `staging_bytes` before [`super::HostTransfer::new`] enables the
/// pinned host-image slab pool (`16 MiB` staging implies a `>= 128 MiB`
/// host-tier bound under `staging = min(bound / 8, 64 MiB)`, guaranteeing at
/// least one `64 MiB` slab plus headroom inside the tier bound).
///
/// Ranks with a host-tier bound in `[32 MiB, 128 MiB)` (`staging` in
/// `[4 MiB, 16 MiB)`) intentionally run with the pinned image slab pool
/// disabled (`default_pinned_image_pool_bytes == 0`) rather than allocating an
/// over-sized `512 MiB` pool that would exceed the rank's entire tier bound;
/// images still use the bounded staging window + THP-advised heap storage.
pub(super) const PINNED_IMAGE_POOL_MIN_STAGING_BYTES: usize = 16 << 20;

/// Staging window size (`64 MiB`) at which the full
/// [`DEFAULT_PINNED_IMAGE_POOL_BYTES`] ceiling activates.
pub(super) const STAGING_TARGET_BYTES_FOR_POOL: usize = 64 << 20;

/// Allocation unit for each pinned host-image slab (`64 MiB`, matching
/// [`ember_cuda::LARGE_MAPPED_PIN_THRESHOLD`] so each slab registers 32×2 MiB
/// huge pages once and never calls `cuMemFreeHost` on the serving hot path).
pub(super) const PINNED_IMAGE_SLAB_BYTES: usize = ember_cuda::LARGE_MAPPED_PIN_THRESHOLD;

/// Cache-line and DMA-burst alignment for sub-allocated slots inside a pinned
/// host-image slab.
pub(super) const PINNED_SLOT_ALIGN: usize = 64;

/// Compute the default page-locked host-image slab pool ceiling from a rank's
/// `staging_bytes`. Since `HostTier` derives `staging_bytes = (bound / 8).min(64 MiB)`:
/// - `< 16 MiB` (`bound < 128 MiB`, including `[32 MiB, 128 MiB)`): disabled (`0`)
///   so one `64 MiB` slab cannot overshoot a tiny tier bound.
/// - `16..64 MiB`: scaled to whole `64 MiB` slabs within `4 * staging_bytes`
///   (`<= bound / 2`, leaving >= `37.5%` headroom after staging).
/// - `>= 64 MiB`: full [`DEFAULT_PINNED_IMAGE_POOL_BYTES`] (`512 MiB`/rank).
pub(super) fn default_pinned_image_pool_bytes(staging_bytes: usize) -> usize {
    if staging_bytes < PINNED_IMAGE_POOL_MIN_STAGING_BYTES {
        return 0;
    }
    if staging_bytes >= STAGING_TARGET_BYTES_FOR_POOL {
        return DEFAULT_PINNED_IMAGE_POOL_BYTES;
    }
    let scaled = staging_bytes.saturating_mul(4);
    (scaled / PINNED_IMAGE_SLAB_BYTES)
        .saturating_mul(PINNED_IMAGE_SLAB_BYTES)
        .min(DEFAULT_PINNED_IMAGE_POOL_BYTES)
}

#[cfg(test)]
#[repr(C, align(64))]
struct AlignedTestBlock([std::cell::UnsafeCell<u8>; PINNED_SLOT_ALIGN]);

enum SlabMemory {
    Cuda {
        _pinned: Pinned,
    },
    #[cfg(test)]
    Test {
        _blocks: Box<[AlignedTestBlock]>,
    },
}

pub(super) struct PinnedSlabChunk {
    base: *mut u8,
    len: usize,
    /// Kept alive until the final `Arc<PinnedSlabChunk>` drops (including any
    /// in-flight H2D DMA pin). Never directly dereferenced while slots are
    /// leased; all slot access goes through exclusive sub-ranges of `base`.
    _backing: SlabMemory,
}

// SAFETY: `Pinned` is `Send` and owns a unique page-locked allocation; test
// slabs use `UnsafeCell<u8>` to opt out of `noalias` across disjoint sub-ranges.
// Disjoint `[offset..offset + aligned_cap)` ranges are handed out exclusively
// by `PinnedSlabPoolInner`, and `_backing` is never accessed directly until
// `Drop` runs after the last `Arc<PinnedSlabChunk>` is released.
unsafe impl Send for PinnedSlabChunk {}
// SAFETY: Concurrent access to `PinnedSlabChunk` only touches disjoint leased
// sub-ranges (during exclusive writes) or immutable slices (during H2D DMA +
// read-only XXH3-128 verification).
unsafe impl Sync for PinnedSlabChunk {}

impl PinnedSlabChunk {
    fn from_cuda(mut pinned: Pinned) -> Self {
        let len = pinned.len();
        let base = pinned.as_mut_ptr();
        Self {
            base,
            len,
            _backing: SlabMemory::Cuda { _pinned: pinned },
        }
    }

    #[cfg(test)]
    pub(super) fn from_test_bytes(len: usize) -> Self {
        let block_count = len.div_ceil(PINNED_SLOT_ALIGN).max(1);
        let mut blocks = Vec::with_capacity(block_count);
        blocks.resize_with(block_count, || {
            AlignedTestBlock(std::array::from_fn(|_| std::cell::UnsafeCell::new(0)))
        });
        let boxed = blocks.into_boxed_slice();
        let base = boxed.as_ptr() as *mut u8;
        Self {
            base,
            len,
            _backing: SlabMemory::Test { _blocks: boxed },
        }
    }
}

pub(super) struct PinnedSlotLease {
    chunk: Arc<PinnedSlabChunk>,
    slab_idx: usize,
    offset: usize,
    /// Aligned byte span reserved in `chunk` (always `>= bytes_cap`).
    aligned_cap: usize,
    /// Exact requested image byte capacity reported by [`super::HostImage::footprint`].
    bytes_cap: usize,
    pool: Weak<PinnedSlabPoolState>,
}

impl Drop for PinnedSlotLease {
    fn drop(&mut self) {
        if let Some(state) = self.pool.upgrade() {
            if let Ok(mut inner) = state.inner.lock() {
                inner.release(self.slab_idx, self.offset, self.aligned_cap, self.bytes_cap);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct FreeExtent {
    offset: usize,
    len: usize,
}

struct SlabRecord {
    chunk: Arc<PinnedSlabChunk>,
    /// Sorted, non-overlapping, coalesced free byte extents in this slab.
    free: Vec<FreeExtent>,
}

impl SlabRecord {
    /// True when the entire slab is one coalesced free extent and no external
    /// lease or in-flight DMA clone holds a reference to `chunk`.
    fn is_reclaimable_idle(&self) -> bool {
        self.free.len() == 1
            && self.free[0].offset == 0
            && self.free[0].len == self.chunk.len
            && Arc::strong_count(&self.chunk) == 1
    }
}

pub(super) type SlabAllocator = Arc<dyn Fn(usize) -> Result<PinnedSlabChunk> + Send + Sync>;

struct PinnedSlabPoolState {
    /// Immutable configured ceiling (`max_bytes`) stored outside `inner` so
    /// [`PinnedSlabPool::cap_bytes`] is lock-free and budget accessors can fail
    /// conservatively to `max_bytes` if the mutex is ever poisoned.
    max_bytes: usize,
    inner: Mutex<PinnedSlabPoolInner>,
    /// Signaled after an in-flight out-of-lock slab allocation commits, fails,
    /// or unwinds so concurrent callers waiting at the pool cap for projected
    /// remainder space wake promptly before deciding whether to fall back.
    slab_ready: Condvar,
    /// Signaled in tests immediately before a caller parks on `slab_ready` so
    /// contention tests synchronize deterministically without `thread::sleep`.
    #[cfg(test)]
    waiter_parked: Condvar,
}

struct PinnedSlabPoolInner {
    slab_bytes: usize,
    total_allocated: usize,
    /// Bytes reserved by in-flight out-of-lock slab allocations so concurrent
    /// callers cannot overshoot `PinnedSlabPoolState::max_bytes` while
    /// `Pinned::new_mapped` runs.
    reserved_bytes: usize,
    /// Monotonic reservation token paired with `inflight_remainders`.
    next_reservation_id: u64,
    /// `(res_id, projected_remainder_bytes)` for each in-flight out-of-lock
    /// slab allocation (`slab_bytes - requester_aligned`). Lets concurrent
    /// callers wait at the cap only when a landing slab can plausibly satisfy them.
    inflight_remainders: Vec<(u64, usize)>,
    /// Sum of `bytes_cap` across all live [`PinnedSlotLease`]s currently checked out.
    leased_bytes: usize,
    /// Backoff duration armed on transient allocator `Err(_)`.
    retry_cooldown: Duration,
    /// Monotonic counter incremented every time an allocator `Err(_)` arms
    /// `alloc_retry_after`, so an earlier in-flight slab commit cannot clear a
    /// fresher thread's cooldown window.
    alloc_err_epoch: u64,
    /// Deadline until which transient allocator `Err(_)` suppresses fresh slab
    /// allocation attempts; expires automatically, clears immediately when
    /// [`Self::take_idle_slabs`] reclaims pinned bytes, or clears on a slab
    /// commit whose reservation started at or after the latest `alloc_err_epoch`.
    alloc_retry_after: Option<Instant>,
    /// Permanent fail-closed latch set only when an allocator violates the
    /// `aligned <= chunk.len <= reserved_len` / `max_bytes` contract. Unlike
    /// transient `Err(_)`, trimming idle slabs never clears a contract fault.
    allocator_faulted: bool,
    /// Sparse slab table (`None` slots are reused on subsequent slab allocations)
    /// so trimming an idle slab never shifts any live lease's `slab_idx`.
    slabs: Vec<Option<SlabRecord>>,
    #[cfg(test)]
    waiters_parked: usize,
    #[cfg(test)]
    total_wait_entries: usize,
}

/// RAII rollback guard ensuring an out-of-lock slab reservation is returned
/// and waiting callers are woken even if the allocator closure panics or fails.
struct SlabReserveGuard<'a> {
    state: &'a PinnedSlabPoolState,
    res_id: u64,
    bytes: usize,
    armed: bool,
}

impl Drop for SlabReserveGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut inner) = self.state.inner.lock() {
                inner.clear_reservation(self.res_id, self.bytes);
            }
            self.state.slab_ready.notify_all();
        }
    }
}

enum SlabAllocPlan {
    Hit(Arc<PinnedSlotLease>),
    NeedNewSlab {
        res_id: u64,
        slab_len: usize,
        aligned: usize,
        observed_err_epoch: u64,
    },
    /// Pool cap (`max_bytes`) is reached including in-flight reservations, and
    /// another thread is currently allocating a slab whose projected post-claim
    /// remainder (`slab_bytes - requester_aligned`) is at least `aligned`. The
    /// caller waits on `slab_ready` and re-runs `plan_allocate` on wakeup
    /// (competing normally for the landing extent; if no free space fits after
    /// wakeup, it returns `Unavailable` and falls back to heap `Vec`).
    WaitInFlight,
    Unavailable,
}

impl PinnedSlabPoolInner {
    #[cfg(test)]
    fn alloc_suppressed_at(&self, now: Instant) -> bool {
        self.allocator_faulted
            || self
                .alloc_retry_after
                .is_some_and(|deadline| now < deadline)
    }

    fn is_alloc_suppressed(&mut self, now: Instant) -> bool {
        if self.allocator_faulted {
            return true;
        }
        if let Some(deadline) = self.alloc_retry_after {
            if now < deadline {
                return true;
            }
            self.alloc_retry_after = None;
        }
        false
    }

    fn clear_reservation(&mut self, res_id: u64, reserved_len: usize) {
        self.reserved_bytes = self.reserved_bytes.saturating_sub(reserved_len);
        if let Some(pos) = self
            .inflight_remainders
            .iter()
            .position(|&(id, _)| id == res_id)
        {
            self.inflight_remainders.swap_remove(pos);
        }
    }

    fn plan_allocate(
        &mut self,
        bytes: usize,
        max_bytes: usize,
        now: Instant,
        pool_weak: &Weak<PinnedSlabPoolState>,
    ) -> SlabAllocPlan {
        if bytes == 0 || bytes > self.slab_bytes {
            return SlabAllocPlan::Unavailable;
        }
        let Some(aligned) = bytes.checked_next_multiple_of(PINNED_SLOT_ALIGN) else {
            return SlabAllocPlan::Unavailable;
        };
        if aligned > self.slab_bytes {
            return SlabAllocPlan::Unavailable;
        }
        if let Some(lease) = self.take_best_fit(aligned, bytes, pool_weak) {
            return SlabAllocPlan::Hit(lease);
        }
        if self.is_alloc_suppressed(now) {
            return SlabAllocPlan::Unavailable;
        }
        if self
            .total_allocated
            .saturating_add(self.reserved_bytes)
            .saturating_add(self.slab_bytes)
            <= max_bytes
        {
            let res_id = self.next_reservation_id;
            self.next_reservation_id = self.next_reservation_id.wrapping_add(1);
            self.reserved_bytes = self.reserved_bytes.saturating_add(self.slab_bytes);
            self.inflight_remainders
                .push((res_id, self.slab_bytes.saturating_sub(aligned)));
            return SlabAllocPlan::NeedNewSlab {
                res_id,
                slab_len: self.slab_bytes,
                aligned,
                observed_err_epoch: self.alloc_err_epoch,
            };
        }
        // Pool cap is reached including in-flight reservations; wait only if an
        // in-flight slab has enough projected remainder to satisfy `aligned`.
        if self
            .inflight_remainders
            .iter()
            .any(|&(_, rem)| rem >= aligned)
        {
            return SlabAllocPlan::WaitInFlight;
        }
        SlabAllocPlan::Unavailable
    }

    /// Commits a newly allocated slab, returning `(lease, rejected_chunk)`.
    /// Any rejected chunk is returned to the caller so it drops outside the
    /// pool mutex.
    #[allow(clippy::too_many_arguments)]
    fn finish_new_slab(
        &mut self,
        res_id: u64,
        reserved_len: usize,
        aligned: usize,
        bytes: usize,
        max_bytes: usize,
        observed_err_epoch: u64,
        chunk: Result<PinnedSlabChunk>,
        pool_weak: &Weak<PinnedSlabPoolState>,
    ) -> (Option<Arc<PinnedSlotLease>>, Option<PinnedSlabChunk>) {
        self.clear_reservation(res_id, reserved_len);
        let chunk = match chunk {
            Ok(chunk) => {
                // Enforce cap safety even if a custom allocator returns a chunk
                // larger than `reserved_len` or smaller than `aligned`. A
                // contract violation permanently faults slab growth.
                let fits_cap = chunk.len >= aligned
                    && chunk.len <= reserved_len
                    && self
                        .total_allocated
                        .checked_add(chunk.len)
                        .is_some_and(|total| total <= max_bytes);
                if !fits_cap {
                    self.allocator_faulted = true;
                    return (None, Some(chunk));
                }
                if self.alloc_err_epoch == observed_err_epoch {
                    self.alloc_retry_after = None;
                }
                Arc::new(chunk)
            }
            Err(_) => {
                // Back off for `retry_cooldown` so a container under a tight
                // `RLIMIT_MEMLOCK` does not hammer failing `cuMemHostAlloc`
                // syscalls, while still recovering automatically after transient
                // memory pressure clears (or immediately on `trim_idle_slabs`).
                self.alloc_err_epoch = self.alloc_err_epoch.wrapping_add(1);
                self.alloc_retry_after = Some(Instant::now() + self.retry_cooldown);
                return (None, None);
            }
        };
        let slab_len = chunk.len;
        self.total_allocated = self.total_allocated.saturating_add(slab_len);
        self.leased_bytes = self.leased_bytes.saturating_add(bytes);
        let mut free = Vec::new();
        if slab_len > aligned {
            free.push(FreeExtent {
                offset: aligned,
                len: slab_len - aligned,
            });
        }
        let record = SlabRecord {
            chunk: Arc::clone(&chunk),
            free,
        };
        let slab_idx = if let Some(slot) = self.slabs.iter().position(Option::is_none) {
            self.slabs[slot] = Some(record);
            slot
        } else {
            let idx = self.slabs.len();
            self.slabs.push(Some(record));
            idx
        };
        (
            Some(Arc::new(PinnedSlotLease {
                chunk,
                slab_idx,
                offset: 0,
                aligned_cap: aligned,
                bytes_cap: bytes,
                pool: pool_weak.clone(),
            })),
            None,
        )
    }

    fn take_best_fit(
        &mut self,
        aligned: usize,
        bytes: usize,
        pool_weak: &Weak<PinnedSlabPoolState>,
    ) -> Option<Arc<PinnedSlotLease>> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (slab_idx, slot) in self.slabs.iter().enumerate() {
            let Some(slab) = slot.as_ref() else {
                continue;
            };
            for (ext_idx, ext) in slab.free.iter().enumerate() {
                if ext.len >= aligned && best.is_none_or(|(_, _, best_len)| ext.len < best_len) {
                    best = Some((slab_idx, ext_idx, ext.len));
                }
            }
        }
        let (slab_idx, ext_idx, _) = best?;
        let slab = self.slabs[slab_idx].as_mut()?;
        let ext = slab.free[ext_idx];
        let offset = ext.offset;
        if ext.len == aligned {
            slab.free.remove(ext_idx);
        } else {
            slab.free[ext_idx] = FreeExtent {
                offset: ext.offset + aligned,
                len: ext.len - aligned,
            };
        }
        self.leased_bytes = self.leased_bytes.saturating_add(bytes);
        Some(Arc::new(PinnedSlotLease {
            chunk: Arc::clone(&slab.chunk),
            slab_idx,
            offset,
            aligned_cap: aligned,
            bytes_cap: bytes,
            pool: pool_weak.clone(),
        }))
    }

    fn release(&mut self, slab_idx: usize, offset: usize, aligned_cap: usize, bytes_cap: usize) {
        self.leased_bytes = self.leased_bytes.saturating_sub(bytes_cap);
        let Some(Some(slab)) = self.slabs.get_mut(slab_idx) else {
            return;
        };
        let insert_at = slab
            .free
            .binary_search_by_key(&offset, |ext| ext.offset)
            .unwrap_or_else(|idx| idx);
        slab.free.insert(
            insert_at,
            FreeExtent {
                offset,
                len: aligned_cap,
            },
        );
        // Coalesce with right neighbor first, then left neighbor.
        if insert_at + 1 < slab.free.len()
            && slab.free[insert_at].offset + slab.free[insert_at].len
                == slab.free[insert_at + 1].offset
        {
            let right_len = slab.free[insert_at + 1].len;
            slab.free[insert_at].len += right_len;
            slab.free.remove(insert_at + 1);
        }
        if insert_at > 0
            && slab.free[insert_at - 1].offset + slab.free[insert_at - 1].len
                == slab.free[insert_at].offset
        {
            let cur_len = slab.free[insert_at].len;
            slab.free[insert_at - 1].len += cur_len;
            slab.free.remove(insert_at);
        }
    }

    fn reclaimable_idle_bytes(&self) -> usize {
        self.slabs
            .iter()
            .flatten()
            .filter(|slab| slab.is_reclaimable_idle())
            .map(|slab| slab.chunk.len)
            .sum()
    }

    fn take_idle_slabs(&mut self, target_reclaim_bytes: usize) -> (Vec<SlabRecord>, usize) {
        if target_reclaim_bytes == 0 {
            return (Vec::new(), 0);
        }
        let mut removed = Vec::new();
        let mut reclaimed = 0usize;
        for slot in self.slabs.iter_mut().rev() {
            if reclaimed >= target_reclaim_bytes {
                break;
            }
            if slot.as_ref().is_some_and(SlabRecord::is_reclaimable_idle) {
                if let Some(slab) = slot.take() {
                    let len = slab.chunk.len;
                    self.total_allocated = self.total_allocated.saturating_sub(len);
                    reclaimed = reclaimed.saturating_add(len);
                    removed.push(slab);
                }
            }
        }
        if reclaimed > 0 {
            self.alloc_retry_after = None;
        }
        (removed, reclaimed)
    }
}

/// Rank-local bounded arena of recyclable page-locked slabs backing
/// [`super::HostImage`] payloads so hot parked checkpoints bypass the H2D
/// staging bounce copy and never issue `cuMemFreeHost` on the serving hot path.
///
/// New `64 MiB` slabs (`Pinned::new_mapped`) are allocated strictly outside
/// the pool mutex under a `reserved_bytes` reservation so other threads
/// releasing or allocating from already-resident slabs never stall behind
/// `mmap` + `cuMemHostRegister_v2`. While headroom below `max_bytes` remains,
/// concurrent callers may reserve separate slabs up to `max_bytes`; once at the
/// cap, callers whose aligned request fits in an in-flight slab's projected
/// remainder wait on `slab_ready` and retry before falling back to heap `Vec`.
/// Completely idle slabs can be trimmed back to the OS on demand via
/// [`Self::trim_idle_slabs`] (outside the pool mutex) when host-tier budget
/// eviction needs to reduce `total_allocated`.
#[derive(Clone)]
pub(super) struct PinnedSlabPool {
    state: Arc<PinnedSlabPoolState>,
    allocate_slab: SlabAllocator,
}

impl PinnedSlabPool {
    pub(super) fn new_cuda(slab_bytes: usize, max_bytes: usize) -> Self {
        Self::with_allocator(
            slab_bytes,
            max_bytes,
            Arc::new(|len| {
                let pinned = if len >= ember_cuda::LARGE_MAPPED_PIN_THRESHOLD {
                    Pinned::new_mapped(len)
                } else {
                    Pinned::new(len)
                }?;
                Ok(PinnedSlabChunk::from_cuda(pinned))
            }),
        )
    }

    pub(super) fn with_allocator(
        slab_bytes: usize,
        max_bytes: usize,
        allocate_slab: SlabAllocator,
    ) -> Self {
        Self::with_allocator_and_cooldown(
            slab_bytes,
            max_bytes,
            PINNED_ALLOC_RETRY_COOLDOWN,
            allocate_slab,
        )
    }

    pub(super) fn with_allocator_and_cooldown(
        slab_bytes: usize,
        max_bytes: usize,
        retry_cooldown: Duration,
        allocate_slab: SlabAllocator,
    ) -> Self {
        Self {
            state: Arc::new(PinnedSlabPoolState {
                max_bytes,
                inner: Mutex::new(PinnedSlabPoolInner {
                    slab_bytes,
                    total_allocated: 0,
                    reserved_bytes: 0,
                    next_reservation_id: 0,
                    inflight_remainders: Vec::new(),
                    leased_bytes: 0,
                    retry_cooldown,
                    alloc_err_epoch: 0,
                    alloc_retry_after: None,
                    allocator_faulted: false,
                    slabs: Vec::new(),
                    #[cfg(test)]
                    waiters_parked: 0,
                    #[cfg(test)]
                    total_wait_entries: 0,
                }),
                slab_ready: Condvar::new(),
                #[cfg(test)]
                waiter_parked: Condvar::new(),
            }),
            allocate_slab,
        }
    }

    #[cfg(test)]
    pub(super) fn new_test(slab_bytes: usize, max_bytes: usize) -> Self {
        Self::with_allocator(
            slab_bytes,
            max_bytes,
            Arc::new(|len| Ok(PinnedSlabChunk::from_test_bytes(len))),
        )
    }

    pub(super) fn allocate(&self, bytes: usize) -> Option<PinnedPayload> {
        let weak = Arc::downgrade(&self.state);
        let plan = {
            let mut inner = self.state.inner.lock().ok()?;
            loop {
                match inner.plan_allocate(bytes, self.state.max_bytes, Instant::now(), &weak) {
                    SlabAllocPlan::WaitInFlight => {
                        #[cfg(test)]
                        {
                            inner.waiters_parked += 1;
                            inner.total_wait_entries += 1;
                            self.state.waiter_parked.notify_all();
                        }
                        let waited = self.state.slab_ready.wait(inner);
                        #[cfg_attr(not(test), allow(unused_mut))]
                        let mut guard = waited.ok()?;
                        #[cfg(test)]
                        {
                            guard.waiters_parked = guard.waiters_parked.saturating_sub(1);
                        }
                        inner = guard;
                    }
                    other => break other,
                }
            }
        };
        let lease = match plan {
            SlabAllocPlan::Hit(lease) => lease,
            SlabAllocPlan::Unavailable => return None,
            SlabAllocPlan::WaitInFlight => unreachable!(),
            SlabAllocPlan::NeedNewSlab {
                res_id,
                slab_len,
                aligned,
                observed_err_epoch,
            } => {
                let mut guard = SlabReserveGuard {
                    state: &self.state,
                    res_id,
                    bytes: slab_len,
                    armed: true,
                };
                // Allocate the 64 MiB page-locked slab OUTSIDE the pool mutex.
                let chunk = (self.allocate_slab)(slab_len);
                let (lease, rejected) = {
                    let mut inner = self.state.inner.lock().ok()?;
                    guard.armed = false;
                    inner.finish_new_slab(
                        res_id,
                        slab_len,
                        aligned,
                        bytes,
                        self.state.max_bytes,
                        observed_err_epoch,
                        chunk,
                        &weak,
                    )
                };
                // Drop any rejected chunk and wake waiters outside the pool mutex.
                drop(rejected);
                self.state.slab_ready.notify_all();
                lease?
            }
        };
        Some(PinnedPayload { lease, len: 0 })
    }

    /// Configured ceiling (`max_bytes`) of page-locked slab storage for this pool.
    /// Immutable and lock-free so callers never observe `0` on a poisoned lock.
    pub(super) fn cap_bytes(&self) -> usize {
        self.state.max_bytes
    }

    /// Total page-locked bytes currently allocated across all slabs in this pool.
    /// Fails conservatively to `cap_bytes()` if the pool mutex is poisoned so a
    /// `HostTier` budgeter can never under-charge and over-admit.
    pub(super) fn total_allocated(&self) -> usize {
        self.state
            .inner
            .lock()
            .map_or(self.state.max_bytes, |inner| inner.total_allocated)
    }

    /// Sum of exact leased [`super::HostImage::footprint`] bytes currently checked out.
    /// On a poisoned lock, recovers the last recorded count clamped to `cap_bytes()`.
    pub(super) fn leased_bytes(&self) -> usize {
        match self.state.inner.lock() {
            Ok(inner) => inner.leased_bytes,
            Err(poisoned) => poisoned.into_inner().leased_bytes.min(self.state.max_bytes),
        }
    }

    /// Page-locked slab bytes currently unleased (idle free extents plus
    /// 64 B alignment slack not already charged in live [`super::HostImage::footprint`]).
    /// Fails conservatively to `cap_bytes()` if the pool mutex is poisoned so a
    /// `HostTier` budgeter can never under-charge and over-admit.
    pub(super) fn unleased_bytes(&self) -> usize {
        self.state
            .inner
            .lock()
            .map_or(self.state.max_bytes, |inner| {
                inner.total_allocated.saturating_sub(inner.leased_bytes)
            })
    }

    /// Bytes held by completely idle slabs (zero live leases, zero in-flight
    /// DMA clones) that [`Self::trim_idle_slabs`] can immediately return to the OS.
    /// Returns `0` on a poisoned lock because corrupted slab state is not safely reclaimable.
    pub(super) fn reclaimable_idle_bytes(&self) -> usize {
        self.state
            .inner
            .lock()
            .map_or(0, |inner| inner.reclaimable_idle_bytes())
    }

    /// Releases completely idle slabs until at least `target_reclaim_bytes` are
    /// reclaimed (or no idle slabs remain), dropping the underlying pinned
    /// allocations strictly outside the pool mutex. Returns bytes reclaimed.
    pub(super) fn trim_idle_slabs(&self, target_reclaim_bytes: usize) -> usize {
        let (removed, reclaimed) = match self.state.inner.lock() {
            Ok(mut inner) => inner.take_idle_slabs(target_reclaim_bytes),
            Err(_) => return 0,
        };
        // Unmap / `cuMemFreeHost` strictly outside the pool mutex.
        drop(removed);
        reclaimed
    }

    #[cfg(test)]
    pub(super) fn wait_for_parked_waiters(&self, expected: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut inner = self.state.inner.lock().expect("pool lock");
        while inner.waiters_parked < expected {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (guard, timed_out) = self
                .state
                .waiter_parked
                .wait_timeout(inner, rem)
                .expect("pool wait_timeout");
            inner = guard;
            if timed_out.timed_out() && inner.waiters_parked < expected {
                return false;
            }
        }
        true
    }

    #[cfg(test)]
    pub(super) fn total_wait_entries(&self) -> usize {
        self.state
            .inner
            .lock()
            .expect("pool lock")
            .total_wait_entries
    }

    #[cfg(test)]
    pub(super) fn poison_for_test(&self) {
        let state = Arc::clone(&self.state);
        let _ = std::thread::spawn(move || {
            let _guard = state.inner.lock().expect("pool lock");
            panic!("intentional test mutex poison");
        })
        .join();
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize, usize, bool) {
        let inner = self.state.inner.lock().expect("pool lock");
        let live_slabs = inner.slabs.iter().flatten().count();
        let free_bytes: usize = inner
            .slabs
            .iter()
            .flatten()
            .flat_map(|s| s.free.iter())
            .map(|e| e.len)
            .sum();
        let suppressed = inner.alloc_suppressed_at(Instant::now());
        (live_slabs, inner.total_allocated, free_bytes, suppressed)
    }

    #[cfg(test)]
    pub(super) fn has_retry_deadline_for_test(&self) -> bool {
        self.state
            .inner
            .lock()
            .expect("pool lock")
            .alloc_retry_after
            .is_some()
    }
}

/// Exclusive sub-range of a [`PinnedSlabChunk`] carrying one [`super::HostImage`]'s
/// packed logical bytes.
pub(super) struct PinnedPayload {
    pub(super) lease: Arc<PinnedSlotLease>,
    len: usize,
}

impl PinnedPayload {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn capacity(&self) -> usize {
        self.lease.bytes_cap
    }

    pub(super) fn as_ptr(&self) -> *const u8 {
        // SAFETY: `lease.offset + lease.aligned_cap <= lease.chunk.len` is
        // established by `PinnedSlabPoolInner::allocate`.
        unsafe { self.lease.chunk.base.add(self.lease.offset) }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.len <= self.lease.bytes_cap <= self.lease.aligned_cap`
        // and every byte in `0..self.len` was initialized by `extend_from_slice`
        // or `resize`. No mutable alias exists while `&self` is borrowed.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        assert_eq!(
            Arc::strong_count(&self.lease),
            1,
            "pinned payload must not be mutated while an H2D DMA lease is in flight"
        );
        // SAFETY: `&mut self` guarantees exclusive access and the release-enforced
        // `strong_count == 1` check proves no in-flight H2D DMA lease aliases this
        // slot; `self.len <= self.lease.bytes_cap <= self.lease.aligned_cap`.
        unsafe {
            std::slice::from_raw_parts_mut(self.lease.chunk.base.add(self.lease.offset), self.len)
        }
    }

    pub(super) fn extend_from_slice(&mut self, src: &[u8]) {
        let new_len = self
            .len
            .checked_add(src.len())
            .expect("pinned payload length overflow");
        assert!(
            new_len <= self.lease.bytes_cap,
            "pinned payload append ({new_len} B) exceeds capacity ({} B)",
            self.lease.bytes_cap
        );
        assert_eq!(
            Arc::strong_count(&self.lease),
            1,
            "pinned payload must not be mutated while an H2D DMA lease is in flight"
        );
        // SAFETY: `self.len + src.len() <= self.lease.bytes_cap <= aligned_cap`,
        // `src` cannot overlap our exclusive leased slab range, and the target
        // range is exclusively owned by this `PinnedPayload`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.lease.chunk.base.add(self.lease.offset + self.len),
                src.len(),
            );
        }
        self.len = new_len;
    }

    pub(super) fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    #[cfg(test)]
    pub(super) fn pop(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: `self.len` was in bounds before decrementing.
        Some(unsafe { *self.lease.chunk.base.add(self.lease.offset + self.len) })
    }
}
