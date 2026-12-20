//! Row sources: the two Engram planes behind one table, from RAM or disk.
//!
//! A source owns exactly one table's weights and scales planes and stages
//! rows **compactly** — `[request index][row bytes]`, in request order with
//! duplicates preserved — while the I/O underneath is deduplicated and
//! coalesced:
//!
//! * duplicate row ids in one request are read once (scatter-written to each
//!   position they occupy);
//! * distinct misses are sorted and merged into maximal runs of adjacent
//!   rows, one contiguous read per run per plane;
//! * a bounded cache holds the last [`CACHE_ROWS`] rows per table so a
//!   re-asked row costs a copy, not a read. The reference's 4-row cache is
//!   far below one prompt's working set (24 hashed rows per token), so a
//!   430-token prefill re-read almost every row from disk; the bound here is
//!   the working set of several prompts, and the map is O(1) on lookup;
//!   a mapped weight plane the boot's resident pass has populated bypasses
//!   the cache entirely: the mapping is already faulted in, so the cache
//!   would only duplicate it and bill the first request for the insert;
//! * disk reads are positional (`pread` via [`std::os::unix::fs::FileExt`]);
//!   a read that returns fewer bytes than the run needs is refused by name.
//!   io_uring is the reference's transport, not this one's; the interface is
//!   shaped so a second backing can slot in;
//! * the scales plane can be made **resident** — read whole into RAM once —
//!   which trades memory (3 GiB at 384 M rows × 8 B) for scale reads that
//!   never touch the file.

use super::PlaneRef;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
#[rustfmt::skip]
mod backing;
mod cached_stage;

use backing::{Backing, HugePlane};
pub use backing::{FileExtent, ForegroundGatherGuard, MappedWeights};
use cached_stage::StageScratch;

/// Rows held per table.
///
/// One prompt token hashes to 24 rows (three orders × eight heads) per
/// table, so a 4,096-token prefill asks for about 98,304 distinct rows and a
/// 131,072-token prompt for about 3.1 M. The cache is the cross-lane working
/// set: fleet requests share almost every n-gram row even when their first
/// tokens differ, and a cache smaller than one prompt makes every warm lane
/// re-read the prompt from disk. 4,194,304 rows holds a 128k prompt's rows
/// (~1.1 GiB per table at 256 B weights + 8 B scales, plus map overhead) and
/// is pinned while a read-ahead block still owns them, so a lane's prefetched
/// rows cannot be evicted by its neighbours' read-ahead.
pub const CACHE_ROWS: usize = 4_194_304;

/// Bytes one coalesced run reads before it consults its stop closure again.
///
/// A run merges every adjacent row a prompt asks for, so it can cover tens of
/// megabytes, and one `pread` — or one copy out of a mapped plane — of that
/// size is not interruptible. A SIGINT stop joins the mailbox workers, and a
/// worker inside an uninterruptible read also holds the process's `exit_group`
/// open after `_exit(0)`; the wait is invisible to the drain bound. Four
/// mebibytes bounds a stopped gather to its next chunk (tens of milliseconds
/// of a cold read) at one extra syscall per 4 MiB, and it is the granularity
/// [`RowSource::stage_until`] documents.
pub const STAGE_CHUNK_BYTES: u64 = 4 << 20;

/// Rows at which a populated-mapping stage is split across readers.
///
/// Decode steps (C1: 6-48 rows, C32: 1,536 rows on TP4 compact DSV4.1) stay
/// strictly below this cutoff and run sequentially with zero helper wake cost.
/// From 2,048 rows up (`prefill512`=3,072, `prefill1024`=6,144,
/// `prefill2048`=12,288, `prefill4096`=24,576 rows), the lock-free persistent
/// [`GlobalGatherPool`] overlaps random DRAM/TLB misses across workers without
/// mutating mutexes on back-to-back chunks.
const PARALLEL_MIN_ROWS: usize = 2_048;

/// Minimum worker count for parallel direct gathers on an unpopulated `mmap`
/// (`>= PARALLEL_MIN_ROWS` rows). Overlapping cold random page faults across
/// four threads avoids QD=1 NVMe stalls when medium prefills (such as the
/// boot self-test's ~6,500-row tool step) run while the boot warm is still
/// reading dropped/cold pages.
const COLD_PARALLEL_WORKERS: usize = 4;

/// Stop-check cadence (in rows) for parallel direct gathers on an unpopulated
/// `mmap`, so SIGINT or prefetch abandonment observes cancellation within a
/// handful of cold faults rather than waiting for 16,384 rows.
const COLD_STOP_CHUNK_ROWS: usize = 256;

/// Per-worker destination weight byte floor at which `gather_direct_fixed`
/// switches from temporal copies to AVX2/SSE2 non-temporal streaming stores
/// (`_mm256_stream_si256` / `_mm_stream_si128`) followed by `_mm_sfence()`.
///
/// The destination is write-only pinned (`WRITECOMBINED`) or staging host
/// memory consumed by GPU DMA, never read back by the CPU. The previous
/// 4 MiB per-slice floor silently disabled NT stores on every TP4 compact
/// `prefill1024` (1.5 MiB), `prefill2048` (1.5 MiB/worker), and `prefill4096`
/// (3.0 MiB/worker at 2 workers, 1.5 MiB/worker at 4 workers). 256 KiB keeps
/// small C1-C16 decode gathers free of `_mm_sfence` overhead while engaging
/// 256-bit AVX2 NT streaming stores across every prefill slice and C32 wide
/// decode gather.
#[cfg(target_arch = "x86_64")]
const NT_MIN_BYTES: usize = 256 << 10;

/// Zero-`unsafe` SplitMix64 hasher for internal `u64` Engram row IDs, avoiding
/// SipHash-1-3 overhead on hot [`RowCache`] lookups/inserts (up to 4.19M rows).
#[derive(Default)]
struct RowIdHasher(u64);

impl std::hash::Hasher for RowIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

type RowIdMap<V> = std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<RowIdHasher>>;

/// Sentinel slot index indicating no neighbor in [`RowCache`]'s intrusive LRU list.
const LRU_NONE: u32 = u32::MAX;

/// Intrusive doubly-linked LRU node parallel to `weight_slab`/`scale_slab`.
#[derive(Debug, Clone, Copy)]
struct LruNode {
    row: u64,
    stamp: u64,
    prev: u32,
    next: u32,
}

/// Metadata for one cached row stored inside [`RowCache`]'s contiguous byte slabs.
#[derive(Debug, Clone, Copy)]
struct CachedMeta {
    /// Dense slot index in `weight_slab`, `scale_slab`, and `lru_nodes`.
    slot: u32,
    /// Logical clock value of the last hit or insert. Eviction takes the
    /// smallest unpinned stamp, so a prompt's working set that is still being
    /// used survives a later lane's read-ahead.
    stamp: u64,
    /// How many in-flight gathers still need this row. A pinned row is never
    /// evicted; dropping the last [`RowPins`] makes it evictable again.
    pins: u32,
    /// True iff `slot` is linked in the monotonic `lru_head..=lru_tail` list.
    /// Pinned rows and unpinned rows with historical stamps waiting in
    /// `reentered` keep `in_lru == false`.
    in_lru: bool,
}

/// Bounded row cache with O(1) SplitMix64 lookup, O(1) intrusive doubly-linked
/// LRU, pinning, and flat slab storage (two contiguous byte slabs instead of
/// two heap `Vec`s per row).
///
/// Normal unpinned hits and inserts run in strict O(1) with zero heap pushes
/// and zero stop-the-world heap consolidations. Rows that are pinned and later
/// unpinned with a stamp older than `lru_head` enter a tiny auxiliary min-heap
/// (`reentered`); `trim` compares `lru_tail`'s stamp against `reentered`'s
/// minimum stamp so exact global minimum-stamp eviction is preserved without
/// `O(M * P)` pinned thrashing.
#[derive(Debug)]
struct RowCache {
    rows: RowIdMap<CachedMeta>,
    weight_slab: Vec<u8>,
    scale_slab: Vec<u8>,
    lru_nodes: Vec<LruNode>,
    lru_head: u32,
    lru_tail: u32,
    weight_row: usize,
    scale_row: usize,
    free_slots: Vec<u32>,
    /// Auxiliary min-heap of `(stamp, row)` for unpinned rows whose latest
    /// stamp predates `lru_head` (empty on normal unpinned hit/insert traffic).
    reentered: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u64)>>,
    clock: u64,
    limit: usize,
    pinned_count: usize,
}

impl Default for RowCache {
    fn default() -> Self {
        Self::new(CACHE_ROWS)
    }
}

impl RowCache {
    fn new(limit: usize) -> Self {
        Self {
            rows: RowIdMap::default(),
            weight_slab: Vec::new(),
            scale_slab: Vec::new(),
            lru_nodes: Vec::new(),
            lru_head: LRU_NONE,
            lru_tail: LRU_NONE,
            weight_row: 0,
            scale_row: 0,
            free_slots: Vec::new(),
            reentered: std::collections::BinaryHeap::new(),
            clock: 0,
            limit: limit.max(1),
            pinned_count: 0,
        }
    }

    #[inline]
    fn lru_push_front(&mut self, slot: u32, row: u64, stamp: u64) {
        let old_head = self.lru_head;
        self.lru_nodes[slot as usize] = LruNode {
            row,
            stamp,
            prev: LRU_NONE,
            next: old_head,
        };
        if old_head != LRU_NONE {
            self.lru_nodes[old_head as usize].prev = slot;
        } else {
            self.lru_tail = slot;
        }
        self.lru_head = slot;
    }

    #[inline]
    fn lru_unlink(&mut self, slot: u32) {
        let node = self.lru_nodes[slot as usize];
        if node.prev != LRU_NONE {
            self.lru_nodes[node.prev as usize].next = node.next;
        } else {
            self.lru_head = node.next;
        }
        if node.next != LRU_NONE {
            self.lru_nodes[node.next as usize].prev = node.prev;
        } else {
            self.lru_tail = node.prev;
        }
        self.lru_nodes[slot as usize].prev = LRU_NONE;
        self.lru_nodes[slot as usize].next = LRU_NONE;
    }

    /// The row's `(weights, scales)` slices, with its recency stamped now. A
    /// hit is what keeps a working set alive; inserting is not by itself a "use".
    fn get(&mut self, row: u64) -> Option<(&[u8], &[u8])> {
        self.clock += 1;
        let clock = self.clock;
        let (slot, unpinned, was_in_lru) = {
            let entry = self.rows.get_mut(&row)?;
            entry.stamp = clock;
            let unpinned = entry.pins == 0;
            let was_in_lru = entry.in_lru;
            if unpinned {
                entry.in_lru = true;
            }
            (entry.slot, unpinned, was_in_lru)
        };
        if unpinned {
            if was_in_lru {
                if self.lru_head != slot {
                    self.lru_unlink(slot);
                    self.lru_push_front(slot, row, clock);
                } else {
                    self.lru_nodes[slot as usize].stamp = clock;
                }
            } else {
                // Row was waiting in `reentered`; now freshest at `clock`.
                // Its superseded `(old_stamp, row)` heap entry is ignored lazily.
                self.lru_push_front(slot, row, clock);
            }
        }
        let idx = slot as usize;
        let w_start = idx * self.weight_row;
        let s_start = idx * self.scale_row;
        Some((
            &self.weight_slab[w_start..w_start + self.weight_row],
            &self.scale_slab[s_start..s_start + self.scale_row],
        ))
    }

    fn insert(&mut self, row: u64, weights: impl AsRef<[u8]>, scales: impl AsRef<[u8]>) {
        let weights = weights.as_ref();
        let scales = scales.as_ref();
        if self.rows.contains_key(&row) {
            return;
        }
        if self.weight_row == 0 && self.scale_row == 0 && self.rows.is_empty() {
            self.weight_row = weights.len();
            self.scale_row = scales.len();
        }
        debug_assert_eq!(weights.len(), self.weight_row);
        debug_assert_eq!(scales.len(), self.scale_row);
        let slot = if let Some(slot) = self.free_slots.pop() {
            let idx = slot as usize;
            let w_start = idx * self.weight_row;
            let s_start = idx * self.scale_row;
            self.weight_slab[w_start..w_start + self.weight_row].copy_from_slice(weights);
            self.scale_slab[s_start..s_start + self.scale_row].copy_from_slice(scales);
            slot
        } else {
            let slot = self.lru_nodes.len() as u32;
            self.weight_slab.extend_from_slice(weights);
            self.scale_slab.extend_from_slice(scales);
            self.lru_nodes.push(LruNode {
                row,
                stamp: 0,
                prev: LRU_NONE,
                next: LRU_NONE,
            });
            slot
        };
        self.clock += 1;
        let stamp = self.clock;
        self.lru_push_front(slot, row, stamp);
        self.rows.insert(
            row,
            CachedMeta {
                slot,
                stamp,
                pins: 0,
                in_lru: true,
            },
        );
        self.trim();
    }

    /// Rebuild `reentered` only if stale pin/unpin entries outnumber live rows.
    fn consolidate_reentered(&mut self) {
        let bound = self.rows.len().saturating_mul(4).max(4096);
        if self.reentered.len() <= bound {
            return;
        }
        self.reentered = self
            .rows
            .iter()
            .filter(|(_, entry)| entry.pins == 0 && !entry.in_lru)
            .map(|(&row, entry)| std::cmp::Reverse((entry.stamp, row)))
            .collect();
    }

    /// Number of rows pinned by in-flight gathers. Exposed for the prefetch
    /// trace; not used by eviction (which checks each entry).
    fn pinned_rows(&self) -> usize {
        self.pinned_count
    }

    /// Pin rows already present. Returns rows that transitioned from unpinned
    /// to pinned (`pins: 0 -> 1`).
    #[cfg(test)]
    fn pin(&mut self, rows: &[u64]) -> Vec<u64> {
        self.pin_inner(rows, false)
    }

    /// Pin rows already present, recording every incremented row when
    /// `record_all_increments` is true so [`RowPins::drop`] balances duplicate
    /// row IDs and overlapping pin guards 1-to-1 without leaking `entry.pins`.
    fn pin_inner(&mut self, rows: &[u64], record_all_increments: bool) -> Vec<u64> {
        let mut pinned = Vec::new();
        for &row in rows {
            let unlink_slot = if let Some(entry) = self.rows.get_mut(&row) {
                let was_unpinned = entry.pins == 0;
                let unlink = if was_unpinned {
                    self.pinned_count += 1;
                    let was_in_lru = entry.in_lru;
                    entry.in_lru = false;
                    was_in_lru.then_some(entry.slot)
                } else {
                    None
                };
                entry.pins = entry.pins.saturating_add(1);
                if was_unpinned || record_all_increments {
                    pinned.push(row);
                }
                unlink
            } else {
                None
            };
            if let Some(slot) = unlink_slot {
                self.lru_unlink(slot);
            }
        }
        pinned
    }

    fn unpin(&mut self, rows: &[u64]) -> bool {
        let mut pushed = false;
        let mut any_unpinned = false;
        for &row in rows {
            let head_stamp =
                (self.lru_head != LRU_NONE).then(|| self.lru_nodes[self.lru_head as usize].stamp);
            let push_front = if let Some(entry) = self.rows.get_mut(&row) {
                if entry.pins > 0 {
                    entry.pins -= 1;
                    if entry.pins == 0 {
                        self.pinned_count -= 1;
                        any_unpinned = true;
                        if head_stamp.is_none_or(|hs| entry.stamp > hs) {
                            entry.in_lru = true;
                            Some((entry.slot, entry.stamp))
                        } else {
                            entry.in_lru = false;
                            self.reentered.push(std::cmp::Reverse((entry.stamp, row)));
                            pushed = true;
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((slot, stamp)) = push_front {
                self.lru_push_front(slot, row, stamp);
            }
        }
        if pushed {
            self.consolidate_reentered();
        }
        any_unpinned
    }

    /// Drop every unpinned row, returning how many were dropped.
    ///
    /// Called from the populated-mapping path, where the cache is unreachable:
    /// a request that ran mid-pass may have filled it, and no later stage can
    /// hit it. Pinned rows belong to gathers still in flight and stay.
    fn clear_unpinned(&mut self) -> usize {
        let before = self.rows.len();
        let free_slots = &mut self.free_slots;
        self.rows.retain(|_, entry| {
            if entry.pins > 0 {
                true
            } else {
                free_slots.push(entry.slot);
                false
            }
        });
        let dropped = before - self.rows.len();
        if dropped > 0 {
            self.lru_head = LRU_NONE;
            self.lru_tail = LRU_NONE;
            self.reentered.clear();
            if self.rows.is_empty() {
                self.rows.shrink_to_fit();
                self.weight_slab.clear();
                self.weight_slab.shrink_to_fit();
                self.scale_slab.clear();
                self.scale_slab.shrink_to_fit();
                self.lru_nodes.clear();
                self.lru_nodes.shrink_to_fit();
                self.free_slots.clear();
                self.free_slots.shrink_to_fit();
                self.reentered.shrink_to_fit();
            }
        }
        dropped
    }

    /// Pop stale entries from `reentered` and return the live minimum-stamp
    /// `(stamp, row)` waiting there, if any.
    #[inline]
    fn peek_reentered_live(&mut self) -> Option<(u64, u64)> {
        while let Some(&std::cmp::Reverse((stamp, row))) = self.reentered.peek() {
            let live = self
                .rows
                .get(&row)
                .is_some_and(|e| e.pins == 0 && !e.in_lru && e.stamp == stamp);
            if live {
                return Some((stamp, row));
            }
            self.reentered.pop();
        }
        None
    }

    /// Evict least-recently-used unpinned rows until the bound holds.
    fn trim(&mut self) {
        if self.rows.len() <= self.limit {
            return;
        }
        while self.rows.len() > self.limit {
            let lru_cand = (self.lru_tail != LRU_NONE).then(|| {
                let slot = self.lru_tail;
                let node = self.lru_nodes[slot as usize];
                (node.stamp, node.row, slot)
            });
            let re_cand = if self.reentered.is_empty() {
                None
            } else {
                self.peek_reentered_live()
            };
            match (lru_cand, re_cand) {
                (None, None) => break,
                (Some((l_stamp, l_row, l_slot)), Some((r_stamp, _))) if l_stamp <= r_stamp => {
                    self.lru_unlink(l_slot);
                    if let Some(removed) = self.rows.remove(&l_row) {
                        self.free_slots.push(removed.slot);
                    }
                }
                (Some((_, l_row, l_slot)), None) => {
                    self.lru_unlink(l_slot);
                    if let Some(removed) = self.rows.remove(&l_row) {
                        self.free_slots.push(removed.slot);
                    }
                }
                (_, Some((_, r_row))) => {
                    self.reentered.pop();
                    if let Some(removed) = self.rows.remove(&r_row) {
                        self.free_slots.push(removed.slot);
                    }
                }
            }
        }
    }
}

/// Shared row cache paired with a lock-free dirty flag so populated-mapping
/// direct/parallel gathers reclaim any unpinned rows filled during boot warm
/// overlap in one single-bit `Acquire` check (~0.3 ns steady-state, zero mutex).
#[derive(Debug, Default)]
struct SharedRowCache {
    inner: Mutex<RowCache>,
    has_unpinned: AtomicBool,
}

impl SharedRowCache {
    #[cfg(test)]
    fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(RowCache::new(capacity)),
            has_unpinned: AtomicBool::new(false),
        }
    }

    #[inline]
    fn lock(&self) -> std::sync::MutexGuard<'_, RowCache> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[inline]
    fn mark_has_unpinned(&self) {
        if !self.has_unpinned.load(Ordering::Relaxed) {
            self.has_unpinned.store(true, Ordering::Release);
        }
    }

    #[inline]
    fn clear_unpinned_if_dirty(&self) {
        if self.has_unpinned.load(Ordering::Acquire) {
            let mut cache = self.lock();
            cache.clear_unpinned();
            self.has_unpinned.store(false, Ordering::Release);
        }
    }
}

/// A set of rows pinned in a [`RowSource`]'s cache. The rows cannot be
/// evicted until this guard is dropped, which is when the gather that
/// prefetched them has been consumed.
#[derive(Debug)]
pub struct RowPins {
    cache: std::sync::Arc<SharedRowCache>,
    rows: Vec<u64>,
}

impl Drop for RowPins {
    fn drop(&mut self) {
        let mut cache = self.cache.lock();
        if cache.unpin(&self.rows) {
            self.cache.mark_has_unpinned();
        }
    }
}

/// Read counters a test or trace can inspect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SourceStats {
    /// Positional file reads issued (per plane, summed; a RAM plane such as
    /// resident scales issues none).
    pub reads: u64,
    /// Rows served from the cache.
    pub cache_hits: u64,
    /// Rows read from a plane. The cached path deduplicates a request and
    /// counts each distinct row once; a populated mapping's direct path reads
    /// in request order and counts each position, because it copies duplicate
    /// ids again instead of building a dedup map.
    pub row_reads: u64,
    /// Plane bytes actually read (resident-scale preload plus staged rows).
    /// A boot that only opens a source and makes its scales resident reports
    /// exactly the scales bytes here, which is how "weights stayed lazy" is
    /// checked.
    pub bytes_read: u64,
    /// Major page faults the staging thread took while it read rows
    /// (`getrusage(RUSAGE_THREAD).ru_majflt` across each stage, summed over
    /// a parallel stage's workers). A populated mapping whose pages the
    /// kernel evicted pays one disk read per fault here, on the request's
    /// critical path; a resident plane reports zero.
    pub major_faults: u64,
}

/// The calling thread's major page-fault count (`ru_majflt` for
/// `RUSAGE_THREAD`); `0` where the platform has no per-thread count.
#[must_use]
pub fn thread_major_faults() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: `getrusage` writes one `libc::rusage` for RUSAGE_THREAD into
        // the live, correctly sized `usage` and touches nothing else.
        let code = unsafe { libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) };
        if code != 0 {
            return 0;
        }
        // SAFETY: `getrusage` returned 0, so it initialised the whole struct.
        let usage = unsafe { usage.assume_init() };
        u64::try_from(usage.ru_majflt).unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// One coalesced run's bytes, read by a [`RowReadPool`] worker: both planes'
/// bytes for `count` adjacent rows starting at `first`, plus the file reads
/// and bytes that read cost. The staging caller scatters it into its output
/// and accounts its stats; it inserts the run into the shared cache only when
/// the source is not reading a populated mapping.
#[derive(Debug, Clone)]
pub struct RunRead {
    pub first: u64,
    pub count: u64,
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
    pub reads: u64,
    pub bytes: u64,
}

/// The host page size used to align a plane mapping.
fn page_size() -> u64 {
    // SAFETY: `sysconf` with a valid name is thread-safe and reads no memory.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 {
        size as u64
    } else {
        4096
    }
}

/// Free memory the kernel reports in `/proc/meminfo`'s `MemAvailable`. Other
/// platforms report `None`, which refuses the boot-time residency pass
/// ([`super::resident`]) rather than guessing.
#[cfg(target_os = "linux")]
pub(super) fn available_memory_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
}

/// Whether the process's effective capabilities include `CAP_IPC_LOCK`
/// (bit 14 of `CapEff` in `/proc/self/status`), which lifts
/// `RLIMIT_MEMLOCK` for `mlock`.
#[cfg(target_os = "linux")]
fn has_ipc_lock_capability() -> bool {
    const CAP_IPC_LOCK: u32 = 14;
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("CapEff:"))
                .and_then(|hex| u64::from_str_radix(hex.trim(), 16).ok())
        })
        .is_some_and(|caps| caps & (1 << CAP_IPC_LOCK) != 0)
}

/// What a process's cgroup lets it lock, as [`cgroup_headroom`] read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgroupHeadroom {
    /// No cgroup v2 level above the process has a memory limit.
    Unlimited,
    /// The smallest headroom over every limited level.
    Limited(u64),
    /// The limit cannot be read: a cgroup v1 memory controller, no v2 entry
    /// in `/proc/self/cgroup`, a mount that is not cgroup v2, or a limited
    /// level whose `memory.current`/`memory.stat` is unreadable. The lock's
    /// admission refuses on it: a v1 container's limit is invisible in the
    /// host's `MemAvailable`, and admitting against host RAM can lock pages
    /// the container does not have.
    Unknown,
}

/// Memory this process's cgroup v2 hierarchy can still give it: the smallest
/// `memory.max − memory.current + active_file + inactive_file + slab_reclaimable`
/// over its cgroup and every visible ancestor with a limit.
///
/// A container's limit is invisible in the host's `/proc/meminfo`: the
/// builder runs four ranks in a 384 GiB cgroup on a host whose
/// `MemAvailable` is larger. Locked pages cannot be reclaimed, so the lock's
/// admission must see the smaller of the two; clean page cache and reclaimable
/// kernel slabs (dentry/inode caches, matching `/proc/meminfo`'s
/// `MemAvailable`) are reclaimable and count as headroom. A hierarchy this
/// cannot read is [`CgroupHeadroom::Unknown`], never "no limit".
#[cfg(target_os = "linux")]
pub(super) fn cgroup_headroom() -> CgroupHeadroom {
    let Ok(own) = std::fs::read_to_string("/proc/self/cgroup") else {
        return CgroupHeadroom::Unknown;
    };
    let root = std::path::Path::new("/sys/fs/cgroup");
    let Some(path) = cgroup_v2_path(&own) else {
        return CgroupHeadroom::Unknown;
    };
    if !root.join("cgroup.controllers").is_file() {
        return CgroupHeadroom::Unknown;
    }
    let mut dir = root.join(path.trim_start_matches('/'));
    // Under a cgroup namespace the path may name a directory this mount does
    // not show; the mount root is then the process's own cgroup.
    if !dir.is_dir() {
        dir = root.to_path_buf();
    }
    let mut headroom = CgroupHeadroom::Unlimited;
    loop {
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
        // A level without `memory.max` (the root, or a cgroup whose parent
        // does not delegate the memory controller) has no limit of its own.
        if let Some(max) = read("memory.max") {
            let level = cgroup_level_headroom(
                &max,
                read("memory.current").as_deref(),
                read("memory.stat").as_deref(),
            );
            headroom = match (headroom, level) {
                (CgroupHeadroom::Unknown, _) | (_, CgroupHeadroom::Unknown) => {
                    CgroupHeadroom::Unknown
                }
                (CgroupHeadroom::Limited(best), CgroupHeadroom::Limited(level)) => {
                    CgroupHeadroom::Limited(best.min(level))
                }
                (CgroupHeadroom::Unlimited, level) | (level, CgroupHeadroom::Unlimited) => level,
            };
        }
        if dir == root {
            break;
        }
        match dir.parent() {
            Some(parent) if parent.starts_with(root) => dir = parent.to_path_buf(),
            _ => break,
        }
    }
    headroom
}

#[cfg(not(target_os = "linux"))]
pub(super) fn cgroup_headroom() -> CgroupHeadroom {
    CgroupHeadroom::Unknown
}

/// The process's cgroup v2 path from `/proc/self/cgroup`, or `None` when
/// there is no `0::` entry or a v1 hierarchy carries the memory controller
/// (a hybrid host then limits memory where the v2 files cannot see it).
fn cgroup_v2_path(own: &str) -> Option<&str> {
    let mut v2 = None;
    for line in own.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() {
            v2 = Some(path.trim());
        } else if controllers.split(',').any(|name| name == "memory") {
            return None;
        }
    }
    v2
}

/// One cgroup level's headroom from its `memory.max`, `memory.current` and
/// `memory.stat` text: unlimited for `max`, unknown when a limited level's
/// other files are missing or unparsable. Counts reclaimable page cache
/// (`active_file` + `inactive_file`) and reclaimable kernel slab
/// (`slab_reclaimable`) as headroom, matching `/proc/meminfo`'s `MemAvailable`.
/// An over-limit level keeps only the reclaimable memory left past the overrun.
fn cgroup_level_headroom(max: &str, current: Option<&str>, stat: Option<&str>) -> CgroupHeadroom {
    let max = max.trim();
    if max == "max" {
        return CgroupHeadroom::Unlimited;
    }
    let (Ok(max), Some(Ok(current)), Some(stat)) = (
        max.parse::<u64>(),
        current.map(|current| current.trim().parse::<u64>()),
        stat,
    ) else {
        return CgroupHeadroom::Unknown;
    };
    let reclaimable: u64 = stat
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(' ')?;
            matches!(key, "active_file" | "inactive_file" | "slab_reclaimable")
                .then(|| value.trim().parse::<u64>().ok())
                .flatten()
        })
        .sum();
    CgroupHeadroom::Limited(
        max.saturating_add(reclaimable)
            .saturating_sub(current)
            .min(max),
    )
}

/// Bytes this process already holds locked (`VmLck` in `/proc/self/status`):
/// Engram's own planes and any other `mlock` (`ember-cuda` pins host blocks),
/// all charged to the one `RLIMIT_MEMLOCK`. `None` where it cannot be read.
#[cfg(target_os = "linux")]
pub(super) fn locked_vm_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmLck:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
}

#[cfg(not(target_os = "linux"))]
pub(super) fn locked_vm_bytes() -> Option<u64> {
    None
}

#[cfg(not(target_os = "linux"))]
pub(super) fn available_memory_bytes() -> Option<u64> {
    None
}

/// Immutable resident scale-plane backing shared across ranks in one world.
#[derive(Debug, Clone)]
enum SharedScales {
    Ram(Arc<Vec<u8>>),
    Huge(Arc<HugePlane>),
}

impl SharedScales {
    fn into_backing(self) -> Backing {
        match self {
            SharedScales::Ram(bytes) => Backing::Ram(bytes),
            SharedScales::Huge(plane) => Backing::Huge(plane),
        }
    }
}

enum PlaneSlot<V> {
    Loading,
    Ready(V),
}

/// Lock-free-during-I/O single-flight map: the first rank for a key populates
/// it without holding the mutex; peer ranks wait on the condvar and clone the
/// resulting `Arc` handle. Errors and panics remove the `Loading` entry so
/// callers fail cleanly without deadlocking or caching failures.
struct SingleFlightMap<K, V> {
    entries: Mutex<std::collections::HashMap<K, PlaneSlot<V>>>,
    cv: Condvar,
}

impl<K, V> Default for SingleFlightMap<K, V> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(std::collections::HashMap::new()),
            cv: Condvar::new(),
        }
    }
}

impl<K, V> std::fmt::Debug for SingleFlightMap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = self
            .entries
            .lock()
            .map(|guard| guard.len())
            .unwrap_or_default();
        f.debug_struct("SingleFlightMap")
            .field("entries", &len)
            .finish()
    }
}

impl<K, V> SingleFlightMap<K, V>
where
    K: Eq + std::hash::Hash + Clone,
    V: Clone,
{
    fn get_or_try_init(&self, key: K, init: impl FnOnce() -> Result<V>) -> Result<(V, bool)> {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match guard.get(&key) {
                Some(PlaneSlot::Ready(value)) => return Ok((value.clone(), false)),
                Some(PlaneSlot::Loading) => {
                    guard = self
                        .cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                None => {
                    guard.insert(key.clone(), PlaneSlot::Loading);
                    drop(guard);
                    break;
                }
            }
        }

        struct LoadingGuard<'a, K: Eq + std::hash::Hash, V> {
            map: &'a SingleFlightMap<K, V>,
            key: Option<K>,
        }
        impl<K: Eq + std::hash::Hash, V> Drop for LoadingGuard<'_, K, V> {
            fn drop(&mut self) {
                if let Some(key) = self.key.take() {
                    let mut guard = self
                        .map
                        .entries
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if matches!(guard.get(&key), Some(PlaneSlot::Loading)) {
                        guard.remove(&key);
                    }
                    self.map.cv.notify_all();
                }
            }
        }

        let mut cleanup = LoadingGuard {
            map: self,
            key: Some(key.clone()),
        };
        let value = init()?;
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, PlaneSlot::Ready(value.clone()));
        cleanup.key = None;
        self.cv.notify_all();
        Ok((value, true))
    }
}

static NEXT_BACKING_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_backing_id() -> u64 {
    NEXT_BACKING_ID.fetch_add(1, Ordering::Relaxed)
}

/// Borrowed read-only slices of a populated [`RowSource`]'s weight and scale
/// planes, together with its table row count and row strides.
#[derive(Debug, Clone, Copy)]
pub struct PopulatedPlaneSlices<'a> {
    pub weights: &'a [u8],
    pub scales: &'a [u8],
    pub rows: u64,
    pub weight_row: usize,
    pub scale_row: usize,
}

/// Process-unique immutable identity of a slice-backed Engram table shared
/// across local ranks in the same process (e.g. DP4-EP4 `SpanLocal` tables
/// opened through [`SharedEngramPlanes`]).
///
/// Two [`RowSource`] handles return equal keys only when both their weight and
/// scale planes originated from the same immutable shared allocation (or
/// [`RowSource::fork_readers`]) with identical layer and row geometry. Sharded
/// per-rank tables (`HeadPartitioned`) open distinct extents and receive
/// distinct IDs, so they never alias. Monotonic IDs avoid address-reuse ABA
/// after a source is dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SharedBackingKey {
    pub layer: u32,
    pub rows: u64,
    pub weight_row: u64,
    pub scale_row: u64,
    weight_id: u64,
    scale_id: u64,
}

/// Cross-rank single-flight cache of immutable Engram weight mappings and
/// resident scale planes scoped to one same-process world.
///
/// Ranks sharing identical full Engram tables reuse one read-only `mmap`
/// (`Arc<MappedPlane>`) and one resident scale copy (`Arc<Vec<u8>>` or
/// `Arc<HugePlane>`) after each rank independently verifies package
/// authentication and file stamps. Sharded tables whose per-rank extents
/// differ miss cleanly and stay rank-local.
#[derive(Debug, Default)]
pub struct SharedEngramPlanes {
    weights: SingleFlightMap<FileExtent, (MappedWeights, u64)>,
    scales: SingleFlightMap<FileExtent, (SharedScales, u64)>,
    /// Single pre-load host-memory snapshot shared across every rank opening
    /// tables in the same `--gpus` process, guaranteeing identical auto-fit
    /// placement across ranks even as rank 0 loads resident scale planes.
    host_memory: std::sync::OnceLock<(Option<u64>, CgroupHeadroom)>,
}

impl SharedEngramPlanes {
    pub(super) fn host_memory_snapshot(&self) -> (Option<u64>, CgroupHeadroom) {
        *self
            .host_memory
            .get_or_init(|| (available_memory_bytes(), cgroup_headroom()))
    }
}

fn file_extent_for_path(path: &std::path::Path, offset: u64, bytes: u64) -> Result<FileExtent> {
    let meta = std::fs::metadata(path).map_err(|error| {
        Error::Container(format!(
            "engram plane stat {} failed: {error}",
            path.display()
        ))
    })?;
    Ok(FileExtent {
        device: std::os::unix::fs::MetadataExt::dev(&meta),
        inode: std::os::unix::fs::MetadataExt::ino(&meta),
        offset,
        bytes,
    })
}

#[cfg(test)]
fn open_weight_plane(weights: &crate::payload2::EngramPlaneSpan) -> Result<Backing> {
    open_weight_plane_shared_with(weights, None, true).map(|(backing, _)| backing)
}

fn open_weight_plane_shared_with(
    weights: &crate::payload2::EngramPlaneSpan,
    shared: Option<&SharedEngramPlanes>,
    allow_mapped: bool,
) -> Result<(Backing, u64)> {
    if allow_mapped && weights.bytes > 0 {
        if let Some(cache) = shared {
            if let Ok(extent) = file_extent_for_path(&weights.file, weights.offset, weights.bytes) {
                if let Ok(((mw, id), _)) = cache.weights.get_or_try_init(extent, || {
                    let file = File::open(&weights.file).map_err(|error| {
                        Error::Container(format!(
                            "engram weight plane open {} failed: {error}",
                            weights.file.display()
                        ))
                    })?;
                    match Backing::map_plane(&file, weights.offset, weights.bytes)? {
                        Backing::Mapped { map, base, len } => {
                            Ok((MappedWeights { map, base, len }, next_backing_id()))
                        }
                        _ => Err(Error::Container(
                            "engram weight plane mapping produced a non-mapped backing".to_string(),
                        )),
                    }
                }) {
                    return Ok((
                        Backing::Mapped {
                            map: mw.map,
                            base: mw.base,
                            len: mw.len,
                        },
                        id,
                    ));
                }
            }
        } else if let Ok(file) = File::open(&weights.file) {
            // The descriptor is dropped after mapping is fine: the mapping
            // keeps the pages valid on POSIX.
            if let Ok(mapped) = Backing::map_plane(&file, weights.offset, weights.bytes) {
                return Ok((mapped, next_backing_id()));
            }
        }
    }
    Ok((
        Backing::Direct {
            reader: crate::direct_io::DirectReader::open(&weights.file)?,
            base: weights.offset,
            len: weights.bytes,
        },
        next_backing_id(),
    ))
}

fn load_scales_resident(
    scales: &crate::payload2::EngramPlaneSpan,
    layer: u32,
) -> Result<SharedScales> {
    let reader = crate::direct_io::DirectReader::open(&scales.file)?;
    let mut backing = Backing::Direct {
        reader,
        base: scales.offset,
        len: scales.bytes,
    };
    let len = backing.len();
    if let Some(mut plane) = usize::try_from(len).ok().and_then(HugePlane::new_preferred) {
        backing.copy_into_parallel(0, plane.as_mut_slice(), "scales", layer)?;
        plane.try_collapse();
        return Ok(SharedScales::Huge(Arc::new(plane)));
    }
    let plane = backing.read(0, len, "scales", layer)?;
    Ok(SharedScales::Ram(Arc::new(plane)))
}

/// One table's rows, from RAM or one open file.
#[derive(Debug)]
pub struct RowSource {
    layer: u32,
    rows: u64,
    weight_row: u64,
    scale_row: u64,
    weights: Backing,
    scales: Backing,
    /// Shared so a submitted gather thread and the foreground stager see the
    /// same rows and pins. The lock is held only for cache bookkeeping, never
    /// across a plane read.
    cache: std::sync::Arc<SharedRowCache>,
    /// The package's foreground/background coordinator, when this source was
    /// opened for a serving request. Staging holds a foreground guard so the
    /// deferred byte pass cannot read a competing plane.
    pacing: Option<std::sync::Arc<crate::payload2::VerifyPacing>>,
    pub stats: SourceStats,
    /// Bytes of this table's weight plane served from a read-only mapping (0
    /// when the plane is read positionally or is resident in RAM). A mapping
    /// is not a read, so `stats.bytes_read` stays zero at boot for it.
    pub mapped_weight_bytes: u64,
    /// Reusable scratch buffers for cached/disk staging (`0 B` on populated
    /// mapped sources).
    stage_scratch: StageScratch,
    /// Process-unique monotonic `(weight_id, scale_id)` shared across forks
    /// and [`SharedEngramPlanes`] cache hits.
    backing_id: (u64, u64),
}

impl RowSource {
    /// A source over planes already materialized in memory (tests, small
    /// synthetic tables, resident scales).
    pub fn ram(
        layer: u32,
        rows: u64,
        weight_row: u64,
        scale_row: u64,
        weights: Vec<u8>,
        scales: Vec<u8>,
    ) -> Result<Self> {
        let source = RowSource {
            layer,
            rows,
            weight_row,
            scale_row,
            weights: Backing::Ram(std::sync::Arc::new(weights)),
            scales: Backing::Ram(std::sync::Arc::new(scales)),
            cache: std::sync::Arc::new(SharedRowCache::default()),
            pacing: None,
            stats: Default::default(),
            mapped_weight_bytes: 0,
            stage_scratch: StageScratch::default(),
            backing_id: (next_backing_id(), next_backing_id()),
        };
        source.check_planes()?;
        Ok(source)
    }

    /// A source reading both planes of one table out of an open file by
    /// positional read. The plane refs are file-relative.
    pub fn disk(
        layer: u32,
        rows: u64,
        weight_row: u64,
        scale_row: u64,
        weights: PlaneRef,
        scales: PlaneRef,
        file: File,
    ) -> Result<Self> {
        let scales_file = file.try_clone()?;
        let source = RowSource {
            layer,
            rows,
            weight_row,
            scale_row,
            weights: Backing::Disk {
                file,
                base: weights.offset,
                len: weights.bytes,
            },
            scales: Backing::Disk {
                file: scales_file,
                base: scales.offset,
                len: scales.bytes,
            },
            cache: std::sync::Arc::new(SharedRowCache::default()),
            pacing: None,
            stats: Default::default(),
            mapped_weight_bytes: 0,
            stage_scratch: StageScratch::default(),
            backing_id: (next_backing_id(), next_backing_id()),
        };
        source.check_planes()?;
        Ok(source)
    }

    /// A source whose both planes are read-only memory mappings of `file`'s
    /// plane extents. Rows are copied out of the mapping instead of read
    /// positionally, so [`SourceStats::reads`] stays zero. The payload-2 path
    /// maps only the weight plane (scales are made resident); this maps both
    /// so a test can compare mapped and disk bytes over one file.
    pub fn mapped(
        layer: u32,
        rows: u64,
        weight_row: u64,
        scale_row: u64,
        weights: PlaneRef,
        scales: PlaneRef,
        file: File,
    ) -> Result<Self> {
        let weights_backing = Backing::map_plane(&file, weights.offset, weights.bytes)?;
        let scales_backing = Backing::map_plane(&file, scales.offset, scales.bytes)?;
        let source = RowSource {
            layer,
            rows,
            weight_row,
            scale_row,
            mapped_weight_bytes: weights_backing.mapped_bytes(),
            weights: weights_backing,
            scales: scales_backing,
            cache: std::sync::Arc::new(SharedRowCache::default()),
            pacing: None,
            stats: Default::default(),
            stage_scratch: StageScratch::default(),
            backing_id: (next_backing_id(), next_backing_id()),
        };
        source.check_planes()?;
        Ok(source)
    }

    /// A source over a payload-format-2 package's signed Engram planes.
    ///
    /// The planes are read at their stored offsets in the package files, not
    /// from the synthetic image: opening the source reads no plane byte, and a
    /// row fetch reads only the rows it asked for. The weight plane is a
    /// read-only mapping by default — its rows are served from page cache,
    /// which is what the boot-time warm ([`super::resident`]) fills — with
    /// direct I/O used for disk-placed tables or when mapping fails. Scales
    /// stay direct so [`Self::make_scales_resident`] reads and accounts for
    /// them as before. The on-fault file stamp check runs before any handle is
    /// handed to a request.
    pub fn for_payload2(
        p2: &crate::payload2::Payload2,
        table: &super::EngramTable,
    ) -> Result<Self> {
        let (source, _) = Self::for_payload2_shared(p2, table, None)?;
        Ok(source)
    }

    /// Open a payload-format-2 row source, optionally sharing read-only weight
    /// mappings and resident scale planes across ranks through `shared`.
    ///
    /// Returns `(source, scales_already_resident)`. When `shared` is `Some`,
    /// the first rank to open a scale extent loads it once via direct I/O and
    /// accounts for its read in `source.stats`; peer ranks reuse the same
    /// immutable `Arc` backing with zero additional disk reads.
    pub(super) fn for_payload2_shared(
        p2: &crate::payload2::Payload2,
        table: &super::EngramTable,
        shared: Option<&SharedEngramPlanes>,
    ) -> Result<(Self, bool)> {
        Self::for_payload2_shared_with_backing(p2, table, shared, super::TableBacking::Resident)
    }

    /// Like [`Self::for_payload2_shared`], honoring an explicit per-table
    /// [`super::TableBacking`] (`Resident` maps when allowed; `Disk` forces
    /// direct I/O + bounded `RowCache` without mapping the weight plane).
    pub(super) fn for_payload2_shared_with_backing(
        p2: &crate::payload2::Payload2,
        table: &super::EngramTable,
        shared: Option<&SharedEngramPlanes>,
        backing: super::TableBacking,
    ) -> Result<(Self, bool)> {
        p2.require_authenticated()?;
        p2.check_engram_plane_stamps(table.layer, table.selected.rank)?;
        let weights = p2.engram_plane_span(table.layer, table.selected.rank, true)?;
        let scales = p2.engram_plane_span(table.layer, table.selected.rank, false)?;
        let (weight_row, scale_row) = table.row_geometry();
        let allow_mapped = backing == super::TableBacking::Resident;
        let (weights_backing, weight_id) =
            open_weight_plane_shared_with(&weights, shared, allow_mapped)?;
        let mapped_weight_bytes = weights_backing.mapped_bytes();
        let mut stats = SourceStats::default();
        let (scales_backing, scale_id, scales_already_resident) = if let Some(cache) = shared {
            let extent = file_extent_for_path(&scales.file, scales.offset, scales.bytes)?;
            let ((shared_scales, id), loaded_from_disk) =
                cache.scales.get_or_try_init(extent, || {
                    load_scales_resident(&scales, table.layer).map(|s| (s, next_backing_id()))
                })?;
            if loaded_from_disk {
                stats.reads += 1;
                stats.bytes_read += scales.bytes;
            }
            (shared_scales.into_backing(), id, true)
        } else {
            let scale_reader = crate::direct_io::DirectReader::open(&scales.file)?;
            (
                Backing::Direct {
                    reader: scale_reader,
                    base: scales.offset,
                    len: scales.bytes,
                },
                next_backing_id(),
                false,
            )
        };
        let source = RowSource {
            layer: table.layer,
            rows: table.selected.rows,
            weight_row,
            scale_row,
            weights: weights_backing,
            scales: scales_backing,
            cache: std::sync::Arc::new(SharedRowCache::default()),
            pacing: Some(p2.pacing()),
            stats,
            mapped_weight_bytes,
            stage_scratch: StageScratch::default(),
            backing_id: (weight_id, scale_id),
        };
        source.check_planes()?;
        Ok((source, scales_already_resident))
    }

    /// Declared byte length of the scales plane backing this source.
    #[must_use]
    pub(super) fn scales_len(&self) -> u64 {
        self.scales.len()
    }

    /// Process-unique immutable identity for cross-rank gather coalescing when
    /// both planes expose immutable in-memory slices.
    #[must_use]
    pub fn shared_backing_key(&self) -> Option<SharedBackingKey> {
        let _ = (self.weights.as_slice()?, self.scales.as_slice()?);
        Some(SharedBackingKey {
            layer: self.layer,
            rows: self.rows,
            weight_row: self.weight_row,
            scale_row: self.scale_row,
            weight_id: self.backing_id.0,
            scale_id: self.backing_id.1,
        })
    }

    /// Borrow both immutable plane slices directly when both planes are
    /// slice-backed (`mmap`, RAM, or hugetlb) and cover `rows * row_bytes`,
    /// regardless of whether the boot resident warm has finished yet.
    #[must_use]
    pub fn slice_backed_planes(&self) -> Option<PopulatedPlaneSlices<'_>> {
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let w_lim = usize::try_from(self.rows.checked_mul(self.weight_row)?).ok()?;
        let s_lim = usize::try_from(self.rows.checked_mul(self.scale_row)?).ok()?;
        let w = self.weights.as_slice()?;
        let s = self.scales.as_slice()?;
        (w_lim <= w.len() && s_lim <= s.len()).then_some(PopulatedPlaneSlices {
            weights: &w[..w_lim],
            scales: &s[..s_lim],
            rows: self.rows,
            weight_row,
            scale_row,
        })
    }

    /// Borrow both immutable plane slices directly when the weight mapping is
    /// already populated and both planes cover `rows * row_bytes`.
    #[must_use]
    pub fn populated_plane_slices(&self) -> Option<PopulatedPlaneSlices<'_>> {
        if !self.weights.mapped_populated() {
            return None;
        }
        self.slice_backed_planes()
    }

    /// Whether the boot resident warm has marked this source's weight mapping
    /// fully populated.
    #[must_use]
    pub fn is_weights_populated(&self) -> bool {
        self.weights.mapped_populated()
    }

    /// Whether both planes are pinned/resident with zero file major faults
    /// (`mlock`ed weights and RAM/hugetlb/`mlock`ed scales).
    #[must_use]
    pub fn is_weights_locked(&self) -> bool {
        self.weights.mapped_locked() && self.scales.no_file_faults()
    }

    /// Enter a foreground gather guard when this source reads an unpopulated
    /// `mmap`, pausing concurrent [`super::EngramResidentWarm`] chunks until
    /// dropped. Returns `None` with one atomic load once populated.
    #[must_use]
    pub fn enter_foreground_gather(&self) -> Option<ForegroundGatherGuard> {
        self.weights.enter_foreground()
    }

    /// Account for rows read directly from [`Self::populated_plane_slices`] or
    /// [`Self::slice_backed_planes`] by a cooperative cross-rank gather.
    pub fn record_direct_row_reads(&mut self, rows: u64) {
        self.record_direct_gather_stats(rows, 0);
    }

    /// Account for rows and major page faults observed by a cooperative
    /// cross-rank gather over slice-backed planes.
    pub fn record_direct_gather_stats(&mut self, rows: u64, major_faults: u64) {
        self.stats.row_reads += rows;
        self.stats.bytes_read += rows * (self.weight_row + self.scale_row);
        self.stats.major_faults += major_faults;
    }

    /// A read-ahead fork: its own plane handles and mutable scratch, but the
    /// same row cache and pins as this source. The foreground stager and a
    /// submitted gather can then read concurrently while sharing warm rows.
    pub fn fork_readers(&self) -> Result<Self> {
        Ok(Self {
            layer: self.layer,
            rows: self.rows,
            weight_row: self.weight_row,
            scale_row: self.scale_row,
            weights: self.weights.fork()?,
            scales: self.scales.fork()?,
            cache: std::sync::Arc::clone(&self.cache),
            pacing: self.pacing.clone(),
            stats: SourceStats::default(),
            mapped_weight_bytes: self.mapped_weight_bytes,
            stage_scratch: StageScratch::default(),
            backing_id: self.backing_id,
        })
    }

    /// The mapping this source serves weight rows from, when its weight plane
    /// is mapped. `None` for a RAM, disk or direct source: the boot-time warm
    /// then has nothing it could make resident.
    #[must_use]
    pub fn mapped_weights(&self) -> Option<MappedWeights> {
        match &self.weights {
            Backing::Mapped { map, base, len } => Some(MappedWeights {
                map: std::sync::Arc::clone(map),
                base: *base,
                len: *len,
            }),
            _ => None,
        }
    }

    /// Bytes of the resident scales plane in kernel-confirmed 2 MiB huge pages
    /// (`MAP_HUGETLB` or synchronously collapsed 2 MiB THP): the plane length
    /// when 2 MiB pages were confirmed, 0 otherwise.
    #[must_use]
    pub fn scales_huge_bytes(&self) -> u64 {
        match &self.scales {
            Backing::Huge(bytes) if bytes.is_confirmed_huge() => bytes.len() as u64,
            _ => 0,
        }
    }

    /// Read the whole scales plane into RAM once. Later scale fetches never
    /// touch the file.
    ///
    /// Allocates 2 MiB hugetlb pages when the static pool can serve it, and
    /// falls back to a strictly 2 MiB-aligned anonymous THP mapping
    /// (`MADV_HUGEPAGE` + best-effort `MADV_COLLAPSE`) filled via zero-bounce
    /// parallel striped `O_DIRECT` when no static hugepage pool is reserved,
    /// falling back to a plain heap `Vec<u8>` if `mmap` is unavailable.
    pub fn make_scales_resident(&mut self) -> Result<()> {
        if matches!(self.scales, Backing::Ram(_) | Backing::Huge(_)) {
            return Ok(());
        }
        let len = self.scales.len();
        let disk = self.scales.is_disk();
        if let Some(mut plane) = usize::try_from(len).ok().and_then(HugePlane::new_preferred) {
            // Copy straight into the 2 MiB-aligned plane in parallel
            // zero-bounce stripes: one pass, no transient heap copy.
            self.scales
                .copy_into_parallel(0, plane.as_mut_slice(), "scales", self.layer)?;
            plane.try_collapse();
            if disk {
                self.stats.reads += 1;
                self.stats.bytes_read += len;
            }
            self.scales = Backing::Huge(std::sync::Arc::new(plane));
            return Ok(());
        }
        let plane = self.scales.read(0, len, "scales", self.layer)?;
        if disk {
            self.stats.reads += 1;
            self.stats.bytes_read += len;
        }
        self.scales = Backing::Ram(std::sync::Arc::new(plane));
        Ok(())
    }

    fn check_planes(&self) -> Result<()> {
        for (plane, bytes, backing) in [
            ("weights", self.rows * self.weight_row, &self.weights),
            ("scales", self.rows * self.scale_row, &self.scales),
        ] {
            if backing.len() != bytes {
                return Err(Error::Container(format!(
                    "engram table {} {plane} plane is {} B; {} row(s) need {bytes} B",
                    self.layer,
                    backing.len(),
                    self.rows
                )));
            }
        }
        Ok(())
    }

    /// Stage `rows` compactly: weights then scales bytes for each requested
    /// row, in request order, duplicates repeated. Underneath, duplicates
    /// collapse, misses coalesce into runs, and cached rows are copied.
    pub fn stage(&mut self, rows: &[u64]) -> Result<(Vec<u8>, Vec<u8>)> {
        self.stage_with(rows, None, &|| false)
    }

    /// [`Self::stage`], consulting `stop` before each [`STAGE_CHUNK_BYTES`]
    /// chunk of a run.
    ///
    /// The stop form a SIGINT drain uses: the Engram mailbox worker passes its
    /// cancel flag, so a gather that was in flight when the signal arrived
    /// returns at its next chunk instead of reading the whole run. A `true`
    /// answer returns an error and stages nothing; the caller decides what a
    /// stopped gather means (the delivery maps it to its `Cancelled` failure).
    pub fn stage_until(
        &mut self,
        rows: &[u64],
        stop: &dyn Fn() -> bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.stage_with(rows, None, stop)
    }

    /// Stage compact rows from signed hash ids; a negative id is DEAD and
    /// zero-fills that position in both planes. Positive ids are rows.
    ///
    /// A DEAD position is read as row 0 first and then zeroed, so one extra
    /// row-0 read per request is acceptable; the request order and duplicates
    /// are preserved.
    pub fn stage_ids(&mut self, ids: &[i64]) -> Result<(Vec<u8>, Vec<u8>)> {
        self.stage_ids_until(ids, &|| false)
    }

    /// [`Self::stage_ids`], with the [`Self::stage_until`] stop check.
    ///
    /// This is the shape the Engram mailbox worker calls: its gather runs on a
    /// worker thread the SIGINT drain joins, so it must be able to return
    /// between chunks. A populated weight mapping takes the direct path
    /// ([`Self::stage_ids_direct`]), which copies each position straight out of
    /// the mapping instead of building a dedup map and two `Vec`s per row.
    pub fn stage_ids_until(
        &mut self,
        ids: &[i64],
        stop: &dyn Fn() -> bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let mut weights = vec![0u8; ids.len() * weight_row];
        let mut scales = vec![0u8; ids.len() * scale_row];
        if self.weights.mapped_populated() {
            self.stage_ids_direct(ids, &mut weights, &mut scales, stop)?;
        } else {
            self.stage_ids_cached_into(ids, &mut weights, &mut scales, stop)?;
        }
        Ok((weights, scales))
    }

    /// Stage compact rows straight into caller-owned output slices.
    ///
    /// The mailbox uses this to fill a staging frame (or a lookahead buffer)
    /// in place: `stage_ids_until` would allocate both planes and then copy
    /// them again. The bytes, order and DEAD zero-fill are identical to
    /// [`Self::stage_ids_until`]; both populated-mapping and cached/disk paths
    /// scatter straight into `weights`/`scales` with zero temporary plane
    /// allocations.
    ///
    /// `weights` must hold `ids.len() * weight_row` bytes and `scales`
    /// `ids.len() * scale_row`; anything else is a caller bug and fails before
    /// a row is read.
    pub fn stage_ids_into(
        &mut self,
        ids: &[i64],
        weights: &mut [u8],
        scales: &mut [u8],
        stop: &dyn Fn() -> bool,
    ) -> Result<()> {
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let expected_weights = ids
            .len()
            .checked_mul(weight_row)
            .ok_or_else(|| Error::Container("engram weight output overflows usize".to_string()))?;
        let expected_scales = ids
            .len()
            .checked_mul(scale_row)
            .ok_or_else(|| Error::Container("engram scale output overflows usize".to_string()))?;
        if weights.len() != expected_weights || scales.len() != expected_scales {
            return Err(Error::Container(format!(
                "engram table {} stage destination is {} / {} B for {} row(s); expected \
                 {} / {} B",
                self.layer,
                weights.len(),
                scales.len(),
                ids.len(),
                expected_weights,
                expected_scales
            )));
        }
        let _foreground_warm = self.weights.enter_foreground();
        let track_faults = !(self.weights.mapped_locked() && self.scales.no_file_faults());
        let faults_before = if track_faults {
            thread_major_faults()
        } else {
            0
        };
        let staged = if self.weights.mapped_populated() {
            self.stage_ids_direct(ids, weights, scales, stop)
        } else {
            self.stage_ids_cached_into(ids, weights, scales, stop)
        };
        if track_faults {
            self.stats.major_faults += thread_major_faults().saturating_sub(faults_before);
        }
        staged
    }

    /// The direct populated-mapping path: one row copy per position, no dedup
    /// map, no per-row `Vec`, no second scatter.
    ///
    /// A prompt's compact rows are almost all distinct (n-gram hashes over the
    /// 384 M-row table), so the old dedup map allocated a `Vec` per row only
    /// to find one position in it, then allocated both plane `Vec`s per
    /// coalesced run and copied the bytes twice. This path copies each
    /// position's row directly into its output slot; duplicate ids are simply
    /// copied again, which costs one read and preserves request order exactly.
    fn stage_ids_direct(
        &mut self,
        ids: &[i64],
        weights: &mut [u8],
        scales: &mut [u8],
        stop: &dyn Fn() -> bool,
    ) -> Result<()> {
        // Reclaim any rows cached during boot warm overlap once the mapping is
        // populated (single Acquire load ~0.3 ns on the steady-state hot path).
        self.cache.clear_unpinned_if_dirty();
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let chunk = Self::chunk_rows(self.weight_row, self.scale_row) as usize;
        let weight_extent = self
            .rows
            .checked_mul(self.weight_row)
            .and_then(|n| usize::try_from(n).ok());
        let scale_extent = self
            .rows
            .checked_mul(self.scale_row)
            .and_then(|n| usize::try_from(n).ok());
        if let (Some(w_plane), Some(s_plane), Some(w_lim), Some(s_lim)) = (
            self.weights.as_slice(),
            self.scales.as_slice(),
            weight_extent,
            scale_extent,
        ) {
            if w_lim <= w_plane.len()
                && s_lim <= s_plane.len()
                && weights.len() == ids.len().saturating_mul(weight_row)
                && scales.len() == ids.len().saturating_mul(scale_row)
            {
                let (completed, outcome) = gather_direct_slices(
                    ids, w_plane, s_plane, weights, scales, weight_row, scale_row, self.rows,
                    self.layer, chunk, stop,
                );
                self.stats.row_reads += completed;
                self.stats.bytes_read += completed * (self.weight_row + self.scale_row);
                return outcome;
            }
        }
        if let Some(&bad) = ids.iter().find(|&&id| id >= self.rows as i64) {
            return Err(Error::Container(format!(
                "engram table {} row {bad} is outside its {} staged row(s)",
                self.layer, self.rows
            )));
        }
        if !ids.is_empty() && stop() {
            return Err(Self::stopped(self.layer));
        }
        let mut next_stop = chunk;
        for (position, &id) in ids.iter().enumerate() {
            if position == next_stop {
                if stop() {
                    return Err(Self::stopped(self.layer));
                }
                next_stop = next_stop.saturating_add(chunk);
            }
            // A negative id is the reference's DEAD marker: it names row 0 for
            // the read and the position is then zeroed, exactly as
            // `stage_ids_until` does on the cached path.
            let dead = id < 0;
            let row = if dead { 0 } else { id as u64 };
            let weight_start = position * weight_row;
            let weight_end = weight_start + weight_row;
            let scale_start = position * scale_row;
            let scale_end = scale_start + scale_row;
            self.weights.copy_into(
                row * self.weight_row,
                &mut weights[weight_start..weight_end],
                "weights",
                self.layer,
            )?;
            self.scales.copy_into(
                row * self.scale_row,
                &mut scales[scale_start..scale_end],
                "scales",
                self.layer,
            )?;
            if dead {
                weights[weight_start..weight_end].fill(0);
                scales[scale_start..scale_end].fill(0);
            }
            self.stats.row_reads += 1;
            self.stats.bytes_read += self.weight_row + self.scale_row;
        }
        Ok(())
    }

    /// Stage compact rows across `workers` readers, each owning one contiguous
    /// slice of the request and its output.
    ///
    /// The rows are the same, in the same order, and the planes hold the same
    /// bytes as [`Self::stage_ids_into`]; only the wall time changes. The
    /// split is only used for a populated weight mapping and a request of at
    /// least [`PARALLEL_MIN_ROWS`] rows: smaller decode rounds (< 2,048 rows)
    /// cost less sequentially than waking parallel helpers, and an unpopulated
    /// mapping's reads are I/O the shared row cache and its pinning already
    /// order.
    ///
    /// When both planes expose read-only slices (the production mapped-weights
    /// and resident-scales shape), dispatches across the bounded process-wide
    /// shared [`GlobalGatherPool`] with the caller executing slice 0 and
    /// stealing any unclaimed slices — eliminating per-chunk `fork_readers`,
    /// per-source thread proliferation, and OS thread spawn/join overhead.
    pub fn stage_ids_parallel_into(
        &mut self,
        ids: &[i64],
        weights: &mut [u8],
        scales: &mut [u8],
        workers: usize,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<()> {
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let populated = self.weights.mapped_populated();
        let can_parallel_mapped = populated || self.weights.is_mapped();
        if workers <= 1
            || ids.len() < PARALLEL_MIN_ROWS
            || !can_parallel_mapped
            || weights.len() != ids.len() * weight_row
            || scales.len() != ids.len() * scale_row
        {
            return self.stage_ids_into(ids, weights, scales, stop);
        }
        if populated {
            // Reclaim any rows cached during boot warm overlap once the mapping
            // is populated (single Acquire load ~0.3 ns steady-state).
            self.cache.clear_unpinned_if_dirty();
        }
        let _foreground_warm = self.weights.enter_foreground();
        let pacing = (!populated).then(|| self.pacing.clone()).flatten();
        let _foreground_pacing = pacing.as_ref().map(|pacing| pacing.enter());
        let workers = if populated {
            workers.min(ids.len())
        } else {
            workers.max(COLD_PARALLEL_WORKERS).min(ids.len())
        };
        let weight_extent = self
            .rows
            .checked_mul(self.weight_row)
            .and_then(|n| usize::try_from(n).ok());
        let scale_extent = self
            .rows
            .checked_mul(self.scale_row)
            .and_then(|n| usize::try_from(n).ok());
        if let (Some(w_plane), Some(s_plane), Some(w_lim), Some(s_lim)) = (
            self.weights.as_slice(),
            self.scales.as_slice(),
            weight_extent,
            scale_extent,
        ) {
            if w_lim <= w_plane.len() && s_lim <= s_plane.len() {
                let track_faults = !(self.weights.mapped_locked() && self.scales.no_file_faults());
                let chunk_rows = if populated {
                    Self::chunk_rows(self.weight_row, self.scale_row) as usize
                } else {
                    COLD_STOP_CHUNK_ROWS
                };
                let (completed, major_faults, outcome) = GlobalGatherPool::global().execute(
                    ids,
                    w_plane,
                    s_plane,
                    weights,
                    scales,
                    weight_row,
                    scale_row,
                    self.rows,
                    self.layer,
                    chunk_rows,
                    workers,
                    track_faults,
                    stop,
                );
                self.stats.row_reads += completed;
                self.stats.bytes_read += completed * (self.weight_row + self.scale_row);
                self.stats.major_faults += major_faults;
                return outcome;
            }
        }
        if !populated {
            return self.stage_ids_into(ids, weights, scales, stop);
        }
        let chunk = ids.len().div_ceil(workers);
        let mut forks = Vec::with_capacity(workers);
        for _ in 0..workers {
            forks.push(self.fork_readers()?);
        }
        let mut outcomes = Vec::with_capacity(workers);
        {
            let mut weight_rest = weights;
            let mut scale_rest = scales;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (index, mut fork) in forks.into_iter().enumerate() {
                    let start = index * chunk;
                    let end = ((index + 1) * chunk).min(ids.len());
                    if start >= end {
                        continue;
                    }
                    let rows = end - start;
                    let (weights_part, weight_tail) = weight_rest.split_at_mut(rows * weight_row);
                    weight_rest = weight_tail;
                    let (scales_part, scale_tail) = scale_rest.split_at_mut(rows * scale_row);
                    scale_rest = scale_tail;
                    let ids = &ids[start..end];
                    handles.push(scope.spawn(move || {
                        let outcome = fork.stage_ids_into(ids, weights_part, scales_part, stop);
                        (fork, outcome)
                    }));
                }
                for handle in handles {
                    outcomes.push(handle.join().expect("Engram gather worker panicked"));
                }
            });
        }
        for (fork, outcome) in outcomes {
            self.stats.reads += fork.stats.reads;
            self.stats.cache_hits += fork.stats.cache_hits;
            self.stats.row_reads += fork.stats.row_reads;
            self.stats.bytes_read += fork.stats.bytes_read;
            self.stats.major_faults += fork.stats.major_faults;
            outcome?;
        }
        Ok(())
    }

    /// Stage `rows` with the coalesced misses read by `pool`'s worker
    /// threads. Falls back to the sequential path when the request has fewer
    /// than two coalesced runs, so a one-row pending stage never pays for a
    /// channel round trip.
    pub fn stage_pooled(&mut self, rows: &[u64], pool: &RowReadPool) -> Result<(Vec<u8>, Vec<u8>)> {
        self.stage_with(rows, Some(pool), &|| false)
    }

    /// The typed refusal a stopped gather returns.
    ///
    /// `Container` keeps the source's error shape: the stop closure is the
    /// caller's own flag, so it already knows why the gather ended; this text
    /// exists for the log line a failed gather prints.
    pub(super) fn stopped(layer: u32) -> Error {
        Error::Container(format!(
            "engram table {layer} row gather stopped before it read every row"
        ))
    }

    /// The rows one chunk of a run may cover, from the wider of the two planes.
    ///
    /// Exposed for the chunk-bound test: a run longer than this many rows is
    /// read in several `read_run` calls with a `stop` consult between them.
    pub(super) fn chunk_rows(weight_row: u64, scale_row: u64) -> u64 {
        let row = weight_row.max(scale_row).max(1);
        (STAGE_CHUNK_BYTES / row).max(1)
    }

    /// Pin rows already in the cache. A submitted gather calls this after its
    /// read so a later lane's read-ahead cannot evict the rows before the
    /// consuming launch copies them. Misses are not pinned; the caller stages
    /// them (and may pin again after that). A stage from a populated mapping
    /// inserts nothing, so a pin after such a stage is empty.
    pub fn pin_rows(&self, rows: &[u64]) -> RowPins {
        let mut cache = self.cache.lock();
        let pinned = cache.pin_inner(rows, true);
        RowPins {
            cache: std::sync::Arc::clone(&self.cache),
            rows: pinned,
        }
    }

    /// Rows currently pinned in this source's cache (trace/assertions).
    #[must_use]
    pub fn pinned_rows(&self) -> usize {
        self.cache.lock().pinned_rows()
    }

    #[cfg(test)]
    pub(super) fn cached_rows(&self) -> usize {
        self.cache.lock().rows.len()
    }

    #[cfg(test)]
    pub(super) fn cached_map_and_slab_capacity(&self) -> (usize, usize, usize) {
        let c = self.cache.lock();
        (
            c.rows.capacity(),
            c.weight_slab.capacity(),
            c.scale_slab.capacity(),
        )
    }

    pub(super) fn scatter(&self, out: &mut [u8], position: usize, bytes: &[u8], row: u64) {
        let start = position * row as usize;
        out[start..start + bytes.len()].copy_from_slice(bytes);
    }
}

/// A job for one pool worker: read this worker's share of the runs and
/// return them, or the error that stopped the job.
#[derive(Debug)]
struct RunJob {
    runs: Vec<(u64, u64)>,
    done: std::sync::mpsc::Sender<std::result::Result<Vec<RunRead>, String>>,
}

/// Persistent parallel row reads for one table.
///
/// The one-lane speculative round stages 24 weight rows per table with
/// sequential positional reads. A pool forks one [`RowSource`] per worker
/// (its own plane handles and mutable scratch, the same row cache) and keeps
/// that fork alive across calls, so a staging request splits its coalesced
/// runs across workers and overlaps the reads. Workers only read: staging
/// scatters each run and inserts it into the shared cache unless the source
/// is reading a populated mapping, so output bytes and [`SourceStats`] are
/// identical to the sequential path.
pub struct RowReadPool {
    workers: usize,
    senders: Vec<std::sync::mpsc::Sender<RunJob>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl RowReadPool {
    /// Start `workers` reader threads (clamped to `1..=16`), each with its
    /// own [`RowSource::fork_readers`] fork. The pool lives until it drops.
    pub fn new(source: &RowSource, workers: usize) -> Result<Self> {
        let workers = workers.clamp(1, 16);
        let mut senders = Vec::with_capacity(workers);
        let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::with_capacity(workers);
        for index in 0..workers {
            let mut fork = match source.fork_readers() {
                Ok(fork) => fork,
                Err(error) => {
                    drop(senders);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(error);
                }
            };
            let (sender, receiver) = std::sync::mpsc::channel::<RunJob>();
            let name = format!("engram-row-read-{}-{index}", fork.layer);
            let spawned = std::thread::Builder::new()
                .name(name)
                .spawn(move || run_worker(&mut fork, &receiver));
            match spawned {
                Ok(handle) => {
                    senders.push(sender);
                    handles.push(handle);
                }
                Err(error) => {
                    drop(sender);
                    drop(senders);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(Error::Container(format!(
                        "engram row read pool thread: {error}"
                    )));
                }
            }
        }
        Ok(Self {
            workers,
            senders,
            handles,
        })
    }

    /// Worker threads this pool started (clamped count).
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Read `runs` (`first` row, `count` rows) across the workers. Results
    /// arrive in any order; each covers exactly one input run. This never
    /// updates source stats or the cache — the staging caller applies each
    /// [`RunRead`].
    pub fn read_runs(&self, runs: &[(u64, u64)]) -> Result<Vec<RunRead>> {
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        let active = self.workers.min(runs.len());
        let chunk = runs.len().div_ceil(active);
        let (done, replies) = std::sync::mpsc::channel();
        let mut sent = 0usize;
        for chunk_runs in runs.chunks(chunk) {
            let job = RunJob {
                runs: chunk_runs.to_vec(),
                done: done.clone(),
            };
            // Worker `sent` owns this chunk; contiguous chunks keep each
            // worker's reads local rather than interleaving every run.
            let sender = &self.senders[sent];
            sender
                .send(job)
                .map_err(|_| Error::Container("engram row read pool worker is gone".into()))?;
            sent += 1;
        }
        drop(done);
        let mut reads = Vec::with_capacity(runs.len());
        for _ in 0..sent {
            let reply = replies
                .recv()
                .map_err(|_| Error::Container("engram row read pool worker is gone".into()))?;
            match reply {
                Ok(mut chunk_reads) => reads.append(&mut chunk_reads),
                Err(error) => {
                    return Err(Error::Container(format!("engram row read pool: {error}")))
                }
            }
        }
        Ok(reads)
    }
}

impl Drop for RowReadPool {
    fn drop(&mut self) {
        // Closing every channel ends each worker's `recv` loop; joining then
        // guarantees no fork outlives the pool.
        self.senders.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// A worker's serve loop: read each job's runs, reply, keep serving. A job
/// error is returned to that caller and does not stop the worker.
fn run_worker(source: &mut RowSource, jobs: &std::sync::mpsc::Receiver<RunJob>) {
    while let Ok(job) = jobs.recv() {
        let mut reads = Vec::with_capacity(job.runs.len());
        let mut error = None;
        for (first, count) in job.runs {
            match source.read_run_bytes(first, count) {
                Ok((weights, scales, reads_count, bytes)) => reads.push(RunRead {
                    first,
                    count,
                    weights,
                    scales,
                    reads: reads_count,
                    bytes,
                }),
                Err(failure) => {
                    error = Some(failure.to_string());
                    break;
                }
            }
        }
        let reply = match error {
            Some(error) => Err(error),
            None => Ok(reads),
        };
        let _ = job.done.send(reply);
    }
}

/// Convenience for tests and callers that already hold a package: read the
/// rows of one table through the package reader, sequentially, no cache.
/// Order and duplicates are preserved; the layout is compact. A
/// [`super::DEAD_ROW`] (a head another rank owns) reads as zero bytes.
pub fn fetch_rows_via_package(
    pkg: &mut crate::payload::Package,
    table: &super::EngramTable,
    rows: &[u64],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (weight_row, scale_row) = table.row_geometry();
    let mut weights = Vec::with_capacity(rows.len() * weight_row as usize);
    let mut scales = Vec::with_capacity(rows.len() * scale_row as usize);
    for &row in rows {
        if row == super::DEAD_ROW {
            weights.resize(weights.len() + weight_row as usize, 0);
            scales.resize(scales.len() + scale_row as usize, 0);
            continue;
        }
        if row >= table.selected.rows {
            return Err(Error::Container(format!(
                "engram table {} row {row} is outside its {} staged row(s)",
                table.layer, table.selected.rows
            )));
        }
        weights.extend_from_slice(
            &pkg.read_payload(table.weights.offset + row * weight_row, weight_row)?,
        );
        scales.extend_from_slice(
            &pkg.read_payload(table.scales.offset + row * scale_row, scale_row)?,
        );
    }
    Ok((weights, scales))
}

const PREFETCH_LOOKAHEAD: usize = 16;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static AVX2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match AVX2.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

/// Runtime-dispatched AVX2 single-pass row-ID validation: computes
/// `(all_live, out_of_bounds)` where `all_live = ids.iter().all(|&id| id >= 0)`
/// and `out_of_bounds = ids.iter().any(|&id| id >= limit)`.
#[inline]
fn scan_ids_bounds_and_live_scalar(ids: &[i64], limit: i64) -> (bool, bool) {
    let mut all_live = true;
    let mut out_of_bounds = false;
    for &id in ids {
        all_live &= id >= 0;
        out_of_bounds |= id >= limit;
    }
    (all_live, out_of_bounds)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and `limit > 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_ids_bounds_and_live_avx2(ids: &[i64], limit: i64) -> (bool, bool) {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpgt_epi64, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_setzero_si256, _mm256_testz_si256,
    };
    let n = ids.len();
    let ptr = ids.as_ptr();
    // Since `limit > 0`, `limit - 1 >= 0`, so signed `id > limit - 1` is exact for `id >= limit`.
    let lim_m1 = _mm256_set1_epi64x(limit - 1);
    let mut neg_acc = _mm256_setzero_si256();
    let mut oob_acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= ids.len()` guarantees all four 32-byte loads are in bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 4).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 8).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 12).cast::<__m256i>()),
            )
        };
        neg_acc = _mm256_or_si256(
            neg_acc,
            _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3)),
        );
        let g0 = _mm256_cmpgt_epi64(v0, lim_m1);
        let g1 = _mm256_cmpgt_epi64(v1, lim_m1);
        let g2 = _mm256_cmpgt_epi64(v2, lim_m1);
        let g3 = _mm256_cmpgt_epi64(v3, lim_m1);
        oob_acc = _mm256_or_si256(
            oob_acc,
            _mm256_or_si256(_mm256_or_si256(g0, g1), _mm256_or_si256(g2, g3)),
        );
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= ids.len()` guarantees the 32-byte load is in bounds.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        neg_acc = _mm256_or_si256(neg_acc, v);
        oob_acc = _mm256_or_si256(oob_acc, _mm256_cmpgt_epi64(v, lim_m1));
        i += 4;
    }
    let sign_mask = _mm256_set1_epi64x(i64::MIN);
    let mut all_live = _mm256_testz_si256(neg_acc, sign_mask) != 0;
    let mut out_of_bounds = _mm256_testz_si256(oob_acc, oob_acc) == 0;
    for &id in &ids[i..] {
        all_live &= id >= 0;
        out_of_bounds |= id >= limit;
    }
    (all_live, out_of_bounds)
}

#[inline]
fn scan_ids_bounds_and_live(ids: &[i64], limit: i64, allow_avx2: bool) -> (bool, bool) {
    #[cfg(target_arch = "x86_64")]
    if allow_avx2 && limit > 0 && ids.len() >= 16 && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support and `limit > 0`.
        return unsafe { scan_ids_bounds_and_live_avx2(ids, limit) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_avx2;
    scan_ids_bounds_and_live_scalar(ids, limit)
}

/// AVX2 non-temporal streaming chunk gather for 32-byte-aligned fixed-width
/// rows (`W % 64 == 0`, `>= NT_MIN_BYTES` transfer): moves 32 bytes per YMM
/// `_mm256_stream_si256` store (8 streaming stores per 256 B DSV41 row instead
/// of 16 SSE2 `_mm_stream_si128` stores) while prefetching source weight rows
/// with `_MM_HINT_T0`.
///
/// `_MM_HINT_T0` (instead of `_MM_HINT_NTA`) avoids single-way NTA self-eviction
/// across `PREFETCH_LOOKAHEAD = 16` × 4 cache lines (64 lines in flight) and
/// preserves Zipfian hot n-gram Engram rows in L2/L3 across decode rounds while
/// streaming stores still keep write-only destination staging planes out of cache.
///
/// # Safety
/// - Caller must verify `is_x86_feature_detected!("avx2")` and `W % 32 == 0`.
/// - `id_chunk.len() <= w_chunk.len().min(s_chunk.len())`.
/// - Every `id` in `id_chunk` is `< rows <= w_src.len().min(s_src.len())`;
///   when `ALL_LIVE` is true, every `id >= 0`.
/// - `w_base` and `s_base` point to `w_src` and `s_src` covering `rows` rows.
/// - `w_chunk.as_ptr()` must be 32-byte aligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_chunk_avx2_nt<const W: usize, const S: usize, const ALL_LIVE: bool>(
    id_chunk: &[i64],
    w_src: &[[u8; W]],
    s_src: &[[u8; S]],
    w_chunk: &mut [[u8; W]],
    s_chunk: &mut [[u8; S]],
    w_base: *const u8,
    s_base: *const u8,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_stream_si256, _MM_HINT_T0,
    };
    #[inline(always)]
    unsafe fn copy_row_avx2_nt<const W: usize>(src_ptr: *const __m256i, dst_ptr: *mut __m256i) {
        // SAFETY: caller guarantees `src_ptr` and `dst_ptr` cover `W` bytes
        // (`W % 32 == 0`), `avx2` is enabled, and `dst_ptr` is 32-byte aligned.
        unsafe {
            let mut v = 0usize;
            while v + 4 <= W / 32 {
                let a = _mm256_loadu_si256(src_ptr.add(v));
                let b = _mm256_loadu_si256(src_ptr.add(v + 1));
                let c = _mm256_loadu_si256(src_ptr.add(v + 2));
                let d = _mm256_loadu_si256(src_ptr.add(v + 3));
                _mm256_stream_si256(dst_ptr.add(v), a);
                _mm256_stream_si256(dst_ptr.add(v + 1), b);
                _mm256_stream_si256(dst_ptr.add(v + 2), c);
                _mm256_stream_si256(dst_ptr.add(v + 3), d);
                v += 4;
            }
            while v < W / 32 {
                let vec = _mm256_loadu_si256(src_ptr.add(v));
                _mm256_stream_si256(dst_ptr.add(v), vec);
                v += 1;
            }
        }
    }

    let n = id_chunk.len();
    let head = n.saturating_sub(PREFETCH_LOOKAHEAD);
    let zero = _mm256_setzero_si256();

    if ALL_LIVE {
        for &pf_id in &id_chunk[..n.min(PREFETCH_LOOKAHEAD)] {
            // SAFETY: `ALL_LIVE` guarantees `0 <= pf_id < rows` and `w_base`/`s_base`
            // cover `rows` rows of width `W`/`S`.
            unsafe {
                prefetch_row_live_fixed_hint::<W, S, _MM_HINT_T0>(w_base, s_base, pf_id as usize)
            };
        }
        for i in 0..head {
            // SAFETY: `i + PREFETCH_LOOKAHEAD < n <= w_chunk.len().min(s_chunk.len())`,
            // every id is in `0..rows <= w_src.len().min(s_src.len())`, `W % 32 == 0`,
            // and `dst_ptr` is 32-byte aligned.
            unsafe {
                let pf_row = *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD) as usize;
                prefetch_row_live_fixed_hint::<W, S, _MM_HINT_T0>(w_base, s_base, pf_row);
                let row = *id_chunk.get_unchecked(i) as usize;
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                copy_row_avx2_nt::<W>(src_ptr, dst_ptr);
                *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
            }
        }
        for i in head..n {
            // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())`, `ALL_LIVE`
            // guarantees `0 <= row < rows <= w_src.len().min(s_src.len())`, and
            // `dst_ptr` is 32-byte aligned.
            unsafe {
                let row = *id_chunk.get_unchecked(i) as usize;
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                copy_row_avx2_nt::<W>(src_ptr, dst_ptr);
                *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
            }
        }
    } else {
        for &pf_id in &id_chunk[..n.min(PREFETCH_LOOKAHEAD)] {
            // SAFETY: every id is validated `< rows` and `w_base`/`s_base` cover `rows`.
            unsafe { prefetch_row_fixed_hint::<W, S, _MM_HINT_T0>(w_base, s_base, pf_id) };
        }
        for i in 0..head {
            // SAFETY: `i + PREFETCH_LOOKAHEAD < n <= w_chunk.len().min(s_chunk.len())`,
            // every non-negative id is `< rows <= w_src.len().min(s_src.len())`,
            // and `dst_ptr` is 32-byte aligned.
            unsafe {
                prefetch_row_fixed_hint::<W, S, _MM_HINT_T0>(
                    w_base,
                    s_base,
                    *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD),
                );
                let id = *id_chunk.get_unchecked(i);
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                if id < 0 {
                    let mut v = 0usize;
                    while v < W / 32 {
                        _mm256_stream_si256(dst_ptr.add(v), zero);
                        v += 1;
                    }
                    *s_chunk.get_unchecked_mut(i) = [0u8; S];
                } else {
                    let row = id as usize;
                    let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                    copy_row_avx2_nt::<W>(src_ptr, dst_ptr);
                    *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                }
            }
        }
        for i in head..n {
            // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())`, every
            // non-negative id is `< rows <= w_src.len().min(s_src.len())`, and
            // `dst_ptr` is 32-byte aligned.
            unsafe {
                let id = *id_chunk.get_unchecked(i);
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                if id < 0 {
                    let mut v = 0usize;
                    while v < W / 32 {
                        _mm256_stream_si256(dst_ptr.add(v), zero);
                        v += 1;
                    }
                    *s_chunk.get_unchecked_mut(i) = [0u8; S];
                } else {
                    let row = id as usize;
                    let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                    copy_row_avx2_nt::<W>(src_ptr, dst_ptr);
                    *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                }
            }
        }
    }
}

/// AVX2 temporal chunk gather for fixed-width rows (`W % 32 == 0`) below
/// [`NT_MIN_BYTES`] or targeting unaligned destinations: moves 32 bytes per YMM
/// load/store (halving vector copy ops vs baseline SSE2) without `_mm_sfence`.
///
/// # Safety
/// - Caller must verify `is_x86_feature_detected!("avx2")` and `W % 32 == 0`.
/// - `id_chunk.len() <= w_chunk.len().min(s_chunk.len())`.
/// - Every `id` in `id_chunk` is `< rows <= w_src.len().min(s_src.len())`;
///   when `ALL_LIVE` is true, every `id >= 0`.
/// - `w_base` and `s_base` point to `w_src` and `s_src` covering `rows` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_chunk_avx2_temporal<const W: usize, const S: usize, const ALL_LIVE: bool>(
    id_chunk: &[i64],
    w_src: &[[u8; W]],
    s_src: &[[u8; S]],
    w_chunk: &mut [[u8; W]],
    s_chunk: &mut [[u8; S]],
    w_base: *const u8,
    s_base: *const u8,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256, _MM_HINT_T0,
    };
    #[inline(always)]
    unsafe fn copy_row_avx2<const W: usize>(src_ptr: *const __m256i, dst_ptr: *mut __m256i) {
        // SAFETY: caller guarantees `src_ptr` and `dst_ptr` cover `W` bytes
        // (`W % 32 == 0`) and `avx2` is enabled; unaligned loads/stores require
        // no alignment beyond 1 byte.
        unsafe {
            let mut v = 0usize;
            while v + 4 <= W / 32 {
                let a = _mm256_loadu_si256(src_ptr.add(v));
                let b = _mm256_loadu_si256(src_ptr.add(v + 1));
                let c = _mm256_loadu_si256(src_ptr.add(v + 2));
                let d = _mm256_loadu_si256(src_ptr.add(v + 3));
                _mm256_storeu_si256(dst_ptr.add(v), a);
                _mm256_storeu_si256(dst_ptr.add(v + 1), b);
                _mm256_storeu_si256(dst_ptr.add(v + 2), c);
                _mm256_storeu_si256(dst_ptr.add(v + 3), d);
                v += 4;
            }
            while v < W / 32 {
                let vec = _mm256_loadu_si256(src_ptr.add(v));
                _mm256_storeu_si256(dst_ptr.add(v), vec);
                v += 1;
            }
        }
    }

    let n = id_chunk.len();
    let head = n.saturating_sub(PREFETCH_LOOKAHEAD);
    let zero = _mm256_setzero_si256();

    if ALL_LIVE {
        for &pf_id in &id_chunk[..n.min(PREFETCH_LOOKAHEAD)] {
            // SAFETY: `ALL_LIVE` guarantees `0 <= pf_id < rows` and `w_base`/`s_base`
            // cover `rows` rows of width `W`/`S`.
            unsafe {
                prefetch_row_live_fixed_hint::<W, S, _MM_HINT_T0>(w_base, s_base, pf_id as usize)
            };
        }
        for i in 0..head {
            // SAFETY: `i + PREFETCH_LOOKAHEAD < n <= w_chunk.len().min(s_chunk.len())`
            // and every id is in `0..rows <= w_src.len().min(s_src.len())`.
            unsafe {
                let pf_row = *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD) as usize;
                prefetch_row_live_fixed_hint::<W, S, _MM_HINT_T0>(w_base, s_base, pf_row);
                let row = *id_chunk.get_unchecked(i) as usize;
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                copy_row_avx2::<W>(src_ptr, dst_ptr);
                *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
            }
        }
        for i in head..n {
            // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())` and `ALL_LIVE`
            // guarantees `0 <= row < rows <= w_src.len().min(s_src.len())`.
            unsafe {
                let row = *id_chunk.get_unchecked(i) as usize;
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                copy_row_avx2::<W>(src_ptr, dst_ptr);
                *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
            }
        }
    } else {
        for &pf_id in &id_chunk[..n.min(PREFETCH_LOOKAHEAD)] {
            // SAFETY: every id is validated `< rows` and `w_base`/`s_base` cover `rows`.
            unsafe { prefetch_row_fixed_hint::<W, S, _MM_HINT_T0>(w_base, s_base, pf_id) };
        }
        for i in 0..head {
            // SAFETY: `i + PREFETCH_LOOKAHEAD < n <= w_chunk.len().min(s_chunk.len())`
            // and every non-negative id is `< rows <= w_src.len().min(s_src.len())`.
            unsafe {
                prefetch_row_fixed_hint::<W, S, _MM_HINT_T0>(
                    w_base,
                    s_base,
                    *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD),
                );
                let id = *id_chunk.get_unchecked(i);
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                if id < 0 {
                    let mut v = 0usize;
                    while v < W / 32 {
                        _mm256_storeu_si256(dst_ptr.add(v), zero);
                        v += 1;
                    }
                    *s_chunk.get_unchecked_mut(i) = [0u8; S];
                } else {
                    let row = id as usize;
                    let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                    copy_row_avx2::<W>(src_ptr, dst_ptr);
                    *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                }
            }
        }
        for i in head..n {
            // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())` and every
            // non-negative id is `< rows <= w_src.len().min(s_src.len())`.
            unsafe {
                let id = *id_chunk.get_unchecked(i);
                let dst_ptr = w_chunk.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                if id < 0 {
                    let mut v = 0usize;
                    while v < W / 32 {
                        _mm256_storeu_si256(dst_ptr.add(v), zero);
                        v += 1;
                    }
                    *s_chunk.get_unchecked_mut(i) = [0u8; S];
                } else {
                    let row = id as usize;
                    let src_ptr = w_src.get_unchecked(row).as_ptr().cast::<__m256i>();
                    copy_row_avx2::<W>(src_ptr, dst_ptr);
                    *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                }
            }
        }
    }
}

/// Prefetch one fixed-width weight row (with `WEIGHT_HINT`) and its dense scale
/// row (`_MM_HINT_T0`, 8 adjacent scales share a 64 B line) on x86_64.
///
/// # Safety
/// `row` is validated `< rows` by the caller, with `rows * W <= w_plane.len()`
/// and `rows * S <= s_plane.len()`, so `w_base.add(row * W .. + W)` and
/// `s_base.add(row * S)` lie inside live read-only plane slices.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_row_live_fixed_hint<const W: usize, const S: usize, const WEIGHT_HINT: i32>(
    w_base: *const u8,
    s_base: *const u8,
    row: usize,
) {
    let pf_w = row * W;
    let pf_s = row * S;
    // SAFETY: caller contract guarantees `row < rows` and both plane extents
    // cover `rows * W` and `rows * S`; `_mm_prefetch` is a non-faulting hint
    // over in-bounds cache lines.
    unsafe {
        let mut off = 0usize;
        while off < W {
            std::arch::x86_64::_mm_prefetch(w_base.add(pf_w + off).cast::<i8>(), WEIGHT_HINT);
            off += 64;
        }
        if S > 0 {
            std::arch::x86_64::_mm_prefetch(
                s_base.add(pf_s).cast::<i8>(),
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_row_fixed_hint<const W: usize, const S: usize, const WEIGHT_HINT: i32>(
    w_base: *const u8,
    s_base: *const u8,
    id: i64,
) {
    if id >= 0 {
        // SAFETY: `id >= 0` and caller validated `id < rows`.
        unsafe { prefetch_row_live_fixed_hint::<W, S, WEIGHT_HINT>(w_base, s_base, id as usize) };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_row_live_fixed<const W: usize, const S: usize>(
    w_base: *const u8,
    s_base: *const u8,
    row: usize,
) {
    // SAFETY: caller upholds `prefetch_row_live_fixed_hint` contract.
    unsafe {
        prefetch_row_live_fixed_hint::<W, S, { std::arch::x86_64::_MM_HINT_T0 }>(
            w_base, s_base, row,
        )
    };
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_row_fixed<const W: usize, const S: usize>(
    w_base: *const u8,
    s_base: *const u8,
    id: i64,
) {
    // SAFETY: caller upholds `prefetch_row_fixed_hint` contract.
    unsafe {
        prefetch_row_fixed_hint::<W, S, { std::arch::x86_64::_MM_HINT_T0 }>(w_base, s_base, id)
    };
}

/// Prefetch one dynamic-width weight row and its scale row into L1D/L2 on x86_64.
///
/// # Safety
/// `id` is validated `< rows` by the caller, with `rows * weight_row <= w_plane.len()`
/// and `rows * scale_row <= s_plane.len()`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_row_generic(
    w_base: *const u8,
    s_base: *const u8,
    weight_row: usize,
    scale_row: usize,
    id: i64,
) {
    if id >= 0 {
        let pf_row = id as usize;
        let pf_w = pf_row * weight_row;
        let pf_s = pf_row * scale_row;
        // SAFETY: caller contract guarantees `0 <= id < rows` and both plane
        // extents cover `rows * weight_row` and `rows * scale_row`.
        unsafe {
            let mut off = 0usize;
            while off < weight_row {
                std::arch::x86_64::_mm_prefetch(
                    w_base.add(pf_w + off).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
                off += 64;
            }
            if scale_row > 0 {
                std::arch::x86_64::_mm_prefetch(
                    s_base.add(pf_s).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
    }
}

/// Specialized fixed-row-width direct gather over slice-backed weight and scale
/// planes (e.g. DSV41's `256 B` weights + `8 B` scales).
///
/// Using `as_chunks::<W>()` / `as_chunks_mut::<W>()` lets LLVM emit unrolled
/// SIMD vector copies and single-word scale moves with zero `memcpy` calls,
/// zero per-row multiplies, and zero stop/stats branches inside the inner loop.
#[allow(clippy::too_many_arguments)]
fn gather_direct_fixed<const W: usize, const S: usize>(
    ids: &[i64],
    w_plane: &[u8],
    s_plane: &[u8],
    w_out: &mut [u8],
    s_out: &mut [u8],
    rows: u64,
    layer: u32,
    chunk_rows: usize,
    stop: &dyn Fn() -> bool,
) -> (u64, Result<()>) {
    #[cfg(target_arch = "x86_64")]
    let allow_avx2 = has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let allow_avx2 = false;
    gather_direct_fixed_with_mode::<W, S>(
        ids, w_plane, s_plane, w_out, s_out, rows, layer, chunk_rows, stop, allow_avx2,
    )
}

#[allow(clippy::too_many_arguments)]
fn gather_direct_fixed_with_mode<const W: usize, const S: usize>(
    ids: &[i64],
    w_plane: &[u8],
    s_plane: &[u8],
    w_out: &mut [u8],
    s_out: &mut [u8],
    rows: u64,
    layer: u32,
    chunk_rows: usize,
    stop: &dyn Fn() -> bool,
    allow_avx2: bool,
) -> (u64, Result<()>) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_avx2;
    // Validate before writing and choose the live-only loop in one scan. We
    // need two predicates, not the extreme row IDs. Recover the first bad ID
    // in request order only on the error path.
    let limit = rows as i64;
    let (all_live, out_of_bounds) = scan_ids_bounds_and_live(ids, limit, allow_avx2);
    if out_of_bounds {
        let bad = ids
            .iter()
            .copied()
            .find(|&id| id >= limit)
            .expect("the scan found an out-of-bounds row");
        return (
            0,
            Err(Error::Container(format!(
                "engram table {layer} row {bad} is outside its {rows} staged row(s)"
            ))),
        );
    }
    let (w_src, _) = w_plane.as_chunks::<W>();
    let (s_src, _) = s_plane.as_chunks::<S>();
    let (w_dst, _) = w_out.as_chunks_mut::<W>();
    let (s_dst, _) = s_out.as_chunks_mut::<S>();
    let rows_usize = usize::try_from(rows).unwrap_or(usize::MAX);
    assert!(
        rows_usize <= w_src.len()
            && rows_usize <= s_src.len()
            && ids.len() <= w_dst.len()
            && ids.len() <= s_dst.len()
    );
    let chunk_rows = chunk_rows.max(1);
    let mut completed = 0u64;
    #[cfg(target_arch = "x86_64")]
    let w_base = w_plane.as_ptr();
    #[cfg(target_arch = "x86_64")]
    let s_base = s_plane.as_ptr();
    #[cfg(target_arch = "x86_64")]
    let avx2 = allow_avx2 && has_avx2();
    #[cfg(target_arch = "x86_64")]
    let dst_addr = w_dst.as_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let want_nt = W.is_multiple_of(64) && ids.len().saturating_mul(W) >= NT_MIN_BYTES;
    #[cfg(target_arch = "x86_64")]
    let use_avx2_nt = avx2 && want_nt && dst_addr.is_multiple_of(32);
    #[cfg(target_arch = "x86_64")]
    let use_sse2_nt = !use_avx2_nt && want_nt && dst_addr.is_multiple_of(16);
    #[cfg(target_arch = "x86_64")]
    let use_avx2_temporal = avx2 && !use_avx2_nt && !use_sse2_nt && W.is_multiple_of(32);
    #[cfg(target_arch = "x86_64")]
    let used_nt = use_avx2_nt || use_sse2_nt;
    let lookahead = PREFETCH_LOOKAHEAD;

    for ((id_chunk, w_chunk), s_chunk) in ids
        .chunks(chunk_rows)
        .zip(w_dst.chunks_mut(chunk_rows))
        .zip(s_dst.chunks_mut(chunk_rows))
    {
        if stop() {
            #[cfg(target_arch = "x86_64")]
            if used_nt {
                // SAFETY: SSE2 `_mm_sfence` is baseline on x86_64 and orders
                // any prior streaming stores before returning.
                unsafe { std::arch::x86_64::_mm_sfence() };
            }
            return (completed, Err(RowSource::stopped(layer)));
        }
        let n = id_chunk.len();
        #[cfg(target_arch = "x86_64")]
        if use_avx2_nt {
            // SAFETY: `use_avx2_nt` verified `avx2`, `W % 64 == 0`, and 32-byte
            // alignment of `w_dst` (preserved by `chunk_rows * W`); the entry
            // scan + assert verified all ids `< rows <= src.len()` and chunk
            // lengths match.
            unsafe {
                if all_live {
                    gather_chunk_avx2_nt::<W, S, true>(
                        id_chunk, w_src, s_src, w_chunk, s_chunk, w_base, s_base,
                    );
                } else {
                    gather_chunk_avx2_nt::<W, S, false>(
                        id_chunk, w_src, s_src, w_chunk, s_chunk, w_base, s_base,
                    );
                }
            }
            completed += n as u64;
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_temporal {
            // SAFETY: `use_avx2_temporal` verified `avx2` and `W % 32 == 0`;
            // the entry scan + assert verified all ids `< rows <= src.len()`
            // and chunk lengths match.
            unsafe {
                if all_live {
                    gather_chunk_avx2_temporal::<W, S, true>(
                        id_chunk, w_src, s_src, w_chunk, s_chunk, w_base, s_base,
                    );
                } else {
                    gather_chunk_avx2_temporal::<W, S, false>(
                        id_chunk, w_src, s_src, w_chunk, s_chunk, w_base, s_base,
                    );
                }
            }
            completed += n as u64;
            continue;
        }
        let head = n.saturating_sub(lookahead);
        // Prime the first `min(n, lookahead)` random DRAM/TLB misses
        // in parallel before copying row 0.
        #[cfg(target_arch = "x86_64")]
        if all_live {
            for &pf_id in &id_chunk[..n.min(lookahead)] {
                // SAFETY: `all_live` proved `0 <= pf_id < rows` and the entry
                // assert proved `rows <= w_src.len().min(s_src.len())`.
                unsafe { prefetch_row_live_fixed::<W, S>(w_base, s_base, pf_id as usize) };
            }
        } else {
            for &pf_id in &id_chunk[..n.min(lookahead)] {
                // SAFETY: every id in `ids` was validated `< rows` above and
                // both plane lengths cover `rows * W` and `rows * S`.
                unsafe { prefetch_row_fixed::<W, S>(w_base, s_base, pf_id) };
            }
        }
        #[cfg(target_arch = "x86_64")]
        if use_sse2_nt {
            if all_live {
                for i in 0..head {
                    // SAFETY: `i < head <= n - lookahead`, `all_live`
                    // proved every id in `id_chunk` is in `0..rows`, and the
                    // entry assert proved `rows <= w_src.len().min(s_src.len())`
                    // and `n <= w_chunk.len().min(s_chunk.len())`. `dst_ptr` is
                    // 16-byte aligned (`use_sse2_nt` checked base & `W % 64 == 0`).
                    unsafe {
                        let pf_row = *id_chunk.get_unchecked(i + lookahead) as usize;
                        prefetch_row_live_fixed::<W, S>(w_base, s_base, pf_row);
                        let row = *id_chunk.get_unchecked(i) as usize;
                        let dst_ptr = w_chunk
                            .get_unchecked_mut(i)
                            .as_mut_ptr()
                            .cast::<std::arch::x86_64::__m128i>();
                        let src_ptr = w_src
                            .get_unchecked(row)
                            .as_ptr()
                            .cast::<std::arch::x86_64::__m128i>();
                        let mut v = 0usize;
                        while v < W / 16 {
                            let vec = std::arch::x86_64::_mm_loadu_si128(src_ptr.add(v));
                            std::arch::x86_64::_mm_stream_si128(dst_ptr.add(v), vec);
                            v += 1;
                        }
                        *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                    }
                }
                for i in head..n {
                    // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())`,
                    // `all_live` proved `0 <= row < rows <= w_src.len().min(s_src.len())`,
                    // and `use_sse2_nt` proved 16-byte alignment of `dst_ptr`.
                    unsafe {
                        let row = *id_chunk.get_unchecked(i) as usize;
                        let dst_ptr = w_chunk
                            .get_unchecked_mut(i)
                            .as_mut_ptr()
                            .cast::<std::arch::x86_64::__m128i>();
                        let src_ptr = w_src
                            .get_unchecked(row)
                            .as_ptr()
                            .cast::<std::arch::x86_64::__m128i>();
                        let mut v = 0usize;
                        while v < W / 16 {
                            let vec = std::arch::x86_64::_mm_loadu_si128(src_ptr.add(v));
                            std::arch::x86_64::_mm_stream_si128(dst_ptr.add(v), vec);
                            v += 1;
                        }
                        *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                    }
                }
                completed += n as u64;
                continue;
            }
            // SAFETY: SSE2 `_mm_setzero_si128` is baseline on x86_64.
            let zero = unsafe { std::arch::x86_64::_mm_setzero_si128() };
            for i in 0..head {
                // SAFETY: `i < head <= n - lookahead`, every id was
                // validated `< rows <= w_src.len().min(s_src.len())`, and
                // `use_sse2_nt` proved 16-byte alignment of `dst_ptr`.
                unsafe {
                    prefetch_row_fixed::<W, S>(
                        w_base,
                        s_base,
                        *id_chunk.get_unchecked(i + lookahead),
                    );
                    let id = *id_chunk.get_unchecked(i);
                    let dst_ptr = w_chunk
                        .get_unchecked_mut(i)
                        .as_mut_ptr()
                        .cast::<std::arch::x86_64::__m128i>();
                    if id < 0 {
                        let mut v = 0usize;
                        while v < W / 16 {
                            std::arch::x86_64::_mm_stream_si128(dst_ptr.add(v), zero);
                            v += 1;
                        }
                        *s_chunk.get_unchecked_mut(i) = [0u8; S];
                    } else {
                        let row = id as usize;
                        let src_ptr = w_src
                            .get_unchecked(row)
                            .as_ptr()
                            .cast::<std::arch::x86_64::__m128i>();
                        let mut v = 0usize;
                        while v < W / 16 {
                            let vec = std::arch::x86_64::_mm_loadu_si128(src_ptr.add(v));
                            std::arch::x86_64::_mm_stream_si128(dst_ptr.add(v), vec);
                            v += 1;
                        }
                        *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                    }
                }
            }
            for i in head..n {
                // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())`, every
                // non-negative `id < rows <= w_src.len().min(s_src.len())`, and
                // `use_sse2_nt` proved 16-byte alignment of `dst_ptr`.
                unsafe {
                    let id = *id_chunk.get_unchecked(i);
                    let dst_ptr = w_chunk
                        .get_unchecked_mut(i)
                        .as_mut_ptr()
                        .cast::<std::arch::x86_64::__m128i>();
                    if id < 0 {
                        let mut v = 0usize;
                        while v < W / 16 {
                            std::arch::x86_64::_mm_stream_si128(dst_ptr.add(v), zero);
                            v += 1;
                        }
                        *s_chunk.get_unchecked_mut(i) = [0u8; S];
                    } else {
                        let row = id as usize;
                        let src_ptr = w_src
                            .get_unchecked(row)
                            .as_ptr()
                            .cast::<std::arch::x86_64::__m128i>();
                        let mut v = 0usize;
                        while v < W / 16 {
                            let vec = std::arch::x86_64::_mm_loadu_si128(src_ptr.add(v));
                            std::arch::x86_64::_mm_stream_si128(dst_ptr.add(v), vec);
                            v += 1;
                        }
                        *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                    }
                }
            }
            completed += n as u64;
            continue;
        }
        if all_live {
            for i in 0..head {
                // SAFETY: `i < head <= n - lookahead`, `all_live`
                // proved every id is in `0..rows`, and the entry assert proved
                // `rows <= w_src.len().min(s_src.len())` and
                // `n <= w_chunk.len().min(s_chunk.len())`.
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let pf_row = *id_chunk.get_unchecked(i + lookahead) as usize;
                        prefetch_row_live_fixed::<W, S>(w_base, s_base, pf_row);
                    }
                    let row = *id_chunk.get_unchecked(i) as usize;
                    *w_chunk.get_unchecked_mut(i) = *w_src.get_unchecked(row);
                    *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                }
            }
            for i in head..n {
                // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())` and
                // `all_live` proved `0 <= row < rows <= w_src.len().min(s_src.len())`.
                unsafe {
                    let row = *id_chunk.get_unchecked(i) as usize;
                    *w_chunk.get_unchecked_mut(i) = *w_src.get_unchecked(row);
                    *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                }
            }
        } else {
            let mut i = 0;
            while i < n {
                #[cfg(target_arch = "x86_64")]
                if i < head {
                    // SAFETY: all nonnegative ids are in both source planes.
                    unsafe { prefetch_row_fixed::<W, S>(w_base, s_base, id_chunk[i + lookahead]) };
                }
                let id = id_chunk[i];
                if id < 0 {
                    // In a full-width TP4 request each owned column is followed
                    // by three DEAD columns. Clear the contiguous bytes once per
                    // plane, but only when the actual mailbox words are negative.
                    if i + 3 <= n && (id_chunk[i + 1] & id_chunk[i + 2]) < 0 {
                        #[cfg(target_arch = "x86_64")]
                        if i + 2 < head {
                            // SAFETY: these lookahead ids were validated too;
                            // irregular windows need not be DEAD at this offset.
                            unsafe {
                                for &pf in &id_chunk[i + lookahead + 1..i + lookahead + 3] {
                                    prefetch_row_fixed::<W, S>(w_base, s_base, pf);
                                }
                            }
                        }
                        w_chunk[i..i + 3].as_flattened_mut().fill(0);
                        s_chunk[i..i + 3].as_flattened_mut().fill(0);
                        i += 3;
                        continue;
                    }
                    w_chunk[i] = [0u8; W];
                    s_chunk[i] = [0u8; S];
                } else {
                    // SAFETY: the entry scan and extent check prove this
                    // nonnegative row exists in both source planes.
                    unsafe {
                        w_chunk[i] = *w_src.get_unchecked(id as usize);
                        s_chunk[i] = *s_src.get_unchecked(id as usize);
                    }
                }
                i += 1;
            }
        }
        completed += n as u64;
    }
    #[cfg(target_arch = "x86_64")]
    if used_nt {
        // SAFETY: SSE2 `_mm_sfence` is baseline on x86_64 and makes all
        // preceding non-temporal streaming writes globally visible before
        // returning to the caller (and before any GPU/DMA release flag).
        unsafe { std::arch::x86_64::_mm_sfence() };
    }
    (completed, Ok(()))
}

#[allow(clippy::too_many_arguments)]
fn gather_direct_generic(
    ids: &[i64],
    w_plane: &[u8],
    s_plane: &[u8],
    w_out: &mut [u8],
    s_out: &mut [u8],
    weight_row: usize,
    scale_row: usize,
    rows: u64,
    layer: u32,
    chunk_rows: usize,
    stop: &dyn Fn() -> bool,
) -> (u64, Result<()>) {
    if let Some(&bad) = ids.iter().find(|&&id| id >= rows as i64) {
        return (
            0,
            Err(Error::Container(format!(
                "engram table {layer} row {bad} is outside its {rows} staged row(s)"
            ))),
        );
    }
    let chunk_rows = chunk_rows.max(1);
    let mut completed = 0u64;
    #[cfg(target_arch = "x86_64")]
    let w_base = w_plane.as_ptr();
    #[cfg(target_arch = "x86_64")]
    let s_base = s_plane.as_ptr();

    let mut pos = 0usize;
    while pos < ids.len() {
        if stop() {
            return (completed, Err(RowSource::stopped(layer)));
        }
        let end = (pos + chunk_rows).min(ids.len());
        let id_chunk = &ids[pos..end];
        let w_chunk = &mut w_out[pos * weight_row..end * weight_row];
        let s_chunk = &mut s_out[pos * scale_row..end * scale_row];
        #[cfg(target_arch = "x86_64")]
        for &pf_id in &id_chunk[..id_chunk.len().min(PREFETCH_LOOKAHEAD)] {
            // SAFETY: every id in `ids` was validated `< rows` with both planes
            // covering `rows * row_bytes`.
            unsafe { prefetch_row_generic(w_base, s_base, weight_row, scale_row, pf_id) };
        }
        for (i, &id) in id_chunk.iter().enumerate() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&pf_id) = id_chunk.get(i + PREFETCH_LOOKAHEAD) {
                // SAFETY: `pf_id` was validated `< rows` with both planes
                // covering `rows * row_bytes`.
                unsafe { prefetch_row_generic(w_base, s_base, weight_row, scale_row, pf_id) };
            }
            let ws = i * weight_row;
            let ss = i * scale_row;
            if id < 0 {
                w_chunk[ws..ws + weight_row].fill(0);
                s_chunk[ss..ss + scale_row].fill(0);
            } else {
                let row = id as usize;
                let src_w = row * weight_row;
                let src_s = row * scale_row;
                w_chunk[ws..ws + weight_row].copy_from_slice(&w_plane[src_w..src_w + weight_row]);
                s_chunk[ss..ss + scale_row].copy_from_slice(&s_plane[src_s..src_s + scale_row]);
            }
        }
        completed += (end - pos) as u64;
        pos = end;
    }
    (completed, Ok(()))
}

#[allow(clippy::too_many_arguments)]
fn gather_direct_slices(
    ids: &[i64],
    w_plane: &[u8],
    s_plane: &[u8],
    w_out: &mut [u8],
    s_out: &mut [u8],
    weight_row: usize,
    scale_row: usize,
    rows: u64,
    layer: u32,
    chunk_rows: usize,
    stop: &dyn Fn() -> bool,
) -> (u64, Result<()>) {
    match (weight_row, scale_row) {
        (256, 8) => gather_direct_fixed::<256, 8>(
            ids, w_plane, s_plane, w_out, s_out, rows, layer, chunk_rows, stop,
        ),
        (512, 8) => gather_direct_fixed::<512, 8>(
            ids, w_plane, s_plane, w_out, s_out, rows, layer, chunk_rows, stop,
        ),
        (128, 8) => gather_direct_fixed::<128, 8>(
            ids, w_plane, s_plane, w_out, s_out, rows, layer, chunk_rows, stop,
        ),
        _ => gather_direct_generic(
            ids, w_plane, s_plane, w_out, s_out, weight_row, scale_row, rows, layer, chunk_rows,
            stop,
        ),
    }
}

/// Borrowed slice descriptor dispatched across persistent helper threads for the
/// duration of one [`GlobalGatherPool::execute`] call.
#[derive(Clone, Copy)]
struct GatherBatch {
    ids_ptr: *const i64,
    ids_len: usize,
    w_src_ptr: *const u8,
    w_src_len: usize,
    s_src_ptr: *const u8,
    s_src_len: usize,
    w_dst_ptr: *mut u8,
    s_dst_ptr: *mut u8,
    weight_row: usize,
    scale_row: usize,
    rows: u64,
    layer: u32,
    chunk_rows: usize,
    workers: usize,
    track_faults: bool,
    stop_ptr: *const (dyn Fn() -> bool + Sync + 'static),
}

// SAFETY: `GatherBatch` lives inside a per-call `Arc<BatchState>` whose
// `claim_state` gates every helper entry with `BATCH_CLOSED_BIT` and tracks
// every active helper in `in_flight`. `BatchFinishGuard::drop` sets
// `BATCH_CLOSED_BIT` (`SeqCst`) and unconditionally waits until `in_flight == 0`
// before `GlobalGatherPool::execute` returns or unwinds. All source slices
// (`ids`, `w_src`, `s_src`) are read-only, `stop_ptr` points to a `Sync`
// closure, and each slice `0..workers` writes strictly to its own disjoint
// `[start..end)` subslice of `w_dst`/`s_dst`.
unsafe impl Send for GatherBatch {}
// SAFETY: same disjointness and `BatchFinishGuard` lifetime invariant as `Send`.
unsafe impl Sync for GatherBatch {}

/// Bounded helper spin before parking via `std::thread::park`, catching
/// back-to-back multi-table gathers without starving rank threads on runqueues.
const HELPER_SPIN_ITERS: u32 = 1_024;
/// Bounded caller spin in `BatchFinishGuard::drop` before parking on `done_cv`.
const CALLER_SPIN_ITERS: u32 = 2_048;
/// Cache-line-isolated per-helper park-flag slots; helpers at or above this
/// index still wake safely via unconditional `Thread::unpark`.
const HELPER_PARK_SLOTS: usize = 32;
/// Upper bound on test/isolated pool helpers so `BatchState::claim_state`
/// bitfields (`next_slice`, `in_flight`) can never overflow.
const MAX_POOL_HELPERS: usize = 0xFFFF;

/// Bit 63 of [`BatchState::claim_state`]: once set by `BatchFinishGuard::drop`,
/// no helper may claim a new slice or dereference `batch`.
const BATCH_CLOSED_BIT: u64 = 1u64 << 63;
/// Bits 32..63 of [`BatchState::claim_state`]: active helpers borrowing `batch`.
const BATCH_IN_FLIGHT_SHIFT: u32 = 32;
const BATCH_IN_FLIGHT_MASK: u64 = 0x7FFF_FFFF;
/// Bits 0..32 of [`BatchState::claim_state`]: next unclaimed slice index.
const BATCH_NEXT_SLICE_MASK: u64 = 0xFFFF_FFFF;

fn global_gather_pool_cap() -> usize {
    (std::thread::available_parallelism().map_or(4, usize::from) / 2).clamp(2, 12)
}

#[repr(align(64))]
struct CachePadded<T>(T);

/// Per-call concurrent batch state shared between the caller and any helpers
/// from [`GlobalGatherPool`] that claim slices of this gather.
struct BatchState {
    batch: GatherBatch,
    total_slices: usize,
    /// Single-word atomic `(closed << 63) | (in_flight << 32) | next_slice`.
    /// Slice 0 is reserved directly for the caller, so this starts at `1`.
    claim_state: CachePadded<AtomicU64>,
    caller_sleeping: AtomicBool,
    has_error: AtomicBool,
    completed: AtomicU64,
    major_faults: AtomicU64,
    panicked: AtomicBool,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    error: Mutex<Option<(usize, Error)>>,
}

impl BatchState {
    fn new(batch: GatherBatch, total_slices: usize) -> Self {
        Self {
            batch,
            total_slices,
            claim_state: CachePadded(AtomicU64::new(1)),
            caller_sleeping: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            completed: AtomicU64::new(0),
            major_faults: AtomicU64::new(0),
            panicked: AtomicBool::new(false),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        }
    }

    #[inline]
    fn has_unclaimed_slices(&self) -> bool {
        let cur = self.claim_state.0.load(Ordering::Acquire);
        (cur & BATCH_CLOSED_BIT) == 0
            && ((cur & BATCH_NEXT_SLICE_MASK) as usize) < self.total_slices
    }

    #[inline]
    fn in_flight(&self, ordering: Ordering) -> u64 {
        (self.claim_state.0.load(ordering) >> BATCH_IN_FLIGHT_SHIFT) & BATCH_IN_FLIGHT_MASK
    }

    /// Atomically claim the next slice for a helper and increment `in_flight`
    /// in one CAS, refusing once `BATCH_CLOSED_BIT` is set.
    fn try_claim_helper(&self) -> Option<usize> {
        let mut cur = self.claim_state.0.load(Ordering::Acquire);
        loop {
            if (cur & BATCH_CLOSED_BIT) != 0 {
                return None;
            }
            let next = (cur & BATCH_NEXT_SLICE_MASK) as usize;
            if next >= self.total_slices {
                return None;
            }
            let updated = (cur + 1) + (1u64 << BATCH_IN_FLIGHT_SHIFT);
            match self.claim_state.0.compare_exchange_weak(
                cur,
                updated,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(next),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically claim an unclaimed slice on the calling thread itself, so
    /// heavy multi-caller contention never stalls behind busy helpers.
    fn try_claim_caller(&self) -> Option<usize> {
        let mut cur = self.claim_state.0.load(Ordering::Acquire);
        loop {
            if (cur & BATCH_CLOSED_BIT) != 0 {
                return None;
            }
            let next = (cur & BATCH_NEXT_SLICE_MASK) as usize;
            if next >= self.total_slices {
                return None;
            }
            let updated = cur + 1;
            match self.claim_state.0.compare_exchange_weak(
                cur,
                updated,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(next),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Release one helper's `in_flight` borrow and wake a parked caller if this
    /// was the last active helper on the batch.
    fn finish_helper(&self) {
        let prev = self
            .claim_state
            .0
            .fetch_sub(1u64 << BATCH_IN_FLIGHT_SHIFT, Ordering::SeqCst);
        let remaining = ((prev >> BATCH_IN_FLIGHT_SHIFT) & BATCH_IN_FLIGHT_MASK) - 1;
        if remaining == 0 && self.caller_sleeping.load(Ordering::SeqCst) {
            let _done = self
                .done_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.done_cv.notify_one();
        }
    }
}

struct GlobalPoolShared {
    /// Set with `SeqCst` when an owned `GlobalGatherPool` drops.
    shutdown: AtomicBool,
    /// Dekker-synchronized non-empty indicator maintained under `queue.lock()`.
    queue_nonempty: CachePadded<AtomicBool>,
    /// Per-helper parked indicators on independent cache lines (Dekker `SeqCst`
    /// guarded against `queue_nonempty`) so callers unpark ONLY parked helpers.
    helper_parked: [CachePadded<AtomicBool>; HELPER_PARK_SLOTS],
    /// FIFO queue of active caller batches with unclaimed slices.
    queue: Mutex<VecDeque<Arc<BatchState>>>,
}

impl GlobalPoolShared {
    fn push_work(&self, state: Arc<BatchState>) {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while q.front().is_some_and(|b| !b.has_unclaimed_slices()) {
            q.pop_front();
        }
        if q.len() >= 8 {
            q.retain(|b| b.has_unclaimed_slices());
        }
        q.push_back(state);
        self.queue_nonempty.0.store(true, Ordering::SeqCst);
    }

    fn pop_work(&self) -> Option<(Arc<BatchState>, usize)> {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while let Some(front) = q.front() {
            if let Some(slice_idx) = front.try_claim_helper() {
                let state = if front.has_unclaimed_slices() {
                    Arc::clone(front)
                } else {
                    q.pop_front().expect("front batch was just inspected")
                };
                if q.is_empty() {
                    self.queue_nonempty.0.store(false, Ordering::SeqCst);
                }
                return Some((state, slice_idx));
            }
            q.pop_front();
        }
        self.queue_nonempty.0.store(false, Ordering::SeqCst);
        None
    }
}

struct BatchFinishGuard<'a> {
    pool: &'a GlobalGatherPool,
    state: &'a BatchState,
    demand: usize,
}

impl Drop for BatchFinishGuard<'_> {
    fn drop(&mut self) {
        // Close the batch first (`SeqCst`) so no helper can claim a new slice
        // or dereference `batch` after this point.
        let prev = self
            .state
            .claim_state
            .0
            .fetch_or(BATCH_CLOSED_BIT, Ordering::SeqCst);
        let in_flight = (prev >> BATCH_IN_FLIGHT_SHIFT) & BATCH_IN_FLIGHT_MASK;
        if in_flight != 0 {
            let mut done = false;
            for _ in 0..CALLER_SPIN_ITERS {
                if self.state.in_flight(Ordering::Acquire) == 0 {
                    done = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if !done && self.state.in_flight(Ordering::Acquire) != 0 {
                let mut guard = self
                    .state
                    .done_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.state.caller_sleeping.store(true, Ordering::SeqCst);
                while self.state.in_flight(Ordering::SeqCst) != 0 {
                    guard = self
                        .state
                        .done_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                self.state.caller_sleeping.store(false, Ordering::Relaxed);
            }
        }
        self.pool
            .active_demand
            .fetch_sub(self.demand, Ordering::Relaxed);
    }
}

fn run_gather_slice(batch: &GatherBatch, worker_index: usize) -> (u64, u64, Result<()>) {
    let chunk = batch.ids_len.div_ceil(batch.workers);
    let start = worker_index * chunk;
    let end = ((worker_index + 1) * chunk).min(batch.ids_len);
    if start >= end {
        return (0, 0, Ok(()));
    }
    let slice_rows = end - start;
    // SAFETY: `BatchFinishGuard` keeps the caller's slices and `stop` reference
    // live until every helper that claimed a slice exits `run_gather_slice` and
    // decrements `in_flight` to 0. `start..end` is strictly inside
    // `0..batch.ids_len` and pairwise disjoint across
    // `worker_index in 0..batch.workers`, so no two workers alias `w_dst` or
    // `s_dst`. `w_src`/`s_src` are immutable and live for the full call.
    let (ids, w_src, s_src, w_dst, s_dst, stop) = unsafe {
        (
            std::slice::from_raw_parts(batch.ids_ptr.add(start), slice_rows),
            std::slice::from_raw_parts(batch.w_src_ptr, batch.w_src_len),
            std::slice::from_raw_parts(batch.s_src_ptr, batch.s_src_len),
            std::slice::from_raw_parts_mut(
                batch.w_dst_ptr.add(start * batch.weight_row),
                slice_rows * batch.weight_row,
            ),
            std::slice::from_raw_parts_mut(
                batch.s_dst_ptr.add(start * batch.scale_row),
                slice_rows * batch.scale_row,
            ),
            &*batch.stop_ptr,
        )
    };
    let faults_before = if batch.track_faults {
        thread_major_faults()
    } else {
        0
    };
    let (completed, outcome) = gather_direct_slices(
        ids,
        w_src,
        s_src,
        w_dst,
        s_dst,
        batch.weight_row,
        batch.scale_row,
        batch.rows,
        batch.layer,
        batch.chunk_rows,
        stop,
    );
    let faults = if batch.track_faults {
        thread_major_faults().saturating_sub(faults_before)
    } else {
        0
    };
    (completed, faults, outcome)
}

fn global_gather_helper_loop(helper_id: usize, shared: Arc<GlobalPoolShared>) {
    loop {
        let mut spins = 0u32;
        let (state, slice_idx) = loop {
            if shared.queue_nonempty.0.load(Ordering::Acquire) {
                if let Some(work) = shared.pop_work() {
                    break work;
                }
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < HELPER_SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            loop {
                if helper_id < HELPER_PARK_SLOTS {
                    shared.helper_parked[helper_id]
                        .0
                        .store(true, Ordering::SeqCst);
                }
                if shared.queue_nonempty.0.load(Ordering::SeqCst) {
                    if helper_id < HELPER_PARK_SLOTS {
                        shared.helper_parked[helper_id]
                            .0
                            .store(false, Ordering::Relaxed);
                    }
                    break;
                }
                if shared.shutdown.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::park();
            }
            spins = 0;
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_gather_slice(&state.batch, slice_idx)
        }));
        match result {
            Ok((completed, faults, outcome)) => {
                state.completed.fetch_add(completed, Ordering::Relaxed);
                if faults != 0 {
                    state.major_faults.fetch_add(faults, Ordering::Relaxed);
                }
                if let Err(err) = outcome {
                    let mut slot = state
                        .error
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if slot
                        .as_ref()
                        .is_none_or(|(prev_idx, _)| slice_idx < *prev_idx)
                    {
                        *slot = Some((slice_idx, err));
                    }
                    state.has_error.store(true, Ordering::Release);
                }
            }
            Err(_) => {
                state.panicked.store(true, Ordering::Release);
            }
        }
        state.finish_helper();
    }
}

/// Bounded, process-wide shared Engram gather thread pool.
///
/// Replaces per-`RowSource` persistent helper pools (which spawned 48+ spinning
/// threads across 4 ranks × 2 tables × 2 workers) with a single shared pool
/// capped at `(available_parallelism / 2).clamp(2, 12)` `engram-gather-N`
/// threads. Concurrent `RowSource` callers submit independent per-call
/// [`BatchState`]s, execute slice 0 inline, and steal any remaining unclaimed
/// slices themselves so contention can never deadlock or stall behind busy
/// helpers.
struct GlobalGatherPool {
    shared: Arc<GlobalPoolShared>,
    threads: RwLock<Vec<std::thread::JoinHandle<()>>>,
    spawned_helpers: AtomicUsize,
    active_demand: AtomicUsize,
    wake_cursor: AtomicUsize,
    max_helpers: usize,
}

impl std::fmt::Debug for GlobalGatherPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalGatherPool")
            .field(
                "spawned_helpers",
                &self.spawned_helpers.load(Ordering::Relaxed),
            )
            .field("max_helpers", &self.max_helpers)
            .finish()
    }
}

impl GlobalGatherPool {
    fn global() -> &'static Self {
        static GLOBAL: OnceLock<GlobalGatherPool> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::with_cap(global_gather_pool_cap()))
    }

    fn with_cap(max_helpers: usize) -> Self {
        let max_helpers = max_helpers.min(MAX_POOL_HELPERS);
        let shared = Arc::new(GlobalPoolShared {
            shutdown: AtomicBool::new(false),
            queue_nonempty: CachePadded(AtomicBool::new(false)),
            helper_parked: std::array::from_fn(|_| CachePadded(AtomicBool::new(false))),
            queue: Mutex::new(VecDeque::new()),
        });
        Self {
            shared,
            threads: RwLock::new(Vec::with_capacity(max_helpers)),
            spawned_helpers: AtomicUsize::new(0),
            active_demand: AtomicUsize::new(0),
            wake_cursor: AtomicUsize::new(0),
            max_helpers,
        }
    }

    #[cfg(test)]
    fn spawned_helpers(&self) -> usize {
        self.spawned_helpers.load(Ordering::Acquire)
    }

    fn ensure_helpers(&self, needed: usize) {
        let target = needed.min(self.max_helpers);
        if self.spawned_helpers.load(Ordering::Acquire) >= target {
            return;
        }
        let mut threads = self
            .threads
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while threads.len() < target {
            let helper_id = threads.len();
            let shared = Arc::clone(&self.shared);
            let handle = std::thread::Builder::new()
                .name(format!("engram-gather-{helper_id}"))
                .spawn(move || global_gather_helper_loop(helper_id, shared))
                .expect("spawning persistent Engram gather helper");
            threads.push(handle);
            self.spawned_helpers.store(threads.len(), Ordering::Release);
        }
    }

    fn wake_parked_helpers(&self, needed: usize) {
        let spawned = self.spawned_helpers.load(Ordering::Acquire);
        if spawned == 0 || needed == 0 {
            return;
        }
        let start = self.wake_cursor.fetch_add(1, Ordering::Relaxed) % spawned;
        let mut wake_ids = [0usize; HELPER_PARK_SLOTS];
        let mut wake_id_len = 0usize;
        let mut woken = 0usize;
        let mut wake_overflow = false;
        for offset in 0..spawned {
            if woken >= needed {
                break;
            }
            let hid = (start + offset) % spawned;
            if hid >= HELPER_PARK_SLOTS {
                wake_overflow = true;
                woken += 1;
            } else if self.shared.helper_parked[hid]
                .0
                .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                wake_ids[wake_id_len] = hid;
                wake_id_len += 1;
                woken += 1;
            }
        }
        if wake_id_len == 0 && !wake_overflow {
            return;
        }
        let threads = self
            .threads
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &hid in &wake_ids[..wake_id_len] {
            if let Some(handle) = threads.get(hid) {
                handle.thread().unpark();
            }
        }
        if wake_overflow {
            for handle in threads.iter().skip(HELPER_PARK_SLOTS) {
                handle.thread().unpark();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        ids: &[i64],
        w_plane: &[u8],
        s_plane: &[u8],
        w_out: &mut [u8],
        s_out: &mut [u8],
        weight_row: usize,
        scale_row: usize,
        rows: u64,
        layer: u32,
        chunk_rows: usize,
        workers: usize,
        track_faults: bool,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> (u64, u64, Result<()>) {
        let needed_helpers = workers.saturating_sub(1).min(self.max_helpers);
        let total_workers = needed_helpers + 1;
        // SAFETY: erasing only the lifetime of `stop` to `'static` for storage
        // in `GatherBatch`; `BatchFinishGuard` guarantees every helper exits
        // `run_gather_slice` before `execute` returns or unwinds.
        let stop_ptr: *const (dyn Fn() -> bool + Sync + 'static) = unsafe {
            std::mem::transmute::<
                *const (dyn Fn() -> bool + Sync + '_),
                *const (dyn Fn() -> bool + Sync + 'static),
            >(stop as *const _)
        };
        let batch = GatherBatch {
            ids_ptr: ids.as_ptr(),
            ids_len: ids.len(),
            w_src_ptr: w_plane.as_ptr(),
            w_src_len: w_plane.len(),
            s_src_ptr: s_plane.as_ptr(),
            s_src_len: s_plane.len(),
            w_dst_ptr: w_out.as_mut_ptr(),
            s_dst_ptr: s_out.as_mut_ptr(),
            weight_row,
            scale_row,
            rows,
            layer,
            chunk_rows,
            workers: total_workers,
            track_faults,
            stop_ptr,
        };
        if needed_helpers == 0 {
            return run_gather_slice(&batch, 0);
        }
        let demand_now = self
            .active_demand
            .fetch_add(needed_helpers, Ordering::Relaxed)
            + needed_helpers;
        let state = Arc::new(BatchState::new(batch, total_workers));
        let guard = BatchFinishGuard {
            pool: self,
            state: &state,
            demand: needed_helpers,
        };
        self.ensure_helpers(demand_now);
        self.shared.push_work(Arc::clone(&state));
        self.wake_parked_helpers(needed_helpers);

        let mut local_completed = 0u64;
        let mut local_faults = 0u64;
        let mut local_err: Option<(usize, Error)> = None;
        let mut record_local = |slice_idx: usize, c: u64, f: u64, outcome: Result<()>| {
            local_completed += c;
            local_faults += f;
            if let Err(err) = outcome {
                if local_err
                    .as_ref()
                    .is_none_or(|(prev_idx, _)| slice_idx < *prev_idx)
                {
                    local_err = Some((slice_idx, err));
                }
            }
        };

        let (c0, f0, r0) = run_gather_slice(&state.batch, 0);
        record_local(0, c0, f0, r0);
        while let Some(slice_idx) = state.try_claim_caller() {
            let (c, f, r) = run_gather_slice(&state.batch, slice_idx);
            record_local(slice_idx, c, f, r);
        }
        drop(guard);

        if state.panicked.load(Ordering::Acquire) {
            panic!("Engram gather worker panicked");
        }
        let total_completed = local_completed + state.completed.load(Ordering::Acquire);
        let total_faults = local_faults + state.major_faults.load(Ordering::Acquire);
        let helper_err = if state.has_error.load(Ordering::Acquire) {
            state
                .error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        } else {
            None
        };
        let outcome = match (local_err, helper_err) {
            (Some((li, le)), Some((hi, he))) => Err(if li <= hi { le } else { he }),
            (Some((_, e)), None) | (None, Some((_, e))) => Err(e),
            (None, None) => Ok(()),
        };
        (total_completed, total_faults, outcome)
    }
}

impl Drop for GlobalGatherPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        let mut threads = self
            .threads
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for handle in threads.iter() {
            handle.thread().unpark();
        }
        for handle in threads.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
struct DirectGatherPool {
    pool: GlobalGatherPool,
}

#[cfg(test)]
impl DirectGatherPool {
    fn new(helpers: usize) -> Self {
        let pool = GlobalGatherPool::with_cap(helpers);
        pool.ensure_helpers(helpers);
        Self { pool }
    }

    fn ensure_helpers(&mut self, needed: usize) {
        let needed = needed.min(MAX_POOL_HELPERS);
        if needed > self.pool.max_helpers {
            self.pool.max_helpers = needed;
        }
        self.pool.ensure_helpers(needed);
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        ids: &[i64],
        w_plane: &[u8],
        s_plane: &[u8],
        w_out: &mut [u8],
        s_out: &mut [u8],
        weight_row: usize,
        scale_row: usize,
        rows: u64,
        layer: u32,
        chunk_rows: usize,
        workers: usize,
        track_faults: bool,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> (u64, u64, Result<()>) {
        self.pool.execute(
            ids,
            w_plane,
            s_plane,
            w_out,
            s_out,
            weight_row,
            scale_row,
            rows,
            layer,
            chunk_rows,
            workers,
            track_faults,
            stop,
        )
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod scale_pages_bench;

#[cfg(test)]
mod slab_cache_tests {
    use super::*;

    #[test]
    fn flat_slab_row_cache_reuses_slots_honors_pins_and_matches_direct_planes() {
        let mut cache = RowCache::new(3);
        let row_w = |r: u64| [r as u8, (r + 1) as u8, (r + 2) as u8, (r + 3) as u8];
        let row_s = |r: u64| [(r * 3) as u8, (r * 5) as u8];

        for r in 0..3u64 {
            cache.insert(r, row_w(r), row_s(r));
        }
        assert_eq!(cache.rows.len(), 3);
        assert_eq!(cache.weight_slab.len(), 3 * 4);
        assert_eq!(cache.scale_slab.len(), 3 * 2);

        // Pin row 0 (LRU) and insert rows 3..10: row 0 stays, evicted slots are
        // recycled, and slabs never grow past `(limit + 1)` slots.
        assert_eq!(cache.pin(&[0]), vec![0]);
        for r in 3..10u64 {
            cache.insert(r, row_w(r), row_s(r));
        }
        assert_eq!(cache.rows.len(), 3);
        assert!(cache.weight_slab.len() <= 4 * 4);
        assert!(cache.scale_slab.len() <= 4 * 2);
        assert_eq!(cache.get(0), Some((&row_w(0)[..], &row_s(0)[..])));
        assert_eq!(cache.get(8), Some((&row_w(8)[..], &row_s(8)[..])));
        assert_eq!(cache.get(9), Some((&row_w(9)[..], &row_s(9)[..])));
        assert_eq!(cache.get(1), None);

        // `clear_unpinned` keeps pinned row 0, then unpin + clear_unpinned frees slabs.
        assert_eq!(cache.clear_unpinned(), 2);
        assert_eq!(cache.get(0), Some((&row_w(0)[..], &row_s(0)[..])));
        cache.unpin(&[0]);
        assert_eq!(cache.clear_unpinned(), 1);
        assert!(cache.weight_slab.is_empty());
        assert!(cache.scale_slab.is_empty());
        cache.insert(11, row_w(11), row_s(11));
        assert_eq!(cache.get(11), Some((&row_w(11)[..], &row_s(11)[..])));

        // Verify sorted-pair `stage` scatter matches direct plane slices with
        // heavy duplicates and interleaved cold/warm misses.
        let rows = 32u64;
        let w_row = 16u64;
        let s_row = 2u64;
        let weights: Vec<u8> = (0..(rows * w_row) as usize)
            .map(|i| ((i * 13 + 7) & 0xff) as u8)
            .collect();
        let scales: Vec<u8> = (0..(rows * s_row) as usize)
            .map(|i| ((i * 5 + 3) & 0xff) as u8)
            .collect();
        let mut src = RowSource::ram(0, rows, w_row, s_row, weights.clone(), scales.clone())
            .expect("ram source");
        let req = [12u64, 0, 12, 31, 7, 7, 1, 31, 0, 12, 15, 16, 15];
        for _ in 0..2 {
            let (got_w, got_s) = src.stage(&req).expect("stage");
            for (pos, &row) in req.iter().enumerate() {
                let r = row as usize;
                let w_want = &weights[r * w_row as usize..(r + 1) * w_row as usize];
                let s_want = &scales[r * s_row as usize..(r + 1) * s_row as usize];
                assert_eq!(
                    &got_w[pos * w_row as usize..(pos + 1) * w_row as usize],
                    w_want
                );
                assert_eq!(
                    &got_s[pos * s_row as usize..(pos + 1) * s_row as usize],
                    s_want
                );
            }
        }
    }

    #[test]
    fn row_cache_pinned_trim_reenters_lru_and_populated_parallel_stage_matches() {
        // 1. RowCache pin -> trim -> hit while pinned -> double-pin -> unpin
        //    must keep O(1) pinned_rows() exact and re-enter LRU at latest stamp.
        let mut cache = RowCache::new(4);
        let w = [7u8; 4];
        let s = [3u8; 1];
        for r in 0..4u64 {
            cache.insert(r, w, s);
        }
        assert_eq!(cache.pinned_rows(), 0);
        assert_eq!(cache.pin(&[0, 1]), vec![0, 1]);
        assert_eq!(cache.pinned_rows(), 2);
        // Double-pin row 0: pinned_rows stays 2 until both pins release.
        assert!(cache.pin(&[0]).is_empty());
        assert_eq!(cache.pinned_rows(), 2);
        // Touch row 0 while pinned so its stamp moves past row 1.
        assert!(cache.get(0).is_some());
        // Insert rows 4, 5: must evict unpinned 2, 3 while keeping pinned 0, 1.
        cache.insert(4, w, s);
        cache.insert(5, w, s);
        assert!(cache.rows.contains_key(&0));
        assert!(cache.rows.contains_key(&1));
        assert!(!cache.rows.contains_key(&2));
        assert!(!cache.rows.contains_key(&3));
        assert_eq!(cache.pinned_rows(), 2);
        // Release one pin on row 0 (still pinned once) and final pin on row 1.
        cache.unpin(&[0, 1]);
        assert_eq!(cache.pinned_rows(), 1);
        // Inserting row 6 must now evict newly-unpinned row 1 (oldest stamp), not 0.
        cache.insert(6, w, s);
        assert!(cache.rows.contains_key(&0));
        assert!(!cache.rows.contains_key(&1));
        // Release final pin on row 0 -> pinned_rows drops to 0 and row 0 re-enters LRU.
        cache.unpin(&[0]);
        assert_eq!(cache.pinned_rows(), 0);
        cache.insert(7, w, s);
        assert!(!cache.rows.contains_key(&0));

        // 2. Populated mapped RowSource::stage and 2-table parallel stage_launch
        //    must match reference RAM sources byte for byte.
        use crate::engram::{Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod};
        use std::io::Write;
        let primes: Vec<u64> = (0..24u64).map(|i| 31 + i * 2).collect();
        let mut offsets = Vec::with_capacity(24);
        let mut total_rows = 0u64;
        for &p in &primes {
            offsets.push(total_rows);
            total_rows += p;
        }
        let weight_row = 64u64;
        let scale_row = 2u64;
        let w_bytes = (total_rows * weight_row) as usize;
        let s_bytes = (total_rows * scale_row) as usize;
        let build_pair = |layer: u32, salt: u8| -> (RowSource, RowSource, std::path::PathBuf) {
            let mut weights = vec![0u8; w_bytes];
            let mut scales = vec![0u8; s_bytes];
            for (i, b) in weights.iter_mut().enumerate() {
                *b = ((i * 29 + salt as usize) & 0xff) as u8;
            }
            for (i, b) in scales.iter_mut().enumerate() {
                *b = ((i * 11 + salt as usize) & 0xff) as u8;
            }
            let path = std::env::temp_dir().join(format!(
                "ember-pr39-parity-{}-{layer}.bin",
                std::process::id()
            ));
            {
                let mut f = File::create(&path).unwrap();
                f.write_all(&weights).unwrap();
                f.write_all(&scales).unwrap();
            }
            let f = std::fs::OpenOptions::new().read(true).open(&path).unwrap();
            let mapped = RowSource::mapped(
                layer,
                total_rows,
                weight_row,
                scale_row,
                PlaneRef {
                    offset: 0,
                    bytes: w_bytes as u64,
                },
                PlaneRef {
                    offset: w_bytes as u64,
                    bytes: s_bytes as u64,
                },
                f,
            )
            .unwrap();
            mapped.mapped_weights().unwrap().mark_populated();
            let ram =
                RowSource::ram(layer, total_rows, weight_row, scale_row, weights, scales).unwrap();
            (mapped, ram, path)
        };
        let (m1, r1, p1) = build_pair(1, 5);
        let (m14, r14, p14) = build_pair(14, 19);
        let mut mapped_sources = [m1, m14];
        let mut ram_sources = [r1, r14];
        let make_table = |layer: u32, mults: Vec<u64>| EngramTable {
            layer,
            rows: total_rows,
            width: 64,
            scale_block: 32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: w_bytes as u64,
            },
            scales: PlaneRef {
                offset: w_bytes as u64,
                bytes: s_bytes as u64,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: [2u32, 3, 4]
                    .iter()
                    .flat_map(|o| std::iter::repeat_n(*o, 8))
                    .collect(),
                multipliers: mults,
                primes: primes.clone(),
                offsets: offsets.clone(),
            },
            buffers: Default::default(),
            selected: crate::engram::SelectedSpan {
                rank: 0,
                first_row: 0,
                rows: total_rows,
            },
            global_scale: 0.0,
            row_layout: Default::default(),
            staged: None,
        };
        let catalog = EngramCatalog {
            token_map: (0..256u32).map(|i| (i * 7 + 1) % 128).collect(),
            pad_token_id: 2,
            compressed_vocabulary: 128,
            tables: vec![
                make_table(1, vec![3, 5, 7, 11]),
                make_table(14, vec![13, 17, 19, 23]),
            ],
        };
        let tokens: Vec<i64> = (0..64i64).map(|i| (i * 13) % 256).collect();
        let got = catalog.stage_launch(&mut mapped_sources, &tokens).unwrap();
        let want = catalog.stage_launch(&mut ram_sources, &tokens).unwrap();
        assert_eq!(got.tables.len(), want.tables.len());
        for (a, b) in got.tables.iter().zip(&want.tables) {
            assert_eq!(a.layer, b.layer);
            assert_eq!(a.weights, b.weights);
            assert_eq!(a.scales, b.scales);
        }
        let win_a = &tokens[..32];
        let win_b = &tokens[32..];
        let got_w = catalog
            .stage_launch_windows(&mut mapped_sources, &[win_a, win_b])
            .unwrap();
        let want_w = catalog
            .stage_launch_windows(&mut ram_sources, &[win_a, win_b])
            .unwrap();
        for (a, b) in got_w.tables.iter().zip(&want_w.tables) {
            assert_eq!(a.weights, b.weights);
            assert_eq!(a.scales, b.scales);
        }
        let pending_wins: Vec<&[i64]> = (0..24).map(|i| &tokens[i..i + 4]).collect();
        let got_p = catalog
            .stage_launch_pending_rows(&mut mapped_sources, &pending_wins)
            .unwrap();
        let want_p = catalog
            .stage_launch_pending_rows(&mut ram_sources, &pending_wins)
            .unwrap();
        for (a, b) in got_p.tables.iter().zip(&want_p.tables) {
            assert_eq!(a.weights, b.weights);
            assert_eq!(a.scales, b.scales);
        }
        let _ = std::fs::remove_file(p1);
        let _ = std::fs::remove_file(p14);
    }

    #[test]
    fn gather_direct_fixed_all_live_mixed_dead_and_oob_match_contract() {
        const W: usize = 256;
        const S: usize = 8;
        let rows = 512u64;
        let w_plane: Vec<u8> = (0..(rows as usize) * W)
            .map(|i| ((i * 31 + i / W * 13 + 7) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(rows as usize) * S)
            .map(|i| ((i * 17 + i / S * 11 + 3) & 0xff) as u8)
            .collect();

        // All 24 columns live (span-local), only the rank's 6 of 24 live
        // (head-partitioned), and that same rank's 6-column compact image.
        let live_ids: Vec<i64> = (0..768)
            .map(|i| ((i * 37) % rows as usize) as i64)
            .collect();
        let mut partitioned = live_ids.clone();
        for (i, id) in partitioned.iter_mut().enumerate() {
            if i % 4 != 0 {
                *id = -1;
            }
        }
        partitioned[0] = i64::MIN; // Any negative word is DEAD.
        let compact: Vec<_> = partitioned.iter().step_by(4).copied().collect();
        for ids in [&live_ids, &partitioned, &compact] {
            let mut got_w = vec![0xaa; ids.len() * W];
            let mut got_s = vec![0xbb; ids.len() * S];
            let (done, result) = gather_direct_fixed::<W, S>(
                ids,
                &w_plane,
                &s_plane,
                &mut got_w,
                &mut got_s,
                rows,
                1,
                47,
                &|| false,
            );
            result.unwrap();
            assert_eq!(done, ids.len() as u64);
            for ((&id, w), s) in ids
                .iter()
                .zip(got_w.chunks_exact(W))
                .zip(got_s.chunks_exact(S))
            {
                if let Ok(row) = usize::try_from(id) {
                    assert_eq!(w, &w_plane[row * W..(row + 1) * W]);
                    assert_eq!(s, &s_plane[row * S..(row + 1) * S]);
                } else {
                    assert_eq!(w, &[0; W]);
                    assert_eq!(s, &[0; S]);
                }
            }
        }

        // An out-of-bounds ID fails before any destination write.
        let mut bad_ids = live_ids;
        bad_ids[10] = 600;
        bad_ids[20] = i64::MAX;
        let mut w_fixed = vec![0x5a; bad_ids.len() * W];
        let mut s_fixed = vec![0xa5; bad_ids.len() * S];
        let (done_b, err_b) = gather_direct_fixed::<W, S>(
            &bad_ids,
            &w_plane,
            &s_plane,
            &mut w_fixed,
            &mut s_fixed,
            rows,
            1,
            4096,
            &|| panic!("out-of-bounds refusal precedes the first chunk"),
        );
        assert_eq!(done_b, 0);
        let msg = format!("{}", err_b.unwrap_err());
        assert!(msg.contains("row 600"), "expected first bad row 600: {msg}");
        assert!(w_fixed.iter().all(|&b| b == 0x5A));
        assert!(s_fixed.iter().all(|&b| b == 0xA5));

        // A stop between chunks must report only completed rows and leave the
        // remainder of both caller-owned destinations untouched.
        let polled = std::cell::Cell::new(false);
        let (done, stopped) = gather_direct_fixed::<W, S>(
            &partitioned,
            &w_plane,
            &s_plane,
            &mut w_fixed,
            &mut s_fixed,
            rows,
            1,
            47,
            &|| polled.replace(true),
        );
        assert!(stopped.is_err());
        assert_eq!(done, 47);
        assert!(w_fixed[47 * W..].iter().all(|&b| b == 0x5a));
        assert!(s_fixed[47 * S..].iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn fixed_gather_dead_runs_respect_live_words_and_destination_tail() {
        const W: usize = 256;
        let rows = [0x23; W];
        let scales = [0x45; 8];
        // The signs, not a shard or alignment assumption, determine the
        // contiguous zeros. Exercise singletons, pairs, triples and longer
        // runs on both sides of the prefetch/chunk boundary.
        let ids = [0, -1, 0, -1, -2, 0, -1, -2, i64::MIN, 0, -2, -3, -4, -5].repeat(3);
        for chunk in [1, 2, 3, 5, 32] {
            let mut w = vec![0x77; (ids.len() + 1) * W];
            let mut s = vec![0x99; (ids.len() + 1) * 8];
            let (done, result) = gather_direct_fixed::<W, 8>(
                &ids,
                &rows,
                &scales,
                &mut w,
                &mut s,
                1,
                0,
                chunk,
                &|| false,
            );
            result.unwrap();
            assert_eq!(done, ids.len() as u64);
            for (i, &id) in ids.iter().enumerate() {
                assert_eq!(w[i * W..][..W], if id < 0 { [0; W] } else { rows });
                assert_eq!(s[i * 8..][..8], if id < 0 { [0; 8] } else { scales });
            }
            assert_eq!(w[ids.len() * W..], [0x77; W]);
            assert_eq!(s[ids.len() * 8..], [0x99; 8]);
        }
    }

    #[test]
    fn scan_ids_bounds_and_live_avx2_matches_scalar_on_edges() {
        for limit in [0i64, 1, 7, 100, i64::MAX] {
            for len in [0usize, 1, 3, 4, 15, 16, 17, 31, 32, 33, 64] {
                let mut base = vec![0i64; len];
                if limit > 1 {
                    for (i, slot) in base.iter_mut().enumerate() {
                        *slot = (i as i64) % limit;
                    }
                }
                assert_eq!(
                    scan_ids_bounds_and_live(&base, limit, true),
                    scan_ids_bounds_and_live_scalar(&base, limit),
                    "base limit={limit} len={len}"
                );
                if len == 0 {
                    continue;
                }
                for pos in [0, len / 2, len - 1] {
                    for &probe in &[i64::MIN, -1, 0, limit.saturating_sub(1), limit, i64::MAX] {
                        let mut v = base.clone();
                        v[pos] = probe;
                        assert_eq!(
                            scan_ids_bounds_and_live(&v, limit, true),
                            scan_ids_bounds_and_live_scalar(&v, limit),
                            "limit={limit} len={len} pos={pos} probe={probe}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simd_fixed_gather_matches_generic_across_widths_alignments_and_nt_streaming() {
        fn check_width<const W: usize, const S: usize>(
            n_req: usize,
            dst_offset: usize,
            allow_avx2: bool,
        ) {
            let rows = 64u64;
            let w_plane: Vec<u8> = (0..(rows as usize) * W)
                .map(|i| ((i.wrapping_mul(41).wrapping_add(13)) & 0xff) as u8)
                .collect();
            let s_plane: Vec<u8> = (0..(rows as usize) * S)
                .map(|i| ((i.wrapping_mul(19).wrapping_add(5)) & 0xff) as u8)
                .collect();
            let live_ids: Vec<i64> = (0..n_req)
                .map(|i| ((i * 23 + 7) % rows as usize) as i64)
                .collect();
            let mut mixed_ids = live_ids.clone();
            if n_req > 10 {
                mixed_ids[0] = -1;
                mixed_ids[9] = -3;
                mixed_ids[n_req - 1] = -1;
            }
            for ids in [&live_ids, &mixed_ids] {
                let mut w_backing = vec![0xAAu8; ids.len() * W + dst_offset + 64];
                // Compute an exact 32-byte-aligned base so `dst_offset == 0` is
                // guaranteed to satisfy the 32B-aligned AVX2 NT guard and
                // `dst_offset == 16` is guaranteed to hit 16B-only alignment.
                let base_pad = (32 - ((w_backing.as_ptr() as usize) % 32)) % 32;
                let start = base_pad + dst_offset;
                let w_fixed = &mut w_backing[start..start + ids.len() * W];
                assert_eq!((w_fixed.as_ptr() as usize) % 32, dst_offset % 32);
                let mut s_fixed = vec![0xBBu8; ids.len() * S];
                let mut w_ref = vec![0xCCu8; ids.len() * W];
                let mut s_ref = vec![0xDDu8; ids.len() * S];
                let (d_f, r_f) = gather_direct_fixed_with_mode::<W, S>(
                    ids,
                    &w_plane,
                    &s_plane,
                    w_fixed,
                    &mut s_fixed,
                    rows,
                    1,
                    4096,
                    &|| false,
                    allow_avx2,
                );
                let (d_r, r_r) = gather_direct_generic(
                    ids,
                    &w_plane,
                    &s_plane,
                    &mut w_ref,
                    &mut s_ref,
                    W,
                    S,
                    rows,
                    1,
                    4096,
                    &|| false,
                );
                assert!(r_f.is_ok() && r_r.is_ok());
                assert_eq!(d_f, d_r);
                assert_eq!(w_fixed, w_ref.as_slice());
                assert_eq!(s_fixed, s_ref);
            }
        }

        // Cover W = 128, 256, 512 across exact 32B-aligned, 16B-only, and
        // unaligned offsets for BOTH AVX2 (when available) and SSE2/scalar.
        for allow_avx2 in [true, false] {
            for offset in [0usize, 1, 16] {
                check_width::<128, 8>(300, offset, allow_avx2);
                check_width::<256, 8>(300, offset, allow_avx2);
                check_width::<512, 8>(300, offset, allow_avx2);
            }
            // Cover >= 4 MiB non-temporal streaming stores (16,384 * 256 B = 4 MiB):
            // - allow_avx2=true,  offset=0  -> guaranteed 32B-aligned `_mm256_stream_si256`
            // - allow_avx2=true,  offset=16 -> AVX2 non-NT fallback
            // - allow_avx2=false, offset=0/16 -> guaranteed 16B-aligned `_mm_stream_si128`
            for offset in [0usize, 16] {
                check_width::<256, 8>(16_384, offset, allow_avx2);
            }
        }
    }

    #[test]
    fn lockfree_direct_gather_pool_handles_bursts_idle_wakeup_errors_and_stop() {
        const W: usize = 256;
        const S: usize = 8;
        let rows = 256u64;
        let w_plane: Vec<u8> = (0..(rows as usize) * W)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(rows as usize) * S)
            .map(|i| ((i.wrapping_mul(13).wrapping_add(3)) & 0xff) as u8)
            .collect();
        let ids: Vec<i64> = (0..1_536)
            .map(|i| {
                if i % 97 == 0 {
                    -1
                } else {
                    ((i * 29 + 5) % rows as usize) as i64
                }
            })
            .collect();
        let mut w_ref = vec![0u8; ids.len() * W];
        let mut s_ref = vec![0u8; ids.len() * S];
        let (ref_done, ref_res) = gather_direct_slices(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_ref,
            &mut s_ref,
            W,
            S,
            rows,
            1,
            4096,
            &|| false,
        );
        assert!(ref_res.is_ok());

        let mut pool = DirectGatherPool::new(1);
        let mut w_out = vec![0xEEu8; ids.len() * W];
        let mut s_out = vec![0xFFu8; ids.len() * S];

        // 1. Rapid back-to-back burst exercises the zero-mutex spin-wake fast path.
        for _ in 0..8 {
            w_out.fill(0x11);
            s_out.fill(0x22);
            let (done, _, res) = pool.execute(
                &ids,
                &w_plane,
                &s_plane,
                &mut w_out,
                &mut s_out,
                W,
                S,
                rows,
                1,
                4096,
                2,
                false,
                &|| false,
            );
            assert!(res.is_ok());
            assert_eq!(done, ref_done);
            assert_eq!(w_out, w_ref);
            assert_eq!(s_out, s_ref);
        }

        // 2. Grow helpers and let them park on `wake_cv`, then verify clean condvar wake.
        pool.ensure_helpers(3);
        std::thread::sleep(std::time::Duration::from_millis(5));
        w_out.fill(0x33);
        s_out.fill(0x44);
        let (done, _, res) = pool.execute(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_out,
            &mut s_out,
            W,
            S,
            rows,
            1,
            4096,
            4,
            false,
            &|| false,
        );
        assert!(res.is_ok());
        assert_eq!(done, ref_done);
        assert_eq!(w_out, w_ref);
        assert_eq!(s_out, s_ref);

        // 3. Helper-slice out-of-bounds error propagates cleanly and does not poison next call.
        let mut bad_ids = ids.clone();
        bad_ids[900] = 500;
        bad_ids[1400] = 700;
        let (_, _, err) = pool.execute(
            &bad_ids,
            &w_plane,
            &s_plane,
            &mut w_out,
            &mut s_out,
            W,
            S,
            rows,
            1,
            4096,
            4,
            false,
            &|| false,
        );
        let msg = format!("{}", err.unwrap_err());
        assert!(
            msg.contains("row 500"),
            "expected lowest helper index error row 500, got: {msg}"
        );

        // 4. Subsequent healthy call succeeds and clears `has_error`.
        let (done, _, res) = pool.execute(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_out,
            &mut s_out,
            W,
            S,
            rows,
            1,
            4096,
            4,
            false,
            &|| false,
        );
        assert!(res.is_ok());
        assert_eq!(done, ref_done);
        assert_eq!(w_out, w_ref);
        assert_eq!(s_out, s_ref);

        // 5. Stop closure interrupts cleanly.
        let (_, _, stopped) = pool.execute(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_out,
            &mut s_out,
            W,
            S,
            rows,
            1,
            4096,
            4,
            false,
            &|| true,
        );
        assert!(stopped.is_err());
    }

    #[test]
    fn lockfree_direct_gather_pool_handles_varying_worker_counts_exact() {
        // Regression test for packing `(generation, active_helpers)` in one
        // atomic `dispatch_word`: alternating `workers` across back-to-back
        // gathers (such as `engram_gather_bench`'s w=2 -> w=4 -> w=2 loop)
        // must never let an inactive helper pair an older generation with a
        // newer worker count, corrupt output buffers, or deadlock.
        const W: usize = 256;
        const S: usize = 8;
        let rows = 256u64;
        let w_plane: Vec<u8> = (0..(rows as usize) * W)
            .map(|i| ((i.wrapping_mul(53).wrapping_add(17)) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(rows as usize) * S)
            .map(|i| ((i.wrapping_mul(29).wrapping_add(7)) & 0xff) as u8)
            .collect();
        let ids: Vec<i64> = (0..512)
            .map(|i| {
                if i % 67 == 0 {
                    -1
                } else {
                    ((i * 31 + 13) % rows as usize) as i64
                }
            })
            .collect();
        let mut w_ref = vec![0u8; ids.len() * W];
        let mut s_ref = vec![0u8; ids.len() * S];
        let (ref_done, ref_res) = gather_direct_slices(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_ref,
            &mut s_ref,
            W,
            S,
            rows,
            1,
            4096,
            &|| false,
        );
        assert!(ref_res.is_ok());

        let mut pool = DirectGatherPool::new(3);
        let mut w_out = vec![0u8; ids.len() * W];
        let mut s_out = vec![0u8; ids.len() * S];
        let schedule = [2usize, 4, 2, 3, 1, 4, 2, 3];
        for iter in 0..4_000usize {
            let workers = schedule[iter % schedule.len()];
            w_out.fill((iter & 0xff) as u8);
            s_out.fill(((iter.wrapping_mul(7)) & 0xff) as u8);
            let (done, _, res) = pool.execute(
                &ids,
                &w_plane,
                &s_plane,
                &mut w_out,
                &mut s_out,
                W,
                S,
                rows,
                1,
                4096,
                workers,
                false,
                &|| false,
            );
            assert!(res.is_ok(), "iter={iter} workers={workers}: {res:?}");
            assert_eq!(done, ref_done, "iter={iter} workers={workers}");
            assert_eq!(
                w_out, w_ref,
                "weight mismatch iter={iter} workers={workers}"
            );
            assert_eq!(s_out, s_ref, "scale mismatch iter={iter} workers={workers}");
        }
    }

    #[test]
    fn nt_streaming_threshold_covers_tp4_prefill_slices_and_matches_scalar_across_2_and_4_workers()
    {
        const W: usize = 256;
        const S: usize = 8;
        // TP4 compact prefill1024 (6,144 rows = 1.5 MiB) at 2 workers gives
        // 768 KiB/worker, and prefill4096 (24,576 rows = 6.0 MiB) at 4 workers
        // gives 1.5 MiB/worker — both must clear `NT_MIN_BYTES` (256 KiB) and
        // `PARALLEL_MIN_ROWS` (2,048).
        const {
            assert!(PARALLEL_MIN_ROWS == 2_048);
        }
        #[cfg(target_arch = "x86_64")]
        const {
            assert!(6_144 / 2 * W >= NT_MIN_BYTES);
            assert!(24_576 / 4 * W >= NT_MIN_BYTES);
            assert!(48 * W < NT_MIN_BYTES);
        }
        let rows = 512u64;
        let w_plane: Vec<u8> = (0..(rows as usize) * W)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(rows as usize) * S)
            .map(|i| ((i.wrapping_mul(19).wrapping_add(3)) & 0xff) as u8)
            .collect();
        for &(n_ids, workers) in &[(6_144usize, 2usize), (16_384, 4)] {
            let ids: Vec<i64> = (0..n_ids)
                .map(|i| {
                    if i % 101 == 0 {
                        -1
                    } else {
                        ((i * 29 + 5) % rows as usize) as i64
                    }
                })
                .collect();
            let mut w_scalar = vec![0u8; n_ids * W];
            let mut s_scalar = vec![0u8; n_ids * S];
            let (done_scalar, res_scalar) = gather_direct_fixed_with_mode::<W, S>(
                &ids,
                &w_plane,
                &s_plane,
                &mut w_scalar,
                &mut s_scalar,
                rows,
                1,
                4096,
                &|| false,
                false,
            );
            assert!(res_scalar.is_ok());
            assert_eq!(done_scalar, n_ids as u64);

            let mut pool = DirectGatherPool::new(workers - 1);
            let mut w_par = vec![0xaau8; n_ids * W];
            let mut s_par = vec![0x55u8; n_ids * S];
            let (done_par, _, res_par) = pool.execute(
                &ids,
                &w_plane,
                &s_plane,
                &mut w_par,
                &mut s_par,
                W,
                S,
                rows,
                1,
                4096,
                workers,
                false,
                &|| false,
            );
            assert!(res_par.is_ok());
            assert_eq!(done_par, n_ids as u64);
            assert_eq!(w_par, w_scalar, "weight mismatch n={n_ids} w={workers}");
            assert_eq!(s_par, s_scalar, "scale mismatch n={n_ids} w={workers}");
        }
    }

    #[test]
    fn direct_gather_pool_per_helper_park_unpark_wakes_only_active_helpers_after_idle_park() {
        const W: usize = 64;
        const S: usize = 8;
        let rows = 128u64;
        let w_plane: Vec<u8> = (0..(rows as usize) * W)
            .map(|i| ((i.wrapping_mul(41).wrapping_add(5)) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(rows as usize) * S)
            .map(|i| ((i.wrapping_mul(17).wrapping_add(3)) & 0xff) as u8)
            .collect();
        let ids: Vec<i64> = (0..256)
            .map(|i| ((i * 19 + 7) % rows as usize) as i64)
            .collect();
        let mut w_ref = vec![0u8; ids.len() * W];
        let mut s_ref = vec![0u8; ids.len() * S];
        let (ref_done, ref_res) = gather_direct_slices(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_ref,
            &mut s_ref,
            W,
            S,
            rows,
            1,
            4096,
            &|| false,
        );
        assert!(ref_res.is_ok());

        let mut pool = DirectGatherPool::new(5);
        let mut w_out = vec![0u8; ids.len() * W];
        let mut s_out = vec![0u8; ids.len() * S];
        for (round, &workers) in [2usize, 4, 6, 2, 6, 3].iter().enumerate() {
            // Allow helpers to exhaust HELPER_SPIN_ITERS and park on their
            // individual thread tokens before dispatching the next width.
            std::thread::sleep(std::time::Duration::from_millis(2));
            w_out.fill(0xCC);
            s_out.fill(0xDD);
            let (done, _, res) = pool.execute(
                &ids,
                &w_plane,
                &s_plane,
                &mut w_out,
                &mut s_out,
                W,
                S,
                rows,
                1,
                4096,
                workers,
                false,
                &|| false,
            );
            assert!(res.is_ok(), "round={round} workers={workers}: {res:?}");
            assert_eq!(done, ref_done);
            assert_eq!(w_out, w_ref);
            assert_eq!(s_out, s_ref);
        }
    }

    #[test]
    #[ignore = "CPU microbenchmark for RowCache hit/eviction throughput"]
    fn row_cache_hot_path_bench() {
        const CAP: usize = 65_536;
        const HIT_ITERS: usize = 1_000_000;
        const CHURN_ITERS: usize = 262_144;
        let w = [0x5Au8; 256];
        let s = [0xA5u8; 8];

        let mut cache = RowCache::new(CAP);
        for r in 0..CAP as u64 {
            cache.insert(r.wrapping_mul(0x9e37_79b9_7f4a_7c15), w, s);
        }

        let t0 = std::time::Instant::now();
        let mut acc = 0u64;
        for i in 0..HIT_ITERS {
            let key = ((i.wrapping_mul(104_729)) % CAP) as u64;
            let row = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            if let Some((rw, rs)) = cache.get(row) {
                acc = acc.wrapping_add(u64::from(rw[0]) + u64::from(rs[0]));
            }
        }
        let hit_ns = t0.elapsed().as_nanos() as f64 / HIT_ITERS as f64;
        std::hint::black_box(acc);

        let t1 = std::time::Instant::now();
        for i in 0..CHURN_ITERS {
            let row = ((CAP + i) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            cache.insert(row, w, s);
        }
        let churn_ns = t1.elapsed().as_nanos() as f64 / CHURN_ITERS as f64;
        assert_eq!(cache.rows.len(), CAP);
        println!(
            "ROW_CACHE_BENCH cap={CAP} hit_ns={hit_ns:.2} churn_insert_evict_ns={churn_ns:.2}"
        );
    }

    #[test]
    fn row_cache_intrusive_lru_matches_reference_oracle() {
        const CAP: usize = 32;
        const UNIVERSE: u64 = 96;
        const OPS: usize = 10_000;

        let mut cache = RowCache::new(CAP);
        let mut oracle: std::collections::HashMap<u64, (u64, u32)> =
            std::collections::HashMap::new();
        let mut oracle_clock = 0u64;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut active_pins: Vec<Vec<u64>> = Vec::new();

        for step in 0..OPS {
            let op = next_u64() % 100;
            if op < 40 {
                let row = next_u64() % UNIVERSE;
                let w = [(row & 0xff) as u8; 8];
                let s = [((row * 7) & 0xff) as u8; 2];
                cache.insert(row, w, s);
                if let std::collections::hash_map::Entry::Vacant(slot) = oracle.entry(row) {
                    oracle_clock += 1;
                    slot.insert((oracle_clock, 0));
                    while oracle.len() > CAP {
                        let victim = oracle
                            .iter()
                            .filter(|(_, &(_, pins))| pins == 0)
                            .min_by_key(|(&r, &(stamp, _))| (stamp, r))
                            .map(|(&r, _)| r);
                        let Some(v) = victim else { break };
                        oracle.remove(&v);
                    }
                }
            } else if op < 75 {
                let row = next_u64() % UNIVERSE;
                let got = cache.get(row).map(|(w, s)| (w.to_vec(), s.to_vec()));
                oracle_clock += 1;
                if let Some(meta) = oracle.get_mut(&row) {
                    meta.0 = oracle_clock;
                    let want_w = vec![(row & 0xff) as u8; 8];
                    let want_s = vec![((row * 7) & 0xff) as u8; 2];
                    assert_eq!(got, Some((want_w, want_s)), "step {step} hit row {row}");
                } else {
                    assert_eq!(got, None, "step {step} miss row {row}");
                }
            } else if op < 87 {
                let n = ((next_u64() % 4) + 1) as usize;
                let batch: Vec<u64> = (0..n).map(|_| next_u64() % UNIVERSE).collect();
                let pinned = cache.pin(&batch);
                let mut oracle_pinned = Vec::new();
                for &r in &batch {
                    if let Some(meta) = oracle.get_mut(&r) {
                        if meta.1 == 0 {
                            oracle_pinned.push(r);
                        }
                        meta.1 = meta.1.saturating_add(1);
                    }
                }
                assert_eq!(pinned, oracle_pinned, "step {step} pin");
                if !batch.is_empty() {
                    active_pins.push(batch);
                }
            } else if op < 97 {
                if !active_pins.is_empty() {
                    let idx = (next_u64() as usize) % active_pins.len();
                    let batch = active_pins.swap_remove(idx);
                    cache.unpin(&batch);
                    for &r in &batch {
                        if let Some(meta) = oracle.get_mut(&r) {
                            meta.1 = meta.1.saturating_sub(1);
                        }
                    }
                }
            } else {
                let dropped = cache.clear_unpinned();
                let before = oracle.len();
                oracle.retain(|_, meta| meta.1 > 0);
                assert_eq!(dropped, before - oracle.len(), "step {step} clear_unpinned");
            }

            let oracle_pinned_count = oracle.values().filter(|&&(_, p)| p > 0).count();
            assert_eq!(
                cache.pinned_rows(),
                oracle_pinned_count,
                "step {step} pinned_rows"
            );
            assert_eq!(cache.rows.len(), oracle.len(), "step {step} len");
            for (&r, &(stamp, pins)) in &oracle {
                let entry = cache
                    .rows
                    .get(&r)
                    .unwrap_or_else(|| panic!("step {step} missing row {r}"));
                assert_eq!(entry.stamp, stamp, "step {step} row {r} stamp");
                assert_eq!(entry.pins, pins, "step {step} row {r} pins");
            }
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn direct_gather_dsv41_nt_bench() {
        const W: usize = 256;
        const S: usize = 8;
        const TABLE_ROWS: usize = 1 << 20; // 256 MiB weight table (exceeds L3)
        const THREADS: usize = 8; // 4 ranks x 2 Engram layers

        let mut w_plane = vec![0u8; TABLE_ROWS * W];
        for (i, chunk) in w_plane.chunks_exact_mut(4096).enumerate() {
            chunk[0] = (i & 0xff) as u8;
            chunk[255] = ((i.wrapping_mul(17)) & 0xff) as u8;
        }
        let s_plane = vec![0x5Au8; TABLE_ROWS * S];

        for &(n_rows, hot_pct, iters) in &[
            (2_272usize, 0usize, 120usize),
            (4_928, 0, 80),
            (8_768, 0, 50),
            (13_856, 0, 35),
            (2_272, 35, 120),
            (4_928, 35, 80),
            (8_768, 35, 50),
        ] {
            let mut per_thread_ids = Vec::with_capacity(THREADS);
            for t in 0..THREADS {
                let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((t as u64 + 1) << 32);
                let mut ids = Vec::with_capacity(n_rows);
                for _ in 0..n_rows {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    let row = if ((z as usize) % 100) < hot_pct {
                        (z >> 16) as usize & 0x3FFF
                    } else {
                        (z >> 16) as usize & (TABLE_ROWS - 1)
                    };
                    ids.push(row as i64);
                }
                per_thread_ids.push(ids);
            }

            let barrier = std::sync::Barrier::new(THREADS);
            let t0 = std::time::Instant::now();
            std::thread::scope(|scope| {
                for ids in &per_thread_ids {
                    let b = &barrier;
                    let wp = &w_plane;
                    let sp = &s_plane;
                    scope.spawn(move || {
                        let mut w_raw = vec![0u8; n_rows * W + 64];
                        let off = (64 - (w_raw.as_ptr() as usize % 64)) % 64;
                        let w_out = &mut w_raw[off..off + n_rows * W];
                        let mut s_out = vec![0u8; n_rows * S];
                        // Warmup.
                        let (done, res) = gather_direct_slices(
                            ids,
                            wp,
                            sp,
                            w_out,
                            &mut s_out,
                            W,
                            S,
                            TABLE_ROWS as u64,
                            1,
                            4096,
                            &|| false,
                        );
                        assert!(res.is_ok());
                        assert_eq!(done, n_rows as u64);
                        b.wait();
                        for _ in 0..iters {
                            let (done, res) = gather_direct_slices(
                                ids,
                                wp,
                                sp,
                                w_out,
                                &mut s_out,
                                W,
                                S,
                                TABLE_ROWS as u64,
                                1,
                                4096,
                                &|| false,
                            );
                            assert!(res.is_ok());
                            std::hint::black_box(done);
                        }
                        std::hint::black_box(w_out[0]);
                    });
                }
            });
            let elapsed_ns = t0.elapsed().as_nanos() as f64;
            let ns_per_row_per_worker = elapsed_ns / ((iters * n_rows) as f64);
            println!(
                "DIRECT_GATHER_DSV41_NT_BENCH rows={n_rows:5} hot_pct={hot_pct:2} workers={THREADS} ns_per_row={ns_per_row_per_worker:.2}"
            );
        }
    }
}
