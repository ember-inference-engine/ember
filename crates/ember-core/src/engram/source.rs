//! Row sources: the two Engram planes behind one table, from RAM or disk.
//!
//! A source owns exactly one table's weights and scales planes and stages
//! rows **compactly** — `[request index][row bytes]`, in request order with
//! duplicates preserved — while the I/O underneath is deduplicated and
//! coalesced:
//!
//! * duplicate row ids in one request are read once (scatter-written to each
//!   position they occupy;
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
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
#[rustfmt::skip]
mod backing;

use backing::{Backing, HugePlane};
pub use backing::{FileExtent, MappedWeights};

/// Rows held per table.
///
/// One prompt token hashes to 24 rows (three orders × eight heads) per
/// table, so a 4,096-token prefill asks for about 98,304 distinct rows and a
/// 131,072-token prompt for about 3.1 M. The cache is the cross-lane working
/// set: deployment requests share almost every n-gram row even when their first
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
/// A 512-token window is 12,288 compact rows per table and already spends
/// more time waiting on random-row memory latency than a thread scope costs;
/// a decode round's 24–768 rows stays on the sequential path.
const PARALLEL_MIN_ROWS: usize = 8_192;

/// Metadata for one cached row stored inside [`RowCache`]'s contiguous byte slabs.
#[derive(Debug, Clone, Copy)]
struct CachedMeta {
    /// Dense slot index in `weight_slab` and `scale_slab`.
    slot: u32,
    /// Logical clock value of the last hit or insert. Eviction takes the
    /// smallest unpinned stamp, so a prompt's working set that is still being
    /// used survives a later lane's read-ahead.
    stamp: u64,
    /// How many in-flight gathers still need this row. A pinned row is never
    /// evicted; dropping the last [`RowPins`] makes it evictable again.
    pins: u32,
}

/// Bounded row cache with O(1) lookup, recency stamps, pinning, and flat
/// slab storage (two contiguous byte slabs instead of two heap `Vec`s per row).
///
/// The old `VecDeque` scan was linear in the cache size, which made a large
/// bound counterproductive. Recency is a monotonic stamp in each entry plus
/// a min-heap of `(stamp, row)` for eviction; lazy deletion discards stamps
/// that were superseded by a hit. A pinned row (a submitted gather's
/// prefetched block) is skipped by eviction until the gather is consumed.
#[derive(Debug)]
struct RowCache {
    rows: std::collections::HashMap<u64, CachedMeta>,
    weight_slab: Vec<u8>,
    scale_slab: Vec<u8>,
    weight_row: usize,
    scale_row: usize,
    free_slots: Vec<u32>,
    evict: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u64)>>,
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
            rows: std::collections::HashMap::new(),
            weight_slab: Vec::new(),
            scale_slab: Vec::new(),
            weight_row: 0,
            scale_row: 0,
            free_slots: Vec::new(),
            evict: std::collections::BinaryHeap::new(),
            clock: 0,
            limit: limit.max(1),
            pinned_count: 0,
        }
    }

    /// The row's `(weights, scales)` slices, with its recency stamped now. A
    /// hit is what keeps a working set alive; inserting is not by itself a "use".
    fn get(&mut self, row: u64) -> Option<(&[u8], &[u8])> {
        self.clock += 1;
        let clock = self.clock;
        let (slot, unpinned) = {
            let entry = self.rows.get_mut(&row)?;
            entry.stamp = clock;
            (entry.slot as usize, entry.pins == 0)
        };
        // Only unpinned rows belong in the eviction heap; a pinned row re-enters
        // at its latest `entry.stamp` when its final pin is released.
        if unpinned {
            self.evict.push(std::cmp::Reverse((clock, row)));
            self.consolidate();
        }
        let w_start = slot * self.weight_row;
        let s_start = slot * self.scale_row;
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
            let slot = if self.weight_row > 0 {
                (self.weight_slab.len() / self.weight_row) as u32
            } else if self.scale_row > 0 {
                (self.scale_slab.len() / self.scale_row) as u32
            } else {
                self.rows.len() as u32
            };
            self.weight_slab.extend_from_slice(weights);
            self.scale_slab.extend_from_slice(scales);
            slot
        };
        self.clock += 1;
        let stamp = self.clock;
        self.evict.push(std::cmp::Reverse((stamp, row)));
        self.rows.insert(
            row,
            CachedMeta {
                slot,
                stamp,
                pins: 0,
            },
        );
        self.trim();
        self.consolidate();
    }

    /// Rebuild the eviction heap from the live entries when superseded
    /// stamps outnumber rows several times over. Without this a long-lived
    /// server that hits the same prompt every request grows the heap without
    /// bound even though the row set is stable.
    fn consolidate(&mut self) {
        let bound = self.rows.len().saturating_mul(4).max(4096);
        if self.evict.len() <= bound {
            return;
        }
        self.evict = self
            .rows
            .iter()
            .filter(|(_, entry)| entry.pins == 0)
            .map(|(&row, entry)| std::cmp::Reverse((entry.stamp, row)))
            .collect();
    }

    /// Number of rows pinned by in-flight gathers. Exposed for the prefetch
    /// trace; not used by eviction (which checks each entry).
    fn pinned_rows(&self) -> usize {
        self.pinned_count
    }

    /// Pin rows already present. Returns the rows that were pinned. A row
    /// that is not cached is a miss and is not pinned: the gather that asked
    /// for it will insert it before consuming.
    fn pin(&mut self, rows: &[u64]) -> Vec<u64> {
        let mut pinned = Vec::new();
        for &row in rows {
            if let Some(entry) = self.rows.get_mut(&row) {
                if entry.pins == 0 {
                    self.pinned_count += 1;
                    pinned.push(row);
                }
                entry.pins = entry.pins.saturating_add(1);
            }
        }
        pinned
    }

    fn unpin(&mut self, rows: &[u64]) {
        let mut pushed = false;
        for &row in rows {
            if let Some(entry) = self.rows.get_mut(&row) {
                if entry.pins > 0 {
                    entry.pins -= 1;
                    if entry.pins == 0 {
                        self.pinned_count -= 1;
                        self.evict.push(std::cmp::Reverse((entry.stamp, row)));
                        pushed = true;
                    }
                }
            }
        }
        if pushed {
            self.consolidate();
        }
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
            if self.rows.is_empty() {
                self.weight_slab.clear();
                self.weight_slab.shrink_to_fit();
                self.scale_slab.clear();
                self.scale_slab.shrink_to_fit();
                self.free_slots.clear();
                self.free_slots.shrink_to_fit();
                self.evict.clear();
            } else {
                // Only pinned rows remain; they re-enter `evict` on final unpin.
                self.evict.clear();
            }
        }
        dropped
    }

    /// Evict least-recently-used unpinned rows until the bound holds.
    fn trim(&mut self) {
        if self.rows.len() <= self.limit {
            return;
        }
        // Pinned rows are discarded from the heap instead of saved and
        // re-pushed on every insert (eliminating O(M * P log N) thrashing);
        // `unpin` re-inserts a row at its exact latest `entry.stamp` when its
        // final pin drops to zero.
        while self.rows.len() > self.limit {
            let Some(std::cmp::Reverse((stamp, row))) = self.evict.pop() else {
                break;
            };
            let Some(entry) = self.rows.get(&row) else {
                continue;
            };
            // A hit superseded this stamp; the newer stamp is in the heap.
            if entry.stamp != stamp {
                continue;
            }
            if entry.pins > 0 {
                continue;
            }
            if let Some(removed) = self.rows.remove(&row) {
                self.free_slots.push(removed.slot);
            }
        }
    }
}

/// A set of rows pinned in a [`RowSource`]'s cache. The rows cannot be
/// evicted until this guard is dropped, which is when the gather that
/// prefetched them has been consumed.
#[derive(Debug)]
pub struct RowPins {
    cache: std::sync::Arc<std::sync::Mutex<RowCache>>,
    rows: Vec<u64>,
}

impl Drop for RowPins {
    fn drop(&mut self) {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.unpin(&self.rows);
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

/// Whether the weight plane may be memory mapped. Mapping is the default: it
/// is the backing a boot-time residency pass ([`super::resident`]) can
/// populate and the one a request's rows come from without an `O_DIRECT` read
/// per scattered row.
///
/// `EMBER_ENGRAM_DIRECT=1` forces the direct-I/O path.
/// `EMBER_ENGRAM_RESIDENT=0`/`off`/`false` asks for a non-resident (direct)
/// weight plane too; any other explicit value also stays direct so an
/// unrecognized setting never silently changes the I/O mode.
fn mapped_weights_enabled() -> bool {
    if std::env::var("EMBER_ENGRAM_DIRECT").is_ok_and(|value| value == "1") {
        return false;
    }
    match std::env::var("EMBER_ENGRAM_RESIDENT") {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true"
        ),
        Err(_) => true,
    }
}

/// Whether `EMBER_ENGRAM_SCALES_HUGETLB` asks for the resident scales copy to
/// live in 2 MiB pages when available. Unset and `1`/`on`/`true`/`yes`
/// (trimmed, any case) request them. Other explicit values keep the heap.
fn scales_hugetlb_enabled() -> bool {
    match std::env::var("EMBER_ENGRAM_SCALES_HUGETLB") {
        Err(std::env::VarError::NotPresent) => true,
        Err(std::env::VarError::NotUnicode(_)) => false,
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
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
/// `memory.max − memory.current + active_file + inactive_file` over its
/// cgroup and every visible ancestor with a limit.
///
/// A container's limit is invisible in the host's `/proc/meminfo`: the
/// builder runs four ranks in a 384 GiB cgroup on a host whose
/// `MemAvailable` is larger. Locked pages cannot be reclaimed, so the lock's
/// admission must see the smaller of the two; page cache is reclaimable and
/// counts as headroom. A hierarchy this cannot read is
/// [`CgroupHeadroom::Unknown`], never "no limit".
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
/// other files are missing or unparsable. An over-limit level keeps only the
/// page cache it can still reclaim past the overrun.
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
    let file: u64 = stat
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(' ')?;
            matches!(key, "active_file" | "inactive_file")
                .then(|| value.trim().parse::<u64>().ok())
                .flatten()
        })
        .sum();
    CgroupHeadroom::Limited(max.saturating_add(file).saturating_sub(current).min(max))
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

/// The weight-plane backing payload-2 uses: a read-only mapping unless the
/// environment asks for direct reads ([`mapped_weights_enabled`]), otherwise
/// the unchanged [`DirectReader`] path. A mapping failure is not an error: the
/// plane falls back to direct reads rather than refusing the boot. A
/// memory-short host does not reach that fallback — it maps fine, and the warm
/// pass's admission is what refuses.
///
/// [`DirectReader`]: crate::direct_io::DirectReader
/// Single-flight cache key for resident scales: file identity, extent, and
/// whether 2 MiB hugetlb backing was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ScalePlaneKey {
    extent: FileExtent,
    hugetlb: bool,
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
    weights: SingleFlightMap<FileExtent, MappedWeights>,
    scales: SingleFlightMap<ScalePlaneKey, SharedScales>,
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
    open_weight_plane_shared(weights, None)
}

fn open_weight_plane_shared(
    weights: &crate::payload2::EngramPlaneSpan,
    shared: Option<&SharedEngramPlanes>,
) -> Result<Backing> {
    if mapped_weights_enabled() && weights.bytes > 0 {
        if let Some(cache) = shared {
            if let Ok(extent) = file_extent_for_path(&weights.file, weights.offset, weights.bytes) {
                if let Ok((mw, _)) = cache.weights.get_or_try_init(extent, || {
                    let file = File::open(&weights.file).map_err(|error| {
                        Error::Container(format!(
                            "engram weight plane open {} failed: {error}",
                            weights.file.display()
                        ))
                    })?;
                    match Backing::map_plane(&file, weights.offset, weights.bytes)? {
                        Backing::Mapped { map, base, len } => Ok(MappedWeights { map, base, len }),
                        _ => Err(Error::Container(
                            "engram weight plane mapping produced a non-mapped backing".to_string(),
                        )),
                    }
                }) {
                    return Ok(Backing::Mapped {
                        map: mw.map,
                        base: mw.base,
                        len: mw.len,
                    });
                }
            }
        } else if let Ok(file) = File::open(&weights.file) {
            // The descriptor is dropped after mapping is fine: the mapping
            // keeps the pages valid on POSIX.
            if let Ok(mapped) = Backing::map_plane(&file, weights.offset, weights.bytes) {
                return Ok(mapped);
            }
        }
    }
    Ok(Backing::Direct {
        reader: crate::direct_io::DirectReader::open(&weights.file)?,
        base: weights.offset,
        len: weights.bytes,
    })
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
    if scales_hugetlb_enabled() {
        if let Some(mut plane) = usize::try_from(len).ok().and_then(HugePlane::new) {
            backing.copy_into(0, plane.as_mut_slice(), "scales", layer)?;
            return Ok(SharedScales::Huge(Arc::new(plane)));
        }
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
    cache: std::sync::Arc<std::sync::Mutex<RowCache>>,
    /// The package's foreground/background coordinator, when this source was
    /// opened for a serving request. Staging holds a foreground guard so the
    /// deferred byte pass cannot read a competing plane.
    pacing: Option<std::sync::Arc<crate::payload2::VerifyPacing>>,
    pub stats: SourceStats,
    /// Bytes of this table's weight plane served from a read-only mapping (0
    /// when the plane is read positionally or is resident in RAM). A mapping
    /// is not a read, so `stats.bytes_read` stays zero at boot for it.
    pub mapped_weight_bytes: u64,
    /// Lazily spawned persistent helper threads for [`Self::stage_ids_parallel_into`]
    /// over populated slice-backed planes, avoiding per-chunk `fork_readers`
    /// and OS thread spawn/join overhead.
    gather_pool: Option<DirectGatherPool>,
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
            cache: std::sync::Arc::new(std::sync::Mutex::new(RowCache::default())),
            pacing: None,
            stats: Default::default(),
            mapped_weight_bytes: 0,
            gather_pool: None,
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
            cache: std::sync::Arc::new(std::sync::Mutex::new(RowCache::default())),
            pacing: None,
            stats: Default::default(),
            mapped_weight_bytes: 0,
            gather_pool: None,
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
            cache: std::sync::Arc::new(std::sync::Mutex::new(RowCache::default())),
            pacing: None,
            stats: Default::default(),
            gather_pool: None,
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
    /// which is what the boot-time warm ([`super::resident`]) fills — with the
    /// direct-I/O reader as the memory-short fallback and as the arm
    /// `EMBER_ENGRAM_DIRECT=1` selects. Scales stay direct so
    /// [`Self::make_scales_resident`] reads and accounts for them as before.
    /// The on-fault file stamp check runs before any handle is handed to a
    /// request.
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
        p2.require_authenticated()?;
        p2.check_engram_plane_stamps(table.layer, table.selected.rank)?;
        let weights = p2.engram_plane_span(table.layer, table.selected.rank, true)?;
        let scales = p2.engram_plane_span(table.layer, table.selected.rank, false)?;
        let (weight_row, scale_row) = table.row_geometry();
        let weights_backing = open_weight_plane_shared(&weights, shared)?;
        let mapped_weight_bytes = weights_backing.mapped_bytes();
        let mut stats = SourceStats::default();
        let (scales_backing, scales_already_resident) = if let Some(cache) = shared {
            let extent = file_extent_for_path(&scales.file, scales.offset, scales.bytes)?;
            let key = ScalePlaneKey {
                extent,
                hugetlb: scales_hugetlb_enabled(),
            };
            let (shared_scales, loaded_from_disk) = cache
                .scales
                .get_or_try_init(key, || load_scales_resident(&scales, table.layer))?;
            if loaded_from_disk {
                stats.reads += 1;
                stats.bytes_read += scales.bytes;
            }
            (shared_scales.into_backing(), true)
        } else {
            let scale_reader = crate::direct_io::DirectReader::open(&scales.file)?;
            (
                Backing::Direct {
                    reader: scale_reader,
                    base: scales.offset,
                    len: scales.bytes,
                },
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
            cache: std::sync::Arc::new(std::sync::Mutex::new(RowCache::default())),
            pacing: Some(p2.pacing()),
            stats,
            mapped_weight_bytes,
            gather_pool: None,
        };
        source.check_planes()?;
        Ok((source, scales_already_resident))
    }

    /// Declared byte length of the scales plane backing this source.
    #[must_use]
    pub(super) fn scales_len(&self) -> u64 {
        self.scales.len()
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
            gather_pool: None,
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

    /// Bytes of the resident scales plane in 2 MiB hugetlb pages: the plane
    /// length when `EMBER_ENGRAM_SCALES_HUGETLB` took effect, 0 for the heap
    /// copy (switch off, or the pool was short).
    #[must_use]
    pub fn scales_huge_bytes(&self) -> u64 {
        match &self.scales {
            Backing::Huge(bytes) => bytes.len() as u64,
            _ => 0,
        }
    }

    /// Read the whole scales plane into RAM once. Later scale fetches never
    /// touch the file.
    ///
    /// `EMBER_ENGRAM_SCALES_HUGETLB` puts that copy in 2 MiB hugetlb pages
    /// when the host pool can serve it, so the plane's 4 KiB leaf entries
    /// leave every row fetch. A short pool, a kernel without `MAP_HUGETLB` or
    /// a refused `mmap` falls back to the heap copy the switch-off boot
    /// takes; the boot never fails for lack of huge pages.
    pub fn make_scales_resident(&mut self) -> Result<()> {
        if matches!(self.scales, Backing::Ram(_) | Backing::Huge(_)) {
            return Ok(());
        }
        let len = self.scales.len();
        let disk = self.scales.is_disk();
        if scales_hugetlb_enabled() {
            if let Some(mut plane) = usize::try_from(len).ok().and_then(HugePlane::new) {
                // Copy straight into the huge pages: one pass, no transient
                // heap copy of the whole plane.
                self.scales
                    .copy_into(0, plane.as_mut_slice(), "scales", self.layer)?;
                if disk {
                    self.stats.reads += 1;
                    self.stats.bytes_read += len;
                }
                self.scales = Backing::Huge(std::sync::Arc::new(plane));
                return Ok(());
            }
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
        if self.weights.mapped_populated() {
            let mut weights = vec![0u8; ids.len() * weight_row];
            let mut scales = vec![0u8; ids.len() * scale_row];
            self.stage_ids_direct(ids, &mut weights, &mut scales, stop)?;
            return Ok((weights, scales));
        }
        let mapped: Vec<u64> = ids
            .iter()
            .map(|&id| if id < 0 { 0 } else { id as u64 })
            .collect();
        let (mut weights, mut scales) = self.stage_until(&mapped, stop)?;
        for (position, &id) in ids.iter().enumerate() {
            if id >= 0 {
                continue;
            }
            weights[position * weight_row..(position + 1) * weight_row].fill(0);
            scales[position * scale_row..(position + 1) * scale_row].fill(0);
        }
        Ok((weights, scales))
    }

    /// Stage compact rows straight into caller-owned output slices.
    ///
    /// The mailbox uses this to fill a staging frame (or a lookahead buffer)
    /// in place: `stage_ids_until` would allocate both planes and then copy
    /// them again. The bytes, order and DEAD zero-fill are identical to
    /// [`Self::stage_ids_until`]; an unpopulated mapping keeps the cached
    /// path and copies its planes into `weights`/`scales` once.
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
        let track_faults = !(self.weights.mapped_locked() && self.scales.no_file_faults());
        let faults_before = if track_faults {
            thread_major_faults()
        } else {
            0
        };
        let staged = if self.weights.mapped_populated() {
            self.stage_ids_direct(ids, weights, scales, stop)
        } else {
            self.stage_ids_until(ids, stop)
                .map(|(staged_weights, staged_scales)| {
                    weights.copy_from_slice(&staged_weights);
                    scales.copy_from_slice(&staged_scales);
                })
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
    /// least [`PARALLEL_MIN_ROWS`] rows: a decode round's 24–768 rows cost less
    /// than parallel dispatch, and an unpopulated mapping's reads are I/O the
    /// shared row cache and its pinning already order.
    ///
    /// When both planes expose read-only slices (the production mapped-weights
    /// and resident-scales shape), dispatches across a persistent helper pool
    /// owned by this source with the caller executing slice 0 — eliminating
    /// per-chunk `fork_readers` and OS thread spawn/join overhead.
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
        if workers <= 1
            || ids.len() < PARALLEL_MIN_ROWS
            || !self.weights.mapped_populated()
            || weights.len() != ids.len() * weight_row
            || scales.len() != ids.len() * scale_row
        {
            return self.stage_ids_into(ids, weights, scales, stop);
        }
        let workers = workers.min(ids.len());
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
                let chunk_rows = Self::chunk_rows(self.weight_row, self.scale_row) as usize;
                let pool = self
                    .gather_pool
                    .get_or_insert_with(|| DirectGatherPool::new(workers - 1));
                pool.ensure_helpers(workers - 1);
                let (completed, major_faults, outcome) = pool.execute(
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

    fn stage_with(
        &mut self,
        rows: &[u64],
        pool: Option<&RowReadPool>,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        // A request staging rows is foreground I/O: the deferred byte pass
        // pauses until this guard drops.
        let pacing = self.pacing.clone();
        let _foreground = pacing.as_ref().map(|pacing| pacing.enter());
        if rows.iter().any(|&row| row >= self.rows) {
            let bad = rows
                .iter()
                .find(|&&row| row >= self.rows)
                .copied()
                .unwrap_or(0);
            return Err(Error::Container(format!(
                "engram table {} row {bad} is outside its {} staged row(s)",
                self.layer, self.rows
            )));
        }
        let mut weights = vec![0u8; rows.len() * self.weight_row as usize];
        let mut scales = vec![0u8; rows.len() * self.scale_row as usize];

        // A populated mapping serves a scattered row without a page fault, so
        // copy directly out of the mapped planes with software prefetching —
        // skipping the O(R log R) sort, run coalescing, and per-run heap
        // allocations (matching `stage_ids_direct`).
        let cache_rows = !self.weights.mapped_populated();
        if !cache_rows {
            // Release any rows cached before the resident pass finished.
            self.cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear_unpinned();
            let weight_row = self.weight_row as usize;
            let scale_row = self.scale_row as usize;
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
                    if !rows.is_empty() && stop() {
                        return Err(Self::stopped(self.layer));
                    }
                    const PREFETCH_LOOKAHEAD: usize = 16;
                    let chunk = Self::chunk_rows(self.weight_row, self.scale_row) as usize;
                    let mut next_stop = chunk;
                    let w_base = w_plane.as_ptr();
                    let s_base = s_plane.as_ptr();
                    for (position, &row_u64) in rows.iter().enumerate() {
                        if position == next_stop {
                            if stop() {
                                return Err(Self::stopped(self.layer));
                            }
                            next_stop = next_stop.saturating_add(chunk);
                        }
                        #[cfg(target_arch = "x86_64")]
                        if let Some(&pf_row_u64) = rows.get(position + PREFETCH_LOOKAHEAD) {
                            let pf_row = pf_row_u64 as usize;
                            let pf_w = pf_row * weight_row;
                            let pf_s = pf_row * scale_row;
                            // SAFETY: every row in `rows` was validated
                            // `< self.rows` above, and `self.rows * weight_row <= w_plane.len()`
                            // and `self.rows * scale_row <= s_plane.len()` were
                            // checked above; `_mm_prefetch` is a non-faulting
                            // hint over in-bounds cache lines of the read-only
                            // mapped planes.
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
                        let row = row_u64 as usize;
                        let src_w = row * weight_row;
                        let src_s = row * scale_row;
                        let dst_w = position * weight_row;
                        let dst_s = position * scale_row;
                        weights[dst_w..dst_w + weight_row]
                            .copy_from_slice(&w_plane[src_w..src_w + weight_row]);
                        scales[dst_s..dst_s + scale_row]
                            .copy_from_slice(&s_plane[src_s..src_s + scale_row]);
                    }
                    self.stats.row_reads += rows.len() as u64;
                    self.stats.bytes_read +=
                        (rows.len() as u64) * (self.weight_row + self.scale_row);
                    return Ok((weights, scales));
                }
            }
        }

        // Sort `(row, position)` pairs once into one flat buffer: deduplicates
        // positions contiguously with zero per-row heap `Vec` allocations AND
        // yields distinct misses already in sorted order for run coalescing.
        let mut wanted: Vec<(u64, usize)> = rows
            .iter()
            .enumerate()
            .map(|(position, &row)| (row, position))
            .collect();
        wanted.sort_unstable_by_key(|&(row, _)| row);

        let mut misses: Vec<u64> = Vec::new();
        if cache_rows {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut cursor = 0usize;
            while cursor < wanted.len() {
                let row = wanted[cursor].0;
                let mut end = cursor + 1;
                while end < wanted.len() && wanted[end].0 == row {
                    end += 1;
                }
                if let Some((cached_w, cached_s)) = cache.get(row) {
                    for &(_, position) in &wanted[cursor..end] {
                        self.scatter(&mut weights, position, cached_w, self.weight_row);
                        self.scatter(&mut scales, position, cached_s, self.scale_row);
                    }
                    self.stats.cache_hits += (end - cursor) as u64;
                } else {
                    misses.push(row);
                }
                cursor = end;
            }
        } else {
            let mut cursor = 0usize;
            while cursor < wanted.len() {
                let row = wanted[cursor].0;
                misses.push(row);
                cursor += 1;
                while cursor < wanted.len() && wanted[cursor].0 == row {
                    cursor += 1;
                }
            }
        }
        if !misses.is_empty() {
            // Distinct misses are already strictly sorted from `wanted`; merge
            // adjacent rows into one contiguous read per plane.
            let mut runs: Vec<(u64, u64)> = Vec::new();
            let mut run_start = 0usize;
            for index in 1..=misses.len() {
                let adjacent = index < misses.len() && misses[index] == misses[index - 1] + 1;
                if !adjacent {
                    runs.push((misses[run_start], (index - run_start) as u64));
                    run_start = index;
                }
            }
            if let Some(pool) = pool {
                if runs.len() >= 2 {
                    if stop() {
                        return Err(Self::stopped(self.layer));
                    }
                    for read in pool.read_runs(&runs)? {
                        self.stats.reads += read.reads;
                        self.stats.row_reads += read.count;
                        self.stats.bytes_read += read.bytes;
                        self.scatter_run(
                            (read.first, read.count),
                            &read.weights,
                            &read.scales,
                            &wanted,
                            &mut weights,
                            &mut scales,
                        );
                    }
                    return Ok((weights, scales));
                }
            }
            for (first, count) in runs {
                self.read_run_until(first, count, &wanted, &mut weights, &mut scales, stop)?;
            }
        }
        Ok((weights, scales))
    }

    /// The typed refusal a stopped gather returns.
    ///
    /// `Container` keeps the source's error shape: the stop closure is the
    /// caller's own flag, so it already knows why the gather ended; this text
    /// exists for the log line a failed gather prints.
    fn stopped(layer: u32) -> Error {
        Error::Container(format!(
            "engram table {layer} row gather stopped before it read every row"
        ))
    }

    /// The rows one chunk of a run may cover, from the wider of the two planes.
    ///
    /// Exposed for the chunk-bound test: a run longer than this many rows is
    /// read in several `read_run` calls with a `stop` consult between them.
    fn chunk_rows(weight_row: u64, scale_row: u64) -> u64 {
        let row = weight_row.max(scale_row).max(1);
        (STAGE_CHUNK_BYTES / row).max(1)
    }

    /// [`Self::read_run`], in [`STAGE_CHUNK_BYTES`] chunks, consulting `stop`
    /// before each.
    ///
    /// A stopped gather stages nothing: the caller drops the partially filled
    /// planes rather than copying them to a staging frame.
    fn read_run_until(
        &mut self,
        first: u64,
        count: u64,
        wanted: &[(u64, usize)],
        weights: &mut [u8],
        scales: &mut [u8],
        stop: &dyn Fn() -> bool,
    ) -> Result<()> {
        let chunk = Self::chunk_rows(self.weight_row, self.scale_row);
        let mut done = 0u64;
        while done < count {
            if stop() {
                return Err(Self::stopped(self.layer));
            }
            let take = chunk.min(count - done);
            self.read_run(first + done, take, wanted, weights, scales)?;
            done += take;
        }
        Ok(())
    }

    /// Read one coalesced run from both planes without touching the cache.
    /// A pool worker owns a fork of this source and calls this directly.
    fn read_run_bytes(&mut self, first: u64, count: u64) -> Result<(Vec<u8>, Vec<u8>, u64, u64)> {
        let weight_bytes = self.weights.read(
            first * self.weight_row,
            count * self.weight_row,
            "weights",
            self.layer,
        )?;
        let scale_bytes = self.scales.read(
            first * self.scale_row,
            count * self.scale_row,
            "scales",
            self.layer,
        )?;
        let reads = self.weights.is_disk() as u64 + self.scales.is_disk() as u64;
        let bytes = weight_bytes.len() as u64 + scale_bytes.len() as u64;
        Ok((weight_bytes, scale_bytes, reads, bytes))
    }

    fn read_run(
        &mut self,
        first: u64,
        count: u64,
        wanted: &[(u64, usize)],
        weights: &mut [u8],
        scales: &mut [u8],
    ) -> Result<()> {
        let (weight_bytes, scale_bytes, reads, bytes) = self.read_run_bytes(first, count)?;
        self.stats.reads += reads;
        self.stats.row_reads += count;
        self.stats.bytes_read += bytes;
        self.scatter_run(
            (first, count),
            &weight_bytes,
            &scale_bytes,
            wanted,
            weights,
            scales,
        );
        Ok(())
    }

    /// Insert every row of a run into the shared cache and scatter its bytes
    /// to each requested position. A run from a populated mapping is not
    /// inserted: the mapping needs no second copy.
    fn scatter_run(
        &mut self,
        run: (u64, u64),
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        wanted: &[(u64, usize)],
        weights: &mut [u8],
        scales: &mut [u8],
    ) {
        let (first, count) = run;
        let mut cache = (!self.weights.mapped_populated()).then(|| {
            self.cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let mut cursor = wanted.partition_point(|&(row, _)| row < first);
        for offset in 0..count as usize {
            let row = first + offset as u64;
            let weight = &weight_bytes
                [offset * self.weight_row as usize..(offset + 1) * self.weight_row as usize];
            let scale = &scale_bytes
                [offset * self.scale_row as usize..(offset + 1) * self.scale_row as usize];
            while cursor < wanted.len() && wanted[cursor].0 < row {
                cursor += 1;
            }
            let start = cursor;
            while cursor < wanted.len() && wanted[cursor].0 == row {
                let position = wanted[cursor].1;
                self.scatter(weights, position, weight, self.weight_row);
                self.scatter(scales, position, scale, self.scale_row);
                cursor += 1;
            }
            debug_assert!(cursor > start, "every miss was wanted");
            if let Some(cache) = cache.as_mut() {
                cache.insert(row, weight, scale);
            }
        }
    }

    /// Pin rows already in the cache. A submitted gather calls this after its
    /// read so a later lane's read-ahead cannot evict the rows before the
    /// consuming launch copies them. Misses are not pinned; the caller stages
    /// them (and may pin again after that). A stage from a populated mapping
    /// inserts nothing, so a pin after such a stage is empty.
    pub fn pin_rows(&self, rows: &[u64]) -> RowPins {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pinned = cache.pin(rows);
        RowPins {
            cache: std::sync::Arc::clone(&self.cache),
            rows: pinned,
        }
    }

    /// Rows currently pinned in this source's cache (trace/assertions).
    #[must_use]
    pub fn pinned_rows(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pinned_rows()
    }

    fn scatter(&self, out: &mut [u8], position: usize, bytes: &[u8], row: u64) {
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

/// Prefetch one fixed-width weight row and its scale row into L1D/L2 on x86_64.
///
/// # Safety
/// `id` is validated `< rows` by the caller, with `rows * W <= w_plane.len()`
/// and `rows * S <= s_plane.len()`, so `w_base.add(row * W .. + W)` and
/// `s_base.add(row * S)` lie inside live read-only plane slices.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_row_live_fixed<const W: usize, const S: usize>(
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
            std::arch::x86_64::_mm_prefetch(
                w_base.add(pf_w + off).cast::<i8>(),
                std::arch::x86_64::_MM_HINT_T0,
            );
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
unsafe fn prefetch_row_fixed<const W: usize, const S: usize>(
    w_base: *const u8,
    s_base: *const u8,
    id: i64,
) {
    if id >= 0 {
        // SAFETY: `id >= 0` and caller validated `id < rows`.
        unsafe { prefetch_row_live_fixed::<W, S>(w_base, s_base, id as usize) };
    }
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
    // Branchless min/max scan over `ids`: refuses any out-of-range id before
    // writing a byte (preserving exact first-bad-id error reporting) and
    // simultaneously proves whether every row is live (`min_id >= 0`) so the
    // hot gather loop can omit per-row DEAD branches and bounds checks.
    let limit = rows as i64;
    let mut max_id = i64::MIN;
    let mut min_id = i64::MAX;
    for &id in ids {
        max_id = max_id.max(id);
        min_id = min_id.min(id);
    }
    if max_id >= limit {
        let bad = ids
            .iter()
            .copied()
            .find(|&id| id >= limit)
            .unwrap_or(max_id);
        return (
            0,
            Err(Error::Container(format!(
                "engram table {layer} row {bad} is outside its {rows} staged row(s)"
            ))),
        );
    }
    let all_live = min_id >= 0;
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
    let use_nt_stores = W.is_multiple_of(64)
        && ids.len().saturating_mul(W) >= (4 << 20)
        && (w_dst.as_ptr() as usize).is_multiple_of(16);

    for ((id_chunk, w_chunk), s_chunk) in ids
        .chunks(chunk_rows)
        .zip(w_dst.chunks_mut(chunk_rows))
        .zip(s_dst.chunks_mut(chunk_rows))
    {
        if stop() {
            #[cfg(target_arch = "x86_64")]
            if use_nt_stores {
                // SAFETY: SSE2 `_mm_sfence` is baseline on x86_64 and orders
                // any prior streaming stores before returning.
                unsafe { std::arch::x86_64::_mm_sfence() };
            }
            return (completed, Err(RowSource::stopped(layer)));
        }
        let n = id_chunk.len();
        let head = n.saturating_sub(PREFETCH_LOOKAHEAD);
        // Prime the first `min(n, PREFETCH_LOOKAHEAD)` random DRAM/TLB misses
        // in parallel before copying row 0; without this prologue, decode
        // batches with `n <= 16` (C=1 dense 6 rows, C=1 spec w=2 12 rows) had
        // `head == 0` and issued zero prefetches, and wider batches stalled
        // cold on their first 16 rows.
        #[cfg(target_arch = "x86_64")]
        if all_live {
            for &pf_id in &id_chunk[..n.min(PREFETCH_LOOKAHEAD)] {
                // SAFETY: `all_live` proved `0 <= pf_id < rows` and the entry
                // assert proved `rows <= w_src.len().min(s_src.len())`.
                unsafe { prefetch_row_live_fixed::<W, S>(w_base, s_base, pf_id as usize) };
            }
        } else {
            for &pf_id in &id_chunk[..n.min(PREFETCH_LOOKAHEAD)] {
                // SAFETY: every id in `ids` was validated `< rows` above and
                // both plane lengths cover `rows * W` and `rows * S`.
                unsafe { prefetch_row_fixed::<W, S>(w_base, s_base, pf_id) };
            }
        }
        #[cfg(target_arch = "x86_64")]
        if use_nt_stores {
            if all_live {
                for i in 0..head {
                    // SAFETY: `i < head <= n - PREFETCH_LOOKAHEAD`, `all_live`
                    // proved every id in `id_chunk` is in `0..rows`, and the
                    // entry assert proved `rows <= w_src.len().min(s_src.len())`
                    // and `n <= w_chunk.len().min(s_chunk.len())`. `dst_ptr` is
                    // 16-byte aligned (`use_nt_stores` checked base & `W % 64 == 0`).
                    unsafe {
                        let pf_row = *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD) as usize;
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
                    // and `use_nt_stores` proved 16-byte alignment of `dst_ptr`.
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
                // SAFETY: `i < head <= n - PREFETCH_LOOKAHEAD`, every id was
                // validated `< rows <= w_src.len().min(s_src.len())`, and
                // `use_nt_stores` proved 16-byte alignment of `dst_ptr`.
                unsafe {
                    prefetch_row_fixed::<W, S>(
                        w_base,
                        s_base,
                        *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD),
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
                // `use_nt_stores` proved 16-byte alignment of `dst_ptr`.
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
                // SAFETY: `i < head <= n - PREFETCH_LOOKAHEAD`, `all_live`
                // proved every id is in `0..rows`, and the entry assert proved
                // `rows <= w_src.len().min(s_src.len())` and
                // `n <= w_chunk.len().min(s_chunk.len())`.
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let pf_row = *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD) as usize;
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
            for i in 0..head {
                // SAFETY: `i < head <= n - PREFETCH_LOOKAHEAD`, every id was
                // validated `< rows <= w_src.len().min(s_src.len())`, and
                // `n <= w_chunk.len().min(s_chunk.len())`.
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    prefetch_row_fixed::<W, S>(
                        w_base,
                        s_base,
                        *id_chunk.get_unchecked(i + PREFETCH_LOOKAHEAD),
                    );
                    let id = *id_chunk.get_unchecked(i);
                    if id < 0 {
                        *w_chunk.get_unchecked_mut(i) = [0u8; W];
                        *s_chunk.get_unchecked_mut(i) = [0u8; S];
                    } else {
                        let row = id as usize;
                        *w_chunk.get_unchecked_mut(i) = *w_src.get_unchecked(row);
                        *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                    }
                }
            }
            for i in head..n {
                // SAFETY: `i < n <= w_chunk.len().min(s_chunk.len())` and every
                // non-negative `id < rows <= w_src.len().min(s_src.len())`.
                unsafe {
                    let id = *id_chunk.get_unchecked(i);
                    if id < 0 {
                        *w_chunk.get_unchecked_mut(i) = [0u8; W];
                        *s_chunk.get_unchecked_mut(i) = [0u8; S];
                    } else {
                        let row = id as usize;
                        *w_chunk.get_unchecked_mut(i) = *w_src.get_unchecked(row);
                        *s_chunk.get_unchecked_mut(i) = *s_src.get_unchecked(row);
                    }
                }
            }
        }
        completed += n as u64;
    }
    #[cfg(target_arch = "x86_64")]
    if use_nt_stores {
        // SAFETY: SSE2 `_mm_sfence` is baseline on x86_64 and makes all
        // preceding non-temporal `_mm_stream_si128` writes globally visible
        // before returning to the caller (and before any GPU/DMA release flag).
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
/// duration of one [`DirectGatherPool::execute`] call.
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

// SAFETY: `GatherBatch` is stored inside `GatherPoolShared` strictly while
// `BatchFinishGuard` is alive on the calling stack of `DirectGatherPool::execute`.
// `BatchFinishGuard::drop` unconditionally waits until every helper thread has
// decremented `remaining` to 0 and exited `run_gather_slice` before returning
// or unwinding. All source slices (`ids`, `w_src`, `s_src`) are read-only,
// `stop_ptr` points to a `Sync` closure, and each worker `0..workers` writes
// strictly to its own disjoint `[start..end)` subslice of `w_dst`/`s_dst`.
unsafe impl Send for GatherBatch {}
// SAFETY: same disjointness and `BatchFinishGuard` lifetime invariant as `Send`.
unsafe impl Sync for GatherBatch {}

struct GatherDispatch {
    generation: u64,
    active_helpers: usize,
    shutdown: bool,
    batch: Option<GatherBatch>,
}

struct GatherPoolShared {
    dispatch: Mutex<GatherDispatch>,
    wake: Condvar,
    remaining: AtomicUsize,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    completed: AtomicU64,
    major_faults: AtomicU64,
    panicked: AtomicBool,
    error: Mutex<Option<(usize, Error)>>,
}

struct BatchFinishGuard<'a> {
    shared: &'a GatherPoolShared,
}

impl Drop for BatchFinishGuard<'_> {
    fn drop(&mut self) {
        for _ in 0..64 {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                break;
            }
            std::hint::spin_loop();
        }
        if self.shared.remaining.load(Ordering::Acquire) != 0 {
            let mut guard = self
                .shared
                .done_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while self.shared.remaining.load(Ordering::Acquire) != 0 {
                guard = self
                    .shared
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        let mut disp = self
            .shared
            .dispatch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        disp.batch = None;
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
    // live until this helper returns and decrements `remaining`. `start..end` is
    // strictly inside `0..batch.ids_len` and pairwise disjoint across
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

fn gather_helper_loop(helper_id: usize, initial_gen: u64, shared: Arc<GatherPoolShared>) {
    let mut seen_gen = initial_gen;
    loop {
        let batch = {
            let mut disp = shared
                .dispatch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if disp.shutdown {
                    return;
                }
                if disp.generation != seen_gen {
                    seen_gen = disp.generation;
                    if helper_id < disp.active_helpers {
                        if let Some(batch) = disp.batch {
                            break batch;
                        }
                    }
                }
                disp = shared
                    .wake
                    .wait(disp)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        let worker_index = helper_id + 1;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_gather_slice(&batch, worker_index)
        }));
        match result {
            Ok((completed, faults, outcome)) => {
                shared.completed.fetch_add(completed, Ordering::Relaxed);
                if faults != 0 {
                    shared.major_faults.fetch_add(faults, Ordering::Relaxed);
                }
                if let Err(err) = outcome {
                    let mut slot = shared
                        .error
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if slot
                        .as_ref()
                        .is_none_or(|(prev_idx, _)| worker_index < *prev_idx)
                    {
                        *slot = Some((worker_index, err));
                    }
                }
            }
            Err(_) => {
                shared.panicked.store(true, Ordering::Release);
            }
        }
        if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _done = shared
                .done_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            shared.done_cv.notify_one();
        }
    }
}

struct DirectGatherPool {
    shared: Arc<GatherPoolShared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for DirectGatherPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectGatherPool")
            .field("helpers", &self.threads.len())
            .finish()
    }
}

impl DirectGatherPool {
    fn new(helpers: usize) -> Self {
        let shared = Arc::new(GatherPoolShared {
            dispatch: Mutex::new(GatherDispatch {
                generation: 0,
                active_helpers: 0,
                shutdown: false,
                batch: None,
            }),
            wake: Condvar::new(),
            remaining: AtomicUsize::new(0),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            completed: AtomicU64::new(0),
            major_faults: AtomicU64::new(0),
            panicked: AtomicBool::new(false),
            error: Mutex::new(None),
        });
        let mut pool = Self {
            shared,
            threads: Vec::with_capacity(helpers),
        };
        pool.ensure_helpers(helpers);
        pool
    }

    fn ensure_helpers(&mut self, needed: usize) {
        if self.threads.len() >= needed {
            return;
        }
        let initial_gen = self
            .shared
            .dispatch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .generation;
        while self.threads.len() < needed {
            let helper_id = self.threads.len();
            let shared = Arc::clone(&self.shared);
            let handle = std::thread::Builder::new()
                .name(format!("engram-gather-{helper_id}"))
                .spawn(move || gather_helper_loop(helper_id, initial_gen, shared))
                .expect("spawning persistent Engram gather helper");
            self.threads.push(handle);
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
        let active_helpers = workers.saturating_sub(1).min(self.threads.len());
        let total_workers = active_helpers + 1;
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
        self.shared.completed.store(0, Ordering::Relaxed);
        self.shared.major_faults.store(0, Ordering::Relaxed);
        self.shared.panicked.store(false, Ordering::Relaxed);
        *self
            .shared
            .error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.shared
            .remaining
            .store(active_helpers, Ordering::Release);
        {
            let mut disp = self
                .shared
                .dispatch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            disp.batch = Some(batch);
            disp.active_helpers = active_helpers;
            disp.generation = disp.generation.wrapping_add(1);
            if self.threads.len() == 1 {
                self.shared.wake.notify_one();
            } else if active_helpers > 0 {
                self.shared.wake.notify_all();
            }
        }
        let guard = BatchFinishGuard {
            shared: &self.shared,
        };
        let (local_completed, local_faults, local_outcome) = run_gather_slice(&batch, 0);
        drop(guard);
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("Engram gather worker panicked");
        }
        let total_completed = local_completed + self.shared.completed.load(Ordering::Acquire);
        let total_faults = local_faults + self.shared.major_faults.load(Ordering::Acquire);
        let helper_err = self
            .shared
            .error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .map(|(_, e)| e);
        let outcome = match (local_outcome, helper_err) {
            (Err(e), _) => Err(e),
            (Ok(()), Some(e)) => Err(e),
            (Ok(()), None) => Ok(()),
        };
        (total_completed, total_faults, outcome)
    }
}

impl Drop for DirectGatherPool {
    fn drop(&mut self) {
        {
            let mut disp = self
                .shared
                .dispatch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            disp.shutdown = true;
            disp.batch = None;
            self.shared.wake.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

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
                "ember-engram-parity-{}-{layer}.bin",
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
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(rows as usize) * S)
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();

        // 1. All-live decode-sized batch (exercises unchecked `all_live` path).
        let live_ids: Vec<i64> = (0..768)
            .map(|i| ((i * 37) % rows as usize) as i64)
            .collect();
        let mut w_fixed = vec![0xAAu8; live_ids.len() * W];
        let mut s_fixed = vec![0xBBu8; live_ids.len() * S];
        let mut w_ref = vec![0xCCu8; live_ids.len() * W];
        let mut s_ref = vec![0xDDu8; live_ids.len() * S];
        let (done_f, res_f) = gather_direct_fixed::<W, S>(
            &live_ids,
            &w_plane,
            &s_plane,
            &mut w_fixed,
            &mut s_fixed,
            rows,
            1,
            4096,
            &|| false,
        );
        let (done_r, res_r) = gather_direct_generic(
            &live_ids,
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
        assert!(res_f.is_ok() && res_r.is_ok());
        assert_eq!(done_f, done_r);
        assert_eq!(w_fixed, w_ref);
        assert_eq!(s_fixed, s_ref);

        // 2. Mixed DEAD (`-1`) batch matches generic byte-for-byte.
        let mut mixed_ids = live_ids.clone();
        mixed_ids[0] = -1;
        mixed_ids[17] = -5;
        mixed_ids[767] = -1;
        let (done_m, res_m) = gather_direct_fixed::<W, S>(
            &mixed_ids,
            &w_plane,
            &s_plane,
            &mut w_fixed,
            &mut s_fixed,
            rows,
            1,
            4096,
            &|| false,
        );
        let (done_mr, res_mr) = gather_direct_generic(
            &mixed_ids,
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
        assert!(res_m.is_ok() && res_mr.is_ok());
        assert_eq!(done_m, done_mr);
        assert_eq!(w_fixed, w_ref);
        assert_eq!(s_fixed, s_ref);

        // 3. Out-of-bounds id fails before writing a single byte and names the first bad id.
        let mut bad_ids = live_ids;
        bad_ids[10] = 600;
        bad_ids[20] = 900;
        w_fixed.fill(0x5A);
        s_fixed.fill(0xA5);
        let (done_b, err_b) = gather_direct_fixed::<W, S>(
            &bad_ids,
            &w_plane,
            &s_plane,
            &mut w_fixed,
            &mut s_fixed,
            rows,
            1,
            4096,
            &|| false,
        );
        assert_eq!(done_b, 0);
        let msg = format!("{}", err_b.unwrap_err());
        assert!(msg.contains("row 600"), "expected first bad row 600: {msg}");
        assert!(w_fixed.iter().all(|&b| b == 0x5A));
        assert!(s_fixed.iter().all(|&b| b == 0xA5));
    }
}
