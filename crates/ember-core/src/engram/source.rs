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
use std::sync::atomic::{AtomicBool, Ordering};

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

/// One cached row: both planes' bytes for that row.
#[derive(Debug, Clone)]
struct CachedRow {
    weights: Vec<u8>,
    scales: Vec<u8>,
    /// Logical clock value of the last hit or insert. Eviction takes the
    /// smallest unpinned stamp, so a prompt's working set that is still being
    /// used survives a later lane's read-ahead.
    stamp: u64,
    /// How many in-flight gathers still need this row. A pinned row is never
    /// evicted; dropping the last [`RowPins`] makes it evictable again.
    pins: u32,
}

/// Bounded row cache with O(1) lookup, recency stamps and pinning.
///
/// The old `VecDeque` scan was linear in the cache size, which made a large
/// bound counterproductive. Recency is a monotonic stamp in each entry plus
/// a min-heap of `(stamp, row)` for eviction; lazy deletion discards stamps
/// that were superseded by a hit. A pinned row (a submitted gather's
/// prefetched block) is skipped by eviction until the gather is consumed.
#[derive(Debug)]
struct RowCache {
    rows: std::collections::HashMap<u64, CachedRow>,
    evict: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u64)>>,
    clock: u64,
    limit: usize,
}

impl Default for RowCache {
    fn default() -> Self {
        Self::new(configured_cache_rows())
    }
}

/// `EMBER_ENGRAM_CACHE_ROWS` overrides [`CACHE_ROWS`] for a measured boot;
/// unset (or unparseable/zero) keeps the constant.
fn configured_cache_rows() -> usize {
    std::env::var("EMBER_ENGRAM_CACHE_ROWS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&rows| rows > 0)
        .unwrap_or(CACHE_ROWS)
}

impl RowCache {
    fn new(limit: usize) -> Self {
        Self {
            rows: std::collections::HashMap::new(),
            evict: std::collections::BinaryHeap::new(),
            clock: 0,
            limit: limit.max(1),
        }
    }

    /// The row, with its recency stamped now. A hit is what keeps a working
    /// set alive; inserting is not by itself a "use".
    fn get(&mut self, row: u64) -> Option<&CachedRow> {
        self.clock += 1;
        let clock = self.clock;
        {
            let entry = self.rows.get_mut(&row)?;
            entry.stamp = clock;
        }
        // The superseded stamp stays in the heap; `evict_one` skips it.
        self.evict.push(std::cmp::Reverse((clock, row)));
        self.consolidate();
        self.rows.get(&row)
    }

    fn insert(&mut self, row: u64, weights: Vec<u8>, scales: Vec<u8>) {
        if self.rows.contains_key(&row) {
            return;
        }
        self.clock += 1;
        let stamp = self.clock;
        self.evict.push(std::cmp::Reverse((stamp, row)));
        self.rows.insert(
            row,
            CachedRow {
                weights,
                scales,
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
            .map(|(&row, entry)| std::cmp::Reverse((entry.stamp, row)))
            .collect();
    }

    /// Number of rows pinned by in-flight gathers. Exposed for the prefetch
    /// trace; not used by eviction (which checks each entry).
    fn pinned_rows(&self) -> usize {
        self.rows.values().filter(|row| row.pins > 0).count()
    }

    /// Pin rows already present. Returns the rows that were pinned. A row
    /// that is not cached is a miss and is not pinned: the gather that asked
    /// for it will insert it before consuming.
    fn pin(&mut self, rows: &[u64]) -> Vec<u64> {
        let mut pinned = Vec::new();
        for &row in rows {
            if let Some(entry) = self.rows.get_mut(&row) {
                if entry.pins == 0 {
                    pinned.push(row);
                }
                entry.pins = entry.pins.saturating_add(1);
            }
        }
        pinned
    }

    fn unpin(&mut self, rows: &[u64]) {
        for &row in rows {
            if let Some(entry) = self.rows.get_mut(&row) {
                entry.pins = entry.pins.saturating_sub(1);
            }
        }
    }

    /// Drop every unpinned row, returning how many were dropped.
    ///
    /// Called from the populated-mapping path, where the cache is unreachable:
    /// a request that ran mid-pass may have filled it, and no later stage can
    /// hit it. Pinned rows belong to gathers still in flight and stay.
    fn clear_unpinned(&mut self) -> usize {
        let before = self.rows.len();
        self.rows.retain(|_, entry| entry.pins > 0);
        let dropped = before - self.rows.len();
        if dropped > 0 {
            self.evict = self
                .rows
                .iter()
                .map(|(&row, entry)| std::cmp::Reverse((entry.stamp, row)))
                .collect();
        }
        dropped
    }

    /// Evict least-recently-used unpinned rows until the bound holds.
    fn trim(&mut self) {
        if self.rows.len() <= self.limit {
            return;
        }
        // A pinned entry's heap slot is saved and pushed back: dropping it
        // while skipping the row would leave the row permanently unevictable
        // after its last pin is released.
        let mut pinned = Vec::new();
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
                // Pinning is the "until first use" contract: a prefetched
                // row survives even when a later gather overfills the cache.
                pinned.push(std::cmp::Reverse((stamp, row)));
                continue;
            }
            self.rows.remove(&row);
        }
        for entry in pinned {
            self.evict.push(entry);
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

/// A read-only memory mapping of one plane.
///
/// `ptr..ptr+len` is the whole mapping and `map_start` is the file offset it
/// begins at (page aligned). The mapping is `PROT_READ | MAP_PRIVATE`, so rows
/// are served by page-cache faults instead of `pread`s. `len` is the mapped
/// length, not the plane length: it covers the plane's `base..base+len` plus
/// the partial pages on either side. The file descriptor is not held: on POSIX
/// a mapping outlives the descriptor it was created from.
#[derive(Debug)]
struct MappedPlane {
    ptr: *mut libc::c_void,
    len: usize,
    map_start: u64,
    /// Whether the boot's resident pass read every byte of this mapping.
    ///
    /// A request then reads rows through populated page tables, so the row
    /// cache would only add a second copy and a first-use insert of its own.
    /// The pass sets this after its last chunk; a mapping it did not finish
    /// (skipped, cancelled, failed) stays false and the cache is unchanged.
    populated: AtomicBool,
}

// SAFETY: `MappedPlane` owns a read-only `MAP_PRIVATE` mapping. Moving it to
// another thread moves only the base pointer, length, and file offset; the
// mapping is process-wide and `munmap` runs once, in `Drop`, on whichever
// thread drops the last `Arc`. No thread can write through it or alias it
// mutably.
unsafe impl Send for MappedPlane {}
// SAFETY: `&MappedPlane` exposes only `copy` (reads the mapping into a fresh
// `Vec`) and the residency/lock helpers on `MappedWeights`, which read page
// state and take locks on the mapping; all are safe to run concurrently with
// each other and with the owner's `Drop` absent the `Arc` invariant that keeps
// the last reader alive. The bytes are immutable for the mapping's life.
unsafe impl Sync for MappedPlane {}

impl Drop for MappedPlane {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` are exactly the values `mmap` returned.
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

impl MappedPlane {
    /// Whether the resident pass finished this mapping.
    fn is_populated(&self) -> bool {
        self.populated.load(Ordering::Acquire)
    }

    /// Publish that the resident pass read every byte of this mapping.
    fn mark_populated(&self) {
        self.populated.store(true, Ordering::Release);
    }

    /// Copy plane bytes `offset..offset+len` (plane-relative, where the plane
    /// starts at `base`) out of the mapping. `Backing::read` has already
    /// checked that the range is inside the plane; this checks it again against
    /// the *mapping* extent, with checked arithmetic, because a release build
    /// must not turn a bad offset into a slice past the `mmap`.
    /// The mapped byte range for `offset..offset+len` of a plane at `base`.
    ///
    /// Checked against the mapping's own extent, not the plane's: `mmap`
    /// rounds out to whole pages, and a release build must not turn a bad
    /// plane offset into a slice past the allocation.
    fn span(&self, base: u64, offset: u64, len: u64) -> Result<(usize, usize)> {
        let start = base
            .checked_sub(self.map_start)
            .and_then(|lead| lead.checked_add(offset))
            .and_then(|start| usize::try_from(start).ok())
            .ok_or_else(|| {
                Error::Container(format!(
                    "engram plane read at plane offset {offset} does not fit the mapping"
                ))
            })?;
        let len = usize::try_from(len).map_err(|_| {
            Error::Container(format!("engram plane read length {len} does not fit usize"))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            Error::Container("engram plane read range overflows usize".to_string())
        })?;
        if end > self.len {
            return Err(Error::Container(format!(
                "engram plane read [{start}, {end}) exceeds its {} B mapping",
                self.len
            )));
        }
        Ok((start, len))
    }

    fn copy(&self, base: u64, offset: u64, len: u64) -> Result<Vec<u8>> {
        let (start, len) = self.span(base, offset, len)?;
        // SAFETY: `start..start+len` is inside the mapping `mmap` returned and
        // which lives until `MappedPlane::drop`; `self.ptr` is that mapping's
        // base and the mapping is read-only for its whole life.
        let bytes = unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(start), len) };
        Ok(bytes.to_vec())
    }

    /// Copy one plane range straight into `dst`, with no intermediate `Vec`.
    fn copy_into(&self, base: u64, offset: u64, dst: &mut [u8]) -> Result<()> {
        let (start, len) = self.span(base, offset, dst.len() as u64)?;
        debug_assert_eq!(len, dst.len());
        // SAFETY: `start..start+len` is inside the mapping `mmap` returned and
        // which lives until `MappedPlane::drop`; `self.ptr` is that mapping's
        // base, `dst` is a distinct live slice, and the mapping is read-only
        // for its whole life.
        let bytes = unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(start), len) };
        dst.copy_from_slice(bytes);
        Ok(())
    }
}

/// Bytes per hugetlb page the resident scales plane asks for.
/// `MAP_HUGE_2MB` selects this size from the host pool; a host that reserves
/// only 1 GiB pages refuses the mapping and takes the heap fallback. 1 GiB
/// pages would need a different `MAP_HUGE_*` flag and alignment, and are not
/// this switch.
const HUGE_PAGE_BYTES: usize = 2 << 20;

/// `MAP_HUGE_2MB`, the `(page size << MAP_HUGE_SHIFT)` half of the
/// `MAP_HUGETLB` flag pair. Spelled here so the mapping does not depend on
/// the libc crate naming it.
const MAP_HUGE_2MB: libc::c_int = 21 << 26;

/// A whole plane in 2 MiB hugetlb pages.
///
/// The scales plane is anonymous RAM, so `MAP_HUGETLB` can back its copy; the
/// weight plane is a file mapping and cannot. `len` is the plane length and
/// `map_len` its length rounded up to whole huge pages: the tail of the last
/// page is outside the plane and no reader addresses it.
struct HugePlane {
    ptr: *mut libc::c_void,
    len: usize,
    map_len: usize,
}

// SAFETY: `HugePlane` owns one anonymous mapping. Moving it to another thread
// moves the base pointer and lengths; `Drop` unmaps it once, on whichever
// thread drops the last `Arc`. After `make_scales_resident` fills it, the type
// is only ever shared behind `Arc`, and `as_mut_slice` needs `&mut self`,
// which no `Arc` hands out.
unsafe impl Send for HugePlane {}
// SAFETY: `&HugePlane` exposes only `Deref` reads of bytes already written by
// `make_scales_resident`; no method mutates through `&self`.
unsafe impl Sync for HugePlane {}

impl std::fmt::Debug for HugePlane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HugePlane")
            .field("len", &self.len)
            .field("map_len", &self.map_len)
            .finish()
    }
}

impl Drop for HugePlane {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `map_len` are exactly the values `mmap` returned
        // in `with_flags`, which checked `ptr != MAP_FAILED`.
        unsafe {
            libc::munmap(self.ptr, self.map_len);
        }
    }
}

impl HugePlane {
    /// Reserve `len` bytes in 2 MiB pages, or `None` when the pool cannot
    /// serve it. `None` covers every refusal — no free pages, a kernel or
    /// seccomp policy without `MAP_HUGETLB`, or a length that cannot be
    /// rounded up without overflowing — because the caller has the heap copy
    /// to fall back on and a short pool must not fail a boot.
    fn new(len: usize) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            Self::with_flags(
                len,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB | MAP_HUGE_2MB,
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = len;
            None
        }
    }

    /// The mapping constructor with the mapping flags supplied. Production
    /// always asks for 2 MiB pages ([`Self::new`]); the test on a host with
    /// no hugepage pool passes plain anonymous flags to exercise the
    /// page-rounding, fill and read-back path itself.
    fn with_flags(len: usize, flags: libc::c_int) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let map_len = len.checked_add(HUGE_PAGE_BYTES - 1)? / HUGE_PAGE_BYTES * HUGE_PAGE_BYTES;
        // SAFETY: a null hint lets the kernel place a mapping of `map_len`
        // bytes, a whole number of 2 MiB pages; `MAP_ANONYMOUS` takes no
        // descriptor. The result is checked before use.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        Some(Self { ptr, len, map_len })
    }

    /// The plane's bytes, for the one copy that fills it.
    ///
    /// `&mut self` is the only way to reach them while the plane is private:
    /// `make_scales_resident` fills the mapping and only then wraps it in an
    /// `Arc`, after which every reader sees a frozen plane.
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is the base of a live `map_len`-byte mapping and
        // `len <= map_len`; `&mut self` excludes every other reference to
        // these bytes, and the mapping is writable for its whole life.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl std::ops::Deref for HugePlane {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: as `as_mut_slice`: `len <= map_len` bytes of the live
        // mapping, whose bytes `make_scales_resident` filled before the plane
        // was published.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

#[derive(Debug)]
enum Backing {
    /// The whole plane in memory. Shared so a read-ahead fork does not copy
    /// the resident scales plane (2.9 GiB per table on the DSV41 package).
    Ram(std::sync::Arc<Vec<u8>>),
    /// The whole plane in 2 MiB hugetlb pages. Only the scales plane takes
    /// this arm (`EMBER_ENGRAM_SCALES_HUGETLB`): the weight plane is a file
    /// mapping, which `MAP_HUGETLB` cannot back. Shared across forks.
    Huge(std::sync::Arc<HugePlane>),
    /// The plane is `base..base+len` inside one open file, read positionally.
    Disk { file: File, base: u64, len: u64 },
    /// The plane is `base..base+len` inside a read-only mapping of its file.
    /// Rows are copied out of page cache; no file read is issued.
    Mapped {
        map: std::sync::Arc<MappedPlane>,
        base: u64,
        len: u64,
    },
    /// The plane is read through an unbuffered positional handle. Payload-2
    /// Engram planes use this so the 196.6 GB weight table never enters a boot
    /// image and never evicts the weight-upload page cache.
    Direct {
        reader: crate::direct_io::DirectReader,
        base: u64,
        len: u64,
    },
}

impl Backing {
    /// Map `base..base+len` of `file` read-only. The mapping is page aligned,
    /// so an unaligned plane offset maps the bytes before it too. An empty
    /// plane needs no mapping and becomes an empty RAM plane (`mmap` refuses a
    /// zero length).
    fn map_plane(file: &File, base: u64, len: u64) -> Result<Self> {
        if len == 0 {
            return Ok(Backing::Ram(std::sync::Arc::new(Vec::new())));
        }
        let page = page_size();
        let map_start = base & !(page - 1);
        let map_len = (base - map_start)
            .checked_add(len)
            .ok_or_else(|| Error::Container("engram plane mapping overflows u64".to_string()))?;
        let map_len = usize::try_from(map_len).map_err(|_| {
            Error::Container(format!(
                "engram plane mapping of {map_len} B does not fit the host address space"
            ))
        })?;
        let file_offset = libc::off_t::try_from(map_start).map_err(|_| {
            Error::Container(format!(
                "engram plane file offset {map_start} does not fit off_t"
            ))
        })?;
        // SAFETY: `file` is open read-only, the offset is page aligned and the
        // length is within `off_t`/`usize`; the result is checked below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                std::os::unix::io::AsRawFd::as_raw_fd(file),
                file_offset,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::Container(format!(
                "engram plane mmap [{map_start}, +{map_len}) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Backing::Mapped {
            map: std::sync::Arc::new(MappedPlane {
                ptr,
                len: map_len,
                map_start,
                populated: AtomicBool::new(false),
            }),
            base,
            len,
        })
    }

    fn len(&self) -> u64 {
        match self {
            Backing::Ram(bytes) => bytes.len() as u64,
            Backing::Huge(bytes) => bytes.len() as u64,
            Backing::Disk { len, .. } => *len,
            Backing::Mapped { len, .. } => *len,
            Backing::Direct { len, .. } => *len,
        }
    }

    /// Read `len` bytes at `offset` inside the plane, refusing a short read.
    fn read(&mut self, offset: u64, len: u64, plane: &str, layer: u32) -> Result<Vec<u8>> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("engram plane read overflows u64".to_string()))?;
        if end > self.len() {
            return Err(Error::Container(format!(
                "engram table {layer} {plane} read [{offset}, {end}) exceeds its {} B",
                self.len()
            )));
        }
        match self {
            Backing::Ram(bytes) => Ok(bytes[offset as usize..end as usize].to_vec()),
            Backing::Huge(bytes) => Ok(bytes[offset as usize..end as usize].to_vec()),
            Backing::Mapped { map, base, .. } => map.copy(*base, offset, len),
            Backing::Disk { file, base, .. } => {
                let mut buf = vec![0u8; len as usize];
                let got = file
                    .read_at(&mut buf, *base + offset)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
                if got as u64 != len {
                    return Err(Error::Container(format!(
                        "engram table {layer} {plane} short read at plane offset {offset}: \
                         {got} of {len} B"
                    )));
                }
                Ok(buf)
            }
            Backing::Direct { reader, base, .. } => {
                let mut buf = vec![0u8; len as usize];
                reader
                    .read_exact_at(*base + offset, &mut buf)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
                Ok(buf)
            }
        }
    }

    /// Read `len` bytes at plane offset `offset` straight into `dst`.
    ///
    /// This is the staging loop's copy form: the caller owns one compact
    /// position of output, so a per-row `Vec` would allocate once per row and
    /// then copy the bytes a second time. Every backing refuses a range that
    /// is not exactly `dst.len()`, so a short read cannot fill a frame with
    /// bytes a previous launch left there.
    fn copy_into(&mut self, offset: u64, dst: &mut [u8], plane: &str, layer: u32) -> Result<()> {
        let len = dst.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("engram plane read overflows u64".to_string()))?;
        if end > self.len() {
            return Err(Error::Container(format!(
                "engram table {layer} {plane} read [{offset}, {end}) exceeds its {} B",
                self.len()
            )));
        }
        match self {
            Backing::Ram(bytes) => dst.copy_from_slice(&bytes[offset as usize..end as usize]),
            Backing::Huge(bytes) => dst.copy_from_slice(&bytes[offset as usize..end as usize]),
            Backing::Mapped { map, base, .. } => map.copy_into(*base, offset, dst)?,
            Backing::Disk { file, base, .. } => {
                let got = file
                    .read_at(dst, *base + offset)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
                if got as u64 != len {
                    return Err(Error::Container(format!(
                        "engram table {layer} {plane} short read at plane offset {offset}: \
                         {got} of {len} B"
                    )));
                }
            }
            Backing::Direct { reader, base, .. } => {
                reader
                    .read_exact_at(*base + offset, dst)
                    .map_err(|e| Error::Container(format!("engram plane pread: {e}")))?;
            }
        }
        Ok(())
    }

    /// Whether reads hit a file (a RAM plane — resident scales — reads no
    /// file, and `SourceStats::reads` counts only file reads).
    fn is_disk(&self) -> bool {
        matches!(self, Backing::Disk { .. } | Backing::Direct { .. })
    }

    /// Whether this plane is a mapping whose page tables the boot's resident
    /// pass has populated. Only then can the row cache be skipped.
    fn mapped_populated(&self) -> bool {
        matches!(self, Backing::Mapped { map, .. } if map.is_populated())
    }

    /// Bytes served from a mapping (0 for every other backing).
    fn mapped_bytes(&self) -> u64 {
        match self {
            Backing::Mapped { len, .. } => *len,
            _ => 0,
        }
    }

    /// A second handle over the same plane. RAM planes share their `Arc`;
    /// file planes duplicate the descriptor so a read-ahead worker has its own
    /// mutable scratch and can read while the foreground stages.
    fn fork(&self) -> Result<Self> {
        match self {
            Backing::Ram(bytes) => Ok(Backing::Ram(std::sync::Arc::clone(bytes))),
            Backing::Huge(bytes) => Ok(Backing::Huge(std::sync::Arc::clone(bytes))),
            Backing::Disk { file, base, len } => Ok(Backing::Disk {
                file: file.try_clone()?,
                base: *base,
                len: *len,
            }),
            Backing::Mapped { map, base, len } => Ok(Backing::Mapped {
                map: std::sync::Arc::clone(map),
                base: *base,
                len: *len,
            }),
            Backing::Direct { reader, base, len } => Ok(Backing::Direct {
                reader: reader.reopen()?,
                base: *base,
                len: *len,
            }),
        }
    }
}

/// Page probes per residency sample of a mapped plane, and the pages each
/// probe covers. A 196.6 GB plane (48 M pages) is sampled at 4 GiB of them
/// (2.1 %) — 4,096 `mincore` calls of 1 MiB each, cheap enough for a
/// `/metrics` scrape (the call walks page tables, not bytes), and exact for a
/// plane of up to 4 GiB.
const RESIDENT_PROBES: u64 = 4096;
const RESIDENT_WINDOW_PAGES: u64 = 256;

/// A read-only mapping of a plane and the plane's extent inside it: what a
/// resident row source reads rows through, and what a boot-time page-cache
/// warm has to make resident.
///
/// The mapping is shared with every fork of the source (`Arc`), so the warm's
/// residency probe and its `mlock` act on exactly the pages a request reads.
#[derive(Debug, Clone)]
pub struct MappedWeights {
    map: std::sync::Arc<MappedPlane>,
    base: u64,
    len: u64,
}

impl MappedWeights {
    /// Plane bytes the mapping covers.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the plane is empty (an empty plane maps no bytes).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether both handles name the same `mmap`.
    ///
    /// A page-table entry belongs to the mapping, not the file: two `mmap`s of
    /// one file extent have independent entries, so populating one leaves the
    /// other's cold. The boot's pass deduplication keys on this identity.
    #[must_use]
    pub fn same_mapping(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.map, &other.map)
    }

    /// Publish that the resident pass read every byte of this mapping.
    ///
    /// The row source reads this flag before it consults its row cache: a
    /// populated mapping serves a scattered row without a page fault, so the
    /// cache can only add a copy and the first request's insert cost. The
    /// serving path publishes it only from `resident`, after its pass covered
    /// the whole extent; the `engram_gather_bench` example calls it to model
    /// that boot-warmed mapping, so it is public.
    pub fn mark_populated(&self) {
        self.map.mark_populated();
    }

    /// Whether the resident pass finished this mapping.
    #[must_use]
    pub fn is_populated(&self) -> bool {
        self.map.is_populated()
    }

    /// Bytes of this plane the page cache holds, sampled at
    /// [`RESIDENT_PROBES`] windows of [`RESIDENT_WINDOW_PAGES`] pages so a
    /// scrape stays cheap. A page-aligned plane no larger than the sample is
    /// counted exactly; an unaligned plane is sampled over the pages that
    /// cover it (its first and last page include bytes outside the plane but
    /// inside the mapping).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        let page = page_size();
        let (first, last) = self.page_span(0, self.len);
        let pages = (last - first) / page;
        if pages == 0 {
            return 0;
        }
        let window_pages = RESIDENT_WINDOW_PAGES.min(pages);
        let probes = RESIDENT_PROBES.min(pages.div_ceil(window_pages)).max(1);
        let stride = (pages / probes).max(window_pages);
        let mut sampled_pages = 0u64;
        let mut resident_pages = 0u64;
        let mut windows = vec![0u8; window_pages as usize];
        let mut start = 0u64;
        while start < pages {
            let count = window_pages.min(pages - start);
            // SAFETY: `at_mapping(first + start * page)` is page aligned and
            // spans `count * page` bytes with
            // `first <= last <= page_rounded(map.len)` (from `page_span` and
            // `pages`); `windows` is a live `Vec<u8>` of `window_pages >= count`
            // bytes for `mincore` to fill.
            let status = unsafe {
                libc::mincore(
                    self.at_mapping(first + start * page) as *mut libc::c_void,
                    (count * page) as usize,
                    windows.as_mut_ptr(),
                )
            };
            if status != 0 {
                break;
            }
            sampled_pages += count;
            resident_pages += windows[..count as usize]
                .iter()
                .filter(|state| **state & 1 != 0)
                .count() as u64;
            start += stride;
        }
        if sampled_pages == 0 {
            return 0;
        }
        // Scale the sample to the plane. `u128` keeps a 196.6 GB plane from
        // overflowing the multiplication.
        (u128::from(resident_pages) * u128::from(self.len) / u128::from(sampled_pages)) as u64
    }

    /// Fault `offset..offset+len` of the plane into the mapping, installing
    /// the page-table entries a row read will find.
    ///
    /// `MADV_POPULATE_READ` does both in one call (Linux 5.14+): it reads the
    /// pages and maps them in this mapping, so the next access is a hit, not
    /// a fault. A kernel that refuses the advice (`EINVAL`/`ENOSYS`) falls
    /// back to touching one byte per page, which installs the same entries.
    /// A plane mapped by the request path is the mapping this runs on, so the
    /// work is visible to the row reads the boot later serves.
    pub fn populate(&self, offset: u64, len: u64) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            Error::Container("Engram resident: populate range overflows u64".to_string())
        })?;
        if end > self.len {
            return Err(Error::Container(format!(
                "Engram resident: populate [{offset}, {end}) exceeds the {} B plane",
                self.len
            )));
        }
        let (first, last) = self.page_span(offset, end - offset);
        if first >= last {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            let bytes = usize::try_from(last - first).map_err(|_| {
                Error::Container("Engram resident: populate range does not fit usize".to_string())
            })?;
            // SAFETY: `first..last` is inside the page-rounded mapping (from
            // `page_span`), and `madvise` only reads page state for the range.
            let status = unsafe {
                libc::madvise(
                    self.at_mapping(first) as *mut libc::c_void,
                    bytes,
                    libc::MADV_POPULATE_READ,
                )
            };
            if status == 0 {
                return Ok(());
            }
            let error = std::io::Error::last_os_error();
            if !matches!(
                error.raw_os_error(),
                Some(libc::EINVAL) | Some(libc::ENOSYS)
            ) {
                return Err(Error::Container(format!(
                    "Engram resident: populate [{first}, +{bytes}) failed: {error}"
                )));
            }
        }
        self.touch(first, last);
        Ok(())
    }

    /// Install every page's entry by reading one byte of it. The fallback for
    /// a kernel without `MADV_POPULATE_READ`, and the same page-table work the
    /// row reads would otherwise pay one scattered row at a time.
    fn touch(&self, first: u64, last: u64) {
        let page = page_size();
        let mut at = first;
        while at < last {
            // SAFETY: `at..at+1` is inside the page-rounded mapping by
            // `page_span`; the mapping is read-only and lives with `self`.
            let byte = unsafe { std::ptr::read_volatile(self.at_mapping(at)) };
            std::hint::black_box(byte);
            at += page;
        }
    }

    /// Best-effort `MADV_HUGEPAGE` over the plane's pages, so a filesystem and
    /// kernel that can back a file mapping with 2 MiB pages installs one entry
    /// per 2 MiB instead of 512. File-backed huge pages need
    /// `CONFIG_READ_ONLY_THP_FOR_FS` and a large-folio page cache; where they
    /// are unavailable the advice is ignored and the 4 KiB walk is unchanged.
    /// A refusal is not an error: this is a hint, not a correctness step.
    pub fn advise_hugepage(&self) {
        #[cfg(target_os = "linux")]
        {
            let (first, last) = self.page_span(0, self.len);
            if first >= last {
                return;
            }
            let bytes = (last - first) as usize;
            // SAFETY: `first..last` is inside the mapping and page aligned;
            // `madvise` only changes the range's page-size advice.
            unsafe {
                libc::madvise(
                    self.at_mapping(first) as *mut libc::c_void,
                    bytes,
                    libc::MADV_HUGEPAGE,
                );
            }
        }
    }

    /// The mapping's address and length, for the residency test that reads
    /// the mapped page count from `/proc/self/smaps`.
    #[cfg(test)]
    pub(crate) fn mapping_extent(&self) -> (usize, usize) {
        (self.map.ptr as usize, self.map.len)
    }

    /// Lock `offset..offset+len` of the plane into RAM. The range must be
    /// inside the plane; a short locked-memory limit fails here and the caller
    /// reports it rather than failing the boot.
    pub fn lock(&self, offset: u64, len: u64) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            Error::Container("Engram resident: lock range overflows u64".to_string())
        })?;
        if end > self.len {
            return Err(Error::Container(format!(
                "Engram resident: lock [{offset}, {end}) exceeds the {} B plane",
                self.len
            )));
        }
        // `mlock` requires a page-aligned address and length. The plane may
        // start mid-page, so lock the pages that cover the requested range;
        // they are inside the mapping even when they include bytes outside the
        // plane.
        let (first, last) = self.page_span(offset, end - offset);
        if first >= last {
            return Ok(());
        }
        let count = (last - first) as usize;
        // SAFETY: the range is inside the mapping and page aligned.
        let status = unsafe { libc::mlock(self.at_mapping(first) as *const libc::c_void, count) };
        if status != 0 {
            return Err(Error::Container(format!(
                "Engram resident: mlock of {count} B at mapping offset {first} \
                 (plane [{offset}, {end})): {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    /// The host's soft `RLIMIT_MEMLOCK`, or `None` where the limit does not
    /// exist. `mlock` beyond it fails with `ENOMEM` unless the process holds
    /// `CAP_IPC_LOCK`.
    #[must_use]
    pub fn lock_limit_bytes() -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            let mut limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: `limit` is a live `rlimit`; RLIMIT_MEMLOCK is a valid
            // resource on Linux.
            let status = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) };
            if status != 0 {
                return None;
            }
            // `RLIM_INFINITY` is `!0`, which reads as "no limit".
            Some(limit.rlim_cur)
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// The page-aligned mapping offsets that cover plane bytes
    /// `plane_offset..plane_offset+len`: the page at or before the start, and
    /// the page-aligned end. The mapping starts at `map_start`, so an
    /// unaligned plane's first/last covering page includes bytes outside the
    /// plane but inside the mapping.
    fn page_span(&self, plane_offset: u64, len: u64) -> (u64, u64) {
        let page = page_size();
        let skew = self.base - self.map.map_start;
        let first = (skew + plane_offset) / page * page;
        let map_end = (self.map.len as u64).div_ceil(page) * page;
        let last = ((skew + plane_offset + len).div_ceil(page) * page).min(map_end);
        (first, last)
    }

    /// The address of a page-aligned offset inside the mapping.
    fn at_mapping(&self, offset: u64) -> *const u8 {
        // SAFETY: both callers pass offsets from `page_span`:
        // `resident_bytes` keeps `first + start*page + count*page <= last <=
        // map_end`, and `lock` keeps `first < last <= map_end`, so the offset
        // is inside the page-rounded mapping.
        unsafe { (self.map.ptr as *const u8).add(offset as usize) }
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
/// live in 2 MiB pages. Unset is off; `1`/`on`/`true`/`yes` (trimmed, any
/// case) is on; every other value stays off, so a typo cannot silently move a
/// 5 GiB plane onto a host's hugepage pool.
fn scales_hugetlb_enabled() -> bool {
    std::env::var("EMBER_ENGRAM_SCALES_HUGETLB").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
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
fn open_weight_plane(weights: &crate::payload2::EngramPlaneSpan) -> Result<Backing> {
    if mapped_weights_enabled() && weights.bytes > 0 {
        if let Ok(file) = File::open(&weights.file) {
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
        p2.require_authenticated()?;
        p2.check_engram_plane_stamps(table.layer)?;
        let weights = p2.engram_plane_span(table.layer, true)?;
        let scales = p2.engram_plane_span(table.layer, false)?;
        let (weight_row, scale_row) = table.row_geometry();
        let weights_backing = open_weight_plane(&weights)?;
        let mapped_weight_bytes = weights_backing.mapped_bytes();
        let scale_reader = crate::direct_io::DirectReader::open(&scales.file)?;
        let source = RowSource {
            layer: table.layer,
            rows: table.selected.rows,
            weight_row,
            scale_row,
            weights: weights_backing,
            scales: Backing::Direct {
                reader: scale_reader,
                base: scales.offset,
                len: scales.bytes,
            },
            cache: std::sync::Arc::new(std::sync::Mutex::new(RowCache::default())),
            pacing: Some(p2.pacing()),
            stats: Default::default(),
            mapped_weight_bytes,
        };
        source.check_planes()?;
        Ok(source)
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
        if self.weights.mapped_populated() {
            return self.stage_ids_direct(ids, weights, scales, stop);
        }
        let (staged_weights, staged_scales) = self.stage_ids_until(ids, stop)?;
        weights.copy_from_slice(&staged_weights);
        scales.copy_from_slice(&staged_scales);
        Ok(())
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
        if let Some(&bad) = ids.iter().find(|&&id| id >= self.rows as i64) {
            return Err(Error::Container(format!(
                "engram table {} row {bad} is outside its {} staged row(s)",
                self.layer, self.rows
            )));
        }
        if !ids.is_empty() && stop() {
            return Err(Self::stopped(self.layer));
        }
        let chunk = Self::chunk_rows(self.weight_row, self.scale_row) as usize;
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

    /// Stage compact rows across `workers` forked readers, each owning one
    /// contiguous slice of the request and its output.
    ///
    /// The rows are the same, in the same order, and the planes hold the same
    /// bytes as [`Self::stage_ids_into`]; only the wall time changes. The
    /// split is only used for a populated weight mapping and a request of at
    /// least [`PARALLEL_MIN_ROWS`] rows: a decode round's 24–768 rows cost less
    /// than the thread scope, and an unpopulated mapping's reads are I/O the
    /// shared row cache and its pinning already order.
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

        // Positions each distinct row must land at (dedup + scatter map).
        // A map, not a linear `find`: a real prompt asks for ~10k rows and
        // the old scan was quadratic before the first byte was read.
        let mut wanted: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::with_capacity(rows.len());
        for (position, &row) in rows.iter().enumerate() {
            wanted.entry(row).or_default().push(position);
        }

        // A populated mapping serves a scattered row without a page fault, so
        // the row cache can only add a copy per row and, on the first request,
        // an insert per row. Use the mapping directly; a cold mapping keeps
        // the cache, where a hit avoids the fault the boot pass has not paid.
        let cache_rows = !self.weights.mapped_populated();
        let mut misses: Vec<u64> = Vec::new();
        if cache_rows {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (&row, positions) in &wanted {
                if let Some(cached) = cache.get(row) {
                    for &position in positions {
                        self.scatter(&mut weights, position, &cached.weights, self.weight_row);
                        self.scatter(&mut scales, position, &cached.scales, self.scale_row);
                    }
                    self.stats.cache_hits += positions.len() as u64;
                } else {
                    misses.push(row);
                }
            }
        } else {
            // A cache filled by a request that ran before the pass published
            // can never be consulted again; release its unpinned rows so the
            // boot gets that memory back. A pin still belongs to a gather in
            // flight and stays until its guard drops.
            self.cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear_unpinned();
            misses.extend(wanted.keys().copied());
        }
        if !misses.is_empty() {
            // Coalesce: sort distinct misses and merge adjacent rows into one
            // contiguous read per plane.
            misses.sort_unstable();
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
        wanted: &std::collections::HashMap<u64, Vec<usize>>,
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
        wanted: &std::collections::HashMap<u64, Vec<usize>>,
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
        wanted: &std::collections::HashMap<u64, Vec<usize>>,
        weights: &mut [u8],
        scales: &mut [u8],
    ) {
        let (first, count) = run;
        let mut cache = (!self.weights.mapped_populated()).then(|| {
            self.cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        for offset in 0..count as usize {
            let row = first + offset as u64;
            let weight = &weight_bytes
                [offset * self.weight_row as usize..(offset + 1) * self.weight_row as usize];
            let scale = &scale_bytes
                [offset * self.scale_row as usize..(offset + 1) * self.scale_row as usize];
            let positions = wanted.get(&row).expect("every miss was wanted");
            for &position in positions {
                self.scatter(weights, position, weight, self.weight_row);
                self.scatter(scales, position, scale, self.scale_row);
            }
            if let Some(cache) = cache.as_mut() {
                cache.insert(row, weight.to_vec(), scale.to_vec());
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
/// Order and duplicates are preserved; the layout is compact.
pub fn fetch_rows_via_package(
    pkg: &mut crate::payload::Package,
    table: &super::EngramTable,
    rows: &[u64],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (weight_row, scale_row) = table.row_geometry();
    let mut weights = Vec::with_capacity(rows.len() * weight_row as usize);
    let mut scales = Vec::with_capacity(rows.len() * scale_row as usize);
    for &row in rows {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes the tests that mutate the process environment; the variables
    /// are process-wide, so the env tests must not overlap.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Restores an environment variable to its previous value.
    fn restore_env(name: &str, previous: Option<std::ffi::OsString>) {
        match previous {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }

    const ROWS: u64 = 32;
    const WEIGHT_ROW: u64 = 16;
    const SCALE_ROW: u64 = 2;

    /// Pattern planes: weights of row r are r repeated WEIGHT_ROW times,
    /// scales are r repeated SCALE_ROW times — byte equality is then a row
    /// identity check.
    fn pattern_planes() -> (Vec<u8>, Vec<u8>) {
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        for row in 0..ROWS {
            for _ in 0..WEIGHT_ROW {
                weights.push(row as u8);
            }
            for _ in 0..SCALE_ROW {
                scales.push(row as u8);
            }
        }
        (weights, scales)
    }

    fn ram_source() -> RowSource {
        let (weights, scales) = pattern_planes();
        RowSource::ram(1, ROWS, WEIGHT_ROW, SCALE_ROW, weights, scales).expect("ram source")
    }

    #[test]
    fn ram_staging_is_compact_ordered_and_byte_equal() {
        let mut source = ram_source();
        let (weights, scales) = source.stage(&[3, 5, 3, 0, 9]).expect("stage");
        assert_eq!(weights.len(), 5 * WEIGHT_ROW as usize);
        assert_eq!(scales.len(), 5 * SCALE_ROW as usize);
        for (position, row) in [3u64, 5, 3, 0, 9].iter().enumerate() {
            let weight_row = vec![*row as u8; WEIGHT_ROW as usize];
            let scale_row = vec![*row as u8; SCALE_ROW as usize];
            let at = position * WEIGHT_ROW as usize;
            assert_eq!(&weights[at..at + WEIGHT_ROW as usize], &weight_row);
            let at = position * SCALE_ROW as usize;
            assert_eq!(&scales[at..at + SCALE_ROW as usize], &scale_row);
        }
        // The duplicate row 3 appears at both of its positions, not once.
        assert_eq!(
            &weights[0..WEIGHT_ROW as usize],
            &weights[2 * WEIGHT_ROW as usize..3 * WEIGHT_ROW as usize]
        );
        assert_ne!(
            &weights[0..1],
            &weights[WEIGHT_ROW as usize..WEIGHT_ROW as usize + 1]
        );
    }

    #[test]
    fn out_of_range_rows_are_refused() {
        let mut source = ram_source();
        let error = source.stage(&[ROWS]).expect_err("row past the plane");
        assert!(error.to_string().contains("outside its"), "{}", error);
    }

    #[test]
    fn recency_keeps_a_hit_and_pins_survive_a_full_cache() {
        let mut cache = RowCache::new(2);
        cache.insert(1, vec![1], vec![1]);
        cache.insert(2, vec![2], vec![2]);
        // Touch row 1, then insert row 3: the least-recently-used row 2 goes.
        assert!(cache.get(1).is_some());
        cache.insert(3, vec![3], vec![3]);
        assert!(cache.get(2).is_none(), "row 2 was least recently used");
        assert!(cache.get(1).is_some());
        // Pin a row past the bound: it must survive until the gather that
        // owns it is consumed.
        let mut cache = RowCache::new(1);
        cache.insert(7, vec![7], vec![7]);
        let pinned = cache.pin(&[7]);
        assert_eq!(pinned, vec![7]);
        cache.insert(8, vec![8], vec![8]);
        assert!(cache.get(7).is_some(), "a pinned row is never evicted");
        cache.unpin(&pinned);
        cache.insert(9, vec![9], vec![9]);
        assert!(cache.get(7).is_none(), "unpinned rows become evictable");
        assert!(cache.get(9).is_some(), "the newcomer survives the trim");
    }

    /// A populated mapping makes the cache unreachable: the rows a mid-pass
    /// request inserted must be released, but a row an in-flight gather pinned
    /// must survive until its guard drops.
    #[test]
    fn clearing_unpinned_rows_keeps_a_pin() {
        let mut cache = RowCache::new(8);
        for row in 0..5u64 {
            cache.insert(row, vec![row as u8], vec![row as u8]);
        }
        let pinned = cache.pin(&[2]);
        assert_eq!(pinned, vec![2]);
        assert_eq!(cache.clear_unpinned(), 4);
        assert_eq!(cache.clear_unpinned(), 0);
        assert!(cache.get(2).is_some(), "a pinned row survives the clear");
        assert!(cache.get(0).is_none(), "an unpinned row is released");
        cache.unpin(&pinned);
    }

    #[test]
    fn duplicate_rows_are_read_once() {
        let mut source = ram_source();
        source.stage(&[7, 7, 7]).expect("stage");
        assert_eq!(source.stats.row_reads, 1, "one row read for three asks");
        assert_eq!(source.stats.reads, 0, "a RAM plane issues no file reads");
    }

    /// A stop between two coalesced runs stages nothing and reads no further.
    ///
    /// This is the SIGINT shape: the Engram mailbox worker's gather runs on a
    /// thread the drain joins, so it must return between runs instead of
    /// reading the rest of the prompt's rows. Before the stop check the same
    /// call read all four runs and returned `Ok`.

    #[test]
    fn a_stopped_gather_reads_no_further_run() {
        let (mut source, path) = disk_source("stop-run", false);
        let calls = std::cell::Cell::new(0u32);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        // 0, 2, 4 and 6 are not adjacent, so each is its own coalesced run.
        let Err(error) = source.stage_until(&[0, 2, 4, 6], &stop) else {
            panic!(
                "a stopped gather must fail; it read {} row(s)",
                source.stats.row_reads
            );
        };
        assert!(
            error.to_string().contains("gather stopped"),
            "the refusal names the stopped gather: {error}"
        );
        assert_eq!(
            source.stats.row_reads, 1,
            "the first run was read; the stop must land before the second"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A stop inside one long run lands at a chunk boundary, not at the end.
    ///
    /// A coalesced run can cover tens of megabytes; one `pread` of that size is
    /// not interruptible. With a 1 MiB weight row and a 4 MiB chunk a run of
    /// eight rows is two chunks, so a stop on the second consult leaves the
    /// first four rows read — not all eight.
    #[test]
    fn a_stopped_gather_leaves_a_long_run_at_its_chunk() {
        const BIG_ROW: u64 = 1 << 20;
        let rows = 8u64;
        let mut source = RowSource::ram(
            1,
            rows,
            BIG_ROW,
            8,
            vec![0u8; (rows * BIG_ROW) as usize],
            vec![0u8; (rows * 8) as usize],
        )
        .expect("a wide-row RAM source");
        let calls = std::cell::Cell::new(0u32);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        let Err(error) = source.stage_until(&[0, 1, 2, 3, 4, 5, 6, 7], &stop) else {
            panic!(
                "a stopped gather must fail; it read {} row(s)",
                source.stats.row_reads
            );
        };
        assert!(error.to_string().contains("gather stopped"), "{error}");
        assert_eq!(
            source.stats.row_reads, 4,
            "one chunk of the eight-row run, not the whole run"
        );
    }

    /// A disk source over both pattern planes in one file, optionally one
    /// byte short.
    fn disk_source(name: &str, truncate: bool) -> (RowSource, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("engram-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        if truncate {
            file.pop();
        }
        std::fs::write(&path, &file).expect("write planes");
        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open");
        let source = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("disk source");
        (source, path)
    }

    /// A file holding the pattern planes after `padding` zero bytes, so the
    /// weight plane can start at an unaligned offset. Returns the file path and
    /// the two plane extents.
    fn write_planes_file(name: &str, padding: usize) -> (std::path::PathBuf, PlaneRef, PlaneRef) {
        let dir = std::env::temp_dir().join(format!("engram-mapped-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = vec![0u8; padding];
        file.extend_from_slice(&weights);
        let weights_offset = padding as u64;
        let scales_offset = weights_offset + weights.len() as u64;
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write planes");
        (
            path,
            PlaneRef {
                offset: weights_offset,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: scales_offset,
                bytes: scales.len() as u64,
            },
        )
    }

    fn open_planes(path: &std::path::Path) -> File {
        std::fs::OpenOptions::new()
            .read(true)
            .open(path)
            .expect("open planes")
    }

    /// A `RowSource::mapped` over both pattern planes of a fresh file.
    fn mapped_source(name: &str, padding: usize) -> (RowSource, std::path::PathBuf) {
        let (path, weights, scales) = write_planes_file(name, padding);
        let source = RowSource::mapped(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");
        (source, path)
    }

    /// A file holding two planes over `rows` rows, after `padding` zero bytes.
    /// Every row has a distinct byte pattern, so a read that crosses a plane
    /// boundary changes the bytes rather than repeating the last row.
    fn write_wide_planes_file(
        name: &str,
        rows: u64,
        weight_row: u64,
        scale_row: u64,
        padding: usize,
    ) -> (std::path::PathBuf, PlaneRef, PlaneRef) {
        let dir = std::env::temp_dir().join(format!("engram-wide-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let plane = |row_bytes: u64| {
            let mut bytes = vec![0u8; (rows * row_bytes) as usize];
            for row in 0..rows {
                for byte in 0..row_bytes {
                    bytes[(row * row_bytes + byte) as usize] = (row as u8)
                        .wrapping_mul(17)
                        .wrapping_add((byte as u8).wrapping_mul(3));
                }
            }
            bytes
        };
        let weights = plane(weight_row);
        let scales = plane(scale_row);
        let mut file = vec![0u8; padding];
        let weights_offset = padding as u64;
        file.extend_from_slice(&weights);
        let scales_offset = weights_offset + weights.len() as u64;
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write planes");
        (
            path,
            PlaneRef {
                offset: weights_offset,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: scales_offset,
                bytes: scales.len() as u64,
            },
        )
    }

    #[test]
    fn mapped_rows_match_disk_reads() {
        let rows = [3u64, 5, 3, 0, 9];
        let (path, weights, scales) = write_planes_file("match", 0);
        let mut disk = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("disk source");
        let mut mapped = RowSource::mapped(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");

        let (disk_weights, disk_scales) = disk.stage(&rows).expect("disk stage");
        let (mapped_weights, mapped_scales) = mapped.stage(&rows).expect("mapped stage");
        assert_eq!(mapped_weights, disk_weights, "weight bytes and order");
        assert_eq!(mapped_scales, disk_scales, "scale bytes and order");
        assert_eq!(mapped.stats.row_reads, disk.stats.row_reads);
        assert_eq!(mapped.stats.bytes_read, disk.stats.bytes_read);
        assert!(disk.stats.reads > 0, "the disk source preads");
        assert_eq!(mapped.stats.reads, 0, "a mapping issues no file reads");
        assert_eq!(mapped.mapped_weight_bytes, ROWS * WEIGHT_ROW);
        assert!(
            mapped.mapped_weights().is_some(),
            "a mapped source exposes the extent a boot-time warm has to fill"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mapped_reads_refuse_bytes_past_the_plane() {
        let (mut source, path) = mapped_source("bounds", 0);
        let error = source.stage(&[ROWS]).expect_err("row past the plane");
        assert!(error.to_string().contains("outside its"), "{error}");

        // The backing refusal is the same one the other planes use: the plane
        // length, not the mapping's page-rounded length, bounds a read.
        let len = source.weights.len();
        let error = source
            .weights
            .read(len - WEIGHT_ROW + 1, WEIGHT_ROW * 2, "weights", 1)
            .expect_err("read past the plane extent");
        assert!(error.to_string().contains("exceeds its"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mapping_is_page_aligned_for_an_unaligned_plane_offset() {
        let padding = 4096 + 128;
        let (path, weights, scales) = write_planes_file("unaligned", padding);
        assert_ne!(
            weights.offset % page_size(),
            0,
            "the fixture plane is unaligned"
        );
        let mut disk = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("disk source");
        let mut mapped = RowSource::mapped(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");

        let rows = [1u64, 2, 6, ROWS - 1];
        let (disk_weights, disk_scales) = disk.stage(&rows).expect("disk stage");
        let (mapped_weights, mapped_scales) = mapped.stage(&rows).expect("mapped stage");
        assert_eq!(mapped_weights, disk_weights);
        assert_eq!(mapped_scales, disk_scales);

        match &mapped.weights {
            Backing::Mapped { map, base, .. } => {
                assert_eq!(map.map_start % page_size(), 0, "mmap offset alignment");
                assert_eq!(map.map_start, weights.offset & !(page_size() - 1));
                assert!(*base >= map.map_start);
            }
            other => panic!("expected a mapped weight plane, got {other:?}"),
        }
        // `mincore` and `mlock` require page-aligned addresses: an unaligned
        // plane's covering pages must still be probed, not refused with EINVAL.
        let mapped_weights = mapped.mapped_weights().expect("mapped weights");
        assert!(
            mapped_weights.resident_bytes() > 0,
            "an unaligned mapped plane's residency probe must reach its pages"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn direct_io_is_forced_by_the_environment() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());

        let (path, weights, _) = write_planes_file("direct-env", 0);
        let span = crate::payload2::EngramPlaneSpan {
            file: path.clone(),
            offset: weights.offset,
            bytes: weights.bytes,
        };
        let previous = std::env::var_os("EMBER_ENGRAM_DIRECT");
        std::env::set_var("EMBER_ENGRAM_DIRECT", "1");
        // DIRECT=1 must force direct reads over the default mapping.
        let forced = open_weight_plane(&span).expect("forced backing");
        restore_env("EMBER_ENGRAM_DIRECT", previous);
        assert!(
            matches!(forced, Backing::Direct { .. }),
            "EMBER_ENGRAM_DIRECT=1 must not map the weight plane"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn weight_plane_mapping_is_the_default_and_direct_is_the_switch() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        let direct = std::env::var_os("EMBER_ENGRAM_DIRECT");
        let resident = std::env::var_os("EMBER_ENGRAM_RESIDENT");
        std::env::remove_var("EMBER_ENGRAM_DIRECT");
        std::env::remove_var("EMBER_ENGRAM_RESIDENT");

        assert!(
            mapped_weights_enabled(),
            "an unset environment must map the weight plane: the resident row source is \
             what a boot-time residency pass and every request read"
        );

        std::env::set_var("EMBER_ENGRAM_RESIDENT", "1");
        assert!(
            mapped_weights_enabled(),
            "EMBER_ENGRAM_RESIDENT=1 is an explicit mapping request"
        );

        std::env::set_var("EMBER_ENGRAM_RESIDENT", "0");
        assert!(
            !mapped_weights_enabled(),
            "EMBER_ENGRAM_RESIDENT=0 must force direct reads"
        );

        std::env::remove_var("EMBER_ENGRAM_RESIDENT");
        std::env::set_var("EMBER_ENGRAM_DIRECT", "1");
        assert!(
            !mapped_weights_enabled(),
            "EMBER_ENGRAM_DIRECT=1 must force direct reads"
        );

        std::env::set_var("EMBER_ENGRAM_RESIDENT", "maybe");
        std::env::remove_var("EMBER_ENGRAM_DIRECT");
        assert!(
            !mapped_weights_enabled(),
            "an unrecognized EMBER_ENGRAM_RESIDENT value must not silently map"
        );
        std::env::remove_var("EMBER_ENGRAM_RESIDENT");

        restore_env("EMBER_ENGRAM_DIRECT", direct);
        restore_env("EMBER_ENGRAM_RESIDENT", resident);
    }

    #[test]
    fn repeated_hits_do_not_grow_the_eviction_heap_without_bound() {
        let mut cache = RowCache::new(16);
        cache.insert(1, vec![1], vec![1]);
        for _ in 0..20_000 {
            let _ = cache.get(1);
        }
        assert!(
            cache.evict.len() <= cache.rows.len() * 4 + 4096,
            "heap {} for {} rows",
            cache.evict.len(),
            cache.rows.len()
        );
    }

    #[test]
    fn source_pins_are_visible_and_released_with_the_guard() {
        let mut source = ram_source();
        source.stage(&[1, 2, 3]).expect("stage");
        let pins = source.pin_rows(&[1, 2]);
        assert_eq!(source.pinned_rows(), 2);
        drop(pins);
        assert_eq!(source.pinned_rows(), 0);
    }

    #[test]
    fn adjacent_rows_coalesce_into_one_read() {
        let (mut source, path) = disk_source("coalesce", false);
        source.stage(&[3, 4, 5, 7]).expect("stage");
        // [3,4,5] is one contiguous run; 7 is another: one file read per
        // plane per run.
        assert_eq!(source.stats.reads, 4);
        assert_eq!(source.stats.row_reads, 4);
        // Boundaries: 5 and 7 are not adjacent, 9 and 10 are — three runs.
        let (mut source, path2) = disk_source("coalesce2", false);
        source.stage(&[5, 7, 9, 10]).expect("stage");
        assert_eq!(source.stats.reads, 6, "runs [5], [7], [9,10]");
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&path2).ok();
    }

    /// After the boot's resident pass finishes this mapping, a staging call
    /// must read the mapping, not populate or consult the row cache: the
    /// cache would add a copy per row and the first request's insert per row
    /// on top of a page table the pass already filled.
    ///
    /// This is the failing-before test for FIRST REQUEST 4: on the head before
    /// the fix the pass finishes without marking the mapping, so the second
    /// stage is a cache hit (`cache_hits > 0`) instead of a read.
    #[test]
    fn a_warmed_mapping_stages_without_the_row_cache() {
        let (mut source, path) = mapped_source("warm-bypass", 0);
        let mapped = source.mapped_weights().expect("mapped weights");
        let warm = crate::engram::resident::EngramResidentWarm::new(
            vec![crate::engram::resident::WarmPlane {
                file: path.clone(),
                offset: 0,
                bytes: mapped.len(),
                mapped,
            }],
            crate::engram::resident::WarmPolicy {
                bytes_per_second: 0,
                chunk_bytes: crate::engram::resident::WARM_CHUNK_BYTES,
                page_lock: crate::engram::resident::PageLock::Off,
            },
        );
        let report = warm.run(|_| {});
        assert_eq!(
            report.snapshot.state,
            crate::engram::resident::WarmState::Done,
            "{report:?}"
        );

        let rows = [3u64, 5, 3, 0, 9, 11, 12];
        let (first_weights, first_scales) = source.stage(&rows).expect("first stage");
        source.stats = Default::default();
        let (second_weights, second_scales) = source.stage(&rows).expect("second stage");
        assert_eq!(first_weights, second_weights, "weight bytes and order");
        assert_eq!(first_scales, second_scales, "scale bytes and order");
        assert_eq!(
            source.stats.cache_hits, 0,
            "a populated mapping must not consult the row cache"
        );
        assert!(
            source.stats.row_reads > 0,
            "the stage reads the populated mapping"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The direct populated-mapping path must stage exactly the bytes the
    /// cached path stages: request order, duplicates repeated, and every DEAD
    /// id zero-filled.
    #[test]
    fn a_populated_mapping_stages_the_same_bytes_straight_into_a_slice() {
        let ids = [3i64, 5, 3, 0, 9, -1, 7, 7, 2, -5];
        let mut cached = ram_source();
        let (want_weights, want_scales) = cached.stage_ids(&ids).expect("cached stage");

        let (mut direct, path) = mapped_source("direct-bytes", 0);
        direct
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let mut weights = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        direct
            .stage_ids_into(&ids, &mut weights, &mut scales, &|| false)
            .expect("direct stage");
        assert_eq!(weights, want_weights, "weight bytes and order");
        assert_eq!(scales, want_scales, "scale bytes and order");
        assert_eq!(
            direct.stats.row_reads,
            ids.len() as u64,
            "the direct path reads one row per position"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Four forked readers must produce the same request-order bytes as the
    /// sequential direct path, including duplicate rows and DEAD positions.
    #[test]
    fn a_split_stage_matches_the_sequential_direct_stage() {
        let ids: Vec<i64> = (0..10_000)
            .map(|index| {
                if index % 97 == 0 {
                    -1
                } else {
                    ((index * 37) % 32) as i64
                }
            })
            .collect();
        let (mut sequential, sequential_path) = mapped_source("split-seq", 0);
        sequential
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let (want_weights, want_scales) = sequential.stage_ids(&ids).expect("sequential");

        let (mut split, split_path) = mapped_source("split-par", 0);
        split
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let mut weights = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        split
            .stage_ids_parallel_into(&ids, &mut weights, &mut scales, 4, &|| false)
            .expect("split stage");
        assert_eq!(weights, want_weights, "weight bytes and order");
        assert_eq!(scales, want_scales, "scale bytes and order");
        assert_eq!(
            split.stats.row_reads, sequential.stats.row_reads,
            "the split and sequential paths report the same row count"
        );
        std::fs::remove_file(&sequential_path).ok();
        std::fs::remove_file(&split_path).ok();
    }

    /// A stop lands at the next 4 MiB chunk of the direct path too, so a SIGINT
    /// drain is not held by the whole gather.
    #[test]
    fn a_stopped_direct_stage_returns_at_its_next_chunk() {
        let (mut source, path) = mapped_source("direct-stop", 0);
        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let ids = vec![1i64; 300_000];
        let mut weights = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        let calls = std::cell::Cell::new(0u32);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        let error = source
            .stage_ids_into(&ids, &mut weights, &mut scales, &stop)
            .expect_err("the second chunk must stop");
        assert!(error.to_string().contains("gather stopped"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    /// A destination shorter than the requested rows is refused before any
    /// row is read: the frame it names would otherwise be overwritten with a
    /// stale tail.
    #[test]
    fn a_short_stage_destination_is_refused() {
        let (mut source, path) = mapped_source("short-dest", 0);
        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let ids = [1i64, 2, 3];
        let mut weights = vec![0u8; 2 * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        let error = source
            .stage_ids_into(&ids, &mut weights, &mut scales, &|| false)
            .expect_err("a short destination");
        assert!(error.to_string().contains("stage destination"), "{error}");
        assert_eq!(source.stats.row_reads, 0, "no row was read");
        std::fs::remove_file(&path).ok();
    }

    /// A mapping the resident pass has not finished keeps the cache: a hit
    /// there still avoids the page fault the pass has not paid.
    #[test]
    fn a_cold_mapping_still_uses_the_row_cache() {
        let (mut source, path) = mapped_source("cold-cache", 0);
        let rows = [3u64, 5, 3, 0, 9, 11, 12];
        source.stage(&rows).expect("first stage");
        assert_eq!(source.stats.cache_hits, 0);
        source.stage(&rows).expect("second stage");
        assert_eq!(
            source.stats.cache_hits, 7,
            "an unpopulated mapping must keep the row cache"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The path that consults the cache and the path that reads a populated
    /// mapping must stage identical bytes: duplicates and out-of-order rows,
    /// a window longer than one `STAGE_CHUNK_BYTES` read, a scattered window,
    /// and both ends of both planes.
    #[test]
    fn cached_and_populated_mapping_paths_stage_identical_bytes() {
        const WIDE_ROWS: u64 = 20_000;
        const WIDE_WEIGHT_ROW: u64 = 256;
        const WIDE_SCALE_ROW: u64 = 8;
        const PADDING: usize = 7;
        let (path, weights, scales) = write_wide_planes_file(
            "cross-path",
            WIDE_ROWS,
            WIDE_WEIGHT_ROW,
            WIDE_SCALE_ROW,
            PADDING,
        );
        let file_bytes = std::fs::read(&path).expect("read planes");
        let mut source = RowSource::mapped(
            1,
            WIDE_ROWS,
            WIDE_WEIGHT_ROW,
            WIDE_SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");
        let windows = [
            vec![3u64, 5, 3, 0, 9, 11, 12],
            (0..WIDE_ROWS).collect::<Vec<_>>(),
            (0..4_000u64)
                .map(|index| (index * 7_919) % WIDE_ROWS)
                .collect::<Vec<_>>(),
            vec![WIDE_ROWS - 1, WIDE_ROWS - 2, WIDE_ROWS / 2, 0, 1],
        ];
        let cached: Vec<_> = windows
            .iter()
            .map(|window| source.stage(window).expect("cached stage"))
            .collect();
        source.stats = Default::default();
        source.stage(&windows[0]).expect("cached repeat");
        assert!(
            source.stats.cache_hits > 0,
            "the cold path must populate the row cache"
        );

        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        source.stats = Default::default();
        for (window, (want_weights, want_scales)) in windows.iter().zip(&cached) {
            let (got_weights, got_scales) = source.stage(window).expect("populated stage");
            assert_eq!(&got_weights, want_weights, "weight bytes and order");
            assert_eq!(&got_scales, want_scales, "scale bytes and order");
        }
        assert_eq!(
            source.stats.cache_hits, 0,
            "the populated path must bypass the row cache"
        );

        // The independent file bytes at both ends, so a cross-plane read is
        // visible as a mismatch rather than as a matching repeat.
        let (weights, scales) = source.stage(&[WIDE_ROWS - 1, 0]).expect("boundary stage");
        let last_weight = PADDING + (WIDE_ROWS as usize - 1) * WIDE_WEIGHT_ROW as usize;
        assert_eq!(
            &weights[..WIDE_WEIGHT_ROW as usize],
            &file_bytes[last_weight..last_weight + WIDE_WEIGHT_ROW as usize],
            "the table's last weight row"
        );
        assert_eq!(
            &weights[WIDE_WEIGHT_ROW as usize..],
            &file_bytes[PADDING..PADDING + WIDE_WEIGHT_ROW as usize],
            "row 0 is the first weight-plane row"
        );
        let scales_start = PADDING + WIDE_ROWS as usize * WIDE_WEIGHT_ROW as usize;
        let last_scale = scales_start + (WIDE_ROWS as usize - 1) * WIDE_SCALE_ROW as usize;
        assert_eq!(
            &scales[..WIDE_SCALE_ROW as usize],
            &file_bytes[last_scale..last_scale + WIDE_SCALE_ROW as usize],
            "the table's last scale row"
        );
        assert_eq!(
            &scales[WIDE_SCALE_ROW as usize..],
            &file_bytes[scales_start..scales_start + WIDE_SCALE_ROW as usize],
            "row 0 is the first scale-plane row"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A request that ran mid-pass fills the cache; the first populated stage
    /// releases the unpinned rows but keeps a pin an in-flight gather owns.
    #[test]
    fn a_populated_stage_keeps_a_mid_pass_pin() {
        let (mut source, path) = mapped_source("mid-pass-pin", 0);
        let rows = [3u64, 5, 3, 0, 9, 11, 12];
        source.stage(&rows).expect("mid-pass stage");
        let pins = source.pin_rows(&[3, 5]);
        assert_eq!(source.pinned_rows(), 2);
        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        source.stage(&[3, 5, 7]).expect("populated stage");
        assert_eq!(
            source.pinned_rows(),
            2,
            "a pin survives the populated stage"
        );
        drop(pins);
        assert_eq!(source.pinned_rows(), 0);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cache_hits_across_calls_and_keeps_a_prompt_working_set() {
        let mut source = ram_source();
        source.stage(&[1, 2, 3, 4]).expect("stage");
        assert_eq!(source.stats.cache_hits, 0);
        let stats = source.stats;
        source.stage(&[1, 2, 3, 4]).expect("stage");
        assert_eq!(source.stats.cache_hits, 4);
        assert_eq!(source.stats.reads, stats.reads, "no new I/O");
        // Rows survive other inserts: a prompt's ~10k-row working set must not
        // be evicted by the few rows of the next lane.
        source.stage(&[5, 6, 7, 8]).expect("stage");
        let stats = source.stats;
        source.stats = Default::default();
        source.stage(&[1, 2, 3, 4, 5]).expect("stage");
        assert_eq!(source.stats.cache_hits, 5, "the first working set survived");
        assert_eq!(source.stats.reads, stats.reads, "still no new I/O");
    }

    #[test]
    fn disk_source_preads_and_refuses_short_reads() {
        let dir = std::env::temp_dir().join(format!("engram-src-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file[..file.len() - 1]).expect("write truncated planes");

        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open");
        let mut source = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("disk source");
        // The last scale row is one byte short: reading it must refuse.
        let error = source.stage(&[ROWS - 1]).expect_err("short read");
        let message = error.to_string();
        assert!(
            message.contains("short read") || message.contains("exceeds its"),
            "{message}"
        );
        // Every other row still reads positionally, byte-equal to the RAM
        // source's output.
        let (disk_weights, _) = source.stage(&[0, 4, 4]).expect("stage");
        let mut ram = ram_source();
        let (ram_weights, _) = ram.stage(&[0, 4, 4]).expect("stage");
        assert_eq!(disk_weights, ram_weights);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn resident_scales_never_touch_the_disk_plane() {
        let dir = std::env::temp_dir().join(format!("engram-res-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write planes");
        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open");
        let mut source = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("disk source");
        source.make_scales_resident().expect("resident scales");
        source.stats = Default::default();
        let (_, disk_scales) = source.stage(&[2, 6]).expect("stage");
        // Only the weights plane was read: rows 2 and 6 are two runs, so two
        // file reads total — the resident scales plane contributed none.
        assert_eq!(source.stats.reads, 2);
        let mut ram = ram_source();
        let (_, ram_scales) = ram.stage(&[2, 6]).expect("stage");
        assert_eq!(disk_scales, ram_scales);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn hugepage_scales_gather_the_same_bytes() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        let previous = std::env::var_os("EMBER_ENGRAM_SCALES_HUGETLB");

        // The control: the switch off, the heap copy every boot takes today.
        std::env::remove_var("EMBER_ENGRAM_SCALES_HUGETLB");
        let (mut heap, heap_path) = disk_source("huge-off", false);
        heap.make_scales_resident().expect("4 KiB resident scales");
        let rows = [7u64, 2, 31, 2, 0];
        let (heap_weights, heap_scales) = heap.stage(&rows).expect("4 KiB stage");

        // The arm: huge pages when this host's pool can serve one 2 MiB page,
        // the identical heap fallback when it cannot. The bytes below must
        // match either way; a host with a pool runs the `MAP_HUGETLB` arm.
        std::env::set_var("EMBER_ENGRAM_SCALES_HUGETLB", "1");
        let (mut huge, huge_path) = disk_source("huge-on", false);
        huge.make_scales_resident().expect("resident scales");
        restore_env("EMBER_ENGRAM_SCALES_HUGETLB", previous);
        let (huge_weights, huge_scales) = huge.stage(&rows).expect("huge stage");

        assert_eq!(huge_weights, heap_weights, "weight bytes");
        assert_eq!(huge_scales, heap_scales, "the same scale bytes, gathered");
        assert!(
            huge.scales_huge_bytes() == 0 || huge.scales_huge_bytes() == ROWS * SCALE_ROW,
            "a huge scales plane reports its own length, not a rounded page"
        );
        std::fs::remove_file(&heap_path).ok();
        std::fs::remove_file(&huge_path).ok();
    }

    #[test]
    fn huge_plane_rounds_the_length_and_reads_back_every_byte() {
        // A plain anonymous mapping: the hugepage flag pair is the only part
        // of this constructor a host without a pool cannot exercise, and the
        // C arm of the same `mmap` ran on the host that has one.
        let len = 3 * page_size() as usize + 7;
        let mut plane = HugePlane::with_flags(len, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS)
            .expect("plain anonymous mapping");
        assert_eq!(plane.len(), len, "the plane, not the rounded mapping");
        for (at, byte) in plane.as_mut_slice().iter_mut().enumerate() {
            *byte = at as u8;
        }
        let expected: Vec<u8> = (0..len).map(|at| at as u8).collect();
        assert_eq!(&plane[..], expected.as_slice());
        assert_eq!(plane[len - 1], (len - 1) as u8, "the last plane byte");
    }

    #[test]
    fn scales_hugetlb_switch_is_off_unless_named_on() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        let previous = std::env::var_os("EMBER_ENGRAM_SCALES_HUGETLB");
        let off: [Option<&str>; 6] = [
            None,
            Some("0"),
            Some("off"),
            Some("false"),
            Some("yes please"),
            Some(""),
        ];
        for value in off {
            match value {
                Some(value) => std::env::set_var("EMBER_ENGRAM_SCALES_HUGETLB", value),
                None => std::env::remove_var("EMBER_ENGRAM_SCALES_HUGETLB"),
            }
            assert!(!scales_hugetlb_enabled(), "{value:?} must stay off");
        }
        for value in ["1", "on", "true", "TRUE", " yes "] {
            std::env::set_var("EMBER_ENGRAM_SCALES_HUGETLB", value);
            assert!(scales_hugetlb_enabled(), "{value:?} must turn it on");
        }
        restore_env("EMBER_ENGRAM_SCALES_HUGETLB", previous);
    }

    /// A larger disk fixture for the pool: 96 rows, 32 B weights and 4 B
    /// scales, with a row-dependent pattern so byte equality identifies rows.
    const POOL_ROWS: u64 = 96;
    const POOL_WEIGHT_ROW: u64 = 32;
    const POOL_SCALE_ROW: u64 = 4;

    fn pool_pattern_planes() -> (Vec<u8>, Vec<u8>) {
        let mut weights = Vec::with_capacity((POOL_ROWS * POOL_WEIGHT_ROW) as usize);
        let mut scales = Vec::with_capacity((POOL_ROWS * POOL_SCALE_ROW) as usize);
        for row in 0..POOL_ROWS {
            for column in 0..POOL_WEIGHT_ROW {
                weights.push((row as u8).wrapping_mul(37).wrapping_add(column as u8));
            }
            for column in 0..POOL_SCALE_ROW {
                scales.push((row as u8) ^ 0xa5 ^ column as u8);
            }
        }
        (weights, scales)
    }

    /// A disk source over the pool fixture's two planes.
    fn pool_disk_source(name: &str) -> (RowSource, std::path::PathBuf) {
        let path =
            std::env::temp_dir().join(format!("engram-pool-{name}-{}.bin", std::process::id()));
        let (weights, scales) = pool_pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write pool planes");
        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open pool planes");
        let source = RowSource::disk(
            3,
            POOL_ROWS,
            POOL_WEIGHT_ROW,
            POOL_SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("pool disk source");
        (source, path)
    }

    /// A deterministic shuffle of the fixture's rows with duplicates injected,
    /// so the request has many coalesced runs and repeated rows.
    fn pooled_request() -> Vec<u64> {
        let mut rows: Vec<u64> = (0..POOL_ROWS).collect();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for index in (1..rows.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let swap = ((state >> 33) as usize) % (index + 1);
            rows.swap(index, swap);
        }
        rows.truncate(48);
        rows.extend_from_slice(&[7, 7, 41, 95, 0, 95]);
        rows
    }

    #[test]
    fn pooled_reads_match_sequential_bytes_and_stats() {
        let rows = pooled_request();
        let (mut sequential, sequential_path) = pool_disk_source("seq");
        let (sequential_weights, sequential_scales) =
            sequential.stage(&rows).expect("sequential stage");
        let (mut pooled, pooled_path) = pool_disk_source("pool");
        let pool = RowReadPool::new(&pooled, 4).expect("pool");
        assert_eq!(pool.workers(), 4);

        let (weights, scales) = pooled.stage_pooled(&rows, &pool).expect("pooled stage");
        assert_eq!(weights, sequential_weights, "weight bytes");
        assert_eq!(scales, sequential_scales, "scale bytes");
        assert_eq!(pooled.stats.row_reads, sequential.stats.row_reads);
        assert_eq!(pooled.stats.bytes_read, sequential.stats.bytes_read);
        assert_eq!(pooled.stats.reads, sequential.stats.reads);

        // Every row is now cached: a second pooled call issues no read and is
        // still byte-equal.
        let before = pooled.stats;
        let (again_weights, again_scales) = pooled
            .stage_pooled(&rows, &pool)
            .expect("second pooled stage");
        assert_eq!(again_weights, sequential_weights);
        assert_eq!(again_scales, sequential_scales);
        assert_eq!(pooled.stats.reads, before.reads, "no new file reads");
        assert_eq!(pooled.stats.row_reads, before.row_reads, "no new row reads");
        assert_eq!(pooled.stats.bytes_read, before.bytes_read, "no new bytes");
        assert!(pooled.stats.cache_hits > before.cache_hits);

        drop(pool);
        std::fs::remove_file(&sequential_path).ok();
        std::fs::remove_file(&pooled_path).ok();
    }

    #[test]
    fn pooled_single_row_request_uses_the_sequential_path() {
        let (mut sequential, sequential_path) = pool_disk_source("seq-one");
        let (sequential_weights, sequential_scales) =
            sequential.stage(&[41]).expect("sequential stage");
        let (mut pooled, pooled_path) = pool_disk_source("pool-one");
        let pool = RowReadPool::new(&pooled, 4).expect("pool");
        let (weights, scales) = pooled.stage_pooled(&[41], &pool).expect("pooled stage");
        assert_eq!(weights, sequential_weights);
        assert_eq!(scales, sequential_scales);
        assert_eq!(pooled.stats.reads, sequential.stats.reads);
        assert_eq!(pooled.stats.row_reads, sequential.stats.row_reads);
        assert_eq!(pooled.stats.bytes_read, sequential.stats.bytes_read);
        drop(pool);
        std::fs::remove_file(&sequential_path).ok();
        std::fs::remove_file(&pooled_path).ok();
    }
}
