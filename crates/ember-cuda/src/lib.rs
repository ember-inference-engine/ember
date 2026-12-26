//! A thin, explicit CUDA-driver bridge.
//!
//! Flare's loader is not magical: it reserves three virtual ranges, maps every
//! allocation at its declared address, copies the stored extents, and then
//! registers 2 658 cubins. This module does exactly those four things, with no
//! abstraction that could hide an address.
//!
//! The `cuda` feature gates the real driver; without it the crate still builds
//! (and the CLI prints what it *would* do), so the project stays buildable on a
//! machine without a GPU.

// The driver bindings mirror CUDA's own signatures, which are wide.
#![allow(clippy::too_many_arguments)]

use ember_core::manifest::{CudaContext, Directory};
use ember_core::{LoadPlan, LoadSchedule, Package};
use std::ptr::NonNull;
use std::sync::Arc;
#[cfg(any(feature = "cuda", test))]
use std::sync::{Condvar, Mutex};
use std::time::Duration;

pub const GIB: u64 = 1 << 30;

/// Monotonic identifier assigned to each constructed [`Cuda`] context so
/// host-side device-buffer shadows never alias a recreated context that maps
/// the same virtual addresses.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn next_cuda_instance_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The host page size `mmap` and `cuMemHostRegister` round to. `sysconf` is
/// thread-safe and reads no caller memory; a platform that cannot report it
/// gets the 4 KiB CUDA host-registration granularity.
#[cfg(feature = "cuda")]
fn host_page_size() -> u64 {
    #[cfg(unix)]
    {
        // SAFETY: `_SC_PAGESIZE` is a valid sysconf name and takes no pointer.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if size > 0 {
            size as u64
        } else {
            4096
        }
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// The `CUDA_MEMSET_NODE_PARAMS` fields of one graph memset node, except the
/// destination (which the caller resolves from the package's allocation).
///
/// The six signed `Memset` fields are a parameter block, not a value/count
/// pair: the official runtime passes `pitch`, `value`, `element_size`, `width`
/// and `height` through unchanged
/// (`helios/src/runtime_package/mod.rs:885-911`). Kept outside the `cuda`
/// feature so the mapping is a CPU test.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemsetParams {
    pub pitch: u64,
    pub value: u32,
    pub element_size: u32,
    pub width: u64,
    pub height: u64,
}

/// Staging slots the upload pipeline allocates by default.
const DEFAULT_UPLOAD_SLOTS: usize = 4;
const MIN_UPLOAD_SLOTS: usize = 2;
const MAX_UPLOAD_SLOTS: usize = 16;

/// Environment switch that makes Ember safe to run under a CUDA profiler.
///
/// It owns both halves of that job, and both are off unless it is set:
///
/// * **One graph build at a time.** A `--gpus` world runs one rank thread per
///   device, each with its own CUDA context, and each rank builds its own
///   executables. Under `nsys --cuda-graph-trace=node` those concurrent builds
///   fault inside CUPTI's own node bookkeeping before `/health`
///   (`ember#603`), so the whole build of one graph — create, add nodes, add
///   edges, instantiate — takes one process-wide gate and only one rank builds
///   at a time.
/// * **A stop the profiler survives.** A SIGINT stop normally ends in
///   `_exit(0)`, which runs no atexit handler, and nsys/CUPTI flush their
///   activity buffers from one; the default stop therefore truncates a trace.
///   With this switch the completed stop leaves through the process's normal
///   exit and gives the flush [`PROFILER_SAFE_DEFAULT_FLUSH`] before the
///   forced `_exit(0)` (`ember-cli`'s `serve::shutdown::flush_exit`).
///
/// A value of 2 or more is the flush bound in seconds:
/// `EMBER_PROFILER_SAFE=60` is on with a 60 s bound. The historical `1`, and
/// any other non-zero word (`on`, `true`, a misspelling), is on with the
/// default. Unset, empty, or `0` takes no gate and keeps `_exit(0)`: the
/// shipped driver-call and exit sequence, unchanged.
///
/// Removal condition: CUPTI tolerating concurrent
/// `cuGraphInstantiate` from several rank threads — re-test by booting at
/// `--cuda-graph-trace=node` with this switch unset and checking that every
/// instantiation completes and `/health` is reached — and a complete trace no
/// longer needing the normal exit. The bounds and the re-test are written up in
/// `docs/638-profiling-with-nsight-systems.md`.
pub const PROFILER_SAFE_ENV: &str = "EMBER_PROFILER_SAFE";

/// How long a profiler-safe stop lets the CUPTI flush run by default.
///
/// The 17 Nov trace buffered 658,635 events for the whole run and the flush
/// did not return in 3 s; the trace held 2 graph launches against 644 round
/// lines (`ember#603` c32932). A 10 s request window alone produced 0.66 M
/// events, so a 60 s window is about 4 M: at the measured >3 s for 0.66 M, a
/// linear flush is >18 s. 300 s leaves more than a 16× margin over that floor
/// while still bounding a wedged flush.
pub const PROFILER_SAFE_DEFAULT_FLUSH: Duration = Duration::from_secs(300);

/// The profiler-safe flush bound, or `None` when [`PROFILER_SAFE_ENV`] is off.
///
/// One switch carries both the on/off state and the bound: `1` (the historical
/// on spelling) keeps [`PROFILER_SAFE_DEFAULT_FLUSH`], an integer of 2 or more
/// is that many seconds, any other non-zero value is the default, and
/// unset/empty/`0` is off. A misspelled number keeps the old on-default
/// behavior instead of silently disabling the profiler path.
pub fn profiler_safe_flush_bound() -> Option<Duration> {
    profiler_safe_flush_from(std::env::var(PROFILER_SAFE_ENV).ok().as_deref())
}

fn profiler_safe_flush_from(raw: Option<&str>) -> Option<Duration> {
    let raw = raw?.trim();
    if raw.is_empty() || raw == "0" {
        return None;
    }
    match raw.parse::<u64>() {
        Ok(0) => None,
        Ok(1) => Some(PROFILER_SAFE_DEFAULT_FLUSH),
        Ok(seconds) => Some(Duration::from_secs(seconds)),
        Err(_) => Some(PROFILER_SAFE_DEFAULT_FLUSH),
    }
}

/// Whether [`PROFILER_SAFE_ENV`] is on. The bound is
/// [`profiler_safe_flush_bound`]; this is the graph gate's half of the one
/// switch.
pub fn profiler_safe_enabled() -> bool {
    profiler_safe_flush_bound().is_some()
}

/// The one process-wide graph-build gate: `busy` plus a condition variable.
/// The `--gpus` world's ranks are threads of one process, so one static covers
/// the whole world. Only the real context and the switch's own tests use it.
#[cfg(any(feature = "cuda", test))]
static SERIAL_GRAPH_BUILD: std::sync::LazyLock<(Mutex<bool>, Condvar)> =
    std::sync::LazyLock::new(|| (Mutex::new(false), Condvar::new()));

/// Held from `graph_create` through `graph_instantiate*` when
/// [`PROFILER_SAFE_ENV`] is on. Dropping it admits the next builder; an
/// off-path guard is `None` and holds nothing.
#[cfg(any(feature = "cuda", test))]
struct SerialGraphBuild {
    /// Whether this guard owns the process-wide gate (false off the switch).
    held: bool,
}

#[cfg(any(feature = "cuda", test))]
impl Drop for SerialGraphBuild {
    fn drop(&mut self) {
        if !self.held {
            return;
        }
        let (busy, released) = &*SERIAL_GRAPH_BUILD;
        *busy.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = false;
        // One waiter at a time enters; notify_one leaves the others parked
        // until this builder's successor releases the gate.
        released.notify_one();
    }
}

/// Take the process-wide graph-build gate when [`PROFILER_SAFE_ENV`] is set;
/// unset, empty and `0` return `None` and take no gate.
///
/// The guard is held from `cuGraphCreate` through `cuGraphInstantiate*`: CUPTI's
/// node-level trace hooks every `cuGraphCreate`, `cuGraphAdd*` and
/// `cuGraphAddDependencies*` call in that window. The real context stores the
/// guard (`Cuda::serial_build`), so a build that fails or panics before
/// instantiate leaves it in that context: the same context's next `graph_create`
/// releases it first, and `graph_destroy` releases it too. A ladder rollback
/// keeps its rungs lazy, so the first-use build releases the guard at that
/// create; a fatal build error aborts the world instead (`serve/boot.rs`), and
/// the stop's watchdog bounds a rank that never builds again. A poisoned gate
/// mutex is recovered rather than deadlocking the boot.
#[cfg(feature = "cuda")]
fn serial_graph_build_guard() -> Option<SerialGraphBuild> {
    serial_graph_build_guard_with(profiler_safe_enabled())
}

#[cfg(any(feature = "cuda", test))]
fn serial_graph_build_guard_with(enabled: bool) -> Option<SerialGraphBuild> {
    if !enabled {
        return None;
    }
    let (busy, released) = &*SERIAL_GRAPH_BUILD;
    let mut waiting = busy.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    while *waiting {
        #[cfg(test)]
        wait_observer::parking();
        waiting = released
            .wait(waiting)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
    *waiting = true;
    Some(SerialGraphBuild { held: true })
}

/// Which launch behaviour a boot runs.
///
/// Captured kernel-node attributes are applied, and
/// `cuGraphInstantiateWithFlags`/`cuStreamCreate` receive `0x1`; see docs/196
/// and docs/183.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchFlags {
    Current,
}

impl LaunchFlags {
    /// Argument to `cuGraphInstantiateWithFlags`.
    ///
    /// The driver's `flags` parameter is `c_ulonglong`, so this returns `u64`;
    /// returning `u32` fails the CUDA-feature build at the call site.
    pub fn graph_instantiate_flags(self) -> u64 {
        0x1 // CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    }

    /// Argument to `cuStreamCreate`.
    pub fn stream_create_flags(self) -> u32 {
        0x1 // CU_STREAM_NON_BLOCKING
    }

    /// One boot-receipt line naming the active position and its effects.
    pub fn receipt(self) -> &'static str {
        "current (attributes applied; instantiate 0x1; stream 0x1)"
    }
}

/// The boot's launch behaviour.
pub fn launch_flags() -> anyhow::Result<LaunchFlags> {
    Ok(LaunchFlags::Current)
}

/// Staging slots the upload pipeline allocates, clamped to a sane range.
fn upload_slot_count() -> usize {
    DEFAULT_UPLOAD_SLOTS.clamp(MIN_UPLOAD_SLOTS, MAX_UPLOAD_SLOTS)
}

/// Refuse a chunk size that would make the upload loop spin forever.
fn validate_upload_chunk(chunk: usize) -> anyhow::Result<()> {
    if chunk == 0 {
        anyhow::bail!("upload chunk size must be nonzero");
    }
    Ok(())
}

/// Pick the slot to fill next.
///
/// Prefers the first slot at or after `cursor` that has no device copy in
/// flight; when every slot is busy it returns `cursor`, which is the oldest
/// one because the cursor advances round-robin. The caller synchronises that
/// slot's dedicated stream before refilling it.
fn next_free_slot(pending: &[bool], cursor: usize) -> usize {
    let n = pending.len();
    debug_assert!(n > 0);
    let start = cursor % n;
    for offset in 0..n {
        let slot = (start + offset) % n;
        if !pending[slot] {
            return slot;
        }
    }
    start
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub total_memory: u64,
    pub free_memory: u64,
    pub cc_major: i32,
    pub cc_minor: i32,
}

impl DeviceInfo {
    pub fn is_sm120(&self) -> bool {
        self.cc_major == 12 && self.cc_minor == 0
    }
}

/// Maximum entries submitted in one native `cuMemcpyBatchAsync_v2` call.
pub const BATCH_COPY_MAX_ENTRIES: usize = 256;

mod htod_batch;
mod htod_batch_raw;

mod launch_limits;
pub use launch_limits::{FunctionLimits, LaunchLimits};

mod stall;
pub use stall::{poll_within, PollEnd, StreamStall};

mod launch_gate;
pub use launch_gate::{LaunchGate, LaunchGateError, LaunchIdentity};

mod spin;
pub use spin::SpinBudget;

/// Transparent hugepage granularity on Linux (2 MiB PMD).
pub const HUGE_PAGE_BYTES: usize = 2 << 20;

/// Minimum `Pinned::new_mapped` allocation size that uses 2 MiB-aligned Linux
/// anonymous `mmap` + `MADV_HUGEPAGE` + `cuMemHostRegister_v2` instead of
/// 4 KiB-paged `cuMemHostAlloc`.
pub const LARGE_MAPPED_PIN_THRESHOLD: usize = 64 << 20;

/// Host-allocated, NUMA-local, 2 MiB THP-hinted slab ready to be registered
/// into a CUDA context with [`PreparedHostSlab::register_mapped`].
///
/// Splitting allocation + first-touch from CUDA registration lets background
/// pinners fault and zero-initialize multi-gigabyte host buffers **outside**
/// `with_context_on_this_thread` and outside any CUDA context or mutex lock,
/// then hold the context only for the brief `cuMemHostRegister_v2` call.
pub struct PreparedHostSlab {
    #[cfg(target_os = "linux")]
    ptr: *mut u8,
    #[cfg(target_os = "linux")]
    len: usize,
    #[cfg(target_os = "linux")]
    map_len: usize,
    #[cfg(not(target_os = "linux"))]
    buf: Vec<u8>,
}

// SAFETY: `PreparedHostSlab` uniquely owns its anonymous mapping (or `Vec<u8>`
// on non-Linux); moving it between threads transfers unique ownership of the
// backing region and `Drop` unmaps it exactly once.
unsafe impl Send for PreparedHostSlab {}

#[cfg(target_os = "linux")]
const HOST_SLAB_PAGE_SIZE: usize = 4096;

/// Minimum per-worker stripe size before [`populate_thp_range`] splits
/// first-touch faulting across scoped threads (16 MiB = 8 huge pages).
#[cfg(target_os = "linux")]
const POPULATE_STRIPE_MIN_BYTES: usize = 16 << 20;

/// Process-wide worker budget shared across concurrent [`populate_thp_range`]
/// callers (`8 / active`). Linux 6.4+ faults anonymous pages lock-free of
/// `mmap_lock` via per-VMA locks, while order-9 (`2 MiB`) THP allocation takes
/// the per-zone buddy spinlock (`zone->lock`): 8 total workers saturates host
/// memory bandwidth on both 1-rank (`8` workers/rank) and 4-rank (`2`
/// workers/rank) boots without spinlock thrashing.
#[cfg(target_os = "linux")]
const POPULATE_TOTAL_WORKERS: usize = 8;

/// Number of threads currently inside [`populate_thp_range`]. When multiple
/// rank pinners run concurrently (`>= 2`), each rank populates inline (`1`
/// worker) so total THP fault concurrency stays bounded by the rank count
/// rather than multiplying spinlock contention on `zone->lock`.
#[cfg(target_os = "linux")]
static ACTIVE_THP_POPULATORS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(target_os = "linux")]
struct ActivePopulatorGuard;

#[cfg(target_os = "linux")]
impl ActivePopulatorGuard {
    fn enter() -> (Self, usize) {
        let active = ACTIVE_THP_POPULATORS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        (Self, active)
    }
}

#[cfg(target_os = "linux")]
impl Drop for ActivePopulatorGuard {
    fn drop(&mut self) {
        ACTIVE_THP_POPULATORS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

#[cfg(target_os = "linux")]
fn host_slab_align_and_map_len(len: usize) -> anyhow::Result<(usize, usize)> {
    let align = if len >= HUGE_PAGE_BYTES {
        HUGE_PAGE_BYTES
    } else {
        HOST_SLAB_PAGE_SIZE
    };
    let min_len = len.max(1);
    let map_len = min_len
        .checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or_else(|| anyhow::anyhow!("THP host slab length {len} overflows usize"))?;
    Ok((align, map_len))
}

/// Reserve a single 2 MiB-aligned anonymous mapping of `map_len` bytes
/// (must be a non-zero multiple of `HUGE_PAGE_BYTES`) with `MADV_HUGEPAGE`,
/// trimming unaligned lead/tail pages once.
#[cfg(target_os = "linux")]
fn map_aligned_thp_region(map_len: usize) -> anyhow::Result<*mut u8> {
    debug_assert!(map_len > 0 && map_len.is_multiple_of(HUGE_PAGE_BYTES));
    let reserve_len = map_len.checked_add(HUGE_PAGE_BYTES).ok_or_else(|| {
        anyhow::anyhow!("THP host slab reservation for {map_len} B overflows usize")
    })?;
    // SAFETY: `mmap` with `MAP_PRIVATE | MAP_ANONYMOUS` and `fd = -1` creates
    // a fresh anonymous mapping of `reserve_len` non-zero bytes and returns
    // either a valid mapping address or `MAP_FAILED`.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            reserve_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        anyhow::bail!(
            "anonymous mmap({reserve_len} B) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    let raw_addr = raw as usize;
    let aligned_addr = (raw_addr + HUGE_PAGE_BYTES - 1) & !(HUGE_PAGE_BYTES - 1);
    let lead = aligned_addr - raw_addr;
    if lead > 0 {
        // SAFETY: `[raw, raw + lead)` is a page-aligned prefix of the fresh
        // anonymous mapping just returned by `mmap`.
        unsafe {
            let _ = libc::munmap(raw, lead);
        }
    }
    let tail_start = aligned_addr + map_len;
    let tail_end = raw_addr + reserve_len;
    let tail = tail_end - tail_start;
    if tail > 0 {
        // SAFETY: `[tail_start, tail_end)` is a page-aligned suffix of the
        // fresh anonymous mapping just returned by `mmap`.
        unsafe {
            let _ = libc::munmap(tail_start as *mut libc::c_void, tail);
        }
    }
    let aligned = aligned_addr as *mut u8;
    // SAFETY: `[aligned, aligned + map_len)` is the live 2 MiB-aligned
    // anonymous mapping retained above; `MADV_HUGEPAGE` is advisory.
    unsafe {
        let _ = libc::madvise(aligned.cast(), map_len, libc::MADV_HUGEPAGE);
    }
    Ok(aligned)
}

/// Fault and zero-initialize `[addr, addr + len)` on the calling thread's NUMA
/// node via direct 4 KiB first-touch stores (taking Linux's lock-free per-VMA
/// fault path rather than `MADV_POPULATE_WRITE`'s process-wide `mmap_read_lock`,
/// while still touching every 4 KiB page on THP fallback). When `collapse_thp`
/// is set, runs best-effort `MADV_COLLAPSE` (Linux 6.1+) on this stripe before
/// CUDA locks the pages.
///
/// # Safety
/// `[addr, addr + len)` must be a live, page-aligned, writable anonymous
/// mapping uniquely owned by the caller for the duration of this call, and if
/// `collapse_thp` is true, both `addr` and `len` must be 2 MiB-aligned.
#[cfg(target_os = "linux")]
unsafe fn populate_thp_stripe(addr: usize, len: usize, collapse_thp: bool) {
    if len == 0 {
        return;
    }
    let ptr = addr as *mut u8;
    // First-touch every 4 KiB page on this worker thread (which inherits the
    // rank thread's NUMA CPU affinity) so physical pages land on the caller's
    // NUMA node before CUDA pins them. Under THP, byte 0 of each 2 MiB block
    // faults the entire hugepage under Linux's per-VMA lock; the remaining 511
    // stores stay in L1 cache and still cover any 4 KiB fallback.
    let mut off = 0usize;
    while off < len {
        // SAFETY: `off < len` lies strictly inside `[ptr, ptr + len)` uniquely
        // owned for the duration of this call.
        unsafe {
            std::ptr::write_volatile(ptr.add(off), 0u8);
        }
        off += HOST_SLAB_PAGE_SIZE;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if collapse_thp {
        // Best-effort synchronous collapse into hardware 2 MiB pages
        // (Linux 6.1+) BEFORE `cuMemHostRegister_v2` pins the pages; once CUDA
        // locks 4 KiB pages, `khugepaged` can no longer collapse them. On
        // already-PMD-mapped hugepages the kernel skips each PMD in O(1);
        // older kernels return EINVAL and keep the `MADV_HUGEPAGE` mapping.
        const MADV_COLLAPSE: libc::c_int = 25;
        // SAFETY: Caller guarantees `[ptr, ptr + len)` is a live 2 MiB-aligned,
        // 2 MiB-multiple anonymous mapping uniquely owned here; `MADV_COLLAPSE`
        // is advisory.
        unsafe {
            let _ = libc::madvise(ptr.cast(), len, MADV_COLLAPSE);
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = collapse_thp;
}

/// Fault `[ptr, ptr + map_len)` across scoped threads inheriting the caller's
/// NUMA CPU affinity mask, dividing [`POPULATE_TOTAL_WORKERS`] across active
/// concurrent callers.
///
/// # Safety
/// `[ptr, ptr + map_len)` must be a live, `align`-aligned writable anonymous
/// mapping of `map_len` (an `align`-multiple) bytes uniquely owned here.
#[cfg(target_os = "linux")]
unsafe fn populate_thp_range(ptr: *mut u8, map_len: usize, align: usize) {
    let (_guard, active) = ActivePopulatorGuard::enter();
    let collapse_thp = align == HUGE_PAGE_BYTES;
    let base = ptr as usize;
    let max_cpus = std::thread::available_parallelism().map_or(1, usize::from);
    let share = (POPULATE_TOTAL_WORKERS.min(max_cpus) / active).max(1);
    let workers = (map_len / POPULATE_STRIPE_MIN_BYTES).clamp(1, share);
    if workers <= 1 {
        // SAFETY: Caller's invariant covers the entire `[base, base + map_len)`
        // range with alignment `align`.
        unsafe {
            populate_thp_stripe(base, map_len, collapse_thp);
        }
        return;
    }

    let stripe = map_len.div_ceil(workers).div_ceil(align) * align;
    let mut stripes = Vec::with_capacity(workers);
    let mut off = 0usize;
    while off < map_len {
        let len = stripe.min(map_len - off);
        stripes.push((base + off, len));
        off += len;
    }
    if stripes.len() <= 1 {
        // SAFETY: Caller's invariant covers the entire `[base, base + map_len)`.
        unsafe {
            populate_thp_stripe(base, map_len, collapse_thp);
        }
        return;
    }

    std::thread::scope(|scope| {
        let mut inline_stripes = Vec::with_capacity(stripes.len());
        inline_stripes.push(stripes[0]);
        for &(stripe_addr, stripe_len) in &stripes[1..] {
            // Spawned from the calling thread, each scoped helper inherits the
            // caller's CPU affinity and NUMA memory policy, and is joined
            // before `populate_thp_range` returns.
            let spawned = std::thread::Builder::new().spawn_scoped(scope, move || {
                // SAFETY: `stripes` partitions `[base, base + map_len)` into
                // pairwise disjoint `align`-aligned ranges of the uniquely
                // owned mapping, and `std::thread::scope` joins this worker
                // before returning ownership to the caller.
                unsafe {
                    populate_thp_stripe(stripe_addr, stripe_len, collapse_thp);
                }
            });
            if spawned.is_err() {
                inline_stripes.push((stripe_addr, stripe_len));
            }
        }
        for (stripe_addr, stripe_len) in inline_stripes {
            // SAFETY: Each inline stripe is disjoint from every spawned
            // worker's stripe and lies inside `[base, base + map_len)`.
            unsafe {
                populate_thp_stripe(stripe_addr, stripe_len, collapse_thp);
            }
        }
    });
}

impl PreparedHostSlab {
    /// Allocate `len` zero-initialized bytes on the calling thread's NUMA node,
    /// using a 2 MiB-aligned anonymous mapping with `MADV_HUGEPAGE` on Linux
    /// (for `len >= HUGE_PAGE_BYTES`, or 4 KiB-aligned below that) so both the
    /// OS page table and the GPU IOMMU map 512x fewer pages than 4 KiB
    /// `cuMemHostAlloc`.
    pub fn allocate_thp(len: usize) -> anyhow::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let (align, map_len) = host_slab_align_and_map_len(len)?;
            let ptr = if align == HUGE_PAGE_BYTES {
                map_aligned_thp_region(map_len)?
            } else {
                // SAFETY: `mmap` with `MAP_PRIVATE | MAP_ANONYMOUS` and `fd = -1`
                // creates a fresh page-aligned anonymous mapping of `map_len` bytes.
                let raw = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        map_len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
                if raw == libc::MAP_FAILED {
                    anyhow::bail!(
                        "anonymous mmap({map_len} B) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                raw.cast::<u8>()
            };

            // SAFETY: `[ptr, ptr + map_len)` is the live `align`-aligned
            // anonymous mapping uniquely owned here.
            unsafe {
                populate_thp_range(ptr, map_len, align);
            }
            Ok(Self { ptr, len, map_len })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(Self {
                buf: vec![0u8; len],
            })
        }
    }

    /// Logical byte length requested by the caller.
    pub fn len(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.len
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.buf.len()
        }
    }

    /// Whether the logical byte length is zero.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Base host address of the prepared mapping.
    pub fn as_ptr(&self) -> *const u8 {
        #[cfg(target_os = "linux")]
        {
            self.ptr
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.buf.as_ptr()
        }
    }

    /// Page-rounded backing length mapped from the OS.
    pub fn map_len(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.map_len
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.buf.len()
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn into_raw_parts(self) -> (*mut u8, usize, usize) {
        let this = std::mem::ManuallyDrop::new(self);
        (this.ptr, this.len, this.map_len)
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn into_vec(mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }

    /// Pin and device-map this prepared slab into the current CUDA context
    /// (`cuMemHostRegister_v2(PORTABLE | DEVICEMAP)` + `cuMemHostGetDevicePointer_v2`),
    /// falling back cleanly to `cuMemHostAlloc` if host registration is refused.
    pub fn register_mapped(self) -> anyhow::Result<Pinned> {
        Pinned::from_prepared_mapped(self)
    }

    /// Pin this prepared slab into the current CUDA context for portable async
    /// DMA (`cuMemHostRegister_v2(PORTABLE)` without `DEVICEMAP`), falling back
    /// cleanly to `cuMemHostAlloc` if host registration is refused.
    pub fn register_portable(self) -> anyhow::Result<Pinned> {
        Pinned::from_prepared_portable(self)
    }
}

#[cfg(target_os = "linux")]
impl Drop for PreparedHostSlab {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            // SAFETY: `[self.ptr, self.ptr + self.map_len)` is the live anonymous
            // mapping created by `PreparedHostSlab::allocate_thp`, carved from
            // `ReservedThpBatch`, or awaiting fixed-VA CUDA registration.
            // `Drop` runs once unless ownership was transferred or retained.
            unsafe {
                let _ = libc::munmap(self.ptr.cast(), self.map_len);
            }
        }
    }
}

/// A batch of host slabs sharing one 2 MiB-aligned Linux anonymous virtual
/// reservation (`mmap` + `MADV_HUGEPAGE`, trimmed once) and populated lazily
/// one slab at a time via [`ReservedThpBatch::prepare_next`].
///
/// Reserving N slabs at once replaces `2 * N` alignment-trim `munmap` TLB
/// shootdowns with at most 2, while keeping peak physical memory uncommitted
/// until each slab is prepared. Dropping a partially consumed batch unmaps the
/// untouched virtual tail in a single `munmap` without touching already-yielded
/// slabs. When any slab is below [`HUGE_PAGE_BYTES`], fewer than two slabs are
/// requested, or the upfront reservation fails (e.g. strict overcommit), it
/// falls back transparently to per-slab [`PreparedHostSlab::allocate_thp`].
pub struct ReservedThpBatch {
    #[cfg(target_os = "linux")]
    inner: ReservedThpBatchInner,
    #[cfg(not(target_os = "linux"))]
    pending: std::collections::VecDeque<usize>,
}

#[cfg(target_os = "linux")]
enum ReservedThpBatchInner {
    Contiguous {
        next_ptr: *mut u8,
        remaining_map_len: usize,
        slabs: std::collections::VecDeque<(usize, usize)>,
    },
    Individual(std::collections::VecDeque<usize>),
}

// SAFETY: `ReservedThpBatch` uniquely owns its remaining unpopulated virtual
// tail `[next_ptr, next_ptr + remaining_map_len)` (strictly disjoint from all
// previously yielded `PreparedHostSlab`s) or a `VecDeque<usize>`. Moving it
// transfers unique ownership and `Drop` unmaps the untouched tail once.
unsafe impl Send for ReservedThpBatch {}

impl ReservedThpBatch {
    /// Reserve virtual address space for `slab_lens` (or fall back cleanly to
    /// per-slab [`PreparedHostSlab::allocate_thp`]).
    pub fn new(slab_lens: &[usize]) -> Self {
        #[cfg(target_os = "linux")]
        {
            if slab_lens.len() >= 2 && slab_lens.iter().all(|&len| len >= HUGE_PAGE_BYTES) {
                let mut slabs = std::collections::VecDeque::with_capacity(slab_lens.len());
                let mut total_map_len = 0usize;
                let mut ok = true;
                for &len in slab_lens {
                    match host_slab_align_and_map_len(len) {
                        Ok((HUGE_PAGE_BYTES, map_len)) => {
                            if let Some(sum) = total_map_len.checked_add(map_len) {
                                total_map_len = sum;
                                slabs.push_back((len, map_len));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && total_map_len > 0 {
                    if let Ok(base) = map_aligned_thp_region(total_map_len) {
                        return Self {
                            inner: ReservedThpBatchInner::Contiguous {
                                next_ptr: base,
                                remaining_map_len: total_map_len,
                                slabs,
                            },
                        };
                    }
                }
            }
            Self {
                inner: ReservedThpBatchInner::Individual(slab_lens.iter().copied().collect()),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {
                pending: slab_lens.iter().copied().collect(),
            }
        }
    }

    /// Whether this batch holds a single contiguous 2 MiB-aligned Linux virtual
    /// reservation rather than falling back to per-slab `mmap`s.
    pub fn is_contiguous_reservation(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self.inner, ReservedThpBatchInner::Contiguous { .. })
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Populate and yield the next [`PreparedHostSlab`] in the batch on the
    /// calling thread's NUMA node. Returns `None` once every planned slab has
    /// been yielded.
    pub fn prepare_next(&mut self) -> Option<anyhow::Result<PreparedHostSlab>> {
        #[cfg(target_os = "linux")]
        {
            match &mut self.inner {
                ReservedThpBatchInner::Contiguous {
                    next_ptr,
                    remaining_map_len,
                    slabs,
                } => {
                    let (len, map_len) = slabs.pop_front()?;
                    debug_assert!(map_len <= *remaining_map_len);
                    let ptr = *next_ptr;
                    // SAFETY: `map_len <= *remaining_map_len`, so `ptr.add(map_len)`
                    // stays within (or at the one-past-the-end address of) the
                    // live anonymous mapping uniquely owned by `self`.
                    *next_ptr = unsafe { ptr.add(map_len) };
                    *remaining_map_len -= map_len;
                    // SAFETY: `[ptr, ptr + map_len)` is a live 2 MiB-aligned
                    // anonymous mapping just carved exclusively out of `self`;
                    // no other `PreparedHostSlab` or remaining tail overlaps it.
                    unsafe {
                        populate_thp_range(ptr, map_len, HUGE_PAGE_BYTES);
                    }
                    Some(Ok(PreparedHostSlab { ptr, len, map_len }))
                }
                ReservedThpBatchInner::Individual(pending) => {
                    let len = pending.pop_front()?;
                    Some(PreparedHostSlab::allocate_thp(len))
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let len = self.pending.pop_front()?;
            Some(PreparedHostSlab::allocate_thp(len))
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ReservedThpBatch {
    fn drop(&mut self) {
        if let ReservedThpBatchInner::Contiguous {
            next_ptr,
            remaining_map_len,
            ..
        } = self.inner
        {
            if !next_ptr.is_null() && remaining_map_len > 0 {
                // SAFETY: `[next_ptr, next_ptr + remaining_map_len)` is the
                // untouched, page-aligned suffix of the anonymous mapping
                // created by `map_aligned_thp_region`, strictly disjoint from
                // every `PreparedHostSlab` already handed out, and unmapped once.
                unsafe {
                    let _ = libc::munmap(next_ptr.cast(), remaining_map_len);
                }
            }
        }
    }
}

#[cfg(any(feature = "cuda", test))]
/// Explicit physical location for Host-NUMA / Host CUDA VMM allocations
/// (`cuMemCreate`, `cuMemGetAllocationGranularity`, `cuMemSetAccess`).
///
/// Per `cuda.h`, `CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT` is forbidden for
/// `cuMemCreate` and unconditionally returns `CUDA_ERROR_INVALID_VALUE`.
/// Every Host-VMM allocation therefore targets either a concrete host NUMA
/// node (`CU_MEM_LOCATION_TYPE_HOST_NUMA` with `id >= 0`, `0` on non-NUMA
/// hosts) or non-NUMA-pinned host memory (`CU_MEM_LOCATION_TYPE_HOST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostVmmLocation {
    /// Explicit host NUMA node (`CU_MEM_LOCATION_TYPE_HOST_NUMA`, `id >= 0`).
    NumaNode(i32),
    /// Any host memory without NUMA pinning (`CU_MEM_LOCATION_TYPE_HOST`).
    HostAny,
}

#[cfg(any(feature = "cuda", test))]
impl std::fmt::Display for HostVmmLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NumaNode(id) => write!(f, "HOST_NUMA(node={id})"),
            Self::HostAny => write!(f, "HOST"),
        }
    }
}

/// Parse a Linux sysfs node-list string (e.g. `"0-1"`, `"0,2-3,5"`) from
/// `/sys/devices/system/node/online` into deduplicated, ascending non-negative
/// NUMA node IDs.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn parse_linux_numa_node_list(raw: &str) -> Vec<i32> {
    let mut nodes = Vec::new();
    for part in raw.trim().split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = token.split_once('-') {
            let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<i32>(), hi_s.trim().parse::<i32>()) else {
                continue;
            };
            if lo < 0 || hi < lo {
                continue;
            }
            let capped_hi = hi.min(lo.saturating_add(1023));
            for id in lo..=capped_hi {
                nodes.push(id);
            }
        } else if let Ok(id) = token.parse::<i32>() {
            if id >= 0 {
                nodes.push(id);
            }
        }
    }
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

/// Extra per-node headroom margin above a single Host-NUMA VMM segment size
/// (`2 GiB`) required before targeting an explicit `HOST_NUMA` node, so
/// `cuMemCreate` does not push an almost-full NUMA node into multi-second Linux
/// direct reclaim/compaction under the NVIDIA RM lock.
#[cfg(any(feature = "cuda", test))]
pub(crate) const HOST_VMM_NUMA_HEADROOM_MARGIN: u64 = 2 << 30;

/// Parse `/sys/devices/system/node/node<N>/meminfo` for an estimate of
/// immediately evictable + free bytes on that NUMA node.
///
/// Prefers `MemFree + (Active(file) + Inactive(file) - Dirty - Writeback)`
/// whenever Linux file-LRU counters are present, because `Active(file)` and
/// `Inactive(file)` exclude `Unevictable`/`Mlocked` pages (e.g. mlocked Engram
/// weight planes) and `Shmem` — whereas `FilePages` includes all of them and
/// would make an mlock-saturated node appear roomy. Falls back to
/// `MemFree + (FilePages - max(Unevictable, Mlocked) - Shmem - Dirty - Writeback)`
/// when only `FilePages` is reported.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn parse_linux_node_available_bytes(raw: &str) -> Option<u64> {
    let mut mem_free_kb: Option<u64> = None;
    let mut file_pages_kb: Option<u64> = None;
    let mut active_file_kb: Option<u64> = None;
    let mut inactive_file_kb: Option<u64> = None;
    let mut unevictable_kb: u64 = 0;
    let mut mlocked_kb: u64 = 0;
    let mut shmem_kb: u64 = 0;
    let mut dirty_kb: u64 = 0;
    let mut writeback_kb: u64 = 0;
    for line in raw.lines() {
        let Some((lhs, rhs)) = line.split_once(':') else {
            continue;
        };
        let key = lhs.split_whitespace().last().unwrap_or("");
        let Some(val_kb) = rhs
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
        else {
            continue;
        };
        match key {
            "MemFree" => mem_free_kb = Some(val_kb),
            "FilePages" => file_pages_kb = Some(val_kb),
            "Active(file)" => active_file_kb = Some(val_kb),
            "Inactive(file)" => inactive_file_kb = Some(val_kb),
            "Unevictable" => unevictable_kb = val_kb,
            "Mlocked" => mlocked_kb = val_kb,
            "Shmem" => shmem_kb = val_kb,
            "Dirty" => dirty_kb = val_kb,
            "Writeback" => writeback_kb = val_kb,
            _ => {}
        }
    }
    let free_kb = mem_free_kb?;
    let pending_io_kb = dirty_kb.saturating_add(writeback_kb);
    let reclaim_kb = if active_file_kb.is_some() || inactive_file_kb.is_some() {
        active_file_kb
            .unwrap_or(0)
            .saturating_add(inactive_file_kb.unwrap_or(0))
            .saturating_sub(pending_io_kb)
    } else {
        let pinned_kb = unevictable_kb.max(mlocked_kb).saturating_add(shmem_kb);
        file_pages_kb
            .unwrap_or(0)
            .saturating_sub(pinned_kb)
            .saturating_sub(pending_io_kb)
    };
    Some(free_kb.saturating_add(reclaim_kb).saturating_mul(1024))
}

/// Ordered candidate Host-VMM locations for a GPU with optional `preferred`
/// NUMA node (legacy `min_bytes = 0`, no exhausted-node filtering; test helper).
#[cfg(test)]
pub(crate) fn host_vmm_candidate_locations(
    preferred: Option<i32>,
    online_nodes: &[i32],
    node_available_bytes: &[(i32, u64)],
) -> Vec<HostVmmLocation> {
    host_vmm_candidate_locations_for_size(preferred, online_nodes, node_available_bytes, 0, &[])
}

/// Size-aware ordered candidate Host-VMM locations for an allocation needing
/// `min_bytes` of real headroom (typically `size + HOST_VMM_NUMA_HEADROOM_MARGIN`):
///
/// 1. `preferred` (`NumaNode(id)`) first **only** when it is not in
///    `exhausted_nodes` and either its availability is unknown or
///    `avail >= min_bytes` — avoiding repeated `__GFP_THISNODE` OOM stalls in
///    the NVIDIA RM lock when the local node is saturated with mlocked Engram.
/// 2. Other online NUMA nodes not in `exhausted_nodes` with `avail >= min_bytes`
///    (or unknown), ordered by available bytes descending (tie-broken by
///    ascending node ID).
/// 3. `NumaNode(0)` when neither `preferred` nor `online_nodes` yields a valid
///    non-negative node ID (and node 0 is not exhausted).
/// 4. `HostAny` (`CU_MEM_LOCATION_TYPE_HOST`) BEFORE any tight explicit node
///    (`avail < min_bytes`), letting Linux allocate across NUMA nodes instead
///    of stalling direct reclaim on one saturated node.
/// 5. Remaining tight (but not yet exhausted) explicit nodes ordered by
///    available bytes descending, as a last-resort fallback if a driver rejects
///    `HostAny`. Nodes already proven exhausted for `<= size` are omitted.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn host_vmm_candidate_locations_for_size(
    preferred: Option<i32>,
    online_nodes: &[i32],
    node_available_bytes: &[(i32, u64)],
    min_bytes: u64,
    exhausted_nodes: &[i32],
) -> Vec<HostVmmLocation> {
    let avail_of = |node: i32| -> Option<u64> {
        node_available_bytes
            .iter()
            .find_map(|&(id, bytes)| (id == node).then_some(bytes))
    };
    let is_roomy = |node: i32| -> bool {
        min_bytes == 0 || avail_of(node).is_none_or(|bytes| bytes >= min_bytes)
    };
    let is_exhausted = |node: i32| -> bool { exhausted_nodes.contains(&node) };

    let mut out = Vec::with_capacity(online_nodes.len() + 2);
    let mut tight = Vec::new();
    let preferred_valid = preferred.filter(|&id| id >= 0);

    if let Some(id) = preferred_valid {
        if !is_exhausted(id) {
            if is_roomy(id) {
                out.push(HostVmmLocation::NumaNode(id));
            } else {
                tight.push(id);
            }
        }
    }

    let mut others: Vec<i32> = online_nodes
        .iter()
        .copied()
        .filter(|&id| id >= 0 && Some(id) != preferred_valid && !is_exhausted(id))
        .collect();
    others.sort_unstable();
    others.dedup();
    others.sort_by(|a, b| {
        let avail_a = avail_of(*a).unwrap_or(0);
        let avail_b = avail_of(*b).unwrap_or(0);
        avail_b.cmp(&avail_a).then_with(|| a.cmp(b))
    });

    for id in others {
        if is_roomy(id) {
            out.push(HostVmmLocation::NumaNode(id));
        } else {
            tight.push(id);
        }
    }

    if out.is_empty()
        && tight.is_empty()
        && preferred_valid.is_none()
        && online_nodes.is_empty()
        && !is_exhausted(0)
    {
        out.push(HostVmmLocation::NumaNode(0));
    }

    out.push(HostVmmLocation::HostAny);

    tight.sort_by(|a, b| {
        let avail_a = avail_of(*a).unwrap_or(0);
        let avail_b = avail_of(*b).unwrap_or(0);
        avail_b.cmp(&avail_a).then_with(|| a.cmp(b))
    });
    for id in tight {
        out.push(HostVmmLocation::NumaNode(id));
    }
    out
}

/// Process-wide record of `(numa_node_id, min_failed_bytes)` entries whose
/// explicit `cuMemCreate(HOST_NUMA)` failed during this boot, so subsequent
/// multi-GiB segments skip already-exhausted NUMA nodes without repeatedly
/// stalling Linux direct reclaim under the NVIDIA RM lock.
#[cfg(feature = "cuda")]
static EXHAUSTED_HOST_NUMA_NODES: Mutex<Vec<(i32, u64)>> = Mutex::new(Vec::new());

#[cfg(feature = "cuda")]
pub(crate) fn note_exhausted_host_numa_node(node: i32, failed_bytes: u64) {
    let mut guard = EXHAUSTED_HOST_NUMA_NODES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((_, cur)) = guard.iter_mut().find(|(id, _)| *id == node) {
        *cur = (*cur).min(failed_bytes);
    } else {
        guard.push((node, failed_bytes));
    }
}

#[cfg(feature = "cuda")]
fn exhausted_host_numa_nodes_for(size: u64) -> Vec<i32> {
    let guard = EXHAUSTED_HOST_NUMA_NODES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .iter()
        .filter_map(|&(id, min_failed)| (size >= min_failed).then_some(id))
        .collect()
}

#[cfg(feature = "cuda")]
pub(crate) fn discover_host_vmm_candidates(preferred: Option<i32>) -> Vec<HostVmmLocation> {
    discover_host_vmm_candidates_for_size(preferred, 0)
}

#[cfg(feature = "cuda")]
pub(crate) fn discover_host_vmm_candidates_for_size(
    preferred: Option<i32>,
    size: u64,
) -> Vec<HostVmmLocation> {
    let online = std::fs::read_to_string("/sys/devices/system/node/online")
        .map(|raw| parse_linux_numa_node_list(&raw))
        .unwrap_or_default();
    let avail: Vec<(i32, u64)> = online
        .iter()
        .filter_map(|&id| {
            let path = format!("/sys/devices/system/node/node{id}/meminfo");
            let raw = std::fs::read_to_string(path).ok()?;
            let bytes = parse_linux_node_available_bytes(&raw)?;
            Some((id, bytes))
        })
        .collect();
    let (min_bytes, exhausted) = if size > 0 {
        (
            size.saturating_add(HOST_VMM_NUMA_HEADROOM_MARGIN),
            exhausted_host_numa_nodes_for(size),
        )
    } else {
        (0, Vec::new())
    };
    host_vmm_candidate_locations_for_size(preferred, &online, &avail, min_bytes, &exhausted)
}

/// Process-wide gate serializing boot-time Host-NUMA/Host `cuMemCreate` calls
/// across concurrently booting rank threads so multi-GPU boots do not stampede
/// Linux kernel page reclaim/compaction or the NVIDIA driver host-VMM allocator
/// simultaneously.
#[cfg(feature = "cuda")]
pub(crate) static HOST_VMM_CREATE_GATE: Mutex<()> = Mutex::new(());

#[cfg(all(not(feature = "cuda"), test))]
#[path = "lib/imp/graph_pair.rs"]
mod graph_pair_cpu_tests;

#[cfg(feature = "cuda")]
#[rustfmt::skip]
#[path = "lib/imp.rs"]
mod imp;

#[cfg(feature = "cuda")]
impl Cuda {
    /// Release a non-default stream after fencing its work.
    pub fn stream_destroy(&self, stream: u64) -> anyhow::Result<()> {
        use cudarc::driver::sys;
        self.retire_copy_stream(stream)?;
        // SAFETY: callers pass a live handle returned by `stream_create`,
        // after its last use and before destruction of its context.
        unsafe {
            imp::check(
                "cuStreamDestroy",
                sys::cuStreamDestroy_v2(stream as sys::CUstream),
            )
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use super::*;

    enum StubPinnedBacking {
        Vec(Vec<u8>),
        #[cfg(target_os = "linux")]
        Mmap {
            ptr: *mut u8,
            len: usize,
            map_len: usize,
        },
    }

    /// Stub staging buffer: the non-CUDA build never uploads.
    ///
    /// The buffer is owned and only meaningfully borrowed by [`UploadPipeline`],
    /// which is single-threaded: keep one pipeline on one thread.
    pub struct Pinned {
        backing: StubPinnedBacking,
        write_combined: bool,
    }

    // SAFETY: `Pinned` uniquely owns its backing `Vec<u8>` or Linux anonymous
    // `mmap` region; moving it between threads transfers unique ownership and
    // `Drop` releases it once.
    unsafe impl Send for Pinned {}

    impl Pinned {
        pub fn new(len: usize) -> anyhow::Result<Self> {
            #[cfg(target_os = "linux")]
            if len >= LARGE_MAPPED_PIN_THRESHOLD {
                if let Ok(slab) = PreparedHostSlab::allocate_thp(len) {
                    return Self::from_prepared_portable(slab);
                }
            }
            Ok(Pinned {
                backing: StubPinnedBacking::Vec(vec![0; len]),
                write_combined: false,
            })
        }

        pub(crate) fn from_prepared_portable(slab: PreparedHostSlab) -> anyhow::Result<Self> {
            Self::from_prepared_mapped(slab)
        }

        /// No CUDA WC allocation exists in the stub; records the flag on ordinary host memory.
        pub fn new_writecombined(len: usize) -> anyhow::Result<Self> {
            Ok(Pinned {
                backing: StubPinnedBacking::Vec(vec![0; len]),
                write_combined: true,
            })
        }

        /// No device mapping exists; uses THP `mmap` above
        /// [`LARGE_MAPPED_PIN_THRESHOLD`] on Linux and ordinary host memory below it.
        pub fn new_mapped(len: usize) -> anyhow::Result<Self> {
            #[cfg(target_os = "linux")]
            if len >= LARGE_MAPPED_PIN_THRESHOLD {
                if let Ok(slab) = PreparedHostSlab::allocate_thp(len) {
                    return Self::from_prepared_mapped(slab);
                }
            }
            Self::new(len)
        }

        pub(crate) fn from_prepared_mapped(slab: PreparedHostSlab) -> anyhow::Result<Self> {
            #[cfg(target_os = "linux")]
            {
                let (ptr, len, map_len) = slab.into_raw_parts();
                Ok(Pinned {
                    backing: StubPinnedBacking::Mmap { ptr, len, map_len },
                    write_combined: false,
                })
            }
            #[cfg(not(target_os = "linux"))]
            {
                Ok(Pinned {
                    backing: StubPinnedBacking::Vec(slab.into_vec()),
                    write_combined: false,
                })
            }
        }

        /// No device mapping exists; records the WC flag on ordinary host memory.
        pub fn new_mapped_writecombined(len: usize) -> anyhow::Result<Self> {
            Self::new_writecombined(len)
        }

        /// Whether this buffer was allocated through a write-combined constructor.
        pub fn is_writecombined(&self) -> bool {
            self.write_combined
        }

        /// No device alias exists; the host address is the best answer.
        pub fn device_ptr(&self) -> anyhow::Result<u64> {
            Ok(self.as_ptr() as u64)
        }

        pub fn as_ptr(&self) -> *const u8 {
            match &self.backing {
                StubPinnedBacking::Vec(buf) => buf.as_ptr(),
                #[cfg(target_os = "linux")]
                StubPinnedBacking::Mmap { ptr, .. } => *ptr,
            }
        }

        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            match &mut self.backing {
                StubPinnedBacking::Vec(buf) => buf.as_mut_ptr(),
                #[cfg(target_os = "linux")]
                StubPinnedBacking::Mmap { ptr, .. } => *ptr,
            }
        }

        pub fn len(&self) -> usize {
            match &self.backing {
                StubPinnedBacking::Vec(buf) => buf.len(),
                #[cfg(target_os = "linux")]
                StubPinnedBacking::Mmap { len, .. } => *len,
            }
        }

        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            match &mut self.backing {
                StubPinnedBacking::Vec(buf) => buf.as_mut_slice(),
                #[cfg(target_os = "linux")]
                StubPinnedBacking::Mmap { ptr, len, .. } => {
                    // SAFETY: `ptr` is a live non-null page-aligned mapping of at
                    // least `*len` writable bytes uniquely owned by `self`.
                    unsafe { std::slice::from_raw_parts_mut(*ptr, *len) }
                }
            }
        }

        /// A read-only view of the staging bytes.
        pub fn as_slice(&self) -> &[u8] {
            match &self.backing {
                StubPinnedBacking::Vec(buf) => buf.as_slice(),
                #[cfg(target_os = "linux")]
                StubPinnedBacking::Mmap { ptr, len, .. } => {
                    // SAFETY: `ptr` is a live non-null page-aligned mapping of at
                    // least `*len` zero-initialized bytes with no active mutable
                    // borrow while `&self` lives.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
        }
    }

    impl Drop for Pinned {
        fn drop(&mut self) {
            #[cfg(target_os = "linux")]
            if let StubPinnedBacking::Mmap { ptr, map_len, .. } = self.backing {
                if !ptr.is_null() && map_len > 0 {
                    // SAFETY: `[ptr, ptr + map_len)` was transferred uniquely
                    // from `PreparedHostSlab::into_raw_parts` and is unmapped once.
                    unsafe {
                        let _ = libc::munmap(ptr.cast(), map_len);
                    }
                }
            }
        }
    }

    /// Stub device allocation: the non-CUDA build has no device memory, so
    /// constructing one is an error.
    pub struct DeviceBuffer;

    impl DeviceBuffer {
        pub fn new(_len: usize) -> anyhow::Result<Self> {
            anyhow::bail!("no cuda")
        }

        pub fn as_ptr(&self) -> u64 {
            0
        }

        pub fn byte_len(&self) -> usize {
            0
        }
    }

    /// Stub upload pipeline: same slot rotation on the read side, no device.
    pub struct UploadPipeline {
        bufs: Vec<Pinned>,
        pending: Vec<bool>,
        cursor: usize,
        chunk: usize,
    }

    impl UploadPipeline {
        pub fn new(_cuda: &Cuda, chunk: usize) -> anyhow::Result<Self> {
            validate_upload_chunk(chunk)?;
            let n = upload_slot_count();
            let bufs = (0..n)
                .map(|_| Pinned::new(chunk))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok(UploadPipeline {
                bufs,
                pending: vec![false; n],
                cursor: 0,
                chunk,
            })
        }

        pub fn submit(
            &mut self,
            _cuda: &Cuda,
            pkg: &mut Package,
            payload: u64,
            _dst: u64,
            len: usize,
        ) -> anyhow::Result<()> {
            let mut done = 0usize;
            while done < len {
                let slot = next_free_slot(&self.pending, self.cursor);
                // No device copy to wait for; the slot is immediately reusable.
                let n = (len - done).min(self.chunk);
                pkg.read_payload_direct_into(
                    payload + done as u64,
                    &mut self.bufs[slot].as_mut_slice()[..n],
                )?;
                self.pending[slot] = true;
                self.cursor = (slot + 1) % self.bufs.len();
                done += n;
            }
            Ok(())
        }

        /// Bytes one staging slot holds.
        pub fn chunk(&self) -> usize {
            self.chunk
        }

        /// Fill a slot's host buffer. No device copy exists, so no slot is ever
        /// genuinely busy; the pending mark still rotates the cursor.
        pub fn stage(
            &mut self,
            _cuda: &Cuda,
            len: usize,
            fill: impl FnOnce(&mut [u8]) -> anyhow::Result<()>,
        ) -> anyhow::Result<usize> {
            if len == 0 {
                anyhow::bail!("cannot stage zero bytes");
            }
            if len > self.chunk {
                anyhow::bail!("staged length {len} exceeds the {} byte chunk", self.chunk);
            }
            let slot = next_free_slot(&self.pending, self.cursor);
            fill(&mut self.bufs[slot].as_mut_slice()[..len])?;
            Ok(slot)
        }

        /// Validate the source range; there is no device to copy to.
        pub fn copy_staged(
            &mut self,
            _cuda: &Cuda,
            slot: usize,
            src_offset: usize,
            _dst: u64,
            len: usize,
        ) -> anyhow::Result<()> {
            if slot >= self.bufs.len() {
                anyhow::bail!("staging slot {slot} out of range");
            }
            let end = src_offset
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("staged copy source range overflows usize"))?;
            if end > self.chunk {
                anyhow::bail!(
                    "staged copy {src_offset}..{end} exceeds the {} byte chunk",
                    self.chunk
                );
            }
            Ok(())
        }

        /// Validate a batch of `(destination, source_offset, len)` staged
        /// copies with the same validator [`Cuda::copy_htod_batch_async`] uses;
        /// there is no device to copy to.
        pub fn copy_staged_batch(
            &mut self,
            _cuda: &Cuda,
            slot: usize,
            copies: &[(u64, usize, usize)],
        ) -> anyhow::Result<()> {
            if slot >= self.bufs.len() {
                anyhow::bail!("staging slot {slot} out of range");
            }
            crate::htod_batch::submit_runs(self.chunk, copies, true, |_| Ok(()))
        }

        /// Nothing is in flight, so the slot is reusable at once; still rotate
        /// the cursor so slot choice cycles.
        pub fn commit_staged(&mut self, _cuda: &Cuda, slot: usize) -> anyhow::Result<()> {
            if slot >= self.bufs.len() {
                anyhow::bail!("staging slot {slot} out of range");
            }
            self.pending[slot] = false;
            self.cursor = (slot + 1) % self.bufs.len();
            Ok(())
        }

        pub fn finish(&mut self, _cuda: &Cuda) -> anyhow::Result<()> {
            self.pending.fill(false);
            Ok(())
        }
    }

    #[cfg(test)]
    pub(crate) fn stub_cuda() -> Cuda {
        Cuda {
            device: 0,
            index: 0,
            instance_id: crate::next_cuda_instance_id(),
            peer_devices: Vec::new(),
            launch_gate: None,
            launch_rank: None,
            launch_generation: std::cell::Cell::new(0),
            launch_ordinal: std::cell::Cell::new(0),
            last_launch_peer_drained: std::cell::Cell::new(false),
            capture: None,
        }
    }

    /// Stub used when the crate is built without the `cuda` feature.
    #[derive(Debug, Clone, Copy)]
    pub struct Module(pub u64);
    #[derive(Debug, Clone, Copy)]
    pub struct Function(pub u64);

    /// Stub counterpart to the `cuda` feature's [`BootModuleContext`].
    pub struct BootModuleContext<'a> {
        _owner: std::marker::PhantomData<&'a Cuda>,
    }

    // SAFETY: the stub carries no raw handles and borrows `&'a Cuda` purely as
    // a lifetime phantom so the non-CUDA build matches the CUDA build's `Send`
    // signature.
    unsafe impl Send for BootModuleContext<'_> {}

    /// Stub counterpart to the `cuda` feature's [`BoundModuleLoader`].
    pub struct BoundModuleLoader<'a> {
        _marker: std::marker::PhantomData<(*const (), &'a ())>,
    }

    impl BootModuleContext<'_> {
        pub fn with_bound<R>(
            &self,
            f: impl FnOnce(&BoundModuleLoader<'_>) -> R,
        ) -> anyhow::Result<R> {
            let loader = BoundModuleLoader {
                _marker: std::marker::PhantomData,
            };
            Ok(f(&loader))
        }
    }

    impl BoundModuleLoader<'_> {
        pub fn set_stack_limit(&self, _bytes: usize) -> anyhow::Result<()> {
            Ok(())
        }

        pub fn load_module(&self, _image: &[u8]) -> anyhow::Result<Module> {
            anyhow::bail!("no cuda")
        }

        pub fn module_global(&self, _module: &Module, _name: &str) -> anyhow::Result<(u64, usize)> {
            anyhow::bail!("no cuda")
        }
    }

    /// Stub counterpart to the `cuda` feature's [`BootGraphContext`].
    #[derive(Clone, Copy)]
    pub struct BootGraphContext<'a> {
        _owner: std::marker::PhantomData<&'a Cuda>,
    }

    // SAFETY: the stub carries no raw handles and borrows `&'a Cuda` purely as
    // a lifetime phantom so the non-CUDA build matches the CUDA build's `Send`
    // and `Sync` signatures.
    unsafe impl Send for BootGraphContext<'_> {}
    // SAFETY: as above; sharing the stub handle across scoped threads accesses
    // no mutable state.
    unsafe impl Sync for BootGraphContext<'_> {}

    /// Stub counterpart to the `cuda` feature's [`BoundGraphBuilder`].
    pub struct BoundGraphBuilder<'a> {
        _marker: std::marker::PhantomData<(*const (), &'a ())>,
    }

    impl BootGraphContext<'_> {
        pub fn with_bound<R>(
            &self,
            f: impl FnOnce(&BoundGraphBuilder<'_>) -> R,
        ) -> anyhow::Result<R> {
            let builder = BoundGraphBuilder {
                _marker: std::marker::PhantomData,
            };
            Ok(f(&builder))
        }
    }

    impl BoundGraphBuilder<'_> {
        pub fn function(&self, _module: &Module, _name: &str) -> anyhow::Result<Function> {
            anyhow::bail!("no cuda")
        }

        pub fn func_param_info(
            &self,
            _f: &Function,
            _index: usize,
        ) -> anyhow::Result<Option<(usize, usize)>> {
            anyhow::bail!("no cuda")
        }

        pub fn parameter_widths_uncached(&self, _f: &Function) -> anyhow::Result<Arc<[usize]>> {
            anyhow::bail!("no cuda")
        }

        pub fn set_max_dynamic_smem(&self, _f: &Function, _bytes: u32) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_create(&self) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        #[allow(clippy::too_many_arguments)]
        pub fn graph_add_kernel_ref(
            &self,
            _graph: u64,
            _deps: &[u64],
            _func: &Function,
            _grid: [u32; 3],
            _block: [u32; 3],
            _smem: u32,
            _args: AlignedArgRef<'_>,
            _widths: &[usize],
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_set_kernel_attribute(
            &self,
            _node: u64,
            _id: u64,
            _value: &[u8],
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_add_memcpy(
            &self,
            _graph: u64,
            _deps: &[u64],
            _dst: u64,
            _src: u64,
            _len: u64,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_add_memset(
            &self,
            _graph: u64,
            _deps: &[u64],
            _dst: u64,
            _params: MemsetParams,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_add_empty(&self, _graph: u64, _deps: &[u64]) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_add_event_wait(
            &self,
            _graph: u64,
            _deps: &[u64],
            _event: u64,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_add_dependency(
            &self,
            _graph: u64,
            _from: u64,
            _to: u64,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_add_dependencies(
            &self,
            _graph: u64,
            from: &[u64],
            to: &[u64],
        ) -> anyhow::Result<()> {
            anyhow::ensure!(
                from.len() == to.len(),
                "graph_add_dependencies length mismatch: {} vs {}",
                from.len(),
                to.len()
            );
            if from.is_empty() {
                return Ok(());
            }
            anyhow::bail!("no cuda")
        }

        pub fn graph_instantiate_with_flags(
            &self,
            _graph: u64,
            _flags: u64,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }

        pub fn graph_exec_destroy(&self, _exec: u64) -> anyhow::Result<()> {
            Ok(())
        }

        pub fn graph_destroy(&self, _graph: u64) -> anyhow::Result<()> {
            Ok(())
        }
    }

    impl Function {
        /// The stub handle, for the parameter-width cache key.
        pub fn key(&self) -> usize {
            self.0 as usize
        }
    }

    pub struct Cuda {
        pub device: i32,
        index: i32,
        instance_id: u64,
        peer_devices: Vec<i32>,
        launch_gate: Option<Arc<LaunchGate>>,
        launch_rank: Option<usize>,
        launch_generation: std::cell::Cell<u64>,
        launch_ordinal: std::cell::Cell<u64>,
        last_launch_peer_drained: std::cell::Cell<bool>,
        capture: Option<Arc<dyn crate::CaptureSink>>,
    }

    impl Cuda {
        /// Monotonic identifier unique to this [`Cuda`] context instance.
        pub fn instance_id(&self) -> u64 {
            self.instance_id
        }
        pub fn new(_index: i32) -> anyhow::Result<Self> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn visible_device_count() -> anyhow::Result<usize> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn pci_bus_id(_index: i32) -> anyhow::Result<String> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn new_configured(_index: i32, _context: &CudaContext) -> anyhow::Result<Self> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn new_configured_defer_stack_limit(
            _index: i32,
            _context: &CudaContext,
        ) -> anyhow::Result<Self> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn info(&self) -> anyhow::Result<DeviceInfo> {
            anyhow::bail!("no cuda")
        }
        pub fn launch_limits(&self) -> anyhow::Result<LaunchLimits> {
            Ok(LaunchLimits::conservative())
        }
        pub fn function_limits(&self, _f: &Function) -> anyhow::Result<FunctionLimits> {
            Ok(FunctionLimits::conservative())
        }
        pub fn set_stack_limit(&self, _bytes: usize) -> anyhow::Result<()> {
            Ok(())
        }
        pub fn function_local_bytes(&self, _f: &Function) -> anyhow::Result<u32> {
            Ok(0)
        }
        pub fn granularity(&self) -> anyhow::Result<usize> {
            Ok(2 * 1024 * 1024)
        }
        pub fn supports_host_numa_vmm(&self) -> anyhow::Result<bool> {
            Ok(false)
        }
        pub fn host_numa_id(&self) -> anyhow::Result<Option<i32>> {
            Ok(None)
        }
        pub fn host_numa_granularity(&self, _numa_id: Option<i32>) -> anyhow::Result<usize> {
            Ok(2 * 1024 * 1024)
        }
        pub fn mem_info(&self) -> anyhow::Result<(u64, u64)> {
            Ok((0, 0))
        }
        pub fn reserve(&self, _size: u64, _hint: u64) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn map_at(&self, _va: u64, _size: u64) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn create(&self, _size: u64) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn create_host_numa(&self, _size: u64, _numa_id: Option<i32>) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn map_host_numa_at(
            &self,
            _va: u64,
            _size: u64,
            _numa_id: Option<i32>,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn unmap_vmm_segment(&self, _va: u64, _bytes: u64, _handle: u64) {}
        pub fn unmap(&self, _va: u64, _bytes: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn release_handle(&self, _handle: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn set_host_numa_access(
            &self,
            _va: u64,
            _bytes: u64,
            _numa_id: Option<i32>,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn map_handle(
            &self,
            _h: u64,
            _va: u64,
            _bytes: u64,
            _offset: u64,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn set_access(&self, _va: u64, _bytes: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn device_index(&self) -> i32 {
            self.index
        }
        pub fn context_handle(&self) -> u64 {
            0
        }
        pub fn current_context(&self) -> anyhow::Result<u64> {
            Ok(0)
        }
        pub fn pointer_context(&self, _ptr: u64) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn pointer_device_ordinal(&self, _ptr: u64) -> anyhow::Result<i32> {
            anyhow::bail!("no cuda")
        }
        pub fn can_access_peer(&self, _peer: i32) -> anyhow::Result<bool> {
            anyhow::bail!("no cuda")
        }
        pub fn enable_peer_access(&self, _peer_ctx: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn set_peer_devices(&mut self, devices: Vec<i32>) {
            self.peer_devices = devices;
        }
        pub fn peer_devices(&self) -> &[i32] {
            &self.peer_devices
        }
        pub fn set_launch_gate(&mut self, gate: Arc<LaunchGate>, rank: usize) {
            self.launch_gate = Some(gate);
            self.launch_rank = Some(rank);
        }
        pub fn clear_launch_gate(&mut self) {
            self.launch_gate = None;
            self.launch_rank = None;
        }
        /// The stub has no gate, so the generation is recorded and unused.
        pub fn set_launch_generation(&self, generation: u64) {
            self.launch_generation.set(generation);
        }
        pub fn set_capture(&mut self, capture: Option<Arc<dyn crate::CaptureSink>>) {
            self.capture = capture;
        }
        pub fn copy_htod(&self, _dst: u64, _src: &[u8]) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_htod_async(&self, _stream: u64, _dst: u64, _src: &[u8]) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_htod_batch_async(
            &self,
            _stream: u64,
            _src: &[u8],
            _copies: &[(u64, usize, usize)],
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_dtoh(&self, _dst: &mut [u8], _src: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_dtoh_in_context(
            &self,
            _context: u64,
            _dst: &mut [u8],
            _src: u64,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_dtoh_async(
            &self,
            _stream: u64,
            _dst: &mut [u8],
            _src: u64,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_dtoh_batch_async(
            &self,
            _stream: u64,
            _dst: &mut [u8],
            _copies: &[(usize, u64, usize)],
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_dtod_async(
            &self,
            _stream: u64,
            _dst: u64,
            _src: u64,
            _bytes: usize,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn copy_peer_async(
            &self,
            _stream: u64,
            dst: u64,
            dst_ctx: u64,
            src: u64,
            src_ctx: u64,
            bytes: usize,
        ) -> anyhow::Result<()> {
            if !crate::validate_copy_peer_async_args(dst, dst_ctx, src, src_ctx, bytes)? {
                return Ok(());
            }
            anyhow::ensure!(
                !self.launch_gate.as_ref().is_some_and(|g| g.copy_faulted()),
                "host DMA refused after a failed peer-copy epoch"
            );
            anyhow::bail!("no cuda")
        }
        #[cfg(test)]
        pub(crate) fn stub_for_test() -> Self {
            Self {
                device: 0,
                index: 0,
                instance_id: 1,
                peer_devices: Vec::new(),
                launch_gate: None,
                launch_rank: None,
                launch_generation: std::cell::Cell::new(0),
                launch_ordinal: std::cell::Cell::new(0),
                last_launch_peer_drained: std::cell::Cell::new(false),
                capture: None,
            }
        }
        pub fn stream_wait_event(&self, _stream: u64, _event: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        #[inline]
        pub fn last_launch_peer_drained(&self) -> bool {
            self.last_launch_peer_drained.get()
        }
        #[inline]
        pub fn is_peer_copy_graph(&self, _exec: u64) -> bool {
            false
        }
        pub fn register_copy_graph(&self, _exec: u64, _name: &str, _peer: bool, _complete: bool) {}
        pub fn prepare_mailbox_copy(&self, _graph: &str) -> anyhow::Result<Option<Function>> {
            Ok(None)
        }
        /// # Safety
        /// Same DEVICEMAP-pinned frame, kernel and stream contract as the CUDA
        /// build.
        pub unsafe fn upload_mailbox_sm(
            &self,
            _kernel: &Function,
            _stream: u64,
            _dst: u64,
            _src: *const u8,
            _len: usize,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        /// `cuMemcpyHtoDAsync` from a raw host pointer; the no-CUDA stub has
        /// no stream, so it always fails before reading `src`.
        ///
        /// # Safety
        /// The real implementation requires `src` to name `len` readable bytes
        /// that stay valid until `stream` is synchronised. This stub never
        /// dereferences it, but callers use the same contract for both builds.
        pub unsafe fn copy_htod_async_raw(
            &self,
            _stream: u64,
            _dst: u64,
            _src: *const u8,
            _len: usize,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        /// Whether native `cuMemcpyBatchAsync_v2` is available on this build.
        pub fn htod_batch_available(&self) -> bool {
            false
        }

        /// Batched `cuMemcpyBatchAsync_v2` from raw host pointers; the no-CUDA
        /// stub has no stream, so it always fails before reading any source.
        ///
        /// # Safety
        /// Every `(dst, src, len)` with `len > 0` requires `src` to name `len`
        /// readable bytes valid until `stream` is synchronised.
        pub unsafe fn copy_htod_batch_async_raw(
            &self,
            _stream: u64,
            _copies: &[(u64, *const u8, usize)],
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        /// `cuMemcpyDtoHAsync` into a raw host pointer; the no-CUDA stub has
        /// no stream, so it always fails before writing `dst`.
        ///
        /// # Safety
        /// The real implementation requires `dst` to name `len` writable
        /// bytes that stay valid until `stream` is synchronised. This stub
        /// never dereferences it, but callers use the same contract.
        pub unsafe fn copy_dtoh_async_raw(
            &self,
            _stream: u64,
            _dst: *mut u8,
            _src: u64,
            _len: usize,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }

        pub fn memset_d8(&self, _dst: u64, _value: u8, _bytes: usize) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn memset_d8_async(
            &self,
            _stream: u64,
            _dst: u64,
            _value: u8,
            _bytes: usize,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn map_host_at(&self, _va: u64, _size: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn load_module(&self, _image: &[u8]) -> anyhow::Result<Module> {
            anyhow::bail!("no cuda")
        }
        pub fn function(&self, _module: &Module, _name: &str) -> anyhow::Result<Function> {
            anyhow::bail!("no cuda")
        }
        pub fn module_global(&self, _module: &Module, _name: &str) -> anyhow::Result<(u64, usize)> {
            anyhow::bail!("no cuda")
        }
        pub fn boot_module_context(&self) -> BootModuleContext<'_> {
            BootModuleContext {
                _owner: std::marker::PhantomData,
            }
        }
        pub fn boot_graph_context(&self) -> Option<BootGraphContext<'_>> {
            if profiler_safe_enabled() {
                return None;
            }
            Some(BootGraphContext {
                _owner: std::marker::PhantomData,
            })
        }
        pub fn param_count(&self, _f: &Function) -> anyhow::Result<usize> {
            anyhow::bail!("no cuda")
        }
        pub fn parameter_widths(&self, _f: &Function) -> anyhow::Result<Arc<[usize]>> {
            anyhow::bail!("no cuda")
        }
        pub fn check_kernel_arguments(
            &self,
            _f: &Function,
            _args: &[Vec<u8>],
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn set_max_dynamic_smem(&self, _f: &Function, _b: u32) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_create(&self) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_add_kernel(
            &self,
            _g: u64,
            _d: &[u64],
            _f: &Function,
            _grid: [u32; 3],
            _block: [u32; 3],
            _smem: u32,
            _args: &AlignedArgs,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        #[allow(clippy::too_many_arguments)]
        pub fn graph_add_kernel_ref(
            &self,
            _g: u64,
            _d: &[u64],
            _f: &Function,
            _grid: [u32; 3],
            _block: [u32; 3],
            _smem: u32,
            _args: AlignedArgRef<'_>,
            _cached_widths: Option<&[usize]>,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_add_memcpy(
            &self,
            _g: u64,
            _d: &[u64],
            _dst: u64,
            _src: u64,
            _len: u64,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_add_empty(&self, _g: u64, _d: &[u64]) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_add_event_wait(
            &self,
            _g: u64,
            _d: &[u64],
            _event: u64,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_add_memset(
            &self,
            _g: u64,
            _d: &[u64],
            _a: u64,
            _p: MemsetParams,
        ) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_exec_destroy(&self, _e: u64) -> anyhow::Result<()> {
            Ok(())
        }

        pub fn graph_destroy(&self, _g: u64) -> anyhow::Result<()> {
            Ok(())
        }

        pub fn graph_add_dependency(&self, _g: u64, _f: u64, _t: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_add_dependencies(
            &self,
            _g: u64,
            from: &[u64],
            to: &[u64],
        ) -> anyhow::Result<()> {
            anyhow::ensure!(
                from.len() == to.len(),
                "graph_add_dependencies length mismatch: {} vs {}",
                from.len(),
                to.len()
            );
            if from.is_empty() {
                return Ok(());
            }
            anyhow::bail!("no cuda")
        }
        /// The stub has no graph node to attribute. The signature mirrors the
        /// CUDA impl so a non-cuda build of the CLI compiles; a caller that
        /// reaches it is already failing on the graph it is building.
        pub fn graph_set_kernel_attribute(
            &self,
            _node: u64,
            _id: u64,
            _value: &[u8],
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_instantiate(&self, _g: u64) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_instantiate_with_flags(&self, _g: u64, _f: u64) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        /// The stub has no executable to upload; this is a no-op for a
        /// non-cuda build. The boot seed's upload path is not reachable here
        /// because the graph loader refuses a GPU session, so the end-to-end
        /// check is the GPU ticket.
        pub fn graph_upload_async(&self, _e: u64, _s: u64) -> anyhow::Result<()> {
            Ok(())
        }
        pub fn graph_upload(&self, _e: u64, _s: u64) -> anyhow::Result<()> {
            Ok(())
        }
        pub fn set_function_attribute(
            &self,
            _f: &Function,
            _i: i32,
            _v: i32,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn func_param_info(
            &self,
            _f: &Function,
            _i: usize,
        ) -> anyhow::Result<Option<(usize, usize)>> {
            anyhow::bail!("no cuda")
        }
        pub fn stream_create(&self) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn stream_destroy(&self, _stream: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_launch(&self, e: u64, s: u64) -> anyhow::Result<()> {
            self.graph_launch_shaped(e, s, "graph_launch", BatchFingerprint::unshaped())
        }
        /// The stub has no device to launch on.
        pub fn graph_launch_shaped(
            &self,
            _e: u64,
            _s: u64,
            _graph: &str,
            _fingerprint: BatchFingerprint,
        ) -> anyhow::Result<()> {
            let _ = &self.capture;
            anyhow::bail!("no cuda")
        }
        /// The stub has no launch window to time.
        pub fn graph_launch_shaped_observed(
            &self,
            _e: u64,
            _s: u64,
            _graph: &str,
            _fingerprint: BatchFingerprint,
            _begin: Option<u64>,
            _end: Option<u64>,
        ) -> anyhow::Result<(u64, bool)> {
            let _ = &self.capture;
            anyhow::bail!("no cuda")
        }
        /// The stub has no device for a rank-local launch.
        pub fn graph_launch_local(&self, _e: u64, _s: u64) -> anyhow::Result<()> {
            let _ = &self.capture;
            anyhow::bail!("no cuda")
        }
        /// The stub has no device for an observed rank-local launch.
        pub fn graph_launch_local_observed(
            &self,
            _e: u64,
            _s: u64,
            _begin: Option<u64>,
            _end: Option<u64>,
        ) -> anyhow::Result<(u64, bool)> {
            let _ = &self.capture;
            anyhow::bail!("no cuda")
        }
        /// The stub retains no `CUgraph` templates for narrow-pair composition.
        pub fn graph_pair_note_template(
            &self,
            _exec: u64,
            _graph: u64,
            _peer_bind: bool,
            _all_binds_built: bool,
            _flags: Option<u64>,
        ) -> bool {
            false
        }
        /// The stub composes no parent `CUgraphExec`; callers take the fallback.
        pub fn graph_pair_exec(
            &self,
            _first_exec: u64,
            _second_exec: u64,
            _stream: u64,
            _launch_label: &str,
        ) -> anyhow::Result<Option<u64>> {
            Ok(None)
        }
        /// Placeholder gate entry for Entry 1 of chained narrow-split pairing:
        /// advances the stub ordinal without enqueueing a launch.
        pub fn graph_launch_gate_placeholder(
            &self,
            _exec: u64,
            _stream: u64,
            _graph: &str,
            _fingerprint: BatchFingerprint,
        ) -> anyhow::Result<()> {
            self.launch_ordinal.set(self.next_gate_ordinal());
            Ok(())
        }
        /// The stub has no device for an observed pair launch.
        pub fn graph_launch_pair_observed(
            &self,
            _execs: &[u64],
            _stream: u64,
            _graph: &str,
            _fingerprint: BatchFingerprint,
            _begin: Option<u64>,
            _end: Option<u64>,
            submitted_count: &mut usize,
        ) -> anyhow::Result<(u64, bool)> {
            *submitted_count = 0;
            let _ = &self.capture;
            anyhow::bail!("no cuda")
        }
        pub fn next_gate_ordinal(&self) -> u64 {
            self.launch_ordinal.get() + 1
        }
        /// The stub has no launch gate to vote on; the call is a no-op. It
        /// still advances the ordinal, so a CPU test that builds identities
        /// through the same `Cuda` collects the same sequence a device would.
        pub fn wait_launch_gate(
            &self,
            _graph: &str,
            _fingerprint: BatchFingerprint,
        ) -> anyhow::Result<()> {
            self.launch_ordinal.set(self.next_gate_ordinal());
            Ok(())
        }
        pub fn stream_sync(&self, _s: u64) -> anyhow::Result<()> {
            let _ = &self.capture;
            anyhow::bail!("no cuda")
        }
        pub fn stream_query(&self, _s: u64) -> anyhow::Result<bool> {
            anyhow::bail!("no cuda")
        }
        pub fn stream_wait_value32(&self, _s: u64, _addr: u64, _value: u32) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn event_sync(&self, _event: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn event_query(&self, _event: u64) -> anyhow::Result<bool> {
            anyhow::bail!("no cuda")
        }
        // Profiler stubs (see the real impl above; `EMBER_PROFILE`, docs/60).
        pub fn event_create(&self) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn event_create_disable_timing(&self) -> anyhow::Result<u64> {
            anyhow::bail!("no cuda")
        }
        pub fn event_record(&self, _event: u64, _stream: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn event_elapsed_ms(&self, _start: u64, _end: u64) -> anyhow::Result<f32> {
            anyhow::bail!("no cuda")
        }
        pub fn event_destroy(&self, _event: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn param_info(&self, _f: &Function, _i: usize) -> anyhow::Result<(usize, usize)> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_mem_stats(&self) -> anyhow::Result<crate::GraphMemStats> {
            anyhow::bail!("no cuda")
        }
        pub fn graph_mem_trim(&self) -> anyhow::Result<()> {
            Ok(())
        }
    }
}

pub use imp::{
    BootGraphContext, BootModuleContext, BoundGraphBuilder, BoundModuleLoader, Cuda, DeviceBuffer,
    Function, Module, Pinned, UploadPipeline,
};

/// Snapshot of CUDA's per-device graph asynchronous memory pool
/// (`cuDeviceGetGraphMemAttribute`).
///
/// Tracks physical memory associated with graphs containing async allocations
/// as well as driver-retained pool pages (`reserved_current - used_current`)
/// that [`Cuda::graph_mem_trim`] can return to free device VRAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphMemStats {
    /// `CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT` (bytes currently held by live graphs).
    pub used_current: u64,
    /// `CU_GRAPH_MEM_ATTR_USED_MEM_HIGH` (peak bytes held by graphs).
    pub used_high: u64,
    /// `CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT` (bytes reserved by the graph pool).
    pub reserved_current: u64,
    /// `CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH` (peak bytes reserved by the graph pool).
    pub reserved_high: u64,
}

impl GraphMemStats {
    /// Bytes reserved by the driver's graph memory pool beyond what live graphs
    /// currently use (`reserved_current.saturating_sub(used_current)`).
    #[must_use]
    pub const fn reclaimable(self) -> u64 {
        self.reserved_current.saturating_sub(self.used_current)
    }
}

#[cfg(feature = "cuda")]
impl Cuda {
    /// Query CUDA's per-device graph memory pool attributes via
    /// `cuDeviceGetGraphMemAttribute` (`value` type = `cuuint64_t`).
    pub fn graph_mem_stats(&self) -> anyhow::Result<GraphMemStats> {
        use cudarc::driver::sys;
        let query = |label: &str, attr: sys::CUgraphMem_attribute| -> anyhow::Result<u64> {
            let mut value: u64 = 0;
            // SAFETY: `self.device` is a valid `CUdevice` opened by `Cuda::new`;
            // every `CU_GRAPH_MEM_ATTR_*` attribute writes one `cuuint64_t`
            // (`u64`) into the live local `value` and retains no pointer.
            unsafe {
                imp::check(
                    label,
                    sys::cuDeviceGetGraphMemAttribute(
                        self.device,
                        attr,
                        std::ptr::addr_of_mut!(value).cast(),
                    ),
                )?;
            }
            Ok(value)
        };
        Ok(GraphMemStats {
            used_current: query(
                "cuDeviceGetGraphMemAttribute(USED_MEM_CURRENT)",
                sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT,
            )?,
            used_high: query(
                "cuDeviceGetGraphMemAttribute(USED_MEM_HIGH)",
                sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH,
            )?,
            reserved_current: query(
                "cuDeviceGetGraphMemAttribute(RESERVED_MEM_CURRENT)",
                sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
            )?,
            reserved_high: query(
                "cuDeviceGetGraphMemAttribute(RESERVED_MEM_HIGH)",
                sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH,
            )?,
        })
    }

    /// Release unused physical pages cached in this device's CUDA graph memory
    /// pool (`cuDeviceGraphMemTrim`). Live graph executables and allocations in
    /// use are unaffected.
    pub fn graph_mem_trim(&self) -> anyhow::Result<()> {
        use cudarc::driver::sys;
        // SAFETY: `self.device` is a valid `CUdevice` opened by `Cuda::new`;
        // `cuDeviceGraphMemTrim` takes no pointer and releases only unreferenced
        // pages from the device's asynchronous graph memory pool.
        unsafe {
            imp::check(
                "cuDeviceGraphMemTrim",
                sys::cuDeviceGraphMemTrim(self.device),
            )
        }
    }

    /// The context current on this host thread, without rebinding it.
    pub fn current_context(&self) -> anyhow::Result<u64> {
        use cudarc::driver::sys;
        let mut current: sys::CUcontext = std::ptr::null_mut();
        // SAFETY: the driver writes one context handle to the live local.
        unsafe { imp::check("cuCtxGetCurrent", sys::cuCtxGetCurrent(&mut current))? };
        Ok(current as u64)
    }

    pub fn pointer_context(&self, ptr: u64) -> anyhow::Result<u64> {
        use cudarc::driver::sys;
        let mut owner: sys::CUcontext = std::ptr::null_mut();
        // SAFETY: CONTEXT writes one CUcontext into `owner`. The driver
        // validates the device address; the host never dereferences it.
        unsafe {
            imp::check(
                "cuPointerGetAttribute(CONTEXT)",
                sys::cuPointerGetAttribute(
                    std::ptr::addr_of_mut!(owner).cast(),
                    sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                    ptr as sys::CUdeviceptr,
                ),
            )?;
        }
        Ok(owner as u64)
    }

    pub fn pointer_device_ordinal(&self, ptr: u64) -> anyhow::Result<i32> {
        use cudarc::driver::sys;
        let mut ordinal: i32 = -1;
        // SAFETY: DEVICE_ORDINAL writes one int into `ordinal`; the driver
        // validates the device address and retains no host pointer.
        unsafe {
            imp::check(
                "cuPointerGetAttribute(DEVICE_ORDINAL)",
                sys::cuPointerGetAttribute(
                    std::ptr::addr_of_mut!(ordinal).cast(),
                    sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                    ptr as sys::CUdeviceptr,
                ),
            )?;
        }
        Ok(ordinal)
    }
}

/// Run `f` with `context` current on the calling thread, then make the
/// thread's previous context (none, on a fresh thread) current again, also
/// when `f` unwinds.
///
/// A helper thread can then make a driver call on a rank's behalf —
/// `cuMemHostAlloc` needs a current context — without creating one: a primary
/// or a new context costs device memory a full card does not have. A
/// `PORTABLE` allocation made this way belongs to no context, so it outlives
/// the call. When the restore fails, `f`'s result is dropped before the error
/// returns, while `context` is still current on this thread.
///
/// # Safety
///
/// `context` must be a [`Cuda::context_handle`] whose context stays alive (no
/// `Drop for Cuda` destroys it) until this returns; binding a destroyed
/// context hands the driver a dangling handle.
#[cfg(feature = "cuda")]
pub unsafe fn with_context_on_this_thread<R>(
    context: u64,
    f: impl FnOnce() -> R,
) -> anyhow::Result<R> {
    use cudarc::driver::sys;

    /// Makes the thread's previous context current again when `f` unwinds.
    struct Restore(sys::CUcontext);

    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: `self.0` was current on this thread when the call began
            // (or null, which unbinds); rebinding it touches only this
            // thread's binding. An unwind has no error path, so the result is
            // dropped.
            let _ = unsafe { sys::cuCtxSetCurrent(self.0) };
        }
    }

    let mut previous: sys::CUcontext = std::ptr::null_mut();
    // SAFETY: the driver writes one context handle to the live local.
    unsafe { imp::check("cuCtxGetCurrent", sys::cuCtxGetCurrent(&mut previous))? };
    // SAFETY: the caller keeps `context` alive until this returns (the
    // function's contract), and it is a handle `cuCtxCreate_v4` returned, so
    // binding it on this thread is the driver's ordinary multi-thread use of
    // one context.
    unsafe {
        imp::check(
            "cuCtxSetCurrent",
            sys::cuCtxSetCurrent(context as sys::CUcontext),
        )?
    };
    let restore = Restore(previous);
    let out = f();
    std::mem::forget(restore);
    // SAFETY: as in `Restore::drop`; on failure `out` drops on the way out
    // with `context` still current and still alive.
    unsafe { imp::check("cuCtxSetCurrent", sys::cuCtxSetCurrent(previous))? };
    Ok(out)
}

/// The stub build has no context to bind: `f` runs as is, as the stub
/// [`Pinned`] needs none.
///
/// # Safety
///
/// Nothing in this build; callers keep the CUDA build's contract.
#[cfg(not(feature = "cuda"))]
pub unsafe fn with_context_on_this_thread<R>(
    _context: u64,
    f: impl FnOnce() -> R,
) -> anyhow::Result<R> {
    Ok(f())
}

#[cfg(feature = "cuda")]
pub(crate) fn graph_add_dependency_raw(graph: u64, from: u64, to: u64) -> anyhow::Result<()> {
    use cudarc::driver::sys;
    // SAFETY: both nodes belong to this graph. The driver reads one pair; a
    // null edge-data pointer requests its ordinary full-completion edge.
    unsafe {
        imp::check(
            "cuGraphAddDependencies",
            sys::cuGraphAddDependencies_v2(
                graph as sys::CUgraph,
                &(from as sys::CUgraphNode),
                &(to as sys::CUgraphNode),
                std::ptr::null(),
                1,
            ),
        )
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn graph_add_dependencies_raw(
    graph: u64,
    from: &[u64],
    to: &[u64],
) -> anyhow::Result<()> {
    use cudarc::driver::sys;
    anyhow::ensure!(
        from.len() == to.len(),
        "graph_add_dependencies length mismatch: {} vs {}",
        from.len(),
        to.len()
    );
    if from.is_empty() {
        return Ok(());
    }
    const INLINE: usize = 64;
    if from.len() <= INLINE {
        let mut from_nodes = [std::ptr::null_mut(); INLINE];
        let mut to_nodes = [std::ptr::null_mut(); INLINE];
        for (dst, &src) in from_nodes.iter_mut().zip(from) {
            *dst = src as sys::CUgraphNode;
        }
        for (dst, &src) in to_nodes.iter_mut().zip(to) {
            *dst = src as sys::CUgraphNode;
        }
        // SAFETY: `graph` and every entry of `from[..len]` and `to[..len]` are
        // live node handles belonging to `graph`. Both stack arrays hold
        // `from.len()` initialized `CUgraphNode` entries; a null edge-data
        // pointer requests ordinary full-completion edges and the driver copies
        // the arrays during this call without retaining pointers.
        unsafe {
            imp::check(
                "cuGraphAddDependencies",
                sys::cuGraphAddDependencies_v2(
                    graph as sys::CUgraph,
                    from_nodes.as_ptr(),
                    to_nodes.as_ptr(),
                    std::ptr::null(),
                    from.len(),
                ),
            )
        }
    } else {
        let from_nodes: Vec<sys::CUgraphNode> =
            from.iter().map(|&n| n as sys::CUgraphNode).collect();
        let to_nodes: Vec<sys::CUgraphNode> = to.iter().map(|&n| n as sys::CUgraphNode).collect();
        // SAFETY: `graph` and every entry of `from_nodes` and `to_nodes` are
        // live handles belonging to `graph`. Both `Vec`s have equal length
        // `from_nodes.len()`; a null edge-data pointer requests ordinary
        // full-completion edges and the driver copies the arrays during this
        // call without retaining pointers.
        unsafe {
            imp::check(
                "cuGraphAddDependencies",
                sys::cuGraphAddDependencies_v2(
                    graph as sys::CUgraph,
                    from_nodes.as_ptr(),
                    to_nodes.as_ptr(),
                    std::ptr::null(),
                    from_nodes.len(),
                ),
            )
        }
    }
}

impl Cuda {
    #[cfg(feature = "cuda")]
    pub fn graph_add_dependency(&self, graph: u64, from: u64, to: u64) -> anyhow::Result<()> {
        graph_add_dependency_raw(graph, from, to)
    }

    /// Add `from.len()` dependency edges `(from[i] -> to[i])` to `graph` in one
    /// driver call, replacing per-edge `cuGraphAddDependencies_v2` calls during
    /// graph instantiation.
    #[cfg(feature = "cuda")]
    pub fn graph_add_dependencies(
        &self,
        graph: u64,
        from: &[u64],
        to: &[u64],
    ) -> anyhow::Result<()> {
        graph_add_dependencies_raw(graph, from, to)
    }

    /// Device-to-host copy that has completed on return.
    ///
    /// `None` is the synchronous [`Cuda::copy_dtoh`]. `Some(stream)` enqueues
    /// the copy on that stream and synchronizes it alone, so the read waits
    /// for what the caller ordered that stream behind and for nothing a
    /// later launch put on another stream.
    pub fn copy_dtoh_on(&self, side: Option<u64>, dst: &mut [u8], src: u64) -> anyhow::Result<()> {
        match side {
            Some(stream) => {
                self.copy_dtoh_async(stream, dst, src)?;
                self.stream_sync(stream)
            }
            None => self.copy_dtoh(dst, src),
        }
    }
}

/// The launch-capture seam.
///
/// The session installs one of these only when `EMBER_CAPTURE` is set. Every
/// hook runs on the launching thread; `before_launch` runs immediately before
/// the world gate and `cuGraphLaunch`, `after_launch` immediately after a
/// successful `cuGraphLaunch`, `after_sync` after a successful
/// `cuStreamSynchronize`, and `after_event_sync` after a successful
/// `cuEventSynchronize`. A decode step that is event-synced rather than
/// stream-synced therefore still gets its after-image. Implementations report
/// their own failures and must not change the launch result.
pub trait CaptureSink: Send + Sync {
    fn before_launch(&self, cuda: &Cuda, exec: u64, stream: u64);
    fn after_launch(&self, cuda: &Cuda, stream: u64);
    fn after_sync(&self, cuda: &Cuda, stream: u64);
    fn after_event_sync(&self, cuda: &Cuda);
}

/// A typed refusal for a kernel-argument layout the driver would read past.
///
/// Every variant is decided from package bytes plus the loaded function's
/// parameter table, before `cuGraphAddKernelNode` sees a pointer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ArgumentRefusal {
    /// The node supplies fewer argument blobs than the kernel has parameters.
    #[error("kernel takes {params} parameter(s) but the node supplies {args}")]
    TooFewArguments { args: usize, params: usize },
    /// Argument `index` is shorter than the parameter the driver reads from it.
    #[error("kernel parameter {index} reads {width} B but its argument is {got} B")]
    ShortArgument {
        index: usize,
        got: usize,
        width: usize,
    },
    /// The 64-byte-rounded layout does not fit the host address space.
    #[error("kernel argument layout overflows the host address space")]
    LayoutOverflow,
    /// The host allocation for the layout failed.
    #[error("kernel argument allocation of {0} B failed")]
    AllocationFailed(usize),
}

/// Refuse argument blobs that cannot serve the parameters the driver reads.
///
/// The check is directional on purpose. The driver reads parameter `i` at the
/// pointer supplied for `i`, exactly `width` bytes, whether or not the caller
/// supplied that many; it also reads exactly `widths.len()` pointers. So:
///
/// * fewer blobs than parameters is a read past the pointer array;
/// * a blob shorter than its parameter is a read past the blob;
/// * extra blobs and longer blobs are harmless — the driver never looks at the
///   surplus.
///
/// This is the package-input invariant behind [`AlignedArgs`] and
/// [`Cuda::graph_add_kernel`]: a signed-but-wrong graph record can declare a
/// four-byte final argument where the loaded kernel reads a 128-byte tensor
/// map, and the old unchecked layout let the driver copy 124 bytes past the
/// allocation. Refusing here turns that into a boot error.
pub fn check_kernel_argument_widths(
    widths: &[usize],
    args: &[Vec<u8>],
) -> Result<(), ArgumentRefusal> {
    check_argument_lengths(widths, args.iter().map(Vec::len))
}

fn check_argument_lengths(
    widths: &[usize],
    lengths: impl Iterator<Item = usize>,
) -> Result<(), ArgumentRefusal> {
    let mut length = lengths;
    for (index, &width) in widths.iter().enumerate() {
        let Some(got) = length.next() else {
            return Err(ArgumentRefusal::TooFewArguments {
                args: index,
                params: widths.len(),
            });
        };
        if got < width {
            return Err(ArgumentRefusal::ShortArgument { index, got, width });
        }
    }
    Ok(())
}

/// A 64-byte aligned buffer holding one node's arguments back to back.
///
/// Tensor-map arguments (128 B) must be 64-byte aligned; a plain `Vec<u8>` is
/// only guaranteed alignment 1, which is why `cuGraphAddKernelNode` rejects a
/// node that carries TMA descriptors. Each argument occupies a block rounded
/// up to 64 bytes; padding is initialized even when reusing an older block.
///
/// The layout is fallible: a sum that overflows `usize` or a `Layout` the
/// allocator cannot represent is a typed refusal, never a wrapped size that
/// would under-allocate the copies below.
#[derive(Default)]
pub struct AlignedArgs {
    storage: Vec<ArgBlock>,
    /// Only published after all slots have been initialized.
    offsets: Vec<(usize, usize)>,
}

#[repr(C, align(64))]
struct ArgBlock([std::mem::MaybeUninit<u8>; 64]);

/// Borrowed view of one kernel node's 64-byte-aligned parameter blocks.
#[derive(Clone, Copy)]
pub struct AlignedArgRef<'a> {
    ptr: NonNull<u8>,
    offsets: &'a [(usize, usize)],
}

impl<'a> AlignedArgRef<'a> {
    /// The declared byte length of every argument, in order. `graph_add_kernel_ref`
    /// checks these against the driver's parameter widths.
    pub fn lengths(&self) -> impl ExactSizeIterator<Item = usize> + 'a {
        self.offsets.iter().map(|(_, len)| *len)
    }

    /// Invoke `f` with the argument pointer table without heap-allocating for
    /// kernels with up to 48 parameters (every shipped kernel fits on the
    /// stack). Falls back to [`Self::pointers`] for wider parameter lists.
    pub fn with_pointers<R>(&self, f: impl FnOnce(&mut [*mut std::ffi::c_void]) -> R) -> R {
        const INLINE: usize = 48;
        let count = self.offsets.len();
        if count <= INLINE {
            let mut stack = [std::mem::MaybeUninit::<*mut std::ffi::c_void>::uninit(); INLINE];
            for (slot, &(off, _)) in stack.iter_mut().zip(self.offsets) {
                // SAFETY: `AlignedArgs::pack` records each offset inside an
                // initialized slot, and its backing allocation outlives `'a`.
                slot.write(unsafe { self.ptr.as_ptr().add(off) as *mut std::ffi::c_void });
            }
            // SAFETY: the loop above initialized the first `count` entries of
            // `stack` (`count == self.offsets.len() <= INLINE`), and
            // `MaybeUninit<*mut c_void>` has the same layout as `*mut c_void`.
            let ptrs = unsafe {
                std::slice::from_raw_parts_mut(
                    stack.as_mut_ptr().cast::<*mut std::ffi::c_void>(),
                    count,
                )
            };
            f(ptrs)
        } else {
            let mut heap = self.pointers();
            f(&mut heap)
        }
    }

    pub fn pointers(&self) -> Vec<*mut std::ffi::c_void> {
        self.offsets
            .iter()
            // SAFETY: every recorded offset lies inside the live backing
            // allocation (at least 64 bytes), which outlives `'a`.
            .map(|(off, _)| unsafe { self.ptr.as_ptr().add(*off) as *mut std::ffi::c_void })
            .collect()
    }
}

/// Record each argument's aligned offset and declared length. An empty
/// argument needs one block; an empty parameter list needs none.
fn compute_aligned_offsets_iter<'a, I>(
    args: I,
    offsets: &mut Vec<(usize, usize)>,
) -> Result<usize, ArgumentRefusal>
where
    I: ExactSizeIterator<Item = &'a [u8]>,
{
    offsets.clear();
    offsets.reserve(args.len());
    let mut total = 0usize;
    for a in args {
        let len = a.len().max(1);
        // Round each block up to 64 so every argument starts aligned.
        // `checked_add` is the overflow guard: the multiplication cannot
        // overflow because `padded <= len + 63`.
        let padded = len.checked_add(63).ok_or(ArgumentRefusal::LayoutOverflow)? / 64 * 64;
        let offset = total;
        total = total
            .checked_add(padded)
            .ok_or(ArgumentRefusal::LayoutOverflow)?;
        offsets.push((offset, a.len()));
    }
    Ok(total)
}

/// Write one argument into its 64-byte-aligned, 64-byte-rounded slot, filling
/// both payload and trailing zero padding in a single aligned write so each
/// cache line is touched once with no separate `memset` pass.
///
/// # Safety
/// `dst` must be 64-byte aligned, valid for `src.len().max(1).div_ceil(64) * 64`
/// writable bytes, and disjoint from `src`.
#[inline(always)]
unsafe fn write_aligned_arg_slot(dst: *mut u8, src: &[u8]) {
    match src.len() {
        8 => {
            let word = u64::from_ne_bytes([
                src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
            ]);
            // SAFETY: `dst` is 64-byte aligned and valid for 64 bytes.
            unsafe {
                dst.cast::<[u64; 8]>().write([word, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
        4 => {
            let word = u32::from_ne_bytes([src[0], src[1], src[2], src[3]]);
            // SAFETY: `dst` is 64-byte aligned and valid for 64 bytes.
            unsafe {
                dst.cast::<[u32; 16]>()
                    .write([word, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
        0 => {
            // SAFETY: `dst` is 64-byte aligned and valid for 64 bytes.
            unsafe {
                dst.cast::<[u64; 8]>().write([0; 8]);
            }
        }
        len => {
            let padded = len.div_ceil(64) * 64;
            // SAFETY: caller guarantees `dst` is valid for `padded >= len` bytes
            // and disjoint from `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, len);
                if padded > len {
                    std::ptr::write_bytes(dst.add(len), 0, padded - len);
                }
            }
        }
    }
}

impl AlignedArgs {
    pub fn new(args: &[Vec<u8>]) -> Result<Self, ArgumentRefusal> {
        let mut packed = Self::default();
        packed.pack(args)?;
        Ok(packed)
    }

    /// Replace the previous node's values. `cuGraphAddKernelNode` copies both
    /// the pointer table and its pointees during the call, so the next node
    /// can reuse this storage even if the graph template stays live.
    pub fn pack(&mut self, args: &[Vec<u8>]) -> Result<AlignedArgRef<'_>, ArgumentRefusal> {
        self.pack_slices(args.iter().map(Vec::as_slice))
    }

    /// Zero-allocation slice-iterator counterpart to [`Self::pack`], packing
    /// raw argument slices directly from a flat byte slab (such as
    /// `ember_core::graph::CompactGraph`) into 64-byte-aligned slots.
    pub fn pack_slices<'a, I>(&mut self, args: I) -> Result<AlignedArgRef<'_>, ArgumentRefusal>
    where
        I: ExactSizeIterator<Item = &'a [u8]> + Clone,
    {
        // On a refused layout leave no offsets pointing past the old storage.
        let mut offsets = std::mem::take(&mut self.offsets);
        let size = compute_aligned_offsets_iter(args.clone(), &mut offsets)?;
        let blocks = size / 64;
        if blocks > self.storage.len() {
            std::alloc::Layout::array::<ArgBlock>(blocks)
                .map_err(|_| ArgumentRefusal::LayoutOverflow)?;
            self.storage
                .try_reserve_exact(blocks - self.storage.len())
                .map_err(|_| ArgumentRefusal::AllocationFailed(size))?;
            self.storage
                .resize_with(blocks, || ArgBlock([std::mem::MaybeUninit::uninit(); 64]));
        }
        let base = self.storage.as_mut_ptr().cast::<u8>();
        for (arg, &(offset, _)) in args.zip(&offsets) {
            // SAFETY: ArgBlock has 64-byte size and alignment. Each offset
            // names a disjoint rounded slot within `size` allocated bytes;
            // `arg` is external to this exclusively borrowed buffer.
            unsafe { write_aligned_arg_slot(base.add(offset), arg) };
        }
        self.offsets = offsets;
        Ok(self.as_ref())
    }

    /// Borrow this block as an [`AlignedArgRef`].
    pub fn as_ref(&self) -> AlignedArgRef<'_> {
        AlignedArgRef {
            ptr: NonNull::new(self.storage.as_ptr().cast_mut().cast()).expect("non-null Vec base"),
            offsets: &self.offsets,
        }
    }

    /// Invoke `f` with the argument pointer table without heap-allocating for
    /// kernels with up to 48 parameters (every shipped kernel fits on the
    /// stack). Falls back to [`Self::pointers`] for wider parameter lists.
    pub fn with_pointers<R>(&self, f: impl FnOnce(&mut [*mut std::ffi::c_void]) -> R) -> R {
        self.as_ref().with_pointers(f)
    }

    pub fn pointers(&self) -> Vec<*mut std::ffi::c_void> {
        self.as_ref().pointers()
    }
}

/// Copy one allocation's extents from the package into its device mapping.
///
/// The source is sequential per storage file (see `ember_core::load`), so this
/// reads forward through the file and writes at each extent's destination
/// offset.
pub fn upload_allocation(
    cuda: &Cuda,
    pkg: &mut Package,
    dir: &Directory,
    plan: &LoadPlan,
    schedule: &LoadSchedule,
    name: &str,
    up: &mut UploadPipeline,
) -> anyhow::Result<u64> {
    let alloc = plan
        .allocations
        .iter()
        .find(|a| a.name == name)
        .ok_or_else(|| anyhow::anyhow!("no allocation {name}"))?;
    let device = dir
        .device(name)
        .ok_or_else(|| anyhow::anyhow!("no device {name}"))?;
    let steps: Vec<_> = schedule
        .steps
        .iter()
        .filter(|s| s.allocation == name)
        .collect();
    if steps.is_empty() {
        return Ok(0);
    }
    // Coalesce steps that are contiguous in both the payload and the destination:
    // one read and one copy per run instead of one per extent. A 0.8B package has
    // thousands of extents, and each one used to cost a seek, a read and a
    // synchronous copy that the next read then waited for.
    let mut runs: Vec<(u64, u64, usize)> = Vec::new();
    for s in steps {
        let dst = alloc.va.checked_add(s.dst_offset).ok_or_else(|| {
            anyhow::anyhow!(
                "upload destination {:#x} + {:#x} overflows u64",
                alloc.va,
                s.dst_offset
            )
        })?;
        match runs.last_mut() {
            Some((p, d, l))
                if p.checked_add(*l as u64) == Some(s.payload_offset)
                    && d.checked_add(*l as u64) == Some(dst) =>
            {
                *l = l.checked_add(s.len as usize).ok_or_else(|| {
                    anyhow::anyhow!("coalesced upload run length overflows usize")
                })?;
            }
            _ => runs.push((s.payload_offset, dst, s.len as usize)),
        }
    }
    let mut written = 0u64;
    for (payload, dst, len) in runs {
        up.submit(cuda, pkg, payload, dst, len)?;
        written += len as u64;
    }
    let _ = device;
    Ok(written)
}

/// Order one staged chunk's `(dst, src_offset, len)` copies to maximize
/// `cuMemcpyBatchAsync_v2` coalescing while strictly preserving last-writer
/// semantics if any two destination ranges overlap.
///
/// `htod_batch::submit_runs` requires ascending, disjoint device destinations
/// inside each native batch. Stored weight runs are ordered by file offset, so
/// sharded tensors in a single 64 MiB read frequently target out-of-order (but
/// pairwise-disjoint) device VAs. When every piece in the chunk has a disjoint
/// destination range, sorting into `scratch` by `dst` lets all of them share
/// the minimum number of driver batches; if any destination range overlaps (or
/// overflows `u64`), the original input order is returned untouched so
/// `submit_runs` splits at the overlap and preserves exact last-writer order.
pub(crate) fn order_staged_copies_for_batch<'a>(
    copies: &'a [(u64, usize, usize)],
    scratch: &'a mut Vec<(u64, usize, usize)>,
) -> &'a [(u64, usize, usize)] {
    if copies.len() < 2 {
        return copies;
    }
    let already_ascending_disjoint = copies.windows(2).all(|w| {
        w[0].0
            .checked_add(w[0].2 as u64)
            .is_some_and(|end| end <= w[1].0)
    });
    if already_ascending_disjoint {
        return copies;
    }
    scratch.clear();
    scratch.extend_from_slice(copies);
    scratch.sort_unstable_by_key(|&(dst, _, _)| dst);
    let pairwise_disjoint = scratch.windows(2).all(|w| {
        w[0].0
            .checked_add(w[0].2 as u64)
            .is_some_and(|end| end <= w[1].0)
    });
    if pairwise_disjoint {
        scratch.as_slice()
    } else {
        copies
    }
}

/// Upload a stored read plan through the staging pipeline.
///
/// Each run is read once, chunk by chunk, straight into a pinned slot; the
/// pieces that fall inside the current chunk are collected and queued onto
/// that slot's stream via [`UploadPipeline::copy_staged_batch`]
/// (`cuMemcpyBatchAsync_v2` when multiple disjoint pieces land in the same
/// chunk, with automatic scalar fallback). Reads therefore overlap the copies
/// queued on the other slots, which is the whole point of the pipeline: the
/// run is read once even when its pieces share bytes.
///
/// When a run's pieces are sorted by `run_offset` (the invariant of
/// `StoredReadPlan`), chunks advance a monotonic piece cursor for
/// `O(chunks + pieces)` total work; an unsorted synthetic plan falls back to a
/// full per-chunk scan.
///
/// Returns the number of stored bytes read (== `plan.stored_bytes`).
pub fn upload_stored_plan(
    cuda: &Cuda,
    plan: &ember_core::StoredReadPlan,
    reader: &mut ember_core::PayloadReader,
    up: &mut UploadPipeline,
) -> anyhow::Result<u64> {
    let chunk = up.chunk();
    let mut uploaded = 0u64;
    let mut copied = 0u64;
    let mut batch_copies: Vec<(u64, usize, usize)> = Vec::new();
    let mut sorted_copies: Vec<(u64, usize, usize)> = Vec::new();
    for run in &plan.runs {
        // `StoredReadPlan` orders `run.pieces` by `run_offset`, so chunks can
        // track a monotonic cursor (`O(Chunks + Pieces)`) instead of rescanning
        // every piece per chunk (`O(Chunks * Pieces)`). Keep the full-scan
        // fallback for any synthetic unsorted plan.
        let sorted = run
            .pieces
            .windows(2)
            .all(|w| w[0].run_offset <= w[1].run_offset);
        let mut piece_cursor = 0usize;
        let mut done = 0u64;
        while done < run.bytes {
            let n = ((run.bytes - done) as usize).min(chunk);
            let offset = run
                .offset
                .checked_add(done)
                .ok_or_else(|| anyhow::anyhow!("stored run offset overflows u64"))?;
            let slot = up.stage(cuda, n, |buf| {
                reader.read_stored(&run.source, offset, buf)?;
                Ok(())
            })?;
            let chunk_start = done;
            let chunk_end = done + n as u64;
            batch_copies.clear();
            if sorted {
                while piece_cursor < run.pieces.len()
                    && run.pieces[piece_cursor]
                        .run_offset
                        .saturating_add(run.pieces[piece_cursor].bytes)
                        <= chunk_start
                {
                    piece_cursor += 1;
                }
                for piece in &run.pieces[piece_cursor..] {
                    if piece.run_offset >= chunk_end {
                        break;
                    }
                    let start = piece.run_offset.max(chunk_start);
                    let end = piece.run_offset.saturating_add(piece.bytes).min(chunk_end);
                    if end <= start {
                        continue;
                    }
                    let src = (start - chunk_start) as usize;
                    let dst = piece.destination + (start - piece.run_offset);
                    let len = (end - start) as usize;
                    batch_copies.push((dst, src, len));
                    copied += end - start;
                }
            } else {
                for piece in &run.pieces {
                    let start = piece.run_offset.max(chunk_start);
                    let end = piece.run_offset.saturating_add(piece.bytes).min(chunk_end);
                    if end <= start {
                        continue;
                    }
                    let src = (start - chunk_start) as usize;
                    let dst = piece.destination + (start - piece.run_offset);
                    let len = (end - start) as usize;
                    batch_copies.push((dst, src, len));
                    copied += end - start;
                }
            }
            if !batch_copies.is_empty() {
                let ordered = order_staged_copies_for_batch(&batch_copies, &mut sorted_copies);
                up.copy_staged_batch(cuda, slot, ordered)?;
            }
            up.commit_staged(cuda, slot)?;
            done += n as u64;
            uploaded += n as u64;
        }
    }
    up.finish(cuda)?;
    if uploaded != plan.stored_bytes {
        anyhow::bail!(
            "stored upload read {uploaded} bytes, plan declares {}",
            plan.stored_bytes
        );
    }
    if copied != plan.logical_bytes {
        anyhow::bail!(
            "stored upload copied {copied} destination bytes, plan declares {}",
            plan.logical_bytes
        );
    }
    Ok(uploaded)
}

#[cfg(all(test, feature = "cuda"))]
#[rustfmt::skip]
#[path = "lib/tests.rs"]
mod tests;

/// A stable fingerprint of one wave launch's batch shape.
///
/// The lane count is compared exactly. The group list is compared by a fixed
/// FNV-1a digest plus the group count, so the fingerprint is `Copy` and never
/// retains the group allocation while still catching a different split of the
/// same total.
///
/// A *refused* fingerprint marks a wave whose admission was rejected (for
/// example, a 32-lane wave that wanted more pages than the pool has free). It
/// is never equal to an admitted shape or to the private unshaped legacy
/// value, so a rank that refused and a rank that admitted cannot release the
/// same launch generation together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchFingerprint {
    lanes: usize,
    group_count: usize,
    group_digest: u64,
    /// The physical request rows the wave stages, hashed in ascending order.
    /// `slot_count == 0` means the fingerprint names no rows (the legacy
    /// constructors and a wave with no live lane).
    slot_count: usize,
    slot_digest: u64,
    refused: bool,
    unshaped: bool,
}

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Streaming FNV-1a accumulator for wave group widths, avoiding temporary
/// `Vec<usize>` or stack-buffer staging when building a [`BatchFingerprint`].
#[derive(Debug, Clone, Copy)]
pub struct BatchGroupHasher {
    count: usize,
    digest: u64,
}

impl BatchGroupHasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            digest: FNV1A_OFFSET,
        }
    }

    #[inline]
    pub fn push(&mut self, width: usize) {
        self.count += 1;
        // A one-byte width has only zeros after its low byte in LE order.
        // XOR with zero is a no-op, so all word-size FNV multiplies fold to one.
        if width <= u8::MAX as usize {
            const WORD_PRIME: u64 = FNV1A_PRIME.wrapping_pow(usize::BITS / u8::BITS);
            self.digest = (self.digest ^ width as u64).wrapping_mul(WORD_PRIME);
            return;
        }
        for byte in width.to_le_bytes() {
            self.digest ^= u64::from(byte);
            self.digest = self.digest.wrapping_mul(FNV1A_PRIME);
        }
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Finalize into a [`BatchFingerprint`] using `slots` (which may be
    /// unsorted; already-sorted slices take the zero-copy fast path).
    #[inline]
    pub fn finish_with_slots(self, lanes: usize, slots: &[i64]) -> BatchFingerprint {
        BatchFingerprint {
            lanes,
            group_count: self.count,
            group_digest: self.digest,
            slot_count: slots.len(),
            slot_digest: fnv1a_slots(slots),
            refused: false,
            unshaped: false,
        }
    }
}

impl Default for BatchGroupHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchFingerprint {
    /// Unpack raw fields for lock-free atomic storage inside [`LaunchGate`].
    #[inline]
    pub(crate) const fn to_raw_parts(self) -> (usize, usize, u64, usize, u64, u8) {
        let flags = (self.refused as u8) | ((self.unshaped as u8) << 1);
        (
            self.lanes,
            self.group_count,
            self.group_digest,
            self.slot_count,
            self.slot_digest,
            flags,
        )
    }

    /// Reconstruct from raw fields stored atomically inside [`LaunchGate`].
    #[inline]
    pub(crate) const fn from_raw_parts(
        lanes: usize,
        group_count: usize,
        group_digest: u64,
        slot_count: usize,
        slot_digest: u64,
        flags: u8,
    ) -> Self {
        Self {
            lanes,
            group_count,
            group_digest,
            slot_count,
            slot_digest,
            refused: (flags & 1) != 0,
            unshaped: (flags & 2) != 0,
        }
    }

    /// Fingerprint the admitted wave: `lanes` ranks split into `groups` page
    /// counts. The rows are not named; use [`Self::new_with_slots`] when the
    /// wave has physical lanes.
    pub fn new(lanes: usize, groups: &[usize]) -> Self {
        Self {
            lanes,
            group_count: groups.len(),
            group_digest: fnv1a_groups(groups),
            slot_count: 0,
            slot_digest: FNV1A_OFFSET,
            refused: false,
            unshaped: false,
        }
    }

    /// Fingerprint a wave together with the physical request slots it stages.
    /// A rank-local lane-set change that preserves the lane count and the
    /// group widths (one lane replaced by another) is a different shape here,
    /// so the gate refuses it instead of pairing two ranks' different rows.
    pub fn new_with_slots(lanes: usize, groups: &[usize], slots: &[i64]) -> Self {
        Self {
            lanes,
            group_count: groups.len(),
            group_digest: fnv1a_groups(groups),
            slot_count: slots.len(),
            slot_digest: fnv1a_slots(slots),
            refused: false,
            unshaped: false,
        }
    }

    /// Streaming zero-allocation counterpart to [`Self::new_with_slots`] for
    /// callers whose group widths and physical slots come from iterators.
    /// Produces the exact same digest on every input.
    pub fn new_from_iters(
        lanes: usize,
        groups: impl IntoIterator<Item = usize>,
        slots: impl IntoIterator<Item = i64>,
    ) -> Self {
        let mut group_hasher = BatchGroupHasher::new();
        for group in groups {
            group_hasher.push(group);
        }
        const INLINE: usize = 64;
        let mut stack = [std::mem::MaybeUninit::<i64>::uninit(); INLINE];
        let mut heap: Vec<i64> = Vec::new();
        let mut slot_count = 0usize;
        let mut sorted = true;
        let mut prev = i64::MIN;
        for slot in slots {
            if slot_count > 0 && slot < prev {
                sorted = false;
            }
            prev = slot;
            if heap.is_empty() && slot_count < INLINE {
                stack[slot_count].write(slot);
            } else {
                if heap.is_empty() {
                    heap.reserve(INLINE * 2);
                    // SAFETY: `slot_count == INLINE` here and every slot in
                    // `0..INLINE` was initialized via `MaybeUninit::write` above.
                    let init = unsafe {
                        std::slice::from_raw_parts(stack.as_ptr().cast::<i64>(), slot_count)
                    };
                    heap.extend_from_slice(init);
                }
                heap.push(slot);
            }
            slot_count += 1;
        }
        let slot_digest = if heap.is_empty() {
            // SAFETY: `slot_count <= INLINE` and every index `0..slot_count`
            // was initialized via `MaybeUninit::write` in the loop above.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(stack.as_mut_ptr().cast::<i64>(), slot_count)
            };
            if !sorted {
                slice.sort_unstable();
            }
            fnv1a_sorted_slots(slice)
        } else {
            if !sorted {
                heap.sort_unstable();
            }
            fnv1a_sorted_slots(&heap)
        };
        Self {
            lanes,
            group_count: group_hasher.count,
            group_digest: group_hasher.digest,
            slot_count,
            slot_digest,
            refused: false,
            unshaped: false,
        }
    }

    /// Fingerprint a wave whose admission was refused. It never compares equal
    /// to `new(lanes, ..)`: a refused rank votes a distinct shape so the gate
    /// sees disagreement instead of silently launching a smaller world.
    pub fn refused(lanes: usize) -> Self {
        Self {
            lanes,
            group_count: 0,
            group_digest: 0,
            slot_count: 0,
            slot_digest: FNV1A_OFFSET,
            refused: true,
            unshaped: false,
        }
    }

    /// The shape of a launch that carries no batch metadata: the old
    /// `wait`/`wait_timeout` and plain `graph_launch` paths.
    pub fn unshaped() -> Self {
        Self {
            lanes: 0,
            group_count: 0,
            group_digest: 0,
            slot_count: 0,
            slot_digest: FNV1A_OFFSET,
            refused: false,
            unshaped: true,
        }
    }

    /// The advertised lane count.
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// How many groups the wave was split into.
    pub fn group_count(&self) -> usize {
        self.group_count
    }

    /// Whether this fingerprint marks a refused admission.
    pub fn is_refused(&self) -> bool {
        self.refused
    }
}

/// FNV-1a over an already-sorted slice of physical lane slots.
fn fnv1a_sorted_slots(slots: &[i64]) -> u64 {
    let mut hash = FNV1A_OFFSET;
    for &slot in slots {
        for byte in slot.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
    }
    hash
}

/// FNV-1a over the physical lane slots, sorted so the set comparison does not
/// depend on the order the caller collected the lanes in.
///
/// Fast-paths already-sorted waves (0 copies, 0 allocations) and unsorted waves
/// up to 64 lanes on an uninitialized stack buffer (0 heap allocations).
fn fnv1a_slots(slots: &[i64]) -> u64 {
    if slots.windows(2).all(|w| w[0] <= w[1]) {
        return fnv1a_sorted_slots(slots);
    }
    const INLINE: usize = 64;
    if slots.len() <= INLINE {
        let mut stack = [std::mem::MaybeUninit::<i64>::uninit(); INLINE];
        let count = slots.len();
        // SAFETY: `count <= INLINE`, `slots` is a live slice of `count` `i64`s,
        // and `stack` is a fresh local array so the regions do not overlap.
        // After the copy the first `count` elements are initialized.
        let slice = unsafe {
            std::ptr::copy_nonoverlapping(slots.as_ptr(), stack.as_mut_ptr().cast::<i64>(), count);
            std::slice::from_raw_parts_mut(stack.as_mut_ptr().cast::<i64>(), count)
        };
        slice.sort_unstable();
        return fnv1a_sorted_slots(slice);
    }
    let mut sorted = slots.to_vec();
    sorted.sort_unstable();
    fnv1a_sorted_slots(&sorted)
}

/// FNV-1a over the group lengths, fixed for this crate so a digest is stable
/// across processes and Rust versions.
fn fnv1a_groups(groups: &[usize]) -> u64 {
    let mut hasher = BatchGroupHasher::new();
    for &group in groups {
        hasher.push(group);
    }
    hasher.digest
}

impl std::fmt::Display for BatchFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.refused {
            write!(f, "refused wave of {} lanes", self.lanes)
        } else if self.unshaped {
            write!(f, "unshaped launch ({} lanes)", self.lanes)
        } else if self.slot_count > 0 {
            write!(
                f,
                "{} lanes over {} group(s) [{:#018x}] slots {} [{:#018x}]",
                self.lanes, self.group_count, self.group_digest, self.slot_count, self.slot_digest
            )
        } else {
            write!(
                f,
                "{} lanes over {} group(s) [{:#018x}]",
                self.lanes, self.group_count, self.group_digest
            )
        }
    }
}

#[cfg(test)]
mod wait_observer {
    use std::cell::Cell;
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    thread_local! {
        static PARKING: Cell<Option<Sender<()>>> = const { Cell::new(None) };
    }

    // Called with the wait predicate's mutex held, immediately before the
    // condvar atomically releases it. The controller can now change the
    // predicate without racing ahead of the worker's entry into the wait.
    pub(super) fn parking() {
        if let Some(tx) = PARKING.take() {
            let _ = tx.send(());
        }
    }

    // If the thread exits without parking its TLS sender disconnects. Thus a
    // nonblocking call is witnessed by completion, not by a timed silence.
    pub(super) fn spawn_observed<T: Send + 'static>(
        run: impl FnOnce() -> T + Send + 'static,
    ) -> (JoinHandle<T>, bool) {
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            PARKING.set(Some(tx));
            run()
        });
        let parked = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(()) => true,
            Err(mpsc::RecvTimeoutError::Disconnected) => false,
            Err(mpsc::RecvTimeoutError::Timeout) => panic!("worker neither parked nor returned"),
        };
        (worker, parked)
    }

    pub(super) fn spawn_parked<T: Send + 'static>(
        run: impl FnOnce() -> T + Send + 'static,
    ) -> JoinHandle<T> {
        let (worker, parked) = spawn_observed(run);
        assert!(parked, "worker returned without reaching its condvar wait");
        worker
    }
}

#[cfg(test)]
#[rustfmt::skip]
#[path = "lib/profiler_safe_tests.rs"]
mod profiler_safe_tests;

#[cfg(test)]
#[rustfmt::skip]
#[path = "lib/pipeline_tests.rs"]
mod pipeline_tests;

#[cfg(test)]
#[rustfmt::skip]
#[path = "lib/argument_tests.rs"]
mod argument_tests;

#[cfg(all(test, not(feature = "cuda")))]
mod upload_plan_tests {
    use super::*;

    #[test]
    fn upload_stored_plan_monotonic_cursor_handles_overlapping_spans_and_unsorted_fallback() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/abi5-payload2-control.safetensors"
        );
        let pkg = ember_core::Package::open(path).unwrap();
        let publisher = [
            234u8, 74, 108, 99, 226, 156, 82, 10, 190, 245, 80, 123, 19, 46, 197, 249, 149, 71,
            118, 174, 190, 190, 123, 146, 66, 30, 234, 105, 20, 70, 210, 44,
        ];
        pkg.authenticate_payload2(&publisher).unwrap();
        let meta = pkg.metadata().unwrap();
        let rank = ember_core::rank::plan_rank(&meta, Some(0)).unwrap();
        let payload = pkg.payload2_shared().unwrap();
        let base = payload.stored_read_plan(&rank.load.schedule).unwrap();
        let src = &base.runs[0];
        let span = src.bytes;
        assert!(span >= 16);

        // Sorted pieces where piece 0 spans the whole run while shorter
        // overlapping pieces sit inside it, plus a zero-length piece.
        let sorted_pieces = vec![
            ember_core::StoredPiece {
                run_offset: 0,
                destination: 0x1000,
                bytes: span,
            },
            ember_core::StoredPiece {
                run_offset: 2,
                destination: 0x2000,
                bytes: 4,
            },
            ember_core::StoredPiece {
                run_offset: 5,
                destination: 0x3000,
                bytes: 0,
            },
            ember_core::StoredPiece {
                run_offset: span - 6,
                destination: 0x4000,
                bytes: 6,
            },
        ];
        let sorted_logical: u64 = sorted_pieces.iter().map(|p| p.bytes).sum();
        let sorted_plan = ember_core::StoredReadPlan {
            runs: vec![ember_core::StoredRun {
                source: src.source.clone(),
                offset: src.offset,
                bytes: span,
                pieces: sorted_pieces.clone(),
            }],
            logical_bytes: sorted_logical,
            stored_bytes: span,
        };

        // Same pieces reversed (unsorted) must trigger the fallback path
        // and transfer the exact same byte totals.
        let mut unsorted_pieces = sorted_pieces;
        unsorted_pieces.reverse();
        let unsorted_plan = ember_core::StoredReadPlan {
            runs: vec![ember_core::StoredRun {
                source: src.source.clone(),
                offset: src.offset,
                bytes: span,
                pieces: unsorted_pieces,
            }],
            logical_bytes: sorted_logical,
            stored_bytes: span,
        };

        let cuda = imp::stub_cuda();
        for chunk in [1usize, 3, 7, 16, 64] {
            let mut up = UploadPipeline::new(&cuda, chunk).unwrap();
            let mut r1 = payload.reader().unwrap();
            let u1 = crate::upload_stored_plan(&cuda, &sorted_plan, &mut r1, &mut up).unwrap();
            assert_eq!(u1, span);
            let mut r2 = payload.reader().unwrap();
            let u2 = crate::upload_stored_plan(&cuda, &unsorted_plan, &mut r2, &mut up).unwrap();
            assert_eq!(u2, span);
        }
    }

    #[test]
    fn graph_mem_stats_reclaimable_saturates_at_zero() {
        let s = GraphMemStats {
            used_current: 32 << 20,
            used_high: 96 << 20,
            reserved_current: 128 << 20,
            reserved_high: 128 << 20,
        };
        assert_eq!(s.reclaimable(), 96 << 20);
        let inverted = GraphMemStats {
            used_current: 64 << 20,
            used_high: 64 << 20,
            reserved_current: 32 << 20,
            reserved_high: 64 << 20,
        };
        assert_eq!(inverted.reclaimable(), 0);
        assert_eq!(GraphMemStats::default().reclaimable(), 0);
    }

    #[test]
    fn batch_group_hash_matches_little_endian_bytes() {
        let mut hasher = BatchGroupHasher::new();
        let mut reference = FNV1A_OFFSET;
        for width in (0..=255).chain([256, 257, 65_535, usize::MAX, 0, 1]) {
            hasher.push(width);
            for byte in width.to_le_bytes() {
                reference = (reference ^ u64::from(byte)).wrapping_mul(FNV1A_PRIME);
            }
            assert_eq!(hasher.digest, reference, "width={width}");
        }
    }

    #[test]
    fn batch_fingerprint_fast_paths_match_sorted_reference() {
        fn ref_fnv1a(slots: &[i64]) -> u64 {
            let mut sorted = slots.to_vec();
            sorted.sort_unstable();
            let mut hash = FNV1A_OFFSET;
            for slot in sorted {
                for byte in slot.to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(FNV1A_PRIME);
                }
            }
            hash
        }

        let cases: Vec<Vec<i64>> = vec![
            vec![],
            vec![0],
            vec![-5, 0, 1, 7, 31],
            (0..32).collect(),
            (0..32).map(|i| ((i * 19 + 7) % 32) as i64).collect(),
            vec![3, 1, 3, -2, 0, 1, 63],
            (0..64).rev().collect(),
            (0..100)
                .map(|i| ((i * 37 + 11) % 100) as i64 - 10)
                .collect(),
        ];
        for slots in &cases {
            let groups = [slots.len(), 4, 8];
            let fp = BatchFingerprint::new_with_slots(slots.len(), &groups, slots);
            let fp_iter = BatchFingerprint::new_from_iters(
                slots.len(),
                groups.iter().copied(),
                slots.iter().copied(),
            );
            assert_eq!(fp, fp_iter, "slots={slots:?}");
            assert_eq!(fp.slot_digest, ref_fnv1a(slots), "slots={slots:?}");
        }
    }

    #[test]
    fn aligned_args_with_pointers_matches_pointers_inline_and_overflow() {
        for count in [0usize, 1, 4, 48, 60] {
            let args: Vec<Vec<u8>> = (0..count)
                .map(|i| vec![(i as u8).wrapping_mul(13).wrapping_add(1); (i % 5) * 4])
                .collect();
            let aligned = AlignedArgs::new(&args).unwrap();
            let expected = aligned.pointers();
            let got = aligned.with_pointers(|ptrs| ptrs.to_vec());
            assert_eq!(got, expected, "count={count}");
        }
    }

    #[test]
    fn graph_add_dependencies_validates_lengths_and_empty_noop() {
        let cuda = imp::stub_cuda();
        assert!(cuda.graph_add_dependencies(1, &[], &[]).is_ok());
        let mismatch = cuda.graph_add_dependencies(1, &[1, 2], &[3]).unwrap_err();
        assert!(mismatch.to_string().contains("length mismatch"));
        let err = cuda.graph_add_dependencies(1, &[1], &[2]).unwrap_err();
        assert!(err.to_string().contains("no cuda"));
    }

    #[test]
    fn boot_graph_context_is_send_sync_and_validates_dependencies() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BootGraphContext<'_>>();
        assert_send_sync::<Module>();
        assert_send_sync::<Function>();

        let cuda = imp::stub_cuda();
        let ctx = cuda
            .boot_graph_context()
            .expect("boot_graph_context available when EMBER_PROFILER_SAFE is off");
        std::thread::scope(|scope| {
            let h1 = scope.spawn(|| {
                ctx.with_bound(|builder| {
                    assert!(builder.graph_add_dependencies(1, &[], &[]).is_ok());
                    let err = builder
                        .graph_add_dependencies(1, &[1, 2], &[3])
                        .unwrap_err();
                    assert!(err.to_string().contains("length mismatch"));
                    assert!(builder.graph_destroy(99).is_ok());
                })
                .unwrap();
            });
            let h2 = scope.spawn(|| {
                ctx.with_bound(|builder| {
                    assert!(builder.graph_create().is_err());
                })
                .unwrap();
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
    }

    #[test]
    fn cuda_instance_ids_are_strictly_monotonic() {
        let first = imp::stub_cuda();
        let second = imp::stub_cuda();
        assert!(first.instance_id() > 0);
        assert!(second.instance_id() > first.instance_id());
    }

    #[test]
    fn pinned_writecombined_constructors_preserve_mode_and_device_alias() {
        let plain = Pinned::new(64).unwrap();
        assert!(!plain.is_writecombined());
        assert_eq!(plain.len(), 64);

        let mapped = Pinned::new_mapped(128).unwrap();
        assert!(!mapped.is_writecombined());
        assert_eq!(mapped.device_ptr().unwrap(), mapped.as_ptr() as u64);

        let wc = Pinned::new_writecombined(64).unwrap();
        assert!(wc.is_writecombined());
        assert_eq!(wc.len(), 64);

        let mapped_wc = Pinned::new_mapped_writecombined(256).unwrap();
        assert!(mapped_wc.is_writecombined());
        assert_eq!(mapped_wc.len(), 256);
        assert_eq!(mapped_wc.device_ptr().unwrap(), mapped_wc.as_ptr() as u64);
    }

    #[test]
    fn prepared_host_slab_aligns_to_2mib_on_linux_and_registers_zero_copy() {
        let len = 3 * 1024 * 1024 + 137;
        let slab = PreparedHostSlab::allocate_thp(len).expect("allocate THP slab");
        assert_eq!(slab.len(), len);
        let raw_ptr = slab.as_ptr();
        #[cfg(target_os = "linux")]
        {
            assert_eq!(raw_ptr as usize % HUGE_PAGE_BYTES, 0);
            assert_eq!(slab.map_len(), 4 * 1024 * 1024);
        }
        let mut pinned = slab.register_mapped().expect("register slab");
        assert_eq!(pinned.len(), len);
        #[cfg(target_os = "linux")]
        assert_eq!(pinned.as_ptr(), raw_ptr, "zero-copy ownership transfer");
        assert_eq!(pinned.device_ptr().unwrap(), pinned.as_ptr() as u64);
        assert_eq!(pinned.as_slice()[0], 0);
        assert_eq!(pinned.as_slice()[len - 1], 0);
        pinned.as_mut_slice()[0] = 0xA5;
        pinned.as_mut_slice()[len - 1] = 0x5A;
        assert_eq!(pinned.as_slice()[0], 0xA5);
        assert_eq!(pinned.as_slice()[len - 1], 0x5A);

        // Zero-length edge case stays non-null and safely droppable.
        let empty = PreparedHostSlab::allocate_thp(0)
            .expect("empty slab")
            .register_mapped()
            .expect("register empty");
        assert!(empty.is_empty());
        assert!(!empty.as_ptr().is_null());
        assert_eq!(empty.as_slice().len(), 0);
    }

    #[test]
    fn prepared_host_slab_large_parallel_populate_is_zeroed_and_2mib_aligned() {
        // 64 MiB exercises 2-worker `populate_thp_range` (2 x 32 MiB stripes).
        let len = 64 * 1024 * 1024;
        let slab = PreparedHostSlab::allocate_thp(len).expect("allocate 64 MiB slab");
        assert_eq!(slab.len(), len);
        #[cfg(target_os = "linux")]
        {
            assert_eq!(slab.as_ptr() as usize % HUGE_PAGE_BYTES, 0);
            assert_eq!(slab.map_len(), len);
        }
        let mut pinned = slab.register_mapped().expect("register 64 MiB slab");
        let bytes = pinned.as_mut_slice();
        for stripe in 0..32 {
            let off = stripe * HUGE_PAGE_BYTES;
            assert_eq!(bytes[off], 0, "hugepage {stripe} starts zeroed");
            bytes[off] = (stripe as u8).wrapping_add(1);
        }
        assert_eq!(bytes[len - 1], 0);
        bytes[len - 1] = 0xEE;
        for stripe in 0..32 {
            assert_eq!(
                pinned.as_slice()[stripe * HUGE_PAGE_BYTES],
                (stripe as u8).wrapping_add(1)
            );
        }
        assert_eq!(pinned.as_slice()[len - 1], 0xEE);
    }

    #[test]
    fn reserved_thp_batch_shares_single_aligned_reservation_and_drops_tail_cleanly() {
        let lens = [3 * 1024 * 1024 + 137, 4 * 1024 * 1024, 2 * 1024 * 1024 + 7];
        let mut batch = ReservedThpBatch::new(&lens);
        #[cfg(target_os = "linux")]
        assert!(batch.is_contiguous_reservation());

        let s0 = batch.prepare_next().expect("s0").expect("s0 ok");
        let s1 = batch.prepare_next().expect("s1").expect("s1 ok");
        let s2 = batch.prepare_next().expect("s2").expect("s2 ok");
        assert!(batch.prepare_next().is_none());

        #[cfg(target_os = "linux")]
        {
            assert_eq!(s0.as_ptr() as usize % HUGE_PAGE_BYTES, 0);
            assert_eq!(s1.as_ptr() as usize % HUGE_PAGE_BYTES, 0);
            assert_eq!(s2.as_ptr() as usize % HUGE_PAGE_BYTES, 0);
            assert_eq!(s1.as_ptr() as usize, s0.as_ptr() as usize + s0.map_len());
            assert_eq!(s2.as_ptr() as usize, s1.as_ptr() as usize + s1.map_len());
        }

        // Dropping an interior slab leaves neighbors independently mapped and usable.
        let mut p0 = s0.register_mapped().expect("p0");
        let p1 = s1.register_mapped().expect("p1");
        let mut p2 = s2.register_mapped().expect("p2");
        p0.as_mut_slice()[0] = 0x11;
        p2.as_mut_slice()[lens[2] - 1] = 0x22;
        drop(p1);
        assert_eq!(p0.as_slice()[0], 0x11);
        assert_eq!(p2.as_slice()[lens[2] - 1], 0x22);

        // Early drop of a partially consumed batch unmaps only the untouched tail.
        let mut partial =
            ReservedThpBatch::new(&[4 * 1024 * 1024, 4 * 1024 * 1024, 4 * 1024 * 1024]);
        #[cfg(target_os = "linux")]
        assert!(partial.is_contiguous_reservation());
        let first = partial
            .prepare_next()
            .expect("first")
            .expect("first ok")
            .register_mapped()
            .expect("register first");
        drop(partial);
        assert_eq!(first.as_slice()[0], 0);
        assert_eq!(first.as_slice()[first.len() - 1], 0);

        // Sub-2MiB slabs fall back cleanly to individual allocations.
        let mut small = ReservedThpBatch::new(&[4096, 8192]);
        assert!(!small.is_contiguous_reservation());
        assert_eq!(small.prepare_next().unwrap().unwrap().len(), 4096);
        assert_eq!(small.prepare_next().unwrap().unwrap().len(), 8192);
        assert!(small.prepare_next().is_none());
    }
}

/// Validate [`Cuda::copy_peer_async`] operands before invoking `cuMemcpyPeerAsync`.
///
/// Returns `Ok(false)` when `bytes == 0` (no-op), `Ok(true)` when all four device
/// pointers and peer context handles are non-null, and an error otherwise. Shared
/// by both the `feature = "cuda"` driver implementation and the CPU stub so null
/// pointers and contexts are always rejected in Rust before reaching the driver.
pub(crate) fn validate_copy_peer_async_args(
    dst: u64,
    dst_ctx: u64,
    src: u64,
    src_ctx: u64,
    bytes: usize,
) -> anyhow::Result<bool> {
    if bytes == 0 {
        return Ok(false);
    }
    if dst == 0 || src == 0 || dst_ctx == 0 || src_ctx == 0 {
        anyhow::bail!("cuMemcpyPeerAsync requires non-null dst/src pointers and peer contexts");
    }
    Ok(true)
}

#[cfg(test)]
mod copy_peer_tests {
    use super::*;

    #[test]
    fn copy_peer_async_arg_validation_and_signature_hold_across_cuda_and_stub_builds() {
        let _: fn(&Cuda, u64, u64, u64, u64, u64, usize) -> anyhow::Result<()> =
            Cuda::copy_peer_async;
        assert!(!validate_copy_peer_async_args(0, 0, 0, 0, 0).unwrap());
        assert!(validate_copy_peer_async_args(0x10, 0x20, 0x30, 0x40, 64).unwrap());
        for (dst, dst_ctx, src, src_ctx) in [
            (0, 0x20, 0x30, 0x40),
            (0x10, 0, 0x30, 0x40),
            (0x10, 0x20, 0, 0x40),
            (0x10, 0x20, 0x30, 0),
        ] {
            let err = validate_copy_peer_async_args(dst, dst_ctx, src, src_ctx, 64).unwrap_err();
            assert!(err.to_string().contains("non-null"), "{err}");
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn copy_peer_async_validates_zero_len_and_null_handles() {
        let cuda = Cuda::stub_for_test();
        assert!(!cuda.last_launch_peer_drained());
        assert!(cuda.copy_peer_async(1, 0, 0, 0, 0, 0).is_ok());
        let null_err = cuda
            .copy_peer_async(1, 0, 0x10, 0x20, 0x30, 64)
            .unwrap_err();
        assert!(null_err.to_string().contains("non-null"), "{null_err}");
        let null_ctx = cuda
            .copy_peer_async(1, 0x10, 0, 0x20, 0x30, 64)
            .unwrap_err();
        assert!(null_ctx.to_string().contains("non-null"), "{null_ctx}");
        let no_cuda = cuda
            .copy_peer_async(1, 0x10, 0x20, 0x30, 0x40, 64)
            .unwrap_err();
        assert!(no_cuda.to_string().contains("no cuda"), "{no_cuda}");
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn copy_peer_async_refuses_after_faulted_peer_copy_epoch() {
        let gate = LaunchGate::new(2, std::time::Duration::from_secs(5));
        gate.fail_copy("injected peer-copy fault".into());
        assert!(gate.copy_faulted());
        let mut cuda = Cuda::stub_for_test();
        cuda.set_launch_gate(gate, 0);
        // Zero-byte no-op stays accepted; any real peer DMA fails closed.
        assert!(cuda.copy_peer_async(1, 0, 0, 0, 0, 0).is_ok());
        let err = cuda
            .copy_peer_async(1, 0x10, 0x20, 0x30, 0x40, 64)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("host DMA refused after a failed peer-copy epoch"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn aligned_args_pack_slices_matches_pack_bit_for_bit() {
        let mut scratch_vec = AlignedArgs::default();
        let mut scratch_slice = AlignedArgs::default();

        let cases: Vec<Vec<Vec<u8>>> = vec![
            vec![],
            vec![vec![]],
            vec![vec![0x11], vec![0x22; 4], vec![0x33; 8]],
            vec![
                0x1234_5678u32.to_le_bytes().to_vec(),
                0x8000_1234_5678_9ABCu64.to_le_bytes().to_vec(),
                Vec::new(),
                (0u8..128).collect(),
                vec![0x7f],
                (0u8..64).rev().collect(),
                vec![0xaa; 16],
            ],
            // Shrink after large case to verify scratch reuse leaves no stale entries.
            vec![0xDEAD_BEEFu32.to_le_bytes().to_vec()],
        ];

        for (case_idx, args) in cases.iter().enumerate() {
            let ref_arg = scratch_vec.pack(args).expect("pack vecs");
            let ref_lens: Vec<usize> = ref_arg.lengths().collect();
            let mut ref_bytes_all: Vec<Vec<u8>> = Vec::with_capacity(ref_lens.len());
            ref_arg.with_pointers(|ptrs| {
                for (&p, &len) in ptrs.iter().zip(&ref_lens) {
                    assert_eq!((p as usize) % 64, 0);
                    // SAFETY: `pack` keeps `len` initialized bytes live in
                    // `scratch_vec` for the duration of this closure.
                    let slice = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
                    ref_bytes_all.push(slice.to_vec());
                }
            });

            let slice_arg = scratch_slice
                .pack_slices(args.iter().map(Vec::as_slice))
                .expect("pack slices");
            let slice_lens: Vec<usize> = slice_arg.lengths().collect();
            assert_eq!(slice_lens, ref_lens, "lengths mismatch in case {case_idx}");

            let mut slice_bytes_all: Vec<Vec<u8>> = Vec::with_capacity(slice_lens.len());
            slice_arg.with_pointers(|ptrs| {
                for (&p, &len) in ptrs.iter().zip(&slice_lens) {
                    assert_eq!(
                        (p as usize) % 64,
                        0,
                        "case {case_idx} arg len {len} must be 64-byte aligned"
                    );
                    // SAFETY: `pack_slices` keeps `len` initialized bytes live
                    // in `scratch_slice` for the duration of this closure.
                    let slice = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
                    slice_bytes_all.push(slice.to_vec());
                }
            });

            assert_eq!(
                slice_bytes_all, ref_bytes_all,
                "case {case_idx} packed bytes mismatch"
            );
            assert_eq!(slice_bytes_all, *args);
        }
    }

    #[test]
    fn host_vmm_numa_list_meminfo_and_candidate_ordering() {
        assert_eq!(parse_linux_numa_node_list("0\n"), vec![0]);
        assert_eq!(parse_linux_numa_node_list("0-1\n"), vec![0, 1]);
        assert_eq!(
            parse_linux_numa_node_list("0,2-4,2, 7"),
            vec![0, 2, 3, 4, 7]
        );
        assert_eq!(parse_linux_numa_node_list("bad,-1,3-1,"), Vec::<i32>::new());

        let sample_meminfo = "\
Node 1 MemTotal:       263975420 kB
Node 1 MemFree:         10485760 kB
Node 1 MemUsed:        253489660 kB
Node 1 FilePages:       20971520 kB
";
        assert_eq!(
            parse_linux_node_available_bytes(sample_meminfo),
            Some((10_485_760 + 20_971_520) * 1024)
        );
        let fallback_file_meminfo = "\
Node 0 MemFree:         1000 kB
Node 0 Active(file):     500 kB
Node 0 Inactive(file):   250 kB
";
        assert_eq!(
            parse_linux_node_available_bytes(fallback_file_meminfo),
            Some(1_750 * 1024)
        );
        assert_eq!(
            parse_linux_node_available_bytes("Node 0 MemTotal: 100 kB"),
            None
        );

        // Preferred node comes first, followed by peer nodes ordered by available
        // memory descending, then `HostAny` (`CU_MEM_LOCATION_TYPE_HOST`).
        let cands = host_vmm_candidate_locations(
            Some(1),
            &[0, 1, 2, 3],
            &[(0, 40 * GIB), (1, 10 * GIB), (2, 120 * GIB), (3, 40 * GIB)],
        );
        assert_eq!(
            cands,
            vec![
                HostVmmLocation::NumaNode(1),
                HostVmmLocation::NumaNode(2),
                HostVmmLocation::NumaNode(0),
                HostVmmLocation::NumaNode(3),
                HostVmmLocation::HostAny,
            ]
        );

        // Missing/negative preferred NUMA id and empty sysfs still yields explicit
        // `NumaNode(0)` then `HostAny` — never `HOST_NUMA_CURRENT`.
        assert_eq!(
            host_vmm_candidate_locations(None, &[], &[]),
            vec![HostVmmLocation::NumaNode(0), HostVmmLocation::HostAny]
        );
        assert_eq!(
            host_vmm_candidate_locations(Some(-1), &[1, 0], &[(0, 10 * GIB), (1, 80 * GIB)]),
            vec![
                HostVmmLocation::NumaNode(1),
                HostVmmLocation::NumaNode(0),
                HostVmmLocation::HostAny,
            ]
        );
    }

    #[test]
    fn host_vmm_meminfo_excludes_mlocked_engram_and_skips_tight_or_exhausted_numa_nodes() {
        // Real Linux node0/meminfo shape with 196 GiB mlocked Engram: `FilePages`
        // includes `Unevictable`/`Mlocked` + `Shmem`, whereas `Active(file)` +
        // `Inactive(file)` covers only evictable file cache.
        let mlocked_node0 = "\
Node 0 MemTotal:       263975420 kB
Node 0 MemFree:           524288 kB
Node 0 Active(file):     1048576 kB
Node 0 Inactive(file):    524288 kB
Node 0 Unevictable:    205520896 kB
Node 0 Mlocked:        205520896 kB
Node 0 Dirty:             262144 kB
Node 0 Writeback:          65536 kB
Node 0 FilePages:      209715200 kB
Node 0 Shmem:            2097152 kB
";
        // Expected: MemFree (512 MiB) + (1024 + 512 - 256 - 64 MiB) = 1728 MiB
        // (must NOT count the 196 GiB of mlocked Engram in `FilePages`!).
        let expected_kb = 524_288 + (1_048_576 + 524_288 - 262_144 - 65_536);
        assert_eq!(
            parse_linux_node_available_bytes(mlocked_node0),
            Some(expected_kb * 1024)
        );

        // Fallback when only `FilePages` is present must still subtract
        // `max(Unevictable, Mlocked) + Shmem + Dirty + Writeback`.
        let filepages_only_mlocked = "\
Node 0 MemFree:           524288 kB
Node 0 FilePages:      209715200 kB
Node 0 Unevictable:    205520896 kB
Node 0 Mlocked:        205520896 kB
Node 0 Shmem:            2097152 kB
Node 0 Dirty:             262144 kB
Node 0 Writeback:          65536 kB
";
        let fallback_kb = 524_288 + (209_715_200 - 205_520_896 - 2_097_152 - 262_144 - 65_536);
        assert_eq!(
            parse_linux_node_available_bytes(filepages_only_mlocked),
            Some(fallback_kb * 1024)
        );

        let chunk_min = 2 * GIB + HOST_VMM_NUMA_HEADROOM_MARGIN; // 4 GiB

        // Preferred node 0 is tight (1.7 GiB < 4 GiB) while node 1 has 120 GiB:
        // roomy peer node 1 and `HostAny` MUST come before tight node 0.
        assert_eq!(
            host_vmm_candidate_locations_for_size(
                Some(0),
                &[0, 1],
                &[(0, expected_kb * 1024), (1, 120 * GIB)],
                chunk_min,
                &[],
            ),
            vec![
                HostVmmLocation::NumaNode(1),
                HostVmmLocation::HostAny,
                HostVmmLocation::NumaNode(0),
            ]
        );

        // Once node 0 has already failed an allocation (`exhausted_nodes = [0]`),
        // it must be skipped completely so NVRM is never stalled repeatedly.
        assert_eq!(
            host_vmm_candidate_locations_for_size(
                Some(0),
                &[0, 1],
                &[(0, 80 * GIB), (1, 120 * GIB)],
                chunk_min,
                &[0],
            ),
            vec![HostVmmLocation::NumaNode(1), HostVmmLocation::HostAny]
        );

        // When every explicit node is below `chunk_min`, try `HostAny` first
        // before falling back to tight explicit nodes ordered by headroom.
        assert_eq!(
            host_vmm_candidate_locations_for_size(
                Some(0),
                &[0, 1],
                &[(0, GIB), (1, 3 * GIB)],
                chunk_min,
                &[],
            ),
            vec![
                HostVmmLocation::HostAny,
                HostVmmLocation::NumaNode(1),
                HostVmmLocation::NumaNode(0),
            ]
        );

        // When preferred node 0 IS roomy (>= 4 GiB), it still stays first.
        assert_eq!(
            host_vmm_candidate_locations_for_size(
                Some(0),
                &[0, 1],
                &[(0, 16 * GIB), (1, 120 * GIB)],
                chunk_min,
                &[],
            ),
            vec![
                HostVmmLocation::NumaNode(0),
                HostVmmLocation::NumaNode(1),
                HostVmmLocation::HostAny,
            ]
        );
    }
}
