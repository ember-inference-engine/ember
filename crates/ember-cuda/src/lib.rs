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
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

pub const GIB: u64 = 1 << 30;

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

/// Environment switch for the CUDA launch attributes and driver flags that
/// probe commit `a6a98e3b` turned on by default.
pub const LAUNCH_FLAGS_ENV: &str = "EMBER_LAUNCH_FLAGS";

/// Environment switch that forwards the package's captured 8-byte edge
/// annotation to `cuGraphAddDependencies_v2`.
///
/// The package's edge records carry `[from_port, to_port, type, reserved[5]]`;
/// a type-1 edge is a programmatic dependency. The shipped build writes a zero
/// `CUgraphEdgeData` (type 0, ports 0/0) for every edge, which is a stronger
/// ordering than the annotation asks for. With this switch on, each captured tag
/// is passed through unchanged; off (the default) keeps the shipped behaviour.
pub const TYPED_EDGES_ENV: &str = "EMBER_TYPED_EDGES";

/// Resolve [`TYPED_EDGES_ENV`]: unset/empty/`0` is off, anything else is on.
pub fn typed_edges_enabled() -> bool {
    typed_edges_from(std::env::var(TYPED_EDGES_ENV).ok().as_deref())
}

fn typed_edges_from(raw: Option<&str>) -> bool {
    raw.map(|v| !v.trim().is_empty() && v.trim() != "0")
        .unwrap_or(false)
}

/// The edge annotation to submit for one dependency.
///
/// `tag` is `None` for an edge Ember synthesizes itself (it has no signed
/// annotation), and `Some` for a package edge. When `typed` is off every edge is
/// the zero annotation, which is what every measurement before the switch used.
pub fn typed_edge_tag(tag: Option<[u8; 8]>, typed: bool) -> [u8; 8] {
    if typed {
        tag.unwrap_or([0; 8])
    } else {
        [0; 8]
    }
}

/// Environment switch that makes Ember safe to run under a CUDA profiler.
///
/// It owns both halves of that job, and both are off unless it is set:
///
/// * **One graph build at a time.** A `--gpus` world runs one rank thread per
///   device, each with its own CUDA context, and each rank builds its own
///   executables. Under `nsys --cuda-graph-trace=node` those concurrent builds
///   fault inside CUPTI's own node bookkeeping before `/health`
///   so the whole build of one graph — create, add nodes, add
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
/// Owner: `dev-cell`. Removal condition: CUPTI tolerating concurrent
/// `cuGraphInstantiate` from several rank threads — re-test by booting at
/// `--cuda-graph-trace=node` with this switch unset and checking that every
/// instantiation completes and `/health` is reached — and a complete trace no
/// longer needing the normal exit. The bounds and the re-test are written up.
pub const PROFILER_SAFE_ENV: &str = "EMBER_PROFILER_SAFE";

/// How long a profiler-safe stop lets the CUPTI flush run by default.
///
/// The 17 Nov trace buffered 658,635 events for the whole run and the flush
/// did not return in 3 s; the trace held 2 graph launches against 644 round
/// lines. A 10 s request window alone produced 0.66 M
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
        waiting = released
            .wait(waiting)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
    *waiting = true;
    Some(SerialGraphBuild { held: true })
}

/// Which launch behaviour a boot runs.
///
/// [`LaunchFlags::Current`] is what every GPU measurement since `a6a98e3b`
/// used: captured kernel-node attributes are applied, and
/// `cuGraphInstantiateWithFlags`/`cuStreamCreate` receive `0x1`.
/// [`LaunchFlags::Legacy`] is the pre-`a6a98e3b` behaviour: no node
/// attributes, instantiate flag `0`, stream flag `0`. The off position is a
/// switch, not a changed default; and
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchFlags {
    Current,
    Legacy,
}

impl LaunchFlags {
    /// Whether the captured `cuGraphKernelNodeSetAttribute` values are applied.
    pub fn attributes_applied(self) -> bool {
        matches!(self, LaunchFlags::Current)
    }

    /// Argument to `cuGraphInstantiateWithFlags`.
    ///
    /// The driver's `flags` parameter is `c_ulonglong`, so this returns `u64`;
    /// returning `u32` fails the CUDA-feature build at the call site.
    pub fn graph_instantiate_flags(self) -> u64 {
        match self {
            LaunchFlags::Current => 0x1, // CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
            LaunchFlags::Legacy => 0,
        }
    }

    /// Argument to `cuStreamCreate`.
    pub fn stream_create_flags(self) -> u32 {
        match self {
            LaunchFlags::Current => 0x1, // CU_STREAM_NON_BLOCKING
            LaunchFlags::Legacy => 0,
        }
    }

    /// One boot-receipt line naming the active position and its effects.
    pub fn receipt(self) -> &'static str {
        match self {
            LaunchFlags::Current => "current (attributes applied; instantiate 0x1; stream 0x1)",
            LaunchFlags::Legacy => "legacy (attributes not applied; instantiate 0x0; stream 0x0)",
        }
    }
}

/// Resolve [`LAUNCH_FLAGS_ENV`]. Unset/empty/`current` keeps the shipped
/// behaviour; `legacy` restores the pre-`a6a98e3b` behaviour. Anything else is
/// a boot error rather than a silent fallback.
pub fn launch_flags() -> anyhow::Result<LaunchFlags> {
    let raw = std::env::var_os(LAUNCH_FLAGS_ENV).map(|value| value.to_string_lossy().into_owned());
    launch_flags_from(raw.as_deref())
}

fn launch_flags_from(raw: Option<&str>) -> anyhow::Result<LaunchFlags> {
    match raw.map(str::trim) {
        None | Some("") => Ok(LaunchFlags::Current),
        Some(value)
            if value.eq_ignore_ascii_case("current")
                || value.eq_ignore_ascii_case("on")
                || value == "1"
                || value.eq_ignore_ascii_case("true") =>
        {
            Ok(LaunchFlags::Current)
        }
        Some(value)
            if value.eq_ignore_ascii_case("legacy")
                || value.eq_ignore_ascii_case("previous")
                || value.eq_ignore_ascii_case("off")
                || value == "0"
                || value.eq_ignore_ascii_case("false") =>
        {
            Ok(LaunchFlags::Legacy)
        }
        Some(value) => anyhow::bail!(
            "{LAUNCH_FLAGS_ENV}={value:?} is not `current` or `legacy` \
             (unset keeps the shipped current behaviour)"
        ),
    }
}

/// Resolve the slot count from `EMBER_UPLOAD_SLOTS`, clamped to a sane range.
fn upload_slot_count() -> usize {
    slot_count_from(std::env::var("EMBER_UPLOAD_SLOTS").ok().as_deref())
}

fn slot_count_from(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_UPLOAD_SLOTS)
        .clamp(MIN_UPLOAD_SLOTS, MAX_UPLOAD_SLOTS)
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
/// slot's event before refilling it.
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

#[cfg(feature = "cuda")]
mod imp {
    use super::*;
    use cudarc::driver::sys;
    use std::collections::HashMap;

    fn err(op: &str, rc: sys::CUresult) -> anyhow::Error {
        let mut s: *const std::os::raw::c_char = std::ptr::null();
        // SAFETY: `rc` is a `CUresult` the caller just received; `&mut s` is a
        // live pointer slot. On CUDA_SUCCESS the driver writes a pointer to a
        // NUL-terminated string it owns (checked non-null), valid until the
        // next driver call in this thread; the string is copied into an owned
        // `String` before returning.
        let msg = unsafe {
            if sys::cuGetErrorString(rc, &mut s) == sys::CUresult::CUDA_SUCCESS && !s.is_null() {
                std::ffi::CStr::from_ptr(s).to_string_lossy().into_owned()
            } else {
                format!("{rc:?}")
            }
        };
        anyhow::anyhow!("{op}: {msg} ({rc:?})")
    }

    fn check(op: &str, rc: sys::CUresult) -> anyhow::Result<()> {
        if rc == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(err(op, rc))
        }
    }

    #[derive(Debug, Clone, Copy)]
    pub struct Module(pub sys::CUmodule);
    #[derive(Debug, Clone, Copy)]
    pub struct Function(pub sys::CUfunction);

    impl Function {
        /// The handle as a `usize`, for the parameter-width cache. The driver
        /// never reuses a handle while the module is loaded, so equality means
        /// the same parameter layout.
        pub fn key(&self) -> usize {
            self.0 as usize
        }
    }

    pub struct Cuda {
        pub device: sys::CUdevice,
        pub ctx: sys::CUcontext,
        /// The ordinal this context was opened on (`cuDeviceGet`).
        index: i32,
        /// Only contexts returned by cuCtxCreate are owned and destroyed.
        owned: bool,
        /// The ordinals of every device that must be able to read this rank's
        /// mappings. Empty for a single-rank session; a same-process TP world
        /// sets every rank's ordinal, and `set_access` grants them all at once.
        peer_devices: Vec<i32>,
        /// The lockstep gate shared by every rank of the world. When present,
        /// `graph_launch` waits here before enqueueing, so no rank runs a graph
        /// while a peer is still staging or has already failed.
        launch_gate: Option<Arc<LaunchGate>>,
        /// This rank's ordinal in the world; the gate records per-rank state
        /// under it. Set with the gate.
        launch_rank: Option<usize>,
        /// The wave or single-request generation the next gated launch names.
        launch_generation: std::cell::Cell<u64>,
        /// This rank's lifetime count of gate entries, votes included.
        launch_ordinal: std::cell::Cell<u64>,
        /// Launch capture, installed only when `EMBER_CAPTURE` was set at boot.
        /// `None` is the shipped path: one `Option` check per launch.
        capture: Option<Arc<dyn crate::CaptureSink>>,
        /// The byte widths `cuFuncGetParamInfo` reports, once per loaded
        /// `CUfunction`. A graph builder asks for the same widths at every
        /// node, so this is one driver query per function rather than one per
        /// node; `Function::key` is the stable `CUfunction` handle.
        param_widths: Mutex<HashMap<usize, Arc<[usize]>>>,
        /// The process-wide graph-build guard of the graph this context has
        /// created but not yet instantiated. `EMBER_PROFILER_SAFE=1` fills it
        /// in `graph_create` and empties it in `graph_instantiate*`, so one
        /// rank builds at a time across create, nodes, edges and instantiate.
        /// Unset: always `None`, and no process-wide gate is taken.
        serial_build: Mutex<Option<SerialGraphBuild>>,
    }

    impl Cuda {
        pub fn new(index: i32) -> anyhow::Result<Self> {
            // SAFETY: `cuInit` takes no pointer; every other call writes one
            // driver handle into a live local of the exact type. `index` is the
            // CLI's device ordinal, which the driver range-checks. The retained
            // context is owned by the driver (not `Cuda`) until process exit.
            unsafe {
                check("cuInit", sys::cuInit(0))?;
                let mut dev: sys::CUdevice = 0;
                check("cuDeviceGet", sys::cuDeviceGet(&mut dev, index))?;
                let mut ctx: sys::CUcontext = std::ptr::null_mut();
                check(
                    "cuDevicePrimaryCtxRetain",
                    sys::cuDevicePrimaryCtxRetain(&mut ctx, dev),
                )?;
                check("cuCtxSetCurrent", sys::cuCtxSetCurrent(ctx))?;
                Ok(Cuda {
                    device: dev,
                    ctx,
                    index,
                    owned: false,
                    peer_devices: Vec::new(),
                    launch_gate: None,
                    launch_rank: None,
                    launch_generation: std::cell::Cell::new(0),
                    launch_ordinal: std::cell::Cell::new(0),
                    capture: None,
                    param_widths: Mutex::new(HashMap::new()),
                    serial_build: Mutex::new(None),
                })
            }
        }

        /// Create and configure the package-owned context, matching the
        /// official runtime's initialization order: flags, limits, then cache.
        pub fn new_configured(index: i32, context: &CudaContext) -> anyhow::Result<Self> {
            context.validate()?;
            // SAFETY: `context.validate()` refused cache modes and limit ids the
            // enum conversions below do not have (the `unreachable!` arms are
            // therefore unreachable from package data). Every driver call writes
            // one handle/value into a live local of the exact type; the created
            // context is adopted by `owner` immediately and destroyed by its
            // `Drop` if a later configuration call fails.
            unsafe {
                check("cuInit", sys::cuInit(0))?;
                let mut dev: sys::CUdevice = 0;
                check("cuDeviceGet", sys::cuDeviceGet(&mut dev, index))?;
                let mut ctx: sys::CUcontext = std::ptr::null_mut();
                check(
                    "cuCtxCreate_v4",
                    sys::cuCtxCreate_v4(&mut ctx, std::ptr::null_mut(), context.flags, dev),
                )?;
                // From here onward `owner` destroys the new context on every
                // configuration error; success transfers ownership to caller.
                let owner = Cuda {
                    device: dev,
                    ctx,
                    index,
                    owned: true,
                    peer_devices: Vec::new(),
                    launch_gate: None,
                    launch_rank: None,
                    launch_generation: std::cell::Cell::new(0),
                    launch_ordinal: std::cell::Cell::new(0),
                    capture: None,
                    param_widths: Mutex::new(HashMap::new()),
                    serial_build: Mutex::new(None),
                };
                for limit in &context.limits {
                    let id = match limit.id {
                        0 => sys::CUlimit::CU_LIMIT_STACK_SIZE,
                        1 => sys::CUlimit::CU_LIMIT_PRINTF_FIFO_SIZE,
                        2 => sys::CUlimit::CU_LIMIT_MALLOC_HEAP_SIZE,
                        3 => sys::CUlimit::CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH,
                        4 => sys::CUlimit::CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT,
                        5 => sys::CUlimit::CU_LIMIT_MAX_L2_FETCH_GRANULARITY,
                        6 => sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                        _ => unreachable!("validated CUDA limit id"),
                    };
                    let value = usize::try_from(limit.value)
                        .map_err(|_| anyhow::anyhow!("CUDA limit {} exceeds usize", limit.id))?;
                    check("cuCtxSetLimit", sys::cuCtxSetLimit(id, value))?;
                }
                let cache = match context.cache {
                    0 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_NONE,
                    1 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_SHARED,
                    2 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_L1,
                    3 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_EQUAL,
                    _ => unreachable!("validated CUDA cache config"),
                };
                check("cuCtxSetCacheConfig", sys::cuCtxSetCacheConfig(cache))?;
                Ok(owner)
            }
        }

        pub fn info(&self) -> anyhow::Result<DeviceInfo> {
            // SAFETY: `name` is a 256-byte initialized buffer and the driver is
            // told its length, so it NUL-terminates within it; `CStr::from_ptr`
            // then scans that buffer. The two `cuMemGetInfo_v2` and attribute
            // outputs are live locals of the driver's declared types. `self.ctx`
            // is current and `self.device` came from `cuDeviceGet`.
            unsafe {
                let mut name = [0i8; 256];
                check(
                    "cuDeviceGetName",
                    sys::cuDeviceGetName(name.as_mut_ptr(), 256, self.device),
                )?;
                let cname = std::ffi::CStr::from_ptr(name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let mut total = 0usize;
                let mut free = 0usize;
                check("cuMemGetInfo", sys::cuMemGetInfo_v2(&mut free, &mut total))?;
                let mut major = 0i32;
                let mut minor = 0i32;
                check(
                    "cuDeviceGetAttribute",
                    sys::cuDeviceGetAttribute(
                        &mut major,
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        self.device,
                    ),
                )?;
                check(
                    "cuDeviceGetAttribute",
                    sys::cuDeviceGetAttribute(
                        &mut minor,
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        self.device,
                    ),
                )?;
                Ok(DeviceInfo {
                    index: self.index,
                    name: cname,
                    total_memory: total as u64,
                    free_memory: free as u64,
                    cc_major: major,
                    cc_minor: minor,
                })
            }
        }

        pub fn mem_info(&self) -> anyhow::Result<(u64, u64)> {
            // SAFETY: `cuMemGetInfo_v2` writes two `usize` values into the two
            // live locals; no pointer is retained.
            unsafe {
                let mut free = 0usize;
                let mut total = 0usize;
                check("cuMemGetInfo", sys::cuMemGetInfo_v2(&mut free, &mut total))?;
                Ok((free as u64, total as u64))
            }
        }

        pub fn granularity(&self) -> anyhow::Result<usize> {
            // SAFETY: `prop` is a fully initialized plain-C struct for this
            // device (see `prop`), and both size outputs are live `usize`
            // locals. The driver reads `prop` only for this call.
            unsafe {
                let mut min = 0usize;
                let mut recommended = 0usize;
                let prop = self.prop();
                check(
                    "cuMemGetAllocationGranularity",
                    sys::cuMemGetAllocationGranularity(
                        &mut min,
                        &prop,
                        sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    ),
                )?;
                check(
                    "cuMemGetAllocationGranularity",
                    sys::cuMemGetAllocationGranularity(
                        &mut recommended,
                        &prop,
                        sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                    ),
                )?;
                Ok(recommended.min(2 * 1024 * 1024).max(min))
            }
        }

        fn prop(&self) -> sys::CUmemAllocationProp {
            // SAFETY: `CUmemAllocationProp` is a C aggregate of integers,
            // enums with a zero variant, and unions of those; the all-zero bit
            // pattern is a valid value (`CU_MEM_ALLOCATION_TYPE_PINNED` and
            // location type 0 are the zero variants). All three fields the
            // driver reads are then assigned below.
            let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
            prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.__bindgen_anon_1.id = self.device;
            prop
        }

        /// Reserve a virtual range at a hint (`0` = anywhere). Returns the base.
        pub fn reserve(&self, size: u64, hint: u64) -> anyhow::Result<u64> {
            // SAFETY: `cuMemAddressReserve` writes one device pointer into the
            // live local `ptr`; `size`/`hint` are scalar arguments. Ember runs
            // on 64-bit targets, where `u64 as usize` is lossless. The driver
            // validates the size/alignment and fails rather than aliasing.
            unsafe {
                let mut ptr: sys::CUdeviceptr = 0;
                check(
                    "cuMemAddressReserve",
                    sys::cuMemAddressReserve(&mut ptr, size as usize, 0, hint, 0),
                )?;
                Ok(ptr as u64)
            }
        }

        /// `cuMemCreate` alone: physical memory with no virtual range yet.
        ///
        /// The publisher maps some allocations more than once - the KV cache's
        /// 2 MiB pages are mapped both into a plane and into a packed pool - and
        /// aliasing is only possible if the allocation outlives the mapping, so
        /// creating and mapping are separate steps here. Handles come back as
        /// `u64` because they are opaque and nothing is released in a replay.
        pub fn create(&self, size: u64) -> anyhow::Result<u64> {
            let gran = self.granularity()? as u64;
            let rounded = size.div_ceil(gran) * gran;
            // SAFETY: `handle` is a live local the driver writes one opaque
            // handle into; `prop` is a fully initialized allocation descriptor
            // for this device and is read only for this call. `rounded` is a
            // multiple of the driver's minimum granularity and `u64 as usize` is
            // lossless on the 64-bit targets Ember ships.
            unsafe {
                let mut handle: sys::CUmemGenericAllocationHandle = 0;
                let prop = self.prop();
                check(
                    "cuMemCreate",
                    sys::cuMemCreate(&mut handle, rounded as usize, &prop, 0),
                )?;
                Ok(handle as u64)
            }
        }

        /// Map an allocation from [`Cuda::create`] at exactly `va`.
        ///
        /// `bytes` must be a multiple of the granularity; `offset` selects the
        /// part of the allocation to map.
        pub fn map_handle(
            &self,
            handle: u64,
            va: u64,
            bytes: u64,
            offset: u64,
        ) -> anyhow::Result<()> {
            // SAFETY: `handle` came from `Cuda::create` and is not released;
            // `va` is a reserved range owned by this context and `bytes` is a
            // granularity multiple selected by the caller. `cuMemMap` reads only
            // these integers and records the mapping; it retains no pointer.
            unsafe {
                check(
                    "cuMemMap",
                    sys::cuMemMap(
                        va as sys::CUdeviceptr,
                        bytes as usize,
                        offset as usize,
                        handle as sys::CUmemGenericAllocationHandle,
                        0,
                    ),
                )
            }
        }

        /// Grant read/write access to a mapped range to this device and to every
        /// peer device the world declared.
        ///
        /// A same-process TP rank owns one allocation and every other rank reads
        /// it at this VA. `cuMemSetAccess` takes one descriptor per device, so
        /// the owner grants the whole mesh in one call; a separate
        /// `cuMemMap`/`cuMemSetAccess` on each peer is what would create a
        /// second physical mapping, which this path deliberately never does.
        pub fn set_access(&self, va: u64, bytes: u64) -> anyhow::Result<()> {
            let mut descs = Vec::with_capacity(1 + self.peer_devices.len());
            descs.push(sys::CUmemAccessDesc {
                location: self.prop().location,
                flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            });
            for &peer in &self.peer_devices {
                if peer == self.index {
                    continue;
                }
                let mut location = self.prop().location;
                location.__bindgen_anon_1.id = peer;
                descs.push(sys::CUmemAccessDesc {
                    location,
                    flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                });
            }
            // SAFETY: `descs` is a live `Vec<CUmemAccessDesc>` of
            // `descs.len()` initialized entries and `cuMemSetAccess` is told
            // exactly that length; each entry's location came from `self.prop()`
            // or replaced only its device id. `va`/`bytes` name a mapping this
            // context owns. The driver reads the slice during the call only.
            unsafe {
                check(
                    "cuMemSetAccess",
                    sys::cuMemSetAccess(
                        va as sys::CUdeviceptr,
                        bytes as usize,
                        descs.as_ptr(),
                        descs.len(),
                    ),
                )
            }
        }

        /// The ordinal this context was opened on.
        pub fn device_index(&self) -> i32 {
            self.index
        }

        /// The raw `CUcontext` as a `u64`, for a peer that needs to enable
        /// access to this context. Opaque; never dereferenced by the caller.
        pub fn context_handle(&self) -> u64 {
            self.ctx as u64
        }

        /// Whether this device may access `peer`'s memory, straight from the
        /// driver (`cuDeviceCanAccessPeer`). A driver error is an error, never a
        /// silent `false`.
        pub fn can_access_peer(&self, peer: i32) -> anyhow::Result<bool> {
            // SAFETY: `dev` and `can` are live locals of the driver's declared
            // output types; `self.device` is this context's device handle and
            // `peer` is a CLI/world ordinal the driver range-checks.
            unsafe {
                let mut dev: sys::CUdevice = 0;
                check("cuDeviceGet", sys::cuDeviceGet(&mut dev, peer))?;
                let mut can: std::os::raw::c_int = 0;
                check(
                    "cuDeviceCanAccessPeer",
                    sys::cuDeviceCanAccessPeer(&mut can, self.device, dev),
                )?;
                Ok(can != 0)
            }
        }

        /// Enable this context to dereference `peer_ctx`'s memory. The driver's
        /// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` is success: a second rank
        /// boot must not fail because the mesh is already wired.
        pub fn enable_peer_access(&self, peer_ctx: u64) -> anyhow::Result<()> {
            // SAFETY: the current context is this rank's (`Cuda::new`/`new_configured`
            // set it) and `peer_ctx` is a `CUcontext` this process retained for
            // another rank. `cuCtxEnablePeerAccess` takes two scalar handles and
            // retains no pointer; the already-enabled result is handled below.
            unsafe {
                let rc = sys::cuCtxEnablePeerAccess(peer_ctx as sys::CUcontext, 0);
                if rc == sys::CUresult::CUDA_SUCCESS
                    || rc == sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
                {
                    Ok(())
                } else {
                    Err(err("cuCtxEnablePeerAccess", rc))
                }
            }
        }

        /// Declare the devices that share this rank's address space. Call before
        /// the first mapping: every subsequent `set_access` grants the whole
        /// mesh in one `cuMemSetAccess`.
        pub fn set_peer_devices(&mut self, devices: Vec<i32>) {
            self.peer_devices = devices;
        }

        pub fn peer_devices(&self) -> &[i32] {
            &self.peer_devices
        }

        /// Install the world's lockstep gate and this rank's ordinal in it.
        /// Every `graph_launch` waits on the gate under an identity built from
        /// this rank's ordinal.
        pub fn set_launch_gate(&mut self, gate: Arc<LaunchGate>, rank: usize) {
            self.launch_gate = Some(gate);
            self.launch_rank = Some(rank);
        }

        pub fn clear_launch_gate(&mut self) {
            self.launch_gate = None;
            self.launch_rank = None;
        }

        /// Name the wave or single request every following gated launch
        /// belongs to. The ordinal keeps counting across waves; only the
        /// generation changes.
        pub fn set_launch_generation(&self, generation: u64) {
            self.launch_generation.set(generation);
        }

        /// Inspect the next raw gate entry without consuming it.
        pub fn next_gate_ordinal(&self) -> u64 {
            self.launch_ordinal.get() + 1
        }

        /// The identity of this rank's next gate entry: the configured
        /// generation, the graph, and a lifetime ordinal.
        fn next_launch_identity(&self, graph: &str) -> LaunchIdentity {
            let ordinal = self.next_gate_ordinal();
            self.launch_ordinal.set(ordinal);
            LaunchIdentity::new(self.launch_generation.get(), ordinal, graph)
        }

        /// Install the launch-capture sink. `None` keeps the shipped path; the
        /// session only installs one when `EMBER_CAPTURE` was set.
        pub fn set_capture(&mut self, capture: Option<Arc<dyn crate::CaptureSink>>) {
            self.capture = capture;
        }

        /// Create a physical allocation of `size` and map it at exactly `va`.
        /// Returns the handle so it can be released later.
        pub fn map_at(
            &self,
            va: u64,
            size: u64,
        ) -> anyhow::Result<sys::CUmemGenericAllocationHandle> {
            let gran = self.granularity()? as u64;
            let rounded = size.div_ceil(gran) * gran;
            let handle = self.create(rounded)?;
            self.map_handle(handle, va, rounded, 0)?;
            self.set_access(va, rounded)?;
            Ok(handle as sys::CUmemGenericAllocationHandle)
        }

        /// Place zeroed **host** memory at one of the plan's recorded addresses
        /// and register it, so a kernel can write a result the CPU reads with no
        /// copy.
        ///
        /// This is what `cuMemMap` cannot do: host memory is not a VMM
        /// allocation, so it fails with CUDA_ERROR_INVALID_VALUE. The publisher
        /// instead registers an existing host range at the plan's VA (its
        /// capture shows `HostRegister 0xc0000000000 528384 flags=2` followed by a
        /// device pointer *equal* to the host pointer), and kernels then address
        /// it directly - which is why a replay that skips the allocation faults
        /// at `0xc0000001a30`.
        pub fn map_host_at(&self, va: u64, size: u64) -> anyhow::Result<()> {
            // The three conditions the mapping below cannot investigate for
            // itself. `LoadPlan::build` refuses the same package fields, so a
            // boot cannot reach here with an invalid host allocation; this
            // second check keeps a direct caller honest too.
            let page = host_page_size();
            anyhow::ensure!(va != 0, "mapped host allocation has no recorded address");
            anyhow::ensure!(size != 0, "mapped host allocation at {va:#x} has zero size");
            anyhow::ensure!(
                va.is_multiple_of(page) && size.is_multiple_of(page),
                "mapped host allocation at {va:#x} ({size} B) is not {page}-byte aligned"
            );
            anyhow::ensure!(
                va.checked_add(size).is_some(),
                "mapped host allocation at {va:#x} ({size} B) ends past the address space"
            );
            #[cfg(target_os = "linux")]
            {
                // SAFETY: `mmap` with `MAP_FIXED_NOREPLACE` is asked to create
                // a *new* anonymous private mapping at a page-aligned address
                // that the preceding checks proved non-zero and in-bounds.
                // `MAP_FIXED_NOREPLACE` atomically fails with `EEXIST` if any
                // page of the range is already mapped, so it cannot replace a
                // live mapping (`MAP_FIXED` semantics are never used); the
                // returned address is checked below, which is the other half
                // of the guarantee. The kernel writes no memory through the
                // returned pointer here.
                unsafe {
                    let p = libc::mmap(
                        va as *mut libc::c_void,
                        size as usize,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                        -1,
                        0,
                    );
                    if p == libc::MAP_FAILED {
                        anyhow::bail!(
                            "mmap at {va:#x} ({size} B): {}",
                            std::io::Error::last_os_error()
                        );
                    }
                    if p as u64 != va {
                        // New mapping, wrong address: unmap it so a failed
                        // boot does not leak address space, then refuse.
                        libc::munmap(p, size as usize);
                        anyhow::bail!("mmap returned {:#x}, wanted {va:#x}", p as u64);
                    }
                    // Lock the pages before registering: `snapshot1` performs a
                    // system-scoped atomic on this range, and pageable-backed
                    // memory rejects it. Failure is not fatal: registration
                    // still succeeds for a pageable range.
                    let _ = libc::mlock(p, size as usize);
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                anyhow::bail!(
                    "mapped host allocations require Linux's MAP_FIXED_NOREPLACE at {va:#x}"
                );
            }
            // PORTABLE | DEVICEMAP: the device must be able to address it.
            const CU_MEMHOSTREGISTER_PORTABLE: u32 = 2;
            const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 1;
            // SAFETY: the range [va, va+size is the live anonymous mapping
            // just created above (the address equality check is what proves it
            // is at `va`), is page aligned, and stays mapped for the life of
            // the process. `cuMemHostRegister_v2` locks and pins it; it copies
            // no bytes and retains the address, which the process keeps.
            unsafe {
                check(
                    "cuMemHostRegister",
                    sys::cuMemHostRegister_v2(
                        va as *mut std::ffi::c_void,
                        size as usize,
                        CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )?;
            }
            // The graphs address this host VA directly (`0xc0000080000` is in
            // the reference package's captured arguments), so a driver that
            // placed the device alias elsewhere would silently give the host
            // and the kernels different memory. The official runtime queries
            // this alias and carries it (`helios/src/cuda.rs:386`); Ember's
            // fixed-VA model needs it to equal the host address, and a signed
            // but wrong package is refused rather than guessed at.
            let mut alias: sys::CUdeviceptr = 0;
            // SAFETY: `va` is the registered range above; `alias` is a live
            // local the driver writes one `CUdeviceptr` into.
            unsafe {
                check(
                    "cuMemHostGetDevicePointer",
                    sys::cuMemHostGetDevicePointer_v2(&mut alias, va as *mut std::ffi::c_void, 0),
                )?;
            }
            if alias as u64 != va {
                // SAFETY: `va` is the range registered a few lines above and
                // has not been unregistered since; `cuMemHostUnregister` takes
                // exactly that base pointer.
                unsafe {
                    let _ = sys::cuMemHostUnregister(va as *mut std::ffi::c_void);
                }
                anyhow::bail!(
                    "host mapping at {va:#x} has device alias {:#x}; Ember's graphs address \
                     the host VA directly",
                    alias as u64
                );
            }
            Ok(())
        }

        pub fn copy_htod(&self, dst: u64, src: &[u8]) -> anyhow::Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `src` is a live slice for `src.len()` bytes, and
            // `cuMemcpyHtoD_v2` is synchronous: it reads that range during the
            // call and retains neither the pointer nor any borrow. `dst` is a
            // device VA this context mapped (upload callers resolve it from the
            // plan); a stale VA is a driver error, not a host memory access.
            unsafe {
                check(
                    "cuMemcpyHtoD",
                    sys::cuMemcpyHtoD_v2(
                        dst as sys::CUdeviceptr,
                        src.as_ptr() as *const _,
                        src.len(),
                    ),
                )
            }
        }

        /// Asynchronous host-to-device copy on `stream`.
        ///
        /// Paired with a page-locked [`Pinned`] buffer, this lets the CPU read the
        /// next payload while the previous copy is still in flight. The weight
        /// upload is the one place that matters: 72 GiB of payload at one
        /// synchronous copy per extent costs more than the rest of startup.
        pub fn copy_htod_async(&self, stream: u64, dst: u64, src: &[u8]) -> anyhow::Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `src` is a live slice and `stream` a handle from
            // `stream_create`. The driver may read `src` until the stream is
            // synchronised, so every caller keeps the bytes alive that long:
            // `UploadPipeline` copies from a pinned slot and waits on the slot's
            // event before refilling it; the serve/mailbox callers stage into a
            // pinned arena or a buffer whose last use is followed by
            // `stream_sync`/`event_sync`. The block itself forms no reference
            // and the driver retains no Rust pointer.
            unsafe {
                check(
                    "cuMemcpyHtoDAsync",
                    sys::cuMemcpyHtoDAsync_v2(
                        dst as sys::CUdeviceptr,
                        src.as_ptr() as *const _,
                        src.len(),
                        stream as sys::CUstream,
                    ),
                )
            }
        }

        /// `cuMemcpyHtoDAsync` from a raw host pointer.
        ///
        /// The Engram mailbox worker fills a pinned staging plane while this
        /// copy is already queued behind a `cuStreamWaitValue32`; taking a
        /// `&[u8]` there would claim immutability the worker does not have.
        /// The caller keeps the allocation alive until the stream drains.
        ///
        /// # Safety
        /// `src` must name `len` readable bytes that stay valid until `stream`
        /// is synchronised.
        pub unsafe fn copy_htod_async_raw(
            &self,
            stream: u64,
            dst: u64,
            src: *const u8,
            len: usize,
        ) -> anyhow::Result<()> {
            if len == 0 {
                return Ok(());
            }
            check(
                "cuMemcpyHtoDAsync",
                sys::cuMemcpyHtoDAsync_v2(
                    dst as sys::CUdeviceptr,
                    src as *const _,
                    len,
                    stream as sys::CUstream,
                ),
            )
        }

        /// Fill device memory with a byte value (`cuMemsetD8`). Used to test
        /// whether a fault or a NaN comes from memory the publisher never wrote:
        /// `cuMemCreate` pages are not guaranteed to be zeroed.
        pub fn memset_d8(&self, dst: u64, value: u8, bytes: usize) -> anyhow::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: `dst` is a device address this context mapped, and the
            // operation is a synchronous scalar byte fill; it retains nothing.
            unsafe {
                check(
                    "cuMemsetD8",
                    sys::cuMemsetD8_v2(dst as sys::CUdeviceptr, value, bytes),
                )
            }
        }

        /// Read `src` from `context`'s device. Capture uses this for a peer
        /// pointer: the bytes belong to the owning rank's device, so the read
        /// runs in that context and the previous context is restored before
        /// returning.
        pub fn copy_dtoh_in_context(
            &self,
            context: u64,
            dst: &mut [u8],
            src: u64,
        ) -> anyhow::Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: `context` is a handle this process retained (peer-context
            // capture) and `dst` is a live mutable slice; `cuMemcpyDtoH_v2`
            // writes exactly `dst.len()` bytes during the call. `self.ctx` is the
            // context that was current before the switch and is made current
            // again even when the copy fails.
            unsafe {
                let previous = self.ctx;
                check(
                    "cuCtxSetCurrent",
                    sys::cuCtxSetCurrent(context as sys::CUcontext),
                )?;
                let result = check(
                    "cuMemcpyDtoH",
                    sys::cuMemcpyDtoH_v2(
                        dst.as_mut_ptr() as *mut _,
                        src as sys::CUdeviceptr,
                        dst.len(),
                    ),
                );
                check("cuCtxSetCurrent", sys::cuCtxSetCurrent(previous))?;
                result
            }
        }

        /// Read device memory back to the host. Used to collect the sampled
        /// token after a decode step (`request_pending_token`).
        pub fn copy_dtoh(&self, dst: &mut [u8], src: u64) -> anyhow::Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: `dst` is a live mutable slice of `dst.len()` bytes and
            // `cuMemcpyDtoH_v2` writes exactly that many during the synchronous
            // call. `src` is a device VA the caller resolved from the plan.
            unsafe {
                check(
                    "cuMemcpyDtoH",
                    sys::cuMemcpyDtoH_v2(
                        dst.as_mut_ptr() as *mut _,
                        src as sys::CUdeviceptr,
                        dst.len(),
                    ),
                )
            }
        }

        /// Asynchronous device-to-host copy on `stream`.
        ///
        /// The caller must keep `dst` alive and untouched until the stream is
        /// synchronized. Used by the dense lookahead readback so one step's
        /// completion rows can be copied while the next step executes.
        pub fn copy_dtoh_async(&self, stream: u64, dst: &mut [u8], src: u64) -> anyhow::Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: `dst` is a live mutable slice and `stream` a stream handle
            // from this crate. The driver writes `dst` until the stream is
            // synchronised, so the caller keeps the buffer alive and untouched
            // until then (the dense lookahead and `dump_records` both hold it
            // across `stream_sync`); the function retains no Rust borrow.
            unsafe {
                check(
                    "cuMemcpyDtoHAsync",
                    sys::cuMemcpyDtoHAsync_v2(
                        dst.as_mut_ptr() as *mut _,
                        src as sys::CUdeviceptr,
                        dst.len(),
                        stream as sys::CUstream,
                    ),
                )
            }
        }

        /// Make `stream` wait for everything recorded before `event`.
        pub fn stream_wait_event(&self, stream: u64, event: u64) -> anyhow::Result<()> {
            // SAFETY: both operands are driver handles produced by
            // `stream_create`/`event_create` and still alive; the call records a
            // wait and touches no Rust memory.
            unsafe {
                check(
                    "cuStreamWaitEvent",
                    sys::cuStreamWaitEvent(stream as sys::CUstream, event as sys::CUevent, 0),
                )
            }
        }

        pub fn load_module(&self, image: &[u8]) -> anyhow::Result<Module> {
            // SAFETY: `image` is the package's decrypted cubin/PTX and lives
            // for the whole call; `cuModuleLoadData` reads it during the call,
            // writes one handle into the live local `m`, and copies the image
            // rather than retaining the slice.
            unsafe {
                let mut m: sys::CUmodule = std::ptr::null_mut();
                check(
                    "cuModuleLoadData",
                    sys::cuModuleLoadData(&mut m, image.as_ptr() as *const _),
                )?;
                Ok(Module(m))
            }
        }

        /// Apply one signed `Function.attributes` pair. The official loader
        /// calls `cuFuncSetAttribute(handle, id, value)` for each pair before
        /// any graph is built (`helios/src/runtime_package/mod.rs:744-749`),
        /// and its package validator admits only ids 8, 9, 14 and 15
        /// (`format.rs:477-488`).
        pub fn set_function_attribute(
            &self,
            f: &Function,
            id: i32,
            value: i32,
        ) -> anyhow::Result<()> {
            if !matches!(id, 8 | 9 | 14 | 15) {
                anyhow::bail!(
                    "function attribute id {id} is not one the official package format admits \
                     (8, 9, 14, 15)"
                );
            }
            // SAFETY: the `matches!` guard above admits only 8, 9, 14 and 15,
            // which are valid discriminants of `CUfunction_attribute` in the
            // CUDA 13.4 bindings this crate builds with (`cuda-13040`), so the
            // transmute cannot produce an invalid enum value.
            let attribute: sys::CUfunction_attribute = unsafe { std::mem::transmute(id as u32) };
            // SAFETY: `f.0` is a function handle from `cuModuleGetFunction`
            // for a module this context loaded; `attribute` is one of the four
            // in-range discriminants checked above and `value` is the signed
            // pair the package declares. The call reads no Rust memory.
            unsafe {
                check(
                    "cuFuncSetAttribute",
                    sys::cuFuncSetAttribute(f.0, attribute, value),
                )
            }
        }

        /// `cuFuncGetParamInfo`: `(offset, size)` of parameter `index`, or
        /// `None` when the driver reports `CUDA_ERROR_INVALID_VALUE` - the
        /// official loader's end-of-list probe
        /// (`helios/src/runtime_package/mod.rs:736-741`). Any other status is
        /// an error.
        pub fn func_param_info(
            &self,
            f: &Function,
            index: usize,
        ) -> anyhow::Result<Option<(usize, usize)>> {
            // SAFETY: `f.0` is a function handle from `cuModuleGetFunction`
            // for a module this context loaded; `offset` and `size` are live
            // output locals for this call. The driver writes at most those two
            // `usize`s and retains neither.
            unsafe {
                let mut offset = 0usize;
                let mut size = 0usize;
                let status = sys::cuFuncGetParamInfo(f.0, index, &mut offset, &mut size);
                if status == sys::CUresult::CUDA_SUCCESS {
                    Ok(Some((offset, size)))
                } else if status == sys::CUresult::CUDA_ERROR_INVALID_VALUE {
                    Ok(None)
                } else {
                    check("cuFuncGetParamInfo", status)?;
                    Ok(None)
                }
            }
        }

        /// Raise the dynamic shared memory ceiling for a function. Without
        /// this the driver rejects any node asking for more than 48 KiB
        /// (`cuGraphAddKernelNode: invalid argument`).
        pub fn set_max_dynamic_smem(&self, f: &Function, bytes: u32) -> anyhow::Result<()> {
            // SAFETY: `f.0` is a live `CUfunction` handle from
            // `cuModuleGetFunction` and the attribute id is the constant
            // `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`. Both are
            // scalars: the driver reads no Rust memory and retains no pointer.
            // A `bytes` above `i32::MAX` is not representable in the driver's
            // `int` argument; both in-tree callers refuse a shared size above
            // 48 KiB before calling.
            unsafe {
                check(
                    "cuFuncSetAttribute",
                    sys::cuFuncSetAttribute(
                        f.0,
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        bytes as std::os::raw::c_int,
                    ),
                )
            }
        }

        pub fn graph_create(&self) -> anyhow::Result<u64> {
            // Take the process-wide build gate before the first traced call and
            // hold it in this context until the graph is instantiated:
            // `cuGraphCreate`, every `cuGraphAdd*` and `cuGraphInstantiate*`
            // are the calls CUPTI's node trace hooks.
            //
            // A build that errored before instantiating left its guard here.
            // Release it before taking the gate again, or this create would
            // wait on its own hold.
            {
                let mut held = self
                    .serial_build
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let stale = held.take();
                drop(stale);
            }
            let serial = serial_graph_build_guard();
            *self
                .serial_build
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = serial;
            // SAFETY: `cuGraphCreate` writes one handle into the live local
            // `g` and reads only the scalar flags argument.
            unsafe {
                let mut g: sys::CUgraph = std::ptr::null_mut();
                check("cuGraphCreate", sys::cuGraphCreate(&mut g, 0))?;
                Ok(g as u64)
            }
        }

        /// Add one kernel node.
        ///
        /// `args` is the node's argument block, not an arbitrary pointer
        /// array: the driver reads `cuFuncGetParamCount(func)` pointers from
        /// it and then reads each parameter's declared width from the pointer
        /// at that index. Both directions are checked here, against the loaded
        /// function, before any driver call. A package that supplies fewer or
        /// shorter argument blobs than the kernel reads is a typed
        /// [`ArgumentRefusal`], never a read past the block.
        pub fn graph_add_kernel(
            &self,
            graph: u64,
            deps: &[u64],
            func: &Function,
            grid: [u32; 3],
            block: [u32; 3],
            smem: u32,
            args: &AlignedArgs,
        ) -> anyhow::Result<u64> {
            let widths = self.parameter_widths(func)?;
            check_argument_lengths(&widths, args.lengths())?;
            let mut params = args.pointers();
            // SAFETY: every handle (`graph`, `deps`, `func.0`) is a value this
            // crate obtained from the driver and has not released; `params` is
            // a live array of `args.offsets.len() == args.lengths().len()`
            // pointers, at least the function's parameter count (checked
            // above), and every pointed-to block is at least the parameter
            // width the driver copies (checked above). The driver copies the
            // values during this call and retains neither `params` nor the
            // pointers; `args` outlives the call.
            unsafe {
                let mut node: sys::CUgraphNode = std::ptr::null_mut();
                let dep_nodes: Vec<sys::CUgraphNode> =
                    deps.iter().map(|d| *d as sys::CUgraphNode).collect();
                let p = sys::CUDA_KERNEL_NODE_PARAMS {
                    ctx: std::ptr::null_mut(),
                    kern: std::ptr::null_mut(),
                    func: func.0,
                    gridDimX: grid[0],
                    gridDimY: grid[1],
                    gridDimZ: grid[2],
                    blockDimX: block[0],
                    blockDimY: block[1],
                    blockDimZ: block[2],
                    sharedMemBytes: smem,
                    kernelParams: params.as_mut_ptr(),
                    extra: std::ptr::null_mut(),
                };
                check(
                    "cuGraphAddKernelNode",
                    sys::cuGraphAddKernelNode_v2(
                        &mut node,
                        graph as sys::CUgraph,
                        dep_nodes.as_ptr(),
                        dep_nodes.len(),
                        &p,
                    ),
                )?;
                Ok(node as u64)
            }
        }

        /// Apply one of a kernel node's captured launch attributes, exactly as
        /// the signed package records it. `value` is the field-6 64-byte blob
        /// (`{1: id, 2: {1: data}}`); Flare copies all 64 bytes into an
        /// eight-word aligned block and passes it to
        /// `cuGraphKernelNodeSetAttribute` unchanged.
        pub fn graph_set_kernel_attribute(
            &self,
            node: u64,
            id: u64,
            value: &[u8],
        ) -> anyhow::Result<()> {
            let id = u32::try_from(id)
                .map_err(|_| anyhow::anyhow!("graph node attribute id {id} exceeds u32"))?;
            // Map the captured integer to the driver's enum **without** a
            // `transmute`: `CUkernelNodeAttrID` is a Rust enum, and integers
            // outside its variants (the old 0..=18 guard let 15 through) make
            // an invalid value, which is immediate undefined behaviour. The
            // package's attribute index is untrusted input.
            let attr = match id {
                0 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_IGNORE,
                1 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                2 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                3 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY,
                4 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                5 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
                6 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                7 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT,
                8 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PRIORITY,
                9 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP,
                10 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN,
                11 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                12 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT,
                13 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE,
                14 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                16 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING,
                17 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE,
                18 => sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE,
                other => anyhow::bail!(
                    "graph node attribute id {other} is not a CUDA 13.4 launch attribute"
                ),
            };
            let mut words = [0u64; 8];
            let n = value.len().min(64);
            // SAFETY: `value` is valid for `value.len()` and `n <= value.len()`;
            // `words` is a live 64-byte array and `n <= 64`. The two ranges do
            // not overlap because one is the package's buffer and the other a
            // local. The remaining bytes stay zero.
            unsafe {
                std::ptr::copy_nonoverlapping(value.as_ptr(), words.as_mut_ptr().cast::<u8>(), n);
            }
            // SAFETY: `node` was returned by `cuGraphAddKernelNode` for a graph
            // this crate owns, `attr` is a valid enum variant (mapped above),
            // and `words` is 8-byte aligned and all 64 bytes initialized. The
            // driver copies the value; it does not retain the pointer.
            unsafe {
                check(
                    "cuGraphKernelNodeSetAttribute",
                    sys::cuGraphKernelNodeSetAttribute(
                        node as sys::CUgraphNode,
                        attr,
                        words.as_ptr().cast(),
                    ),
                )
            }
        }

        pub fn graph_add_memcpy(
            &self,
            graph: u64,
            deps: &[u64],
            dst: u64,
            src: u64,
            len: u64,
        ) -> anyhow::Result<u64> {
            // SAFETY: `node` is a live output local; `dep_nodes` is a live Vec
            // of node handles with its length passed alongside; `p` is a fully
            // initialized `CUDA_MEMCPY3D` naming device addresses in this
            // context. The driver copies the descriptor and retains no pointer.
            unsafe {
                let mut node: sys::CUgraphNode = std::ptr::null_mut();
                let dep_nodes: Vec<sys::CUgraphNode> =
                    deps.iter().map(|d| *d as sys::CUgraphNode).collect();
                let p = sys::CUDA_MEMCPY3D {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcZ: 0,
                    srcLOD: 0,
                    srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                    srcHost: std::ptr::null(),
                    srcDevice: src as sys::CUdeviceptr,
                    srcArray: std::ptr::null_mut(),
                    srcPitch: 0,
                    srcHeight: 0,
                    dstXInBytes: 0,
                    dstY: 0,
                    dstZ: 0,
                    dstLOD: 0,
                    dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                    dstHost: std::ptr::null_mut(),
                    dstDevice: dst as sys::CUdeviceptr,
                    dstArray: std::ptr::null_mut(),
                    dstPitch: 0,
                    dstHeight: 0,
                    WidthInBytes: len as usize,
                    Height: 1,
                    Depth: 1,
                    reserved0: std::ptr::null_mut(),
                    reserved1: std::ptr::null_mut(),
                };
                check(
                    "cuGraphAddMemcpyNode",
                    sys::cuGraphAddMemcpyNode(
                        &mut node,
                        graph as sys::CUgraph,
                        dep_nodes.as_ptr(),
                        dep_nodes.len(),
                        &p,
                        std::ptr::null_mut(),
                    ),
                )?;
                Ok(node as u64)
            }
        }

        /// A graph memset node. Every field of the signed record is passed
        /// through verbatim; the package's own parameters are the ones the
        /// official runtime issues. The MTP and vision graphs use these to
        /// reset counters and pages between their users, which is why a replay
        /// that ignores them accumulates and every epilogue after the first is
        /// skipped.
        pub fn graph_add_memset(
            &self,
            graph: u64,
            deps: &[u64],
            dst: u64,
            params: MemsetParams,
        ) -> anyhow::Result<u64> {
            // SAFETY: `node` is a live output local; `dep_nodes` is a live Vec
            // of node handles with its length passed; `p` is a fully initialized
            // memset descriptor over a device address this context owns, and
            // `self.ctx` is its current context. The driver copies `p`.
            unsafe {
                let mut node: sys::CUgraphNode = std::ptr::null_mut();
                let dep_nodes: Vec<sys::CUgraphNode> =
                    deps.iter().map(|d| *d as sys::CUgraphNode).collect();
                let p = sys::CUDA_MEMSET_NODE_PARAMS {
                    dst: dst as sys::CUdeviceptr,
                    pitch: params.pitch as usize,
                    value: params.value,
                    elementSize: params.element_size,
                    width: params.width as usize,
                    height: params.height as usize,
                };
                check(
                    "cuGraphAddMemsetNode",
                    sys::cuGraphAddMemsetNode(
                        &mut node,
                        graph as sys::CUgraph,
                        dep_nodes.as_ptr(),
                        dep_nodes.len(),
                        &p,
                        self.ctx as sys::CUcontext,
                    ),
                )?;
                Ok(node as u64)
            }
        }

        pub fn graph_add_empty(&self, graph: u64, deps: &[u64]) -> anyhow::Result<u64> {
            // SAFETY: `graph` and every entry of `deps` are handles this crate
            // obtained for the same graph/context; `dep_nodes` is a live Vec with
            // its length passed, and `node` is a live output local.
            unsafe {
                let mut node: sys::CUgraphNode = std::ptr::null_mut();
                let dep_nodes: Vec<sys::CUgraphNode> =
                    deps.iter().map(|d| *d as sys::CUgraphNode).collect();
                check(
                    "cuGraphAddEmptyNode",
                    sys::cuGraphAddEmptyNode(
                        &mut node,
                        graph as sys::CUgraph,
                        dep_nodes.as_ptr(),
                        dep_nodes.len(),
                    ),
                )?;
                Ok(node as u64)
            }
        }

        /// `cuGraphAddEventWaitNode`: the captured wait on the Engram ready
        /// event, which orders `_lookup` after the staging copy.
        pub fn graph_add_event_wait(
            &self,
            graph: u64,
            deps: &[u64],
            event: u64,
        ) -> anyhow::Result<u64> {
            // SAFETY: `graph`, `deps`, and `event` are handles this crate owns
            // and has not destroyed; `dep_nodes` is a live Vec and `node` a live
            // output local. The driver retains none of the Rust pointers.
            unsafe {
                let mut node: sys::CUgraphNode = std::ptr::null_mut();
                let dep_nodes: Vec<sys::CUgraphNode> =
                    deps.iter().map(|d| *d as sys::CUgraphNode).collect();
                check(
                    "cuGraphAddEventWaitNode",
                    sys::cuGraphAddEventWaitNode(
                        &mut node,
                        graph as sys::CUgraph,
                        dep_nodes.as_ptr(),
                        dep_nodes.len(),
                        event as sys::CUevent,
                    ),
                )?;
                Ok(node as u64)
            }
        }

        pub fn graph_add_dependency(
            &self,
            graph: u64,
            from: u64,
            to: u64,
            tag: Option<[u8; 8]>,
        ) -> anyhow::Result<()> {
            let tag = typed_edge_tag(tag, typed_edges_enabled());
            // SAFETY: `graph`, `from`, and `to` are handles from this crate's
            // graph builder; `edge` is a fully initialized POD descriptor and
            // the driver is told exactly one dependency. No Rust pointer is
            // retained after the call.
            unsafe {
                let edge = sys::CUgraphEdgeData {
                    from_port: tag[0],
                    to_port: tag[1],
                    type_: tag[2],
                    reserved: [tag[3], tag[4], tag[5], tag[6], tag[7]],
                };
                check(
                    "cuGraphAddDependencies",
                    sys::cuGraphAddDependencies_v2(
                        graph as sys::CUgraph,
                        &(from as sys::CUgraphNode),
                        &(to as sys::CUgraphNode),
                        &edge,
                        1,
                    ),
                )
            }
        }

        /// Instantiate with the flags the package's own `GraphIndex.flags`
        /// declares. The official loader passes that word verbatim
        /// (`helios/src/runtime_package/mod.rs:1011-1014`) after validating it
        /// against bits `0x1|0x8`; a graph that declares 0 must not be given
        /// AUTO_FREE_ON_LAUNCH.
        pub fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> anyhow::Result<u64> {
            // Instantiate is the last traced call of the build: release the
            // process-wide build gate after it returns, or when this call
            // fails, so the next rank may build.
            let _serial = self
                .serial_build
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            // SAFETY: `graph` is a graph handle this crate created and has not
            // destroyed; `exec` is a live output local; `flags` is the
            // package-validated word (bits `0x1|0x8`). The driver reads no
            // Rust memory.
            unsafe {
                let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                if std::env::var_os("EMBER_TRACE_LAUNCH_FLAGS").is_some() {
                    eprintln!(
                        "[ flags ] cuGraphInstantiateWithFlags flags={flags:#x} \
                         (signed graph flags; EMBER_LAUNCH_FLAGS={})",
                        launch_flags()?.receipt()
                    );
                }
                check(
                    "cuGraphInstantiateWithFlags",
                    sys::cuGraphInstantiateWithFlags(&mut exec, graph as sys::CUgraph, flags),
                )?;
                Ok(exec as u64)
            }
        }

        pub fn graph_instantiate(&self, graph: u64) -> anyhow::Result<u64> {
            // Same window as `graph_instantiate_with_flags`: the gate is held
            // through this call and released after it (or on its failure).
            let _serial = self
                .serial_build
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            let policy = launch_flags()?;
            let flags = policy.graph_instantiate_flags();
            // SAFETY: `graph` is a graph handle this crate created and has not
            // destroyed, `exec` is a live output local, and `flags` is one of the
            // two values the enum documents. The driver reads no Rust memory.
            unsafe {
                let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                if std::env::var_os("EMBER_TRACE_LAUNCH_FLAGS").is_some() {
                    eprintln!(
                        "[ flags ] cuGraphInstantiateWithFlags flags={flags:#x} \
                         (EMBER_LAUNCH_FLAGS={})",
                        policy.receipt()
                    );
                }
                check(
                    "cuGraphInstantiateWithFlags",
                    // Current: CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 0x1,
                    // the signed package's graph.flags value. Legacy: 0.
                    sys::cuGraphInstantiateWithFlags(&mut exec, graph as sys::CUgraph, flags),
                )?;
                Ok(exec as u64)
            }
        }

        /// Upload an instantiated graph to the device before its first launch.
        ///
        /// `cuGraphLaunch` uploads a graph executable lazily, inside the first
        /// launch call. On the DSV41 package that is the prefill window's
        /// 10,702-node graph, so the first long request after boot paid the
        /// upload in its first window while every later window reused it. The
        /// boot's catalogue seed instantiates the prefill rungs; this call
        /// moves the upload into that seed, before `/health`, so the first
        /// request's first launch is a hit. Downloads the graph's kernel
        /// parameters only; it executes no node.
        ///
        /// The upload is asynchronous on `stream`; the call synchronises it so
        /// a later launch on another stream cannot race a partly uploaded
        /// executable. A failure is the caller's to report: the graph is still
        /// valid and its first launch falls back to the lazy upload.
        pub fn graph_upload(&self, exec: u64, stream: u64) -> anyhow::Result<()> {
            // SAFETY: `exec` is a handle from `cuGraphInstantiateWithFlags` that
            // has not been destroyed; `stream` is a handle from `stream_create`
            // or 0 (the legacy default stream). Both calls read no Rust memory.
            unsafe {
                check(
                    "cuGraphUpload",
                    sys::cuGraphUpload(exec as sys::CUgraphExec, stream as sys::CUstream),
                )?;
                check(
                    "cuStreamSynchronize",
                    sys::cuStreamSynchronize(stream as sys::CUstream),
                )
            }
        }

        /// Release an instantiated graph. A per-node trace builds and launches
        /// one graph per record, so without this the driver would accumulate
        /// thousands of live executables.
        pub fn graph_exec_destroy(&self, exec: u64) -> anyhow::Result<()> {
            // SAFETY: `exec` is a handle from `cuGraphInstantiateWithFlags` that
            // has not been destroyed; the call releases it and takes no pointer.
            unsafe {
                check(
                    "cuGraphExecDestroy",
                    sys::cuGraphExecDestroy(exec as sys::CUgraphExec),
                )
            }
        }

        pub fn graph_destroy(&self, graph: u64) -> anyhow::Result<()> {
            // A graph destroyed without being instantiated is the end of its
            // build window too: release the build gate it was created under.
            let _serial = self
                .serial_build
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            // SAFETY: `graph` is a handle from `cuGraphCreate` that has not been
            // destroyed; the call releases it and takes no pointer.
            unsafe { check("cuGraphDestroy", sys::cuGraphDestroy(graph as sys::CUgraph)) }
        }

        pub fn stream_create(&self) -> anyhow::Result<u64> {
            let policy = launch_flags()?;
            let flags = policy.stream_create_flags();
            // SAFETY: `cuStreamCreate` writes one handle into the live local
            // `s` and reads only the scalar flags value chosen by the policy.
            unsafe {
                let mut s: sys::CUstream = std::ptr::null_mut();
                if std::env::var_os("EMBER_TRACE_LAUNCH_FLAGS").is_some() {
                    eprintln!(
                        "[ flags ] cuStreamCreate flags={flags:#x} (EMBER_LAUNCH_FLAGS={})",
                        policy.receipt()
                    );
                }
                // Current: CU_STREAM_NON_BLOCKING = 0x1, matching Flare's model
                // and copy streams. Legacy: 0.
                check("cuStreamCreate", sys::cuStreamCreate(&mut s, flags))?;
                Ok(s as u64)
            }
        }

        pub fn graph_launch(&self, exec: u64, stream: u64) -> anyhow::Result<()> {
            self.graph_launch_shaped(exec, stream, "graph_launch", BatchFingerprint::unshaped())
        }

        /// Vote on this rank's batch shape at the launch gate without
        /// enqueueing a graph. Serve uses this to agree on the admitted/refused
        /// set before any rank launches.
        pub fn wait_launch_gate(
            &self,
            graph: &str,
            fingerprint: BatchFingerprint,
        ) -> anyhow::Result<()> {
            if let Some(gate) = &self.launch_gate {
                // A gate implies a world, and a world names every rank; the
                // single-rank boot never installs one. `unwrap_or(0)` keeps the
                // degree-1 world working if a future caller installs a gate
                // before its ordinal.
                let rank = self.launch_rank.unwrap_or(0);
                gate.wait(rank, self.next_launch_identity(graph), fingerprint)?;
            }
            Ok(())
        }

        /// Launch `exec` on `stream` after every rank arrives at the gate with
        /// the same launch identity and batch shape.
        ///
        /// `graph` names the launch and the lifetime ordinal is this rank's
        /// gate-entry count, so a rank that staged a different slice, skipped a
        /// maintenance launch, or followed a peer into the next wave fails the
        /// gate with a typed `IdentityMismatch` naming both launches instead of
        /// enqueueing its graph against a world running different work.
        pub fn graph_launch_shaped(
            &self,
            exec: u64,
            stream: u64,
            graph: &str,
            fingerprint: BatchFingerprint,
        ) -> anyhow::Result<()> {
            self.graph_launch_shaped_observed(exec, stream, graph, fingerprint, None, None)
                .map(|_| ())
        }

        /// [`Self::graph_launch_shaped`] with an optional event pair recorded
        /// around the launch and the launch-gate wait returned.
        ///
        /// Both events are recorded **inside** this call: `begin` after the
        /// gate releases and before `cuGraphLaunch`, `end` after the launch is
        /// enqueued. The begin position is the whole point — a caller that
        /// recorded it before the gate would put the host's rank wait inside the
        /// graph window, and that wait can overlap the previous step's device
        /// work. Returns `(gate_ns, events_ok)`; an event-record failure leaves
        /// the launch untouched and reports `events_ok = false`, so a diagnostic
        /// never fails a step. The plain path passes `None`/`None` and reads no
        /// clock.
        pub fn graph_launch_shaped_observed(
            &self,
            exec: u64,
            stream: u64,
            graph: &str,
            fingerprint: BatchFingerprint,
            begin: Option<u64>,
            end: Option<u64>,
        ) -> anyhow::Result<(u64, bool)> {
            // All ranks must have committed before any of them launches. The
            // barrier is the runtime half of `LockstepGraph::require_launch_gate`;
            // a rank that fails to arrive blocks its peers here instead of
            // letting them run a graph against a half-mapped world.
            // Capture before the gate: every rank snapshots its inputs, then
            // all ranks are released together. Waiting first would let a peer
            // launch and overwrite a buffer this rank is about to read.
            if let Some(capture) = &self.capture {
                capture.before_launch(self, exec, stream);
            }
            let clock = begin.is_some().then(std::time::Instant::now);
            self.wait_launch_gate(graph, fingerprint)?;
            let gate_ns = clock.map_or(0, |start| {
                u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });
            let mut events_ok = true;
            if let Some(begin) = begin {
                if self.event_record(begin, stream).is_err() {
                    events_ok = false;
                }
            }
            // SAFETY: `exec` is an instantiated graph this crate owns and
            // `stream` a stream handle; both are still alive and the gate above
            // has released every rank. The call enqueues and retains no Rust
            // pointer.
            let result = unsafe {
                check(
                    "cuGraphLaunch",
                    sys::cuGraphLaunch(exec as sys::CUgraphExec, stream as sys::CUstream),
                )
            };
            if result.is_ok() {
                if let Some(end) = end {
                    if self.event_record(end, stream).is_err() {
                        events_ok = false;
                    }
                }
                if let Some(capture) = &self.capture {
                    capture.after_launch(self, stream);
                }
            }
            result.map(|()| (gate_ns, events_ok))
        }

        pub fn stream_sync(&self, stream: u64) -> anyhow::Result<()> {
            // SAFETY: `stream` is a handle from `stream_create`; the call waits
            // on it and reads no Rust memory.
            let result = unsafe {
                check(
                    "cuStreamSynchronize",
                    sys::cuStreamSynchronize(stream as sys::CUstream),
                )
            };
            if result.is_ok() {
                if let Some(capture) = &self.capture {
                    capture.after_sync(self, stream);
                }
            }
            result
        }

        /// `cuStreamWaitValue32_v2` with `CU_STREAM_WAIT_VALUE_EQ`: the host
        /// transfer stream blocks until the mapped staging flag reads `value`.
        pub fn stream_wait_value32(
            &self,
            stream: u64,
            addr: u64,
            value: u32,
        ) -> anyhow::Result<()> {
            // SAFETY: `stream` is a stream handle and `addr` is the host VA of
            // the caller's mapped pinned staging flag (a live `Pinned` buffer);
            // `value` is a scalar. The driver polls that word and retains no
            // Rust pointer; the memory stays alive until the stream drains.
            unsafe {
                check(
                    "cuStreamWaitValue32",
                    sys::cuStreamWaitValue32_v2(
                        stream as sys::CUstream,
                        addr as sys::CUdeviceptr,
                        value,
                        sys::CUstreamWaitValue_flags_enum::CU_STREAM_WAIT_VALUE_EQ as u32,
                    ),
                )
            }
        }

        /// Wait for everything recorded before `event` on any stream to finish.
        pub fn event_sync(&self, event: u64) -> anyhow::Result<()> {
            // SAFETY: `event` is a handle from `event_create`; the call waits on
            // it and reads no Rust memory.
            let result = unsafe {
                check(
                    "cuEventSynchronize",
                    sys::cuEventSynchronize(event as sys::CUevent),
                )
            };
            if result.is_ok() {
                if let Some(capture) = &self.capture {
                    capture.after_event_sync(self);
                }
            }
            result
        }

        /// Whether everything recorded before `event` has completed.
        ///
        /// A nonblocking probe for a stop path: a device event the stop cannot
        /// interrupt (a prefetched successor blocked behind an Engram mailbox)
        /// must not hold the rank past the drain bound. `cuEventQuery` reads no
        /// Rust memory and does not wait.
        pub fn event_query(&self, event: u64) -> anyhow::Result<bool> {
            // SAFETY: `event` is a handle from `event_create`; the call only
            // reads its completion state.
            let rc = unsafe { sys::cuEventQuery(event as sys::CUevent) };
            if rc == sys::CUresult::CUDA_ERROR_NOT_READY {
                return Ok(false);
            }
            check("cuEventQuery", rc)?;
            Ok(true)
        }

        // The event calls the opt-in profiler needs, plus
        // the ones the upload pipeline uses to know when a staging slot is free. A
        // profile puts a GPU-side clock around a graph launch without changing
        // launch order.
        /// `cuEventCreate` with default flags (timing enabled). Handle is a raw
        /// `CUevent` cast to `u64`.
        pub fn event_create(&self) -> anyhow::Result<u64> {
            // SAFETY: `cuEventCreate` writes one handle into the live local `e`
            // and reads only the scalar flags.
            unsafe {
                let mut e: sys::CUevent = std::ptr::null_mut();
                check("cuEventCreate", sys::cuEventCreate(&mut e, 0))?;
                Ok(e as u64)
            }
        }

        /// `cuEventCreate` with `CU_EVENT_DISABLE_TIMING`: the Engram ready
        /// event a captured graph waits on.
        pub fn event_create_disable_timing(&self) -> anyhow::Result<u64> {
            // SAFETY: `cuEventCreate` writes one handle into the live local `e`
            // and reads only the scalar flags (`CU_EVENT_DISABLE_TIMING`).
            unsafe {
                let mut e: sys::CUevent = std::ptr::null_mut();
                check(
                    "cuEventCreate",
                    sys::cuEventCreate(
                        &mut e,
                        sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
                    ),
                )?;
                Ok(e as u64)
            }
        }

        pub fn event_record(&self, event: u64, stream: u64) -> anyhow::Result<()> {
            // SAFETY: both are handles this crate created and has not destroyed;
            // the call records the event and reads no Rust memory.
            unsafe {
                check(
                    "cuEventRecord",
                    sys::cuEventRecord(event as sys::CUevent, stream as sys::CUstream),
                )
            }
        }

        /// Milliseconds between two recorded events, per `cuEventElapsedTime`
        /// (`_v2` on the CUDA-13 bindings this crate builds with).
        pub fn event_elapsed_ms(&self, start: u64, end: u64) -> anyhow::Result<f32> {
            // SAFETY: `ms` is a live `f32` local the driver writes; both event
            // handles were created with timing enabled and recorded.
            unsafe {
                let mut ms: f32 = 0.0;
                check(
                    "cuEventElapsedTime",
                    sys::cuEventElapsedTime_v2(&mut ms, start as sys::CUevent, end as sys::CUevent),
                )?;
                Ok(ms)
            }
        }

        pub fn event_destroy(&self, event: u64) -> anyhow::Result<()> {
            // SAFETY: `event` is a handle from `event_create` that has not been
            // destroyed; the call releases it and takes no pointer.
            unsafe {
                check(
                    "cuEventDestroy",
                    sys::cuEventDestroy_v2(event as sys::CUevent),
                )
            }
        }

        /// `cuFuncGetParamCount` — the same source the runtime validates the
        /// catalog against.
        pub fn param_count(&self, f: &Function) -> anyhow::Result<usize> {
            // SAFETY: `f.0` is a function handle from `cuModuleGetFunction` and
            // `n` is a live `usize` local the driver writes.
            unsafe {
                let mut n = 0usize;
                check("cuFuncGetParamCount", sys::cuFuncGetParamCount(f.0, &mut n))?;
                Ok(n)
            }
        }

        /// `cuFuncGetParamInfo(i)` -> (offset, size) in the parameter blob.
        pub fn param_info(&self, f: &Function, i: usize) -> anyhow::Result<(usize, usize)> {
            // SAFETY: `f` is a function handle this crate obtained from
            // `cuModuleGetFunction` and has not released; `off` and `size` are
            // live locals the driver writes one word each.
            unsafe {
                let mut off = 0usize;
                let mut size = 0usize;
                check(
                    "cuFuncGetParamInfo",
                    sys::cuFuncGetParamInfo(f.0, i, &mut off, &mut size),
                )?;
                Ok((off, size))
            }
        }

        /// The widths the driver reads for `f`'s parameters, in order.
        ///
        /// Cached by [`Function::key`]: a loaded module's parameter layout is
        /// immutable, and a graph builder asks for the same function at every
        /// node that calls it. A poisoned cache lock is recovered rather than
        /// panicking a rank; the widths are a pure function of the handle.
        pub fn parameter_widths(&self, f: &Function) -> anyhow::Result<Arc<[usize]>> {
            let key = f.key();
            {
                let cache = self
                    .param_widths
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some(widths) = cache.get(&key) {
                    return Ok(Arc::clone(widths));
                }
            }
            let count = self.param_count(f)?;
            let mut widths = Vec::with_capacity(count);
            for index in 0..count {
                widths.push(self.param_info(f, index)?.1);
            }
            let widths: Arc<[usize]> = widths.into();
            self.param_widths
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(key, Arc::clone(&widths));
            Ok(widths)
        }

        /// Refuse a node whose argument blobs cannot satisfy the parameters the
        /// driver will read from them.
        ///
        /// This is the invariant [`AlignedArgs`] and [`Cuda::graph_add_kernel`]
        /// rely on: `cuGraphAddKernelNode` copies each parameter of width
        /// `cuFuncGetParamInfo(i).1` from pointer `i`, without knowing how many
        /// bytes the caller supplied there. An argument shorter than its
        /// parameter is an out-of-bounds host read by the driver (and a
        /// truncated pointer into the kernel); a short pointer array is a read
        /// past the array. Both are package input, so they must be a typed
        /// refusal, never a launch.
        pub fn check_kernel_arguments(&self, f: &Function, args: &[Vec<u8>]) -> anyhow::Result<()> {
            let widths = self.parameter_widths(f)?;
            check_kernel_argument_widths(&widths, args).map_err(Into::into)
        }

        pub fn function(&self, module: &Module, name: &str) -> anyhow::Result<Function> {
            // `CString::new` refuses an interior NUL, so `c` is a valid
            // NUL-terminated name for the whole call.
            let c = std::ffi::CString::new(name)?;
            // SAFETY: `module.0` is a handle from `load_module` and `c` is a
            // live NUL-terminated string; `f` is a live output local. The driver
            // copies the name and retains no pointer.
            unsafe {
                let mut f: sys::CUfunction = std::ptr::null_mut();
                check(
                    "cuModuleGetFunction",
                    sys::cuModuleGetFunction(&mut f, module.0, c.as_ptr()),
                )?;
                Ok(Function(f))
            }
        }

        /// The device address and declared size of a module-scope global.
        pub fn module_global(&self, module: &Module, name: &str) -> anyhow::Result<(u64, usize)> {
            // `CString::new` refuses an interior NUL, so `c` is a valid name.
            let c = std::ffi::CString::new(name)?;
            // SAFETY: `module.0` is a loaded module handle, `c` is a live
            // NUL-terminated string, and both outputs are live locals the driver
            // writes. The driver retains neither pointer.
            unsafe {
                let mut address: sys::CUdeviceptr = 0;
                let mut bytes = 0usize;
                check(
                    "cuModuleGetGlobal_v2",
                    sys::cuModuleGetGlobal_v2(&mut address, &mut bytes, module.0, c.as_ptr()),
                )?;
                Ok((address as u64, bytes))
            }
        }
    }

    impl Drop for Cuda {
        fn drop(&mut self) {
            if self.owned {
                // SAFETY: `owned` is true only for a context returned by
                // `cuCtxCreate_v4` in `new_configured`; `self.ctx` is exactly
                // that handle and `Drop` runs once, so it is destroyed once.
                // A primary context (`owned = false`) is left to the driver.
                unsafe {
                    let _ = sys::cuCtxDestroy_v2(self.ctx);
                }
            }
        }
    }
    /// A page-locked host staging buffer.
    ///
    /// `cuMemcpyHtoDAsync` from pageable memory is staged by the driver, so it does
    /// not overlap with CPU work; from locked memory it does. A few of these, on
    /// separate streams, are what turn the weight upload from read-then-copy into
    /// read-while-copy.
    ///
    /// The buffer is owned and only meaningfully borrowed by [`UploadPipeline`],
    /// which is single-threaded: keep one pipeline on one thread.
    pub struct Pinned {
        /// The allocation `cuMemFreeHost` owns. `ptr` may be an aligned
        /// interior address.
        base: *mut std::ffi::c_void,
        ptr: *mut u8,
        len: usize,
        /// The device alias of `ptr`, when the allocation was created with
        /// `CU_MEMHOSTALLOC_DEVICEMAP`. `None` for an ordinary pinned buffer.
        device: Option<u64>,
    }

    // SAFETY: `Pinned` uniquely owns a CUDA host allocation. Moving it to
    // another thread only moves the two raw addresses and the length; the
    // allocation is process-wide, is freed exactly once by `Drop` on whichever
    // thread drops it, and no thread can reach the bytes except through this
    // owner or an explicit `&Pinned` borrow. `UploadPipeline`'s single-thread
    // rule is about ordering its streams, not about this pointer's validity.
    unsafe impl Send for Pinned {}

    /// `O_DIRECT` requires the buffer address to be block-aligned. CUDA does
    /// not document `cuMemHostAlloc`'s alignment, so ask for page-aligned
    /// staging explicitly; the extra page is freed with the allocation.
    const PINNED_ALIGN: usize = 4096;

    impl Pinned {
        fn allocate(len: usize, flags: u32) -> anyhow::Result<Self> {
            let mut base: *mut std::ffi::c_void = std::ptr::null_mut();
            let request = len
                .checked_add(PINNED_ALIGN - 1)
                .ok_or_else(|| anyhow::anyhow!("pinned allocation length overflows usize"))?;
            // SAFETY: `base` is a live local the driver writes one pointer
            // into; `request` is non-zero (it is at least `PINNED_ALIGN - 1`)
            // and the flags are drawn from `CU_MEMHOSTALLOC_*`. The driver
            // allocates and returns the base pointer.
            unsafe {
                check(
                    "cuMemHostAlloc",
                    sys::cuMemHostAlloc(&mut base, request, flags),
                )?;
            }
            anyhow::ensure!(!base.is_null(), "cuMemHostAlloc returned a null base");
            // Align up inside the request. `len` bytes then end at or before
            // `base + request`, which is the allocated extent.
            let ptr = ((base as usize + PINNED_ALIGN - 1) & !(PINNED_ALIGN - 1)) as *mut u8;
            Ok(Pinned {
                base,
                ptr,
                len,
                device: None,
            })
        }

        pub fn new(len: usize) -> anyhow::Result<Self> {
            const CU_MEMHOSTALLOC_PORTABLE: u32 = 1;
            Self::allocate(len, CU_MEMHOSTALLOC_PORTABLE)
        }

        /// `cuMemHostAlloc` with `PORTABLE | DEVICEMAP`: the staging flag is
        /// visible to the device at [`Pinned::device_ptr`].
        pub fn new_mapped(len: usize) -> anyhow::Result<Self> {
            const CU_MEMHOSTALLOC_PORTABLE: u32 = 1;
            const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 2;
            let mut pinned =
                Self::allocate(len, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)?;
            let mut alias: sys::CUdeviceptr = 0;
            // SAFETY: `pinned.base` is the non-null allocation just made with
            // `CU_MEMHOSTALLOC_DEVICEMAP`; `alias` is a live local the driver
            // writes one `CUdeviceptr` into. The query does not consume or
            // move the allocation.
            unsafe {
                check(
                    "cuMemHostGetDevicePointer",
                    sys::cuMemHostGetDevicePointer_v2(&mut alias, pinned.base, 0),
                )?;
            }
            // The driver resolves the allocation from its base; carry the
            // alignment offset onto the device alias so `device_ptr` matches
            // `as_ptr`'s interior address.
            pinned.device =
                Some(alias as u64 + (pinned.ptr as usize - pinned.base as usize) as u64);
            Ok(pinned)
        }

        /// The device alias of this mapped staging buffer.
        ///
        /// A fallible call, not an `expect`: `cuMemHostGetDevicePointer_v2`
        /// requires a live context and can fail after a device loss, and this
        /// runs inside a serving worker. `Err` is the typed result a request
        /// refuses with; a panic would abort all four ranks.
        pub fn device_ptr(&self) -> anyhow::Result<u64> {
            self.device.ok_or_else(|| {
                anyhow::anyhow!(
                    "pinned buffer was not allocated with CU_MEMHOSTALLOC_DEVICEMAP; it has no device alias"
                )
            })
        }

        pub fn as_ptr(&self) -> *const u8 {
            self.ptr
        }

        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.ptr
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: `ptr` starts inside the allocation of `request` bytes and
            // `len + PINNED_ALIGN - 1 == request`, so `ptr + len` is at most the
            // allocation end; the `&mut self` borrow proves no `&Pinned` alias
            // of the same bytes exists, and `len` does not change while it
            // lives.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }

        /// A read-only view of the locked bytes, for an asynchronous copy.
        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: as in `as_mut_slice`; `&self` means no mutable borrow of
            // the same bytes is live. The memory is initialized by the caller
            // before it is read (the staging pipeline only reads bytes it
            // filled) and CUDA wrote it, so every bit pattern is initialized.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for Pinned {
        fn drop(&mut self) {
            // SAFETY: `base` is exactly the pointer `cuMemHostAlloc` returned
            // for this value and `Drop` runs once, so it is freed once. The
            // driver owns the allocation until this call; no slice or device
            // copy created from it may outlive `self` (the type is `Send` but
            // not `Copy`, and every borrow is tied to `&self`).
            unsafe {
                let _ = sys::cuMemFreeHost(self.base);
            }
        }
    }

    /// One staging slot: a host buffer, the stream that copies out of it, and
    /// the event that says when the copy landed.
    struct Slot {
        stream: u64,
        buf: Pinned,
        event: u64,
    }

    /// N-slot upload: read the next payload piece while up to N-1 copies run.
    ///
    /// A slot is refilled only after its event (or, when every slot is busy, the
    /// oldest one's event) has completed, so reads never wait on every copy —
    /// only on the one whose buffer they are about to touch.
    pub struct UploadPipeline {
        slots: Vec<Slot>,
        pending: Vec<bool>,
        cursor: usize,
        chunk: usize,
    }

    impl UploadPipeline {
        pub fn new(cuda: &Cuda, chunk: usize) -> anyhow::Result<Self> {
            validate_upload_chunk(chunk)?;
            let n = upload_slot_count();
            let mut slots = Vec::with_capacity(n);
            for _ in 0..n {
                slots.push(Slot {
                    stream: cuda.stream_create()?,
                    buf: Pinned::new(chunk)?,
                    event: cuda.event_create()?,
                });
            }
            Ok(UploadPipeline {
                slots,
                pending: vec![false; n],
                cursor: 0,
                chunk,
            })
        }

        /// Read `len` payload bytes and start copying them to `dst`.
        ///
        /// Pieces are spread across slots; a slot is only waited on when it is
        /// about to be refilled, so reads overlap the copies that are still in
        /// flight on the other slots.
        pub fn submit(
            &mut self,
            cuda: &Cuda,
            pkg: &mut Package,
            payload: u64,
            dst: u64,
            len: usize,
        ) -> anyhow::Result<()> {
            let mut done = 0usize;
            while done < len {
                let slot = next_free_slot(&self.pending, self.cursor);
                if self.pending[slot] {
                    cuda.event_sync(self.slots[slot].event)?;
                    self.pending[slot] = false;
                }
                let n = (len - done).min(self.chunk);
                let stream = self.slots[slot].stream;
                {
                    let piece = &mut self.slots[slot].buf.as_mut_slice()[..n];
                    pkg.read_payload_direct_into(payload + done as u64, piece)?;
                    cuda.copy_htod_async(stream, dst + done as u64, piece)?;
                }
                cuda.event_record(self.slots[slot].event, stream)?;
                self.pending[slot] = true;
                self.cursor = (slot + 1) % self.slots.len();
                done += n;
            }
            Ok(())
        }

        /// Bytes one staging slot holds.
        pub fn chunk(&self) -> usize {
            self.chunk
        }

        /// Pick a slot, wait if it is still copying, and fill its buffer with
        /// `len` bytes.
        ///
        /// The slot is returned without an event or a pending mark: the caller
        /// queues as many copies as it likes with [`Self::copy_staged`] and then
        /// publishes them with [`Self::commit_staged`]. A `fill` failure leaves
        /// the slot reusable.
        pub fn stage(
            &mut self,
            cuda: &Cuda,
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
            if self.pending[slot] {
                cuda.event_sync(self.slots[slot].event)?;
                self.pending[slot] = false;
            }
            fill(&mut self.slots[slot].buf.as_mut_slice()[..len])?;
            Ok(slot)
        }

        /// Queue one H2D copy from an already-staged slot's subrange.
        ///
        /// Several copies may be queued from one slot; they land on the slot's
        /// stream in call order.
        pub fn copy_staged(
            &mut self,
            cuda: &Cuda,
            slot: usize,
            src_offset: usize,
            dst: u64,
            len: usize,
        ) -> anyhow::Result<()> {
            if slot >= self.slots.len() {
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
            let stream = self.slots[slot].stream;
            let src = &self.slots[slot].buf.as_mut_slice()[src_offset..end];
            cuda.copy_htod_async(stream, dst, src)
        }

        /// Record the slot's event and mark it pending.
        pub fn commit_staged(&mut self, cuda: &Cuda, slot: usize) -> anyhow::Result<()> {
            if slot >= self.slots.len() {
                anyhow::bail!("staging slot {slot} out of range");
            }
            cuda.event_record(self.slots[slot].event, self.slots[slot].stream)?;
            self.pending[slot] = true;
            self.cursor = (slot + 1) % self.slots.len();
            Ok(())
        }

        pub fn finish(&mut self, cuda: &Cuda) -> anyhow::Result<()> {
            for slot in 0..self.slots.len() {
                if self.pending[slot] {
                    cuda.event_sync(self.slots[slot].event)?;
                    self.pending[slot] = false;
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use super::*;

    /// Stub staging buffer: the non-CUDA build never uploads.
    ///
    /// The buffer is owned and only meaningfully borrowed by [`UploadPipeline`],
    /// which is single-threaded: keep one pipeline on one thread.
    pub struct Pinned {
        buf: Vec<u8>,
    }

    impl Pinned {
        pub fn new(len: usize) -> anyhow::Result<Self> {
            Ok(Pinned { buf: vec![0; len] })
        }

        /// No device mapping exists; the stub uses ordinary host memory.
        pub fn new_mapped(len: usize) -> anyhow::Result<Self> {
            Self::new(len)
        }

        /// No device alias exists; the host address is the best answer.
        pub fn device_ptr(&self) -> anyhow::Result<u64> {
            Ok(self.buf.as_ptr() as u64)
        }

        pub fn as_ptr(&self) -> *const u8 {
            self.buf.as_ptr()
        }

        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.buf.as_mut_ptr()
        }

        pub fn len(&self) -> usize {
            self.buf.len()
        }

        pub fn is_empty(&self) -> bool {
            self.buf.is_empty()
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.buf
        }

        /// A read-only view of the staging bytes.
        pub fn as_slice(&self) -> &[u8] {
            &self.buf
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
            peer_devices: Vec::new(),
            launch_gate: None,
            launch_rank: None,
            launch_generation: std::cell::Cell::new(0),
            launch_ordinal: std::cell::Cell::new(0),
            capture: None,
        }
    }

    /// Stub used when the crate is built without the `cuda` feature.
    #[derive(Debug, Clone, Copy)]
    pub struct Module(pub u64);
    #[derive(Debug, Clone, Copy)]
    pub struct Function(pub u64);

    impl Function {
        /// The stub handle, for the parameter-width cache key.
        pub fn key(&self) -> usize {
            self.0 as usize
        }
    }

    pub struct Cuda {
        pub device: i32,
        index: i32,
        peer_devices: Vec<i32>,
        launch_gate: Option<Arc<LaunchGate>>,
        launch_rank: Option<usize>,
        launch_generation: std::cell::Cell<u64>,
        launch_ordinal: std::cell::Cell<u64>,
        capture: Option<Arc<dyn crate::CaptureSink>>,
    }

    impl Cuda {
        pub fn new(_index: i32) -> anyhow::Result<Self> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn new_configured(_index: i32, _context: &CudaContext) -> anyhow::Result<Self> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn info(&self) -> anyhow::Result<DeviceInfo> {
            anyhow::bail!("no cuda")
        }
        pub fn granularity(&self) -> anyhow::Result<usize> {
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
        pub fn stream_wait_event(&self, _stream: u64, _event: u64) -> anyhow::Result<()> {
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

        pub fn memset_d8(&self, _dst: u64, _value: u8, _bytes: usize) -> anyhow::Result<()> {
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

        pub fn graph_add_dependency(
            &self,
            _g: u64,
            _f: u64,
            _t: u64,
            _tag: Option<[u8; 8]>,
        ) -> anyhow::Result<()> {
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
        pub fn stream_wait_value32(&self, _s: u64, _addr: u64, _value: u32) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn event_sync(&self, _event: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn event_query(&self, _event: u64) -> anyhow::Result<bool> {
            anyhow::bail!("no cuda")
        }
        // Profiler stubs.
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
    }
}

pub use imp::{Cuda, Function, Module, Pinned, UploadPipeline};

impl Cuda {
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
/// node that carries TMA descriptors. Each argument is copied into a block
/// rounded up to 64 bytes and the whole allocation is zeroed first, so bytes
/// beyond an argument's declared length are initialized zeros, not heap
/// contents.
///
/// The layout is fallible: a sum that overflows `usize` or a `Layout` the
/// allocator cannot represent is a typed refusal, never a wrapped size that
/// would under-allocate the copies below.
pub struct AlignedArgs {
    ptr: NonNull<u8>,
    layout: std::alloc::Layout,
    /// `(offset, declared length)` per argument. Offsets are 64-byte aligned
    /// and `offset + round_up_64(len)` is at most `layout.size()` for every
    /// entry; `new` establishes that and the field is private so no caller can
    /// invalidate the pointer arithmetic in `pointers`.
    offsets: Vec<(usize, usize)>,
}

impl AlignedArgs {
    pub fn new(args: &[Vec<u8>]) -> Result<Self, ArgumentRefusal> {
        let mut offsets = Vec::with_capacity(args.len());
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
        let layout = std::alloc::Layout::from_size_align(total.max(64), 64)
            .map_err(|_| ArgumentRefusal::LayoutOverflow)?;
        // SAFETY: the layout has a non-zero size and a power-of-two alignment
        // (64), both are required by `alloc`; the result is checked for null
        // before a `NonNull` is formed.
        let ptr = unsafe { std::alloc::alloc(layout) };
        let ptr = NonNull::new(ptr).ok_or(ArgumentRefusal::AllocationFailed(layout.size()))?;
        // SAFETY: `ptr` addresses a fresh allocation of exactly `layout.size()`
        // bytes. `write_bytes` initializes all of it. For each argument the
        // recorded offset is the start of its own 64-byte-rounded block and the
        // block ends at or before `total == layout.size()`, so both the copy's
        // source (`a.as_ptr()`, valid for `a.len()`) and destination are in
        // bounds; the regions are disjoint because each offset is the end of
        // the previous block.
        unsafe {
            std::ptr::write_bytes(ptr.as_ptr(), 0, layout.size());
            for (i, a) in args.iter().enumerate() {
                std::ptr::copy_nonoverlapping(a.as_ptr(), ptr.as_ptr().add(offsets[i].0), a.len());
            }
        }
        Ok(AlignedArgs {
            ptr,
            layout,
            offsets,
        })
    }

    /// The declared byte length of every argument, in order. `graph_add_kernel`
    /// checks these against the driver's parameter widths.
    #[cfg(feature = "cuda")]
    fn lengths(&self) -> impl Iterator<Item = usize> + '_ {
        self.offsets.iter().map(|(_, len)| *len)
    }

    pub fn pointers(&self) -> Vec<*mut std::ffi::c_void> {
        self.offsets
            .iter()
            // SAFETY: `new` recorded every offset inside `layout.size()`, and
            // the allocation lives until `Drop`; `add` therefore stays within
            // the allocation or one byte past it only when `total` is zero,
            // which cannot happen because the layout is at least 64 bytes.
            .map(|(off, _)| unsafe { self.ptr.as_ptr().add(*off) as *mut std::ffi::c_void })
            .collect()
    }
}

impl Drop for AlignedArgs {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated by `AlignedArgs::new` with exactly this
        // layout, has not been freed, and `Drop` runs once; `dealloc` requires
        // the same layout that was passed to `alloc`, which is stored here.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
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

/// Upload a stored read plan through the staging pipeline.
///
/// Each run is read once, chunk by chunk, straight into a pinned slot; the
/// pieces that fall inside the current chunk are copied from that one staged
/// read. Reads therefore overlap the copies queued on the other slots, which
/// is the whole point of the pipeline: the run is read once even when its
/// pieces share bytes.
///
/// The piece scan is linear per chunk — O(pieces) per chunk, and pieces are
/// sorted by `run_offset` — which is fine because a chunk is far larger than
/// the per-piece header it skips over.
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
    for run in &plan.runs {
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
            for piece in &run.pieces {
                let start = piece.run_offset.max(chunk_start);
                let end = piece.run_offset.saturating_add(piece.bytes).min(chunk_end);
                if end <= start {
                    continue;
                }
                let src = (start - chunk_start) as usize;
                let dst = piece.destination + (start - piece.run_offset);
                up.copy_staged(cuda, slot, src, dst, (end - start) as usize)?;
                copied += end - start;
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
mod tests {
    use super::*;
    use ember_core::manifest::CudaLimit;

    /// A captured edge annotation must reach the driver unchanged only when the
    /// switch is on; the shipped default stays the zero `CUgraphEdgeData`.
    #[test]
    fn a_captured_edge_tag_is_forwarded_only_with_the_switch_on() {
        let tag = [1, 0, 1, 0, 0, 0, 0, 0];
        assert_eq!(typed_edge_tag(Some(tag), false), [0; 8]);
        assert_eq!(typed_edge_tag(Some(tag), true), tag);
        // An edge Ember synthesizes has no signed annotation; it stays plain.
        assert_eq!(typed_edge_tag(None, true), [0; 8]);
        assert!(!typed_edges_from(None));
        assert!(!typed_edges_from(Some("")));
        assert!(!typed_edges_from(Some("0")));
        assert!(typed_edges_from(Some("1")));
    }

    /// Malformed package contexts must fail in Rust before the driver is
    /// touched: on a CPU-only gate `cuInit` is the next call, so a test that
    /// reaches it would fail for the wrong reason.
    #[test]
    fn malformed_contexts_are_refused_before_any_device_work() {
        for context in [
            CudaContext {
                cache: 4,
                ..Default::default()
            },
            CudaContext {
                limits: vec![CudaLimit { id: 7, value: 1 }],
                ..Default::default()
            },
        ] {
            let error = Cuda::new_configured(0, &context)
                .err()
                .expect("an unsupported context must be refused");
            assert!(
                error
                    .to_string()
                    .contains("unsupported CUDA context configuration"),
                "{error:#}"
            );
        }
    }
}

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

impl BatchFingerprint {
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

    /// Fingerprint a wave whose admission was refused. It never compares equal
    /// to `new(lanes,..)`: a refused rank votes a distinct shape so the gate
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

/// FNV-1a over the physical lane slots, sorted so the set comparison does not
/// depend on the order the caller collected the lanes in.
fn fnv1a_slots(slots: &[i64]) -> u64 {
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

/// FNV-1a over the group lengths, fixed for this crate so a digest is stable
/// across processes and Rust versions.
fn fnv1a_groups(groups: &[usize]) -> u64 {
    let mut hash = FNV1A_OFFSET;
    for group in groups {
        for byte in group.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
    }
    hash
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

/// What one gated launch is: the wave (or single-request) generation, the
/// graph, and this rank's lifetime ordinal of gate entries.
///
/// The gate used to compare only [`BatchFingerprint`], which names the lane
/// count and the decode groups. Two ranks that arrived with *different work*
/// under the same lane count therefore released each other: a rank that made
/// one extra maintenance launch (a session-cache snapshot) paired it with a
/// peer's decode launch, the peers then blocked in a collective for a rank
/// that had already moved on, and the lone rank parked at the next barrier
/// until the deadline. The identity is compared on entry, so the barrier where
/// the two ranks disagree fails typed and at once and names both launches.
///
/// `ordinal` is a lifetime counter of every entry, votes included: a rank that
/// skips or adds one entry shifts every later ordinal, so the first barrier the
/// divergent ranks share is the one that refuses them. The ordinal is
/// deliberately not per-wave; a divergence in one wave must not cancel out in
/// the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchIdentity {
    generation: u64,
    ordinal: u64,
    graph: GraphLabel,
}

/// The longest graph name the identity keeps for the error message. Equality
/// uses the digest, so a longer name still compares exactly; only the printed
/// copy is truncated.
const GRAPH_DISPLAY_BYTES: usize = 32;

/// A graph name reduced to a digest for equality and a bounded copy for the
/// message, so building an identity allocates nothing on the launch path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraphLabel {
    digest: u64,
    bytes: [u8; GRAPH_DISPLAY_BYTES],
    len: u8,
}

impl LaunchIdentity {
    /// The launch `graph` of wave/request `generation` at this rank's `ordinal`
    /// gate entry.
    pub fn new(generation: u64, ordinal: u64, graph: &str) -> Self {
        Self {
            generation,
            ordinal,
            graph: GraphLabel::new(graph),
        }
    }

    /// The wave or single-request generation this launch belongs to.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// This rank's lifetime count of gate entries, votes included.
    pub fn ordinal(&self) -> u64 {
        self.ordinal
    }

    /// The graph name this entry names, truncated for display.
    fn graph(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(&self.graph.bytes[..self.graph.len as usize])
    }
}

impl GraphLabel {
    fn new(graph: &str) -> Self {
        let bytes = graph.as_bytes();
        let len = bytes.len().min(GRAPH_DISPLAY_BYTES);
        let mut copy = [0u8; GRAPH_DISPLAY_BYTES];
        copy[..len].copy_from_slice(&bytes[..len]);
        Self {
            digest: fnv1a_name(bytes),
            bytes: copy,
            len: len as u8,
        }
    }
}

/// FNV-1a over a graph name, the same fixed function the group digest uses.
fn fnv1a_name(name: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET;
    for byte in name {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

impl std::fmt::Display for LaunchIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "wave {} entry {} '{}'",
            self.generation,
            self.ordinal,
            self.graph()
        )
    }
}

/// A typed launch-gate failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchGateError {
    /// The gate was failed explicitly; every current and future wait returns
    /// this reason.
    Aborted(String),
    /// A wait exceeded its deadline and poisoned the gate. `states` is what
    /// each rank of the world last entered, so the one occurrence is
    /// self-explaining: it names the launch the waiting rank sits at and the
    /// launch every silent rank was last seen at.
    TimedOut {
        waiting: usize,
        degree: usize,
        timeout: Duration,
        /// The rank whose wait expired.
        rank: usize,
        /// The launch that rank is waiting at.
        at: LaunchIdentity,
        /// Every rank's last entered launch, indexed by rank.
        states: Vec<(usize, Option<LaunchIdentity>)>,
    },
    /// Two ranks arrived for the same generation with different batch shapes.
    /// The gate is poisoned with this error and every waiter returns it.
    ShapeMismatch {
        expected: BatchFingerprint,
        actual: BatchFingerprint,
        generation: u64,
    },
    /// A rank arrived at a barrier holding a different launch than the rank
    /// already waiting there: a different wave/request generation, a different
    /// graph, or a different ordinal (one rank skipped or added an entry).
    /// The gate is poisoned with this error and every waiter returns it.
    IdentityMismatch {
        /// The rank that arrived with `actual`.
        rank: usize,
        /// The launch the barrier already holds.
        expected: LaunchIdentity,
        /// The launch `rank` arrived with.
        actual: LaunchIdentity,
    },
}

impl std::fmt::Display for LaunchGateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Aborted(reason) => write!(f, "launch gate aborted: {reason}"),
            Self::TimedOut {
                waiting,
                degree,
                timeout,
                rank,
                at,
                states,
            } => {
                write!(
                    f,
                    "launch gate timed out after {timeout:?}: only {waiting} of {degree} ranks \
                     reached the launch barrier; rank {rank} waiting at {at}; rank states:"
                )?;
                for (other, state) in states {
                    match state {
                        Some(identity) => write!(f, " rank {other} at {identity}")?,
                        None => write!(f, " rank {other} has not entered the gate")?,
                    }
                    if *other == *rank {
                        write!(f, " (waiting)")?;
                    }
                    if *other + 1 < states.len() {
                        write!(f, ";")?;
                    }
                }
                Ok(())
            }
            Self::ShapeMismatch {
                expected,
                actual,
                generation,
            } => write!(
                f,
                "launch gate shape mismatch in generation {generation}: expected {expected}, \
                 actual {actual}"
            ),
            Self::IdentityMismatch {
                rank,
                expected,
                actual,
            } => write!(
                f,
                "launch gate identity mismatch: rank {rank} arrived at {actual} while the \
                 barrier already holds {expected}"
            ),
        }
    }
}

impl std::error::Error for LaunchGateError {}

/// A bounded, reusable lockstep gate for graph launches.
///
/// Every rank in a same-process world waits here immediately before
/// `cuGraphLaunch`. The gate releases when all `degree` ranks have arrived, so a
/// rank cannot launch its graph while a peer is still staging an earlier one.
/// It is reusable: one wait per launch generation, in order.
///
/// Every entry carries a [`LaunchIdentity`] (wave/request generation, graph,
/// lifetime ordinal) and a [`BatchFingerprint`] (lane count, decode groups).
/// The first arrival records both; a later arrival with a different *identity*
/// poisons the gate with a typed `IdentityMismatch`, and one with the same
/// identity but a different *shape* poisons it with `ShapeMismatch`. Either way
/// the already-waiting ranks wake at once and the error names both arrivals,
/// instead of pairing unlike launches and parking the world until the deadline.
///
/// `abort` wakes every waiter with an error, so a rank that fails while its
/// peers wait produces a typed refusal on every rank instead of a hang. A wait
/// also has a deadline; exceeding it is an error, never a silent release. The
/// deadline is a boot setting ([`LaunchGate::new`]) so a serving boot can use
/// tens of seconds instead of the old hard-coded 600.
///
/// A timeout **poisons** the gate: the waiting count is decremented and the gate
/// records the timeout as its abort cause, so every later wait returns an error
/// and a partially filled barrier can never be completed by a later rank.
/// Without that, one timed-out waiter followed by a single arriving rank would
/// satisfy `waiting >= degree` and release a world that never met. The timeout
/// error also carries every rank's last entered launch, so one occurrence names
/// where each rank was instead of only how many arrived.
pub struct LaunchGate {
    degree: usize,
    /// The deadline a plain [`LaunchGate::wait`] uses.
    timeout: Duration,
    state: Mutex<GateState>,
    cv: Condvar,
}

/// What the first arrival of the current generation recorded.
#[derive(Clone, Copy)]
struct Arrival {
    identity: LaunchIdentity,
    shape: BatchFingerprint,
}

struct GateState {
    generation: u64,
    waiting: usize,
    aborted: Option<LaunchGateError>,
    arrival: Option<Arrival>,
    /// Each rank's last entered launch. Kept across generations so a timeout
    /// can name where every rank of the world is, not only how many arrived.
    at: Vec<Option<LaunchIdentity>>,
}

impl LaunchGate {
    /// A gate for `degree` ranks whose plain waits expire after `timeout`.
    pub fn new(degree: usize, timeout: Duration) -> Arc<Self> {
        Arc::new(Self {
            degree,
            timeout,
            state: Mutex::new(GateState {
                generation: 0,
                waiting: 0,
                aborted: None,
                arrival: None,
                at: vec![None; degree],
            }),
            cv: Condvar::new(),
        })
    }

    /// The deadline a plain [`wait`](Self::wait) uses.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Wait for every rank at this launch with the gate's configured deadline.
    pub fn wait(
        &self,
        rank: usize,
        identity: LaunchIdentity,
        shape: BatchFingerprint,
    ) -> anyhow::Result<()> {
        self.wait_within(rank, identity, shape, self.timeout)
    }

    /// Wait for every rank at this launch, expiring after `timeout`.
    ///
    /// The first arrival records `identity` and `shape` for the generation. A
    /// later arrival with a different identity poisons the gate with
    /// `IdentityMismatch`; one with the same identity and a different shape
    /// poisons it with `ShapeMismatch`. Both return immediately: the
    /// already-waiting ranks wake and return the same typed error instead of
    /// waiting out the deadline.
    pub fn wait_within(
        &self,
        rank: usize,
        identity: LaunchIdentity,
        shape: BatchFingerprint,
        timeout: Duration,
    ) -> anyhow::Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
        if rank >= self.degree {
            anyhow::bail!(
                "rank {rank} entered the launch gate of a {} rank world",
                self.degree
            );
        }
        if let Some(error) = &state.aborted {
            return Err(error.clone().into());
        }
        state.at[rank] = Some(identity);
        match state.arrival {
            Some(arrival) if arrival.identity != identity => {
                return Err(self
                    .poison_identity(&mut state, rank, arrival.identity, identity)
                    .into());
            }
            Some(arrival) if arrival.shape != shape => {
                return Err(self.poison_shape(&mut state, arrival.shape, shape).into());
            }
            Some(_) => {}
            None => {
                state.arrival = Some(Arrival { identity, shape });
            }
        }
        let generation = state.generation;
        state.waiting += 1;
        if state.waiting >= self.degree {
            state.waiting = 0;
            state.generation += 1;
            state.arrival = None;
            self.cv.notify_all();
            return Ok(());
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Some(error) = state.aborted.clone() {
                leave_waiting(&mut state);
                return Err(error.into());
            }
            if state.generation != generation {
                return Ok(());
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return Err(self
                    .poison_timeout(&mut state, rank, identity, timeout)
                    .into());
            }
            let (next, timed) = self
                .cv
                .wait_timeout(state, deadline - now)
                .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
            state = next;
            if timed.timed_out() && state.generation == generation {
                return Err(self
                    .poison_timeout(&mut state, rank, identity, timeout)
                    .into());
            }
        }
    }

    /// Record a timeout as the gate's abort cause and return the matching
    /// error. Called with the state lock held: the waiter that timed out leaves
    /// the barrier and every later (and current) waiter fails, so the missing
    /// arrivals can never be replaced by a lone rank.
    fn poison_timeout(
        &self,
        state: &mut GateState,
        rank: usize,
        identity: LaunchIdentity,
        timeout: Duration,
    ) -> LaunchGateError {
        let error = LaunchGateError::TimedOut {
            waiting: state.waiting,
            degree: self.degree,
            timeout,
            rank,
            at: identity,
            states: state.at.iter().copied().enumerate().collect(),
        };
        leave_waiting(state);
        if state.aborted.is_none() {
            state.aborted = Some(error.clone());
        }
        self.cv.notify_all();
        // The per-rank state is the payload of a gate timeout: the ranks that
        // never arrived are blocked somewhere else (a collective whose peer
        // launch this rank skipped), and their last entered launch is the only
        // witness left. Emit it once, at the instant it fires, through the
        // process-wide serving log.
        ember_core::log::line(
            ember_core::log::Stream::Err,
            format_args!("[  warn  ] Launch gate.  {error}"),
        );
        error
    }

    /// Record a shape disagreement as the gate's abort cause and return the
    /// matching error. Called with the state lock held: the mismatching arrival
    /// never enters the barrier, and every already-waiting rank wakes with the
    /// same typed error.
    fn poison_shape(
        &self,
        state: &mut GateState,
        expected: BatchFingerprint,
        actual: BatchFingerprint,
    ) -> LaunchGateError {
        let error = LaunchGateError::ShapeMismatch {
            expected,
            actual,
            generation: state.generation,
        };
        if state.aborted.is_none() {
            state.aborted = Some(error.clone());
        }
        self.cv.notify_all();
        error
    }

    /// Record a launch-identity disagreement as the gate's abort cause and
    /// return the matching error. Called with the state lock held: the
    /// mismatching arrival never enters the barrier and every already-waiting
    /// rank wakes with the same typed error.
    fn poison_identity(
        &self,
        state: &mut GateState,
        rank: usize,
        expected: LaunchIdentity,
        actual: LaunchIdentity,
    ) -> LaunchGateError {
        let error = LaunchGateError::IdentityMismatch {
            rank,
            expected,
            actual,
        };
        if state.aborted.is_none() {
            state.aborted = Some(error.clone());
        }
        self.cv.notify_all();
        error
    }

    /// Fail every current and future wait.
    pub fn abort(&self, reason: impl Into<String>) {
        if let Ok(mut state) = self.state.lock() {
            state
                .aborted
                .get_or_insert_with(|| LaunchGateError::Aborted(reason.into()));
            self.cv.notify_all();
        }
    }

    pub fn is_aborted(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.aborted.is_some())
            .unwrap_or(true)
    }
}

/// Take one waiter out of the barrier. Every return path that incremented
/// `state.waiting` without releasing the generation must call this, so a
/// timeout or an abort never leaves a phantom arrival behind.
fn leave_waiting(state: &mut GateState) {
    state.waiting = state.waiting.saturating_sub(1);
}

#[cfg(test)]
mod launch_flags_tests {
    use super::{launch_flags_from, LaunchFlags};

    #[test]
    fn unset_and_current_keep_the_shipped_launch_behaviour() {
        for raw in [
            None,
            Some(""),
            Some("current"),
            Some(" CURRENT "),
            Some("on"),
        ] {
            let policy = launch_flags_from(raw).expect("a known spelling resolves");
            assert_eq!(policy, LaunchFlags::Current, "{raw:?}");
            assert!(policy.attributes_applied());
            assert_eq!(policy.graph_instantiate_flags(), 0x1);
            assert_eq!(policy.stream_create_flags(), 0x1);
            assert!(policy.receipt().contains("current"), "{policy:?}");
        }
    }

    #[test]
    fn legacy_restores_the_pre_probe_behaviour() {
        for raw in [
            Some("legacy"),
            Some("Legacy"),
            Some("previous"),
            Some("off"),
        ] {
            let policy = launch_flags_from(raw).expect("a known spelling resolves");
            assert_eq!(policy, LaunchFlags::Legacy, "{raw:?}");
            assert!(!policy.attributes_applied());
            assert_eq!(policy.graph_instantiate_flags(), 0);
            assert_eq!(policy.stream_create_flags(), 0);
            assert!(policy.receipt().contains("legacy"), "{policy:?}");
        }
    }

    #[test]
    fn an_unknown_spelling_is_refused_instead_of_silently_defaulting() {
        let error =
            launch_flags_from(Some("probe")).expect_err("an unknown spelling must be refused");
        assert!(
            error.to_string().contains("EMBER_LAUNCH_FLAGS"),
            "{error:#}"
        );
    }
}

#[cfg(test)]
mod profiler_safe_tests {
    use super::{
        profiler_safe_flush_from, serial_graph_build_guard_with, PROFILER_SAFE_DEFAULT_FLUSH,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::sync::Arc;
    use std::time::Duration;

    /// One switch carries the bound: unset/empty/`0` is off; `1` (the
    /// historical on spelling) and any other non-zero word keep the default;
    /// an integer of 2 or more is that many seconds. The graph gate is on
    /// exactly when a bound is returned.
    #[test]
    fn the_switch_value_is_the_flush_bound() {
        for raw in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(profiler_safe_flush_from(raw), None, "{raw:?}");
        }
        for raw in [Some("1"), Some("on"), Some("1 "), Some("not-a-number")] {
            assert_eq!(
                profiler_safe_flush_from(raw),
                Some(PROFILER_SAFE_DEFAULT_FLUSH),
                "{raw:?} is on with the default bound"
            );
        }
        for (raw, seconds) in [("2", 2), ("30", 30), (" 45 ", 45), ("60", 60)] {
            assert_eq!(
                profiler_safe_flush_from(Some(raw)),
                Some(Duration::from_secs(seconds)),
                "{raw:?} is on with its own bound"
            );
        }
    }

    /// The shipped position: unset, empty and `0` take the no-lock path, and
    /// the switch's own words take the process-wide lock.
    #[test]
    fn unset_and_zero_leave_the_graph_build_lock_off() {
        for raw in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(
                serial_graph_build_guard_with(profiler_safe_flush_from(raw).is_some()).is_none(),
                "{raw:?} must not take the graph-build lock"
            );
        }
        for raw in [Some("1"), Some("on"), Some("1 ")] {
            assert!(
                serial_graph_build_guard_with(profiler_safe_flush_from(raw).is_some()).is_some(),
                "{raw:?} must take the graph-build lock"
            );
        }
    }

    /// The default path must not touch the process-wide lock: the off path
    /// returns while another thread holds the lock this switch shares with the
    /// world.
    #[test]
    fn the_off_path_does_not_wait_for_a_held_lock() {
        let (held_tx, held_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let guard = serial_graph_build_guard_with(true).expect("the world lock");
            held_tx.send(()).expect("signal the held lock");
            release_rx.recv().expect("wait for the release");
            drop(guard);
        });
        held_rx.recv().expect("the holder acquired the lock");

        let (done_tx, done_rx) = mpsc::channel();
        let off = std::thread::spawn(move || {
            assert!(serial_graph_build_guard_with(false).is_none());
            done_tx.send(()).expect("signal the off path");
        });
        done_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("the off path took no lock while another thread held it");

        release_tx.send(()).expect("release the holder");
        holder.join().expect("the holder thread");
        off.join().expect("the off path thread");
    }

    /// The on path admits one builder at a time: the second thread cannot
    /// enter while the first holds the guard, and enters once it drops.
    #[test]
    fn the_on_guard_admits_one_builder_at_a_time() {
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (first_entered_tx, first_entered_rx) = mpsc::channel();
        let first = std::thread::spawn(move || {
            let guard = serial_graph_build_guard_with(true).expect("the first build");
            first_entered_tx.send(()).expect("signal the first builder");
            release_rx.recv().expect("wait for the release");
            drop(guard);
        });
        first_entered_rx.recv().expect("the first builder entered");

        let (attempting_tx, attempting_rx) = mpsc::channel();
        let (second_entered_tx, second_entered_rx) = mpsc::channel();
        let second = std::thread::spawn(move || {
            attempting_tx.send(()).expect("signal the attempt");
            let guard = serial_graph_build_guard_with(true).expect("the second build");
            second_entered_tx.send(()).expect("signal the entry");
            drop(guard);
        });
        attempting_rx
            .recv()
            .expect("the second builder is attempting the lock");
        // The second thread is parked on the lock once it has signalled the
        // attempt. Prove it has not entered: a no-op guard would have
        // signalled in this window.
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            second_entered_rx.try_recv().is_err(),
            "a second builder entered while the first held the lock"
        );

        release_tx.send(()).expect("release the first builder");
        second_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the second builder entered after the release");
        first.join().expect("the first thread");
        second.join().expect("the second thread");
    }

    /// A panic does not turn the switch into a deadlock: the next builder
    /// recovers the poisoned mutex and takes the lock.
    #[test]
    fn a_panicking_builder_does_not_deadlock_the_next_one() {
        let panicker = std::thread::spawn(|| {
            let _guard = serial_graph_build_guard_with(true).expect("the build lock");
            panic!("builder panics while holding the graph-build lock");
        });
        assert!(panicker.join().is_err(), "the builder thread panicked");

        let entered = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&entered);
        let next = std::thread::spawn(move || {
            let guard = serial_graph_build_guard_with(true).expect("the recovered lock");
            signal.store(true, Ordering::SeqCst);
            drop(guard);
        });
        next.join().expect("the next builder takes the lock");
        assert!(entered.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod launch_gate_tests {
    use super::{BatchFingerprint, LaunchGate, LaunchGateError, LaunchIdentity};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// One rank's gate entry. `ordinal` is that rank's lifetime count of
    /// entries, so two ranks that made the same entries carry the same
    /// identity.
    fn id(ordinal: u64, graph: &str) -> LaunchIdentity {
        LaunchIdentity::new(0, ordinal, graph)
    }

    const GENEROUS: Duration = Duration::from_secs(5);

    fn typed(error: anyhow::Error) -> LaunchGateError {
        error
            .downcast::<LaunchGateError>()
            .expect("a gate failure is a typed gate error")
    }

    #[test]
    fn a_generation_releases_only_when_every_rank_arrives() {
        let gate = LaunchGate::new(2, GENEROUS);
        let arrived = Arc::new(AtomicUsize::new(0));
        let first = {
            let gate = Arc::clone(&gate);
            let arrived = Arc::clone(&arrived);
            std::thread::spawn(move || {
                gate.wait(1, id(1, "decode1"), BatchFingerprint::unshaped())
                    .unwrap();
                arrived.fetch_add(1, Ordering::SeqCst);
            })
        };
        // One rank alone must not pass the gate; the second arrival releases both.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(arrived.load(Ordering::SeqCst), 0);
        gate.wait(0, id(1, "decode1"), BatchFingerprint::unshaped())
            .unwrap();
        first.join().unwrap();
        assert_eq!(arrived.load(Ordering::SeqCst), 1);
        // The gate is reusable for the next launch generation: a second pair
        // arrives and both sides return. The ordinal keeps counting.
        let second = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.wait(1, id(2, "decode1"), BatchFingerprint::unshaped())
                    .unwrap()
            })
        };
        gate.wait(0, id(2, "decode1"), BatchFingerprint::unshaped())
            .unwrap();
        second.join().unwrap();
    }

    #[test]
    fn an_abort_wakes_a_waiting_rank_with_an_error() {
        let gate = LaunchGate::new(2, GENEROUS);
        let waiting = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.wait(1, id(1, "decode1"), BatchFingerprint::unshaped())
                    .unwrap_err()
                    .to_string()
            })
        };
        std::thread::sleep(Duration::from_millis(50));
        gate.abort("rank 1 failed its launch");
        let error = waiting.join().unwrap();
        assert!(error.contains("rank 1 failed"), "{error}");
        assert!(gate.is_aborted());
    }

    #[test]
    fn a_wait_that_never_fills_times_out_instead_of_hanging() {
        let gate = LaunchGate::new(2, GENEROUS);
        let error = gate
            .wait_within(
                0,
                id(1, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(10),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("timed out"), "{error}");
        // The timeout is not a silent release: it poisons the gate.
        assert!(gate.is_aborted(), "a timed-out barrier must stay closed");
    }

    /// A timed-out waiter used to stay counted, so one
    /// later arrival completed a barrier whose peers never came. The gate must
    /// refuse both the timeout and every later wait.
    #[test]
    fn one_timed_out_waiter_cannot_release_a_later_single_wait() {
        let gate = LaunchGate::new(2, GENEROUS);
        let error = gate
            .wait_within(
                0,
                id(1, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(10),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("timed out"), "{error}");
        // Under the leak this second wait saw `waiting == 2`, advanced the
        // generation and returned Ok with no peer at the barrier.
        let later = gate
            .wait_within(
                0,
                id(2, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(50),
            )
            .expect_err("a lone rank must not complete a timed-out barrier");
        assert!(
            later.to_string().contains("timed out"),
            "the poisoning must be named: {later}"
        );
        assert!(gate.is_aborted());
    }

    /// The degree-4 form of the same leak: three timed-out waiters used to leave
    /// `waiting == 3`, so one late rank released itself and enqueued a graph
    /// against a world that never reached the barrier. A single timed-out
    /// waiter must also close the gate for every later wait.
    #[test]
    fn a_partially_filled_four_rank_barrier_cannot_be_completed_by_a_late_rank() {
        let gate = LaunchGate::new(4, GENEROUS);
        for ordinal in 1..=3 {
            let error = gate
                .wait_within(
                    0,
                    id(ordinal, "decode1"),
                    BatchFingerprint::unshaped(),
                    Duration::from_millis(10),
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains("timed out"), "{error}");
        }
        let later = gate
            .wait_within(
                0,
                id(4, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(50),
            )
            .expect_err("a late rank must not complete three timed-out waits");
        assert!(
            later.to_string().contains("timed out"),
            "the poisoning must be named: {later}"
        );
        assert!(gate.is_aborted());

        // And the plain single-waiter case at degree 4: one timeout is enough
        // to refuse the next wait instead of letting it sit for 600 s.
        let gate = LaunchGate::new(4, GENEROUS);
        gate.wait_within(
            0,
            id(1, "decode1"),
            BatchFingerprint::unshaped(),
            Duration::from_millis(10),
        )
        .unwrap_err();
        gate.wait_within(
            0,
            id(2, "decode1"),
            BatchFingerprint::unshaped(),
            Duration::from_millis(10),
        )
        .expect_err("a single timeout already poisoned the gate");
    }

    /// A 32-lane plan and a 31-lane plan must not release the same launch
    /// generation. The first arrival parks; the second poisons with a typed
    /// `ShapeMismatch`, and neither rank waits out the deadline.
    #[test]
    fn a_32_lane_shape_and_a_31_lane_shape_fail_typed_and_fast() {
        let gate = LaunchGate::new(2, GENEROUS);
        let waiting = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.wait(0, id(1, "decode32"), BatchFingerprint::new(32, &[32]))
                    .unwrap_err()
            })
        };
        // Let the first rank record the generation's shape and park.
        std::thread::sleep(Duration::from_millis(50));
        let started = std::time::Instant::now();
        let error = gate
            .wait_within(
                1,
                id(1, "decode32"),
                BatchFingerprint::new(31, &[16, 8, 4, 2, 1]),
                Duration::from_secs(600),
            )
            .expect_err("a different batch shape must not release the gate");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "shape mismatch must fail immediately, not wait for the deadline: {elapsed:?}"
        );
        let mismatch = typed(error);
        assert!(
            matches!(mismatch, LaunchGateError::ShapeMismatch { .. }),
            "{mismatch:?}"
        );

        let waiting = typed(waiting.join().unwrap());
        assert!(
            matches!(waiting, LaunchGateError::ShapeMismatch { .. }),
            "{waiting:?}"
        );
        assert_eq!(mismatch, waiting, "both ranks must report the same error");
        assert!(gate.is_aborted());
    }

    /// The interleaving behind the two wedged boots: after
    /// `--session-cache on` the maintenance snapshot is a per-lane, per-step
    /// gated launch whose admission depends on rank-local state. One rank
    /// launches it, its peers do not, so its next entry is one ordinal ahead.
    /// The old arrival counter released the four ranks anyway (pairing rank 3's
    /// `snapshot1` with its peers' `decode1`) and then parked the world; the
    /// identity check refuses the barrier at once and names both launches.
    #[test]
    fn a_skipped_maintenance_launch_fails_typed_at_the_next_barrier() {
        let gate = LaunchGate::new(4, GENEROUS);
        let one_lane = BatchFingerprint::new(1, &[1]);
        let peers: Vec<_> = (0..3)
            .map(|rank| {
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || gate.wait(rank, id(42, "decode1"), one_lane))
            })
            .collect();
        // Let every peer park at the barrier first, as in the boot.
        std::thread::sleep(Duration::from_millis(50));
        let started = std::time::Instant::now();
        let error = gate
            .wait_within(3, id(43, "snapshot1"), one_lane, Duration::from_secs(600))
            .expect_err("two different launches must not release one barrier");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "an identity mismatch must fail immediately: {elapsed:?}"
        );
        let mismatch = typed(error);
        let LaunchGateError::IdentityMismatch {
            rank,
            expected,
            actual,
        } = &mismatch
        else {
            panic!("expected an identity mismatch, got {mismatch:?}");
        };
        assert_eq!(*rank, 3);
        assert_eq!(expected.graph(), "decode1");
        assert_eq!(actual.graph(), "snapshot1");
        let text = mismatch.to_string();
        assert!(text.contains("'decode1'"), "{text}");
        assert!(text.contains("'snapshot1'"), "{text}");
        assert!(text.contains("rank 3"), "{text}");
        // Every already-waiting rank wakes with the same typed error, so the
        // three peers answer their failed wave at once instead of timing out.
        for peer in peers {
            assert_eq!(typed(peer.join().unwrap().unwrap_err()), mismatch);
        }
        assert!(gate.is_aborted());
    }

    /// A timeout prints where each rank is: the waiting rank's launch and every
    /// silent rank's last entered launch. That is the only witness left when
    /// the missing ranks are blocked in a collective rather than in the gate.
    #[test]
    fn a_timeout_names_where_every_rank_is() {
        let gate = LaunchGate::new(4, Duration::from_secs(5));
        let one_lane = BatchFingerprint::new(1, &[1]);
        let peers: Vec<_> = (1..4)
            .map(|rank| {
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || gate.wait(rank, id(40, "decode1"), one_lane))
            })
            .collect();
        gate.wait(0, id(40, "decode1"), one_lane).unwrap();
        for peer in peers {
            peer.join().unwrap().unwrap();
        }
        // Rank 1 waits alone for a launch its peers never make.
        let error = gate
            .wait_within(1, id(41, "decode1"), one_lane, Duration::from_millis(20))
            .unwrap_err();
        let timed = typed(error);
        let text = timed.to_string();
        assert!(
            text.contains("only 1 of 4 ranks reached the launch barrier"),
            "{text}"
        );
        assert!(
            text.contains("rank 1 waiting at wave 0 entry 41 'decode1'"),
            "{text}"
        );
        for rank in 0..4 {
            assert!(text.contains(&format!("rank {rank} at ")), "{text}");
        }
        assert!(text.contains("(waiting)"), "{text}");
    }

    /// The deadline is a constructor setting, so a serving boot can use tens of
    /// seconds instead of the old hard-coded 600.
    #[test]
    fn the_configured_timeout_is_the_default_deadline() {
        let gate = LaunchGate::new(2, Duration::from_millis(20));
        assert_eq!(gate.timeout(), Duration::from_millis(20));
        let started = std::time::Instant::now();
        let error = gate
            .wait(0, id(1, "decode1"), BatchFingerprint::unshaped())
            .unwrap_err();
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_millis(15), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
        assert!(
            matches!(
                typed(error),
                LaunchGateError::TimedOut { timeout, .. } if timeout == Duration::from_millis(20)
            ),
            "the error must name the configured deadline"
        );
    }

    /// Same lane count, different grouping: the batch shape must differ, and
    /// the fingerprint is `Copy`.
    #[test]
    fn the_same_lanes_with_a_different_grouping_are_different_shapes() {
        let one_group = BatchFingerprint::new(31, &[31]);
        let five_groups = BatchFingerprint::new(31, &[16, 8, 4, 2, 1]);
        assert_ne!(one_group, five_groups);
        assert_eq!(five_groups, BatchFingerprint::new(31, &[16, 8, 4, 2, 1]));
        // Group order is part of the plan, not just the multiset of sizes.
        assert_ne!(five_groups, BatchFingerprint::new(31, &[1, 2, 4, 8, 16]));
        let copy = five_groups;
        assert_eq!(five_groups, copy);
    }

    /// (a): the fingerprint used to name only the lane count
    /// and group widths, so a lane-set change that preserved the count (one
    /// physical slot replaced by another) paired two ranks' different work.
    /// The slot set is now part of the shape, order-independent.
    #[test]
    fn the_fingerprint_names_the_physical_slots_of_a_wave() {
        let one_two = BatchFingerprint::new_with_slots(2, &[2], &[0, 1]);
        let same = BatchFingerprint::new_with_slots(2, &[2], &[1, 0]);
        let zero_two = BatchFingerprint::new_with_slots(2, &[2], &[0, 2]);
        assert_eq!(
            one_two, same,
            "the slot digest is a set, not the collection order"
        );
        assert_ne!(
            one_two, zero_two,
            "2 lanes over rows 0,1 is not 2 lanes over rows 0,2"
        );
        assert_ne!(
            one_two,
            BatchFingerprint::new(2, &[2]),
            "a slotless fingerprint is not a shaped wave"
        );
        assert!(one_two.to_string().contains("slots 2"));
    }

    /// Matching shaped arrivals release normally, and releasing a generation
    /// clears its recorded shape so the next generation may differ.
    #[test]
    fn matching_shaped_arrivals_release_and_reset_the_generation() {
        let gate = LaunchGate::new(2, GENEROUS);
        let shape = BatchFingerprint::new(31, &[16, 8, 4, 2, 1]);
        let peer = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.wait(1, id(1, "decode31"), shape))
        };
        std::thread::sleep(Duration::from_millis(50));
        gate.wait(0, id(1, "decode31"), shape)
            .expect("matching shapes release");
        peer.join().unwrap().unwrap();
        assert!(!gate.is_aborted());

        let next = BatchFingerprint::new(32, &[32]);
        let peer = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.wait(1, id(2, "decode32"), next))
        };
        gate.wait(0, id(2, "decode32"), next)
            .expect("a fresh generation accepts a fresh shape");
        peer.join().unwrap().unwrap();
    }

    /// A refused admission is a distinct shape from an admitted one and from
    /// the unshaped legacy path, and refusals of different lane counts differ.
    #[test]
    fn a_refused_shape_never_matches_an_admitted_or_unshaped_one() {
        assert_ne!(
            BatchFingerprint::refused(32),
            BatchFingerprint::new(32, &[32])
        );
        assert_ne!(
            BatchFingerprint::refused(31),
            BatchFingerprint::new(31, &[16, 8, 4, 2, 1])
        );
        assert_ne!(BatchFingerprint::refused(31), BatchFingerprint::refused(32));
        // Even a zero-lane refusal must not collapse onto the legacy unshaped
        // value, or a refused vote would match a plain `graph_launch` vote.
        assert_ne!(BatchFingerprint::refused(0), BatchFingerprint::unshaped());
        // The admitted zero-lane vote is its own shape too: an empty wave's
        // vote must not match a single-path launch that carries no batch.
        assert_ne!(BatchFingerprint::new(0, &[]), BatchFingerprint::unshaped());
    }
}

#[cfg(test)]
mod pipeline_tests {
    use super::*;

    #[test]
    fn slot_count_defaults_and_clamps() {
        assert_eq!(slot_count_from(None), DEFAULT_UPLOAD_SLOTS);
        assert_eq!(slot_count_from(Some("2")), 2);
        assert_eq!(slot_count_from(Some(" 8 ")), 8);
        assert_eq!(slot_count_from(Some("16")), 16);
        assert_eq!(slot_count_from(Some("1")), MIN_UPLOAD_SLOTS);
        assert_eq!(slot_count_from(Some("99")), MAX_UPLOAD_SLOTS);
        assert_eq!(slot_count_from(Some("junk")), DEFAULT_UPLOAD_SLOTS);
    }

    #[test]
    fn next_free_slot_prefers_free_slots() {
        for n in [2usize, 4, 16] {
            let all_free = vec![false; n];
            for cursor in 0..n {
                assert_eq!(next_free_slot(&all_free, cursor), cursor);
            }
            // A cursor past the end wraps.
            assert_eq!(next_free_slot(&all_free, n + 1), (n + 1) % n);
        }
        assert_eq!(next_free_slot(&[true, false], 0), 1);
        assert_eq!(next_free_slot(&[false, true], 1), 0);
        assert_eq!(next_free_slot(&[true, true, false, true], 0), 2);
        assert_eq!(next_free_slot(&[true, true, false, true], 3), 2);
    }

    #[test]
    fn next_free_slot_falls_back_to_oldest() {
        for n in [2usize, 4, 16] {
            let busy = vec![true; n];
            for cursor in 0..n {
                assert_eq!(next_free_slot(&busy, cursor), cursor);
            }
        }
    }

    #[test]
    fn zero_chunk_is_refused() {
        assert!(validate_upload_chunk(0).is_err());
        assert!(validate_upload_chunk(1).is_ok());
        assert!(validate_upload_chunk(64 << 20).is_ok());
    }

    #[cfg(not(feature = "cuda"))]
    mod stub {
        use super::*;

        #[test]
        fn pinned_reports_len_pointer_and_slice() {
            let mut pinned = Pinned::new(4096).unwrap();
            assert_eq!(pinned.len(), 4096);
            assert!(!pinned.is_empty());
            assert!(!pinned.as_ptr().is_null());
            assert_eq!(pinned.as_mut_ptr(), pinned.as_ptr() as *mut u8);
            assert_eq!(pinned.as_mut_slice().len(), 4096);
            pinned.as_mut_slice()[0] = 7;
            // SAFETY: `pinned` owns a live 4096-byte allocation and byte 0 was
            // just initialized by the write above; the shared reference ends
            // before the next mutable use.
            assert_eq!(unsafe { *pinned.as_ptr() }, 7);
            let empty = Pinned::new(0).unwrap();
            assert!(empty.is_empty());
            assert_eq!(empty.len(), 0);
        }

        #[test]
        fn mapped_pinned_falls_back_to_host_memory() {
            let pinned = Pinned::new_mapped(4096).unwrap();
            assert_eq!(pinned.len(), 4096);
            assert_eq!(pinned.device_ptr().unwrap(), pinned.as_ptr() as u64);
            assert!(!pinned.as_ptr().is_null());
        }

        #[test]
        fn upload_pipeline_rejects_zero_chunk_and_accepts_slots() {
            let cuda = imp::stub_cuda();
            let error = UploadPipeline::new(&cuda, 0)
                .err()
                .expect("a zero chunk must be refused");
            assert!(error.to_string().contains("nonzero"), "{error:#}");
            assert!(UploadPipeline::new(&cuda, 1).is_ok());
            // The CLI's real chunk size, on the default slot count.
            assert!(UploadPipeline::new(&cuda, 64 << 20).is_ok());
        }

        /// End-to-end CPU smoke of the staged run uploader on the signed ABI5
        /// fixture. A tiny chunk forces several reads of one run, so the
        /// piece-clipping path is exercised, and the byte count must match the
        /// plan exactly.
        #[test]
        fn upload_stored_plan_reads_the_coalesced_runs_once() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../fixtures/abi5-payload2-control.safetensors"
            );
            let pkg = ember_core::Package::open(path).unwrap();
            // The fixture publisher profile's ed25519 public key.
            let publisher = [
                234u8, 74, 108, 99, 226, 156, 82, 10, 190, 245, 80, 123, 19, 46, 197, 249, 149, 71,
                118, 174, 190, 190, 123, 146, 66, 30, 234, 105, 20, 70, 210, 44,
            ];
            pkg.authenticate_payload2(&publisher).unwrap();
            let meta = pkg.metadata().unwrap();
            let rank = ember_core::rank::plan_rank(&meta, Some(0)).unwrap();
            let payload = pkg.payload2_shared().unwrap();
            let plan = payload.stored_read_plan(&rank.load.schedule).unwrap();
            assert!(plan.logical_bytes > 0);
            assert!(plan.runs.iter().all(|run| run.bytes > 0));
            let mut reader = payload.reader().unwrap();
            let cuda = imp::stub_cuda();
            // Smaller than the fixture's logical span so one run spans several
            // chunks; the stub never copies to a device, but every staged read
            // and every piece clip still runs.
            let mut up = UploadPipeline::new(&cuda, 8).unwrap();
            let uploaded = crate::upload_stored_plan(&cuda, &plan, &mut reader, &mut up).unwrap();
            assert_eq!(uploaded, plan.stored_bytes);
            assert_eq!(reader.io_stats().requested_bytes, plan.stored_bytes);
        }
    }
}

#[cfg(test)]
mod argument_tests {
    use super::*;

    /// A package graph is untrusted bytes. This fixture is the real signed
    /// `decode1` graph from the reference package; the widths are the argument
    /// lengths that fixture itself declares, which is what a correctly loaded
    /// module reports (`cuFuncGetParamInfo`) for every node in it. Shortening
    /// one record's final argument is exactly the hostile-package shape: the
    /// driver would copy that parameter's full width past the block.
    #[test]
    fn a_hostile_graph_record_cannot_shorten_a_kernel_argument() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(path).expect("the decode graph fixture");
        let graph = ember_core::Graph::parse(&blob).expect("the fixture parses");
        let node = graph
            .nodes()
            .find(|node| node.args.last().is_some_and(|arg| arg.len() > 8))
            .expect("the fixture has a node with a wide final argument");
        let widths: Vec<usize> = node.args.iter().map(Vec::len).collect();

        assert_eq!(check_kernel_argument_widths(&widths, &node.args), Ok(()));

        let mut hostile = node.args.clone();
        let index = hostile.len() - 1;
        let width = hostile[index].len();
        hostile[index].truncate(width - 1);
        assert_eq!(
            check_kernel_argument_widths(&widths, &hostile),
            Err(ArgumentRefusal::ShortArgument {
                index,
                got: width - 1,
                width,
            })
        );
    }

    /// Dropping an argument leaves the driver reading a pointer past the
    /// pointer array; the refusal is decided before `cuGraphAddKernelNode`.
    #[test]
    fn a_hostile_graph_record_cannot_drop_a_kernel_argument() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(path).expect("the decode graph fixture");
        let graph = ember_core::Graph::parse(&blob).expect("the fixture parses");
        let node = graph
            .nodes()
            .find(|node| node.args.len() > 2)
            .expect("the fixture has a multi-argument node");
        let widths: Vec<usize> = node.args.iter().map(Vec::len).collect();
        let mut hostile = node.args.clone();
        hostile.pop();
        assert_eq!(
            check_kernel_argument_widths(&widths, &hostile),
            Err(ArgumentRefusal::TooFewArguments {
                args: widths.len() - 1,
                params: widths.len(),
            })
        );
    }

    /// The whole real graph is self-consistent under the same check, so the
    /// refusal above is not rejecting the fixture wholesale.
    #[test]
    fn the_real_decode_graph_satisfies_its_measured_widths() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(path).expect("the decode graph fixture");
        let graph = ember_core::Graph::parse(&blob).expect("the fixture parses");
        let mut nodes = 0usize;
        for node in graph.nodes() {
            let widths: Vec<usize> = node.args.iter().map(Vec::len).collect();
            assert_eq!(
                check_kernel_argument_widths(&widths, &node.args),
                Ok(()),
                "cat[{}]",
                node.catalog
            );
            nodes += 1;
        }
        assert!(nodes > 100, "{nodes} nodes");
    }

    /// Each argument starts on a 64-byte boundary and a zero-length argument
    /// still gets its own block, so every offset `pointers` returns is inside
    /// the allocation even for a degenerate record.
    #[test]
    fn aligned_args_rounds_every_block_to_64() {
        let args = vec![vec![1u8], vec![2u8; 128], Vec::new(), vec![3u8; 65]];
        let aligned = AlignedArgs::new(&args).unwrap();
        let offsets: Vec<(usize, usize)> = aligned.offsets.clone();
        assert_eq!(offsets, vec![(0, 1), (64, 128), (192, 0), (256, 65)]);
        assert_eq!(aligned.layout.size(), 384);
        let pointers = aligned.pointers();
        assert_eq!(pointers.len(), 4);
        assert!(pointers.iter().all(|p| !p.is_null()));

        let empty = AlignedArgs::new(&[]).unwrap();
        assert_eq!(empty.layout.size(), 64);
        assert!(empty.pointers().is_empty());
    }
}
