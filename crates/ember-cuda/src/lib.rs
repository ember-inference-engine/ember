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

mod launch_limits;
pub use launch_limits::{FunctionLimits, LaunchLimits};

mod stall;
pub use stall::{poll_within, PollEnd, StreamStall};

mod launch_gate;
pub use launch_gate::{LaunchGate, LaunchGateError, LaunchIdentity};

mod spin;
pub use spin::SpinBudget;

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
        instance_id: u64,
        peer_devices: Vec<i32>,
        launch_gate: Option<Arc<LaunchGate>>,
        launch_rank: Option<usize>,
        launch_generation: std::cell::Cell<u64>,
        launch_ordinal: std::cell::Cell<u64>,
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
        pub fn pci_bus_id(_index: i32) -> anyhow::Result<String> {
            anyhow::bail!("ember-cuda was built without the `cuda` feature")
        }
        pub fn new_configured(_index: i32, _context: &CudaContext) -> anyhow::Result<Self> {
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
        pub fn copy_dtod_async(
            &self,
            _stream: u64,
            _dst: u64,
            _src: u64,
            _bytes: usize,
        ) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
        }
        pub fn stream_wait_event(&self, _stream: u64, _event: u64) -> anyhow::Result<()> {
            anyhow::bail!("no cuda")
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

pub use imp::{Cuda, DeviceBuffer, Function, Module, Pinned, UploadPipeline};

#[cfg(feature = "cuda")]
impl Cuda {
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

impl Cuda {
    #[cfg(feature = "cuda")]
    pub fn graph_add_dependency(&self, graph: u64, from: u64, to: u64) -> anyhow::Result<()> {
        use cudarc::driver::sys;
        // SAFETY: both nodes belong to this graph. The driver reads one pair;
        // a null edge-data pointer requests its ordinary full-completion edge.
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
            // SAFETY: `graph` and every entry of `from[..len]` and `to[..len]`
            // are live node handles belonging to `graph`. Both stack arrays hold
            // `from.len()` initialized `CUgraphNode` entries; a null edge-data
            // pointer requests ordinary full-completion edges and the driver
            // copies the arrays during this call without retaining pointers.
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
            let to_nodes: Vec<sys::CUgraphNode> =
                to.iter().map(|&n| n as sys::CUgraphNode).collect();
            // SAFETY: `graph` and every entry of `from_nodes` and `to_nodes`
            // are live handles belonging to `graph`. Both `Vec`s have equal
            // length `from_nodes.len()`; a null edge-data pointer requests
            // ordinary full-completion edges and the driver copies the arrays
            // during this call without retaining pointers.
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

/// Borrowed view of one kernel node's 64-byte-aligned parameter blocks, backed
/// by either an [`AlignedArgs`] or an [`AlignedArgArena`] slab.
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
                // SAFETY: `AlignedArgs::new` and `AlignedArgArena::push` record
                // every offset within the backing allocation (at least 64 bytes),
                // and the backing allocation outlives `'a`; `add` stays in bounds.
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

/// Pack `args` offsets (each rounded up to 64 bytes) into `offsets`, returning
/// the total byte extent (`>= 64` once clamped by callers).
fn compute_aligned_offsets(
    args: &[Vec<u8>],
    offsets: &mut Vec<(usize, usize)>,
) -> Result<usize, ArgumentRefusal> {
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
        let mut offsets = Vec::with_capacity(args.len());
        let total = compute_aligned_offsets(args, &mut offsets)?;
        let size = total.max(64);
        let layout = std::alloc::Layout::from_size_align(size, 64)
            .map_err(|_| ArgumentRefusal::LayoutOverflow)?;
        // SAFETY: `size >= 64` is non-zero and 64 is a power of two; null is
        // checked before forming `NonNull`.
        let ptr = unsafe { std::alloc::alloc(layout) };
        let ptr = NonNull::new(ptr).ok_or(ArgumentRefusal::AllocationFailed(layout.size()))?;
        // SAFETY: `ptr` addresses a fresh 64-byte-aligned allocation of `size`
        // bytes. When `args` is empty we zero the 64-byte dummy block; otherwise
        // each argument's disjoint 64-byte-rounded block is written completely
        // (payload + trailing zero padding) in one pass.
        unsafe {
            if args.is_empty() {
                ptr.as_ptr().cast::<[u64; 8]>().write([0; 8]);
            } else {
                for (a, &(offset, _)) in args.iter().zip(&offsets) {
                    write_aligned_arg_slot(ptr.as_ptr().add(offset), a);
                }
            }
        }
        Ok(AlignedArgs {
            ptr,
            layout,
            offsets,
        })
    }

    /// Borrow this block as an [`AlignedArgRef`].
    pub fn as_ref(&self) -> AlignedArgRef<'_> {
        AlignedArgRef {
            ptr: self.ptr,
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

/// Slab bounds for [`AlignedArgArena`]. Capping slabs at 64 KiB keeps every
/// allocation below glibc's 128 KiB `mmap` threshold (avoiding per-slab
/// `mmap`/`munmap` syscalls and kernel page faults) while cutting per-node
/// heap allocations by ~100x+.
const ARG_ARENA_MAX_SLAB_BYTES: usize = 64 << 10;
const ARG_ARENA_MIN_SLAB_BYTES: usize = 4 << 10;

/// Bump-allocated 64-byte-aligned parameter arena for building a whole CUDA
/// graph with slab-level heap allocations instead of two heap allocations per
/// kernel node (`alloc` + `Vec<(usize, usize)>`).
///
/// Every slab is allocated at 64-byte alignment and never moved or reallocated
/// once created, so pointers handed to `cuGraphAddKernelNode` remain stable for
/// the full lifetime of the retained slabs returned by [`Self::into_retained`].
pub struct AlignedArgArena {
    slabs: Vec<AlignedArgs>,
    cursor: usize,
    next_slab_bytes: usize,
    scratch_offsets: Vec<(usize, usize)>,
}

impl Default for AlignedArgArena {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignedArgArena {
    /// Create an arena with default slab sizing.
    pub fn new() -> Self {
        Self::with_node_hint(0)
    }

    /// Create an arena sized for approximately `nodes` kernel nodes so tiny
    /// graphs (`init1`) allocate a 4 KiB slab while large graphs (`decode`,
    /// `prefill`) pack into 64 KiB slabs below the glibc `mmap` threshold.
    pub fn with_node_hint(nodes: usize) -> Self {
        let initial = nodes
            .saturating_mul(1024)
            .clamp(ARG_ARENA_MIN_SLAB_BYTES, ARG_ARENA_MAX_SLAB_BYTES)
            .div_ceil(64)
            * 64;
        Self {
            slabs: Vec::new(),
            cursor: 0,
            next_slab_bytes: initial,
            scratch_offsets: Vec::with_capacity(48),
        }
    }

    /// Copy one kernel node's arguments into 64-byte-aligned blocks inside the
    /// current slab (allocating a new slab when needed) and return a borrowed
    /// [`AlignedArgRef`] for `cuGraphAddKernelNode`.
    pub fn push(&mut self, args: &[Vec<u8>]) -> Result<AlignedArgRef<'_>, ArgumentRefusal> {
        let total = compute_aligned_offsets(args, &mut self.scratch_offsets)?;
        let need = total.max(64);
        let fits = self
            .slabs
            .last()
            .is_some_and(|slab| slab.layout.size().saturating_sub(self.cursor) >= need);
        if !fits {
            let slab_bytes = self.next_slab_bytes.max(need);
            let layout = std::alloc::Layout::from_size_align(slab_bytes, 64)
                .map_err(|_| ArgumentRefusal::LayoutOverflow)?;
            // SAFETY: `slab_bytes >= 64` is non-zero and 64 is a power of two;
            // null is checked before forming `NonNull`. Every claimed range
            // `[base_off, base_off + need)` is fully initialized below before
            // its pointers are exposed.
            let ptr = unsafe { std::alloc::alloc(layout) };
            let ptr = NonNull::new(ptr).ok_or(ArgumentRefusal::AllocationFailed(layout.size()))?;
            self.slabs.push(AlignedArgs {
                ptr,
                layout,
                offsets: Vec::new(),
            });
            self.cursor = 0;
            self.next_slab_bytes = self
                .next_slab_bytes
                .saturating_mul(2)
                .min(ARG_ARENA_MAX_SLAB_BYTES);
        }
        let slab = self.slabs.last().expect("slab ensured above");
        let base_off = self.cursor;
        // SAFETY: `fits` / fresh allocation guarantees `base_off + need <= slab.layout.size()`,
        // both `slab.ptr` and `base_off` are 64-byte aligned, every recorded
        // offset in `scratch_offsets` is 64-byte aligned and ends within `need`,
        // and `[base_off, base_off + need)` is freshly claimed from the slab so
        // it cannot overlap `args` or any previously pushed node. Every byte of
        // `[base_off, base_off + need)` is written once (payload + zero tail).
        let base_ptr = unsafe {
            let base = slab.ptr.as_ptr().add(base_off);
            if args.is_empty() {
                base.cast::<[u64; 8]>().write([0; 8]);
            } else {
                for (a, &(offset, _)) in args.iter().zip(&self.scratch_offsets) {
                    write_aligned_arg_slot(base.add(offset), a);
                }
            }
            NonNull::new_unchecked(base)
        };
        self.cursor = base_off + need;
        Ok(AlignedArgRef {
            ptr: base_ptr,
            offsets: &self.scratch_offsets,
        })
    }

    /// Number of backing slabs allocated so far.
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Consume the arena, dropping its scratch offset table and returning only
    /// the backing slabs so the caller can retain their host addresses for the
    /// lifetime of the session.
    pub fn into_retained(self) -> Vec<AlignedArgs> {
        self.slabs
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
                    up.copy_staged(cuda, slot, src, dst, (end - start) as usize)?;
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
                    up.copy_staged(cuda, slot, src, dst, (end - start) as usize)?;
                    copied += end - start;
                }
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
            "/../../fixtures/packages/abi5-payload2-control.safetensors"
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
    fn cuda_instance_ids_are_strictly_monotonic() {
        let first = imp::stub_cuda();
        let second = imp::stub_cuda();
        assert!(first.instance_id() > 0);
        assert!(second.instance_id() > first.instance_id());
    }
}
