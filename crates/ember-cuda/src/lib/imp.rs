//! The CUDA-driver implementation: contexts, memory, graphs, and streams.
#[path = "imp/context.rs"]
mod context;
#[path = "imp/copy_order.rs"]
mod copy_order;
pub use context::Cuda;

    use super::*;
    use cudarc::driver::sys;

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

    pub(crate) fn check(op: &str, rc: sys::CUresult) -> anyhow::Result<()> {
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

    /// Materialize a dependency slice as `(ptr, len)` for `cuGraphAdd*Node`
    /// without heap allocation for empty or small (<= 8) dependency lists.
    fn with_dep_nodes<R>(
        deps: &[u64],
        f: impl FnOnce(*const sys::CUgraphNode, usize) -> R,
    ) -> R {
        if deps.is_empty() {
            return f(std::ptr::null(), 0);
        }
        const INLINE: usize = 8;
        if deps.len() <= INLINE {
            let mut stack = [std::ptr::null_mut(); INLINE];
            for (slot, &dep) in stack.iter_mut().zip(deps) {
                *slot = dep as sys::CUgraphNode;
            }
            f(stack.as_ptr(), deps.len())
        } else {
            let heap: Vec<sys::CUgraphNode> =
                deps.iter().map(|&d| d as sys::CUgraphNode).collect();
            f(heap.as_ptr(), heap.len())
        }
    }

    impl Cuda {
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

        /// The device's launch ceilings, for a shape this build did not sign.
        pub fn launch_limits(&self) -> anyhow::Result<LaunchLimits> {
            crate::launch_limits::device_limits(self.device)
        }

        /// One loaded kernel's own thread/shared ceilings, for a replacement
        /// the package's signed catalog did not size.
        pub fn function_limits(&self, f: &Function) -> anyhow::Result<FunctionLimits> {
            crate::launch_limits::function_limits(f.0)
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

        /// Fill device memory asynchronously on `stream` (`cuMemsetD8Async`).
        ///
        /// Ordering against prior and subsequent work on `stream` is guaranteed
        /// by the stream's FIFO execution order without host-blocking fences on
        /// the legacy default stream.
        pub fn memset_d8_async(
            &self,
            stream: u64,
            dst: u64,
            value: u8,
            bytes: usize,
        ) -> anyhow::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: `dst` names a device range of `bytes` mapped by this
            // context and `stream` is a handle from `stream_create` (or `0` for
            // the default stream); `cuMemsetD8Async` queues a scalar byte fill
            // on `stream` and retains no Rust pointer.
            unsafe {
                check(
                    "cuMemsetD8Async",
                    sys::cuMemsetD8Async(
                        dst as sys::CUdeviceptr,
                        value,
                        bytes,
                        stream as sys::CUstream,
                    ),
                )
            }
        }

        /// Asynchronous device-to-device copy on `stream`.
        ///
        /// Both addresses are device VAs this context mapped; the copy is
        /// ordered on the stream and retains no Rust pointer.
        pub fn copy_dtod_async(
            &self,
            stream: u64,
            dst: u64,
            src: u64,
            bytes: usize,
        ) -> anyhow::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: `dst`/`src` name device ranges of `bytes` in this
            // context and `stream` is a handle from `stream_create`; the
            // driver copies during the queued operation and retains nothing.
            unsafe {
                check(
                    "cuMemcpyDtoDAsync",
                    sys::cuMemcpyDtoDAsync_v2(
                        dst as sys::CUdeviceptr,
                        src as sys::CUdeviceptr,
                        bytes,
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
        #[allow(clippy::too_many_arguments)]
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
            self.graph_add_kernel_ref(graph, deps, func, grid, block, smem, args.as_ref(), None)
        }

        /// Add one kernel node from a borrowed [`AlignedArgRef`], optionally
        /// reusing caller-cached `parameter_widths` for `func` to skip the
        /// per-node mutex lock and `Arc` clone inside the graph-build loop.
        #[allow(clippy::too_many_arguments)]
        pub fn graph_add_kernel_ref(
            &self,
            graph: u64,
            deps: &[u64],
            func: &Function,
            grid: [u32; 3],
            block: [u32; 3],
            smem: u32,
            args: AlignedArgRef<'_>,
            cached_widths: Option<&[usize]>,
        ) -> anyhow::Result<u64> {
            match cached_widths {
                Some(widths) => check_argument_lengths(widths, args.lengths())?,
                None => {
                    let widths = self.parameter_widths(func)?;
                    check_argument_lengths(&widths, args.lengths())?;
                }
            }
            args.with_pointers(|params| {
                with_dep_nodes(deps, |dep_ptr, dep_len| {
                    // SAFETY: every handle (`graph`, `deps`, `func.0`) is a
                    // value this crate obtained from the driver and has not
                    // released; `dep_ptr` is null when `dep_len == 0` or points
                    // to `dep_len` live `CUgraphNode` handles for this call;
                    // `params` is a live slice of `args.lengths().len()`
                    // pointers, at least the function's parameter count
                    // (checked above), and every pointed-to block is at least
                    // the parameter width the driver copies (checked above).
                    // The driver copies the values during this call and retains
                    // neither `params` nor the pointers; `args` outlives the
                    // call.
                    unsafe {
                        let mut node: sys::CUgraphNode = std::ptr::null_mut();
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
                                dep_ptr,
                                dep_len,
                                &p,
                            ),
                        )?;
                        Ok(node as u64)
                    }
                })
            })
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
            with_dep_nodes(deps, |dep_ptr, dep_len| {
                // SAFETY: `node` is a live output local; `dep_ptr` is null when
                // `dep_len == 0` or points to `dep_len` live node handles for
                // this call; `p` is a fully initialized `CUDA_MEMCPY3D` naming
                // device addresses in this context. The driver copies the
                // descriptor and retains no pointer.
                unsafe {
                    let mut node: sys::CUgraphNode = std::ptr::null_mut();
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
                            dep_ptr,
                            dep_len,
                            &p,
                            std::ptr::null_mut(),
                        ),
                    )?;
                    Ok(node as u64)
                }
            })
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
            with_dep_nodes(deps, |dep_ptr, dep_len| {
                // SAFETY: `node` is a live output local; `dep_ptr` is null when
                // `dep_len == 0` or points to `dep_len` live node handles for
                // this call; `p` is a fully initialized memset descriptor over
                // a device address this context owns, and `self.ctx` is its
                // current context. The driver copies `p`.
                unsafe {
                    let mut node: sys::CUgraphNode = std::ptr::null_mut();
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
                            dep_ptr,
                            dep_len,
                            &p,
                            self.ctx as sys::CUcontext,
                        ),
                    )?;
                    Ok(node as u64)
                }
            })
        }

        pub fn graph_add_empty(&self, graph: u64, deps: &[u64]) -> anyhow::Result<u64> {
            with_dep_nodes(deps, |dep_ptr, dep_len| {
                // SAFETY: `graph` and every entry of `deps` are handles this
                // crate obtained for the same graph/context; `dep_ptr` is null
                // when `dep_len == 0` or points to `dep_len` live handles for
                // this call, and `node` is a live output local.
                unsafe {
                    let mut node: sys::CUgraphNode = std::ptr::null_mut();
                    check(
                        "cuGraphAddEmptyNode",
                        sys::cuGraphAddEmptyNode(
                            &mut node,
                            graph as sys::CUgraph,
                            dep_ptr,
                            dep_len,
                        ),
                    )?;
                    Ok(node as u64)
                }
            })
        }

        /// `cuGraphAddEventWaitNode`: the captured wait on the Engram ready
        /// event, which orders `_lookup` after the staging copy.
        pub fn graph_add_event_wait(
            &self,
            graph: u64,
            deps: &[u64],
            event: u64,
        ) -> anyhow::Result<u64> {
            with_dep_nodes(deps, |dep_ptr, dep_len| {
                // SAFETY: `graph`, `deps`, and `event` are handles this crate
                // owns and has not destroyed; `dep_ptr` is null when
                // `dep_len == 0` or points to `dep_len` live handles for this
                // call, and `node` is a live output local. The driver retains
                // none of the Rust pointers.
                unsafe {
                    let mut node: sys::CUgraphNode = std::ptr::null_mut();
                    check(
                        "cuGraphAddEventWaitNode",
                        sys::cuGraphAddEventWaitNode(
                            &mut node,
                            graph as sys::CUgraph,
                            dep_ptr,
                            dep_len,
                            event as sys::CUevent,
                        ),
                    )?;
                    Ok(node as u64)
                }
            })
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
            // destroyed, `exec` is a live output local, and `flags` is the
            // current launch-flag word. The driver reads no Rust memory.
            unsafe {
                let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                check(
                    "cuGraphInstantiateWithFlags",
                    // CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 0x1, the
                    // signed package's graph.flags value.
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
                // CU_STREAM_NON_BLOCKING = 0x1, matching Flare's model and copy
                // streams.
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
    #[rustfmt::skip]
    #[path = "imp/buffers.rs"]
    mod buffers;
    pub use buffers::{DeviceBuffer, Pinned, UploadPipeline};
