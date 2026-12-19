//! Host staging buffers and the upload pipeline, moved out of `imp.rs` unchanged.
use super::*;
    enum PinnedBacking {
        /// Allocation owned by `cuMemFreeHost`.
        CudaHostAlloc(*mut std::ffi::c_void),
        /// 2 MiB-aligned Linux anonymous `mmap` registered via
        /// `cuMemHostRegister_v2` and released via `cuMemHostUnregister` +
        /// `munmap`.
        #[cfg(target_os = "linux")]
        MmapRegistered { ptr: *mut u8, map_len: usize },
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
        /// Backing allocation released by `Drop`. `ptr` may be an aligned
        /// interior address for `CudaHostAlloc`.
        backing: PinnedBacking,
        ptr: *mut u8,
        len: usize,
        /// The device alias of `ptr`, when the allocation was created with
        /// `CU_MEMHOSTALLOC_DEVICEMAP` or registered with
        /// `CU_MEMHOSTREGISTER_DEVICEMAP`. `None` for an ordinary pinned buffer.
        device: Option<u64>,
        /// True when allocated with `CU_MEMHOSTALLOC_WRITECOMBINED`.
        write_combined: bool,
    }

    // SAFETY: `Pinned` uniquely owns a CUDA host allocation (or a registered
    // Linux anonymous mapping). Moving it to another thread only moves the
    // raw pointers and lengths; the allocation is process-wide (`PORTABLE`), is
    // freed exactly once by `Drop` on whichever thread drops it, and no thread
    // can reach the bytes except through this owner or an explicit `&Pinned`
    // borrow. `UploadPipeline`'s single-thread rule is about ordering its
    // streams, not about this pointer's validity.
    unsafe impl Send for Pinned {}

    /// `O_DIRECT` requires the buffer address to be block-aligned. CUDA does
    /// not document `cuMemHostAlloc`'s alignment, so ask for page-aligned
    /// staging explicitly; the extra page is freed with the allocation.
    const PINNED_ALIGN: usize = 4096;

    const CU_MEMHOSTALLOC_PORTABLE: u32 = 0x01;
    const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
    const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 0x04;
    #[cfg(target_os = "linux")]
    const CU_MEMHOSTREGISTER_PORTABLE: u32 = 0x01;
    #[cfg(target_os = "linux")]
    const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;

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
                backing: PinnedBacking::CudaHostAlloc(base),
                ptr,
                len,
                device: None,
                write_combined: (flags & CU_MEMHOSTALLOC_WRITECOMBINED) != 0,
            })
        }

        fn allocate_mapped(len: usize, flags: u32) -> anyhow::Result<Self> {
            let mut pinned = Self::allocate(len, flags)?;
            let base = match pinned.backing {
                PinnedBacking::CudaHostAlloc(base) => base,
                #[cfg(target_os = "linux")]
                PinnedBacking::MmapRegistered { ptr, .. } => ptr.cast(),
            };
            let mut alias: sys::CUdeviceptr = 0;
            // SAFETY: `base` is the non-null allocation just made with
            // `CU_MEMHOSTALLOC_DEVICEMAP`; `alias` is a live local the driver
            // writes one `CUdeviceptr` into. The query does not consume or
            // move the allocation, and is mandatory for `WRITECOMBINED` buffers
            // where the device alias may differ from the host VA.
            unsafe {
                check(
                    "cuMemHostGetDevicePointer",
                    sys::cuMemHostGetDevicePointer_v2(&mut alias, base, 0),
                )?;
            }
            // The driver resolves the allocation from its base; carry the
            // alignment offset onto the device alias so `device_ptr` matches
            // `as_ptr`'s interior address.
            pinned.device = Some(alias as u64 + (pinned.ptr as usize - base as usize) as u64);
            Ok(pinned)
        }

        pub(crate) fn from_prepared_mapped(slab: PreparedHostSlab) -> anyhow::Result<Self> {
            let len = slab.len();
            #[cfg(target_os = "linux")]
            {
                let reg_ptr = slab.as_ptr() as *mut std::ffi::c_void;
                let reg_len = slab.map_len();
                let flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
                // SAFETY: `[reg_ptr, reg_ptr + reg_len)` is the live page-aligned
                // anonymous mapping uniquely owned by `slab`; `flags` selects
                // `PORTABLE | DEVICEMAP` per the CUDA driver ABI.
                let registered = unsafe {
                    check(
                        "cuMemHostRegister",
                        sys::cuMemHostRegister_v2(reg_ptr, reg_len, flags),
                    )
                };
                if registered.is_err() {
                    // Release the anonymous mapping before falling back to
                    // `cuMemHostAlloc` so host RAM is never double-booked.
                    drop(slab);
                    return Self::allocate_mapped(
                        len,
                        CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                    );
                }
                let mut alias: sys::CUdeviceptr = 0;
                // SAFETY: `reg_ptr` was just registered with
                // `CU_MEMHOSTREGISTER_DEVICEMAP`; `alias` is a live local the
                // driver writes one `CUdeviceptr` into.
                let query = unsafe {
                    check(
                        "cuMemHostGetDevicePointer",
                        sys::cuMemHostGetDevicePointer_v2(&mut alias, reg_ptr, 0),
                    )
                };
                if let Err(err) = query {
                    // SAFETY: `reg_ptr` was registered immediately above and has
                    // not been unregistered yet; unregister before `slab` drops
                    // and calls `munmap`.
                    unsafe {
                        let _ = sys::cuMemHostUnregister(reg_ptr);
                    }
                    drop(slab);
                    return Err(err);
                }
                let (ptr, len, map_len) = slab.into_raw_parts();
                Ok(Pinned {
                    backing: PinnedBacking::MmapRegistered { ptr, map_len },
                    ptr,
                    len,
                    device: Some(alias as u64),
                    write_combined: false,
                })
            }
            #[cfg(not(target_os = "linux"))]
            {
                drop(slab);
                Self::allocate_mapped(len, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)
            }
        }

        pub(crate) fn from_prepared_portable(slab: PreparedHostSlab) -> anyhow::Result<Self> {
            let len = slab.len();
            #[cfg(target_os = "linux")]
            {
                let reg_ptr = slab.as_ptr() as *mut std::ffi::c_void;
                let reg_len = slab.map_len();
                // SAFETY: `[reg_ptr, reg_ptr + reg_len)` is the live page-aligned
                // anonymous mapping uniquely owned by `slab`; `PORTABLE` registers
                // it for async DMA across contexts without requesting a device
                // alias (`DEVICEMAP`).
                let registered = unsafe {
                    check(
                        "cuMemHostRegister",
                        sys::cuMemHostRegister_v2(reg_ptr, reg_len, CU_MEMHOSTREGISTER_PORTABLE),
                    )
                };
                if registered.is_err() {
                    // Release the anonymous mapping before falling back to
                    // `cuMemHostAlloc` so host RAM is never double-booked.
                    drop(slab);
                    return Self::allocate(len, CU_MEMHOSTALLOC_PORTABLE);
                }
                let (ptr, len, map_len) = slab.into_raw_parts();
                Ok(Pinned {
                    backing: PinnedBacking::MmapRegistered { ptr, map_len },
                    ptr,
                    len,
                    device: None,
                    write_combined: false,
                })
            }
            #[cfg(not(target_os = "linux"))]
            {
                drop(slab);
                Self::allocate(len, CU_MEMHOSTALLOC_PORTABLE)
            }
        }

        /// Page-locked host staging memory (`CU_MEMHOSTALLOC_PORTABLE`). On
        /// Linux, allocations at or above [`LARGE_MAPPED_PIN_THRESHOLD`] (e.g.
        /// 64 MiB [`UploadPipeline`] slots) use a 2 MiB-aligned anonymous
        /// `mmap` + `MADV_HUGEPAGE` + best-effort `MADV_COLLAPSE` registered
        /// via `cuMemHostRegister_v2(PORTABLE)` (with automatic
        /// `cuMemHostAlloc` fallback) so large DMA slots pin 512x fewer OS and
        /// IOMMU pages than 4 KiB `cuMemHostAlloc`.
        pub fn new(len: usize) -> anyhow::Result<Self> {
            #[cfg(target_os = "linux")]
            if len >= LARGE_MAPPED_PIN_THRESHOLD {
                if let Ok(slab) = PreparedHostSlab::allocate_thp(len) {
                    return Self::from_prepared_portable(slab);
                }
            }
            Self::allocate(len, CU_MEMHOSTALLOC_PORTABLE)
        }

        /// `cuMemHostAlloc` with `PORTABLE | WRITECOMBINED`: for host-write-only
        /// staging buffers read by the GPU over PCIe. CPU reads from WC memory
        /// are uncached and slow; callers must emit a store fence (`_mm_sfence`)
        /// before signaling device visibility on x86_64.
        pub fn new_writecombined(len: usize) -> anyhow::Result<Self> {
            Self::allocate(len, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED)
        }

        /// Mapped pinned host memory (`PORTABLE | DEVICEMAP`): the device can
        /// address the buffer at [`Pinned::device_ptr`]. On Linux, allocations
        /// at or above [`LARGE_MAPPED_PIN_THRESHOLD`] use 2 MiB-aligned
        /// anonymous `mmap` + `MADV_HUGEPAGE` + `cuMemHostRegister_v2` (with
        /// automatic `cuMemHostAlloc` fallback) so multi-gigabyte host tiers
        /// map 512x fewer pages than 4 KiB `cuMemHostAlloc`.
        pub fn new_mapped(len: usize) -> anyhow::Result<Self> {
            #[cfg(target_os = "linux")]
            if len >= LARGE_MAPPED_PIN_THRESHOLD {
                if let Ok(slab) = PreparedHostSlab::allocate_thp(len) {
                    return Self::from_prepared_mapped(slab);
                }
            }
            Self::allocate_mapped(len, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)
        }

        /// `cuMemHostAlloc` with `PORTABLE | DEVICEMAP | WRITECOMBINED`:
        /// write-combined pinned memory mapped into the device address space.
        /// Queries `cuMemHostGetDevicePointer_v2` at allocation so
        /// [`Pinned::device_ptr`] holds the exact device alias even when it
        /// differs from the host VA under UVA.
        pub fn new_mapped_writecombined(len: usize) -> anyhow::Result<Self> {
            Self::allocate_mapped(
                len,
                CU_MEMHOSTALLOC_PORTABLE
                    | CU_MEMHOSTALLOC_DEVICEMAP
                    | CU_MEMHOSTALLOC_WRITECOMBINED,
            )
        }

        /// Whether this allocation was requested with `CU_MEMHOSTALLOC_WRITECOMBINED`.
        pub fn is_writecombined(&self) -> bool {
            self.write_combined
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

    /// Monotonic generation bumped whenever any DEVICEMAP [`Pinned`] host
    /// allocation (`Pinned::new_mapped`, i.e. `self.device.is_some()`) is
    /// freed, so per-context device-alias caches (`CopyOrder`) can never
    /// observe a stale `CU_POINTER_ATTRIBUTE_DEVICE_POINTER` after a mapped
    /// host VA is reused, while ordinary per-request `Pinned::new` drops do
    /// not flush the cache.
    static MAPPED_PINNED_FREE_EPOCH: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    pub(super) fn mapped_pinned_free_epoch() -> u64 {
        MAPPED_PINNED_FREE_EPOCH.load(std::sync::atomic::Ordering::Acquire)
    }

    impl Drop for Pinned {
        fn drop(&mut self) {
            let mapped = self.device.is_some();
            if mapped {
                MAPPED_PINNED_FREE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            match self.backing {
                PinnedBacking::CudaHostAlloc(base) => {
                    // SAFETY: `base` is exactly the pointer `cuMemHostAlloc` returned
                    // for this value and `Drop` runs once, so it is freed once. The
                    // driver owns the allocation until this call; no slice or device
                    // copy created from it may outlive `self` (the type is `Send` but
                    // not `Copy`, and every borrow is tied to `&self`).
                    unsafe {
                        let _ = sys::cuMemFreeHost(base);
                    }
                }
                #[cfg(target_os = "linux")]
                PinnedBacking::MmapRegistered { ptr, map_len } => {
                    // SAFETY: `[ptr, ptr + map_len)` was registered with
                    // `cuMemHostRegister_v2` in `from_prepared_mapped` or
                    // `from_prepared_portable` and uniquely owned by `self`;
                    // `Drop` unregisters it before unmapping the anonymous
                    // Linux VMA once.
                    unsafe {
                        let _ = sys::cuMemHostUnregister(ptr.cast());
                        let _ = libc::munmap(ptr.cast(), map_len);
                    }
                }
            }
            if mapped {
                MAPPED_PINNED_FREE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    /// An owned device allocation (`cuMemAlloc_v2`) for a small rank scratch.
    ///
    /// Unlike the package's VMM mappings this owns its pointer and frees it on
    /// drop, so an allocation failure cannot leave a reservation or handle
    /// behind.
    pub struct DeviceBuffer {
        ptr: u64,
        len: usize,
    }

    impl DeviceBuffer {
        pub fn new(len: usize) -> anyhow::Result<Self> {
            anyhow::ensure!(len > 0, "a device scratch needs at least one byte");
            let mut ptr: sys::CUdeviceptr = 0;
            // SAFETY: `ptr` is a live local the driver writes one device
            // pointer into; `len` is the requested byte count and the driver
            // retains no pointer.
            unsafe {
                check("cuMemAlloc", sys::cuMemAlloc_v2(&mut ptr, len))?;
            }
            anyhow::ensure!(ptr != 0, "cuMemAlloc returned a null pointer");
            Ok(Self {
                ptr: ptr as u64,
                len,
            })
        }

        pub fn as_ptr(&self) -> u64 {
            self.ptr
        }

        pub fn byte_len(&self) -> usize {
            self.len
        }
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            // SAFETY: `ptr` is exactly the allocation `cuMemAlloc_v2` returned
            // and `Drop` runs once. The session's `Cuda` is still alive because
            // the scratch is declared before it.
            unsafe {
                let _ = sys::cuMemFree_v2(self.ptr as sys::CUdeviceptr);
            }
        }
    }

    /// One staging slot: a host buffer, the stream that copies out of it, and
    /// the event that says when the copy landed.
    struct Slot {
        stream: u64,
        buf: Pinned,
        event: u64,
        /// True when an async H2D copy was queued on `stream` while `Cuda` had
        /// a `LaunchGate`, meaning `copy_order.pending` may still list `stream`
        /// until `finish()` calls `cuda.retire_copy_stream(stream)`.
        used_with_gate: bool,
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
            let mut slots: Vec<Slot> = Vec::with_capacity(n);
            for _ in 0..n {
                let stream = cuda.stream_create()?;
                let buf = match Pinned::new(chunk) {
                    Ok(buf) => buf,
                    Err(err) => {
                        let _ = cuda.stream_destroy(stream);
                        for slot in slots.drain(..) {
                            let _ = cuda.event_destroy(slot.event);
                            let _ = cuda.stream_destroy(slot.stream);
                        }
                        return Err(err);
                    }
                };
                let event = match cuda.event_create_disable_timing() {
                    Ok(event) => event,
                    Err(err) => {
                        drop(buf);
                        let _ = cuda.stream_destroy(stream);
                        for slot in slots.drain(..) {
                            let _ = cuda.event_destroy(slot.event);
                            let _ = cuda.stream_destroy(slot.stream);
                        }
                        return Err(err);
                    }
                };
                slots.push(Slot {
                    stream,
                    buf,
                    event,
                    used_with_gate: false,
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
                if cuda.launch_gate.is_some() {
                    self.slots[slot].used_with_gate = true;
                }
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
            if cuda.launch_gate.is_some() {
                self.slots[slot].used_with_gate = true;
            }
            let src = &self.slots[slot].buf.as_mut_slice()[src_offset..end];
            cuda.copy_htod_async(stream, dst, src)
        }

        /// Queue a slice of `(destination, source_offset, len)` H2D copies from
        /// an already-staged slot in call order, coalescing eligible disjoint
        /// runs through [`Cuda::copy_htod_batch_async`] (`cuMemcpyBatchAsync_v2`)
        /// with automatic scalar fallback.
        pub fn copy_staged_batch(
            &mut self,
            cuda: &Cuda,
            slot: usize,
            copies: &[(u64, usize, usize)],
        ) -> anyhow::Result<()> {
            if slot >= self.slots.len() {
                anyhow::bail!("staging slot {slot} out of range");
            }
            if copies.is_empty() {
                return Ok(());
            }
            let stream = self.slots[slot].stream;
            if cuda.launch_gate.is_some() {
                self.slots[slot].used_with_gate = true;
            }
            let src = self.slots[slot].buf.as_slice();
            cuda.copy_htod_batch_async(stream, src, copies)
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
                if self.slots[slot].used_with_gate {
                    cuda.retire_copy_stream(self.slots[slot].stream)?;
                    self.slots[slot].used_with_gate = false;
                }
            }
            Ok(())
        }
    }

    impl Drop for UploadPipeline {
        fn drop(&mut self) {
            for (slot, pending) in self.slots.drain(..).zip(self.pending.drain(..)) {
                if pending {
                    // SAFETY: `slot.event` was created by `cuEventCreate` in
                    // `UploadPipeline::new`, is uniquely owned by this slot,
                    // and has not been destroyed yet. Wait for the recorded
                    // H2D copy before freeing `slot.buf` or destroying the
                    // handles.
                    let synced = unsafe {
                        check(
                            "cuEventSynchronize",
                            sys::cuEventSynchronize(slot.event as sys::CUevent),
                        )
                    };
                    if synced.is_err() {
                        // Never free a pinned staging buffer whose in-flight
                        // DMA could not be proven complete (#563).
                        std::mem::forget(slot.buf);
                        continue;
                    }
                }
                // SAFETY: `slot.event` was created by `cuEventCreate` in
                // `UploadPipeline::new`, any recorded copy has completed, and
                // `Drop` drains `self.slots` once.
                let _ = unsafe { sys::cuEventDestroy_v2(slot.event as sys::CUevent) };
                // Only destroy `slot.stream` when it is not still registered in
                // `Cuda::copy_order.pending` (normal callers run `finish(cuda)`
                // which retires every gated stream; non-gated streams are never
                // registered).
                if !slot.used_with_gate {
                    // SAFETY: `slot.stream` was created by `cuStreamCreate` in
                    // `UploadPipeline::new`, its pending copy has completed,
                    // `copy_order` holds no reference to it, and `Drop` drains
                    // `self.slots` once.
                    let _ = unsafe { sys::cuStreamDestroy_v2(slot.stream as sys::CUstream) };
                }
            }
        }
    }

    #[cfg(test)]
    mod wc_flag_tests {
        use super::{
            CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTALLOC_WRITECOMBINED,
        };

        #[test]
        fn host_alloc_flag_bits_match_cuda_driver_abi() {
            assert_eq!(CU_MEMHOSTALLOC_PORTABLE, 0x01);
            assert_eq!(CU_MEMHOSTALLOC_DEVICEMAP, 0x02);
            assert_eq!(CU_MEMHOSTALLOC_WRITECOMBINED, 0x04);
            assert_eq!(
                CU_MEMHOSTALLOC_PORTABLE
                    | CU_MEMHOSTALLOC_DEVICEMAP
                    | CU_MEMHOSTALLOC_WRITECOMBINED,
                0x07
            );
            #[cfg(target_os = "linux")]
            {
                assert_eq!(
                    super::CU_MEMHOSTREGISTER_PORTABLE,
                    super::sys::CU_MEMHOSTREGISTER_PORTABLE
                );
                assert_eq!(
                    super::CU_MEMHOSTREGISTER_DEVICEMAP,
                    super::sys::CU_MEMHOSTREGISTER_DEVICEMAP
                );
            }
        }
    }
