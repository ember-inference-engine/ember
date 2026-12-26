//! A rank is the sole host submitter for its context. Track the streams that
//! actually received host DMA, not every stream (a mailbox may be waiting for
//! a kernel in the graph that is about to launch).
use super::*;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;

const MAILBOX_BLOCK_THREADS: usize = 256;
const MAILBOX_VEC_BYTES: usize = 16;
const MAILBOX_ALIGNED_MAX_BLOCKS: usize = 32;
const MAILBOX_BYTE_MAX_BLOCKS: usize = 128;
const MAILBOX_ALIAS_SLOTS: usize = 16;

/// Per-context inline cache mapping [`Pinned::new_mapped`] (`DEVICEMAP`) host
/// pointers (including interior offsets such as Engram scale planes) to their
/// resolved CUDA device aliases, invalidated whenever any `Pinned::new_mapped`
/// buffer is freed.
#[derive(Default)]
struct MailboxAliasCache {
    epoch: u64,
    len: usize,
    next_evict: usize,
    entries: [(usize, u64); MAILBOX_ALIAS_SLOTS],
}

impl MailboxAliasCache {
    #[inline]
    fn lookup(&mut self, epoch: u64, host: usize) -> Option<u64> {
        if (epoch & 1) != 0 {
            self.len = 0;
            self.next_evict = 0;
            self.epoch = epoch;
            return None;
        }
        if self.epoch != epoch {
            self.len = 0;
            self.next_evict = 0;
            self.epoch = epoch;
            return None;
        }
        for &(k, v) in &self.entries[..self.len] {
            if k == host {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, epoch: u64, host: usize, alias: u64) {
        if (epoch & 1) != 0 {
            return;
        }
        if self.epoch != epoch {
            self.len = 0;
            self.next_evict = 0;
            self.epoch = epoch;
        }
        for entry in &mut self.entries[..self.len] {
            if entry.0 == host {
                entry.1 = alias;
                return;
            }
        }
        if self.len < MAILBOX_ALIAS_SLOTS {
            self.entries[self.len] = (host, alias);
            self.len += 1;
        } else {
            self.entries[self.next_evict] = (host, alias);
            self.next_evict = (self.next_evict + 1) % MAILBOX_ALIAS_SLOTS;
        }
    }
}

/// Grid X dimension for `ember_mailbox_copy`: on the 16-byte-aligned vector
/// path each 256-thread CTA copies 4,096 B per vector step (capped at 32 CTAs
/// so small/medium Engram planes do not over-launch idle blocks that compete
/// for SM slots with the compute graph); unaligned copies fall back to the
/// byte-stride grid.
#[inline]
fn mailbox_copy_grid_x(dst: u64, alias: u64, len: usize) -> u32 {
    if len == 0 {
        return 0;
    }
    if ((dst | alias) & 15) == 0 {
        len.div_ceil(MAILBOX_BLOCK_THREADS * MAILBOX_VEC_BYTES)
            .clamp(1, MAILBOX_ALIGNED_MAX_BLOCKS) as u32
    } else {
        len.div_ceil(MAILBOX_BLOCK_THREADS)
            .clamp(1, MAILBOX_BYTE_MAX_BLOCKS) as u32
    }
}

/// Grid partition `(grid_a, grid_b)` for `ember_mailbox_copy_pair`: each plane
/// gets its own alignment-aware CTA budget so CTAs `0..grid_a` copy plane A
/// and CTAs `grid_a..grid_a + grid_b` copy plane B concurrently.
#[inline]
fn mailbox_copy_pair_grid(
    dst_a: u64,
    src_a: u64,
    len_a: usize,
    dst_b: u64,
    src_b: u64,
    len_b: usize,
) -> (u32, u32) {
    (
        mailbox_copy_grid_x(dst_a, src_a, len_a),
        mailbox_copy_grid_x(dst_b, src_b, len_b),
    )
}

#[inline]
fn device_ranges_overlap(a: u64, len_a: usize, b: u64, len_b: usize) -> bool {
    if len_a == 0 || len_b == 0 {
        return false;
    }
    let end_a = a.saturating_add(len_a as u64);
    let end_b = b.saturating_add(len_b as u64);
    a < end_b && b < end_a
}

static HTOD_BATCH_AVAILABLE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    // SAFETY: a live Cuda has already loaded the process-wide driver.
    // Probe the *versioned* symbol before cudarc's infallible lazy lookup;
    // the CUDA 12 unversioned ABI has an additional failIdx parameter.
    unsafe {
        let mut version = 0;
        sys::cuDriverGetVersion(&mut version) == sys::CUresult::CUDA_SUCCESS
            && version >= 13000
            && sys::culib()
                .get::<*const std::ffi::c_void>(b"cuMemcpyBatchAsync_v2\0")
                .is_ok()
    }
});

#[derive(Default)]
pub(super) struct CopyOrder {
    execs: RefCell<HashSet<u64>>,
    has_peer_execs: Cell<bool>,
    last_exec: Cell<(u64, bool)>,
    last_launch_peer_drained: Cell<bool>,
    pending: RefCell<Vec<u64>>,
    kernel: Cell<Option<Function>>,
    pair_kernel: Cell<Option<Function>>,
    sm_cache: RefCell<crate::launch_gate::MailboxSmCache>,
    alias_cache: RefCell<MailboxAliasCache>,
    wait_predictor: RefCell<crate::stall::PeerGraphWaitPredictor>,
}

impl CopyOrder {
    #[inline]
    fn insert_peer_exec(&self, exec: u64) {
        self.execs.borrow_mut().insert(exec);
        self.has_peer_execs.set(true);
        if exec != 0 {
            self.last_exec.set((exec, true));
        }
    }

    #[inline]
    fn remove_exec(&self, exec: u64) {
        let mut execs = self.execs.borrow_mut();
        execs.remove(&exec);
        self.has_peer_execs.set(!execs.is_empty());
        if self.last_exec.get().0 == exec {
            self.last_exec.set((0, false));
        }
        self.wait_predictor.borrow_mut().remove_exec(exec);
    }

    /// O(1) peer-copy exec membership check avoiding `RefCell` borrows and
    /// `HashSet` hashing on steady-state decode launches.
    #[inline]
    fn is_peer_exec(&self, exec: u64) -> bool {
        if !self.has_peer_execs.get() {
            return false;
        }
        let (cached, is_peer) = self.last_exec.get();
        if exec != 0 && cached == exec {
            return is_peer;
        }
        let found = self.execs.borrow().contains(&exec);
        if exec != 0 {
            self.last_exec.set((exec, found));
        }
        found
    }

    /// Resolve a `Pinned::new_mapped` host pointer to its device alias through
    /// the per-context `RefCell<MailboxAliasCache>`.
    fn resolve_mailbox_alias_with<E, Q>(
        &self,
        host: usize,
        read_epoch: E,
        query: Q,
    ) -> anyhow::Result<u64>
    where
        E: Fn() -> u64,
        Q: FnOnce() -> anyhow::Result<u64>,
    {
        let epoch_before = read_epoch();
        // End the `RefCell` borrow in its own statement before the miss path
        // can borrow mutably again (Rust edition 2021 keeps temporaries in an
        // `if let`/`match` scrutinee alive across all arms).
        let cached = self.alias_cache.borrow_mut().lookup(epoch_before, host);
        if let Some(alias) = cached {
            return Ok(alias);
        }
        let queried = query()?;
        let epoch_after = read_epoch();
        if (epoch_before & 1) == 0 && epoch_before == epoch_after {
            self.alias_cache
                .borrow_mut()
                .insert(epoch_before, host, queried);
        }
        Ok(queried)
    }
}

impl Cuda {
    /// Whether the most recent graph launch on this context was synchronously
    /// drained on the device by [`LaunchGate::launch`] as a peer-copy epoch.
    ///
    /// Callers that enqueue overlapped host-tier shadow transfers immediately
    /// after a graph launch check this flag so a peer-drained launch (whose
    /// stream is already idle) never triggers unoverlapped background D2H
    /// pre-parks or oversized shadow H2D slices on the decode critical path.
    #[inline]
    pub fn last_launch_peer_drained(&self) -> bool {
        self.copy_order.last_launch_peer_drained.get()
    }

    /// Whether `exec` was registered with peer bindings (`peer_bind == true`),
    /// meaning [`LaunchGate::launch`] will enforce a synchronous `#1236`
    /// `drain_graph()` epoch around it.
    #[inline]
    pub fn is_peer_copy_graph(&self, exec: u64) -> bool {
        self.copy_order.is_peer_exec(exec)
    }

    pub fn register_copy_graph(&self, exec: u64, name: &str, peer: bool, complete: bool) {
        if let (Some(gate), Some(rank)) = (&self.launch_gate, self.launch_rank) {
            if peer {
                self.copy_order.insert_peer_exec(exec);
            }
            if peer || complete {
                gate.note_copy_graph(rank, name, peer);
            }
        }
    }

    pub(super) fn allow_host_copy(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.launch_gate.as_ref().is_some_and(|g| g.copy_faulted()),
            "host DMA refused after a failed peer-copy epoch"
        );
        Ok(())
    }

    pub(super) fn note_host_copy(&self, stream: u64) -> anyhow::Result<()> {
        if self.launch_gate.is_some() {
            self.allow_host_copy()?;
            let mut pending = self.copy_order.pending.borrow_mut();
            if !pending.contains(&stream) {
                pending.push(stream);
            }
        }
        Ok(())
    }

    pub(super) fn wait_copy_stream(&self, stream: u64, gate: &LaunchGate) -> anyhow::Result<()> {
        self.wait_copy_stream_with_prediction(stream, gate, None)
    }

    pub(super) fn wait_copy_stream_for_exec(
        &self,
        exec: u64,
        stream: u64,
        gate: &LaunchGate,
    ) -> anyhow::Result<()> {
        let predicted_us = self.copy_order.wait_predictor.borrow().predict_us(exec);
        let began = std::time::Instant::now();
        let result = self.wait_copy_stream_with_prediction(stream, gate, predicted_us);
        if result.is_ok() {
            let elapsed_us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.copy_order
                .wait_predictor
                .borrow_mut()
                .record_us(exec, elapsed_us);
        }
        result
    }

    fn wait_copy_stream_with_prediction(
        &self,
        stream: u64,
        gate: &LaunchGate,
        predicted_us: Option<u64>,
    ) -> anyhow::Result<()> {
        let bound = gate.copy_timeout;
        let result = crate::stall::poll_within_predicted(
            || {
                // SAFETY: stream is a live handle in this rank's context, or
                // zero for the legacy stream of a pageable HtoD submission.
                let rc = unsafe { sys::cuStreamQuery(stream as sys::CUstream) };
                if rc == sys::CUresult::CUDA_ERROR_NOT_READY {
                    return Ok(false);
                }
                check("cuStreamQuery (peer-copy fence)", rc)?;
                Ok(true)
            },
            bound,
            || gate.is_aborted(),
            predicted_us,
        )
        .and_then(|end| match StreamStall::from_end(end, bound) {
            Some(stall) => Err(stall.into()),
            None => Ok(()),
        });
        if let Err(error) = &result {
            // Mailbox preparation and stream retirement can drain outside
            // LaunchGate::launch; neither may return into a blocking cleanup.
            gate.fail_copy(format!("peer-copy stream {stream:#x} drain: {error}"));
        }
        result
    }

    pub(super) fn drain_host_copies(&self, gate: &LaunchGate) -> anyhow::Result<()> {
        let mut pending = self.copy_order.pending.borrow_mut();
        for &stream in pending.iter() {
            self.wait_copy_stream(stream, gate)?;
        }
        pending.clear();
        Ok(())
    }

    /// A successful full-stream fence covers every previous DMA on this
    /// stream. Do not make the next peer epoch wait for unrelated work queued
    /// after the fence (possibly a mailbox waiting for that very graph).
    pub(super) fn after_stream_sync(&self, stream: u64) {
        if self.launch_gate.is_some() {
            let mut pending = self.copy_order.pending.borrow_mut();
            if let Some(i) = pending.iter().position(|s| *s == stream) {
                pending.swap_remove(i);
            }
        }
        // Capture can submit new copies; retire the old ones before re-entry.
        if let Some(capture) = &self.capture {
            capture.after_sync(self, stream);
        }
    }

    pub(crate) fn retire_copy_stream(&self, stream: u64) -> anyhow::Result<()> {
        let mut pending = self.copy_order.pending.borrow_mut();
        if let Some(i) = pending.iter().position(|s| *s == stream) {
            if let Some(gate) = &self.launch_gate {
                self.wait_copy_stream(stream, gate)?;
            }
            pending.swap_remove(i);
        }
        Ok(())
    }

    /// A captured mailbox (unlike a host-hashed prefetch) needs the graph's
    /// own publication. Drain old DMA *before* inserting its staging-flag
    /// wait; SM loads of the pinned frame can then satisfy the graph's ready
    /// event without issuing host DMA inside the protected interval.
    pub fn prepare_mailbox_copy(&self, graph: &str) -> anyhow::Result<Option<Function>> {
        let Some(gate) = self.launch_gate.as_ref() else {
            return Ok(None);
        };
        if !self.copy_order.sm_cache.borrow_mut().needs_sm(gate, graph) {
            return Ok(None);
        }
        self.drain_host_copies(gate)?;
        if let Some(kernel) = self.copy_order.kernel.get() {
            return Ok(Some(kernel));
        }
        let image = concat!(include_str!("mailbox_copy.ptx"), "\0");
        let module = self.load_module(image.as_bytes())?;
        let kernel = self.function(&module, "ember_mailbox_copy")?;
        let pair_kernel = self.function(&module, "ember_mailbox_copy_pair")?;
        self.copy_order.kernel.set(Some(kernel));
        self.copy_order.pair_kernel.set(Some(pair_kernel));
        Ok(Some(kernel))
    }

    /// Launch `ember_mailbox_copy` using an already-resolved `DEVICEMAP`
    /// device alias (`src_dev`), bypassing the per-context alias cache and
    /// `cuPointerGetAttribute`.
    ///
    /// # Safety
    /// `src_dev` names `len` readable bytes inside a live
    /// [`Pinned::new_mapped`] allocation's `DEVICEMAP` device alias (from
    /// [`Pinned::device_ptr`] plus any in-bounds interior offset). The frame
    /// remains alive through completion and its producer is ordered before
    /// `stream`. `kernel` is the entry from `prepare_mailbox_copy` on this
    /// context, `stream` belongs to it, and `dst` is writable for `len` device
    /// bytes.
    pub unsafe fn upload_mailbox_sm_dev(
        &self,
        kernel: &Function,
        stream: u64,
        dst: u64,
        src_dev: u64,
        len: usize,
    ) -> anyhow::Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.allow_host_copy()?;
        let grid_x = mailbox_copy_grid_x(dst, src_dev, len);
        let mut dst = dst;
        let mut alias = src_dev as sys::CUdeviceptr;
        let mut bytes = len as u64;
        let mut args = [
            (&mut dst as *mut u64).cast(),
            (&mut alias as *mut sys::CUdeviceptr).cast(),
            (&mut bytes as *mut u64).cast(),
        ];
        // SAFETY: `kernel` is the three-u64 entry loaded above. The driver
        // copies argument values at submit; the frame and destination remain
        // valid until the table's existing ready/consumer fences retire them.
        unsafe {
            check(
                "cuLaunchKernel (mailbox copy)",
                sys::cuLaunchKernel(
                    kernel.0,
                    grid_x,
                    1,
                    1,
                    MAILBOX_BLOCK_THREADS as u32,
                    1,
                    1,
                    0,
                    stream as sys::CUstream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
            )
        }
    }

    /// Launch `ember_mailbox_copy_pair` to copy two `DEVICEMAP`-pinned planes
    /// (Engram weights and scales) concurrently in a single SM kernel launch,
    /// avoiding a second `cuLaunchKernel`, intra-stream kernel-drain barrier,
    /// and per-launch alias cache probes.
    ///
    /// Falls back to [`Self::upload_mailbox_sm_dev`] when only one plane is
    /// non-empty, the destination ranges overlap, or `pair_kernel` has not
    /// been loaded by [`Self::prepare_mailbox_copy`].
    ///
    /// # Safety
    /// Both `(src_dev_a, len_a)` and `(src_dev_b, len_b)` name readable byte
    /// ranges inside live [`Pinned::new_mapped`] allocations' `DEVICEMAP`
    /// device aliases, staying valid through stream completion with their
    /// producers ordered before `stream`. `dst_a` and `dst_b` are writable
    /// device ranges of `len_a` and `len_b` bytes on this context. `kernel` is
    /// the entry from `prepare_mailbox_copy` on this context, and `stream`
    /// belongs to it.
    pub unsafe fn upload_mailbox_sm_pair_dev(
        &self,
        kernel: &Function,
        stream: u64,
        dst_a: u64,
        src_dev_a: u64,
        len_a: usize,
        dst_b: u64,
        src_dev_b: u64,
        len_b: usize,
    ) -> anyhow::Result<()> {
        match (len_a, len_b) {
            (0, 0) => return Ok(()),
            (_, 0) => {
                // SAFETY: caller's contract for plane A matches `upload_mailbox_sm_dev`.
                return unsafe {
                    self.upload_mailbox_sm_dev(kernel, stream, dst_a, src_dev_a, len_a)
                };
            }
            (0, _) => {
                // SAFETY: caller's contract for plane B matches `upload_mailbox_sm_dev`.
                return unsafe {
                    self.upload_mailbox_sm_dev(kernel, stream, dst_b, src_dev_b, len_b)
                };
            }
            _ => {}
        }
        let pair_kernel = if device_ranges_overlap(dst_a, len_a, dst_b, len_b) {
            None
        } else {
            self.copy_order.pair_kernel.get()
        };
        let Some(pair_kernel) = pair_kernel else {
            // SAFETY: caller's contract covers both planes independently; the
            // sequential launches preserve A-before-B order if ranges overlap.
            unsafe {
                self.upload_mailbox_sm_dev(kernel, stream, dst_a, src_dev_a, len_a)?;
                return self.upload_mailbox_sm_dev(kernel, stream, dst_b, src_dev_b, len_b);
            }
        };
        self.allow_host_copy()?;
        let (grid_a, grid_b) =
            mailbox_copy_pair_grid(dst_a, src_dev_a, len_a, dst_b, src_dev_b, len_b);
        let grid_total = grid_a + grid_b;
        let mut dst_a = dst_a;
        let mut src_a = src_dev_a as sys::CUdeviceptr;
        let mut bytes_a = len_a as u64;
        let mut dst_b = dst_b;
        let mut src_b = src_dev_b as sys::CUdeviceptr;
        let mut bytes_b = len_b as u64;
        let mut split_cta = grid_a;
        let mut args = [
            (&mut dst_a as *mut u64).cast(),
            (&mut src_a as *mut sys::CUdeviceptr).cast(),
            (&mut bytes_a as *mut u64).cast(),
            (&mut dst_b as *mut u64).cast(),
            (&mut src_b as *mut sys::CUdeviceptr).cast(),
            (&mut bytes_b as *mut u64).cast(),
            (&mut split_cta as *mut u32).cast(),
        ];
        // SAFETY: `pair_kernel` is `ember_mailbox_copy_pair` with the exact
        // `(u64, u64, u64, u64, u64, u64, u32)` signature loaded from
        // `mailbox_copy.ptx`. `grid_a >= 1` and `grid_b >= 1`, so
        // `1 <= split_cta < grid_total`, and `device_ranges_overlap` is false
        // so CTAs on planes A and B write strictly disjoint device ranges.
        // The driver copies argument values at submit; host frames and device
        // destinations remain valid until the table's ready/consumer fences
        // retire them.
        unsafe {
            check(
                "cuLaunchKernel (mailbox copy pair)",
                sys::cuLaunchKernel(
                    pair_kernel.0,
                    grid_total,
                    1,
                    1,
                    MAILBOX_BLOCK_THREADS as u32,
                    1,
                    1,
                    0,
                    stream as sys::CUstream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
            )
        }
    }

    /// # Safety
    /// `src` names `len` bytes inside a live [`Pinned::new_mapped`] allocation
    /// (`CU_MEMHOSTALLOC_DEVICEMAP`); the alias query below returns that
    /// allocation's documented device pointer rather than assuming host and
    /// device VAs match, and the per-context alias cache relies on
    /// [`Pinned::drop`] bumping `mapped_pinned_free_epoch` whenever any
    /// `Pinned::new_mapped` buffer is freed. The frame remains alive through
    /// completion and its producer is ordered before `stream`. `kernel` is the
    /// entry from `prepare_mailbox_copy` on this context, `stream` belongs to
    /// it, and `dst` is writable for `len` device bytes.
    pub unsafe fn upload_mailbox_sm(
        &self,
        kernel: &Function,
        stream: u64,
        dst: u64,
        src: *const u8,
        len: usize,
    ) -> anyhow::Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.allow_host_copy()?;
        let alias = self.copy_order.resolve_mailbox_alias_with(
            src as usize,
            buffers::mapped_pinned_free_epoch,
            || {
                let mut queried: sys::CUdeviceptr = 0;
                // SAFETY: `src` is inside a live `Pinned::new_mapped`
                // (`DEVICEMAP`) allocation (the caller's contract), so
                // querying this interior pointer, including the scales offset,
                // returns the allocation's documented device pointer; never
                // assume CPU and GPU VAs match.
                unsafe {
                    check(
                        "cuPointerGetAttribute (mailbox alias)",
                        sys::cuPointerGetAttribute(
                            (&mut queried as *mut sys::CUdeviceptr).cast(),
                            sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
                            src as sys::CUdeviceptr,
                        ),
                    )?;
                }
                Ok(queried as u64)
            },
        )?;
        // SAFETY: `alias` is the resolved `DEVICEMAP` device pointer for `src`
        // and all other invariants match the caller's contract.
        unsafe { self.upload_mailbox_sm_dev(kernel, stream, dst, alias, len) }
    }
    pub fn copy_htod(&self, dst: u64, src: &[u8]) -> anyhow::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        // A pageable HtoD can return after staging but before DMA.
        self.note_host_copy(0)?;
        // SAFETY: `src` is a live slice for `src.len()` bytes, and
        // `cuMemcpyHtoD_v2` is synchronous: it reads that range during the
        // call and retains neither the pointer nor any borrow. `dst` is a
        // device VA this context mapped (upload callers resolve it from the
        // plan); a stale VA is a driver error, not a host memory access.
        unsafe {
            check(
                "cuMemcpyHtoD",
                sys::cuMemcpyHtoD_v2(dst as sys::CUdeviceptr, src.as_ptr() as *const _, src.len()),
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
        self.note_host_copy(stream)?;
        // SAFETY: `src` is a live slice and `stream` a handle from
        // `stream_create`. The driver may read `src` until the stream is
        // synchronised, so every caller keeps the bytes alive that long:
        // `UploadPipeline` copies from a pinned slot and waits on the slot's
        // stream before refilling it; the serve/mailbox callers stage into a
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

    /// Enqueue `(destination, source offset, byte count)` writes in input order.
    /// As with `copy_htod_async`, keep the pinned source alive and unchanged
    /// until the stream completes, including if a later submission fails.
    pub fn copy_htod_batch_async(
        &self,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> anyhow::Result<()> {
        use crate::htod_batch::{submit_runs, MAX_ENTRIES};
        use std::mem::MaybeUninit;

        // Both NULL and CU_STREAM_LEGACY name the legacy default stream,
        // which the batch API explicitly excludes.
        let native = copies.len() > 1 && stream > 1 && *HTOD_BATCH_AVAILABLE;
        submit_runs(src.len(), copies, native, |run| {
            if let &[(dst, offset, len)] = run {
                return self.copy_htod_async(stream, dst, &src[offset..offset + len]);
            }

            self.note_host_copy(stream)?;
            let mut dsts = [MaybeUninit::uninit(); MAX_ENTRIES];
            let mut srcs = [MaybeUninit::uninit(); MAX_ENTRIES];
            let mut sizes = [MaybeUninit::uninit(); MAX_ENTRIES];
            for (i, &(dst, offset, len)) in run.iter().enumerate() {
                dsts[i].write(dst);
                srcs[i].write(src.as_ptr().wrapping_add(offset) as sys::CUdeviceptr);
                sizes[i].write(len);
            }
            let no_hint = sys::CUmemLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_INVALID,
                __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 { id: 0 },
            };
            let mut attrs = sys::CUmemcpyAttributes {
                srcAccessOrder: sys::CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                srcLocHint: no_hint,
                dstLocHint: no_hint,
                flags: 0,
            };
            let mut first = 0;
            // SAFETY: the first run.len() entries in each array are initialized. One
            // attribute set starts at index zero and covers the entire batch.
            // submit_runs checked the source bounds and disjoint destinations;
            // the arrays are consumed at submit, not by the asynchronous DMA.
            // Never retry: an error need not mean no copies were enqueued.
            unsafe {
                check(
                    "cuMemcpyBatchAsync_v2",
                    sys::cuMemcpyBatchAsync_v2(
                        dsts.as_mut_ptr().cast(),
                        srcs.as_mut_ptr().cast(),
                        sizes.as_mut_ptr().cast(),
                        run.len(),
                        &mut attrs,
                        &mut first,
                        1,
                        stream as sys::CUstream,
                    ),
                )
            }
        })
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
        self.note_host_copy(stream)?;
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

    /// Whether the loaded CUDA driver exposes native `cuMemcpyBatchAsync_v2`.
    pub fn htod_batch_available(&self) -> bool {
        *HTOD_BATCH_AVAILABLE
    }

    /// Enqueue `(destination, raw source pointer, byte count)` HtoD writes in
    /// input order using `cuMemcpyBatchAsync_v2` for multi-entry ascending
    /// disjoint runs on a non-legacy stream (`stream > 1`), falling back to
    /// [`Self::copy_htod_async_raw`] for single-entry runs or legacy streams.
    ///
    /// Mirrors [`Self::copy_htod_batch_async`] for worker-written staging
    /// planes (such as Engram mailbox frames queued behind `cuStreamWaitValue32`)
    /// without forming `&[u8]`. Never retries: an error may leave earlier
    /// copies enqueued.
    ///
    /// # Safety
    /// Every `(dst, src, len)` with `len > 0` must have `src` naming `len`
    /// readable bytes that stay valid until `stream` is synchronised.
    pub unsafe fn copy_htod_batch_async_raw(
        &self,
        stream: u64,
        copies: &[(u64, *const u8, usize)],
    ) -> anyhow::Result<()> {
        use crate::htod_batch_raw::{submit_raw_runs, MAX_ENTRIES};
        use std::mem::MaybeUninit;

        // Both NULL and CU_STREAM_LEGACY name the legacy default stream,
        // which the batch API explicitly excludes.
        let native = copies.len() > 1 && stream > 1 && *HTOD_BATCH_AVAILABLE;
        submit_raw_runs(copies, native, |run| {
            if let &[(dst, src, len)] = run {
                // SAFETY: caller's contract guarantees `src..src+len` stays
                // readable until `stream` drains.
                return unsafe { self.copy_htod_async_raw(stream, dst, src, len) };
            }

            self.note_host_copy(stream)?;
            let mut dsts = [MaybeUninit::uninit(); MAX_ENTRIES];
            let mut srcs = [MaybeUninit::uninit(); MAX_ENTRIES];
            let mut sizes = [MaybeUninit::uninit(); MAX_ENTRIES];
            for (i, &(dst, src, len)) in run.iter().enumerate() {
                dsts[i].write(dst);
                srcs[i].write(src as sys::CUdeviceptr);
                sizes[i].write(len);
            }
            let no_hint = sys::CUmemLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_INVALID,
                __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 { id: 0 },
            };
            let mut attrs = sys::CUmemcpyAttributes {
                srcAccessOrder: sys::CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                srcLocHint: no_hint,
                dstLocHint: no_hint,
                flags: 0,
            };
            let mut first = 0;
            // SAFETY: the first `run.len()` entries in each array are
            // initialized. One attribute set starts at index zero and covers
            // the entire batch. `submit_raw_runs` checked non-null pointers,
            // non-overflowing ranges, and ascending disjoint destinations; the
            // caller guarantees every source span remains valid until `stream`
            // drains. Never retry: an error need not mean no copies were enqueued.
            unsafe {
                check(
                    "cuMemcpyBatchAsync_v2",
                    sys::cuMemcpyBatchAsync_v2(
                        dsts.as_mut_ptr().cast(),
                        srcs.as_mut_ptr().cast(),
                        sizes.as_mut_ptr().cast(),
                        run.len(),
                        &mut attrs,
                        &mut first,
                        1,
                        stream as sys::CUstream,
                    ),
                )
            }
        })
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
        self.allow_host_copy()?;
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
        self.allow_host_copy()?;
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
        self.note_host_copy(stream)?;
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
    /// Enqueue `(destination offset, source device VA, byte count)` DtoH reads
    /// in input order into a pinned host slice. As with `copy_dtoh_async`,
    /// keep the pinned destination alive and untouched until the stream
    /// completes, including if a later submission fails.
    pub fn copy_dtoh_batch_async(
        &self,
        stream: u64,
        dst: &mut [u8],
        copies: &[(usize, u64, usize)],
    ) -> anyhow::Result<()> {
        use crate::htod_batch::{submit_dtoh_runs, MAX_ENTRIES};
        use std::mem::MaybeUninit;

        // Both NULL and CU_STREAM_LEGACY name the legacy default stream,
        // which the batch API explicitly excludes.
        let native = copies.len() > 1 && stream > 1 && *HTOD_BATCH_AVAILABLE;
        submit_dtoh_runs(dst.len(), copies, native, |run| {
            if let &[(offset, src, len)] = run {
                return self.copy_dtoh_async(stream, &mut dst[offset..offset + len], src);
            }

            self.note_host_copy(stream)?;
            let mut dsts = [MaybeUninit::uninit(); MAX_ENTRIES];
            let mut srcs = [MaybeUninit::uninit(); MAX_ENTRIES];
            let mut sizes = [MaybeUninit::uninit(); MAX_ENTRIES];
            let base = dst.as_mut_ptr();
            for (i, &(offset, src, len)) in run.iter().enumerate() {
                dsts[i].write(base.wrapping_add(offset) as sys::CUdeviceptr);
                srcs[i].write(src as sys::CUdeviceptr);
                sizes[i].write(len);
            }
            let no_hint = sys::CUmemLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_INVALID,
                __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 { id: 0 },
            };
            let mut attrs = sys::CUmemcpyAttributes {
                srcAccessOrder: sys::CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                srcLocHint: no_hint,
                dstLocHint: no_hint,
                flags: 0,
            };
            let mut first = 0;
            // SAFETY: the first run.len() entries in each array are initialized.
            // One attribute set starts at index zero and covers the entire
            // batch. submit_dtoh_runs checked the destination bounds and
            // disjoint host offsets; the arrays are consumed at submit, not by
            // the asynchronous DMA. Never retry: an error need not mean no
            // copies were enqueued.
            unsafe {
                check(
                    "cuMemcpyBatchAsync_v2",
                    sys::cuMemcpyBatchAsync_v2(
                        dsts.as_mut_ptr().cast(),
                        srcs.as_mut_ptr().cast(),
                        sizes.as_mut_ptr().cast(),
                        run.len(),
                        &mut attrs,
                        &mut first,
                        1,
                        stream as sys::CUstream,
                    ),
                )
            }
        })
    }

    /// `cuMemcpyDtoHAsync` into a raw host pointer: a row of an allocation
    /// the caller owns for longer than any one borrow (the snapshot overflow
    /// tier's pinned host rows), so no `&mut [u8]` is live across the copy.
    ///
    /// # Safety
    /// `dst` must name `len` writable bytes that stay valid, and that no CPU
    /// code reads or writes, until `stream` is synchronised.
    pub unsafe fn copy_dtoh_async_raw(
        &self,
        stream: u64,
        dst: *mut u8,
        src: u64,
        len: usize,
    ) -> anyhow::Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.note_host_copy(stream)?;
        check(
            "cuMemcpyDtoHAsync",
            sys::cuMemcpyDtoHAsync_v2(
                dst as *mut _,
                src as sys::CUdeviceptr,
                len,
                stream as sys::CUstream,
            ),
        )
    }
    /// Release an instantiated graph. A per-node trace builds and launches
    /// one graph per record, so without this the driver would accumulate
    /// thousands of live executables.
    pub fn graph_exec_destroy(&self, exec: u64) -> anyhow::Result<()> {
        for parent_exec in graph_pair::evict_child(self.instance_id, exec) {
            self.copy_order.remove_exec(parent_exec);
        }
        graph_exec_destroy_raw(exec)?;
        self.copy_order.remove_exec(exec);
        Ok(())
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
        let submit = || {
            let gate_ns = clock.map_or(0, |start| {
                u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });
            let mut events_ok = begin.is_none_or(|e| self.event_record(e, stream).is_ok());
            // SAFETY: both handles are live in this context. This rank is
            // the sole submitter; its peers have passed the launch gate.
            unsafe {
                check(
                    "cuGraphLaunch",
                    sys::cuGraphLaunch(exec as sys::CUgraphExec, stream as sys::CUstream),
                )?;
            }
            events_ok &= end.is_none_or(|e| self.event_record(e, stream).is_ok());
            Ok((gate_ns, events_ok))
        };
        self.copy_order.last_launch_peer_drained.set(false);
        let result = if let (Some(gate), Some(rank)) = (&self.launch_gate, self.launch_rank) {
            let mut peer_drained = false;
            let res = gate.launch(
                rank,
                self.next_launch_identity(graph),
                fingerprint,
                self.copy_order.is_peer_exec(exec),
                || self.drain_host_copies(gate),
                submit,
                || {
                    peer_drained = true;
                    self.wait_copy_stream_for_exec(exec, stream, gate)
                },
            )?;
            self.copy_order.last_launch_peer_drained.set(peer_drained);
            res
        } else {
            submit()?
        };
        if let Some(capture) = &self.capture {
            capture.after_launch(self, stream);
        }
        Ok(result)
    }

    /// Launch a strictly rank-local graph `exec` on `stream` without entering
    /// the multi-rank [`LaunchGate`].
    ///
    /// Used under DP-Attention + EP-MoE for rank-local maintenance and resume
    /// rungs (`init*`, `restore*`, `snapshot*`, `resume*`) that carry
    /// `runtime=None` and touch no peer VRAM or cross-rank collective. Refuses
    /// fail-closed if `exec` was registered with peer bindings (`is_peer_exec`).
    pub fn graph_launch_local_observed(
        &self,
        exec: u64,
        stream: u64,
        begin: Option<u64>,
        end: Option<u64>,
    ) -> anyhow::Result<(u64, bool)> {
        anyhow::ensure!(
            !self.copy_order.is_peer_exec(exec),
            "rank-local graph launch refused for peer-copy graph exec"
        );
        self.copy_order.last_launch_peer_drained.set(false);
        if let Some(capture) = &self.capture {
            capture.before_launch(self, exec, stream);
        }
        let mut events_ok = begin.is_none_or(|e| self.event_record(e, stream).is_ok());
        // SAFETY: both handles are live in this context, and `!is_peer_exec`
        // guarantees this graph binds no peer memory and enters no collective.
        unsafe {
            check(
                "cuGraphLaunch",
                sys::cuGraphLaunch(exec as sys::CUgraphExec, stream as sys::CUstream),
            )?;
        }
        events_ok &= end.is_none_or(|e| self.event_record(e, stream).is_ok());
        if let Some(capture) = &self.capture {
            capture.after_launch(self, stream);
        }
        Ok((0, events_ok))
    }

    /// Enter and leave the world [`LaunchGate`] with `graph`'s launch identity
    /// and `exec`'s peer-copy flag without recording events, capture hooks, or
    /// calling `cuGraphLaunch`.
    ///
    /// Entry 1 of the peer-safe two-entry chained narrow-split pair protocol
    /// (`B7-60`): every eligible rank advances the proposal gate ordinal and
    /// drains pre-gate host DMA identically, while deferring GPU submission to
    /// Entry 2 so no peer rank can wait on an unsubmitted collective.
    pub fn graph_launch_gate_placeholder(
        &self,
        exec: u64,
        stream: u64,
        graph: &str,
        fingerprint: BatchFingerprint,
    ) -> anyhow::Result<()> {
        self.copy_order.last_launch_peer_drained.set(false);
        if let (Some(gate), Some(rank)) = (&self.launch_gate, self.launch_rank) {
            let mut peer_drained = false;
            gate.launch(
                rank,
                self.next_launch_identity(graph),
                fingerprint,
                self.copy_order.is_peer_exec(exec),
                || self.drain_host_copies(gate),
                || Ok(()),
                || {
                    peer_drained = true;
                    self.wait_copy_stream_for_exec(exec, stream, gate)
                },
            )?;
            self.copy_order.last_launch_peer_drained.set(peer_drained);
        }
        Ok(())
    }

    /// Launch one fused parent executable (`execs = &[parent]`) or both child
    /// executables in order (`execs = &[prop, verify]`) inside a single
    /// [`LaunchGate`] entry and optional `(begin, end)` event window.
    ///
    /// Computes `peer = execs.iter().any(is_peer_exec)` uniformly across fused
    /// and fallback ranks and records in `*submitted_count` how many
    /// `cuGraphLaunch` calls succeeded before any error so callers can
    /// distinguish first-launch failure (abort delivery) from partial
    /// second-launch failure (drain armed proposal ticket on stream per `#3042`).
    pub fn graph_launch_pair_observed(
        &self,
        execs: &[u64],
        stream: u64,
        graph: &str,
        fingerprint: BatchFingerprint,
        begin: Option<u64>,
        end: Option<u64>,
        submitted_count: &mut usize,
    ) -> anyhow::Result<(u64, bool)> {
        *submitted_count = 0;
        anyhow::ensure!(
            !execs.is_empty(),
            "graph_launch_pair_observed requires at least one exec"
        );
        let peer = execs.iter().any(|&exec| self.copy_order.is_peer_exec(exec));
        let drain_exec = *execs.last().expect("non-empty execs");
        // Capture before the gate (matching `graph_launch_shaped_observed`):
        // every rank snapshots inputs before peers are released to launch.
        if let Some(capture) = &self.capture {
            capture.before_launch(self, execs[0], stream);
        }
        let clock = begin.is_some().then(std::time::Instant::now);
        let mut submit = || {
            let gate_ns = clock.map_or(0, |start| {
                u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });
            let mut events_ok = begin.is_none_or(|e| self.event_record(e, stream).is_ok());
            for &exec in execs {
                // SAFETY: `exec` and `stream` are live handles in this context.
                // This rank is the sole submitter; its peers have passed the
                // launch gate.
                unsafe {
                    check(
                        "cuGraphLaunch",
                        sys::cuGraphLaunch(exec as sys::CUgraphExec, stream as sys::CUstream),
                    )?;
                }
                *submitted_count += 1;
            }
            events_ok &= end.is_none_or(|e| self.event_record(e, stream).is_ok());
            Ok((gate_ns, events_ok))
        };
        self.copy_order.last_launch_peer_drained.set(false);
        let result = if let (Some(gate), Some(rank)) = (&self.launch_gate, self.launch_rank) {
            let mut peer_drained = false;
            let res = gate.launch(
                rank,
                self.next_launch_identity(graph),
                fingerprint,
                peer,
                || self.drain_host_copies(gate),
                submit,
                || {
                    peer_drained = true;
                    self.wait_copy_stream_for_exec(drain_exec, stream, gate)
                },
            )?;
            self.copy_order.last_launch_peer_drained.set(peer_drained);
            res
        } else {
            submit()?
        };
        if let Some(capture) = &self.capture {
            capture.after_launch(self, stream);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mailbox_copy_grid_sizes_aligned_vectors_without_overlaunch() {
        let aligned_dst = 0x7f00_0000_0000u64;
        let aligned_src = 0x7f00_1000_0000u64;
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 0), 0);
        // C=1 scales (384 B) and C=1 dense weights (1,536 B): 1 CTA.
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 1), 1);
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 384), 1);
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 1_536), 1);
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 4_096), 1);
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 4_097), 2);
        // C=1 spec w=8 weights (12,288 B): 3 CTAs (was 48).
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 12_288), 3);
        // C=4 spec w=8 weights (49,152 B): 12 CTAs (was 128).
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 49_152), 12);
        // C=8 spec w=8 weights (98,304 B): 24 CTAs (was 128).
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 98_304), 24);
        // C=16..32 and prefill cap at 32 CTAs (leaving SMs free for compute).
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 196_608), 32);
        assert_eq!(mailbox_copy_grid_x(aligned_dst, aligned_src, 393_216), 32);
        assert_eq!(
            mailbox_copy_grid_x(aligned_dst, aligned_src, 52_428_800),
            32
        );

        // Unaligned pointers fall back to byte-stride grid sizing.
        assert_eq!(mailbox_copy_grid_x(aligned_dst + 8, aligned_src, 384), 2);
        assert_eq!(
            mailbox_copy_grid_x(aligned_dst, aligned_src + 1, 12_288),
            48
        );
        assert_eq!(
            mailbox_copy_grid_x(aligned_dst + 4, aligned_src, 52_428_800),
            128
        );
    }

    #[test]
    fn copy_order_peer_exec_guard_distinguishes_peer_and_local_execs() {
        let order = CopyOrder::default();
        let peer_exec = 0x1001u64;
        let local_exec = 0x2002u64;
        assert!(!order.is_peer_exec(peer_exec));
        assert!(!order.is_peer_exec(local_exec));
        order.insert_peer_exec(peer_exec);
        assert!(
            order.is_peer_exec(peer_exec),
            "peer-copy exec must be rejected by graph_launch_local_observed"
        );
        assert!(
            !order.is_peer_exec(local_exec),
            "strictly rank-local exec must remain permitted for graph_launch_local_observed"
        );
        order.remove_exec(peer_exec);
        assert!(!order.is_peer_exec(peer_exec));

        // Exercise the fail-closed `ensure!` inside `Cuda::graph_launch_local_observed`
        // directly: a registered peer-copy exec must error before touching CUDA.
        let cuda = std::mem::ManuallyDrop::new(Cuda {
            device: 0,
            ctx: std::ptr::null_mut(),
            index: 0,
            instance_id: 0,
            owned: false,
            peer_devices: Vec::new(),
            launch_gate: None,
            copy_order: CopyOrder::default(),
            launch_rank: None,
            launch_generation: std::cell::Cell::new(0),
            launch_ordinal: std::cell::Cell::new(0),
            capture: None,
            param_widths: Mutex::new(std::collections::HashMap::new()),
            serial_build: Mutex::new(None),
        });
        cuda.copy_order.insert_peer_exec(peer_exec);
        let err = cuda
            .graph_launch_local_observed(peer_exec, 0, None, None)
            .expect_err("peer-copy exec must be refused by graph_launch_local_observed");
        assert!(
            err.to_string()
                .contains("rank-local graph launch refused for peer-copy graph exec"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn mailbox_alias_cache_hits_evicts_and_invalidates_on_epoch_bump() {
        let mut cache = MailboxAliasCache::default();
        // Fill all 16 slots at even epoch 0 (covers 2 tables x 2 frames x 2 planes + prefetch).
        for i in 0..MAILBOX_ALIAS_SLOTS {
            let host = 0x1000_0000 + i * 0x1000;
            let alias = 0x2000_0000 + (i as u64) * 0x1000;
            assert_eq!(cache.lookup(0, host), None);
            cache.insert(0, host, alias);
            assert_eq!(cache.lookup(0, host), Some(alias));
        }
        // Round-robin eviction replaces slot 0 without losing slots 1..15.
        let extra_host = 0x9000_0000usize;
        let extra_alias = 0xA000_0000u64;
        cache.insert(0, extra_host, extra_alias);
        assert_eq!(cache.lookup(0, extra_host), Some(extra_alias));
        assert_eq!(cache.lookup(0, 0x1000_0000), None);
        assert_eq!(cache.lookup(0, 0x1000_1000), Some(0x2000_1000));

        // Odd epoch (mid-drop) refuses hits and inserts and clears prior entries.
        assert_eq!(cache.lookup(1, extra_host), None);
        cache.insert(1, extra_host, extra_alias);
        assert_eq!(cache.lookup(2, extra_host), None);

        // Even epoch bump invalidates stale mappings after a Pinned::drop.
        cache.insert(2, 0x3000_0000, 0x4000_0000);
        assert_eq!(cache.lookup(2, 0x3000_0000), Some(0x4000_0000));
        assert_eq!(cache.lookup(4, 0x3000_0000), None);
    }

    #[test]
    fn copy_order_resolve_mailbox_alias_handles_miss_hit_and_epoch_races() {
        let order = CopyOrder::default();
        let epoch = Cell::new(0u64);
        let queries = Cell::new(0usize);

        // First call at even epoch 0 misses, queries, and inserts via RefCell
        // without re-borrowing `alias_cache` (regression test for edition-2021
        // `if let` scrutinee drop order).
        let a1 = order
            .resolve_mailbox_alias_with(
                0x1000_0000,
                || epoch.get(),
                || {
                    queries.set(queries.get() + 1);
                    Ok(0x2000_0000)
                },
            )
            .expect("first miss resolves");
        assert_eq!(a1, 0x2000_0000);
        assert_eq!(queries.get(), 1);

        // Second call at same epoch hits cache without invoking query.
        let a2 = order
            .resolve_mailbox_alias_with(
                0x1000_0000,
                || epoch.get(),
                || {
                    queries.set(queries.get() + 1);
                    Ok(0x9999_9999)
                },
            )
            .expect("cached hit resolves");
        assert_eq!(a2, 0x2000_0000);
        assert_eq!(queries.get(), 1);

        // Odd epoch (mid-drop) bypasses cache and does not insert.
        epoch.set(1);
        let a3 = order
            .resolve_mailbox_alias_with(
                0x1000_0000,
                || epoch.get(),
                || {
                    queries.set(queries.get() + 1);
                    Ok(0x3000_0000)
                },
            )
            .expect("odd epoch queries");
        assert_eq!(a3, 0x3000_0000);
        assert_eq!(queries.get(), 2);

        // Epoch changing mid-query returns the queried value without caching it.
        epoch.set(2);
        let a4 = order
            .resolve_mailbox_alias_with(
                0x1000_0000,
                || epoch.get(),
                || {
                    queries.set(queries.get() + 1);
                    epoch.set(4);
                    Ok(0x4000_0000)
                },
            )
            .expect("raced query resolves");
        assert_eq!(a4, 0x4000_0000);
        assert_eq!(queries.get(), 3);

        // Next lookup at epoch 4 misses and caches the fresh mapping.
        let a5 = order
            .resolve_mailbox_alias_with(
                0x1000_0000,
                || epoch.get(),
                || {
                    queries.set(queries.get() + 1);
                    Ok(0x5000_0000)
                },
            )
            .expect("fresh epoch resolves");
        assert_eq!(a5, 0x5000_0000);
        assert_eq!(queries.get(), 4);

        let a6 = order
            .resolve_mailbox_alias_with(
                0x1000_0000,
                || epoch.get(),
                || {
                    queries.set(queries.get() + 1);
                    Ok(0x9999_9999)
                },
            )
            .expect("fresh epoch hits");
        assert_eq!(a6, 0x5000_0000);
        assert_eq!(queries.get(), 4);
    }

    #[test]
    fn mailbox_copy_ptx_algorithm_copies_every_byte_once_across_sizes_and_alignments() {
        // Software mirror of `ember_mailbox_copy` in `mailbox_copy.ptx`
        // verifying that the 4x/2x/1x vector + byte-remainder grid-stride
        // indexing writes every byte in `0..len` exactly once with zero OOB
        // writes for both aligned and unaligned addresses.
        let ptx = include_str!("mailbox_copy.ptx");
        assert!(ptx.contains("ld.global.cs.v4.u32"));
        assert!(ptx.contains("st.global.v4.u32"));
        assert!(ptx.contains("vec4:"));
        assert!(ptx.contains("vec2:"));
        assert!(ptx.contains("vec1:"));

        let sizes = [
            0usize, 1, 7, 15, 16, 17, 31, 32, 384, 391, 1_536, 4_096, 4_111, 12_288, 49_152,
            131_072, 199_984, 200_000, 393_216, 524_288, 600_013,
        ];
        for (dst_off, src_off) in [(0u64, 0u64), (8, 0), (0, 1)] {
            for &len in &sizes {
                let src: Vec<u8> = (0..len)
                    .map(|i| ((i.wrapping_mul(31) ^ (i >> 5)) & 0xff) as u8)
                    .collect();
                let mut dst = vec![0u8; len];
                let mut writes = vec![0u8; len];
                let dst_addr = 0x1000_0000u64 + dst_off;
                let src_addr = 0x2000_0000u64 + src_off;
                let grid_x = mailbox_copy_grid_x(dst_addr, src_addr, len) as usize;
                let total_threads = grid_x * MAILBOX_BLOCK_THREADS;
                if len == 0 {
                    assert_eq!(grid_x, 0);
                    continue;
                }
                let aligned = ((src_addr | dst_addr) & 15) == 0;
                let stride = total_threads;
                let tail = len & !15usize;
                let s1 = stride * 16;
                let s2 = s1 * 2;
                let s3 = s1 + s2;
                let s4 = s1 * 4;
                for tid in 0..total_threads {
                    if aligned {
                        let mut off = tid * 16;
                        while off + s3 < tail {
                            for k in 0..4 {
                                let at = off + k * s1;
                                dst[at..at + 16].copy_from_slice(&src[at..at + 16]);
                                for w in &mut writes[at..at + 16] {
                                    *w += 1;
                                }
                            }
                            off += s4;
                        }
                        if off + s1 < tail {
                            for k in 0..2 {
                                let at = off + k * s1;
                                dst[at..at + 16].copy_from_slice(&src[at..at + 16]);
                                for w in &mut writes[at..at + 16] {
                                    *w += 1;
                                }
                            }
                            off += s2;
                        }
                        while off < tail {
                            dst[off..off + 16].copy_from_slice(&src[off..off + 16]);
                            for w in &mut writes[off..off + 16] {
                                *w += 1;
                            }
                            off += s1;
                        }
                        let mut i = tail + tid;
                        while i < len {
                            dst[i] = src[i];
                            writes[i] += 1;
                            i += stride;
                        }
                    } else {
                        let mut i = tid;
                        while i < len {
                            dst[i] = src[i];
                            writes[i] += 1;
                            i += stride;
                        }
                    }
                }
                assert_eq!(
                    dst, src,
                    "copy mismatch len={len} dst_off={dst_off} src_off={src_off}"
                );
                assert!(
                    writes.iter().all(|&c| c == 1),
                    "each byte must be written exactly once (len={len} dst_off={dst_off} src_off={src_off})"
                );
            }
        }
    }

    #[test]
    fn mailbox_copy_pair_grid_and_overlap_checks() {
        let a_dst = 0x7f00_0000_0000u64;
        let a_src = 0x7f00_1000_0000u64;
        let b_dst = 0x7f00_2000_0000u64;
        let b_src = 0x7f00_1004_0000u64;

        // C=1 spec w=8 DSV41: weights 12,288 B (3 CTAs) + scales 384 B (1 CTA) -> 4 total.
        assert_eq!(
            mailbox_copy_pair_grid(a_dst, a_src, 12_288, b_dst, b_src, 384),
            (3, 1)
        );
        // C=4 spec w=8: weights 49,152 B (12 CTAs) + scales 1,536 B (1 CTA) -> 13 total.
        assert_eq!(
            mailbox_copy_pair_grid(a_dst, a_src, 49_152, b_dst, b_src, 1_536),
            (12, 1)
        );
        // C=32 spec w=8: weights 393,216 B (32 CTAs) + scales 12,288 B (3 CTAs) -> 35 total.
        assert_eq!(
            mailbox_copy_pair_grid(a_dst, a_src, 393_216, b_dst, b_src, 12_288),
            (32, 3)
        );
        // Mixed alignment: aligned plane A + unaligned plane B size independently.
        assert_eq!(
            mailbox_copy_pair_grid(a_dst, a_src, 12_288, b_dst + 8, b_src, 384),
            (3, 2)
        );

        assert!(!device_ranges_overlap(0x1000, 256, 0x1100, 256));
        assert!(!device_ranges_overlap(0x1100, 256, 0x1000, 256));
        assert!(!device_ranges_overlap(0x1000, 0, 0x1000, 256));
        assert!(device_ranges_overlap(0x1000, 257, 0x1100, 256));
        assert!(device_ranges_overlap(0x1080, 64, 0x1000, 256));
    }

    #[test]
    fn mailbox_copy_pair_ptx_algorithm_copies_both_planes_once_across_mixed_sizes_and_alignments() {
        // Software mirror of `ember_mailbox_copy_pair` in `mailbox_copy.ptx`
        // verifying that CTAs `0..split_cta` copy plane A and CTAs
        // `split_cta..nctaid.x` copy plane B with exact single-write coverage
        // and zero OOB writes across aligned, unaligned, and mixed-alignment
        // pairs.
        let ptx = include_str!("mailbox_copy.ptx");
        assert!(ptx.contains(".visible .entry ember_mailbox_copy_pair("));
        assert!(ptx.contains(".param .u32 split_cta"));
        assert!(ptx.contains("plane_a:"));

        let pairs = [
            (1usize, 1usize),
            (15, 17),
            (16, 384),
            (1_536, 48),
            (12_288, 384),
            (49_152, 1_536),
            (199_984, 6_253),
            (393_216, 12_288),
            (524_291, 16_399),
        ];
        let alignments = [
            (0u64, 0u64, 0u64, 0u64),
            (0, 0, 8, 0),
            (0, 1, 0, 0),
            (4, 0, 0, 3),
        ];
        for (a_dst_off, a_src_off, b_dst_off, b_src_off) in alignments {
            for &(len_a, len_b) in &pairs {
                let src_a: Vec<u8> = (0..len_a)
                    .map(|i| ((i.wrapping_mul(31) ^ (i >> 5) ^ 0x5a) & 0xff) as u8)
                    .collect();
                let src_b: Vec<u8> = (0..len_b)
                    .map(|i| ((i.wrapping_mul(73) ^ (i >> 3) ^ 0xa5) & 0xff) as u8)
                    .collect();
                let mut dst_a = vec![0u8; len_a];
                let mut dst_b = vec![0u8; len_b];
                let mut writes_a = vec![0u8; len_a];
                let mut writes_b = vec![0u8; len_b];

                let dst_a_addr = 0x1000_0000u64 + a_dst_off;
                let src_a_addr = 0x2000_0000u64 + a_src_off;
                let dst_b_addr = 0x3000_0000u64 + b_dst_off;
                let src_b_addr = 0x4000_0000u64 + b_src_off;

                let (split_cta, grid_b) = mailbox_copy_pair_grid(
                    dst_a_addr, src_a_addr, len_a, dst_b_addr, src_b_addr, len_b,
                );
                assert!(split_cta >= 1 && grid_b >= 1);
                let nctaid_x = split_cta + grid_b;

                for cta_x in 0..nctaid_x {
                    let is_a = cta_x < split_cta;
                    let (local_cta, local_ncta, dst_addr, src_addr, src, dst, writes) = if is_a {
                        (
                            cta_x as usize,
                            split_cta as usize,
                            dst_a_addr,
                            src_a_addr,
                            &src_a,
                            &mut dst_a,
                            &mut writes_a,
                        )
                    } else {
                        (
                            (cta_x - split_cta) as usize,
                            (nctaid_x - split_cta) as usize,
                            dst_b_addr,
                            src_b_addr,
                            &src_b,
                            &mut dst_b,
                            &mut writes_b,
                        )
                    };
                    let len = src.len();
                    let aligned = ((src_addr | dst_addr) & 15) == 0;
                    let stride = local_ncta * MAILBOX_BLOCK_THREADS;
                    let tail = len & !15usize;
                    let s1 = stride * 16;
                    let s2 = s1 * 2;
                    let s3 = s1 + s2;
                    let s4 = s1 * 4;
                    for thread_x in 0..MAILBOX_BLOCK_THREADS {
                        let tid = local_cta * MAILBOX_BLOCK_THREADS + thread_x;
                        if aligned {
                            let mut off = tid * 16;
                            while off + s3 < tail {
                                for k in 0..4 {
                                    let at = off + k * s1;
                                    dst[at..at + 16].copy_from_slice(&src[at..at + 16]);
                                    for w in &mut writes[at..at + 16] {
                                        *w += 1;
                                    }
                                }
                                off += s4;
                            }
                            if off + s1 < tail {
                                for k in 0..2 {
                                    let at = off + k * s1;
                                    dst[at..at + 16].copy_from_slice(&src[at..at + 16]);
                                    for w in &mut writes[at..at + 16] {
                                        *w += 1;
                                    }
                                }
                                off += s2;
                            }
                            while off < tail {
                                dst[off..off + 16].copy_from_slice(&src[off..off + 16]);
                                for w in &mut writes[off..off + 16] {
                                    *w += 1;
                                }
                                off += s1;
                            }
                            let mut i = tail + tid;
                            while i < len {
                                dst[i] = src[i];
                                writes[i] += 1;
                                i += stride;
                            }
                        } else {
                            let mut i = tid;
                            while i < len {
                                dst[i] = src[i];
                                writes[i] += 1;
                                i += stride;
                            }
                        }
                    }
                }
                assert_eq!(dst_a, src_a, "plane A mismatch len_a={len_a}");
                assert_eq!(dst_b, src_b, "plane B mismatch len_b={len_b}");
                assert!(
                    writes_a.iter().all(|&c| c == 1),
                    "plane A byte write count != 1 (len_a={len_a})"
                );
                assert!(
                    writes_b.iter().all(|&c| c == 1),
                    "plane B byte write count != 1 (len_b={len_b})"
                );
            }
        }
    }

    #[test]
    fn copy_order_peer_exec_fast_cache_tracks_insert_hit_and_destroy() {
        let order = CopyOrder::default();
        assert!(!order.is_peer_exec(0x100));
        assert!(!order.is_peer_exec(0x200));

        // Insert peer exec: hit on peer, negative cache hit on non-peer.
        order.insert_peer_exec(0x100);
        assert!(order.is_peer_exec(0x100));
        assert!(order.is_peer_exec(0x100));
        assert!(!order.is_peer_exec(0x200));
        assert!(!order.is_peer_exec(0x200));

        // Insert previously negative-cached exec: cache must immediately flip to true.
        order.insert_peer_exec(0x200);
        assert!(order.is_peer_exec(0x200));
        assert!(order.is_peer_exec(0x100));

        // Destroy one exec: removed exec returns false while remaining stays true.
        order.remove_exec(0x100);
        assert!(!order.is_peer_exec(0x100));
        assert!(order.is_peer_exec(0x200));

        // Destroy last exec: empty fast flag clears.
        order.remove_exec(0x200);
        assert!(!order.is_peer_exec(0x200));
        assert!(!order.has_peer_execs.get());
    }

    #[test]
    fn copy_order_tracks_peer_drained_flag_and_gates_copy_streams_after_fault() {
        let gate = crate::LaunchGate::new(2, std::time::Duration::from_secs(5));
        let cuda = std::mem::ManuallyDrop::new(Cuda {
            device: 0,
            ctx: std::ptr::null_mut(),
            index: 0,
            instance_id: 0,
            owned: false,
            peer_devices: Vec::new(),
            launch_gate: Some(std::sync::Arc::clone(&gate)),
            copy_order: CopyOrder::default(),
            launch_rank: Some(0),
            launch_generation: std::cell::Cell::new(0),
            launch_ordinal: std::cell::Cell::new(0),
            capture: None,
            param_widths: Mutex::new(std::collections::HashMap::new()),
            serial_build: Mutex::new(None),
        });
        assert!(!cuda.last_launch_peer_drained());
        cuda.copy_order.last_launch_peer_drained.set(true);
        assert!(cuda.last_launch_peer_drained());
        cuda.copy_order.last_launch_peer_drained.set(false);
        assert!(!cuda.last_launch_peer_drained());

        // Healthy gate records Copy Engine streams (including dual-mode
        // `p2p_stream` via `copy_peer_async`) once without duplicates.
        cuda.note_host_copy(0x500).expect("healthy stream noted");
        cuda.note_host_copy(0x500).expect("duplicate stream deduped");
        assert_eq!(*cuda.copy_order.pending.borrow(), vec![0x500]);

        // A completed stream can immediately queue a graph-dependent wait.
        // The next peer epoch must not probe that wait as outstanding DMA.
        cuda.note_host_copy(0x600).unwrap();
        cuda.after_stream_sync(0x500);
        assert_eq!(*cuda.copy_order.pending.borrow(), [0x600]);
        cuda.after_stream_sync(0x600);
        assert!(cuda.copy_order.pending.borrow().is_empty());
        cuda.note_host_copy(0x500).unwrap();
        assert_eq!(*cuda.copy_order.pending.borrow(), [0x500]);

        // Once the gate records a peer-copy fault, both `allow_host_copy` and
        // `note_host_copy` fail closed without recording new streams.
        gate.fail_copy("injected peer-copy fault".into());
        assert!(cuda.allow_host_copy().is_err());
        let err = cuda
            .note_host_copy(0x600)
            .expect_err("faulted gate must refuse further Copy Engine streams");
        assert!(
            err.to_string()
                .contains("host DMA refused after a failed peer-copy epoch"),
            "unexpected error: {err:#}"
        );
        assert_eq!(*cuda.copy_order.pending.borrow(), vec![0x500]);
    }
}
