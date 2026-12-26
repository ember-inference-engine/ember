//! Write-combined pinned host staging for SA tail Phase-2 H2D uploads
//! (`sa_extension_drafts`, `sa_extension_lengths`, `speculative_prefix_limits`).
//!
//! Previously, `upload_sa_bytes` submitted `cuMemcpyHtoDAsync` /
//! `cuMemcpyBatchAsync` directly from `SaTailRuntime::h2d_pack_scratch`, a
//! pageable `Vec<u8>`. Passing pageable host memory to async CUDA copies forces
//! synchronous driver bounce-staging inside the exposed Phase-1 -> Phase-2
//! midpoint GPU idle bubble and violates `ember_cuda::Cuda`'s pinned-lifetime
//! contract if Phase 2 fails or shuts down before `stream_sync`.
//!
//! [`PinnedSaStaging`] mirrors `PinnedMaskStaging`: it opportunistically
//! pre-allocates one tiny write-combined pinned host slab at boot
//! (`max_batch * (ext_depth + 2) * 4` bytes, ~12 KiB on Export #1 `256x10`),
//! orders WC stores with `sfence` before submitting async single/batch DMA on
//! `self.stream`, tracks in-flight stream ownership so reuse/drop always syncs
//! or leaks cleanly on unproven shutdowns, and falls back to synchronous
//! `copy_htod` (never async DMA from pageable memory) when `stream == 0` or
//! pinned allocation is unavailable.

use std::rc::Rc;

use anyhow::{Context, Result};
use ember_cuda::{Cuda, Pinned};

use crate::session::sa_extension::SaExtensionBuffers;

/// Minimum pinned staging slab size (4 KiB — one OS page) to avoid tiny
/// repeated reallocations across small batch/depth configurations.
const MIN_PINNED_SA_BYTES: usize = 4096;

/// Maximum contiguous triggered SA draft row runs emitted individually before
/// collapsing into one bounding draft span (`16` draft runs + `lengths` +
/// `prefix_limits` = `18 <= ember_cuda::BATCH_COPY_MAX_ENTRIES = 256`).
pub(crate) const MAX_SA_SPARSE_RUNS: usize = 16;

/// Stack descriptor capacity for one sparse SA Phase-2 direct WC batch upload.
pub(crate) const MAX_SA_SPARSE_COPIES: usize = MAX_SA_SPARSE_RUNS + 2;

#[inline]
fn wc_sfence(is_writecombined: bool) {
    #[cfg(target_arch = "x86_64")]
    if is_writecombined {
        // SAFETY: `_mm_sfence` is part of SSE1, guaranteed present on every
        // `x86_64` target, and orders prior write-combined stores before the
        // subsequent async PCIe DMA submission.
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = is_writecombined;
}

/// Exact worst-case contiguous staging bytes for one SA Phase-2 upload
/// (`sa_extension_drafts: int32[B, E]` + `sa_extension_lengths: int32[B]` +
/// `speculative_prefix_limits: int32[B]`).
#[inline]
pub(crate) fn sa_staging_capacity_bytes(buffers: SaExtensionBuffers) -> usize {
    buffers
        .max_batch
        .saturating_mul(buffers.ext_depth.saturating_add(2))
        .saturating_mul(std::mem::size_of::<i32>())
}

enum SlabBacking {
    Pinned(Pinned),
    #[cfg(test)]
    Mock(Vec<u8>),
}

impl SlabBacking {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Pinned(p) => p.len(),
            #[cfg(test)]
            Self::Mock(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(p) => p.as_slice(),
            #[cfg(test)]
            Self::Mock(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(p) => p.as_mut_slice(),
            #[cfg(test)]
            Self::Mock(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    fn is_writecombined(&self) -> bool {
        match self {
            Self::Pinned(p) => p.is_writecombined(),
            #[cfg(test)]
            Self::Mock(_) => false,
        }
    }
}

trait SaH2dOps {
    fn alloc_slab(&mut self, bytes: usize) -> Option<SlabBacking>;
    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()>;
    fn copy_htod_batch_async(
        &mut self,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()>;
    fn copy_htod_sync(&mut self, dst: u64, src: &[u8]) -> Result<()>;
    fn stream_sync(&mut self, stream: u64) -> Result<()>;
    fn on_leak(&mut self, backing: SlabBacking) {
        std::mem::forget(backing);
    }
}

struct CudaSaH2dOps<'a> {
    cuda: &'a Cuda,
}

impl SaH2dOps for CudaSaH2dOps<'_> {
    fn alloc_slab(&mut self, bytes: usize) -> Option<SlabBacking> {
        Pinned::new_writecombined(bytes)
            .or_else(|_| Pinned::new(bytes))
            .ok()
            .map(SlabBacking::Pinned)
    }

    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()> {
        self.cuda.copy_htod_async(stream, dst, src)
    }

    fn copy_htod_batch_async(
        &mut self,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()> {
        self.cuda.copy_htod_batch_async(stream, src, copies)
    }

    fn copy_htod_sync(&mut self, dst: u64, src: &[u8]) -> Result<()> {
        self.cuda.copy_htod(dst, src)
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        self.cuda.stream_sync(stream)
    }
}

/// Persistent write-combined pinned host staging buffer for SA tail Phase-2
/// H2D uploads across both Wide DP4-EP4 and Narrow TP4 split rounds.
#[derive(Default)]
pub(crate) struct PinnedSaStaging {
    buf: Option<SlabBacking>,
    failed: bool,
    last_upload: Option<(Option<Rc<Cuda>>, u64)>,
}

impl Drop for PinnedSaStaging {
    fn drop(&mut self) {
        self.drain_or_leak_inflight(crate::serve::shutdown::requested());
    }
}

impl PinnedSaStaging {
    /// Construct and opportunistically pre-allocate pinned staging at boot
    /// when `buffers` is present so round 0 avoids a mid-step `cuMemHostAlloc`
    /// global CUDA sync stall. Strict Class-A non-SA isolation: allocates 0 B
    /// when `buffers` is `None`. Non-poisoning on error (e.g. CPU tests without
    /// a CUDA context).
    pub(crate) fn for_boot(buffers: Option<SaExtensionBuffers>) -> Self {
        let mut staging = Self::default();
        if let Some(bufs) = buffers {
            staging.try_preallocate(bufs);
        }
        staging
    }

    /// Non-poisoning boot-time pre-allocation.
    pub(crate) fn try_preallocate(&mut self, buffers: SaExtensionBuffers) {
        if self.buf.is_some() || self.failed {
            return;
        }
        let want = sa_staging_capacity_bytes(buffers).max(MIN_PINNED_SA_BYTES);
        if let Ok(pinned) = Pinned::new_writecombined(want).or_else(|_| Pinned::new(want)) {
            self.buf = Some(SlabBacking::Pinned(pinned));
        }
    }

    /// Record that the stream carrying the most recent SA H2D upload has been
    /// synchronized, clearing in-flight ownership so the next round reuses the
    /// pinned slab with zero extra sync and `Drop` performs zero work.
    #[inline]
    pub(crate) fn mark_synced(&mut self) {
        self.last_upload = None;
    }

    /// Drain any in-flight SA H2D upload on error/shutdown:
    /// - If `shutdown` is false and `stream_sync` succeeds, retains the pinned
    ///   slab cleanly for future rounds.
    /// - If `shutdown` is true or `stream_sync` fails, leaks the pinned slab
    ///   (`std::mem::forget`) so an unproven GPU stream can never read freed
    ///   host memory.
    pub(crate) fn drain_or_leak_inflight(&mut self, shutdown: bool) {
        let Some((cuda_opt, stream)) = self.last_upload.take() else {
            return;
        };
        let sync_ok = if shutdown {
            false
        } else if let Some(cuda) = cuda_opt {
            cuda.stream_sync(stream).is_ok()
        } else {
            true
        };
        if !sync_ok {
            if let Some(backing) = self.buf.take() {
                std::mem::forget(backing);
            }
        }
    }

    fn drain_or_leak_with(&mut self, ops: &mut impl SaH2dOps, shutdown: bool) {
        let Some((_, stream)) = self.last_upload.take() else {
            return;
        };
        if shutdown || ops.stream_sync(stream).is_err() {
            if let Some(backing) = self.buf.take() {
                ops.on_leak(backing);
            }
        }
    }

    fn ensure_slab_for(
        &mut self,
        ops: &mut impl SaH2dOps,
        want_bytes: usize,
    ) -> Option<&mut SlabBacking> {
        let need_alloc = match self.buf.as_ref() {
            Some(p) => p.len() < want_bytes,
            None => !self.failed,
        };
        if need_alloc {
            if self.last_upload.is_some() {
                self.drain_or_leak_with(ops, crate::serve::shutdown::requested());
            }
            if !self.failed {
                let cap = want_bytes
                    .checked_next_power_of_two()
                    .unwrap_or(want_bytes)
                    .max(MIN_PINNED_SA_BYTES);
                match ops.alloc_slab(cap) {
                    Some(slab) => self.buf = Some(slab),
                    None => {
                        self.failed = true;
                        return None;
                    }
                }
            }
        }
        self.buf.as_mut().filter(|p| p.len() >= want_bytes)
    }

    /// Leak the pinned host slab and disarm in-flight sync tracking on fast
    /// process stop or runtime world abort so `Drop` never enters
    /// `cuStreamSynchronize` or `cuMemFreeHost` on a stopping/faulted context.
    pub(in crate::serve) fn forget_for_stop(&mut self) {
        self.last_upload = None;
        if let Some(buf) = self.buf.take() {
            std::mem::forget(buf);
        }
    }

    /// Stage `src` into pinned write-combined host memory and submit async
    /// H2D copy(ies) on `stream`, or fall back to synchronous `copy_htod` when
    /// `stream == 0` or pinned allocation is unavailable (never submitting
    /// async DMA from pageable host memory).
    pub(crate) fn upload(
        &mut self,
        cuda: &Rc<Cuda>,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()> {
        let mut ops = CudaSaH2dOps { cuda };
        self.upload_with(&mut ops, Some(Rc::clone(cuda)), stream, src, copies)
    }

    fn upload_with(
        &mut self,
        ops: &mut impl SaH2dOps,
        cuda_owner: Option<Rc<Cuda>>,
        stream: u64,
        src: &[u8],
        copies: &[(u64, usize, usize)],
    ) -> Result<()> {
        if copies.is_empty() || src.is_empty() {
            return Ok(());
        }
        let max_end = copies.iter().try_fold(0usize, |acc, &(_, off, len)| {
            let end = off
                .checked_add(len)
                .context("SA H2D copy offset+length overflow")?;
            anyhow::ensure!(
                end <= src.len(),
                "SA H2D copy slice {off}..{end} exceeds staging len {}",
                src.len()
            );
            Ok(acc.max(end))
        })?;
        if max_end == 0 || !copies.iter().any(|&(_, _, len)| len > 0) {
            return Ok(());
        }

        if stream != 0 {
            // If a previous upload on this slab was not marked synced (e.g. an
            // early return skipped `mark_synced`), synchronize before
            // overwriting the pinned bytes.
            if self.last_upload.is_some() {
                self.drain_or_leak_with(ops, false);
            }
            if let Some(slab) = self.ensure_slab_for(ops, max_end) {
                slab.as_mut_slice()[..max_end].copy_from_slice(&src[..max_end]);
                wc_sfence(slab.is_writecombined());
                let slice = &slab.as_slice()[..max_end];
                // Record in-flight BEFORE returning `Err`: `copy_htod_batch_async`
                // (and partial multi-run fallback) may enqueue earlier copies on
                // `stream` before a later submission errors, so the slab must
                // remain guarded until synced or leaked.
                let res = if copies.len() == 1 {
                    let (va, off, len) = copies[0];
                    ops.copy_htod_async(stream, va, &slice[off..off + len])
                } else {
                    ops.copy_htod_batch_async(stream, slice, copies)
                };
                self.last_upload = Some((cuda_owner, stream));
                res?;
                return Ok(());
            }
        }

        // Synchronous pageable fallback (`stream == 0` or pinned allocation
        // unavailable): safe because `copy_htod` completes before returning.
        for &(va, off, len) in copies {
            if len > 0 {
                ops.copy_htod_sync(va, &src[off..off + len])?;
            }
        }
        Ok(())
    }

    /// Pack SA Phase-2 bytes directly into the persistent write-combined pinned
    /// host slab (`0` intermediate pageable buffer copies) and submit async
    /// single/batch H2D copy(ies) on `stream`, returning the packed byte count.
    ///
    /// Preserves `#563` stream ownership:
    /// - if `pack` returns `Err` (or fails descriptor validation), no DMA is
    ///   submitted and `self.last_upload` stays disarmed so the slab remains
    ///   reusable without syncing;
    /// - if `pack` returns `Ok` with `0` bytes or `0` non-empty copies, skips
    ///   DMA and leaves `self.last_upload` disarmed;
    /// - if `copy_htod_async` / `copy_htod_batch_async` fails (possibly after
    ///   partial batch enqueue), `self.last_upload` is armed with
    ///   `Some((Some(Rc::clone(cuda)), stream))` strictly before returning
    ///   `Err` so subsequent reuse/drop/shutdown syncs or leaks cleanly.
    pub(crate) fn upload_packed_with<F>(
        &mut self,
        cuda: &Rc<Cuda>,
        stream: u64,
        max_bytes: usize,
        pack: F,
    ) -> Result<usize>
    where
        F: FnOnce(&mut [u8], &mut [(u64, usize, usize)]) -> Result<(usize, usize)>,
    {
        let mut ops = CudaSaH2dOps { cuda };
        self.upload_packed_with_ops(&mut ops, Some(Rc::clone(cuda)), stream, max_bytes, pack)
    }

    fn upload_packed_with_ops<Ops, F>(
        &mut self,
        ops: &mut Ops,
        cuda_owner: Option<Rc<Cuda>>,
        stream: u64,
        max_bytes: usize,
        pack: F,
    ) -> Result<usize>
    where
        Ops: SaH2dOps,
        F: FnOnce(&mut [u8], &mut [(u64, usize, usize)]) -> Result<(usize, usize)>,
    {
        if max_bytes == 0 {
            return Ok(0);
        }
        let mut copies = [(0u64, 0usize, 0usize); MAX_SA_SPARSE_COPIES];
        let validate_and_compact =
            |used: usize, ncopies: usize, copies: &mut [(u64, usize, usize)]| -> Result<usize> {
                anyhow::ensure!(
                    used <= max_bytes,
                    "SA packed upload used {used} B > budget {max_bytes} B"
                );
                anyhow::ensure!(
                    ncopies <= copies.len(),
                    "SA packed upload ncopies {ncopies} > {}",
                    copies.len()
                );
                let mut live = 0usize;
                for i in 0..ncopies {
                    let (va, off, len) = copies[i];
                    anyhow::ensure!(
                        off.checked_add(len).is_some_and(|end| end <= used),
                        "SA packed descriptor {off}+{len} exceeds packed len {used}"
                    );
                    anyhow::ensure!(
                        va.checked_add(len as u64).is_some(),
                        "SA packed descriptor VA {va:#x}+{len} overflows u64"
                    );
                    if len > 0 {
                        copies[live] = (va, off, len);
                        live += 1;
                    }
                }
                copies[..live].sort_unstable_by_key(|&(va, _, _)| va);
                Ok(live)
            };

        if stream != 0 {
            if self.last_upload.is_some() {
                self.drain_or_leak_with(ops, false);
            }
            if let Some(slab) = self.ensure_slab_for(ops, max_bytes) {
                let (used, ncopies) = pack(&mut slab.as_mut_slice()[..max_bytes], &mut copies[..])?;
                let live = validate_and_compact(used, ncopies, &mut copies[..])?;
                if used == 0 || live == 0 {
                    return Ok(0);
                }
                wc_sfence(slab.is_writecombined());
                let slice = &slab.as_slice()[..used];
                let res = if live == 1 {
                    let (va, off, len) = copies[0];
                    ops.copy_htod_async(stream, va, &slice[off..off + len])
                } else {
                    ops.copy_htod_batch_async(stream, slice, &copies[..live])
                };
                self.last_upload = Some((cuda_owner, stream));
                res?;
                return Ok(used);
            }
        }

        // Synchronous pageable fallback (`stream == 0` or pinned allocation
        // unavailable): safe because `copy_htod_sync` completes before returning.
        let mut fallback = vec![0u8; max_bytes];
        let (used, ncopies) = pack(&mut fallback[..max_bytes], &mut copies[..])?;
        let live = validate_and_compact(used, ncopies, &mut copies[..])?;
        if used == 0 || live == 0 {
            return Ok(0);
        }
        for &(va, off, len) in &copies[..live] {
            ops.copy_htod_sync(va, &fallback[off..off + len])?;
        }
        Ok(used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockOps {
        allow_alloc: bool,
        sync_ok: bool,
        fail_batch: bool,
        alloc_sizes: Vec<usize>,
        leaks: usize,
        syncs: Vec<u64>,
        async_singles: Vec<(u64, u64, Vec<u8>)>,
        async_batches: Vec<(u64, Vec<(u64, Vec<u8>)>)>,
        sync_fallbacks: Vec<(u64, Vec<u8>)>,
    }

    impl MockOps {
        fn new(allow_alloc: bool) -> Self {
            Self {
                allow_alloc,
                sync_ok: true,
                fail_batch: false,
                alloc_sizes: Vec::new(),
                leaks: 0,
                syncs: Vec::new(),
                async_singles: Vec::new(),
                async_batches: Vec::new(),
                sync_fallbacks: Vec::new(),
            }
        }
    }

    impl SaH2dOps for MockOps {
        fn alloc_slab(&mut self, bytes: usize) -> Option<SlabBacking> {
            if !self.allow_alloc {
                return None;
            }
            self.alloc_sizes.push(bytes);
            Some(SlabBacking::Mock(vec![0u8; bytes]))
        }

        fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()> {
            self.async_singles.push((stream, dst, src.to_vec()));
            Ok(())
        }

        fn copy_htod_batch_async(
            &mut self,
            stream: u64,
            src: &[u8],
            copies: &[(u64, usize, usize)],
        ) -> Result<()> {
            let items = copies
                .iter()
                .map(|&(va, off, len)| (va, src[off..off + len].to_vec()))
                .collect();
            self.async_batches.push((stream, items));
            if self.fail_batch {
                anyhow::bail!("simulated partial batch submission failure");
            }
            Ok(())
        }

        fn copy_htod_sync(&mut self, dst: u64, src: &[u8]) -> Result<()> {
            self.sync_fallbacks.push((dst, src.to_vec()));
            Ok(())
        }

        fn stream_sync(&mut self, stream: u64) -> Result<()> {
            self.syncs.push(stream);
            if self.sync_ok {
                Ok(())
            } else {
                anyhow::bail!("simulated stream sync failure")
            }
        }

        fn on_leak(&mut self, backing: SlabBacking) {
            self.leaks += 1;
            // Drop mock Vec cleanly in tests so leak sanitizers stay happy;
            // production `CudaSaH2dOps` calls `std::mem::forget`.
            drop(backing);
        }
    }

    #[test]
    fn boot_preallocate_is_non_poisoning_and_sizes_export1_to_12kib() {
        let bufs = SaExtensionBuffers {
            drafts_va: 0x1000,
            lengths_va: 0x2000,
            prefix_limits_va: 0x3000,
            packed_drafts_va: 0x4000,
            max_batch: 256,
            ext_depth: 10,
            prop_depth: 5,
        };
        assert_eq!(sa_staging_capacity_bytes(bufs), 256 * 12 * 4);

        // Class-A non-SA isolation: `None` allocates nothing.
        let none_staging = PinnedSaStaging::for_boot(None);
        assert!(none_staging.buf.is_none());
        assert!(!none_staging.failed);

        // Without CUDA context on CPU test host, `for_boot(Some(...))` must
        // NOT poison `self.failed`.
        let cpu_staging = PinnedSaStaging::for_boot(Some(bufs));
        assert!(
            !cpu_staging.failed,
            "boot try_preallocate must never poison lazy fallback"
        );
    }

    #[test]
    fn production_upload_uses_pinned_async_batch_skips_sync_when_marked_and_guards_reuse() {
        let mut staging = PinnedSaStaging::default();
        let mut ops = MockOps::new(true);
        let payload: Vec<u8> = (0u8..48).collect();
        let copies = [(0x1000, 0, 16), (0x2000, 16, 16), (0x3000, 32, 16)];

        // Round 1: allocates 4 KiB slab once, submits async batch, zero syncs.
        staging
            .upload_with(&mut ops, None, 7, &payload, &copies)
            .unwrap();
        assert_eq!(ops.alloc_sizes, vec![4096]);
        assert_eq!(ops.async_batches.len(), 1);
        assert_eq!(ops.async_batches[0].0, 7);
        assert_eq!(ops.async_batches[0].1[2].1, payload[32..48]);
        assert!(ops.sync_fallbacks.is_empty());
        assert!(ops.syncs.is_empty());

        // After Phase-2 stream_sync succeeds (`mark_synced`), Round 2 reuses
        // the slab with zero extra syncs or allocations.
        staging.mark_synced();
        staging
            .upload_with(&mut ops, None, 7, &payload, &[(0x2000, 16, 16)])
            .unwrap();
        assert_eq!(ops.alloc_sizes, vec![4096]);
        assert_eq!(ops.async_singles.len(), 1);
        assert!(ops.syncs.is_empty());

        // Round 3 without intervening `mark_synced`: MUST sync stream 7 before
        // overwriting the pinned slab!
        staging
            .upload_with(&mut ops, None, 7, &payload, &copies)
            .unwrap();
        assert_eq!(ops.syncs, vec![7]);
        assert_eq!(ops.async_batches.len(), 2);

        // Growing payload beyond 4 KiB syncs prior upload before reallocating.
        let big = vec![0x5Au8; 6000];
        staging
            .upload_with(&mut ops, None, 7, &big, &[(0x4000, 0, 6000)])
            .unwrap();
        assert_eq!(ops.syncs, vec![7, 7]);
        assert_eq!(ops.alloc_sizes, vec![4096, 8192]);

        // Shutdown with in-flight DMA MUST leak slab instead of freeing busy memory.
        staging.drain_or_leak_with(&mut ops, true);
        assert_eq!(ops.leaks, 1);
        assert!(staging.buf.is_none());
    }

    #[test]
    fn stream_zero_or_unavailable_pinned_uses_sync_copy_never_async_pageable() {
        let payload = vec![0xABu8; 32];
        let copies = [(0x1000, 0, 16), (0x2000, 16, 16)];

        let mut s0 = PinnedSaStaging::default();
        let mut ops0 = MockOps::new(true);
        s0.upload_with(&mut ops0, None, 0, &payload, &copies)
            .unwrap();
        assert!(ops0.alloc_sizes.is_empty());
        assert!(ops0.async_batches.is_empty());
        assert_eq!(ops0.sync_fallbacks.len(), 2);

        let mut no_pin = PinnedSaStaging::default();
        let mut ops_fail = MockOps::new(false);
        no_pin
            .upload_with(&mut ops_fail, None, 9, &payload, &copies)
            .unwrap();
        assert!(no_pin.failed);
        assert!(ops_fail.async_batches.is_empty());
        assert!(ops_fail.async_singles.is_empty());
        assert_eq!(ops_fail.sync_fallbacks.len(), 2);
    }

    #[test]
    fn failed_stream_sync_leaks_slab_and_oob_copy_fails_closed() {
        let mut staging = PinnedSaStaging::default();
        let mut ops = MockOps::new(true);
        ops.sync_ok = false;
        let payload = vec![7u8; 16];
        staging
            .upload_with(&mut ops, None, 5, &payload, &[(0x1000, 0, 16)])
            .unwrap();
        staging.drain_or_leak_with(&mut ops, false);
        assert_eq!(ops.syncs, vec![5]);
        assert_eq!(ops.leaks, 1);
        assert!(staging.buf.is_none());

        // Out-of-bounds copy slice fails closed before touching CUDA.
        let mut oob_ops = MockOps::new(true);
        let mut s2 = PinnedSaStaging::default();
        assert!(s2
            .upload_with(&mut oob_ops, None, 5, &payload, &[(0x1000, 8, 16)])
            .is_err());
        assert!(oob_ops.async_singles.is_empty());
        assert!(oob_ops.sync_fallbacks.is_empty());
    }

    #[test]
    fn partial_batch_failure_retains_inflight_guard_and_zero_len_copies_are_noop() {
        let mut staging = PinnedSaStaging::default();
        let mut ops = MockOps::new(true);
        let payload = vec![0x3Cu8; 32];

        // Non-zero offset with zero length must not allocate, submit, or arm `last_upload`.
        staging
            .upload_with(&mut ops, None, 11, &payload, &[(0x1000, 16, 0)])
            .unwrap();
        assert!(ops.alloc_sizes.is_empty());
        assert!(ops.async_singles.is_empty());
        assert!(staging.last_upload.is_none());

        // Partial batch failure must keep `last_upload` armed so both subsequent
        // reuse and error/shutdown drains guard earlier enqueued runs.
        ops.fail_batch = true;
        let copies = [(0x1000, 0, 16), (0x2000, 16, 16)];
        assert!(staging
            .upload_with(&mut ops, None, 11, &payload, &copies)
            .is_err());
        assert!(
            staging.last_upload.is_some(),
            "partial batch error must still mark slab in-flight on stream 11"
        );

        // Next upload MUST sync stream 11 before overwriting the pinned slab.
        ops.fail_batch = false;
        staging
            .upload_with(&mut ops, None, 11, &payload, &[(0x1000, 0, 16)])
            .unwrap();
        assert_eq!(ops.syncs, vec![11]);

        // Another partial failure followed by shutdown drain MUST leak the slab.
        ops.fail_batch = true;
        assert!(staging
            .upload_with(&mut ops, None, 11, &payload, &copies)
            .is_err());
        staging.drain_or_leak_with(&mut ops, true);
        assert_eq!(ops.leaks, 1);
        assert!(staging.buf.is_none());
        assert!(staging.last_upload.is_none());
    }

    #[test]
    fn forget_for_stop_disarms_inflight_without_syncing() {
        let mut staging = PinnedSaStaging::default();
        let mut ops = MockOps::new(true);
        let payload = vec![0x99u8; 16];
        staging
            .upload_with(&mut ops, None, 13, &payload, &[(0x1000, 0, 16)])
            .unwrap();
        assert!(staging.last_upload.is_some());
        assert!(staging.buf.is_some());
        // Drop mock slab cleanly via `forget_for_stop` (disarms `last_upload`
        // and takes `buf` so `Drop` never touches CUDA on world abort).
        let _mock_buf_guard = staging.buf.take();
        staging.forget_for_stop();
        assert!(staging.last_upload.is_none());
        assert!(staging.buf.is_none());
        drop(staging);
        assert!(ops.syncs.is_empty());
    }

    #[test]
    fn upload_packed_direct_splits_pack_err_from_submit_err_and_falls_back_sync() {
        let mut staging = PinnedSaStaging::default();
        let mut ops = MockOps::new(true);

        // T2a: pack closure returning `Err` must NOT arm `last_upload` or touch CUDA.
        let err = staging.upload_packed_with_ops(
            &mut ops,
            None,
            19,
            64,
            |_dst, _copies| -> Result<(usize, usize)> { anyhow::bail!("injected pack failure") },
        );
        assert!(err.is_err());
        assert!(staging.last_upload.is_none());
        assert!(ops.async_batches.is_empty());
        assert!(ops.async_singles.is_empty());
        assert!(ops.syncs.is_empty());

        // Validation failure (`ncopies > MAX_SA_SPARSE_COPIES` or `used > max_bytes`)
        // likewise fails closed with `last_upload` disarmed.
        assert!(staging
            .upload_packed_with_ops(&mut ops, None, 19, 64, |_dst, _copies| Ok((
                64,
                MAX_SA_SPARSE_COPIES + 1
            )))
            .is_err());
        assert!(staging.last_upload.is_none());
        assert!(staging
            .upload_packed_with_ops(&mut ops, None, 19, 64, |_dst, copies| {
                copies[0] = (0x1000, 0, 64);
                Ok((65, 1))
            })
            .is_err());
        assert!(staging.last_upload.is_none());

        // Zero bytes or zero live copies is a clean no-op with `last_upload` disarmed.
        assert_eq!(
            staging
                .upload_packed_with_ops(&mut ops, None, 19, 64, |_dst, copies| {
                    copies[0] = (0x1000, 0, 0);
                    Ok((0, 1))
                })
                .unwrap(),
            0
        );
        assert!(staging.last_upload.is_none());

        // Successful packed multi-span upload sorts ascending by VA and submits one batch
        // with zero prior syncs (reusing the slab cleanly after T2a pack failure).
        let used = staging
            .upload_packed_with_ops(&mut ops, None, 19, 64, |dst, copies| {
                dst[0..16].fill(0xAA);
                dst[16..32].fill(0xBB);
                copies[0] = (0x3000, 16, 16);
                copies[1] = (0x1000, 0, 16);
                Ok((32, 2))
            })
            .unwrap();
        assert_eq!(used, 32);
        assert!(ops.syncs.is_empty());
        assert_eq!(ops.async_batches.len(), 1);
        assert_eq!(ops.async_batches[0].0, 19);
        assert_eq!(ops.async_batches[0].1[0].0, 0x1000);
        assert_eq!(ops.async_batches[0].1[0].1, vec![0xAA; 16]);
        assert_eq!(ops.async_batches[0].1[1].0, 0x3000);
        assert_eq!(ops.async_batches[0].1[1].1, vec![0xBB; 16]);
        staging.mark_synced();

        // T2b: `copy_htod_batch_async` failure arms `last_upload` BEFORE returning `Err`,
        // forcing the next upload to sync stream 19 (or leak on failed sync / shutdown).
        ops.fail_batch = true;
        assert!(staging
            .upload_packed_with_ops(&mut ops, None, 19, 64, |dst, copies| {
                dst[0..32].fill(0xCC);
                copies[0] = (0x1000, 0, 16);
                copies[1] = (0x2000, 16, 16);
                Ok((32, 2))
            })
            .is_err());
        assert!(
            staging.last_upload.is_some(),
            "T2b submit error must keep last_upload armed"
        );

        ops.fail_batch = false;
        let used2 = staging
            .upload_packed_with_ops(&mut ops, None, 19, 32, |dst, copies| {
                dst[0..16].fill(0xDD);
                copies[0] = (0x2000, 0, 16);
                Ok((16, 1))
            })
            .unwrap();
        assert_eq!(used2, 16);
        assert_eq!(ops.syncs, vec![19]);
        assert_eq!(ops.async_singles.len(), 1);

        // Failed stream sync on subsequent reuse leaks the slab cleanly (`#563`).
        ops.sync_ok = false;
        staging.drain_or_leak_with(&mut ops, false);
        assert_eq!(ops.leaks, 1);
        assert!(staging.buf.is_none());

        // `stream == 0` / unavailable pinned allocation uses synchronous pageable fallback.
        let mut s_sync = PinnedSaStaging::default();
        let mut ops_sync = MockOps::new(false);
        let fallback_used = s_sync
            .upload_packed_with_ops(&mut ops_sync, None, 7, 32, |dst, copies| {
                dst[0..12].fill(0x55);
                copies[0] = (0x4000, 0, 12);
                Ok((12, 1))
            })
            .unwrap();
        assert_eq!(fallback_used, 12);
        assert!(ops_sync.async_singles.is_empty());
        assert_eq!(ops_sync.sync_fallbacks, vec![(0x4000, vec![0x55; 12])]);
    }
}
