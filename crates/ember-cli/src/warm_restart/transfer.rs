//! Pinned, double-buffered asynchronous CUDA staging for warm-restart park
//! (D2H) and boot restore (H2D).
//!
//! Replaces per-plane synchronous null-stream copies (`Cuda::copy_htod` and
//! `readback::Device::read`) with one reusable two-half page-locked buffer
//! (`2 x 4 MiB = 8 MiB`) and two non-timing CUDA events on the serving stream:
//!
//! - **Park (D2H):** packs all KV planes' physical page runs into double-buffered
//!   `4 MiB` batches via [`readback::gather_plane_batches_pinned`] (overlapping
//!   PCIe D2H DMA with fused 64 KiB L1/L2-resident sentinel verification and
//!   direct copy into `record.planes`), then settles the full `STATE_ROW_BYTES`
//!   (`0x2e7200` ≈ 2.90 MiB) state row in one single-fence double-copy via
//!   [`readback::settle_pinned_with`] (`Site::ParkStateRow`, `Witness::Agree`).
//! - **Restore (H2D):** streams all KV planes' runs and the state row across the
//!   two `4 MiB` pinned halves via `copy_htod_async` directly on the serving
//!   stream, packing across record boundaries with zero per-record
//!   `stream_sync(0)` and zero pre-overflow `stream_sync(stream)` (FIFO-ordered
//!   behind any prior overflow demotions), finishing with one single trailing
//!   event wait before `/health` opens.
//! - **#563 safety:** if any async DMA error cannot be drained with
//!   `stream_sync`, `faulted` is set, the serving fault stop is requested, and
//!   the bounded `ManuallyDrop` pinned allocation is leaked rather than freed
//!   under live DMA.

use anyhow::{bail, Context, Result};
use ember_cuda::{Cuda, Pinned};
use std::mem::ManuallyDrop;

use crate::session::readback::{self, BatchConsumerEvent, D2hBatchPiece, PinnedD2hOps, Site};

/// Default pinned staging window for warm-restart park and restore: two 4 MiB
/// halves (8 MiB total). Each half fits a full `STATE_ROW_BYTES` (`0x2e7200`
/// bytes) for single-fence `Witness::Agree` settlement while packing dozens of
/// KV planes per double-buffered DMA batch.
pub(crate) const PARK_STAGING_BYTES: usize = 8 << 20;

/// Target byte budget per double-buffered D2H plane batch (2 MiB).
///
/// Keeping each active half at <= 2 MiB (4 MiB total live footprint across both
/// halves) stays L3/DDIO-resident during sentinel verification and copy while
/// splitting an 8-16 MiB park into 4-8 overlapped DMA batches (75-87.5%
/// DMA/CPU overlap) and collapsing 128-512 plane runs into 4-8 event syncs.
const D2H_BATCH_TARGET: usize = 2 << 20;

/// Low-level asynchronous pinned CUDA transfer operations for warm-restart
/// park (D2H) and restore (H2D). Both production `&Cuda` and pure-CPU test
/// doubles implement this trait so batching, sentinel settlement, and `#563`
/// drain-or-poison logic are shared verbatim.
pub(crate) trait ParkTransferOps: PinnedD2hOps {
    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()>;
}

impl ParkTransferOps for &Cuda {
    fn copy_htod_async(&mut self, stream: u64, dst: u64, src: &[u8]) -> Result<()> {
        Cuda::copy_htod_async(self, stream, dst, src)
    }
}

/// Backing buffer for [`ParkTransferStaging`]: [`Pinned`] in production,
/// `Vec<u8>` in CPU tests and benchmarks (never calling `cuMemHostAlloc` on
/// driverless hosts).
pub(crate) trait StagingBuffer {
    fn as_mut_bytes(&mut self) -> &mut [u8];
    fn byte_len(&self) -> usize;
}

impl StagingBuffer for Pinned {
    fn as_mut_bytes(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }

    fn byte_len(&self) -> usize {
        self.len()
    }
}

impl StagingBuffer for Vec<u8> {
    fn as_mut_bytes(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }

    fn byte_len(&self) -> usize {
        self.len()
    }
}

#[cfg(test)]
std::thread_local! {
    static PARK_FAULT_STOPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn fault_stop(origin: &str) {
    #[cfg(test)]
    {
        let _ = origin;
        PARK_FAULT_STOPS.with(|count| count.set(count.get() + 1));
    }
    #[cfg(not(test))]
    let _ = crate::serve::shutdown::request_fault(origin);
}

#[cfg(test)]
pub(crate) fn take_test_fault_stops() -> usize {
    PARK_FAULT_STOPS.with(|count| count.replace(0))
}

#[derive(Clone, Copy, Debug)]
struct PlanePieceTarget {
    plane_idx: usize,
    dst_offset: usize,
    va: u64,
    len: usize,
}

/// Reusable double-buffered pinned staging window for one warm-restart park or
/// boot restore pass.
pub(crate) struct ParkTransferStaging<Buffer = Pinned> {
    pinned: ManuallyDrop<Buffer>,
    stream: u64,
    events: [u64; 2],
    read_pending: [bool; 2],
    write_pending: [bool; 2],
    write_used: [usize; 2],
    write_cursor: usize,
    faulted: bool,
    d2h_pieces: Vec<D2hBatchPiece>,
    d2h_ranges: Vec<(std::ops::Range<usize>, usize)>,
    plane_targets: Vec<PlanePieceTarget>,
}

impl ParkTransferStaging<Pinned> {
    /// Allocate a pinned two-half staging buffer and two non-timing events on
    /// `stream`. On failure, destroys any event already created before
    /// returning `Err` so the caller can fall back cleanly to synchronous I/O.
    pub(crate) fn new_for_stream(cuda: &Cuda, stream: u64, bytes: usize) -> Result<Self> {
        if bytes < 16 {
            bail!("warm-restart staging needs at least 16 B, got {bytes} B");
        }
        let pinned = Pinned::new(bytes)?;
        let e0 = cuda
            .event_create_disable_timing()
            .context("creating warm-restart staging event 0")?;
        let e1 = match cuda.event_create_disable_timing() {
            Ok(e1) => e1,
            Err(error) => {
                let _ = cuda.event_destroy(e0);
                return Err(error.context("creating warm-restart staging event 1"));
            }
        };
        Ok(Self::from_parts(pinned, stream, [e0, e1]))
    }

    /// Destroy the staging events when no DMA is in flight, then drop the
    /// staging window. When faulted or pending, leaves the handles and pinned
    /// memory leaked per `#563`.
    pub(crate) fn destroy_cuda(self, cuda: &Cuda) {
        if !self.faulted && !self.has_in_flight() {
            let _ = cuda.event_destroy(self.events[0]);
            let _ = cuda.event_destroy(self.events[1]);
        }
        drop(self);
    }
}

impl<Buffer> ParkTransferStaging<Buffer> {
    pub(crate) fn from_parts(buffer: Buffer, stream: u64, events: [u64; 2]) -> Self {
        Self {
            pinned: ManuallyDrop::new(buffer),
            stream,
            events,
            read_pending: [false; 2],
            write_pending: [false; 2],
            write_used: [0; 2],
            write_cursor: 0,
            faulted: false,
            d2h_pieces: Vec::new(),
            d2h_ranges: Vec::new(),
            plane_targets: Vec::new(),
        }
    }

    /// Whether a failed CUDA drain poisoned this staging window (`#563`).
    pub(crate) fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// Whether any asynchronous transfer is still pending on this window.
    pub(crate) fn has_in_flight(&self) -> bool {
        self.read_pending.iter().any(|p| *p)
            || self.write_pending.iter().any(|p| *p)
            || self.write_used.iter().any(|u| *u > 0)
    }

    fn ensure_live(&self) -> Result<()> {
        if self.faulted {
            bail!("warm-restart staging is poisoned after an undrained CUDA error");
        }
        Ok(())
    }
}

impl<Buffer: StagingBuffer> ParkTransferStaging<Buffer> {
    fn half_bytes(&self) -> usize {
        self.pinned.byte_len() / 2
    }

    /// Double-buffered pinned async D2H capture of all KV planes and
    /// single-fence double-copy [`Site::ParkStateRow`] settlement of `row`.
    ///
    /// Validates every plane run VA and `row_va` up front before starting DMA,
    /// and populates `planes` and `row` via `Vec::with_capacity` +
    /// `extend_from_slice` without redundant zero-initialization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_record_with<D: ParkTransferOps>(
        &mut self,
        ops: &mut D,
        page_ids: &[u32],
        plane_widths: &[u64],
        row_slot: i64,
        row_bytes: usize,
        planes: &mut Vec<Vec<u8>>,
        row: &mut Vec<u8>,
        mut resolve_plane_run_va: impl FnMut(usize, u32, usize) -> Result<u64>,
        mut resolve_row_va: impl FnMut(i64) -> Result<u64>,
    ) -> Result<()> {
        self.ensure_live()?;
        if self.write_pending.iter().any(|p| *p) || self.write_used.iter().any(|u| *u > 0) {
            bail!("warm-restart staging cannot capture while H2D writes are pending");
        }
        let chunk = self.half_bytes();
        if chunk == 0 {
            bail!("warm-restart staging half must be nonzero");
        }
        if row_bytes > chunk {
            bail!("warm-restart state row ({row_bytes} B) exceeds staging half ({chunk} B)");
        }

        // Validate every target VA and plane length before touching the stream.
        let row_va = resolve_row_va(row_slot)?;
        self.plane_targets.clear();
        let mut expected_plane_lens = Vec::with_capacity(plane_widths.len());
        for (plane_idx, &width_u64) in plane_widths.iter().enumerate() {
            let width =
                usize::try_from(width_u64).context("plane page width does not fit usize")?;
            let expected = width
                .checked_mul(page_ids.len())
                .context("plane length overflows")?;
            expected_plane_lens.push(expected);
            super::for_each_page_run(page_ids, |start, first_page, run_pages| {
                let run_bytes = run_pages
                    .checked_mul(width)
                    .context("plane run length overflows")?;
                let run_va = resolve_plane_run_va(plane_idx, first_page, run_bytes)?;
                let mut sub = 0usize;
                while sub < run_bytes {
                    let take = chunk.min(run_bytes - sub);
                    let piece_va = run_va
                        .checked_add(sub as u64)
                        .ok_or_else(|| anyhow::anyhow!("plane piece address overflows"))?;
                    self.plane_targets.push(PlanePieceTarget {
                        plane_idx,
                        dst_offset: start * width + sub,
                        va: piece_va,
                        len: take,
                    });
                    sub += take;
                }
                Ok(())
            })?;
        }

        // Pack all plane pieces into double-buffered batches up to 2 MiB.
        self.d2h_pieces.clear();
        self.d2h_ranges.clear();
        let batch_cap = chunk.min(D2H_BATCH_TARGET);
        let mut batch_start = 0usize;
        let mut offset = 0usize;
        for target in &self.plane_targets {
            if offset > 0 && offset + target.len > batch_cap {
                self.d2h_ranges
                    .push((batch_start..self.d2h_pieces.len(), batch_start));
                batch_start = self.d2h_pieces.len();
                offset = 0;
            }
            self.d2h_pieces.push(D2hBatchPiece {
                va: target.va,
                offset,
                len: target.len,
            });
            offset += target.len;
        }
        if self.d2h_pieces.len() > batch_start {
            self.d2h_ranges
                .push((batch_start..self.d2h_pieces.len(), batch_start));
        }

        // Allocate uninitialized-capacity plane buffers once validation passes:
        // every plane's runs arrive strictly sequentially from offset 0.
        planes.clear();
        planes.reserve(expected_plane_lens.len());
        for &expected in &expected_plane_lens {
            planes.push(Vec::with_capacity(expected));
        }

        let stream = self.stream;
        let events = self.events;
        let buf = self.pinned.as_mut_bytes();
        let mut quiesced = true;

        if !self.d2h_ranges.is_empty() {
            let batch_slices: Vec<&[D2hBatchPiece]> = self
                .d2h_ranges
                .iter()
                .map(|(range, _)| &self.d2h_pieces[range.clone()])
                .collect();
            let d2h_ranges = &self.d2h_ranges;
            let plane_targets = &self.plane_targets;
            let mut cur_idx = 0usize;
            let mut cur_off = 0usize;
            let mut saved_idx = 0usize;
            let mut saved_first_plane = 0usize;
            let mut saved_first_len = 0usize;
            let res = readback::gather_plane_batches_pinned(
                ops,
                stream,
                events,
                buf,
                chunk,
                &batch_slices,
                &mut self.read_pending,
                &mut quiesced,
                |ev| match ev {
                    BatchConsumerEvent::Begin(batch_idx) => {
                        let first = d2h_ranges[batch_idx].1;
                        cur_idx = first;
                        cur_off = 0;
                        saved_idx = first;
                        saved_first_plane = plane_targets[first].plane_idx;
                        saved_first_len = planes[saved_first_plane].len();
                        Ok(())
                    }
                    BatchConsumerEvent::Chunk(mut tile) => {
                        while !tile.is_empty() {
                            let target = plane_targets.get(cur_idx).ok_or_else(|| {
                                anyhow::anyhow!("warm-restart D2H batch overran target pieces")
                            })?;
                            let avail = target.len - cur_off;
                            let take = avail.min(tile.len());
                            debug_assert_eq!(
                                planes[target.plane_idx].len(),
                                target.dst_offset + cur_off
                            );
                            planes[target.plane_idx].extend_from_slice(&tile[..take]);
                            tile = &tile[take..];
                            cur_off += take;
                            if cur_off == target.len {
                                cur_idx += 1;
                                cur_off = 0;
                            }
                        }
                        Ok(())
                    }
                    BatchConsumerEvent::Rollback => {
                        let last_plane = if cur_idx > saved_idx {
                            plane_targets[cur_idx - 1].plane_idx
                        } else {
                            saved_first_plane
                        };
                        let active_plane = plane_targets
                            .get(cur_idx)
                            .map_or(last_plane, |t| t.plane_idx)
                            .max(last_plane);
                        planes[saved_first_plane].truncate(saved_first_len);
                        if active_plane > saved_first_plane {
                            for plane in &mut planes[(saved_first_plane + 1)..=active_plane] {
                                plane.clear();
                            }
                        }
                        cur_idx = saved_idx;
                        cur_off = 0;
                        Ok(())
                    }
                },
            );
            if let Err(error) = res {
                if !quiesced {
                    self.faulted = true;
                    fault_stop("warm-restart park D2H plane drain");
                }
                return Err(error);
            }
        }

        // Settle the state row with `Witness::Agree` in one single-fence
        // double-copy (`2 -> 1` syncs vs legacy 1 MiB chunking's 6 syncs).
        match readback::settle_pinned_with(
            ops,
            Site::ParkStateRow,
            stream,
            events[0],
            buf,
            row_bytes,
            row_va,
            &mut quiesced,
        ) {
            Ok(observed) => {
                row.clear();
                row.reserve_exact(observed.len());
                row.extend_from_slice(observed);
                Ok(())
            }
            Err(error) => {
                if !quiesced {
                    self.faulted = true;
                    fault_stop("warm-restart park D2H state-row drain");
                }
                Err(error)
            }
        }
    }

    /// Double-buffered pinned async H2D restore of all KV planes and `row` on
    /// `self.stream`. Does not flush the active half at record end so multiple
    /// restored records pack across record boundaries; callers invoke
    /// [`Self::finish_writes_with`] once after the restore loop.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_record_with<D: ParkTransferOps>(
        &mut self,
        ops: &mut D,
        page_ids: &[u32],
        plane_widths: &[u64],
        row_slot: i64,
        planes: &[Vec<u8>],
        row: &[u8],
        mut resolve_plane_run_va: impl FnMut(usize, u32, usize) -> Result<u64>,
        mut resolve_row_va: impl FnMut(i64) -> Result<u64>,
    ) -> Result<()> {
        self.ensure_live()?;
        if self.read_pending.iter().any(|p| *p) {
            bail!("warm-restart staging cannot restore while D2H reads are pending");
        }
        let chunk = self.half_bytes();
        if chunk == 0 {
            bail!("warm-restart staging half must be nonzero");
        }
        if planes.len() != plane_widths.len() {
            bail!(
                "warm-restart restore has {} plane buffer(s) for {} width(s)",
                planes.len(),
                plane_widths.len()
            );
        }

        // Validate every target VA and slice bound up front before enqueuing
        // any H2D copy for this record.
        let row_va = resolve_row_va(row_slot)?;
        self.plane_targets.clear();
        for (plane_idx, &width_u64) in plane_widths.iter().enumerate() {
            let width =
                usize::try_from(width_u64).context("plane page width does not fit usize")?;
            let expected = width
                .checked_mul(page_ids.len())
                .context("plane length overflows")?;
            if planes[plane_idx].len() != expected {
                bail!(
                    "warm-restart restore plane {plane_idx} buffer is {} B, expected {expected} B",
                    planes[plane_idx].len()
                );
            }
            super::for_each_page_run(page_ids, |start, first_page, run_pages| {
                let run_bytes = run_pages
                    .checked_mul(width)
                    .context("plane run length overflows")?;
                let run_va = resolve_plane_run_va(plane_idx, first_page, run_bytes)?;
                let mut sub = 0usize;
                while sub < run_bytes {
                    let take = chunk.min(run_bytes - sub);
                    let piece_va = run_va
                        .checked_add(sub as u64)
                        .ok_or_else(|| anyhow::anyhow!("plane piece address overflows"))?;
                    self.plane_targets.push(PlanePieceTarget {
                        plane_idx,
                        dst_offset: start * width + sub,
                        va: piece_va,
                        len: take,
                    });
                    sub += take;
                }
                Ok(())
            })?;
        }
        let mut row_sub = 0usize;
        while row_sub < row.len() {
            let take = chunk.min(row.len() - row_sub);
            row_va
                .checked_add(row_sub as u64)
                .ok_or_else(|| anyhow::anyhow!("state row piece address overflows"))?;
            row_sub += take;
        }

        let stream = self.stream;
        let events = self.events;
        let buf = self.pinned.as_mut_bytes();
        let write_pending = &mut self.write_pending;
        let write_used = &mut self.write_used;
        let write_cursor = &mut self.write_cursor;
        let faulted = &mut self.faulted;

        let mut enqueue_piece = |src: &[u8], va: u64| -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            let mut half = *write_cursor;
            if write_used[half] > 0 && write_used[half] + src.len() > chunk {
                write_pending[half] = true;
                if let Err(error) = ops.event_record(events[half], stream) {
                    if ops.stream_sync(stream).is_ok() {
                        write_pending.fill(false);
                        write_used.fill(0);
                    } else {
                        *faulted = true;
                        fault_stop("warm-restart restore H2D record drain");
                    }
                    return Err(error.context("recording warm-restart H2D event"));
                }
                half = 1 - half;
                *write_cursor = half;
            }
            if write_pending[half] {
                if let Err(error) = ops.event_sync(events[half]) {
                    if ops.stream_sync(stream).is_ok() {
                        write_pending.fill(false);
                        write_used.fill(0);
                    } else {
                        *faulted = true;
                        fault_stop("warm-restart restore H2D slot drain");
                    }
                    return Err(error.context("waiting for warm-restart H2D slot"));
                }
                write_pending[half] = false;
                write_used[half] = 0;
            }
            let off = write_used[half];
            let base = half * chunk;
            let dst_slice = &mut buf[base + off..base + off + src.len()];
            dst_slice.copy_from_slice(src);
            write_used[half] = off + src.len();
            if let Err(error) = ops.copy_htod_async(stream, va, dst_slice) {
                if ops.stream_sync(stream).is_ok() {
                    write_pending.fill(false);
                    write_used.fill(0);
                } else {
                    *faulted = true;
                    fault_stop("warm-restart restore H2D copy drain");
                }
                return Err(error.context("enqueuing warm-restart H2D copy"));
            }
            Ok(())
        };

        for target in &self.plane_targets {
            let src = &planes[target.plane_idx][target.dst_offset..target.dst_offset + target.len];
            enqueue_piece(src, target.va)?;
        }
        let mut sub = 0usize;
        while sub < row.len() {
            let take = chunk.min(row.len() - sub);
            enqueue_piece(&row[sub..sub + take], row_va + sub as u64)?;
            sub += take;
        }
        Ok(())
    }

    /// Flush any open H2D staging half and wait for the latest event on
    /// `self.stream` (one single `event_sync` covers both halves on a FIFO
    /// stream) so every restored byte has landed in VRAM.
    pub(crate) fn finish_writes_with<D: ParkTransferOps>(&mut self, ops: &mut D) -> Result<()> {
        self.ensure_live()?;
        let cursor = self.write_cursor;
        if self.write_used[cursor] > 0 && !self.write_pending[cursor] {
            self.write_pending[cursor] = true;
            if let Err(error) = ops.event_record(self.events[cursor], self.stream) {
                if ops.stream_sync(self.stream).is_ok() {
                    self.write_pending.fill(false);
                    self.write_used.fill(0);
                } else {
                    self.faulted = true;
                    fault_stop("warm-restart restore H2D finish record drain");
                }
                return Err(error.context("recording final warm-restart H2D event"));
            }
        }
        let wait_half = if self.write_pending[cursor] {
            Some(cursor)
        } else if self.write_pending[1 - cursor] {
            Some(1 - cursor)
        } else {
            None
        };
        if let Some(half) = wait_half {
            if let Err(error) = ops.event_sync(self.events[half]) {
                if ops.stream_sync(self.stream).is_ok() {
                    self.write_pending.fill(false);
                    self.write_used.fill(0);
                } else {
                    self.faulted = true;
                    fault_stop("warm-restart restore H2D finish wait drain");
                }
                return Err(error.context("waiting for final warm-restart H2D event"));
            }
            self.write_pending.fill(false);
            self.write_used.fill(0);
        }
        Ok(())
    }
}

impl<Buffer> Drop for ParkTransferStaging<Buffer> {
    fn drop(&mut self) {
        let h2d_pending =
            self.write_pending.iter().any(|p| *p) || self.write_used.iter().any(|u| *u > 0);
        let d2h_pending = self.read_pending.iter().any(|p| *p);
        let pending = h2d_pending || d2h_pending;
        let in_flight = self.faulted || pending;
        if pending && !self.faulted {
            let origin = if h2d_pending {
                "warm-restart staging dropped with H2D in flight"
            } else {
                "warm-restart staging dropped with D2H in flight"
            };
            fault_stop(origin);
        }
        if !in_flight {
            // SAFETY: `pinned` is initialized in every constructor and `Drop`
            // runs once; the `ManuallyDrop` wrapper was never dropped before.
            unsafe { ManuallyDrop::drop(&mut self.pinned) };
        }
    }
}
