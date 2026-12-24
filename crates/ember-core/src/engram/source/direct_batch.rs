//! Batched block-aligned `O_DIRECT` reader for disk-backed Engram weight planes.
//!
//! When an Engram table is served from disk (`TableBacking::Disk` /
//! `Backing::Direct`, e.g., `--engram-ram-budget 0` or automatic host-RAM
//! overflow), a single decode step misses 6–48 scattered 256-byte rows and a
//! prefill rung misses thousands. Reading each missed row sequentially with
//! `pread(2)` stalls NVMe devices at queue depth 1 and re-reads the same 4 KiB
//! logical block whenever two missed rows land in one 4 KiB page.
//!
//! [`DirectBatchState`] fixes both bottlenecks transparently with zero external
//! dependencies and zero runtime knobs:
//!
//! 1. **Zero-overread block-span coalescing:** adjacent or overlapping
//!    `block`-aligned spans (`next.align_start <= cur.align_end`, up to
//!    [`MAX_COALESCED_SPAN_BYTES`]) collapse into one aligned disk transfer,
//!    eliminating duplicate 4 KiB reads within a gather without ever fetching
//!    unrequested gaps between distant rows.
//! 2. **Linux `io_uring` async batch submission (preferred):** lazily opens a
//!    128-entry ring on the worker thread and submits up to [`BATCH_MAX_SPANS`]
//!    (64) aligned `O_DIRECT` `IORING_OP_READ` requests into one reusable
//!    block-aligned arena in a single `io_uring_enter(2)` syscall.
//! 3. **Automatic parallel `pread64` fallback:** if `io_uring_setup(2)` is
//!    refused by kernel policy or container seccomp (`EPERM`/`ENOSYS`), or on
//!    non-Linux Unix platforms, batches of `>= PARALLEL_PREAD_MIN_SPANS` spans
//!    automatically fan out across a bounded persistent worker pool on the same
//!    descriptor, keeping NVMe queue depth high even inside restricted
//!    containers.

use std::io;
#[cfg(unix)]
use std::os::unix::io::RawFd;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(unix)]
use std::time::Duration;

use crate::direct_io::DirectReader;

/// Maximum coalesced block-aligned spans submitted in one batch (leaves headroom
/// inside the 128-entry `io_uring` submission queue for partial-read retries).
pub(super) const BATCH_MAX_SPANS: usize = 64;

/// Maximum aligned bytes held in one batch's reusable arena (matches
/// `STAGE_CHUNK_BYTES` = 4 MiB so SIGINT cancellation checks run at the exact
/// same or tighter cadence as sequential staging).
pub(super) const BATCH_MAX_BYTES: usize = super::STAGE_CHUNK_BYTES as usize;

/// Ceiling for merging directly contiguous `block`-aligned spans so a single
/// SQE/read stays well inside NVMe optimal stripe size and arena budget.
const MAX_COALESCED_SPAN_BYTES: usize = 128 << 10;

/// Minimum spans in a fallback batch before waking parallel `pread` helpers.
#[cfg(unix)]
const PARALLEL_PREAD_MIN_SPANS: usize = 4;

/// Maximum process-wide helper threads in [`DIRECT_BATCH_POOL`] (only spawned
/// when `io_uring` is unavailable and a batch has `>= PARALLEL_PREAD_MIN_SPANS`
/// spans).
#[cfg(unix)]
const DIRECT_BATCH_MAX_HELPERS: usize = 7;

/// Idle timeout after which fallback helper threads retire cleanly.
#[cfg(unix)]
const DIRECT_BATCH_IDLE_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum single positional read length (well inside Linux `MAX_RW_COUNT`).
#[cfg(unix)]
const MAX_SINGLE_READ: usize = 1 << 30;

/// One logical chunk of a missed run mapped onto a [`BlockSpan`] in the batch
/// arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RunPlacement {
    /// First row id of this chunk.
    pub(super) first_row: u64,
    /// Number of contiguous rows in this chunk.
    pub(super) count: u64,
    /// Byte offset inside the batch's aligned arena slice where this chunk's
    /// exact weight bytes start.
    pub(super) arena_off: usize,
    /// Exact weight byte length (`count * weight_row`).
    pub(super) byte_len: usize,
}

/// One `block`-aligned disk read covering one or more [`RunPlacement`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockSpan {
    /// Block-aligned file offset (`align_start % block == 0`).
    pub(super) align_start: u64,
    /// Block-aligned transfer length (`align_len % block == 0`, `> 0`).
    pub(super) align_len: usize,
    /// Highest requested byte end inside this span (`req_end <= align_start + align_len`).
    /// A short `O_DIRECT` tail read at EOF succeeds iff `align_start + got >= req_end`.
    pub(super) req_end: u64,
    /// Byte offset inside the batch's aligned arena slice (`buf_off % block == 0`).
    pub(super) buf_off: usize,
}

/// Reusable block-aligned byte arena (zero `unsafe`: pads by `align - 1` and
/// slices from the first aligned address, identical to `direct_io::Scratch`).
#[derive(Debug, Default)]
struct AlignedArena {
    buf: Vec<u8>,
    align: usize,
}

impl AlignedArena {
    fn slice(&mut self, len: usize, align: usize) -> &mut [u8] {
        let align = align.max(1);
        debug_assert!(align.is_power_of_two());
        self.align = align;
        let need = len.saturating_add(align - 1);
        if self.buf.len() < need {
            self.buf.resize(need, 0);
        }
        let base = self.buf.as_ptr() as usize;
        let start = base.saturating_add(align - 1) & !(align - 1);
        let offset = start - base;
        &mut self.buf[offset..offset + len]
    }
}

/// Plan the next batch of block-coalesced disk spans starting at
/// `(runs[*run_idx], *row_done)` for a weight plane starting at `file_base`.
///
/// Advances `(*run_idx, *row_done)` past every run chunk included in the batch,
/// fills `spans` and `placements`, and returns the total aligned arena bytes
/// required (`0` only when no runs remain).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_next_batch(
    runs: &[(u64, u64)],
    run_idx: &mut usize,
    row_done: &mut u64,
    file_base: u64,
    weight_row: u64,
    chunk_rows: u64,
    block: usize,
    spans: &mut Vec<BlockSpan>,
    placements: &mut Vec<RunPlacement>,
) -> io::Result<usize> {
    spans.clear();
    placements.clear();
    let block = block.max(1);
    debug_assert!(block.is_power_of_two());
    let mask = (block as u64) - 1;
    let max_bytes = BATCH_MAX_BYTES.max(block);
    let mut arena_bytes = 0usize;

    while *run_idx < runs.len() {
        let (run_first, run_count) = runs[*run_idx];
        if *row_done >= run_count {
            *run_idx += 1;
            *row_done = 0;
            continue;
        }
        let remaining = run_count - *row_done;
        let first_row = run_first + *row_done;
        let mut take = remaining.min(chunk_rows);
        // Subtract two blocks so even a worst-case unaligned start + unaligned
        // end stays strictly within `max_bytes` (preserving the 4 MiB stop
        // cancellation cadence).
        let max_rows_for_arena =
            ((max_bytes.saturating_sub(block.saturating_mul(2))) as u64 / weight_row.max(1)).max(1);
        take = take.min(max_rows_for_arena);

        let plane_off = first_row.checked_mul(weight_row).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram run offset overflows u64",
            )
        })?;
        let file_off = file_base.checked_add(plane_off).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram file offset overflows u64",
            )
        })?;
        let byte_len_u64 = take.checked_mul(weight_row).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram run length overflows u64",
            )
        })?;
        let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram run length overflows usize",
            )
        })?;
        let req_end = file_off.checked_add(byte_len_u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "engram run end overflows u64")
        })?;
        let align_start = file_off & !mask;
        let align_end = req_end
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "engram aligned end overflows u64",
                )
            })?;
        let align_len = usize::try_from(align_end - align_start).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram aligned span overflows usize",
            )
        })?;

        // Try coalescing with the previous span if overlapping or directly
        // adjacent (`align_start <= prev_end`) and within span + arena caps.
        let mut coalesced = false;
        if let Some(last) = spans.last_mut() {
            let prev_end = last.align_start + last.align_len as u64;
            if align_start >= last.align_start && align_start <= prev_end {
                let merged_end = prev_end.max(align_end);
                let merged_len = (merged_end - last.align_start) as usize;
                let extra_bytes = merged_len - last.align_len;
                let max_span = MAX_COALESCED_SPAN_BYTES.max(last.align_len);
                if merged_len <= max_span && arena_bytes.saturating_add(extra_bytes) <= max_bytes {
                    last.align_len = merged_len;
                    last.req_end = last.req_end.max(req_end);
                    arena_bytes += extra_bytes;
                    let arena_off = last.buf_off + (file_off - last.align_start) as usize;
                    placements.push(RunPlacement {
                        first_row,
                        count: take,
                        arena_off,
                        byte_len,
                    });
                    coalesced = true;
                }
            }
        }

        if !coalesced {
            if !spans.is_empty()
                && (spans.len() >= BATCH_MAX_SPANS
                    || arena_bytes.saturating_add(align_len) > max_bytes)
            {
                break;
            }
            let buf_off = arena_bytes;
            spans.push(BlockSpan {
                align_start,
                align_len,
                req_end,
                buf_off,
            });
            arena_bytes = arena_bytes.checked_add(align_len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "engram arena overflows usize")
            })?;
            let arena_off = buf_off + (file_off - align_start) as usize;
            placements.push(RunPlacement {
                first_row,
                count: take,
                arena_off,
                byte_len,
            });
        }

        *row_done += take;
        if *row_done >= run_count {
            *run_idx += 1;
            *row_done = 0;
        }
    }

    Ok(arena_bytes)
}

#[cfg(target_os = "linux")]
mod linux_uring {
    use std::io;
    use std::mem::{align_of, size_of};
    use std::os::unix::io::RawFd;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::BlockSpan;

    // Standard Linux asm-generic syscall numbers (identical on x86_64 and aarch64).
    const SYS_IO_URING_SETUP: libc::c_long = 425;
    const SYS_IO_URING_ENTER: libc::c_long = 426;

    const IORING_OP_READ: u8 = 22;
    const IORING_ENTER_GETEVENTS: u32 = 1;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;

    const IORING_OFF_SQ_RING: libc::off_t = 0;
    const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
    const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

    /// Ring depth: power of two with ample headroom above `BATCH_MAX_SPANS = 64`.
    const RING_ENTRIES: u32 = 128;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        ring_flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        addr3: u64,
        pad2: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    // Compile-time Linux kernel ABI verification.
    const _: () = assert!(size_of::<IoSqringOffsets>() == 40);
    const _: () = assert!(size_of::<IoCqringOffsets>() == 40);
    const _: () = assert!(size_of::<IoUringParams>() == 120);
    const _: () = assert!(size_of::<IoUringSqe>() == 64);
    const _: () = assert!(size_of::<IoUringCqe>() == 16);

    fn check_ring_field<T>(base_len: usize, off: u32, count: usize) -> io::Result<()> {
        let off = off as usize;
        let span = count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "io_uring field overflow"))?;
        let end = off.checked_add(span).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "io_uring offset overflow")
        })?;
        if end > base_len || !off.is_multiple_of(align_of::<T>()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "io_uring ring offset out of bounds or unaligned",
            ));
        }
        Ok(())
    }

    pub(super) struct IoUring {
        ring_fd: RawFd,
        sq_ptr: *mut u8,
        sq_mmap_len: usize,
        cq_ptr: *mut u8,
        /// Zero when `IORING_FEAT_SINGLE_MMAP` shares `sq_ptr` and `cq_ptr`.
        cq_mmap_len: usize,
        sqes_ptr: *mut IoUringSqe,
        sqes_mmap_len: usize,
        sq_tail: *const AtomicU32,
        sq_array: *mut u32,
        sq_mask: u32,
        sq_entries: u32,
        cq_head: *const AtomicU32,
        cq_tail: *const AtomicU32,
        cq_mask: u32,
        cqes: *const IoUringCqe,
        poisoned: bool,
        inflight_leaked: bool,
    }

    impl std::fmt::Debug for IoUring {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("IoUring")
                .field("ring_fd", &self.ring_fd)
                .field("sq_entries", &self.sq_entries)
                .finish()
        }
    }

    // SAFETY: `IoUring` exclusively owns its kernel ring fd and private mmap
    // regions; every operation that touches the ring pointers takes `&mut self`
    // and completes all in-flight kernel I/O before returning.
    unsafe impl Send for IoUring {}
    // SAFETY: `IoUring` has no `&self` method that dereferences or mutates its
    // ring pointers (only `Debug` reading `ring_fd`/`sq_entries`).
    unsafe impl Sync for IoUring {}

    impl Drop for IoUring {
        fn drop(&mut self) {
            // SAFETY: all non-null mappings were created by `mmap` in
            // `IoUring::new` with these exact lengths, and `ring_fd` is owned
            // exclusively by `self`.
            unsafe {
                if !self.sqes_ptr.is_null() && self.sqes_mmap_len > 0 {
                    libc::munmap(self.sqes_ptr.cast::<libc::c_void>(), self.sqes_mmap_len);
                }
                if !self.cq_ptr.is_null() && self.cq_mmap_len > 0 {
                    libc::munmap(self.cq_ptr.cast::<libc::c_void>(), self.cq_mmap_len);
                }
                if !self.sq_ptr.is_null() && self.sq_mmap_len > 0 {
                    libc::munmap(self.sq_ptr.cast::<libc::c_void>(), self.sq_mmap_len);
                }
                if self.ring_fd >= 0 {
                    libc::close(self.ring_fd);
                }
            }
        }
    }

    impl IoUring {
        pub(super) fn new() -> io::Result<Self> {
            let mut params = IoUringParams::default();
            // SAFETY: `params` is a live zero-initialized `IoUringParams`
            // matching the 120-byte Linux `io_uring_params` ABI verified above.
            let fd_rc = unsafe {
                libc::syscall(
                    SYS_IO_URING_SETUP,
                    RING_ENTRIES as libc::c_uint,
                    &mut params as *mut IoUringParams,
                )
            };
            if fd_rc < 0 {
                return Err(io::Error::last_os_error());
            }
            let ring_fd = fd_rc as RawFd;

            let mut ring = Self {
                ring_fd,
                sq_ptr: ptr::null_mut(),
                sq_mmap_len: 0,
                cq_ptr: ptr::null_mut(),
                cq_mmap_len: 0,
                sqes_ptr: ptr::null_mut(),
                sqes_mmap_len: 0,
                sq_tail: ptr::null(),
                sq_array: ptr::null_mut(),
                sq_mask: 0,
                sq_entries: 0,
                cq_head: ptr::null(),
                cq_tail: ptr::null(),
                cq_mask: 0,
                cqes: ptr::null(),
                poisoned: false,
                inflight_leaked: false,
            };

            if params.sq_entries == 0
                || params.cq_entries == 0
                || !params.sq_entries.is_power_of_two()
                || !params.cq_entries.is_power_of_two()
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "io_uring returned invalid non-power-of-two ring size",
                ));
            }

            let sq_ring_sz = (params.sq_off.array as usize)
                .checked_add(
                    (params.sq_entries as usize)
                        .checked_mul(size_of::<u32>())
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "sq ring size overflow")
                        })?,
                )
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "sq ring size overflow")
                })?;
            let cq_ring_sz = (params.cq_off.cqes as usize)
                .checked_add(
                    (params.cq_entries as usize)
                        .checked_mul(size_of::<IoUringCqe>())
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "cq ring size overflow")
                        })?,
                )
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "cq ring size overflow")
                })?;
            let sqes_sz = (params.sq_entries as usize)
                .checked_mul(size_of::<IoUringSqe>())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "sqes size overflow"))?;

            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_mmap_len = if single_mmap {
                sq_ring_sz.max(cq_ring_sz)
            } else {
                sq_ring_sz
            };

            // SAFETY: `ring_fd` is the open io_uring descriptor just returned by
            // `io_uring_setup`, `sq_mmap_len > 0`, and `MAP_FAILED` is checked
            // immediately. `Drop` unmaps `ring` cleanly on any subsequent error.
            let sq_raw = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    sq_mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQ_RING,
                )
            };
            if sq_raw == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            ring.sq_ptr = sq_raw.cast::<u8>();
            ring.sq_mmap_len = sq_mmap_len;

            let cq_effective_len = if single_mmap {
                ring.cq_ptr = ring.sq_ptr;
                ring.cq_mmap_len = 0;
                sq_mmap_len
            } else {
                // SAFETY: `ring_fd` is live, `cq_ring_sz > 0`, and `MAP_FAILED`
                // is checked immediately.
                let cq_raw = unsafe {
                    libc::mmap(
                        ptr::null_mut(),
                        cq_ring_sz,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_POPULATE,
                        ring_fd,
                        IORING_OFF_CQ_RING,
                    )
                };
                if cq_raw == libc::MAP_FAILED {
                    return Err(io::Error::last_os_error());
                }
                ring.cq_ptr = cq_raw.cast::<u8>();
                ring.cq_mmap_len = cq_ring_sz;
                cq_ring_sz
            };

            // SAFETY: `ring_fd` is live, `sqes_sz > 0`, and `MAP_FAILED` is
            // checked immediately.
            let sqes_raw = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    sqes_sz,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQES,
                )
            };
            if sqes_raw == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            ring.sqes_ptr = sqes_raw.cast::<IoUringSqe>();
            ring.sqes_mmap_len = sqes_sz;

            // Validate every kernel-supplied ring offset before creating pointers.
            check_ring_field::<u32>(sq_mmap_len, params.sq_off.tail, 1)?;
            check_ring_field::<u32>(sq_mmap_len, params.sq_off.ring_mask, 1)?;
            check_ring_field::<u32>(sq_mmap_len, params.sq_off.array, params.sq_entries as usize)?;
            check_ring_field::<u32>(cq_effective_len, params.cq_off.head, 1)?;
            check_ring_field::<u32>(cq_effective_len, params.cq_off.tail, 1)?;
            check_ring_field::<u32>(cq_effective_len, params.cq_off.ring_mask, 1)?;
            check_ring_field::<IoUringCqe>(
                cq_effective_len,
                params.cq_off.cqes,
                params.cq_entries as usize,
            )?;

            // SAFETY: every offset above was validated in-bounds and properly
            // aligned within the live `sq_ptr` / `cq_ptr` page-aligned mappings.
            let (sq_mask, cq_mask) = unsafe {
                let sq_m = *ring
                    .sq_ptr
                    .add(params.sq_off.ring_mask as usize)
                    .cast::<u32>();
                let cq_m = *ring
                    .cq_ptr
                    .add(params.cq_off.ring_mask as usize)
                    .cast::<u32>();
                (sq_m, cq_m)
            };
            if sq_mask != params.sq_entries - 1 || cq_mask != params.cq_entries - 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "io_uring ring mask mismatch",
                ));
            }

            // SAFETY: offsets validated in-bounds and aligned above.
            unsafe {
                ring.sq_tail = ring
                    .sq_ptr
                    .add(params.sq_off.tail as usize)
                    .cast::<AtomicU32>();
                ring.sq_array = ring.sq_ptr.add(params.sq_off.array as usize).cast::<u32>();
                ring.cq_head = ring
                    .cq_ptr
                    .add(params.cq_off.head as usize)
                    .cast::<AtomicU32>();
                ring.cq_tail = ring
                    .cq_ptr
                    .add(params.cq_off.tail as usize)
                    .cast::<AtomicU32>();
                ring.cqes = ring
                    .cq_ptr
                    .add(params.cq_off.cqes as usize)
                    .cast::<IoUringCqe>();
            }
            ring.sq_mask = sq_mask;
            ring.sq_entries = params.sq_entries;
            ring.cq_mask = cq_mask;
            Ok(ring)
        }

        pub(super) fn is_poisoned(&self) -> bool {
            self.poisoned
        }

        pub(super) fn inflight_leaked(&self) -> bool {
            self.inflight_leaked
        }

        /// Submit a batch of aligned `IORING_OP_READ` requests and wait until
        /// every submitted SQE has completed (even on I/O errors, guaranteeing
        /// the kernel retains zero references to `arena` when this returns).
        ///
        /// Returns total bytes fetched from the file on success.
        pub(super) fn read_spans(
            &mut self,
            fd: RawFd,
            is_direct: bool,
            spans: &[BlockSpan],
            arena: &mut [u8],
            block: usize,
        ) -> io::Result<u64> {
            debug_assert!(spans.len() <= self.sq_entries as usize);
            if spans.is_empty() {
                return Ok(0);
            }

            // Per-span progress for rare partial reads or `EAGAIN`/`EINTR` retries.
            let mut done = [0usize; super::BATCH_MAX_SPANS];
            let mut pending_indices = [0usize; super::BATCH_MAX_SPANS];
            let mut pending_len = spans.len();
            for (i, slot) in pending_indices[..pending_len].iter_mut().enumerate() {
                *slot = i;
            }
            let mut total_fetched = 0u64;
            let mut results = [0i32; super::BATCH_MAX_SPANS];

            while pending_len > 0 {
                let batch_n = pending_len as u32;
                // SAFETY: `sq_tail`, `sqes_ptr`, and `sq_array` are validated
                // in-bounds pointers into the live ring mappings owned by
                // `&mut self`. Every `span.buf_off + done[idx]..span.buf_off +
                // span.align_len` is strictly in-bounds of `arena` and disjoint
                // across `spans`.
                unsafe {
                    let tail = (*self.sq_tail).load(Ordering::Relaxed);
                    for (pos, &span_idx) in pending_indices[..pending_len].iter().enumerate() {
                        let span = spans[span_idx];
                        let cur_done = done[span_idx];
                        let rem = span.align_len - cur_done;
                        debug_assert!(span.buf_off + span.align_len <= arena.len());
                        let slot = (tail.wrapping_add(pos as u32) & self.sq_mask) as usize;
                        *self.sqes_ptr.add(slot) = IoUringSqe {
                            opcode: IORING_OP_READ,
                            fd,
                            off: span.align_start + cur_done as u64,
                            addr: arena.as_mut_ptr().add(span.buf_off + cur_done) as u64,
                            len: rem.min(super::MAX_SINGLE_READ) as u32,
                            user_data: span_idx as u64,
                            ..IoUringSqe::default()
                        };
                        *self.sq_array.add(slot) = slot as u32;
                    }
                    // Release publishes every SQE and `sq_array` write before
                    // the kernel observes the advanced `sq_tail`.
                    (*self.sq_tail).store(tail.wrapping_add(batch_n), Ordering::Release);
                }

                // Submit all `batch_n` SQEs and drain every completion before
                // examining errors, so `arena` is never touched by the kernel
                // after this function returns.
                let mut unsubmitted = batch_n;
                let mut reaped = 0u32;
                let mut submit_err: Option<io::Error> = None;

                while reaped < batch_n {
                    // Reap any already-available CQEs first.
                    // SAFETY: `cq_head`, `cq_tail`, and `cqes` are validated
                    // in-bounds ring pointers; Acquire pairs with kernel's
                    // CQE write release, and Release publishes updated `cq_head`.
                    unsafe {
                        let mut head = (*self.cq_head).load(Ordering::Relaxed);
                        let tail = (*self.cq_tail).load(Ordering::Acquire);
                        while head != tail && reaped < batch_n {
                            let cqe = *self.cqes.add((head & self.cq_mask) as usize);
                            let idx = cqe.user_data as usize;
                            if idx < spans.len() {
                                results[idx] = cqe.res;
                            }
                            head = head.wrapping_add(1);
                            reaped += 1;
                        }
                        (*self.cq_head).store(head, Ordering::Release);
                    }
                    if reaped >= batch_n {
                        break;
                    }
                    let submitted_so_far = batch_n - unsubmitted;
                    if submit_err.is_some() && reaped >= submitted_so_far {
                        // All actually-submitted SQEs have finished draining.
                        break;
                    }
                    let want_complete = if submit_err.is_some() {
                        submitted_so_far - reaped
                    } else {
                        batch_n - reaped
                    };
                    let to_submit = if submit_err.is_some() { 0 } else { unsubmitted };

                    // SAFETY: `ring_fd` is live; `null` sigset with size 0 is
                    // standard `io_uring_enter(2)` without signal mask change.
                    let rc = unsafe {
                        libc::syscall(
                            SYS_IO_URING_ENTER,
                            self.ring_fd as libc::c_uint,
                            to_submit as libc::c_uint,
                            want_complete as libc::c_uint,
                            IORING_ENTER_GETEVENTS as libc::c_uint,
                            ptr::null::<libc::c_void>(),
                            0usize,
                        )
                    };
                    if rc >= 0 {
                        unsubmitted = unsubmitted.saturating_sub(rc as u32);
                    } else {
                        let err = io::Error::last_os_error();
                        if matches!(
                            err.raw_os_error(),
                            Some(libc::EINTR) | Some(libc::EAGAIN) | Some(libc::EBUSY)
                        ) {
                            continue;
                        }
                        if submit_err.is_none() {
                            submit_err = Some(err);
                        } else {
                            // Unrecoverable enter failure while draining: mark
                            // `inflight_leaked` if any submitted SQE has not
                            // yet completed so the caller detaches the arena
                            // instead of risking reuse while kernel DMA runs.
                            if reaped < (batch_n - unsubmitted) {
                                self.inflight_leaked = true;
                            }
                            break;
                        }
                    }
                }

                if let Some(err) = submit_err {
                    // `sq_tail` may still be ahead of the kernel's `sq_head` if
                    // `io_uring_enter` failed before consuming every SQE; mark
                    // poisoned so the caller drops this ring rather than reusing it.
                    self.poisoned = true;
                    return Err(err);
                }

                // Evaluate every CQE in deterministic span order.
                let mut next_pending_len = 0usize;
                for i in 0..pending_len {
                    let span_idx = pending_indices[i];
                    let span = spans[span_idx];
                    let res = results[span_idx];
                    if res < 0 {
                        let errno = -res;
                        if errno == libc::EINTR || errno == libc::EAGAIN {
                            pending_indices[next_pending_len] = span_idx;
                            next_pending_len += 1;
                            continue;
                        }
                        return Err(io::Error::from_raw_os_error(errno));
                    }
                    let got = res as usize;
                    total_fetched += got as u64;
                    done[span_idx] += got;
                    let have_end = span.align_start + done[span_idx] as u64;
                    if have_end < span.req_end {
                        if got == 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "read past end of file",
                            ));
                        }
                        // For `O_DIRECT`, a mid-block partial read before EOF
                        // cannot resume at an unaligned offset; buffered reads
                        // may validly return short and resume at any byte offset.
                        if is_direct && !done[span_idx].is_multiple_of(block.max(1)) {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "short unaligned read before requested range end",
                            ));
                        }
                        pending_indices[next_pending_len] = span_idx;
                        next_pending_len += 1;
                    }
                }
                pending_len = next_pending_len;
            }

            Ok(total_fetched)
        }
    }
}

/// Positional exact read for one [`BlockSpan`] directly into `[dst, dst + align_len)`.
///
/// # Safety
/// `fd` must remain an open readable descriptor and `[dst, dst + span.align_len)`
/// must remain a live, exclusively writable buffer for the entire call.
#[cfg(unix)]
unsafe fn pread_span_raw(
    fd: RawFd,
    is_direct: bool,
    span: BlockSpan,
    dst: *mut u8,
    block: usize,
    cancelled: &AtomicBool,
) -> (io::Result<()>, u64) {
    let mut done = 0usize;
    let mut fetched = 0u64;
    while span.align_start + (done as u64) < span.req_end {
        if cancelled.load(Ordering::Acquire) {
            return (Ok(()), fetched);
        }
        let want = (span.align_len - done).min(MAX_SINGLE_READ);
        let offset = span.align_start + done as u64;
        #[cfg(target_os = "linux")]
        let n = {
            let Ok(raw_off) = libc::off64_t::try_from(offset) else {
                return (
                    Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "read offset overflows off64_t",
                    )),
                    fetched,
                );
            };
            // SAFETY: caller guarantees `fd` is open and `[dst, dst + align_len)`
            // is exclusively writable; `done + want <= span.align_len`.
            unsafe { libc::pread64(fd, dst.add(done).cast::<libc::c_void>(), want, raw_off) }
        };
        #[cfg(not(target_os = "linux"))]
        let n = {
            let Ok(raw_off) = libc::off_t::try_from(offset) else {
                return (
                    Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "read offset overflows off_t",
                    )),
                    fetched,
                );
            };
            // SAFETY: caller guarantees `fd` is open and `[dst, dst + align_len)`
            // is exclusively writable; `done + want <= span.align_len`.
            unsafe { libc::pread(fd, dst.add(done).cast::<libc::c_void>(), want, raw_off) }
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return (Err(err), fetched);
        }
        if n == 0 {
            return (
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "read past end of file",
                )),
                fetched,
            );
        }
        let got = n as usize;
        fetched += got as u64;
        done += got;
        if span.align_start + done as u64 >= span.req_end {
            return (Ok(()), fetched);
        }
        if is_direct && !done.is_multiple_of(block.max(1)) {
            return (
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short unaligned read before requested range end",
                )),
                fetched,
            );
        }
    }
    (Ok(()), fetched)
}

#[cfg(unix)]
mod fallback_pool {
    use std::collections::VecDeque;
    use std::io;
    use std::os::unix::io::RawFd;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError};

    use super::{
        pread_span_raw, BlockSpan, DIRECT_BATCH_IDLE_TIMEOUT, DIRECT_BATCH_MAX_HELPERS,
        PARALLEL_PREAD_MIN_SPANS,
    };

    struct BatchPreadJob {
        fd: RawFd,
        is_direct: bool,
        block: usize,
        arena_ptr: usize,
        spans_ptr: usize,
        num_spans: usize,
        next_span: AtomicUsize,
        cancelled: AtomicBool,
        fetched: AtomicU64,
        active_workers: AtomicUsize,
        first_err: Mutex<Option<(usize, io::Error)>>,
        done_mu: Mutex<()>,
        done_cv: Condvar,
    }

    impl BatchPreadJob {
        fn has_work(&self) -> bool {
            !self.cancelled.load(Ordering::Acquire)
                && self.next_span.load(Ordering::Relaxed) < self.num_spans
        }

        fn record_error(&self, span_idx: usize, err: io::Error) {
            self.cancelled.store(true, Ordering::Release);
            let mut slot = self
                .first_err
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match slot.as_ref() {
                Some((prev, _)) if *prev <= span_idx => {}
                _ => *slot = Some((span_idx, err)),
            }
        }

        fn execute_spans(&self) {
            let mut local_fetched = 0u64;
            loop {
                if self.cancelled.load(Ordering::Acquire) {
                    break;
                }
                let idx = self.next_span.fetch_add(1, Ordering::Relaxed);
                if idx >= self.num_spans {
                    break;
                }
                // SAFETY: `CallerBatchGuard::drop` joins every active helper
                // before `spans` or `arena` drops. Each `idx < num_spans` is
                // claimed by at most one worker, yielding pairwise-disjoint
                // destination sub-slices `[arena_ptr + buf_off .. + align_len)`.
                let span = unsafe { *(self.spans_ptr as *const BlockSpan).add(idx) };
                let dst = (self.arena_ptr + span.buf_off) as *mut u8;
                // SAFETY: `fd` and `dst..dst+span.align_len` remain valid until
                // `CallerBatchGuard::drop` drains `active_workers == 0`.
                let (res, got) = unsafe {
                    pread_span_raw(
                        self.fd,
                        self.is_direct,
                        span,
                        dst,
                        self.block,
                        &self.cancelled,
                    )
                };
                local_fetched += got;
                if let Err(err) = res {
                    self.record_error(idx, err);
                    break;
                }
            }
            if local_fetched > 0 {
                self.fetched.fetch_add(local_fetched, Ordering::Relaxed);
            }
        }
    }

    #[derive(Default)]
    struct PoolState {
        queue: VecDeque<Arc<BatchPreadJob>>,
        live_workers: usize,
        idle_workers: usize,
    }

    struct DirectBatchPool {
        state: Mutex<PoolState>,
        work_cv: Condvar,
        max_helpers: usize,
    }

    static DIRECT_BATCH_POOL: LazyLock<DirectBatchPool> = LazyLock::new(|| {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let max_helpers = if cpus <= 1 {
            0
        } else {
            (cpus / 2).clamp(2, DIRECT_BATCH_MAX_HELPERS)
        };
        DirectBatchPool {
            state: Mutex::new(PoolState::default()),
            work_cv: Condvar::new(),
            max_helpers,
        }
    });

    struct WorkerLifeGuard<'a> {
        pool: &'a DirectBatchPool,
        active: bool,
    }

    impl Drop for WorkerLifeGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                let mut st = self
                    .pool
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                st.live_workers = st.live_workers.saturating_sub(1);
            }
        }
    }

    struct WorkerJobGuard<'a> {
        job: &'a BatchPreadJob,
        completed: bool,
    }

    impl Drop for WorkerJobGuard<'_> {
        fn drop(&mut self) {
            if !self.completed {
                self.job.record_error(
                    usize::MAX,
                    io::Error::other("engram direct batch pread worker panicked"),
                );
            }
            if self.job.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _done = self
                    .job
                    .done_mu
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                self.job.done_cv.notify_all();
            }
        }
    }

    struct CallerBatchGuard<'a> {
        pool: &'a DirectBatchPool,
        job: &'a Arc<BatchPreadJob>,
        cancel_on_drop: bool,
    }

    impl Drop for CallerBatchGuard<'_> {
        fn drop(&mut self) {
            if self.cancel_on_drop {
                self.job.cancelled.store(true, Ordering::Release);
            }
            {
                let mut st = self
                    .pool
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                st.queue.retain(|q| !Arc::ptr_eq(q, self.job));
            }
            let mut done = self
                .job
                .done_mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            while self.job.active_workers.load(Ordering::Acquire) != 0 {
                done = self
                    .job
                    .done_cv
                    .wait(done)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    impl DirectBatchPool {
        fn worker_loop(&'static self) {
            let mut life = WorkerLifeGuard {
                pool: self,
                active: true,
            };
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                while st.queue.front().is_some_and(|j| !j.has_work()) {
                    st.queue.pop_front();
                }
                if let Some(job) = st.queue.iter().find(|j| j.has_work()).cloned() {
                    job.active_workers.fetch_add(1, Ordering::AcqRel);
                    drop(st);
                    {
                        let mut guard = WorkerJobGuard {
                            job: &job,
                            completed: false,
                        };
                        job.execute_spans();
                        guard.completed = true;
                    }
                    st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                    continue;
                }
                st.idle_workers += 1;
                let (next_st, timeout) = self
                    .work_cv
                    .wait_timeout(st, DIRECT_BATCH_IDLE_TIMEOUT)
                    .unwrap_or_else(PoisonError::into_inner);
                st = next_st;
                st.idle_workers = st.idle_workers.saturating_sub(1);
                if timeout.timed_out() && !st.queue.iter().any(|j| j.has_work()) {
                    st.live_workers = st.live_workers.saturating_sub(1);
                    life.active = false;
                    return;
                }
            }
        }

        fn execute(
            &'static self,
            fd: RawFd,
            is_direct: bool,
            spans: &[BlockSpan],
            arena: &mut [u8],
            block: usize,
        ) -> io::Result<u64> {
            if spans.len() < PARALLEL_PREAD_MIN_SPANS || self.max_helpers == 0 {
                let never = AtomicBool::new(false);
                let mut total = 0u64;
                for &span in spans {
                    debug_assert!(span.buf_off + span.align_len <= arena.len());
                    // SAFETY: `fd` is live and `arena[buf_off..buf_off+align_len]`
                    // is exclusively writable by `&mut [u8]`.
                    let (res, got) = unsafe {
                        pread_span_raw(
                            fd,
                            is_direct,
                            span,
                            arena.as_mut_ptr().add(span.buf_off),
                            block,
                            &never,
                        )
                    };
                    total += got;
                    res?;
                }
                return Ok(total);
            }

            let job = Arc::new(BatchPreadJob {
                fd,
                is_direct,
                block,
                arena_ptr: arena.as_mut_ptr() as usize,
                spans_ptr: spans.as_ptr() as usize,
                num_spans: spans.len(),
                next_span: AtomicUsize::new(0),
                cancelled: AtomicBool::new(false),
                fetched: AtomicU64::new(0),
                active_workers: AtomicUsize::new(0),
                first_err: Mutex::new(None),
                done_mu: Mutex::new(()),
                done_cv: Condvar::new(),
            });
            let helpers_needed = (spans.len() / 2).min(self.max_helpers);
            let to_spawn = {
                let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                st.queue.push_back(Arc::clone(&job));
                let to_wake = helpers_needed.min(st.idle_workers);
                if to_wake > 0 {
                    if to_wake >= st.idle_workers {
                        self.work_cv.notify_all();
                    } else {
                        for _ in 0..to_wake {
                            self.work_cv.notify_one();
                        }
                    }
                }
                let deficit = helpers_needed.saturating_sub(st.idle_workers);
                let headroom = self.max_helpers.saturating_sub(st.live_workers);
                let spawn_now = deficit.min(headroom);
                st.live_workers += spawn_now;
                spawn_now
            };
            let mut guard = CallerBatchGuard {
                pool: self,
                job: &job,
                cancel_on_drop: true,
            };
            for _ in 0..to_spawn {
                let spawned = std::thread::Builder::new()
                    .name("ember-engram-io".into())
                    .spawn(move || self.worker_loop());
                if spawned.is_err() {
                    let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                    st.live_workers = st.live_workers.saturating_sub(1);
                }
            }
            job.execute_spans();
            guard.cancel_on_drop = false;
            drop(guard);

            let err = job
                .first_err
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .map(|(_, e)| e);
            match err {
                Some(e) => Err(e),
                None => Ok(job.fetched.load(Ordering::Relaxed)),
            }
        }
    }

    pub(super) fn read_spans_pread(
        fd: RawFd,
        is_direct: bool,
        spans: &[BlockSpan],
        arena: &mut [u8],
        block: usize,
    ) -> io::Result<u64> {
        DIRECT_BATCH_POOL.execute(fd, is_direct, spans, arena, block)
    }
}

#[derive(Debug, Default)]
enum RingState {
    #[default]
    Untried,
    #[cfg(target_os = "linux")]
    Ready(linux_uring::IoUring),
    Unavailable,
}

/// Per-[`super::RowSource`] batched direct-I/O scratch and lazy `io_uring`
/// ring.
///
/// Stays completely zero-sized on populated-mapping sources (`0 B` heap, zero
/// syscalls, zero descriptors).
#[derive(Debug, Default)]
pub(super) struct DirectBatchState {
    ring: RingState,
    arena: AlignedArena,
    pub(super) spans: Vec<BlockSpan>,
    pub(super) placements: Vec<RunPlacement>,
}

impl DirectBatchState {
    #[cfg(test)]
    pub(super) fn new_without_uring_for_test() -> Self {
        Self {
            ring: RingState::Unavailable,
            arena: AlignedArena::default(),
            spans: Vec::new(),
            placements: Vec::new(),
        }
    }

    /// Execute the planned `self.spans` into `self.arena` using Linux `io_uring`
    /// when available, automatically falling back to parallel `pread64` when
    /// `io_uring_setup` is blocked (e.g., container seccomp) or on non-Linux.
    ///
    /// Also mirrors [`DirectReader::read_exact_at`]'s `DirectIoMode::Auto`
    /// fallback if the filesystem refuses an `O_DIRECT` transfer mid-batch.
    pub(super) fn execute_batch(
        &mut self,
        reader: &mut DirectReader,
        arena_bytes: usize,
        logical_requested_bytes: u64,
    ) -> io::Result<(&[u8], &[RunPlacement], usize)> {
        let block = reader.block().max(1);
        if self.spans.is_empty() {
            let arena = self.arena.slice(arena_bytes, block);
            return Ok((&arena[..0], &self.placements, 0));
        }

        #[cfg(unix)]
        {
            // Lazily initialize `io_uring` once on the worker thread.
            #[cfg(target_os = "linux")]
            if matches!(self.ring, RingState::Untried) {
                self.ring = match linux_uring::IoUring::new() {
                    Ok(ring) => RingState::Ready(ring),
                    Err(_) => RingState::Unavailable,
                };
            }

            loop {
                let (fd, is_direct, block) = reader.active_raw_fd_and_direct();
                let mut used_uring = false;
                let mut leaked_arena = false;
                let res = {
                    let arena = self.arena.slice(arena_bytes, block);
                    match &mut self.ring {
                        #[cfg(target_os = "linux")]
                        RingState::Ready(ring) => {
                            used_uring = true;
                            let out = ring.read_spans(fd, is_direct, &self.spans, arena, block);
                            if ring.inflight_leaked() {
                                leaked_arena = true;
                            }
                            if ring.is_poisoned() {
                                self.ring = RingState::Unavailable;
                            }
                            out
                        }
                        _ => fallback_pool::read_spans_pread(
                            fd,
                            is_direct,
                            &self.spans,
                            arena,
                            block,
                        ),
                    }
                };
                if leaked_arena {
                    // Kernel may still hold DMA pointers into `self.arena.buf`
                    // after a double `io_uring_enter` failure: detach the
                    // backing buffer rather than freeing or reusing it.
                    let leaked = std::mem::take(&mut self.arena.buf);
                    std::mem::forget(leaked);
                    return Err(res.expect_err("leaked_arena implies Err"));
                }
                match res {
                    Ok(fetched) => {
                        reader.record_io_stats(logical_requested_bytes, fetched);
                        let arena = self.arena.slice(arena_bytes, block);
                        return Ok((&arena[..arena_bytes], &self.placements, self.spans.len()));
                    }
                    Err(err)
                        if used_uring
                            && matches!(
                                err.raw_os_error(),
                                Some(libc::EPERM) | Some(libc::ENOSYS) | Some(libc::EOPNOTSUPP)
                            ) =>
                    {
                        // Seccomp/kernel allowed `io_uring_setup` but refused
                        // `io_uring_enter` or `IORING_OP_READ`: permanently
                        // degrade this source to the parallel pread fallback
                        // and retry the batch cleanly.
                        self.ring = RingState::Unavailable;
                    }
                    Err(err) if is_direct => {
                        // Drop O_DIRECT under `DirectIoMode::Auto` if unsupported,
                        // then retry the batch once on the buffered descriptor.
                        reader.fallback_direct_if_auto(err)?;
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        #[cfg(not(unix))]
        {
            let _ = logical_requested_bytes;
            let arena = self.arena.slice(arena_bytes, block);
            for span in &self.spans {
                let req_len = (span.req_end - span.align_start) as usize;
                let dst = &mut arena[span.buf_off..span.buf_off + req_len];
                reader.read_exact_at(span.align_start, dst)?;
            }
            Ok((&arena[..arena_bytes], &self.placements, self.spans.len()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fixture(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ember-engram-direct-batch-{}-{tag}.bin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write fixture");
        path
    }

    #[test]
    fn block_span_coalescer_merges_same_block_and_adjacent_blocks_without_overread() {
        // 256 B rows, 4096 B block -> 16 rows per block.
        // Rows 0 and 15 sit in block 0; row 16 sits in block 1 (adjacent);
        // row 100 sits in block 6 (distant: must NOT be merged across blocks 2..5!).
        let runs = [(0u64, 1u64), (15, 1), (16, 2), (100, 1)];
        let mut run_idx = 0usize;
        let mut row_done = 0u64;
        let mut spans = Vec::new();
        let mut placements = Vec::new();
        let arena_bytes = plan_next_batch(
            &runs,
            &mut run_idx,
            &mut row_done,
            0,
            256,
            16_384,
            4096,
            &mut spans,
            &mut placements,
        )
        .expect("plan");

        assert_eq!(run_idx, runs.len());
        assert_eq!(row_done, 0);
        // Blocks 0+1 merge into ONE 8 KiB span; block 6 is a separate 4 KiB span.
        assert_eq!(spans.len(), 2, "expected 2 coalesced spans, got {spans:?}");
        assert_eq!(spans[0].align_start, 0);
        assert_eq!(spans[0].align_len, 8192);
        assert_eq!(spans[0].req_end, 18 * 256);
        assert_eq!(spans[1].align_start, 6 * 4096);
        assert_eq!(spans[1].align_len, 4096);
        assert_eq!(spans[1].req_end, 101 * 256);
        assert_eq!(arena_bytes, 12_288);
        assert_eq!(placements.len(), 4);
        assert_eq!(placements[0].arena_off, 0);
        assert_eq!(placements[1].arena_off, 15 * 256);
        assert_eq!(placements[2].arena_off, 16 * 256);
        assert_eq!(placements[3].arena_off, 8192 + (100 * 256 - 6 * 4096));
    }

    #[test]
    fn batch_reader_matches_direct_reader_across_aligned_unaligned_and_partial_eof() {
        const ROWS: u64 = 4_096;
        const W_ROW: u64 = 256;
        // Include an unaligned prefix AND a non-4KiB tail at EOF (`+ 512` bytes).
        for padding in [0usize, 128, 4096 + 64] {
            let total_len = padding + (ROWS * W_ROW) as usize;
            let raw: Vec<u8> = (0..total_len)
                .map(|i| ((i.wrapping_mul(131) ^ (i >> 7) ^ 0x5A) & 0xff) as u8)
                .collect();
            let path = write_fixture(&format!("parity-{padding}"), &raw);

            // Scattered runs including: same-block pairs, adjacent blocks, >64
            // disjoint blocks (step 32 rows = 8 KiB apart -> 120+ spans ->
            // multi-batch), first row, and exact EOF-adjacent final row.
            let mut runs: Vec<(u64, u64)> = Vec::new();
            runs.push((0, 1));
            runs.push((3, 2)); // same 4 KiB block as row 0
            runs.push((15, 3)); // crosses block 0 -> block 1
            for r in (48..ROWS - 4).step_by(32) {
                runs.push((r, 1 + (r % 3)));
            }
            runs.push((ROWS - 1, 1)); // exact final row near unaligned EOF

            for force_no_uring in [false, true] {
                let mut reader = DirectReader::open(&path).expect("direct open");
                let mut batch = if force_no_uring {
                    DirectBatchState::new_without_uring_for_test()
                } else {
                    DirectBatchState::default()
                };
                let mut run_idx = 0usize;
                let mut row_done = 0u64;
                let mut batches = 0usize;
                let mut checked_runs = 0usize;
                while run_idx < runs.len() {
                    let arena_bytes = plan_next_batch(
                        &runs,
                        &mut run_idx,
                        &mut row_done,
                        padding as u64,
                        W_ROW,
                        16_384,
                        reader.block(),
                        &mut batch.spans,
                        &mut batch.placements,
                    )
                    .expect("plan batch");
                    let logical_bytes: u64 =
                        batch.placements.iter().map(|p| p.byte_len as u64).sum();
                    let (arena, placements, span_count) = batch
                        .execute_batch(&mut reader, arena_bytes, logical_bytes)
                        .expect("execute batch");
                    assert!(span_count > 0 && span_count <= BATCH_MAX_SPANS);
                    for p in placements {
                        let got = &arena[p.arena_off..p.arena_off + p.byte_len];
                        let want_start = padding + (p.first_row * W_ROW) as usize;
                        let want = &raw[want_start..want_start + p.byte_len];
                        assert_eq!(
                            got, want,
                            "mismatch at padding={padding} no_uring={force_no_uring} row={}",
                            p.first_row
                        );
                        checked_runs += 1;
                    }
                    batches += 1;
                }
                assert!(batches >= 2, "expected multi-batch exercise, got {batches}");
                assert_eq!(checked_runs, runs.len());
                assert!(reader.io_stats().fetched > 0);
            }
            std::fs::remove_file(&path).ok();
        }
    }

    #[test]
    fn batch_reader_refuses_truncated_file_with_unexpected_eof() {
        let raw = vec![0xABu8; 4096 + 200];
        let path = write_fixture("short-eof", &raw);
        for force_no_uring in [false, true] {
            let mut reader = DirectReader::open(&path).expect("open");
            let mut batch = if force_no_uring {
                DirectBatchState::new_without_uring_for_test()
            } else {
                DirectBatchState::default()
            };
            // Request 256 bytes starting at 4096 (ends at 4352 > file len 4296).
            let runs = [(16u64, 1u64)];
            let mut run_idx = 0usize;
            let mut row_done = 0u64;
            let arena_bytes = plan_next_batch(
                &runs,
                &mut run_idx,
                &mut row_done,
                0,
                256,
                16_384,
                reader.block(),
                &mut batch.spans,
                &mut batch.placements,
            )
            .expect("plan");
            let err = batch
                .execute_batch(&mut reader, arena_bytes, 256)
                .expect_err("truncated read must fail");
            assert_eq!(
                err.kind(),
                io::ErrorKind::UnexpectedEof,
                "expected UnexpectedEof, got {err:?}"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn unaligned_large_run_stays_strictly_within_batch_max_bytes() {
        // Regression test for PR #2684 review note 4: a single run > 4 MiB
        // starting at an unaligned file offset must never produce an aligned
        // arena exceeding BATCH_MAX_BYTES (4 MiB).
        let runs = [(0u64, 32_768u64)]; // 32,768 * 256 B = 8 MiB
        let mut run_idx = 0usize;
        let mut row_done = 0u64;
        let mut spans = Vec::new();
        let mut placements = Vec::new();
        let mut total_rows = 0u64;
        while run_idx < runs.len() {
            let arena_bytes = plan_next_batch(
                &runs,
                &mut run_idx,
                &mut row_done,
                3_968, // unaligned file base (4096 - 128)
                256,
                16_384,
                4096,
                &mut spans,
                &mut placements,
            )
            .expect("plan");
            assert!(
                arena_bytes <= BATCH_MAX_BYTES,
                "arena_bytes {arena_bytes} exceeded BATCH_MAX_BYTES {BATCH_MAX_BYTES}"
            );
            total_rows += placements.iter().map(|p| p.count).sum::<u64>();
        }
        assert_eq!(total_rows, 32_768);
    }
}
