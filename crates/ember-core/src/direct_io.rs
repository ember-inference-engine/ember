//! Direct-I/O reads for payload-2 data segments.
//!
//! The payload-2 loader streams multi-gigabyte segments from disk and must not
//! pay for the page cache twice. [`DirectReader`] opens the file with
//! `O_DIRECT` and issues positional `pread(2)` calls, falling back to ordinary
//! buffered reads (a second, non-`O_DIRECT` handle) whenever the platform or
//! filesystem refuses direct I/O.
//!
//! Direct I/O constrains the file offset, the transfer length *and* the buffer
//! address to the logical block size. Callers ask for arbitrary byte ranges, so
//! `read_exact_at` routes each call through one of three paths:
//!
//! * the caller's slice is aligned and the range is block-aligned: read
//!   straight into `out`;
//! * an unaligned direct request bounces through reusable scratch; when only
//!   a large request's tail is unaligned, its whole blocks go straight to `out`;
//! * the handle is buffered (or direct I/O was refused): buffered `pread`.
//!
//! Every path loops on short reads and turns a read that crosses EOF into
//! [`std::io::ErrorKind::UnexpectedEof`] rather than zero-filling.
//!
//! The policy is [`DirectIoMode::Auto`]: `DirectReader::open` tries `O_DIRECT`
//! and falls back to buffered reads with a single loud warning per source path
//! when the filesystem or kernel rejects direct I/O.
//! error instead of silently degrading.

use std::collections::BTreeSet;
#[cfg(unix)]
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::{Arc, Condvar, PoisonError};
use std::sync::{LazyLock, Mutex};
#[cfg(unix)]
use std::time::Duration;

/// Smallest block size we will honour.
#[cfg(unix)]
const MIN_BLOCK: usize = 512;
/// Largest block size we will honour (1 MiB).
#[cfg(unix)]
const MAX_BLOCK: usize = 1 << 20;
/// Preferred aligned scratch size. It grows to at least one block. The
/// payload loader reads 64 MiB pieces; a 4 MiB bounce chunk keeps an unaligned
/// request at 16 `pread`s instead of 1024 while staying cheap per reader.
const SCRATCH_CHUNK: usize = 4 << 20;
/// Upper bound for a single `pread`, well inside `MAX_RW_COUNT`.
#[cfg(unix)]
const MAX_PREAD: usize = 1 << 30;
/// Minimum transfer length before [`DirectReader::read_exact_at`] stripes
/// positional `pread`s across concurrent threads sharing the same `File`
/// descriptor (raising NVMe queue depth without reopening file handles).
#[cfg(unix)]
const PARALLEL_READ_MIN_BYTES: usize = 16 << 20;
/// Target per-stripe size (8 MiB) for dynamic work-stealing parallel `pread`s
/// on transfers `>= PARALLEL_READ_MIN_BYTES`.
#[cfg(unix)]
const PARALLEL_READ_TARGET_STRIPE: usize = 8 << 20;
/// Preferred stripe boundary alignment (2 MiB), matching THP hugepage and
/// NVMe multi-block boundaries while remaining a multiple of every `block`.
#[cfg(unix)]
const PARALLEL_READ_STRIPE_ALIGN: usize = 2 << 20;
/// Maximum process-wide helper threads kept in [`READ_POOL`]. Combined with 4
/// calling rank threads, 12 helpers give up to 16 concurrent `pread`s across a
/// 4-rank boot without spawning/joining fresh OS threads on every 64 MiB chunk
/// or exploding nested thread counts during parallel Engram scale loading.
#[cfg(unix)]
const PARALLEL_READ_MAX_HELPERS: usize = 12;
/// Minimum process-wide helper-thread ceiling on multi-CPU hosts (`cpus >= 2`).
#[cfg(unix)]
const PARALLEL_READ_MIN_HELPERS: usize = 3;
/// Idle timeout after which [`READ_POOL`] helper threads exit cleanly so zero
/// boot-read workers linger during live serving.
#[cfg(unix)]
const PARALLEL_READ_IDLE_TIMEOUT: Duration = Duration::from_secs(5);
/// Block size assumed on platforms without `blksize()`.
#[cfg(not(unix))]
const DEFAULT_BLOCK: usize = 4096;

/// Direct-I/O policy for [`DirectReader`].
///
/// Production opens always use [`DirectIoMode::Auto`]; `Off` and `Required`
/// remain available to internal unit tests via `DirectReader::open_with_mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DirectIoMode {
    /// Try `O_DIRECT`, fall back to buffered reads with one warning per path.
    #[default]
    Auto,
    /// Never open with `O_DIRECT`; always read buffered, without warning.
    Off,
    /// `O_DIRECT` open failures and refused direct transfers are errors.
    Required,
}

impl DirectIoMode {
    /// Parses an exact, case-sensitive policy name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "off" => Some(Self::Off),
            "required" => Some(Self::Required),
            _ => None,
        }
    }
}

/// Cumulative byte counters for a [`DirectReader`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStats {
    /// Bytes callers asked [`DirectReader::read_exact_at`] to deliver.
    pub requested: u64,
    /// Bytes actually requested from the device.
    ///
    /// Aligned direct reads and buffered fallbacks count the requested length;
    /// bounce reads count the aligned lengths handed to `pread`, which can
    /// exceed `requested` by up to two blocks per chunk.
    pub fetched: u64,
}

/// A positional reader that prefers `O_DIRECT` and degrades to buffered I/O.
///
/// The buffered handle is always open: it is what [`DirectReader::buffered`]
/// exposes for streaming, and what reads fall back to when direct I/O is
/// unavailable for this file.
#[derive(Debug)]
pub struct DirectReader {
    buffered: File,
    direct: Option<File>,
    block: usize,
    scratch: Scratch,
    #[cfg_attr(not(unix), allow(dead_code))]
    path: PathBuf,
    #[cfg_attr(not(unix), allow(dead_code))]
    mode: DirectIoMode,
    fallback_reason: Option<String>,
    stats: IoStats,
}

impl DirectReader {
    /// Opens `path` read-only under [`DirectIoMode::Auto`].
    ///
    /// Failure to open with `O_DIRECT` is not an error: the handle reports
    /// `is_direct() == false`, reads buffered, and warns once per source path.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::open_with_mode(path, DirectIoMode::Auto)
    }

    /// Opens `path` with an explicit policy (test seam for [`DirectIoMode`]).
    fn open_with_mode(path: impl AsRef<Path>, mode: DirectIoMode) -> io::Result<Self> {
        let path = path.as_ref();
        let buffered = File::open(path)?;
        #[cfg(unix)]
        let block = {
            use std::os::unix::fs::MetadataExt;
            normalize_block(buffered.metadata()?.blksize())
        };
        #[cfg(not(unix))]
        let block = DEFAULT_BLOCK;

        let direct_result = match mode {
            DirectIoMode::Off => None,
            DirectIoMode::Auto | DirectIoMode::Required => Some(open_direct(path)),
        };
        let mut fallback_reason = None;
        let direct = match direct_result {
            None => None,
            Some(Ok(file)) => Some(file),
            Some(Err(e)) => {
                if mode == DirectIoMode::Required {
                    return Err(io::Error::new(
                        e.kind(),
                        format!("direct I/O required for {}: {e}", path.display()),
                    ));
                }
                let reason = e.to_string();
                warn_auto_fallback(path, &reason);
                fallback_reason = Some(reason);
                None
            }
        };

        Ok(Self {
            buffered,
            direct,
            block,
            scratch: Scratch::new(block),
            path: path.to_path_buf(),
            mode,
            fallback_reason,
            stats: IoStats::default(),
        })
    }

    /// Open a second handle over the same path and policy.
    ///
    /// A read-ahead worker needs its own `Scratch` and file handle; sharing
    /// the foreground reader would serialize every positional read behind one
    /// mutable scratch buffer. The policy is preserved so a boot that required
    /// direct I/O cannot silently reopen buffered.
    pub fn reopen(&self) -> io::Result<Self> {
        Self::open_with_mode(&self.path, self.mode)
    }

    /// True when the handle is `O_DIRECT` (not fallen back).
    pub fn is_direct(&self) -> bool {
        self.direct.is_some()
    }

    /// Why this handle reads buffered instead of direct, if it fell back.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Cumulative bytes requested by callers and fetched from the device.
    pub fn io_stats(&self) -> IoStats {
        self.stats
    }

    /// Required alignment in bytes (logical block size; power of two).
    pub fn block(&self) -> usize {
        self.block
    }

    /// Raw descriptor, direct-I/O flag, and logical block size for crate-internal
    /// batched positional reads (such as Engram's `io_uring` / parallel `O_DIRECT`
    /// row gatherer).
    #[cfg(unix)]
    pub(crate) fn active_raw_fd_and_direct(&self) -> (std::os::unix::io::RawFd, bool, usize) {
        use std::os::unix::io::AsRawFd;
        match self.direct.as_ref() {
            Some(file) => (file.as_raw_fd(), true, self.block),
            None => (self.buffered.as_raw_fd(), false, self.block),
        }
    }

    /// Account for a crate-internal batched read in [`Self::io_stats`].
    pub(crate) fn record_io_stats(&mut self, requested: u64, fetched: u64) {
        self.stats.requested = self.stats.requested.saturating_add(requested);
        self.stats.fetched = self.stats.fetched.saturating_add(fetched);
    }

    /// Handle an `O_DIRECT` error observed by a crate-internal batched reader
    /// using the exact same policy as [`Self::read_exact_at`]: under
    /// [`DirectIoMode::Auto`], an unsupported-direct errno drops the direct
    /// handle, warns once per path, and returns `Ok(())` so the caller can
    /// retry buffered; any other error or [`DirectIoMode::Required`] returns
    /// `Err(err)`.
    #[cfg(unix)]
    pub(crate) fn fallback_direct_if_auto(&mut self, err: io::Error) -> io::Result<()> {
        if self.direct.is_some() && is_unsupported(&err) && self.mode != DirectIoMode::Required {
            self.direct = None;
            let reason = err.to_string();
            warn_auto_fallback(&self.path, &reason);
            self.fallback_reason = Some(reason);
            Ok(())
        } else {
            Err(err)
        }
    }

    /// Positional read that fills `out` exactly.
    ///
    /// Uses `O_DIRECT` + `pread` when offset, length and buffer address permit,
    /// an aligned bounce buffer otherwise, and buffered `pread` as the
    /// fallback. A range that crosses EOF yields `UnexpectedEof`; an
    /// `offset + len` overflow yields `InvalidInput`.
    pub fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        check_span(offset, out.len() as u64)?;
        if out.is_empty() {
            return Ok(());
        }
        self.stats.requested += out.len() as u64;

        #[cfg(unix)]
        {
            let block = self.block;
            let chunk = self.chunk_len();
            let outcome = match self.direct.as_ref() {
                Some(file) => {
                    let aligned = offset.is_multiple_of(block as u64)
                        && out.len().is_multiple_of(block)
                        && (out.as_ptr() as usize).is_multiple_of(block);
                    Some(if aligned {
                        read_direct_parallel(file, offset, out, block, &mut self.stats)
                    } else {
                        bounce_read(
                            file,
                            &mut self.scratch,
                            block,
                            chunk,
                            offset,
                            out,
                            &mut self.stats,
                        )
                    })
                }
                None => None,
            };
            if let Some(result) = outcome {
                match result {
                    Ok(()) => return Ok(()),
                    // The filesystem/handle refuses this direct transfer.
                    Err(e) if is_unsupported(&e) => {
                        if self.mode == DirectIoMode::Required {
                            return Err(e);
                        }
                        // Drop the direct handle for good, redo the read
                        // buffered, and record why (one warning per path).
                        self.direct = None;
                        let reason = e.to_string();
                        warn_auto_fallback(&self.path, &reason);
                        self.fallback_reason = Some(reason);
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        self.stats.fetched += out.len() as u64;
        read_buffered_parallel(&self.buffered, offset, out, self.block)
    }

    /// Positional zero-copy read of up to `max_len` bytes starting at `offset`,
    /// borrowing this reader's aligned scratch buffer directly.
    ///
    /// Uses `O_DIRECT` + `pread` when available (reading up to `self.chunk_len()`
    /// aligned bytes and stopping on a block boundary after an unaligned start so
    /// subsequent chunks are block-aligned without re-reading boundary blocks),
    /// falling back to buffered `pread` under the same policy as
    /// [`Self::read_exact_at`]. Returns `UnexpectedEof` if EOF is reached before
    /// satisfying the requested chunk length.
    pub fn read_chunk_at(&mut self, offset: u64, max_len: usize) -> io::Result<&[u8]> {
        check_span(offset, max_len as u64)?;
        if max_len == 0 {
            return Ok(&[]);
        }
        let chunk = self.chunk_len();
        let want = max_len.min(chunk);

        #[cfg(unix)]
        {
            let block = self.block;
            let mask = (block - 1) as u64;
            let align_start = offset & !mask;
            let want_end = offset + want as u64;
            let align_end = match want_end.checked_add(mask) {
                Some(end) => end & !mask,
                None => return Err(eof_error()),
            };
            let read_len = (align_end - align_start).min(chunk as u64) as usize;
            let src = (offset - align_start) as usize;

            let direct_outcome = if let Some(file) = self.direct.as_ref() {
                let buf = self.scratch.slice(read_len);
                Some(pread(file, buf, align_start))
            } else {
                None
            };
            if let Some(result) = direct_outcome {
                match result {
                    Ok(n) => {
                        debug_assert!(n <= read_len);
                        self.stats.fetched += n as u64;
                        let have_end = align_start + n as u64;
                        let take = if have_end > offset {
                            ((have_end - offset) as usize).min(want)
                        } else {
                            0
                        };
                        if take == 0 || (take < want && n < read_len) {
                            return Err(eof_error());
                        }
                        self.stats.requested += take as u64;
                        return Ok(&self.scratch.slice(read_len)[src..src + take]);
                    }
                    Err(e) if is_unsupported(&e) => {
                        if self.mode == DirectIoMode::Required {
                            return Err(e);
                        }
                        self.direct = None;
                        let reason = e.to_string();
                        warn_auto_fallback(&self.path, &reason);
                        self.fallback_reason = Some(reason);
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        let buf = self.scratch.slice(want);
        read_buffered(&self.buffered, offset, buf)?;
        self.stats.requested += want as u64;
        self.stats.fetched += want as u64;
        Ok(&self.scratch.slice(want)[..want])
    }

    /// Positional buffered read that accounts into [`Self::io_stats`].
    ///
    /// Used for executable-resource spans (compressed cubins and graphs, which
    /// already stream through [`Self::buffered`] and pack thousands of small
    /// spans into one container tensor) so reading each cubin hits the OS page
    /// cache instead of issuing a separate unaligned `O_DIRECT` block transfer
    /// per span. Weight uploads continue to use [`Self::read_exact_at`].
    pub fn read_buffered_exact_at(&mut self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        check_span(offset, out.len() as u64)?;
        if out.is_empty() {
            return Ok(());
        }
        self.stats.requested += out.len() as u64;
        self.stats.fetched += out.len() as u64;
        read_buffered_parallel(&self.buffered, offset, out, self.block)
    }

    /// Copies `len` bytes at `offset` into `out`, writing exactly `len` bytes.
    pub fn copy_to(&mut self, offset: u64, len: u64, out: &mut File) -> io::Result<()> {
        use std::io::Write;

        check_span(offset, len)?;
        let chunk = self.chunk_len();
        let mut buf = vec![0u8; chunk];
        let mut done = 0u64;
        while done < len {
            let n = (len - done).min(chunk as u64) as usize;
            self.read_exact_at(offset + done, &mut buf[..n])?;
            out.write_all(&buf[..n])?;
            done += n as u64;
        }
        Ok(())
    }

    /// Buffered handle for zstd streaming / header parsing.
    pub fn buffered(&self) -> &File {
        &self.buffered
    }

    /// Aligned read chunk used for bounce reads and `copy_to`.
    fn chunk_len(&self) -> usize {
        let base = SCRATCH_CHUNK.max(self.block);
        (base + self.block - 1) & !(self.block - 1)
    }
}

/// Rejects ranges whose end does not fit in a `u64`.
fn check_span(offset: u64, len: u64) -> io::Result<()> {
    match offset.checked_add(len) {
        Some(_) => Ok(()),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "read range overflows u64",
        )),
    }
}

fn eof_error() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "read past end of file")
}

/// Buffered positional read; loops until `out` is filled.
fn read_buffered(file: &File, offset: u64, out: &mut [u8]) -> io::Result<()> {
    let mut done = 0usize;
    while done < out.len() {
        let n = pread(file, &mut out[done..], offset + done as u64)?;
        if n == 0 {
            return Err(eof_error());
        }
        done += n;
    }
    Ok(())
}

/// Dynamic stripe length rounded up to a block-aligned boundary (`2 MiB` when
/// `block` divides `2 MiB`, otherwise `block`) so every sub-slice preserves
/// `O_DIRECT` offset, buffer-address, and length alignment.
#[cfg(unix)]
fn parallel_work_stripe_len(len: usize, block: usize) -> usize {
    let block = block.max(1);
    let align = if block <= PARALLEL_READ_STRIPE_ALIGN
        && PARALLEL_READ_STRIPE_ALIGN.is_multiple_of(block)
    {
        PARALLEL_READ_STRIPE_ALIGN
    } else {
        block
    };
    let target = PARALLEL_READ_TARGET_STRIPE.max(align);
    let stripe = target.div_ceil(align).saturating_mul(align);
    if stripe == 0 || stripe >= len {
        len
    } else {
        stripe
    }
}

/// Positional exact read into raw `[ptr, ptr + len)` using `pread64`/`pread`,
/// retrying `EINTR`, checking `cancelled` between calls, and returning
/// `(Ok(true), fetched)` when all `len` bytes were read, `(Ok(false), fetched)`
/// when halted early by `cancelled`, or `(Err(err), fetched)` on failure.
///
/// # Safety
/// `fd` must remain an open, readable file descriptor and `[ptr, ptr + len)`
/// must remain a live, exclusively writable byte slice for the entire call.
#[cfg(unix)]
unsafe fn pread_exact_raw(
    fd: std::os::unix::io::RawFd,
    mut offset: u64,
    ptr: *mut u8,
    len: usize,
    cancelled: &AtomicBool,
) -> (io::Result<bool>, u64) {
    let mut done = 0usize;
    let mut fetched = 0u64;
    while done < len {
        if cancelled.load(Ordering::Acquire) {
            return (Ok(false), fetched);
        }
        let want = (len - done).min(MAX_PREAD);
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
            // SAFETY: caller guarantees `fd` is open and `[ptr, ptr + len)` is
            // exclusively writable; `done + want <= len`.
            unsafe { libc::pread64(fd, ptr.add(done).cast::<libc::c_void>(), want, raw_off) }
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
            // SAFETY: caller guarantees `fd` is open and `[ptr, ptr + len)` is
            // exclusively writable; `done + want <= len`.
            unsafe { libc::pread(fd, ptr.add(done).cast::<libc::c_void>(), want, raw_off) }
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return (Err(err), fetched);
        }
        if n == 0 {
            return (Err(eof_error()), fetched);
        }
        let got = n as usize;
        fetched += got as u64;
        offset += got as u64;
        done += got;
    }
    (Ok(true), fetched)
}

#[cfg(unix)]
struct ParallelReadJob {
    fd: std::os::unix::io::RawFd,
    base_off: u64,
    base_ptr: usize,
    total_len: usize,
    stripe_len: usize,
    num_stripes: usize,
    next_stripe: AtomicUsize,
    completed_stripes: AtomicUsize,
    cancelled: AtomicBool,
    fetched: AtomicU64,
    /// Number of pool helper threads currently executing inside this job.
    /// Incremented strictly while holding [`ReadPool::state`] while this job is
    /// present in `queue`; [`CallerJobGuard::drop`] removes the job from `queue`
    /// under `state` and blocks on `done_cv` until `active_workers == 0`.
    active_workers: AtomicUsize,
    first_err: Mutex<Option<(usize, io::Error)>>,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

#[cfg(unix)]
impl ParallelReadJob {
    fn has_claimable_work(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire)
            && self.next_stripe.load(Ordering::Relaxed) < self.num_stripes
    }

    fn record_error(&self, stripe_idx: usize, err: io::Error) {
        self.cancelled.store(true, Ordering::Release);
        let mut slot = self
            .first_err
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match slot.as_ref() {
            Some((prev, _)) if *prev <= stripe_idx => {}
            _ => *slot = Some((stripe_idx, err)),
        }
    }

    fn execute_stripes(&self) {
        let mut local_fetched = 0u64;
        loop {
            if self.cancelled.load(Ordering::Acquire) {
                break;
            }
            let idx = self.next_stripe.fetch_add(1, Ordering::Relaxed);
            if idx >= self.num_stripes {
                break;
            }
            let start = idx * self.stripe_len;
            let len = self.stripe_len.min(self.total_len - start);
            let ptr = (self.base_ptr + start) as *mut u8;
            // SAFETY: each `idx` is claimed by at most one thread via atomic
            // `fetch_add`, yielding pairwise-disjoint slices inside
            // `[base_ptr, base_ptr + total_len)`. `CallerJobGuard::drop` joins
            // all helpers before the caller's `&File` or `&mut [u8]` drops.
            let (res, got) = unsafe {
                pread_exact_raw(
                    self.fd,
                    self.base_off + start as u64,
                    ptr,
                    len,
                    &self.cancelled,
                )
            };
            local_fetched += got;
            match res {
                Ok(true) => {
                    self.completed_stripes.fetch_add(1, Ordering::Relaxed);
                }
                Ok(false) => break,
                Err(err) => {
                    self.record_error(idx, err);
                    break;
                }
            }
        }
        if local_fetched > 0 {
            self.fetched.fetch_add(local_fetched, Ordering::Relaxed);
        }
    }
}

#[cfg(unix)]
#[derive(Default)]
struct ReadPoolState {
    queue: VecDeque<Arc<ParallelReadJob>>,
    live_workers: usize,
    idle_workers: usize,
}

/// Lazily spawned, bounded work-stealing `pread` helper pool shared across
/// `DirectReader` instances. Eliminates per-chunk `std::thread::scope` thread
/// creation/teardown (~15,012 spawns across a 4-rank 78.2 GiB/rank boot) and
/// retires idle helpers after [`PARALLEL_READ_IDLE_TIMEOUT`].
#[cfg(unix)]
struct ReadPool {
    state: Mutex<ReadPoolState>,
    work_cv: Condvar,
    max_helpers: usize,
}

#[cfg(unix)]
static READ_POOL: LazyLock<ReadPool> = LazyLock::new(|| {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let max_helpers = if cpus <= 1 {
        0
    } else {
        (cpus / 2).clamp(PARALLEL_READ_MIN_HELPERS, PARALLEL_READ_MAX_HELPERS)
    };
    ReadPool {
        state: Mutex::new(ReadPoolState::default()),
        work_cv: Condvar::new(),
        max_helpers,
    }
});

#[cfg(unix)]
struct WorkerLifeGuard<'a> {
    pool: &'a ReadPool,
    active: bool,
}

#[cfg(unix)]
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

#[cfg(unix)]
struct WorkerJobGuard<'a> {
    job: &'a ParallelReadJob,
    completed: bool,
}

#[cfg(unix)]
impl Drop for WorkerJobGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.job.record_error(
                usize::MAX,
                io::Error::other("parallel read worker panicked"),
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

#[cfg(unix)]
struct CallerJobGuard<'a> {
    pool: &'a ReadPool,
    job: &'a Arc<ParallelReadJob>,
    /// True until the caller finishes `execute_stripes` normally. Setting
    /// `cancelled` only when unwinding ensures in-flight helpers complete their
    /// already-claimed stripes (including any EOF or I/O error) on normal exit.
    cancel_on_drop: bool,
}

#[cfg(unix)]
impl Drop for CallerJobGuard<'_> {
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
            st.queue.retain(|queued| !Arc::ptr_eq(queued, self.job));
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

#[cfg(all(test, unix))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ThreadParallelReadStats {
    ok_jobs: usize,
    expected_stripes: usize,
    eof_err_jobs: usize,
}

#[cfg(all(test, unix))]
thread_local! {
    static THREAD_PARALLEL_STATS: std::cell::Cell<ThreadParallelReadStats> =
        const { std::cell::Cell::new(ThreadParallelReadStats {
            ok_jobs: 0,
            expected_stripes: 0,
            eof_err_jobs: 0,
        }) };
}

#[cfg(unix)]
impl ReadPool {
    fn worker_loop(&'static self) {
        let mut life = WorkerLifeGuard {
            pool: self,
            active: true,
        };
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            while st.queue.front().is_some_and(|j| !j.has_claimable_work()) {
                st.queue.pop_front();
            }
            if let Some(job) = st.queue.iter().find(|j| j.has_claimable_work()).cloned() {
                job.active_workers.fetch_add(1, Ordering::AcqRel);
                drop(st);
                {
                    let mut job_guard = WorkerJobGuard {
                        job: &job,
                        completed: false,
                    };
                    job.execute_stripes();
                    job_guard.completed = true;
                }
                st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            st.idle_workers += 1;
            let (next_st, timeout) = self
                .work_cv
                .wait_timeout(st, PARALLEL_READ_IDLE_TIMEOUT)
                .unwrap_or_else(PoisonError::into_inner);
            st = next_st;
            st.idle_workers = st.idle_workers.saturating_sub(1);
            if timeout.timed_out() && !st.queue.iter().any(|j| j.has_claimable_work()) {
                st.live_workers = st.live_workers.saturating_sub(1);
                life.active = false;
                return;
            }
        }
    }

    fn run_parallel(
        &'static self,
        file: &File,
        offset: u64,
        out: &mut [u8],
        stripe_len: usize,
    ) -> (io::Result<()>, u64) {
        use std::os::unix::io::AsRawFd;
        let total_len = out.len();
        let num_stripes = total_len.div_ceil(stripe_len);
        let job = Arc::new(ParallelReadJob {
            fd: file.as_raw_fd(),
            base_off: offset,
            base_ptr: out.as_mut_ptr() as usize,
            total_len,
            stripe_len,
            num_stripes,
            next_stripe: AtomicUsize::new(0),
            completed_stripes: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            fetched: AtomicU64::new(0),
            active_workers: AtomicUsize::new(0),
            first_err: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let helpers_needed = num_stripes.saturating_sub(1);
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
        let mut guard = CallerJobGuard {
            pool: self,
            job: &job,
            cancel_on_drop: true,
        };
        for _ in 0..to_spawn {
            let spawned = std::thread::Builder::new()
                .name("ember-direct-io".into())
                .spawn(move || self.worker_loop());
            if spawned.is_err() {
                let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                st.live_workers = st.live_workers.saturating_sub(1);
            }
        }
        job.execute_stripes();
        guard.cancel_on_drop = false;
        drop(guard);
        let fetched = job.fetched.load(Ordering::Relaxed);
        let err = job
            .first_err
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .map(|(_, e)| e);
        #[cfg(test)]
        {
            let is_eof = err
                .as_ref()
                .is_some_and(|e| e.kind() == io::ErrorKind::UnexpectedEof);
            let is_ok = err.is_none();
            THREAD_PARALLEL_STATS.with(|cell| {
                let mut s = cell.get();
                if is_ok {
                    s.ok_jobs += 1;
                    s.expected_stripes += num_stripes;
                } else if is_eof {
                    s.eof_err_jobs += 1;
                }
                cell.set(s);
            });
        }
        match err {
            Some(e) => (Err(e), fetched),
            None => {
                let completed = job.completed_stripes.load(Ordering::Acquire);
                if completed != num_stripes || fetched != total_len as u64 {
                    (
                        Err(io::Error::other(format!(
                            "parallel read incomplete ({completed}/{num_stripes} stripes, \
                             {fetched}/{total_len} B)"
                        ))),
                        fetched,
                    )
                } else {
                    (Ok(()), fetched)
                }
            }
        }
    }
}

/// Buffered positional read that stripes transfers `>= 16 MiB` across the
/// shared persistent [`READ_POOL`] using dynamic block-aligned stripes (no
/// extra file descriptors or per-chunk thread spawns).
#[cfg(unix)]
fn read_buffered_parallel(
    file: &File,
    offset: u64,
    out: &mut [u8],
    block: usize,
) -> io::Result<()> {
    if out.len() < PARALLEL_READ_MIN_BYTES || READ_POOL.max_helpers == 0 {
        return read_buffered(file, offset, out);
    }
    let stripe = parallel_work_stripe_len(out.len(), block);
    if stripe >= out.len() {
        return read_buffered(file, offset, out);
    }
    let (res, _) = READ_POOL.run_parallel(file, offset, out, stripe);
    res
}

#[cfg(not(unix))]
fn read_buffered_parallel(
    file: &File,
    offset: u64,
    out: &mut [u8],
    _block: usize,
) -> io::Result<()> {
    read_buffered(file, offset, out)
}

/// One positional read.
#[cfg(unix)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(not(unix))]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = file;
    file.seek(SeekFrom::Start(offset))?;
    file.read(buf)
}

/// Direct read into a buffer that the caller guaranteed block-aligned.
#[cfg(unix)]
fn read_direct(
    file: &File,
    mut offset: u64,
    out: &mut [u8],
    stats: &mut IoStats,
) -> io::Result<()> {
    let mut done = 0usize;
    while done < out.len() {
        let want = (out.len() - done).min(MAX_PREAD);
        let n = pread(file, &mut out[done..done + want], offset)?;
        if n == 0 {
            return Err(eof_error());
        }
        stats.fetched += n as u64;
        offset += n as u64;
        done += n;
    }
    Ok(())
}

/// Direct read into a block-aligned buffer, striping transfers `>= 16 MiB`
/// across the shared persistent [`READ_POOL`] on the same `O_DIRECT` file
/// descriptor using dynamic `8 MiB` block-aligned stripes so every stripe stays
/// block-aligned without bouncing, reopening the file, or spawning per-chunk
/// OS threads.
#[cfg(unix)]
fn read_direct_parallel(
    file: &File,
    offset: u64,
    out: &mut [u8],
    block: usize,
    stats: &mut IoStats,
) -> io::Result<()> {
    if out.len() < PARALLEL_READ_MIN_BYTES || READ_POOL.max_helpers == 0 {
        return read_direct(file, offset, out, stats);
    }
    let stripe = parallel_work_stripe_len(out.len(), block);
    if stripe >= out.len() {
        return read_direct(file, offset, out, stats);
    }
    let (res, fetched) = READ_POOL.run_parallel(file, offset, out, stripe);
    stats.fetched += fetched;
    res
}

/// Direct read of an unaligned request through an aligned scratch buffer.
#[cfg(unix)]
fn bounce_read(
    file: &File,
    scratch: &mut Scratch,
    block: usize,
    chunk: usize,
    offset: u64,
    out: &mut [u8],
    stats: &mut IoStats,
) -> io::Result<()> {
    let mask = (block - 1) as u64;
    let mut done = 0usize;
    while done < out.len() {
        let cur = offset + done as u64;
        let want = out.len() - done;
        // The final upload slot of a run often starts on a block boundary
        // but ends partway through a block. Don't bounce the preceding MiBs.
        // Up to one scratch chunk, bouncing still takes only one pread.
        if want > chunk && cur & mask == 0 && (out[done..].as_ptr() as usize).is_multiple_of(block)
        {
            let bulk = want & !(block - 1);
            if bulk >= PARALLEL_READ_MIN_BYTES {
                read_direct_parallel(file, cur, &mut out[done..done + bulk], block, stats)?;
                done += bulk;
                continue;
            }
            let bulk = bulk.min(MAX_PREAD);
            let n = pread(file, &mut out[done..done + bulk], cur)?;
            if n == 0 {
                return Err(eof_error());
            }
            stats.fetched += n as u64;
            done += n;
            continue;
        }
        let align_start = cur & !mask;
        let want_end = cur + want as u64;
        let align_end = match want_end.checked_add(mask) {
            Some(end) => end & !mask,
            None => return Err(eof_error()),
        };
        let read_len = (align_end - align_start).min(chunk as u64) as usize;

        let buf = scratch.slice(read_len);
        let n = pread(file, buf, align_start)?;
        debug_assert!(n <= read_len);
        stats.fetched += n as u64;

        let have_end = align_start + n as u64;
        let take = if have_end > cur {
            ((have_end - cur) as usize).min(want)
        } else {
            0
        };
        if take > 0 {
            let src = (cur - align_start) as usize;
            out[done..done + take].copy_from_slice(&buf[src..src + take]);
        }
        done += take;
        // A short aligned read is the only way this loop stops making
        // progress: it means EOF was reached before the request was
        // satisfied. Falling short of `want` with a *full* chunk is just
        // chunking, and must continue.
        if take < want && n < read_len {
            return Err(eof_error());
        }
    }
    Ok(())
}

/// True for errors that mean "this handle cannot do direct I/O".
#[cfg(unix)]
fn is_unsupported(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(code)
        if code == libc::EINVAL || code == libc::ENOTSUP || code == libc::ENOSYS)
}

/// Opens `path` with `O_DIRECT`, returning the OS error when refused.
#[cfg(unix)]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

/// Platforms without `O_DIRECT` never satisfy a direct request.
#[cfg(not(unix))]
fn open_direct(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "direct I/O is not supported on this platform",
    ))
}

/// Emits one loud fallback warning per source path for the process lifetime.
fn warn_auto_fallback(path: &Path, reason: &str) {
    static WARNED: LazyLock<Mutex<BTreeSet<PathBuf>>> =
        LazyLock::new(|| Mutex::new(BTreeSet::new()));
    {
        let mut guard = WARNED.lock().unwrap_or_else(|poison| poison.into_inner());
        if !guard.insert(path.to_path_buf()) {
            return;
        }
    }
    crate::log::line(
        crate::log::Stream::Err,
        format_args!(
            "[  warn  ] Direct I/O unavailable for {}: {reason}; reads will be buffered. \
             The cold weight stage can run several times slower than the direct path.",
            path.display()
        ),
    );
}

/// Rounds a raw `blksize()` into a power of two in `MIN_BLOCK..=MAX_BLOCK`.
#[cfg(unix)]
fn normalize_block(raw: u64) -> usize {
    let raw = raw.clamp(MIN_BLOCK as u64, MAX_BLOCK as u64);
    let mut block = raw.next_power_of_two() as usize;
    if block > MAX_BLOCK {
        block = MAX_BLOCK;
    }
    block.max(MIN_BLOCK)
}

/// Reusable scratch storage whose slices start on a runtime alignment.
#[derive(Debug)]
struct Scratch {
    buf: Vec<u8>,
    align: usize,
}

impl Scratch {
    fn new(align: usize) -> Self {
        Self {
            buf: Vec::new(),
            align: align.max(1),
        }
    }

    /// Returns a `len`-byte slice whose first byte is `align`-aligned.
    ///
    /// The backing allocation is grown only when a larger request arrives; the
    /// returned subrange starts at a runtime-computed, aligned address inside
    /// it, so no unsafe code is needed.
    fn slice(&mut self, len: usize) -> &mut [u8] {
        let need = len.saturating_add(self.align - 1);
        if self.buf.len() < need {
            self.buf.resize(need, 0);
        }
        let base = self.buf.as_ptr() as usize;
        let start = base.saturating_add(self.align - 1) & !(self.align - 1);
        let offset = start - base;
        &mut self.buf[offset..offset + len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static SERIAL: AtomicU64 = AtomicU64::new(0);

    struct TempPath(PathBuf);

    impl TempPath {
        fn new(tag: &str) -> Self {
            let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "ember-direct-io-{}-{}-{}-{}",
                std::process::id(),
                serial,
                nanos,
                tag
            ));
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn filler(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 3) ^ 0xa5) as u8)
            .collect()
    }

    fn fixture(tag: &str, len: usize) -> (TempPath, Vec<u8>) {
        let tmp = TempPath::new(tag);
        let data = filler(len);
        fs::write(tmp.path(), &data).unwrap();
        (tmp, data)
    }

    fn sweep_lengths(block: usize, chunk: usize) -> Vec<usize> {
        let mut lengths = vec![
            0,
            1,
            2,
            3,
            17,
            511,
            512,
            4095,
            4096,
            8192,
            block,
            block + 3,
            chunk * 2 + 5,
        ];
        lengths.sort_unstable();
        lengths.dedup();
        lengths
    }

    fn assert_range(reader: &mut DirectReader, expected: &[u8], offset: usize, len: usize) {
        let mut got = vec![0xEEu8; len];
        reader
            .read_exact_at(offset as u64, &mut got)
            .unwrap_or_else(|e| panic!("read_exact_at(offset={offset}, len={len}): {e}"));
        assert_eq!(
            got,
            &expected[offset..offset + len],
            "mismatch at offset={offset} len={len} (block={})",
            reader.block()
        );
    }

    /// Index inside `backing` of the first `align`-aligned address.
    fn aligned_index(backing: &[u8], align: usize) -> usize {
        let base = backing.as_ptr() as usize;
        let start = base.saturating_add(align - 1) & !(align - 1);
        start - base
    }

    #[test]
    fn arbitrary_offsets_and_lengths_match_std_read() {
        let (tmp, data) = fixture("sweep", 4 * 1024 * 1024 + 4099);
        let disk = fs::read(tmp.path()).unwrap();
        assert_eq!(disk, data);

        let mut reader = DirectReader::open(tmp.path()).unwrap();
        eprintln!(
            "direct_io sweep: is_direct={} block={}",
            reader.is_direct(),
            reader.block()
        );
        let block = reader.block();
        let chunk = reader.chunk_len();
        assert!(chunk.is_multiple_of(block));

        let offsets = [
            0,
            1,
            511,
            512,
            4095,
            4096,
            block - 1,
            block,
            block + 1,
            3 * block + 7,
            8191,
            8192,
        ];
        for &offset in &offsets {
            if offset >= disk.len() {
                continue;
            }
            for &len in &sweep_lengths(block, chunk) {
                if offset + len > disk.len() {
                    continue;
                }
                assert_range(&mut reader, &disk, offset, len);
            }
        }
    }

    #[test]
    fn dense_offset_sweep_matches_std_read() {
        let (tmp, _data) = fixture("dense", 200_000 + 13);
        let disk = fs::read(tmp.path()).unwrap();
        let mut reader = DirectReader::open(tmp.path()).unwrap();
        let block = reader.block();

        let lengths = [0usize, 1, 2, 7, 512, 4097, block, block + 1];
        let mut offset = 0usize;
        let mut expected_requested = 0u64;
        while offset < disk.len() {
            for &len in &lengths {
                if offset + len > disk.len() {
                    continue;
                }
                assert_range(&mut reader, &disk, offset, len);
                expected_requested += len as u64;
            }
            offset += 997;
        }
        // Tail of the file, including the partial final block.
        let tail_start = disk.len().saturating_sub(block * 2);
        for offset in tail_start..disk.len() {
            assert_range(&mut reader, &disk, offset, 1);
            expected_requested += 1;
        }

        let stats = reader.io_stats();
        assert_eq!(stats.requested, expected_requested);
        assert!(
            stats.fetched >= stats.requested,
            "fetched {} < requested {}",
            stats.fetched,
            stats.requested
        );
    }

    #[test]
    fn unaligned_output_slices_match() {
        let (tmp, data) = fixture("unaligned-out", 512 * 1024 + 333);
        let mut reader = DirectReader::open(tmp.path()).unwrap();
        let block = reader.block();

        let offsets = [0usize, 1, 511, 512, block - 1, block, block + 1, 4095, 4097];
        let mut expected_requested = 0u64;
        for &offset in &offsets {
            if offset >= data.len() {
                continue;
            }
            for &len in &[1usize, 7, 511, 512, 513, block, block + 1, 8191, 8192, 8193] {
                if offset + len > data.len() {
                    continue;
                }
                let mut backing = vec![0xAAu8; len + 3];
                {
                    let out = &mut backing[1..1 + len];
                    reader
                        .read_exact_at(offset as u64, out)
                        .unwrap_or_else(|e| panic!("offset={offset} len={len}: {e}"));
                    assert_eq!(
                        out,
                        &data[offset..offset + len],
                        "offset={offset} len={len}"
                    );
                }
                assert_eq!(backing[0], 0xAA, "byte before slice was touched");
                assert_eq!(backing[len + 2], 0xAA, "byte after slice was touched");
                expected_requested += len as u64;
            }
        }

        let stats = reader.io_stats();
        assert_eq!(stats.requested, expected_requested);
        assert!(
            stats.fetched >= stats.requested,
            "fetched {} < requested {}",
            stats.fetched,
            stats.requested
        );
    }

    #[test]
    fn direct_io_mode_parse_and_default() {
        assert_eq!(DirectIoMode::default(), DirectIoMode::Auto);
        assert_eq!(DirectIoMode::parse("auto"), Some(DirectIoMode::Auto));
        assert_eq!(DirectIoMode::parse("off"), Some(DirectIoMode::Off));
        assert_eq!(
            DirectIoMode::parse("required"),
            Some(DirectIoMode::Required)
        );
        assert_eq!(DirectIoMode::parse(""), None);
        assert_eq!(DirectIoMode::parse("AUTO"), None);
        assert_eq!(DirectIoMode::parse("on"), None);
        assert_eq!(DirectIoMode::parse("required "), None);
    }

    #[test]
    fn off_mode_reads_buffered() {
        let (tmp, data) = fixture("off-mode", 96 * 1024 + 7);
        let mut reader = DirectReader::open_with_mode(tmp.path(), DirectIoMode::Off).unwrap();

        assert_eq!(reader.mode, DirectIoMode::Off);
        assert!(!reader.is_direct(), "off must never open with O_DIRECT");
        assert_eq!(reader.fallback_reason(), None);
        assert_eq!(reader.io_stats(), IoStats::default());

        let mut got = vec![0u8; 4099];
        reader.read_exact_at(3, &mut got).unwrap();
        assert_eq!(got, &data[3..3 + 4099]);
        let stats = reader.io_stats();
        assert_eq!(stats.requested, 4099);
        assert_eq!(stats.fetched, 4099, "buffered reads count the request once");

        let mut buf_out = vec![0u8; 1024];
        reader.read_buffered_exact_at(513, &mut buf_out).unwrap();
        assert_eq!(buf_out, &data[513..513 + 1024]);
        let stats_after = reader.io_stats();
        assert_eq!(stats_after.requested, 4099 + 1024);
        assert_eq!(stats_after.fetched, 4099 + 1024);
        let eof = reader
            .read_buffered_exact_at(data.len() as u64 - 16, &mut buf_out)
            .unwrap_err();
        assert_eq!(eof.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn stats_track_aligned_and_unaligned_reads() {
        let (tmp, data) = fixture("stats", 2 * 1024 * 1024 + 17);
        let mut reader = DirectReader::open_with_mode(tmp.path(), DirectIoMode::Auto).unwrap();
        let block = reader.block();
        let direct = reader.is_direct();
        if !direct {
            assert!(
                reader.fallback_reason().is_some(),
                "auto fallback must record why direct I/O was refused"
            );
        }

        // Unaligned read: the request is exact, the device may see more.
        let mut got = vec![0u8; 4097];
        reader.read_exact_at(3, &mut got).unwrap();
        assert_eq!(got, &data[3..3 + 4097]);
        let stats = reader.io_stats();
        assert_eq!(stats.requested, 4097);
        assert!(
            stats.fetched >= stats.requested,
            "fetched {} < requested {}",
            stats.fetched,
            stats.requested
        );

        // Block-aligned read into an aligned buffer fetches exactly the request.
        if direct {
            let len = block * 2;
            let mut backing = vec![0u8; len + block];
            let start = aligned_index(&backing, block);
            {
                let out = &mut backing[start..start + len];
                assert!((out.as_ptr() as usize).is_multiple_of(block));
                reader.read_exact_at(0, out).unwrap();
                assert_eq!(out, &data[..len]);
            }
            let after = reader.io_stats();
            assert_eq!(after.requested - stats.requested, len as u64);
            assert_eq!(after.fetched - stats.fetched, len as u64);
        }
    }

    #[test]
    fn aligned_slot_bounces_only_its_partial_final_block() {
        let (tmp, data) = fixture("slot-tail", 2 * SCRATCH_CHUNK + 23);
        for mode in [DirectIoMode::Auto, DirectIoMode::Off] {
            let mut reader = DirectReader::open_with_mode(tmp.path(), mode).unwrap();
            let block = reader.block();
            let len = data.len() - block;
            let mut backing = vec![0xEE; len + 2 * block + 2];
            let start = 1 + aligned_index(&backing[1..], block);
            reader
                .read_exact_at(block as u64, &mut backing[start..start + len])
                .unwrap();
            assert_eq!(&backing[start..start + len], &data[block..]);
            assert_eq!((backing[start - 1], backing[start + len]), (0xEE, 0xEE));
            let stats = reader.io_stats();
            assert_eq!(stats.requested, len as u64);
            if reader.is_direct() {
                assert_eq!(stats.fetched, len as u64);
                assert!(reader.scratch.buf.len() < 2 * block);
            }
            // EOF in the bounced tail, and inside the direct prefix itself.
            for over in [1, block + 1] {
                let err = reader
                    .read_exact_at(block as u64, &mut backing[start..start + len + over])
                    .unwrap_err();
                assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
            }
        }
    }

    #[test]
    fn zero_length_reads_are_noops() {
        let (tmp, data) = fixture("empty-read", 4096 + 3);
        let mut reader = DirectReader::open(tmp.path()).unwrap();
        for offset in [0u64, 1, 4096, data.len() as u64, data.len() as u64 + 1] {
            reader.read_exact_at(offset, &mut []).unwrap();
        }
    }

    #[test]
    fn read_crossing_eof_errors() {
        let (tmp, data) = fixture("eof", 3 * 4096 + 77);
        let mut reader = DirectReader::open(tmp.path()).unwrap();
        let block = reader.block();
        let eof = data.len() as u64;

        // Unaligned crossings, including a block-aligned start with a
        // block-sized length that runs past EOF.
        let cases = [
            (eof - 1, 2usize),
            (eof - 2, 3),
            (eof, 1),
            (eof + 1, 1),
            (0, data.len() + 1),
            (eof - block as u64 + 1, block),
            (eof - 1, 2 * block),
        ];
        for &(offset, len) in &cases {
            let mut out = vec![0u8; len];
            let err = reader
                .read_exact_at(offset, &mut out)
                .expect_err("read past EOF must fail");
            assert_eq!(
                err.kind(),
                io::ErrorKind::UnexpectedEof,
                "offset={offset} len={len}"
            );
        }

        // The byte just before EOF is still readable.
        let mut last = [0u8; 1];
        reader.read_exact_at(eof - 1, &mut last).unwrap();
        assert_eq!(last[0], data[data.len() - 1]);
    }

    #[test]
    fn offset_overflow_errors() {
        let (tmp, _data) = fixture("overflow", 1024);
        let mut reader = DirectReader::open(tmp.path()).unwrap();

        let err = reader
            .read_exact_at(u64::MAX, &mut [0u8; 2])
            .expect_err("overflow must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let err = reader
            .read_exact_at(u64::MAX - 1, &mut [0u8; 4])
            .expect_err("overflow must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn copy_to_matches_and_validates() {
        let (tmp, data) = fixture("copy-to", 4096 * 3 + 123);
        let mut reader = DirectReader::open(tmp.path()).unwrap();
        let block = reader.block();

        let spans = [
            (0u64, 0u64),
            (0, 1),
            (1, 1),
            (511, 17),
            (block as u64 - 1, block as u64 + 1),
            (block as u64, block as u64 * 2),
            (4095, 4096),
            (0, data.len() as u64),
        ];
        for (idx, &(offset, len)) in spans.iter().enumerate() {
            let dest = TempPath::new(&format!("copy-dest-{idx}"));
            let mut out = File::create(dest.path()).unwrap();
            reader
                .copy_to(offset, len, &mut out)
                .unwrap_or_else(|e| panic!("copy_to(offset={offset}, len={len}): {e}"));
            drop(out);
            let written = fs::read(dest.path()).unwrap();
            assert_eq!(written.len() as u64, len, "offset={offset} len={len}");
            assert_eq!(
                written,
                &data[offset as usize..(offset + len) as usize],
                "offset={offset} len={len}"
            );
        }

        // copy_to delegates to read_exact_at: each byte is requested once.
        let total: u64 = spans.iter().map(|&(_, len)| len).sum();
        let stats = reader.io_stats();
        assert_eq!(stats.requested, total);
        assert!(stats.fetched >= stats.requested);

        // A span that runs past EOF is refused.
        let dest = TempPath::new("copy-dest-too-long");
        let mut out = File::create(dest.path()).unwrap();
        let err = reader
            .copy_to(0, data.len() as u64 + 1, &mut out)
            .expect_err("too-long copy must fail");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        drop(out);

        // Overflow is refused before any I/O.
        let dest = TempPath::new("copy-dest-overflow");
        let mut out = File::create(dest.path()).unwrap();
        let err = reader
            .copy_to(u64::MAX, 2, &mut out)
            .expect_err("overflowing copy must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn buffered_handle_reads_whole_file() {
        use std::io::Read;

        let (tmp, data) = fixture("buffered", 12_345);
        let reader = DirectReader::open(tmp.path()).unwrap();
        let mut through_handle = Vec::new();
        let mut handle = reader.buffered();
        handle.read_to_end(&mut through_handle).unwrap();
        assert_eq!(through_handle, data);
    }

    #[test]
    fn read_chunk_at_matches_read_exact_at_across_unaligned_offsets_and_eof() {
        let len = 5 * 4096 + 777;
        let (tmp, data) = fixture("read-chunk-at", len);
        for mode in [DirectIoMode::Auto, DirectIoMode::Off] {
            let mut reader = DirectReader::open_with_mode(tmp.path(), mode).unwrap();
            let spans = [
                (0u64, len),
                (1, len - 1),
                (37, 4096 * 2 + 19),
                (4095, 4098),
                (4096, 4096),
                (4097, len - 4097),
                (len as u64 - 1, 1),
            ];
            let mut expected_requested = 0u64;
            for &(offset, span_len) in &spans {
                let mut collected = Vec::with_capacity(span_len);
                let mut done = 0usize;
                while done < span_len {
                    let want = (span_len - done).min(8192);
                    let chunk = reader.read_chunk_at(offset + done as u64, want).unwrap();
                    assert!(!chunk.is_empty());
                    assert!(chunk.len() <= want);
                    collected.extend_from_slice(chunk);
                    done += chunk.len();
                }
                assert_eq!(
                    collected,
                    data[offset as usize..offset as usize + span_len],
                    "mode={mode:?} offset={offset} span_len={span_len}"
                );
                expected_requested += span_len as u64;
            }
            assert!(reader.read_chunk_at(0, 0).unwrap().is_empty());
            let stats = reader.io_stats();
            assert_eq!(stats.requested, expected_requested);
            assert!(stats.fetched >= stats.requested);

            // Reads crossing EOF must fail with UnexpectedEof.
            let eof = len as u64;
            for &(offset, want) in &[(eof - 1, 2usize), (eof, 1), (0, len + 1)] {
                let err = reader
                    .read_chunk_at(offset, want)
                    .expect_err("read past EOF must fail");
                assert_eq!(
                    err.kind(),
                    io::ErrorKind::UnexpectedEof,
                    "mode={mode:?} offset={offset} want={want}"
                );
            }
            // Offset overflow must fail with InvalidInput.
            let err = reader
                .read_chunk_at(u64::MAX, 2)
                .expect_err("overflow must fail");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn parallel_striped_read_exact_at_matches_direct_tail_buffered_and_eof() {
        let len = (20 << 20) + 3408;
        let (tmp, data) = fixture("parallel-striped", len);
        for mode in [DirectIoMode::Auto, DirectIoMode::Off] {
            let mut reader = DirectReader::open_with_mode(tmp.path(), mode).unwrap();
            let block = reader.block();
            // 1. Exact block-aligned 18 MiB read into a block-aligned slice.
            let aligned_len = 18 << 20;
            let mut backing = vec![0xAAu8; aligned_len + block];
            let off = aligned_index(&backing, block);
            reader
                .read_exact_at(4096, &mut backing[off..off + aligned_len])
                .unwrap();
            assert_eq!(
                &backing[off..off + aligned_len],
                &data[4096..4096 + aligned_len],
                "mode={mode:?} aligned parallel read mismatch"
            );
            // 2. Full 20 MiB + 3408 B tail-unaligned read (exercises parallel
            // bulk inside `bounce_read` + block tail when `O_DIRECT` is active).
            let mut full_backing = vec![0xBBu8; len + block];
            let full_off = aligned_index(&full_backing, block);
            reader
                .read_exact_at(0, &mut full_backing[full_off..full_off + len])
                .unwrap();
            assert_eq!(
                &full_backing[full_off..full_off + len],
                &data[..],
                "mode={mode:?} tail-unaligned parallel read mismatch"
            );
            let stats = reader.io_stats();
            assert_eq!(stats.requested, (aligned_len + len) as u64);
            assert!(stats.fetched >= stats.requested);
            // 3. Large read crossing EOF still fails with UnexpectedEof.
            let mut past_eof = vec![0u8; aligned_len + block];
            let eof_off = aligned_index(&past_eof, block);
            let err = reader
                .read_exact_at(
                    (len - aligned_len + 4096) as u64,
                    &mut past_eof[eof_off..eof_off + aligned_len],
                )
                .expect_err("parallel read crossing EOF must fail");
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }
    }

    #[cfg(unix)]
    #[test]
    fn work_stripe_len_preserves_block_alignment_across_block_sizes() {
        for block in [512usize, 4096, 65_536, 1 << 20] {
            for len in [16 << 20, 18 << 20, 20 << 20, 64 << 20] {
                let stripe = parallel_work_stripe_len(len, block);
                assert!(
                    stripe > 0 && stripe < len,
                    "block={block} len={len} stripe={stripe}"
                );
                assert!(
                    stripe.is_multiple_of(block),
                    "stripe {stripe} not a multiple of block {block}"
                );
            }
            assert_eq!(parallel_work_stripe_len(4 << 20, block), 4 << 20);
        }
    }

    #[cfg(unix)]
    #[test]
    fn persistent_pool_handles_concurrent_four_rank_reads_and_eof() {
        let len = (20 << 20) + 3408;
        let (tmp, data) = fixture("pool-4rank", len);
        let path = tmp.path().to_path_buf();
        let data = Arc::new(data);
        for mode in [DirectIoMode::Auto, DirectIoMode::Off] {
            let rank_stats: Vec<(bool, ThreadParallelReadStats)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..4)
                    .map(|rank| {
                        let path = path.clone();
                        let data = Arc::clone(&data);
                        scope.spawn(move || {
                            THREAD_PARALLEL_STATS
                                .with(|cell| cell.set(ThreadParallelReadStats::default()));
                            let mut reader = DirectReader::open_with_mode(&path, mode).unwrap();
                            let block = reader.block();
                            let aligned_len = 18 << 20;
                            let off = (rank * block) as u64;
                            let mut backing = vec![0xCCu8; aligned_len + block];
                            let start = aligned_index(&backing, block);
                            reader
                                .read_exact_at(off, &mut backing[start..start + aligned_len])
                                .unwrap();
                            assert_eq!(
                                &backing[start..start + aligned_len],
                                &data[off as usize..off as usize + aligned_len],
                                "mode={mode:?} rank={rank} aligned mismatch"
                            );
                            let after_aligned = reader.io_stats();
                            assert_eq!(after_aligned.requested, aligned_len as u64);
                            assert_eq!(after_aligned.fetched, aligned_len as u64);

                            let mut full = vec![0xDDu8; len + block];
                            let fstart = aligned_index(&full, block);
                            reader
                                .read_exact_at(0, &mut full[fstart..fstart + len])
                                .unwrap();
                            assert_eq!(&full[fstart..fstart + len], &data[..]);

                            let err = reader
                                .read_exact_at(
                                    (len - aligned_len + block) as u64,
                                    &mut backing[start..start + aligned_len],
                                )
                                .expect_err("crossing EOF must fail");
                            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

                            // Also issue a block-aligned EOF-crossing read so both
                            // `DirectIoMode::Auto` (O_DIRECT) and `DirectIoMode::Off`
                            // exercise `READ_POOL.run_parallel` error propagation.
                            let aligned_eof_off =
                                ((len & !(block - 1)) - aligned_len + block) as u64;
                            let aligned_err = reader
                                .read_exact_at(
                                    aligned_eof_off,
                                    &mut backing[start..start + aligned_len],
                                )
                                .expect_err("aligned crossing EOF must fail");
                            assert_eq!(aligned_err.kind(), io::ErrorKind::UnexpectedEof);
                            (
                                reader.is_direct(),
                                THREAD_PARALLEL_STATS.with(std::cell::Cell::get),
                            )
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            if READ_POOL.max_helpers > 0 {
                for (rank, &(is_direct, stats)) in rank_stats.iter().enumerate() {
                    assert_eq!(
                        stats.ok_jobs, 2,
                        "mode={mode:?} rank={rank} expected 2 completed parallel jobs (aligned + full)"
                    );
                    assert!(
                        stats.expected_stripes >= 6,
                        "mode={mode:?} rank={rank} expected >= 6 parallel stripes, got {}",
                        stats.expected_stripes
                    );
                    let expected_eof_jobs = if is_direct { 1 } else { 2 };
                    assert_eq!(
                        stats.eof_err_jobs, expected_eof_jobs,
                        "mode={mode:?} rank={rank} is_direct={is_direct} unexpected EOF parallel job count"
                    );
                }
            } else {
                // On 1-CPU hosts (`max_helpers == 0`), `DirectReader` routes all
                // reads through the serial `read_direct`/`read_buffered` fallback
                // without touching `READ_POOL.run_parallel` (parallel pool coverage
                // still runs unconditionally in
                // `isolated_read_pool_drains_queue_and_bounds_helpers_under_concurrent_reads`).
                for (rank, &(_, stats)) in rank_stats.iter().enumerate() {
                    assert_eq!(
                        stats,
                        ThreadParallelReadStats::default(),
                        "mode={mode:?} rank={rank} 1-CPU serial fallback must bypass READ_POOL.run_parallel"
                    );
                }
            }
            // Strict `st.queue.is_empty()` cannot be asserted on the process-wide
            // `READ_POOL` because sibling `ember-core` tests may be concurrently
            // active; `isolated_read_pool_drains_queue_and_bounds_helpers_under_concurrent_reads`
            // asserts strict queue draining on a private pool.
            let st = READ_POOL
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            assert!(
                st.live_workers <= READ_POOL.max_helpers,
                "pool overshot helper bound: {} > {}",
                st.live_workers,
                READ_POOL.max_helpers
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn isolated_read_pool_drains_queue_and_bounds_helpers_under_concurrent_reads() {
        static ISOLATED_POOL: LazyLock<ReadPool> = LazyLock::new(|| ReadPool {
            state: Mutex::new(ReadPoolState::default()),
            work_cv: Condvar::new(),
            max_helpers: 4,
        });

        let len = (20 << 20) + 3408;
        let (tmp, data) = fixture("isolated-pool-4rank", len);
        let path = tmp.path().to_path_buf();
        let data = Arc::new(data);
        let aligned_len = 18 << 20;
        let block = 4096usize;
        let stripe = parallel_work_stripe_len(aligned_len, block);
        assert!(stripe < aligned_len);

        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let path = path.clone();
                    let data = Arc::clone(&data);
                    scope.spawn(move || {
                        let file = File::open(&path).unwrap();
                        let off = (rank * block) as u64;
                        let mut buf = vec![0xAAu8; aligned_len];
                        let (res, fetched) =
                            ISOLATED_POOL.run_parallel(&file, off, &mut buf, stripe);
                        res.unwrap();
                        assert_eq!(fetched, aligned_len as u64);
                        assert_eq!(
                            buf,
                            data[off as usize..off as usize + aligned_len],
                            "isolated pool rank={rank} mismatch"
                        );

                        let (eof_res, _) = ISOLATED_POOL.run_parallel(
                            &file,
                            (len - aligned_len + block) as u64,
                            &mut buf,
                            stripe,
                        );
                        let err = eof_res.expect_err("isolated pool crossing EOF must fail");
                        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });

        let st = ISOLATED_POOL
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        assert!(
            st.live_workers <= ISOLATED_POOL.max_helpers,
            "isolated pool overshot helper bound: {} > {}",
            st.live_workers,
            ISOLATED_POOL.max_helpers
        );
        assert!(
            st.queue.is_empty(),
            "completed jobs must not remain queued in isolated ReadPool"
        );
    }
}
