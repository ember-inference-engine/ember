//! Single-thread non-blocking `epoll(7)` multiplexer for streaming SSE/NDJSON
//! client sockets on Linux.
//!
//! Replaces one dedicated OS thread per live streaming lane (`4 ranks x 256
//! lanes = 1,024 sockets`) and eliminates blocking `JoinHandle::join()` stalls
//! on the GPU serving thread when lanes finish (`LaneSink::end_response` and
//! `StreamOut::drop`).
//!
//! Wakeups are `O(ready)` instead of `O(total_sockets)`: active producers push
//! deduplicated generation-tagged slot tokens onto a dirty queue, `epoll(7)`
//! watches `EPOLLRDHUP` (plus on-demand `EPOLLOUT` on backpressure) without
//! rebuilding `pollfd` arrays, and a deadline min-heap tracks keepalives and
//! `SO_SNDTIMEO` expirations in `O(1)` amortized time.
//!
//! Sockets stay in their default blocking mode for any synchronous caller on
//! `NetConn`; the multiplexer issues per-call non-blocking
//! `send(..., MSG_DONTWAIT | MSG_NOSIGNAL)` so `O_NONBLOCK` on the shared open
//! file description is never mutated.

use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::io;
use std::net::{Shutdown, TcpStream};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::journal;
use super::stream::SSE_KEEPALIVE_FRAME;

/// Maximum recycled frame buffers retained in the shared `StreamMux` pool
/// across all ranks (`~512 KiB` typical steady SSE frames).
const MAX_SHARED_RECYCLE_FRAMES: usize = 2048;
/// Maximum recycled frame buffers cached lock-free per producer rank thread.
const MAX_LOCAL_RECYCLE_FRAMES: usize = 256;
/// Buffers moved from `StreamMux::recycle_pool` into a producer's thread-local
/// pool per refill lock acquisition (`64x` fewer GPU-thread locks).
const LOCAL_RECYCLE_REFILL_BATCH: usize = 64;
/// Upper capacity bound for recycled SSE frame buffers so oversized one-off
/// tool-call/logprob frames are dropped instead of pinned in the shared pool.
const MAX_RECYCLED_FRAME_CAP: usize = 65_536;

/// Sentinel slot token before the multiplexer assigns a generation-tagged slab
/// slot to a newly registered queue.
const UNASSIGNED_TOKEN: u64 = u64::MAX;

/// Reserved `epoll_event::u64` token identifying the shared `eventfd` wake pipe.
const WAKE_TOKEN: u64 = u64::MAX - 1;

const EPOLL_EVENTS_WAKE: u32 = libc::EPOLLIN as u32;
const EPOLL_EVENTS_IDLE: u32 = libc::EPOLLRDHUP as u32;
const EPOLL_EVENTS_POLLOUT: u32 = (libc::EPOLLOUT | libc::EPOLLRDHUP) as u32;
const EPOLL_EVENTS_GONE: u32 = (libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32;

/// Maximum epoll events drained per `epoll_wait` syscall (stack-allocated).
const EPOLL_WAIT_BATCH: usize = 256;

#[inline]
const fn make_slot_token(slot_idx: u32, generation: u32) -> u64 {
    ((generation as u64) << 32) | (slot_idx as u64)
}

#[inline]
const fn token_slot_idx(token: u64) -> usize {
    (token & 0xffff_ffff) as usize
}

#[inline]
const fn token_generation(token: u64) -> u32 {
    (token >> 32) as u32
}

#[inline]
const fn next_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 || next == u32::MAX {
        1
    } else {
        next
    }
}

/// Per-lane bounded frame queue shared between producers (`StreamOut`,
/// `RoundPublisher`) and the multiplexer thread.
pub(crate) struct MuxQueue {
    inner: Mutex<MuxQueueInner>,
    pub(crate) failed: Arc<AtomicBool>,
}

struct MuxQueueInner {
    frames: VecDeque<Vec<u8>>,
    capacity: usize,
    closed: bool,
    shutdown_write: bool,
    removed: bool,
    /// Generation-tagged slab token assigned once by the multiplexer thread
    /// when draining `incoming`.
    slot_token: u64,
    /// True while this queue is already queued for stepping by the multiplexer,
    /// preventing duplicate entries on the shared dirty-slot list.
    dirty_enqueued: bool,
    drained: Option<mpsc::Sender<()>>,
}

impl MuxQueueInner {
    #[inline]
    fn take_dirty_enqueue_token(&mut self) -> u64 {
        if !self.dirty_enqueued && self.slot_token != UNASSIGNED_TOKEN {
            self.dirty_enqueued = true;
            self.slot_token
        } else {
            UNASSIGNED_TOKEN
        }
    }
}

impl MuxQueue {
    fn new(capacity: usize, failed: Arc<AtomicBool>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(MuxQueueInner {
                frames: VecDeque::with_capacity(capacity.min(16)),
                capacity,
                closed: false,
                shutdown_write: false,
                removed: false,
                slot_token: UNASSIGNED_TOKEN,
                dirty_enqueued: true,
                drained: None,
            }),
            failed,
        })
    }

    /// Push `frame` into `self.inner` without waking or touching global
    /// `dirty_slots`, returning this lane's dirty-enqueue slot token (or
    /// `UNASSIGNED_TOKEN` if already marked dirty or not yet assigned).
    #[inline]
    fn push_locked_token(&self, frame: Vec<u8>) -> io::Result<u64> {
        if self.failed.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the stream writer already failed",
            ));
        }
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.closed || inner.removed {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the stream writer is closed",
            ));
        }
        if inner.frames.len() >= inner.capacity {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the stream queue is full or the writer left",
            ));
        }
        inner.frames.push_back(frame);
        Ok(inner.take_dirty_enqueue_token())
    }

    /// Push one frame without waking the multiplexer yet; returns `Ok(())` if
    /// queued, or `Err(BrokenPipe)` if the lane already failed, closed, or is at
    /// capacity.
    #[cfg(test)]
    pub(crate) fn try_push_no_wake(&self, frame: Vec<u8>) -> io::Result<()> {
        let tok = self.push_locked_token(frame)?;
        if tok != UNASSIGNED_TOKEN {
            enqueue_dirty_immediate(tok);
        }
        Ok(())
    }

    /// Push one frame and wake the multiplexer if it is sleeping (or defer
    /// dirty-slot enqueue + wake into the active [`WakeBatchGuard`]). Returns
    /// `Ok(())` if queued, or `Err(BrokenPipe)` if the lane already failed,
    /// closed/retired, or is at capacity.
    pub(crate) fn try_push(&self, frame: Vec<u8>) -> io::Result<()> {
        let tok = self.push_locked_token(frame)?;
        enqueue_dirty_and_wake_or_defer(tok);
        Ok(())
    }

    /// Deliver one frame from a batched `RoundPublisher` hand-off without
    /// acquiring the global `StreamMux::dirty_slots` mutex per lane. Records
    /// any newly dirty slot token into `dirty_tokens` so the caller flushes
    /// `dirty_slots` once per round before issuing one post-batch `wake()`.
    /// Marks `failed` if the queue is full or closed and returns `true` when
    /// the caller should issue a post-batch wakeup.
    #[inline]
    pub(crate) fn deliver_batch_into(&self, frame: Vec<u8>, dirty_tokens: &mut Vec<u64>) -> bool {
        match self.push_locked_token(frame) {
            Ok(tok) => {
                if tok != UNASSIGNED_TOKEN {
                    dirty_tokens.push(tok);
                }
                true
            }
            Err(_) => {
                self.failed.store(true, Ordering::Release);
                false
            }
        }
    }

    /// Mark this lane closed without blocking the calling thread. Queued frames
    /// drain in FIFO order on the multiplexer thread; if `shutdown_write` is
    /// set, the multiplexer half-closes the socket right after the last byte.
    pub(crate) fn close(&self, shutdown_write: bool) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.closed = true;
        if shutdown_write {
            inner.shutdown_write = true;
        }
        let need_wake = !inner.removed;
        let tok = if need_wake {
            inner.take_dirty_enqueue_token()
        } else {
            UNASSIGNED_TOKEN
        };
        drop(inner);
        if need_wake {
            enqueue_dirty_and_wake_or_defer(tok);
        }
    }

    /// Close this lane and wait until the multiplexer has dropped its socket
    /// clone. Used only by `LaneSink::into_stream` on admission retries so the
    /// writer's clone cannot outlive the re-queued socket.
    pub(crate) fn drain_blocking(&self) {
        let (rx, tok) = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.removed {
                return;
            }
            inner.closed = true;
            let tok = inner.take_dirty_enqueue_token();
            let (tx, rx) = mpsc::channel();
            inner.drained = Some(tx);
            (rx, tok)
        };
        if tok != UNASSIGNED_TOKEN {
            enqueue_dirty_immediate(tok);
        }
        wake();
        let _ = rx.recv();
    }

    /// Wait until the multiplexer removes this slot (for example after a write
    /// error), without closing an otherwise healthy queue.
    #[cfg(test)]
    pub(crate) fn wait_until_removed(&self) {
        let rx = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.removed {
                return;
            }
            let (tx, rx) = mpsc::channel();
            inner.drained = Some(tx);
            rx
        };
        rx.recv_timeout(Duration::from_secs(10))
            .expect("StreamMux slot was not removed within 10 s");
    }
}

// One sleeper, many producers. The first producer to take PARKED must wake
// poll; PENDING covers all later producers until a new scan starts.
const SCANNING: u8 = 0;
const PENDING: u8 = 1;
const PARKED: u8 = 2;

struct WakeFd {
    fd: RawFd,
    state: AtomicU8,
    #[cfg(test)]
    wake_calls: std::sync::atomic::AtomicUsize,
}

impl WakeFd {
    fn new() -> io::Result<Self> {
        // SAFETY: `eventfd` takes an initial counter (0) and valid Linux flags;
        // negative return values are checked and converted to `io::Error`.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            fd,
            state: AtomicU8::new(SCANNING),
            #[cfg(test)]
            wake_calls: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn raw(&self) -> RawFd {
        self.fd
    }

    fn begin_scan(&self) {
        // Acquire the producers' releases before looking for dirty queues.
        // Even a producer finding PENDING publishes via an RMW, so their
        // releases form a release sequence.
        self.state.swap(SCANNING, Ordering::Acquire);
    }

    fn arm_poll(&self) -> bool {
        // A signal during the scan vetoes sleep. Once parked, a signal
        // instead leaves a persistent notification in the eventfd.
        self.state
            .compare_exchange(SCANNING, PARKED, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }

    fn wake(&self) {
        #[cfg(test)]
        self.wake_calls.fetch_add(1, Ordering::Relaxed);
        if self.state.swap(PENDING, Ordering::Release) != PARKED {
            return;
        }
        let val: u64 = 1;
        loop {
            // SAFETY: `fd` is an open eventfd and `val` is its 8-byte input.
            let n = unsafe {
                libc::write(
                    self.fd,
                    (&val as *const u64).cast::<libc::c_void>(),
                    std::mem::size_of::<u64>(),
                )
            };
            if n >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                break;
            }
        }
    }

    fn drain(&self) -> io::Result<u64> {
        let mut val: u64 = 0;
        // A non-semaphore eventfd read consumes the entire counter. Any
        // later signal can stay readable for the next poll.
        // SAFETY: `fd` is an open eventfd and `val` is its 8-byte output.
        let n = unsafe {
            libc::read(
                self.fd,
                (&mut val as *mut u64).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(val)
        }
    }
}

impl Drop for WakeFd {
    fn drop(&mut self) {
        // SAFETY: `fd` is uniquely owned by `WakeFd` and closed once here.
        unsafe {
            libc::close(self.fd);
        }
    }
}

/// Maximum queued frames drained per socket per multiplexer pass.
///
/// Batching up to 16 frames into one `sendmsg(MSG_DONTWAIT | MSG_NOSIGNAL)`
/// syscall amortizes both `Mutex` acquisitions and kernel crossings during
/// multi-rank bursts while bounding each slot's quantum so front sockets cannot
/// starve tail ranks sharing the multiplexer thread.
const MAX_BATCH_FRAMES: usize = 16;

struct ActiveFrame {
    buf: Vec<u8>,
    offset: usize,
    is_keepalive: bool,
}

struct MuxEntry {
    writer: journal::direct::Writer<TcpStream>,
    fd: RawFd,
    write_timeout: Option<Duration>,
    keepalive: Duration,
    next_keepalive: Option<Instant>,
    published: bool,
    pending: VecDeque<ActiveFrame>,
    blocked_since: Option<Instant>,
    queue: Arc<MuxQueue>,
    #[cfg(test)]
    idle_tick: Option<mpsc::Sender<()>>,
}

struct EpollFd {
    fd: RawFd,
}

impl EpollFd {
    fn new() -> io::Result<Self> {
        // SAFETY: `epoll_create1` with `EPOLL_CLOEXEC` is a standard Linux
        // syscall; negative return values are converted to `io::Error`.
        let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd })
    }

    fn add(&self, fd: RawFd, events: u32, token: u64) -> io::Result<()> {
        let mut ev = libc::epoll_event { events, u64: token };
        // SAFETY: `self.fd` is an open epoll fd, `fd` is a valid open file
        // descriptor, and `&mut ev` points to an initialized `epoll_event`.
        let rc = unsafe { libc::epoll_ctl(self.fd, libc::EPOLL_CTL_ADD, fd, &mut ev) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn modify(&self, fd: RawFd, events: u32, token: u64) -> io::Result<()> {
        let mut ev = libc::epoll_event { events, u64: token };
        // SAFETY: `self.fd` is an open epoll fd, `fd` is currently registered
        // in it, and `&mut ev` points to an initialized `epoll_event`.
        let rc = unsafe { libc::epoll_ctl(self.fd, libc::EPOLL_CTL_MOD, fd, &mut ev) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn del(&self, fd: RawFd) {
        // SAFETY: `self.fd` is an open epoll fd and `fd` is still open before
        // `retire_entry` drops its `TcpStream`; `EPOLL_CTL_DEL` ignores the
        // event pointer on modern Linux kernels.
        let _ = unsafe { libc::epoll_ctl(self.fd, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut()) };
    }

    fn wait(&self, events: &mut [libc::epoll_event], timeout_ms: libc::c_int) -> usize {
        // SAFETY: `self.fd` is an open epoll fd and `events` is a valid
        // writable slice of `events.len()` `libc::epoll_event` elements.
        let n = unsafe {
            libc::epoll_wait(
                self.fd,
                events.as_mut_ptr(),
                events.len() as libc::c_int,
                timeout_ms,
            )
        };
        if n > 0 {
            n as usize
        } else {
            0
        }
    }
}

impl Drop for EpollFd {
    fn drop(&mut self) {
        // SAFETY: `self.fd` is uniquely owned by `EpollFd` and closed once here.
        unsafe {
            libc::close(self.fd);
        }
    }
}

struct StreamMux {
    wake_fd: WakeFd,
    incoming: Mutex<Vec<MuxEntry>>,
    has_incoming: AtomicBool,
    dirty_slots: Mutex<Vec<u64>>,
    has_dirty: AtomicBool,
    /// Shared bounded pool of cleared SSE frame buffers returned once per
    /// multiplexer pass and drained in batches into rank-thread TLS caches.
    recycle_pool: Mutex<Vec<Vec<u8>>>,
    has_recycled: AtomicBool,
    #[cfg(test)]
    dirty_flush_calls: std::sync::atomic::AtomicUsize,
}

static MUX: OnceLock<Option<Arc<StreamMux>>> = OnceLock::new();

fn global_mux() -> Option<&'static Arc<StreamMux>> {
    MUX.get_or_init(|| {
        let wake_fd = WakeFd::new().ok()?;
        let epfd = EpollFd::new().ok()?;
        epfd.add(wake_fd.raw(), EPOLL_EVENTS_WAKE, WAKE_TOKEN)
            .ok()?;
        let mux = Arc::new(StreamMux {
            wake_fd,
            incoming: Mutex::new(Vec::new()),
            has_incoming: AtomicBool::new(false),
            dirty_slots: Mutex::new(Vec::with_capacity(64)),
            has_dirty: AtomicBool::new(false),
            recycle_pool: Mutex::new(Vec::with_capacity(256)),
            has_recycled: AtomicBool::new(false),
            #[cfg(test)]
            dirty_flush_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let worker = Arc::clone(&mux);
        std::thread::Builder::new()
            .name("ember-stream-mux".to_string())
            .spawn(move || worker.run(epfd))
            .ok()?;
        Some(mux)
    })
    .as_ref()
}

#[inline]
fn enqueue_dirty_immediate(tok: u64) {
    if let Some(mux) = global_mux() {
        #[cfg(test)]
        mux.dirty_flush_calls.fetch_add(1, Ordering::Relaxed);
        let mut dirty = mux
            .dirty_slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        dirty.push(tok);
        mux.has_dirty.store(true, Ordering::Release);
    }
}

#[inline]
fn flush_dirty_batch(tokens: &mut Vec<u64>) {
    if tokens.is_empty() {
        return;
    }
    if let Some(mux) = global_mux() {
        #[cfg(test)]
        mux.dirty_flush_calls.fetch_add(1, Ordering::Relaxed);
        let mut dirty = mux
            .dirty_slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        dirty.extend_from_slice(tokens);
        mux.has_dirty.store(true, Ordering::Release);
    }
    tokens.clear();
}

/// Flush a round batch's accumulated dirty slot tokens under one single
/// `StreamMux::dirty_slots` lock acquisition, then wake the multiplexer once
/// if any multiplexed frame was delivered (`256x` fewer global lock
/// acquisitions per rank per round at C=256/rank).
#[inline]
pub(crate) fn flush_dirty_and_wake(tokens: &mut Vec<u64>, wake_mux: bool) {
    flush_dirty_batch(tokens);
    if wake_mux {
        wake();
    }
}

/// Wake the shared stream multiplexer if it is currently parked in `epoll_wait()`.
pub(crate) fn wake() {
    if let Some(mux) = global_mux() {
        mux.wake_fd.wake();
    }
}

thread_local! {
    static WAKE_BATCH: Cell<(u32, bool)> = const { Cell::new((0, false)) };
    static DIRTY_BATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static MUX_LOCAL_FRAME_POOL: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

/// Take an empty reusable SSE frame buffer for a multiplexed lane directly
/// from this rank thread's lock-free pool, batch-refilling up to
/// [`LOCAL_RECYCLE_REFILL_BATCH`] buffers from `StreamMux::recycle_pool` in
/// one lock acquisition when empty (zero per-lane `MuxQueue::inner` locks on
/// the GPU critical path).
#[inline]
pub(crate) fn take_frame() -> Vec<u8> {
    if let Some(buf) = MUX_LOCAL_FRAME_POOL.with(|pool| pool.borrow_mut().pop()) {
        return buf;
    }
    let Some(mux) = global_mux() else {
        return Vec::new();
    };
    if !mux.has_recycled.load(Ordering::Acquire) {
        return Vec::new();
    }
    MUX_LOCAL_FRAME_POOL.with(|pool_cell| {
        let mut local = pool_cell.borrow_mut();
        {
            let mut shared = mux
                .recycle_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let want = LOCAL_RECYCLE_REFILL_BATCH.min(shared.len());
            if want > 0 {
                let split = shared.len() - want;
                local.extend(shared.drain(split..));
            }
            if shared.is_empty() {
                mux.has_recycled.store(false, Ordering::Release);
            }
        }
        local.pop().unwrap_or_default()
    })
}

/// Return an unused multiplexed SSE frame buffer to this thread's lock-free
/// pool (dropping oversized `> 64 KiB` allocations rather than pinning them).
#[inline]
pub(crate) fn recycle_frame(mut frame: Vec<u8>) {
    let cap = frame.capacity();
    if cap == 0 || cap > MAX_RECYCLED_FRAME_CAP {
        return;
    }
    frame.clear();
    MUX_LOCAL_FRAME_POOL.with(|pool_cell| {
        let mut local = pool_cell.borrow_mut();
        if local.len() < MAX_LOCAL_RECYCLE_FRAMES {
            local.push(frame);
        }
    });
}

/// Coalesce per-lane dirty-slot enqueues and [`wake`] calls made on this thread
/// into one single dirty-queue lock and one wake when the guard drops.
///
/// Every lane pushed inside the guard records its slot token into the
/// thread-local batch and flushes the entire batch under `StreamMux::dirty_slots`
/// with `Ordering::Release` before `wake()` (`swap(PENDING, Release)`),
/// preserving the release-acquire chain with `WakeFd::begin_scan` while cutting
/// cross-core lock and `eventfd` wake traffic by `B`x for a `B`-lane commit.
pub(crate) struct WakeBatchGuard {
    _private: (),
}

impl WakeBatchGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        WAKE_BATCH.with(|cell| {
            let (depth, deferred) = cell.get();
            cell.set((depth.saturating_add(1), deferred));
        });
        Self { _private: () }
    }
}

impl Drop for WakeBatchGuard {
    #[inline]
    fn drop(&mut self) {
        let (is_outermost, should_wake) = WAKE_BATCH.with(|cell| {
            let (depth, deferred) = cell.get();
            let next = depth.saturating_sub(1);
            if next == 0 {
                cell.set((0, false));
                (true, deferred)
            } else {
                cell.set((next, deferred));
                (false, false)
            }
        });
        if is_outermost {
            DIRTY_BATCH.with(|batch| flush_dirty_batch(&mut batch.borrow_mut()));
        }
        if should_wake {
            wake();
        }
    }
}

#[inline]
fn enqueue_dirty_and_wake_or_defer(tok: u64) {
    let deferred = WAKE_BATCH.with(|cell| {
        let (depth, _) = cell.get();
        if depth > 0 {
            cell.set((depth, true));
            true
        } else {
            false
        }
    });
    if deferred {
        if tok != UNASSIGNED_TOKEN {
            DIRTY_BATCH.with(|batch| batch.borrow_mut().push(tok));
        }
    } else {
        if tok != UNASSIGNED_TOKEN {
            enqueue_dirty_immediate(tok);
        }
        wake();
    }
}

/// Register a streaming `TcpStream` writer onto the shared multiplexer.
///
/// Returns `Ok(queue)` on success, or returns the writer back if the
/// multiplexer could not be initialized so callers can fall back cleanly.
pub(super) fn register_socket(
    writer: journal::direct::Writer<TcpStream>,
    capacity: usize,
    keepalive: Duration,
    failed: Arc<AtomicBool>,
    #[cfg(test)] idle_tick: Option<mpsc::Sender<()>>,
) -> Result<Arc<MuxQueue>, journal::direct::Writer<TcpStream>> {
    let Some(mux) = global_mux() else {
        return Err(writer);
    };
    let fd = writer.socket.as_raw_fd();
    let write_timeout = writer.socket.write_timeout().ok().flatten();
    let next_keepalive = (!keepalive.is_zero()).then(|| Instant::now() + keepalive);
    let queue = MuxQueue::new(capacity, failed);
    let entry = MuxEntry {
        writer,
        fd,
        write_timeout,
        keepalive,
        next_keepalive,
        published: false,
        pending: VecDeque::new(),
        blocked_since: None,
        queue: Arc::clone(&queue),
        #[cfg(test)]
        idle_tick,
    };
    {
        let mut incoming = mux
            .incoming
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        incoming.push(entry);
        mux.has_incoming.store(true, Ordering::Release);
    }
    mux.wake_fd.wake();
    Ok(queue)
}

enum StepOutcome {
    Idle,
    MoreWork,
    WantPollout,
    Remove,
}

fn nonblocking_send(
    writer: &mut journal::direct::Writer<TcpStream>,
    buf: &[u8],
) -> io::Result<usize> {
    let fd = writer.socket.as_raw_fd();
    loop {
        // SAFETY: `fd` is owned by `writer.socket` for the duration of this
        // borrow and `buf` is a valid readable slice of `buf.len()` bytes.
        // `MSG_DONTWAIT | MSG_NOSIGNAL` avoids mutating `O_NONBLOCK` on the
        // shared open file description and suppresses `SIGPIPE`.
        let n = unsafe {
            libc::send(
                fd,
                buf.as_ptr().cast::<libc::c_void>(),
                buf.len(),
                libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
            )
        };
        if n >= 0 {
            let written = n as usize;
            let result = Ok(written);
            if let Some(capture) = &writer.capture {
                capture.observe(&result, buf);
            }
            return result;
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if err.kind() != io::ErrorKind::WouldBlock {
            if let Some(capture) = &writer.capture {
                capture.observe(&Err(io::Error::from(err.kind())), buf);
            }
        }
        return Err(err);
    }
}

fn nonblocking_sendv(fd: RawFd, iovecs: &mut [libc::iovec]) -> io::Result<usize> {
    // SAFETY: `libc::msghdr` is a plain C struct whose zeroed representation
    // corresponds to null pointers and zero counts.
    let mut hdr: libc::msghdr = unsafe { std::mem::zeroed() };
    hdr.msg_iov = iovecs.as_mut_ptr();
    hdr.msg_iovlen = iovecs.len();
    loop {
        // SAFETY: `fd` is an open socket owned by the caller's `MuxEntry` for
        // the duration of this call; `hdr.msg_iov` points to `iovecs.len()`
        // valid `libc::iovec` entries backed by live buffers in
        // `MuxEntry::pending`; `MSG_DONTWAIT | MSG_NOSIGNAL` keeps `O_NONBLOCK`
        // untouched and suppresses `SIGPIPE`.
        let n = unsafe { libc::sendmsg(fd, &hdr, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
        if n >= 0 {
            return Ok(n as usize);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

#[inline]
fn now_or_init(now: &mut Option<Instant>) -> Instant {
    *now.get_or_insert_with(Instant::now)
}

#[inline]
fn push_pass_recycled(pass_recycled: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    let cap = buf.capacity();
    if cap > 0 && cap <= MAX_RECYCLED_FRAME_CAP && pass_recycled.len() < MAX_SHARED_RECYCLE_FRAMES {
        buf.clear();
        pass_recycled.push(buf);
    }
}

fn step_entry(
    entry: &mut MuxEntry,
    now: &mut Option<Instant>,
    pass_recycled: &mut Vec<Vec<u8>>,
) -> StepOutcome {
    let mut closed_shutdown: Option<bool> = None;
    let queue_has_more = if entry.pending.len() < MAX_BATCH_FRAMES {
        let mut inner = entry
            .queue
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while entry.pending.len() < MAX_BATCH_FRAMES {
            let Some(frame) = inner.frames.pop_front() else {
                break;
            };
            if frame.is_empty() {
                continue;
            }
            entry.published = true;
            #[cfg(test)]
            if entry.idle_tick.is_some() && !entry.keepalive.is_zero() {
                entry.next_keepalive = Some(now_or_init(now) + entry.keepalive);
            } else {
                entry.next_keepalive = None;
            }
            #[cfg(not(test))]
            {
                entry.next_keepalive = None;
            }
            entry.pending.push_back(ActiveFrame {
                buf: frame,
                offset: 0,
                is_keepalive: false,
            });
        }
        let more = !inner.frames.is_empty();
        if !more {
            inner.dirty_enqueued = false;
            if inner.closed {
                closed_shutdown = Some(inner.shutdown_write);
            }
        }
        more
    } else {
        true
    };

    if entry.pending.is_empty() {
        if let Some(shutdown_write) = closed_shutdown {
            if shutdown_write {
                let _ = entry.writer.socket.shutdown(Shutdown::Write);
            }
            return StepOutcome::Remove;
        }
        if let Some(due) = entry.next_keepalive {
            let current = now_or_init(now);
            if current >= due {
                if !entry.published {
                    entry.next_keepalive = Some(current + entry.keepalive);
                    entry.pending.push_back(ActiveFrame {
                        buf: SSE_KEEPALIVE_FRAME.to_vec(),
                        offset: 0,
                        is_keepalive: true,
                    });
                } else {
                    #[cfg(test)]
                    if let Some(tx) = entry.idle_tick.take() {
                        let _ = tx.send(());
                    }
                    entry.next_keepalive = None;
                    return StepOutcome::Idle;
                }
            } else {
                return StepOutcome::Idle;
            }
        } else {
            return StepOutcome::Idle;
        }
    }

    // Only a burst can amortize the cost of building and sending an iovec.
    if entry.writer.capture.is_none() && entry.pending.len() > 1 {
        let mut iovecs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; MAX_BATCH_FRAMES];
        let count = entry.pending.len().min(MAX_BATCH_FRAMES);
        for (slot, frame) in iovecs.iter_mut().zip(entry.pending.iter()).take(count) {
            let rem = &frame.buf[frame.offset..];
            slot.iov_base = rem.as_ptr().cast_mut().cast::<libc::c_void>();
            slot.iov_len = rem.len();
        }
        match nonblocking_sendv(entry.fd, &mut iovecs[..count]) {
            Ok(0) => {
                entry.queue.failed.store(true, Ordering::Release);
                return StepOutcome::Remove;
            }
            Ok(mut written) => {
                entry.blocked_since = None;
                while written > 0 {
                    let Some(front) = entry.pending.front_mut() else {
                        break;
                    };
                    let rem = front.buf.len() - front.offset;
                    if written >= rem {
                        written -= rem;
                        let finished = entry.pending.pop_front().expect("front frame exists");
                        if !finished.is_keepalive {
                            push_pass_recycled(pass_recycled, finished.buf);
                        }
                    } else {
                        front.offset += written;
                        written = 0;
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                let current = now_or_init(now);
                let since = *entry.blocked_since.get_or_insert(current);
                if let Some(limit) = entry.write_timeout {
                    if current.saturating_duration_since(since) >= limit {
                        entry.queue.failed.store(true, Ordering::Release);
                        return StepOutcome::Remove;
                    }
                }
                return StepOutcome::WantPollout;
            }
            Err(_) => {
                entry.queue.failed.store(true, Ordering::Release);
                return StepOutcome::Remove;
            }
        }
    } else {
        while let Some(active) = entry.pending.front_mut() {
            match nonblocking_send(&mut entry.writer, &active.buf[active.offset..]) {
                Ok(0) => {
                    if let Some(capture) = &entry.writer.capture {
                        let err =
                            io::Error::new(io::ErrorKind::WriteZero, "zero-byte socket write");
                        capture.observe(&Err(err), &active.buf[active.offset..]);
                    }
                    entry.queue.failed.store(true, Ordering::Release);
                    return StepOutcome::Remove;
                }
                Ok(n) => {
                    entry.blocked_since = None;
                    active.offset += n;
                    if active.offset >= active.buf.len() {
                        let finished = entry.pending.pop_front().expect("active frame present");
                        if !finished.is_keepalive {
                            push_pass_recycled(pass_recycled, finished.buf);
                        }
                    } else {
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    let current = now_or_init(now);
                    let since = *entry.blocked_since.get_or_insert(current);
                    if let Some(limit) = entry.write_timeout {
                        if current.saturating_duration_since(since) >= limit {
                            if let Some(capture) = &entry.writer.capture {
                                let to = io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "stream socket write timeout",
                                );
                                capture.observe(&Err(to), &active.buf[active.offset..]);
                            }
                            entry.queue.failed.store(true, Ordering::Release);
                            return StepOutcome::Remove;
                        }
                    }
                    return StepOutcome::WantPollout;
                }
                Err(_) => {
                    entry.queue.failed.store(true, Ordering::Release);
                    return StepOutcome::Remove;
                }
            }
        }
    }

    if !entry.pending.is_empty() || queue_has_more {
        return StepOutcome::MoreWork;
    }
    if let Some(shutdown_write) = closed_shutdown {
        if shutdown_write {
            let _ = entry.writer.socket.shutdown(Shutdown::Write);
        }
        return StepOutcome::Remove;
    }
    StepOutcome::Idle
}

fn retire_entry(entry: MuxEntry) {
    let drained = {
        let mut inner = entry
            .queue
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.removed = true;
        inner.frames.clear();
        inner.drained.take()
    };
    // Drop the cloned socket and `Arc<Direct>` before signalling any
    // `drain_blocking` waiter (e.g. `LaneSink::into_stream`).
    drop(entry);
    if let Some(tx) = drained {
        let _ = tx.send(());
    }
}

fn handle_peer_hangup(entry: &mut MuxEntry) {
    let (already_drained, has_unsent, shutdown_write) = {
        let inner = entry
            .queue
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let unsent = !inner.frames.is_empty() || !entry.pending.is_empty();
        (inner.closed && !unsent, unsent, inner.shutdown_write)
    };
    if already_drained {
        if shutdown_write {
            let _ = entry.writer.socket.shutdown(Shutdown::Write);
        }
        return;
    }
    // Only mark the direct capture cut here when unsent bytes remain; if the
    // peer closed immediately after reading the terminal frame before
    // `finish_and_shutdown()` ran, no bytes were lost and an active lane's
    // `client_disconnected()` or next `send` will mark `cut()` instead.
    if has_unsent {
        if let Some(capture) = &entry.writer.capture {
            capture.cut();
        }
    }
    entry.queue.failed.store(true, Ordering::Release);
}

struct SlabSlot {
    generation: u32,
    entry: Option<MuxEntry>,
    want_pollout: bool,
    queued_in_pass: bool,
    scheduled_deadline: Option<Instant>,
}

#[inline]
fn slot_deadline(entry: &MuxEntry, want_pollout: bool) -> Option<Instant> {
    let write_dl = if want_pollout {
        entry
            .blocked_since
            .zip(entry.write_timeout)
            .map(|(since, limit)| since + limit)
    } else {
        None
    };
    match (write_dl, entry.next_keepalive) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

#[inline]
fn sync_slot_deadline(
    slot: &mut SlabSlot,
    tok: u64,
    deadlines: &mut BinaryHeap<Reverse<(Instant, u64)>>,
) {
    let new_dl = slot
        .entry
        .as_ref()
        .and_then(|e| slot_deadline(e, slot.want_pollout));
    if new_dl != slot.scheduled_deadline {
        slot.scheduled_deadline = new_dl;
        if let Some(d) = new_dl {
            deadlines.push(Reverse((d, tok)));
        }
    }
}

fn retire_slot(
    epfd: &EpollFd,
    slot: &mut SlabSlot,
    slot_idx: u32,
    free_slots: &mut Vec<u32>,
    live_count: &mut usize,
    hangup: bool,
) {
    let Some(mut removed) = slot.entry.take() else {
        return;
    };
    // Remove from epoll BEFORE `retire_entry` drops `TcpStream` so a cloned
    // peer fd cannot linger in the epoll interest list.
    epfd.del(removed.fd);
    slot.want_pollout = false;
    slot.queued_in_pass = false;
    slot.scheduled_deadline = None;
    slot.generation = next_generation(slot.generation);
    free_slots.push(slot_idx);
    *live_count = live_count.saturating_sub(1);
    if hangup {
        handle_peer_hangup(&mut removed);
    }
    retire_entry(removed);
}

impl StreamMux {
    fn run(self: Arc<Self>, epfd: EpollFd) {
        let mut slots: Vec<SlabSlot> = Vec::with_capacity(64);
        let mut free_slots: Vec<u32> = Vec::new();
        let mut live_count: usize = 0;

        let mut peer_gone: Vec<u64> = Vec::new();
        let mut pollout_ready: Vec<u64> = Vec::new();
        let mut dirty_buf: Vec<u64> = Vec::with_capacity(64);
        let mut work_list: Vec<u64> = Vec::with_capacity(64);
        let mut next_pass: Vec<u64> = Vec::with_capacity(64);
        let mut pass_recycled: Vec<Vec<u8>> = Vec::with_capacity(64);
        let mut deadlines: BinaryHeap<Reverse<(Instant, u64)>> = BinaryHeap::new();
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; EPOLL_WAIT_BATCH];

        let enqueue_unique = |slots: &mut [SlabSlot], list: &mut Vec<u64>, tok: u64| {
            let idx = token_slot_idx(tok);
            if let Some(slot) = slots.get_mut(idx) {
                if slot.entry.is_some()
                    && slot.generation == token_generation(tok)
                    && !slot.queued_in_pass
                {
                    slot.queued_in_pass = true;
                    list.push(tok);
                }
            }
        };

        loop {
            self.wake_fd.begin_scan();

            // 1. Retire sockets whose peer hung up (`EPOLLRDHUP/HUP/ERR`).
            for tok in peer_gone.drain(..) {
                let idx = token_slot_idx(tok);
                if let Some(slot) = slots.get_mut(idx) {
                    if slot.entry.is_some() && slot.generation == token_generation(tok) {
                        retire_slot(
                            &epfd,
                            slot,
                            idx as u32,
                            &mut free_slots,
                            &mut live_count,
                            true,
                        );
                    }
                }
            }

            // 2. Drain newly registered sockets into the generation-tagged slab.
            if self.has_incoming.load(Ordering::Acquire) {
                let mut incoming = self
                    .incoming
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !incoming.is_empty() {
                    for entry in incoming.drain(..) {
                        let slot_idx = if let Some(reused) = free_slots.pop() {
                            reused
                        } else {
                            let idx = u32::try_from(slots.len()).expect("mux slab fits u32");
                            slots.push(SlabSlot {
                                generation: 1,
                                entry: None,
                                want_pollout: false,
                                queued_in_pass: false,
                                scheduled_deadline: None,
                            });
                            idx
                        };
                        let gen = slots[slot_idx as usize].generation;
                        let tok = make_slot_token(slot_idx, gen);
                        if epfd.add(entry.fd, EPOLL_EVENTS_IDLE, tok).is_err() {
                            entry.queue.failed.store(true, Ordering::Release);
                            free_slots.push(slot_idx);
                            retire_entry(entry);
                            continue;
                        }
                        {
                            let mut inner = entry
                                .queue
                                .inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            inner.slot_token = tok;
                            inner.dirty_enqueued = true;
                        }
                        let slot = &mut slots[slot_idx as usize];
                        slot.entry = Some(entry);
                        slot.want_pollout = false;
                        slot.queued_in_pass = true;
                        slot.scheduled_deadline = None;
                        sync_slot_deadline(slot, tok, &mut deadlines);
                        live_count += 1;
                        work_list.push(tok);
                    }
                }
                self.has_incoming.store(false, Ordering::Release);
            }

            // 3. Drain producer-enqueued dirty tokens in one O(1) Vec swap.
            if self.has_dirty.load(Ordering::Acquire) {
                dirty_buf.clear();
                {
                    let mut dirty = self
                        .dirty_slots
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    std::mem::swap(&mut *dirty, &mut dirty_buf);
                    self.has_dirty.store(false, Ordering::Release);
                }
                for tok in dirty_buf.drain(..) {
                    enqueue_unique(&mut slots, &mut work_list, tok);
                }
            }

            // 4. Enqueue sockets that became writable (`EPOLLOUT`).
            for tok in pollout_ready.drain(..) {
                enqueue_unique(&mut slots, &mut work_list, tok);
            }

            // 5. Enqueue slots whose keepalive or write timeout is due.
            let mut now: Option<Instant> = None;
            while let Some(&Reverse((due, tok))) = deadlines.peek() {
                let idx = token_slot_idx(tok);
                let valid = slots.get(idx).is_some_and(|s| {
                    s.entry.is_some()
                        && s.generation == token_generation(tok)
                        && s.scheduled_deadline == Some(due)
                });
                if !valid {
                    deadlines.pop();
                    continue;
                }
                if now_or_init(&mut now) >= due {
                    deadlines.pop();
                    slots[idx].scheduled_deadline = None;
                    enqueue_unique(&mut slots, &mut work_list, tok);
                } else {
                    break;
                }
            }

            // 6. Step ONLY the ready/dirty/timed-out slots (`O(ready)`).
            next_pass.clear();
            for tok in work_list.drain(..) {
                let idx = token_slot_idx(tok);
                let Some(slot) = slots.get_mut(idx) else {
                    continue;
                };
                if slot.entry.is_none() || slot.generation != token_generation(tok) {
                    continue;
                }
                slot.queued_in_pass = false;
                let outcome = {
                    let entry = slot.entry.as_mut().expect("live mux entry");
                    step_entry(entry, &mut now, &mut pass_recycled)
                };
                match outcome {
                    StepOutcome::Idle => {
                        if slot.want_pollout {
                            let fd = slot.entry.as_ref().expect("live entry").fd;
                            if epfd.modify(fd, EPOLL_EVENTS_IDLE, tok).is_err() {
                                slot.entry
                                    .as_ref()
                                    .expect("live entry")
                                    .queue
                                    .failed
                                    .store(true, Ordering::Release);
                                retire_slot(
                                    &epfd,
                                    slot,
                                    idx as u32,
                                    &mut free_slots,
                                    &mut live_count,
                                    false,
                                );
                                continue;
                            }
                            slot.want_pollout = false;
                        }
                        sync_slot_deadline(slot, tok, &mut deadlines);
                    }
                    StepOutcome::MoreWork => {
                        if slot.want_pollout {
                            let fd = slot.entry.as_ref().expect("live entry").fd;
                            if epfd.modify(fd, EPOLL_EVENTS_IDLE, tok).is_err() {
                                slot.entry
                                    .as_ref()
                                    .expect("live entry")
                                    .queue
                                    .failed
                                    .store(true, Ordering::Release);
                                retire_slot(
                                    &epfd,
                                    slot,
                                    idx as u32,
                                    &mut free_slots,
                                    &mut live_count,
                                    false,
                                );
                                continue;
                            }
                            slot.want_pollout = false;
                        }
                        slot.queued_in_pass = true;
                        next_pass.push(tok);
                    }
                    StepOutcome::WantPollout => {
                        if !slot.want_pollout {
                            let fd = slot.entry.as_ref().expect("live entry").fd;
                            if epfd.modify(fd, EPOLL_EVENTS_POLLOUT, tok).is_err() {
                                slot.entry
                                    .as_ref()
                                    .expect("live entry")
                                    .queue
                                    .failed
                                    .store(true, Ordering::Release);
                                retire_slot(
                                    &epfd,
                                    slot,
                                    idx as u32,
                                    &mut free_slots,
                                    &mut live_count,
                                    false,
                                );
                                continue;
                            }
                            slot.want_pollout = true;
                        }
                        sync_slot_deadline(slot, tok, &mut deadlines);
                    }
                    StepOutcome::Remove => {
                        retire_slot(
                            &epfd,
                            slot,
                            idx as u32,
                            &mut free_slots,
                            &mut live_count,
                            false,
                        );
                    }
                }
            }

            if !pass_recycled.is_empty() {
                let mut pool = self
                    .recycle_pool
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let room = MAX_SHARED_RECYCLE_FRAMES.saturating_sub(pool.len());
                if room > 0 {
                    let take = room.min(pass_recycled.len());
                    pool.extend(pass_recycled.drain(..take));
                    self.has_recycled.store(true, Ordering::Release);
                }
                pass_recycled.clear();
            }

            if !next_pass.is_empty() {
                std::mem::swap(&mut work_list, &mut next_pass);
                continue;
            }

            // Compact lazy-invalidated deadline heap if stale entries accumulate.
            if deadlines.len() > live_count.saturating_mul(4).saturating_add(64) {
                deadlines.clear();
                for (idx, slot) in slots.iter().enumerate() {
                    if slot.entry.is_some() {
                        if let Some(d) = slot.scheduled_deadline {
                            let tok = make_slot_token(idx as u32, slot.generation);
                            deadlines.push(Reverse((d, tok)));
                        }
                    }
                }
            }

            // Peek next live deadline in O(1) amortized time.
            let next_deadline = loop {
                let Some(&Reverse((due, tok))) = deadlines.peek() else {
                    break None;
                };
                let idx = token_slot_idx(tok);
                let valid = slots.get(idx).is_some_and(|s| {
                    s.entry.is_some()
                        && s.generation == token_generation(tok)
                        && s.scheduled_deadline == Some(due)
                });
                if valid {
                    break Some(due);
                }
                deadlines.pop();
            };

            let timeout_ms: libc::c_int = match next_deadline {
                None => -1,
                Some(deadline) => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        0
                    } else {
                        rem.as_millis().clamp(1, libc::c_int::MAX as u128) as libc::c_int
                    }
                }
            };

            if timeout_ms == 0 {
                continue;
            }
            if !self.wake_fd.arm_poll() {
                continue;
            }

            let ready = epfd.wait(&mut events, timeout_ms);
            for ev in &events[..ready] {
                let tok = ev.u64;
                if tok == WAKE_TOKEN {
                    let _ = self.wake_fd.drain();
                } else if (ev.events & EPOLL_EVENTS_GONE) != 0 {
                    peer_gone.push(tok);
                } else if (ev.events & (libc::EPOLLOUT as u32)) != 0 {
                    pollout_ready.push(tok);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::round_publisher::RoundPublisher;
    use crate::serve::stream::StreamOut;
    use std::io::Read;
    use std::net::TcpListener;

    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let client = TcpStream::connect(addr).expect("connect loopback");
        let (server, _) = listener.accept().expect("accept loopback");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        (server, client)
    }

    #[test]
    fn mux_wakes_once_per_parked_burst_and_rescans_for_racing_signals() {
        let wake = WakeFd::new().expect("eventfd");
        wake.begin_scan();
        wake.wake();
        assert!(!wake.arm_poll(), "a mid-scan signal must veto parking");
        assert_eq!(wake.drain().unwrap_err().kind(), io::ErrorKind::WouldBlock);

        for _ in 0..2 {
            wake.begin_scan();
            assert!(wake.arm_poll(), "the new scan consumed earlier signals");
            for _ in 0..64 {
                wake.wake();
            }
            assert_eq!(wake.drain().unwrap(), 1, "only one eventfd write is owed");
        }
    }

    #[test]
    fn mux_delivers_32_concurrent_lanes_in_order_and_shuts_down_asynchronously() {
        const LANES: usize = 32;
        const ROUNDS: usize = 12;
        let mut servers = Vec::with_capacity(LANES);
        let mut clients = Vec::with_capacity(LANES);
        let mut outs = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let (server, client) = tcp_pair();
            let clone = server.try_clone().expect("clone server");
            let writer = journal::direct::Writer {
                socket: clone,
                capture: None,
            };
            outs.push(StreamOut::spawn_socket(writer, Duration::ZERO));
            servers.push(server);
            clients.push(client);
        }

        let mut publisher = RoundPublisher::default();
        for round in 0..ROUNDS {
            for (lane, out) in outs.iter().enumerate() {
                let q = out.queue().expect("open queue");
                let payload = format!("data: lane={lane} round={round}\n\n").into_bytes();
                publisher.stage(q, payload);
            }
            publisher.hand_off();
        }
        publisher.drain();

        // Non-blocking finish_and_shutdown must return before the client reads
        // and still deliver every queued frame + TCP FIN while `servers` are live.
        let t0 = Instant::now();
        for out in outs.drain(..) {
            assert!(out.finish_and_shutdown());
        }
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "finish_and_shutdown must not block"
        );

        for (lane, mut client) in clients.into_iter().enumerate() {
            let mut got = Vec::new();
            client.read_to_end(&mut got).expect("read stream to EOF");
            let mut want = Vec::new();
            for round in 0..ROUNDS {
                want.extend_from_slice(format!("data: lane={lane} round={round}\n\n").as_bytes());
            }
            assert_eq!(got, want, "lane {lane} byte stream mismatch");
        }
        drop(servers);
    }

    #[test]
    fn mux_enforces_write_timeout_on_stalled_reader_without_blocking_siblings() {
        let (slow_srv, _slow_client) = tcp_pair();
        slow_srv
            .set_write_timeout(Some(Duration::from_millis(80)))
            .expect("set slow write timeout");
        let mut slow_out = StreamOut::spawn_socket(
            journal::direct::Writer {
                socket: slow_srv.try_clone().expect("clone slow"),
                capture: None,
            },
            Duration::ZERO,
        );

        let (fast_srv, mut fast_client) = tcp_pair();
        let mut fast_out = StreamOut::spawn_socket(
            journal::direct::Writer {
                socket: fast_srv.try_clone().expect("clone fast"),
                capture: None,
            },
            Duration::ZERO,
        );

        // Fill the stalled socket's kernel send buffer using oversized frames
        // until it hits WouldBlock and trips its 80 ms write timeout.
        let big = vec![b'A'; 256 * 1024];
        for _ in 0..32 {
            if slow_out.send_frame(big.clone()).is_err() {
                break;
            }
        }

        // Fast sibling must still deliver immediately while slow socket is
        // backpressured.
        fast_out
            .send_frame(b"data: fast-ok\n\n".to_vec())
            .expect("fast enqueue");
        assert!(fast_out.finish_and_shutdown());
        let mut fast_bytes = Vec::new();
        fast_client
            .read_to_end(&mut fast_bytes)
            .expect("fast client EOF");
        assert_eq!(fast_bytes, b"data: fast-ok\n\n");

        slow_out.wait_until_retired();
        assert!(
            slow_out.failed(),
            "stalled client must fail after SO_SNDTIMEO"
        );
        drop(slow_srv);
        drop(fast_srv);
    }

    #[test]
    fn peer_closed_detects_fin_without_mutating_nonblocking_flag() {
        let (server, client) = tcp_pair();
        assert!(!crate::serve::peer_closed(&server));
        // Confirm O_NONBLOCK stayed false on the server fd.
        // SAFETY: `server` owns an open socket fd for this borrow.
        let flags = unsafe { libc::fcntl(server.as_raw_fd(), libc::F_GETFL) };
        assert!(flags >= 0 && (flags & libc::O_NONBLOCK) == 0);

        client.shutdown(Shutdown::Write).expect("client half-close");
        let deadline = Instant::now() + Duration::from_secs(2);
        while !crate::serve::peer_closed(&server) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(crate::serve::peer_closed(&server));
        // SAFETY: `server` owns an open socket fd for this borrow.
        let flags_after = unsafe { libc::fcntl(server.as_raw_fd(), libc::F_GETFL) };
        assert!(flags_after >= 0 && (flags_after & libc::O_NONBLOCK) == 0);
    }

    #[test]
    fn mux_batches_burst_and_serves_tail_slots_fairly_without_overflow() {
        const LANES: usize = 32;
        const FRAMES: usize = 200;

        let mut servers = Vec::with_capacity(LANES);
        let mut readers = Vec::with_capacity(LANES);
        let mut outs = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let (server, mut client) = tcp_pair();
            let clone = server.try_clone().expect("clone server");
            let writer = journal::direct::Writer {
                socket: clone,
                capture: None,
            };
            outs.push(StreamOut::spawn_socket(writer, Duration::ZERO));
            servers.push(server);
            readers.push(std::thread::spawn(move || {
                let mut got = Vec::new();
                client.read_to_end(&mut got).expect("read stream to EOF");
                got
            }));
        }

        // Push 200 frames tightly across all 32 sockets (4 ranks x 8 lanes).
        // With STREAM_QUEUE_FRAMES=256 and fair 16-frame sendmsg batches, no
        // tail slot overflows or drops a frame.
        for frame in 0..FRAMES {
            for (lane, out) in outs.iter_mut().enumerate() {
                let payload = format!(
                    "data: {{\"id\":\"chatcmpl-burst\",\"lane\":{lane},\"seq\":{frame:03}}}\n\n"
                )
                .into_bytes();
                out.send_frame(payload)
                    .unwrap_or_else(|e| panic!("lane {lane} frame {frame} failed: {e}"));
            }
        }
        for out in outs.drain(..) {
            assert!(out.finish_and_shutdown());
        }

        for (lane, handle) in readers.into_iter().enumerate() {
            let got = handle.join().expect("reader thread");
            let mut want = Vec::new();
            for frame in 0..FRAMES {
                want.extend_from_slice(
                    format!(
                        "data: {{\"id\":\"chatcmpl-burst\",\"lane\":{lane},\"seq\":{frame:03}}}\n\n"
                    )
                    .as_bytes(),
                );
            }
            assert_eq!(got, want, "lane {lane} byte stream mismatch");
        }
        drop(servers);
    }

    #[test]
    fn mux_handles_partial_sendmsg_and_preserves_order_through_shutdown() {
        const FRAMES: usize = 80;
        let (server, mut client) = tcp_pair();
        let writer = journal::direct::Writer {
            socket: server.try_clone().expect("clone server"),
            capture: None,
        };
        let mut out = StreamOut::spawn_socket(writer, Duration::ZERO);

        // Push 80 x 64 KiB = 5 MiB before the client starts reading so
        // sendmsg hits partial writes and WouldBlock/POLLOUT multiple times.
        let mut expected = Vec::with_capacity(FRAMES * 65_536);
        for seq in 0..FRAMES {
            let fill = b'a' + (seq % 26) as u8;
            let mut buf = vec![fill; 65_536];
            let tag = format!("{seq:04}");
            buf[..4].copy_from_slice(tag.as_bytes());
            buf[65_532..].copy_from_slice(tag.as_bytes());
            expected.extend_from_slice(&buf);
            out.send_frame(buf).expect("queue large frame");
        }
        assert!(out.finish_and_shutdown());

        let mut got = Vec::with_capacity(expected.len());
        client.read_to_end(&mut got).expect("read to EOF");
        assert_eq!(got.len(), expected.len());
        assert_eq!(got, expected);
        drop(server);
    }

    #[test]
    fn wake_batch_guard_coalesces_pushes_nested_and_unwind() {
        const LANES: usize = 32;
        const STEPS: usize = 40;

        let mut servers = Vec::with_capacity(LANES);
        let mut readers = Vec::with_capacity(LANES);
        let mut outs = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let (server, mut client) = tcp_pair();
            let writer = journal::direct::Writer {
                socket: server.try_clone().expect("clone server"),
                capture: None,
            };
            outs.push(StreamOut::spawn_socket(writer, Duration::ZERO));
            servers.push(server);
            readers.push(std::thread::spawn(move || {
                let mut got = Vec::new();
                client.read_to_end(&mut got).expect("read stream to EOF");
                got
            }));
        }

        // Verify nested guards defer all 32 per-lane wakes until the outer
        // guard drops, then reset TLS state cleanly.
        assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (0, false));
        for step in 0..STEPS {
            {
                let _outer = WakeBatchGuard::enter();
                assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (1, false));
                {
                    let _inner = WakeBatchGuard::enter();
                    assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (2, false));
                    for (lane, out) in outs.iter_mut().enumerate() {
                        let payload = format!("data: {lane}:{step}\n\n").into_bytes();
                        out.send_frame(payload).expect("push inside batch guard");
                    }
                    assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (2, true));
                }
                // Inner drop must keep deferral active until the outer guard drops.
                assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (1, true));
            }
            assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (0, false));
        }

        // Verify unwinding through a panic still clears TLS depth and flushes
        // the deferred wake so every frame pushed before the panic arrives.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = WakeBatchGuard::enter();
            for (lane, out) in outs.iter_mut().enumerate() {
                out.send_frame(format!("data: {lane}:after-panic\n\n").into_bytes())
                    .expect("push before panic");
            }
            assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (1, true));
            panic!("synthetic unwind inside WakeBatchGuard");
        }));
        assert!(panicked.is_err());
        assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (0, false));

        {
            let _close_batch = WakeBatchGuard::enter();
            for out in outs.drain(..) {
                assert!(out.finish_and_shutdown());
            }
            assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (1, true));
        }
        assert_eq!(WAKE_BATCH.with(std::cell::Cell::get), (0, false));

        for (lane, handle) in readers.into_iter().enumerate() {
            let got = handle.join().expect("reader thread");
            let mut want = Vec::new();
            for step in 0..STEPS {
                want.extend_from_slice(format!("data: {lane}:{step}\n\n").as_bytes());
            }
            want.extend_from_slice(format!("data: {lane}:after-panic\n\n").as_bytes());
            assert_eq!(got, want, "lane {lane} byte stream mismatch");
        }
        drop(servers);
    }

    #[test]
    fn mux_detects_peer_fin_without_pending_writes_and_keeps_clean_shutdown_unfailed() {
        // 1. An idle registered stream (zero frames queued, keepalive disabled)
        //    must retire and set `failed()` as soon as the peer half-closes.
        let (server, client) = tcp_pair();
        let writer = journal::direct::Writer {
            socket: server.try_clone().expect("clone server"),
            capture: None,
        };
        let mut out = StreamOut::spawn_socket(writer, Duration::ZERO);
        assert!(out.is_mux(), "Linux socket writer uses StreamMux");
        assert!(!out.failed());

        client.shutdown(Shutdown::Write).expect("peer half-close");
        out.wait_until_retired();
        assert!(
            out.failed(),
            "peer FIN on an idle mux socket must mark the stream writer failed"
        );
        drop(client);
        drop(server);

        // 2. A normal completed stream whose client closes immediately after
        //    reading the final frame must NOT flip `failed`.
        let (clean_srv, mut clean_cli) = tcp_pair();
        let clean_writer = journal::direct::Writer {
            socket: clean_srv.try_clone().expect("clone clean server"),
            capture: None,
        };
        let mut clean_out = StreamOut::spawn_socket(clean_writer, Duration::ZERO);
        let clean_failed = Arc::clone(&clean_out.failed);
        clean_out
            .send_frame(b"data: [DONE]\n\n".to_vec())
            .expect("send final frame");
        assert!(clean_out.finish_and_shutdown());
        let mut got = Vec::new();
        clean_cli.read_to_end(&mut got).expect("read to EOF");
        assert_eq!(got, b"data: [DONE]\n\n");
        drop(clean_cli);
        drop(clean_srv);
        assert!(
            !clean_failed.load(Ordering::Acquire),
            "cleanly drained and shut down stream must not be marked failed"
        );
    }

    #[test]
    fn peer_closed_detects_tcp_rst() {
        use std::io::Write;
        let (mut server, client) = tcp_pair();
        assert!(!crate::serve::peer_closed(&server));
        // Write unread bytes to the client, then drop the client without
        // reading so the kernel emits TCP RST (`ECONNRESET`) instead of FIN.
        server
            .write_all(&[b'x'; 4096])
            .expect("write unread payload");
        server.flush().expect("flush payload");
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !crate::serve::peer_closed(&server) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            crate::serve::peer_closed(&server),
            "peer_closed must observe TCP RST as a closed client"
        );
    }

    #[test]
    fn mux_queue_refusals_report_broken_pipe() {
        // 1. Capacity refusal returns `BrokenPipe` on both push entry points.
        let full = MuxQueue::new(1, Arc::new(AtomicBool::new(false)));
        full.try_push_no_wake(b"one".to_vec()).expect("first frame");
        assert_eq!(
            full.try_push_no_wake(b"two".to_vec())
                .expect_err("full queue no_wake")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            full.try_push(b"two".to_vec())
                .expect_err("full queue try_push")
                .kind(),
            io::ErrorKind::BrokenPipe
        );

        // 2. Failed-flag refusal returns `BrokenPipe`.
        let failed_flag = Arc::new(AtomicBool::new(true));
        let failed = MuxQueue::new(4, failed_flag);
        assert_eq!(
            failed
                .try_push_no_wake(b"f".to_vec())
                .expect_err("failed no_wake")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            failed
                .try_push(b"f".to_vec())
                .expect_err("failed try_push")
                .kind(),
            io::ErrorKind::BrokenPipe
        );

        // 3. Closed refusal returns `BrokenPipe`.
        let closed = MuxQueue::new(4, Arc::new(AtomicBool::new(false)));
        closed.close(false);
        assert_eq!(
            closed
                .try_push_no_wake(b"c".to_vec())
                .expect_err("closed no_wake")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            closed
                .try_push(b"c".to_vec())
                .expect_err("closed try_push")
                .kind(),
            io::ErrorKind::BrokenPipe
        );

        // 4. Retired (`removed`) refusal returns `BrokenPipe` via the real
        //    production `retire_entry` transition (keeping `failed == false`
        //    and `closed == false` so the `inner.removed` predicate is tested
        //    directly rather than masked by the `failed` or `closed` checks).
        let (retire_srv, _retire_cli) = tcp_pair();
        let retired = MuxQueue::new(4, Arc::new(AtomicBool::new(false)));
        let retire_entry_val = MuxEntry {
            fd: retire_srv.as_raw_fd(),
            writer: journal::direct::Writer {
                socket: retire_srv,
                capture: None,
            },
            write_timeout: None,
            keepalive: Duration::ZERO,
            next_keepalive: None,
            published: false,
            pending: VecDeque::new(),
            blocked_since: None,
            queue: Arc::clone(&retired),
            idle_tick: None,
        };
        retire_entry(retire_entry_val);
        assert!(
            retired.inner.lock().unwrap().removed,
            "retire_entry must mark queue removed immediately before wait_until_removed"
        );
        retired.wait_until_removed();
        assert!(!retired.failed.load(Ordering::Acquire));
        assert!(!retired.inner.lock().unwrap().closed);
        assert_eq!(
            retired
                .try_push_no_wake(b"r".to_vec())
                .expect_err("removed no_wake")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            retired
                .try_push(b"r".to_vec())
                .expect_err("removed try_push")
                .kind(),
            io::ErrorKind::BrokenPipe
        );

        // 5. End-to-end live multiplexer retirement on peer FIN also reports
        //    `BrokenPipe` once `wait_until_removed()` completes.
        let (fin_srv, fin_cli) = tcp_pair();
        let fin_writer = journal::direct::Writer {
            socket: fin_srv.try_clone().expect("clone fin server"),
            capture: None,
        };
        let fin_failed = Arc::new(AtomicBool::new(false));
        let fin_queue =
            register_socket(fin_writer, 4, Duration::ZERO, Arc::clone(&fin_failed), None)
                .ok()
                .expect("register loopback socket on StreamMux");
        fin_cli.shutdown(Shutdown::Write).expect("peer half-close");
        fin_queue.wait_until_removed();
        assert!(fin_failed.load(Ordering::Acquire));
        assert_eq!(
            fin_queue
                .try_push_no_wake(b"p".to_vec())
                .expect_err("peer-fin no_wake")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            fin_queue
                .try_push(b"p".to_vec())
                .expect_err("peer-fin try_push")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
        drop(fin_cli);
        drop(fin_srv);
    }

    #[test]
    #[ignore = "CPU microbenchmark comparing StreamMux wakeup/throughput under 1..256 concurrent sockets"]
    fn stream_mux_scale_bench() {
        const ACTIVE: usize = 8;
        const ROUNDS: usize = 160;
        const PINGPONG_ITERS: usize = 1_000;
        let msg = b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";

        for &idle in &[0usize, 64, 240] {
            // 1. Register `idle` silent sockets with keepalive timers (modeling
            //    prefilling/idle lanes in a 4x256 fleet; 2 fds per socket).
            let mut idle_clients = Vec::with_capacity(idle);
            let mut idle_queues = Vec::with_capacity(idle);
            for _ in 0..idle {
                let (server, client) = tcp_pair();
                let _ = server.set_nodelay(true);
                let _ = client.set_nodelay(true);
                let writer = journal::direct::Writer {
                    socket: server,
                    capture: None,
                };
                let q = register_socket(
                    writer,
                    crate::serve::stream::STREAM_QUEUE_FRAMES,
                    Duration::from_secs(15),
                    Arc::new(AtomicBool::new(false)),
                    None,
                )
                .ok()
                .expect("register idle socket on StreamMux");
                idle_queues.push(q);
                idle_clients.push(client);
            }

            // 2. Single-lane ping-pong wakeup latency while `idle` sibling sockets sit silent.
            let (pp_srv, mut pp_cli) = tcp_pair();
            pp_srv.set_nodelay(true).expect("nodelay server");
            pp_cli.set_nodelay(true).expect("nodelay client");
            let mut pp_out = StreamOut::spawn_socket(
                journal::direct::Writer {
                    socket: pp_srv,
                    capture: None,
                },
                Duration::from_secs(15),
            );
            let mut recv_buf = vec![0u8; msg.len()];
            for _ in 0..32 {
                pp_out.send_frame(msg.to_vec()).expect("warmup send");
                pp_cli.read_exact(&mut recv_buf).expect("warmup read");
            }
            let t_pp = Instant::now();
            for _ in 0..PINGPONG_ITERS {
                pp_out.send_frame(msg.to_vec()).expect("pingpong send");
                pp_cli.read_exact(&mut recv_buf).expect("pingpong read");
            }
            let pp_us = t_pp.elapsed().as_secs_f64() * 1e6 / PINGPONG_ITERS as f64;
            assert!(pp_out.finish_and_shutdown());
            drop(pp_cli);

            // 3. Sparse burst throughput: 8 active lanes emit `ROUNDS` (< STREAM_QUEUE_FRAMES)
            //    batched frames while `idle` sibling sockets sit silent.
            let mut active_outs = Vec::with_capacity(ACTIVE);
            let mut readers = Vec::with_capacity(ACTIVE);
            for _ in 0..ACTIVE {
                let (server, mut client) = tcp_pair();
                server.set_nodelay(true).expect("nodelay active server");
                client.set_nodelay(true).expect("nodelay active client");
                let writer = journal::direct::Writer {
                    socket: server,
                    capture: None,
                };
                active_outs.push(StreamOut::spawn_socket(writer, Duration::from_secs(15)));
                readers.push(std::thread::spawn(move || {
                    let mut total = 0usize;
                    let mut buf = [0u8; 4096];
                    loop {
                        match client.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => total += n,
                            Err(e) => panic!("active reader failed: {e}"),
                        }
                    }
                    total
                }));
            }

            let t_burst = Instant::now();
            for _ in 0..ROUNDS {
                let _batch = WakeBatchGuard::enter();
                for out in &mut active_outs {
                    out.send_frame(msg.to_vec()).expect("burst send");
                }
            }
            {
                let _batch = WakeBatchGuard::enter();
                for out in active_outs.drain(..) {
                    assert!(out.finish_and_shutdown());
                }
            }
            let mut total_bytes = 0usize;
            for h in readers {
                total_bytes += h.join().expect("reader thread");
            }
            let burst_ms = t_burst.elapsed().as_secs_f64() * 1e3;
            assert_eq!(total_bytes, ACTIVE * ROUNDS * msg.len());

            // Retire all idle sockets synchronously before the next scale point.
            for q in idle_queues.drain(..) {
                q.drain_blocking();
            }
            drop(idle_clients);

            println!(
                "STREAM_MUX_BENCH idle={idle} active={ACTIVE} pingpong_us={pp_us:.2} burst_rounds={ROUNDS} burst_ms={burst_ms:.2}"
            );
        }
    }

    #[test]
    fn mux_epoll_handles_idle_siblings_keepalive_slot_reuse_and_fin_cleanly() {
        // Exercises generation-tagged slab reuse, deadline min-heap keepalives,
        // peer FIN detection amidst 64 idle siblings, and dirty-slot deduplication.
        const IDLE: usize = 64;
        let mut idle_clients = Vec::with_capacity(IDLE);
        let mut idle_queues = Vec::with_capacity(IDLE);
        for _ in 0..IDLE {
            let (srv, cli) = tcp_pair();
            let q = register_socket(
                journal::direct::Writer {
                    socket: srv,
                    capture: None,
                },
                16,
                Duration::from_secs(30),
                Arc::new(AtomicBool::new(false)),
                None,
            )
            .ok()
            .expect("register idle sibling");
            idle_queues.push(q);
            idle_clients.push(cli);
        }

        // 1. Short keepalive socket emits SSE keepalive frame via deadline heap.
        let (ka_srv, mut ka_cli) = tcp_pair();
        let ka_out = StreamOut::spawn_socket(
            journal::direct::Writer {
                socket: ka_srv,
                capture: None,
            },
            Duration::from_millis(25),
        );
        let mut ka_buf = vec![0u8; SSE_KEEPALIVE_FRAME.len()];
        ka_cli
            .read_exact(&mut ka_buf)
            .expect("receive keepalive from epoll deadline heap");
        assert_eq!(ka_buf.as_slice(), SSE_KEEPALIVE_FRAME);
        assert!(ka_out.finish_and_shutdown());
        drop(ka_cli);

        // 2. Churn 32 short-lived sockets to stress generation-tagged slab reuse
        //    and `EPOLL_CTL_DEL` before fd close.
        for round in 0..32usize {
            let (srv, mut cli) = tcp_pair();
            let mut out = StreamOut::spawn_socket(
                journal::direct::Writer {
                    socket: srv,
                    capture: None,
                },
                Duration::ZERO,
            );
            let payload = format!("data: churn-{round}\n\n").into_bytes();
            out.send_frame(payload.clone()).expect("churn send");
            assert!(out.finish_and_shutdown());
            let mut got = Vec::new();
            cli.read_to_end(&mut got).expect("churn eof");
            assert_eq!(got, payload);
        }

        // 3. Peer half-close on a mid-slab idle socket retires ONLY that socket
        //    while its siblings remain healthy.
        idle_clients[31]
            .shutdown(Shutdown::Write)
            .expect("peer half-close on sibling 31");
        idle_queues[31].wait_until_removed();
        assert!(idle_queues[31].failed.load(Ordering::Acquire));
        assert!(!idle_queues[0].failed.load(Ordering::Acquire));
        assert!(!idle_queues[63].failed.load(Ordering::Acquire));

        // 4. Cleanly drain all remaining idle sockets.
        for (idx, q) in idle_queues.into_iter().enumerate() {
            if idx != 31 {
                q.drain_blocking();
            }
        }
        drop(idle_clients);
    }

    #[test]
    fn mux_round_publisher_batches_dirty_slots_and_recycles_frames_across_lanes() {
        const LANES: usize = 32;
        const ROUNDS: usize = 24;
        let mut servers = Vec::with_capacity(LANES);
        let mut readers = Vec::with_capacity(LANES);
        let mut outs = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let (server, mut client) = tcp_pair();
            let writer = journal::direct::Writer {
                socket: server.try_clone().expect("clone server"),
                capture: None,
            };
            outs.push(StreamOut::spawn_socket(writer, Duration::ZERO));
            servers.push(server);
            readers.push(std::thread::spawn(move || {
                let mut got = Vec::new();
                client.read_to_end(&mut got).expect("read stream to EOF");
                got
            }));
        }

        // Wait briefly for `StreamMux` to register all 32 sockets so every
        // `deliver_batch_into` observes an assigned `slot_token`.
        std::thread::sleep(Duration::from_millis(10));

        let mux = global_mux().expect("global StreamMux active");
        let flushes_before = mux.dirty_flush_calls.load(Ordering::Relaxed);
        let mut publisher = RoundPublisher::default();
        let mut recycled_hits = 0usize;

        for round in 0..ROUNDS {
            for (lane, out) in outs.iter_mut().enumerate() {
                let mut frame = out.frame();
                if round >= 4 && frame.capacity() > 0 {
                    recycled_hits += 1;
                }
                frame.extend_from_slice(
                    format!("data: {{\"lane\":{lane},\"round\":{round}}}\n\n").as_bytes(),
                );
                let q = out.queue().expect("open mux queue");
                publisher.stage(q, frame);
            }
            publisher.hand_off();
            publisher.drain();
            if round == 2 {
                // Give `StreamMux` one scheduling turn to flush recycled frames
                // back into `recycle_pool` before checking steady reuse.
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let flushes_after = mux.dirty_flush_calls.load(Ordering::Relaxed);
        let flush_delta = flushes_after.saturating_sub(flushes_before);
        // Without batching, 32 lanes x 24 rounds = 768 global dirty_slots
        // mutex acquisitions. With per-round batching, each round performs at
        // most 1 flush (allow a tiny margin for parallel unit tests sharing
        // the process-global mux).
        assert!(
            flush_delta <= ROUNDS * 4,
            "expected batched dirty_slots flushes (<= {} vs unbatched {}), got {flush_delta}",
            ROUNDS * 4,
            LANES * ROUNDS
        );
        assert!(
            recycled_hits >= (ROUNDS - 4) * LANES / 2,
            "expected steady frame reuse across lanes via shared mux pool, got {recycled_hits}/{}",
            (ROUNDS - 4) * LANES
        );

        // Oversized frames (> MAX_RECYCLED_FRAME_CAP) must be dropped rather
        // than retained in `MUX_LOCAL_FRAME_POOL`.
        MUX_LOCAL_FRAME_POOL.with(|p| p.borrow_mut().clear());
        recycle_frame(Vec::with_capacity(MAX_RECYCLED_FRAME_CAP + 4096));
        assert_eq!(MUX_LOCAL_FRAME_POOL.with(|p| p.borrow().len()), 0);
        recycle_frame(Vec::with_capacity(512));
        assert_eq!(MUX_LOCAL_FRAME_POOL.with(|p| p.borrow().len()), 1);

        for out in outs.drain(..) {
            assert!(out.finish_and_shutdown());
        }
        for (lane, handle) in readers.into_iter().enumerate() {
            let got = handle.join().expect("reader thread");
            let mut want = Vec::new();
            for round in 0..ROUNDS {
                want.extend_from_slice(
                    format!("data: {{\"lane\":{lane},\"round\":{round}}}\n\n").as_bytes(),
                );
            }
            assert_eq!(got, want, "lane {lane} byte mismatch");
        }
        drop(servers);
    }

    #[test]
    #[ignore = "CPU release microbenchmark comparing unbatched vs batched dirty-slot flush + frame pool across 4 rank threads x 256 lanes"]
    fn bench_round_publisher_dirty_batch_and_frame_pool_ab() {
        const RANKS: usize = 4;
        const LANES_PER_RANK: usize = 256;
        const ROUNDS: usize = 200;

        // Synthesize 4 ranks x 256 MuxQueues with assigned slot tokens and
        // measure pure enqueue + dirty-slot lock + frame-alloc/recycle overhead
        // under 4-thread contention (modeling C1024 = 4x256).
        let shared_dirty_old = Arc::new(Mutex::new(Vec::<u64>::with_capacity(4096)));
        let shared_dirty_new = Arc::new(Mutex::new(Vec::<u64>::with_capacity(4096)));
        let shared_recycle = Arc::new(Mutex::new(Vec::<Vec<u8>>::with_capacity(2048)));
        for _ in 0..1024 {
            shared_recycle.lock().unwrap().push(Vec::with_capacity(256));
        }

        // A. Baseline: per-lane global `dirty_slots` lock + per-lane `MuxQueue`
        //    `inner.recycle` lock on every frame (2x per-lane + 1x global/lane).
        let t_old = Instant::now();
        std::thread::scope(|s| {
            for r in 0..RANKS {
                let dirty = Arc::clone(&shared_dirty_old);
                s.spawn(move || {
                    let queues: Vec<Arc<MuxQueue>> = (0..LANES_PER_RANK)
                        .map(|i| {
                            let q = MuxQueue::new(512, Arc::new(AtomicBool::new(false)));
                            let mut inner = q.inner.lock().unwrap();
                            inner.slot_token = make_slot_token((r * LANES_PER_RANK + i) as u32, 1);
                            inner.dirty_enqueued = false;
                            drop(inner);
                            q
                        })
                        .collect();
                    for _ in 0..ROUNDS {
                        for q in &queues {
                            // Simulate GPU-thread `StreamOut::frame()` lock on
                            // `q.inner` + `PublicationThread` push + immediate
                            // global `dirty_slots` lock.
                            let _ = q.inner.lock().unwrap().frames.len();
                            let mut frame = Vec::with_capacity(256);
                            frame.extend_from_slice(b"data: {\"delta\":\"tok\"}\n\n");
                            let tok = q.push_locked_token(frame).expect("push");
                            if tok != UNASSIGNED_TOKEN {
                                dirty.lock().unwrap().push(tok);
                            }
                        }
                        // Simulate mux draining frames & re-arming dirty flags.
                        for q in &queues {
                            let mut inner = q.inner.lock().unwrap();
                            inner.frames.clear();
                            inner.dirty_enqueued = false;
                        }
                        dirty.lock().unwrap().clear();
                    }
                });
            }
        });
        let old_us = t_old.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;

        // B. New: 1 batched `dirty_slots` lock per rank per round + TLS
        //    `MUX_LOCAL_FRAME_POOL` (0 per-lane `inner` locks on `frame()`).
        let t_new = Instant::now();
        std::thread::scope(|s| {
            for r in 0..RANKS {
                let dirty = Arc::clone(&shared_dirty_new);
                let pool = Arc::clone(&shared_recycle);
                s.spawn(move || {
                    let queues: Vec<Arc<MuxQueue>> = (0..LANES_PER_RANK)
                        .map(|i| {
                            let q = MuxQueue::new(512, Arc::new(AtomicBool::new(false)));
                            let mut inner = q.inner.lock().unwrap();
                            inner.slot_token = make_slot_token((r * LANES_PER_RANK + i) as u32, 1);
                            inner.dirty_enqueued = false;
                            drop(inner);
                            q
                        })
                        .collect();
                    let mut local_pool: Vec<Vec<u8>> =
                        (0..256).map(|_| Vec::with_capacity(256)).collect();
                    let mut dirty_batch = Vec::with_capacity(LANES_PER_RANK);
                    let mut pass_recycled = Vec::with_capacity(LANES_PER_RANK);
                    for _ in 0..ROUNDS {
                        for q in &queues {
                            let mut frame = local_pool.pop().unwrap_or_else(|| {
                                let mut shared = pool.lock().unwrap();
                                let want = LOCAL_RECYCLE_REFILL_BATCH.min(shared.len());
                                let split = shared.len() - want;
                                local_pool.extend(shared.drain(split..));
                                local_pool.pop().unwrap_or_default()
                            });
                            frame.extend_from_slice(b"data: {\"delta\":\"tok\"}\n\n");
                            let _ = q.deliver_batch_into(frame, &mut dirty_batch);
                        }
                        {
                            let mut d = dirty.lock().unwrap();
                            d.extend_from_slice(&dirty_batch);
                        }
                        dirty_batch.clear();
                        // Simulate mux draining frames in 1 lock/lane & returning
                        // buffers in 1 batch lock per pass.
                        for q in &queues {
                            let mut inner = q.inner.lock().unwrap();
                            for mut f in inner.frames.drain(..) {
                                f.clear();
                                pass_recycled.push(f);
                            }
                            inner.dirty_enqueued = false;
                        }
                        {
                            let mut shared = pool.lock().unwrap();
                            let room = MAX_SHARED_RECYCLE_FRAMES.saturating_sub(shared.len());
                            let take = room.min(pass_recycled.len());
                            shared.extend(pass_recycled.drain(..take));
                            pass_recycled.clear();
                        }
                        dirty.lock().unwrap().clear();
                    }
                });
            }
        });
        let new_us = t_new.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;
        eprintln!(
            "[BENCH C1024 4x256 RoundPublisher+StreamMux] old_unbatched={old_us:.1} us/round  new_batched_pool={new_us:.1} us/round  speedup={:.2}x",
            old_us / new_us.max(1e-6)
        );
    }
}
