//! Single-thread non-blocking `poll()` multiplexer for streaming SSE/NDJSON
//! client sockets on Linux.
//!
//! Replaces one dedicated OS thread per live streaming lane (`4 ranks x 32 lanes
//! = 128 threads`) and eliminates blocking `JoinHandle::join()` stalls on the
//! GPU serving thread when lanes finish (`LaneSink::end_response` and
//! `StreamOut::drop`).
//!
//! Sockets stay in their default blocking mode for any synchronous caller on
//! `NetConn`; the multiplexer issues per-call non-blocking
//! `send(..., MSG_DONTWAIT | MSG_NOSIGNAL)` so `O_NONBLOCK` on the shared open
//! file description is never mutated.

use std::collections::VecDeque;
use std::io;
use std::net::{Shutdown, TcpStream};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::journal;
use super::stream::{SSE_KEEPALIVE_FRAME, STREAM_RECYCLED_FRAMES};

/// Per-lane bounded frame queue shared between producers (`StreamOut`,
/// `RoundPublisher`) and the multiplexer thread.
pub(crate) struct MuxQueue {
    inner: Mutex<MuxQueueInner>,
    dirty: AtomicBool,
    pub(crate) failed: Arc<AtomicBool>,
}

struct MuxQueueInner {
    frames: VecDeque<Vec<u8>>,
    recycle: Vec<Vec<u8>>,
    capacity: usize,
    closed: bool,
    shutdown_write: bool,
    removed: bool,
    drained: Option<mpsc::Sender<()>>,
}

impl MuxQueue {
    fn new(capacity: usize, failed: Arc<AtomicBool>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(MuxQueueInner {
                frames: VecDeque::with_capacity(capacity.min(16)),
                recycle: Vec::new(),
                capacity,
                closed: false,
                shutdown_write: false,
                removed: false,
                drained: None,
            }),
            dirty: AtomicBool::new(true),
            failed,
        })
    }

    /// Move recycled frame buffers returned by the multiplexer thread into the
    /// producer's lock-free local cache in one lock acquisition.
    pub(crate) fn drain_recycle(&self, dst: &mut Vec<Vec<u8>>) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while dst.len() < STREAM_RECYCLED_FRAMES {
            let Some(buf) = inner.recycle.pop() else {
                break;
            };
            dst.push(buf);
        }
    }

    /// Push one frame without waking the multiplexer yet; returns `Ok(())` if
    /// queued, or `Err(BrokenPipe)` if the lane already failed, closed, or is at
    /// capacity.
    pub(crate) fn try_push_no_wake(&self, frame: Vec<u8>) -> io::Result<()> {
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
        drop(inner);
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Push one frame, piggybacking any available recycled buffers into
    /// `local_recycle` under the same lock acquisition, and wake the
    /// multiplexer if it is sleeping.
    pub(crate) fn try_push_and_refill(
        &self,
        frame: Vec<u8>,
        local_recycle: &mut Vec<Vec<u8>>,
    ) -> io::Result<()> {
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
        while local_recycle.len() < STREAM_RECYCLED_FRAMES {
            let Some(buf) = inner.recycle.pop() else {
                break;
            };
            local_recycle.push(buf);
        }
        drop(inner);
        self.dirty.store(true, Ordering::Release);
        wake();
        Ok(())
    }

    /// Deliver one frame from a batched `RoundPublisher` hand-off without
    /// waking yet. Marks `failed` if the queue is full or closed and returns
    /// `true` when the caller should issue a single post-batch `wake()`.
    pub(crate) fn deliver_batch(&self, frame: Vec<u8>) -> bool {
        if self.try_push_no_wake(frame).is_err() {
            self.failed.store(true, Ordering::Release);
            return false;
        }
        true
    }

    /// Return completed buffers from the multiplexer thread into the shared
    /// queue's recycle list under its single mutex.
    fn recycle_bufs(&self, bufs: &mut [Option<Vec<u8>>]) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in bufs {
            if inner.recycle.len() >= STREAM_RECYCLED_FRAMES {
                break;
            }
            if let Some(mut buf) = slot.take() {
                buf.clear();
                inner.recycle.push(buf);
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
        drop(inner);
        if need_wake {
            self.dirty.store(true, Ordering::Release);
            wake();
        }
    }

    /// Close this lane and wait until the multiplexer has dropped its socket
    /// clone. Used only by `LaneSink::into_stream` on admission retries so the
    /// writer's clone cannot outlive the re-queued socket.
    pub(crate) fn drain_blocking(&self) {
        let rx = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.removed {
                return;
            }
            inner.closed = true;
            let (tx, rx) = mpsc::channel();
            inner.drained = Some(tx);
            rx
        };
        self.dirty.store(true, Ordering::Release);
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
        let _ = rx.recv();
    }
}

struct WakeFd(RawFd);

impl WakeFd {
    fn new() -> io::Result<Self> {
        // SAFETY: `eventfd` takes an initial counter (0) and valid Linux flags;
        // negative return values are checked and converted to `io::Error`.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(fd))
    }

    fn raw(&self) -> RawFd {
        self.0
    }

    fn wake(&self) {
        let val: u64 = 1;
        // SAFETY: `self.0` is an open `eventfd` owned by `self` and `&val` is a
        // valid 8-byte readable buffer as required by `eventfd(2)`.
        let _ = unsafe {
            libc::write(
                self.0,
                (&val as *const u64).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
    }

    fn drain(&self) {
        let mut val: u64 = 0;
        loop {
            // SAFETY: `self.0` is a non-blocking `eventfd` owned by `self` and
            // `&mut val` is a valid 8-byte writable buffer.
            let n = unsafe {
                libc::read(
                    self.0,
                    (&mut val as *mut u64).cast::<libc::c_void>(),
                    std::mem::size_of::<u64>(),
                )
            };
            if n <= 0 {
                break;
            }
        }
    }
}

impl Drop for WakeFd {
    fn drop(&mut self) {
        // SAFETY: `self.0` is uniquely owned by `WakeFd` and closed once here.
        unsafe {
            libc::close(self.0);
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

struct StreamMux {
    wake_fd: WakeFd,
    sleeping: AtomicBool,
    wake_pending: AtomicBool,
    incoming: Mutex<Vec<MuxEntry>>,
}

static MUX: OnceLock<Option<Arc<StreamMux>>> = OnceLock::new();

fn global_mux() -> Option<&'static Arc<StreamMux>> {
    MUX.get_or_init(|| {
        let wake_fd = WakeFd::new().ok()?;
        let mux = Arc::new(StreamMux {
            wake_fd,
            sleeping: AtomicBool::new(false),
            wake_pending: AtomicBool::new(false),
            incoming: Mutex::new(Vec::new()),
        });
        let worker = Arc::clone(&mux);
        std::thread::Builder::new()
            .name("ember-stream-mux".to_string())
            .spawn(move || worker.run())
            .ok()?;
        Some(mux)
    })
    .as_ref()
}

/// Wake the shared stream multiplexer if it is currently parked in `poll()`.
pub(crate) fn wake() {
    if let Some(mux) = global_mux() {
        mux.signal_wake();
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
    }
    mux.signal_wake();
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

fn step_entry(entry: &mut MuxEntry, now: Instant) -> StepOutcome {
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
                entry.next_keepalive = Some(now + entry.keepalive);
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
        if !more && inner.closed {
            closed_shutdown = Some(inner.shutdown_write);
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
            if now >= due {
                if !entry.published {
                    entry.next_keepalive = Some(now + entry.keepalive);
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

    let mut to_recycle: [Option<Vec<u8>>; MAX_BATCH_FRAMES] = std::array::from_fn(|_| None);
    let mut recycle_n = 0usize;

    if entry.writer.capture.is_none() {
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
                        if !finished.is_keepalive && recycle_n < STREAM_RECYCLED_FRAMES {
                            to_recycle[recycle_n] = Some(finished.buf);
                            recycle_n += 1;
                        }
                    } else {
                        front.offset += written;
                        written = 0;
                    }
                }
                if recycle_n > 0 {
                    entry.queue.recycle_bufs(&mut to_recycle[..recycle_n]);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                let since = *entry.blocked_since.get_or_insert(now);
                if let Some(limit) = entry.write_timeout {
                    if now.saturating_duration_since(since) >= limit {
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
                    if recycle_n > 0 {
                        entry.queue.recycle_bufs(&mut to_recycle[..recycle_n]);
                    }
                    entry.queue.failed.store(true, Ordering::Release);
                    return StepOutcome::Remove;
                }
                Ok(n) => {
                    entry.blocked_since = None;
                    active.offset += n;
                    if active.offset >= active.buf.len() {
                        let finished = entry.pending.pop_front().expect("active frame present");
                        if !finished.is_keepalive && recycle_n < STREAM_RECYCLED_FRAMES {
                            to_recycle[recycle_n] = Some(finished.buf);
                            recycle_n += 1;
                        }
                    } else {
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    if recycle_n > 0 {
                        entry.queue.recycle_bufs(&mut to_recycle[..recycle_n]);
                    }
                    let since = *entry.blocked_since.get_or_insert(now);
                    if let Some(limit) = entry.write_timeout {
                        if now.saturating_duration_since(since) >= limit {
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
                    if recycle_n > 0 {
                        entry.queue.recycle_bufs(&mut to_recycle[..recycle_n]);
                    }
                    entry.queue.failed.store(true, Ordering::Release);
                    return StepOutcome::Remove;
                }
            }
        }
        if recycle_n > 0 {
            entry.queue.recycle_bufs(&mut to_recycle[..recycle_n]);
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
        inner.recycle.clear();
        inner.drained.take()
    };
    // Drop the cloned socket and `Arc<Direct>` before signalling any
    // `drain_blocking` waiter (e.g. `LaneSink::into_stream`).
    drop(entry);
    if let Some(tx) = drained {
        let _ = tx.send(());
    }
}

impl StreamMux {
    fn signal_wake(&self) {
        self.wake_pending.store(true, Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) {
            self.wake_fd.wake();
        }
    }

    fn run(self: Arc<Self>) {
        let mut slots: Vec<MuxEntry> = Vec::new();
        let mut want_pollout: Vec<bool> = Vec::new();
        let mut ready_pollout: Vec<bool> = Vec::new();
        let mut pending_more: Vec<bool> = Vec::new();
        let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(65);
        let mut poll_slot_idx: Vec<usize> = Vec::with_capacity(64);

        loop {
            // Drain newly registered sockets.
            {
                let mut incoming = self
                    .incoming
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !incoming.is_empty() {
                    slots.reserve(incoming.len());
                    want_pollout.reserve(incoming.len());
                    ready_pollout.reserve(incoming.len());
                    pending_more.reserve(incoming.len());
                    for entry in incoming.drain(..) {
                        slots.push(entry);
                        want_pollout.push(false);
                        ready_pollout.push(false);
                        pending_more.push(false);
                    }
                }
            }

            let now = Instant::now();
            let mut more_work = false;
            let mut idx = 0;
            while idx < slots.len() {
                let entry = &mut slots[idx];
                let dirty = entry.queue.dirty.load(Ordering::Relaxed)
                    && entry.queue.dirty.swap(false, Ordering::Acquire);
                let had_more = std::mem::take(&mut pending_more[idx]);
                let pollout_ready = std::mem::take(&mut ready_pollout[idx]);
                let active_ready =
                    !entry.pending.is_empty() && (!want_pollout[idx] || pollout_ready);
                let timer_due = entry.next_keepalive.is_some_and(|due| now >= due);
                let timeout_due = entry
                    .blocked_since
                    .zip(entry.write_timeout)
                    .is_some_and(|(since, limit)| now.saturating_duration_since(since) >= limit);
                let should_step = dirty || had_more || active_ready || timer_due || timeout_due;
                if should_step {
                    match step_entry(entry, now) {
                        StepOutcome::Idle => {
                            want_pollout[idx] = false;
                            idx += 1;
                        }
                        StepOutcome::MoreWork => {
                            want_pollout[idx] = false;
                            pending_more[idx] = true;
                            more_work = true;
                            idx += 1;
                        }
                        StepOutcome::WantPollout => {
                            want_pollout[idx] = true;
                            idx += 1;
                        }
                        StepOutcome::Remove => {
                            let removed = slots.swap_remove(idx);
                            want_pollout.swap_remove(idx);
                            ready_pollout.swap_remove(idx);
                            pending_more.swap_remove(idx);
                            retire_entry(removed);
                        }
                    }
                } else {
                    idx += 1;
                }
            }

            if more_work {
                continue;
            }

            // Build `pollfd` slice: index 0 is always `wake_fd`, followed only
            // by currently backpressured sockets.
            pollfds.clear();
            poll_slot_idx.clear();
            pollfds.push(libc::pollfd {
                fd: self.wake_fd.raw(),
                events: libc::POLLIN,
                revents: 0,
            });
            let mut next_deadline: Option<Instant> = None;
            for (slot_idx, entry) in slots.iter().enumerate() {
                if want_pollout[slot_idx] {
                    pollfds.push(libc::pollfd {
                        fd: entry.fd,
                        events: libc::POLLOUT,
                        revents: 0,
                    });
                    poll_slot_idx.push(slot_idx);
                    if let (Some(since), Some(limit)) = (entry.blocked_since, entry.write_timeout) {
                        let d = since + limit;
                        next_deadline = Some(next_deadline.map_or(d, |cur| cur.min(d)));
                    }
                }
                if let Some(due) = entry.next_keepalive {
                    next_deadline = Some(next_deadline.map_or(due, |cur| cur.min(due)));
                }
            }

            self.sleeping.store(true, Ordering::SeqCst);
            if self.wake_pending.swap(false, Ordering::SeqCst) {
                self.sleeping.store(false, Ordering::SeqCst);
                continue;
            }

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
                self.sleeping.store(false, Ordering::SeqCst);
                continue;
            }

            // SAFETY: `pollfds` is a valid contiguous buffer of `pollfds.len()`
            // `libc::pollfd` elements whose fds (`wake_fd` and active `MuxEntry`
            // sockets) remain open for the duration of this `poll` call.
            let rc = unsafe {
                libc::poll(
                    pollfds.as_mut_ptr(),
                    pollfds.len() as libc::nfds_t,
                    timeout_ms,
                )
            };
            self.sleeping.store(false, Ordering::SeqCst);

            if rc > 0 {
                if (pollfds[0].revents & libc::POLLIN) != 0 {
                    self.wake_fd.drain();
                }
                for (pfd, &slot_idx) in pollfds[1..].iter().zip(&poll_slot_idx) {
                    if pfd.revents != 0 {
                        ready_pollout[slot_idx] = true;
                    }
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
}
