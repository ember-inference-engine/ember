//! The SSE/NDJSON writers, keep-alives, stream frames and logprob flushes; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// How many SSE frames one streaming lane may queue ahead of its writer task.
/// One frame is one `data: ...\n\n` event (or the whole terminal tail, which is
/// written as one buffer), so the bound is frames, not bytes. Sized to absorb
/// multi-round speculative bursts (up to 8 frames/round across 4 ranks) and
/// shared multiplexer scheduling jitter without causing a single healthy rank
/// to drop a frame ahead of its peers, while still bounding stalled clients
/// (~50 KiB per lane at ~200 B/frame).
pub(crate) const STREAM_QUEUE_FRAMES: usize = 256;

/// How many published frame buffers one lane's writer keeps for reuse. A
/// steady lane publishes one frame at a time and gets its single buffer back;
/// the small bound covers a publication that queues a second frame (a logprob
/// flush behind a delta) without retaining an unbounded number of buffers.
pub(super) const STREAM_RECYCLED_FRAMES: usize = 4;

/// The default gap between pre-token keep-alive frames. `--sse-keepalive 0`
/// disables them. A cold 450k-token prompt prefills for about 40 s, and an idle
/// client, proxy or load balancer must not see a committed 200 with no bytes for
/// the whole prefill.
pub(crate) const SSE_KEEPALIVE_DEFAULT_SECS: u64 = 10;

/// The pre-token keep-alive interval one rank's committed streams use.
///
/// In a `--gpus` world only rank 0's body is published: `world_proxy` relays
/// rank 0 to the client and compares every other rank's body. A follower's
/// `: keep-alive` comments can therefore never reach a client, and they are
/// rank-local bytes the comparator has to drop; a follower writes none. A
/// `--peer` rank has no same-process world (each process is its own front), so
/// it keeps the configured interval, and a single-rank boot is rank 0.
pub(crate) fn stream_keepalive_for_rank(
    rank: Option<usize>,
    in_world: bool,
    configured: u64,
) -> std::time::Duration {
    if in_world && rank.is_some_and(|rank| rank > 0) {
        std::time::Duration::ZERO
    } else {
        std::time::Duration::from_secs(configured)
    }
}

/// The keep-alive a committed SSE stream sends while it has published no data
/// frame. An SSE comment is ignored by every conforming parser, so it can
/// precede the first `data:` event without changing the client's view.
pub(crate) const SSE_KEEPALIVE_FRAME: &[u8] = b": keep-alive\n\n";

/// NDJSON has no comment syntax, so an Ollama stream's keep-alive is a blank
/// line: `json.Decoder`/line readers skip whitespace between values, and a
/// client that does not is no worse off than seeing silence.
pub(crate) const NDJSON_KEEPALIVE_FRAME: &[u8] = b"\n";

#[cfg(test)]
thread_local! {
    static IDLE_TICK: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> =
        const { std::cell::Cell::new(None) };
}

struct ThreadQueueInner {
    frames: std::collections::VecDeque<Vec<u8>>,
    recycle: Vec<Vec<u8>>,
    capacity: usize,
    closed: bool,
    exited: bool,
    waiting: bool,
}

/// Single-lock bounded frame queue + recycled buffer pool for a dedicated
/// writer thread (`StreamOutKind::Thread`).
///
/// Mirrors `stream_mux::MuxQueue`: one mutex guards both the frame FIFO and
/// recycled buffers so `send_frame` refills `local_recycle` under the same
/// lock, the writer swaps out all queued frames in one acquisition, and
/// `Condvar::notify_one` is issued only when the writer is actually parked.
pub(crate) struct ThreadQueue {
    inner: std::sync::Mutex<ThreadQueueInner>,
    cv: std::sync::Condvar,
    failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl ThreadQueue {
    fn new(
        capacity: usize,
        failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            inner: std::sync::Mutex::new(ThreadQueueInner {
                frames: std::collections::VecDeque::with_capacity(capacity.min(16)),
                recycle: Vec::with_capacity(STREAM_RECYCLED_FRAMES),
                capacity,
                closed: false,
                exited: false,
                waiting: false,
            }),
            cv: std::sync::Condvar::new(),
            failed,
        })
    }

    fn drain_recycle(&self, dst: &mut Vec<Vec<u8>>) {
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

    fn try_push_and_refill(
        &self,
        frame: Vec<u8>,
        local_recycle: &mut Vec<Vec<u8>>,
    ) -> std::io::Result<()> {
        let wake = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.closed || inner.exited {
                self.failed
                    .store(true, std::sync::atomic::Ordering::Release);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "the stream queue is full or the writer left",
                ));
            }
            if inner.frames.len() >= inner.capacity {
                self.failed
                    .store(true, std::sync::atomic::Ordering::Release);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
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
            let wake = inner.waiting;
            if wake {
                inner.waiting = false;
            }
            wake
        };
        if wake {
            self.cv.notify_one();
        }
        Ok(())
    }

    pub(crate) fn deliver_batch(&self, frame: Vec<u8>) {
        if self.failed.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let wake = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.closed || inner.exited || inner.frames.len() >= inner.capacity {
                drop(inner);
                self.failed
                    .store(true, std::sync::atomic::Ordering::Release);
                return;
            }
            inner.frames.push_back(frame);
            let wake = inner.waiting;
            if wake {
                inner.waiting = false;
            }
            wake
        };
        if wake {
            self.cv.notify_one();
        }
    }

    fn close(&self) {
        let wake = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.closed = true;
            let wake = inner.waiting;
            if wake {
                inner.waiting = false;
            }
            wake
        };
        if wake {
            self.cv.notify_one();
        }
    }
}

/// The writer side of one streamed lane.
///
/// The decode step must never block on a client: a slow reader would otherwise
/// stall every sibling lane in the wave for the socket's write timeout on every
/// token (docs/94). The step thread only enqueues a frame (`try_send`); a
/// dedicated writer task drains the queue in order. A full queue is a client
/// that cannot keep up, so the lane is cancelled exactly like a disconnect and
/// the step keeps its cadence. The writer task inherits the socket's write
/// timeout, so a reader that stops draining fails the writer and every later
/// enqueue reports the same cancellation.
enum StreamOutKind {
    Thread {
        queue: Option<std::sync::Arc<ThreadQueue>>,
        handle: Option<std::thread::JoinHandle<()>>,
    },
    #[cfg(target_os = "linux")]
    Mux {
        queue: Option<std::sync::Arc<super::stream_mux::MuxQueue>>,
    },
}

pub(crate) struct StreamOut {
    kind: StreamOutKind,
    pub(crate) failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Producer-local cache of recycled frame buffers drained in batches from
    /// the writer/multiplexer, avoiding per-frame mutex locks on `frame()` and
    /// `recycle_frame()`.
    local_recycle: Vec<Vec<u8>>,
}

impl StreamOut {
    /// Observe the next writer's first idle iteration after it published data.
    #[cfg(test)]
    pub(crate) fn observe_idle_tick() -> std::sync::mpsc::Receiver<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        IDLE_TICK.with(|slot| assert!(slot.replace(Some(tx)).is_none()));
        rx
    }

    /// Attach a real streaming socket writer to the shared non-blocking Linux
    /// `poll()` multiplexer (zero per-lane OS threads and zero blocking `join()`
    /// stalls on finish). Falls back to [`Self::spawn`] if the multiplexer is
    /// unavailable or on non-Linux targets.
    pub(super) fn spawn_socket(
        stream: journal::direct::Writer<std::net::TcpStream>,
        keepalive: std::time::Duration,
    ) -> Self {
        #[cfg(target_os = "linux")]
        {
            let failed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            #[cfg(test)]
            let idle_tick = IDLE_TICK.with(std::cell::Cell::take);
            match super::stream_mux::register_socket(
                stream,
                STREAM_QUEUE_FRAMES,
                keepalive,
                std::sync::Arc::clone(&failed),
                #[cfg(test)]
                idle_tick,
            ) {
                Ok(queue) => Self {
                    kind: StreamOutKind::Mux { queue: Some(queue) },
                    failed,
                    local_recycle: Vec::new(),
                },
                Err(stream) => Self::spawn(stream, keepalive),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self::spawn(stream, keepalive)
        }
    }

    /// Start a dedicated writer thread over an arbitrary `Write` sink.
    pub(crate) fn spawn(
        mut stream: impl std::io::Write + Send + 'static,
        keepalive: std::time::Duration,
    ) -> Self {
        Self::spawn_full(STREAM_QUEUE_FRAMES, keepalive, move |frame: &[u8]| {
            std::io::Write::write_all(&mut stream, frame)?;
            std::io::Write::flush(&mut stream)
        })
    }

    /// The shape the bounded-queue regressions use: `capacity` frames, one
    /// writer call per frame, in order.
    #[cfg(test)]
    pub(crate) fn spawn_with(
        capacity: usize,
        write: impl FnMut(&[u8]) -> std::io::Result<()> + Send + 'static,
    ) -> Self {
        Self::spawn_full(capacity, std::time::Duration::ZERO, write)
    }

    /// [`Self::spawn_with`] plus the pre-token keep-alive interval: an idle
    /// writer emits `SSE_KEEPALIVE_FRAME` until it writes its first queued frame.
    pub(crate) fn spawn_full(
        capacity: usize,
        keepalive: std::time::Duration,
        mut write: impl FnMut(&[u8]) -> std::io::Result<()> + Send + 'static,
    ) -> Self {
        let failed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&failed);
        let queue = ThreadQueue::new(capacity, std::sync::Arc::clone(&failed));
        let worker_queue = std::sync::Arc::clone(&queue);
        #[cfg(test)]
        let mut idle_tick = IDLE_TICK.with(std::cell::Cell::take);
        let handle = std::thread::spawn(move || {
            // Keep-alives are only for the window between the committed header
            // and the first published frame; once a frame is out the client has
            // proof of life.
            let mut published = false;
            #[cfg(test)]
            let mut waited_after_publication = false;
            let mut batch = std::collections::VecDeque::with_capacity(capacity.min(16));
            let mut recycled: Vec<Vec<u8>> = Vec::with_capacity(STREAM_RECYCLED_FRAMES);
            loop {
                #[cfg(test)]
                if published && idle_tick.is_some() {
                    // The observing test sends just one frame. Re-entering
                    // this loop after publication means the real idle tick
                    // (including any write it made) has completed.
                    if waited_after_publication {
                        let _ = idle_tick.take().unwrap().send(());
                    }
                    waited_after_publication = true;
                }
                let send_keepalive = {
                    let mut inner = worker_queue
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    for buf in recycled.drain(..) {
                        if inner.recycle.len() < STREAM_RECYCLED_FRAMES {
                            inner.recycle.push(buf);
                        }
                    }
                    let mut send_keepalive = false;
                    let mut timed_out_published = false;
                    if keepalive.is_zero() {
                        while inner.frames.is_empty() {
                            if inner.closed {
                                inner.exited = true;
                                return;
                            }
                            inner.waiting = true;
                            inner = worker_queue
                                .cv
                                .wait(inner)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                    } else {
                        let deadline = std::time::Instant::now() + keepalive;
                        while inner.frames.is_empty() {
                            if inner.closed {
                                inner.exited = true;
                                return;
                            }
                            let rem = deadline.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() {
                                if !published {
                                    send_keepalive = true;
                                } else {
                                    timed_out_published = true;
                                }
                                break;
                            }
                            inner.waiting = true;
                            let (guard, timeout) = worker_queue
                                .cv
                                .wait_timeout(inner, rem)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            inner = guard;
                            if timeout.timed_out() && inner.frames.is_empty() {
                                if !published {
                                    send_keepalive = true;
                                } else {
                                    timed_out_published = true;
                                }
                                break;
                            }
                        }
                    }
                    inner.waiting = false;
                    if !send_keepalive && !timed_out_published {
                        std::mem::swap(&mut batch, &mut inner.frames);
                    }
                    send_keepalive
                };
                if send_keepalive {
                    if write(SSE_KEEPALIVE_FRAME).is_err() {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                        let mut inner = worker_queue
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        inner.exited = true;
                        return;
                    }
                    continue;
                }
                if batch.is_empty() {
                    continue;
                }
                for mut frame in batch.drain(..) {
                    published = true;
                    if write(&frame).is_err() {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                        let mut inner = worker_queue
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        inner.exited = true;
                        return;
                    }
                    // The publisher built this buffer; give it back empty so
                    // the next publication does not allocate. A full pool drops
                    // the surplus rather than retaining memory for a fast lane.
                    frame.clear();
                    if recycled.len() < STREAM_RECYCLED_FRAMES {
                        recycled.push(frame);
                    }
                }
            }
        });
        Self {
            kind: StreamOutKind::Thread {
                queue: Some(queue),
                handle: Some(handle),
            },
            failed,
            local_recycle: Vec::new(),
        }
    }

    /// An empty buffer for one frame. For multiplexed sockets this serves
    /// lock-free from the rank thread's shared SSE frame pool (batch-refilled
    /// from `StreamMux` once per 64 frames, zero per-lane `MuxQueue::inner`
    /// locks on the GPU critical path). For thread-backed writers it drains
    /// `local_recycle` first.
    pub(crate) fn frame(&mut self) -> Vec<u8> {
        #[cfg(target_os = "linux")]
        if matches!(self.kind, StreamOutKind::Mux { .. }) {
            return super::stream_mux::take_frame();
        }
        if let Some(buf) = self.local_recycle.pop() {
            return buf;
        }
        if let StreamOutKind::Thread { queue, .. } = &self.kind {
            if let Some(queue) = queue.as_ref() {
                queue.drain_recycle(&mut self.local_recycle);
            }
        }
        self.local_recycle.pop().unwrap_or_default()
    }

    /// Give an unqueued buffer back to the lane's lock-free local pool.
    pub(crate) fn recycle_frame(&mut self, mut frame: Vec<u8>) {
        #[cfg(target_os = "linux")]
        if matches!(self.kind, StreamOutKind::Mux { .. }) {
            super::stream_mux::recycle_frame(frame);
            return;
        }
        frame.clear();
        if self.local_recycle.len() < STREAM_RECYCLED_FRAMES {
            self.local_recycle.push(frame);
        }
    }

    /// Queue a frame by moving its bytes, with no second copy. [`Self::write`]
    /// stays for callers that only hold a borrowed slice (headers, terminal
    /// bodies); the per-token publishers build into [`Self::frame`] and call
    /// this.
    pub(crate) fn send_frame(&mut self, frame: Vec<u8>) -> std::io::Result<()> {
        if self.failed() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the stream writer already failed",
            ));
        }
        match &self.kind {
            StreamOutKind::Thread { queue, .. } => {
                let Some(queue) = queue.as_ref() else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "the stream writer is closed",
                    ));
                };
                queue.try_push_and_refill(frame, &mut self.local_recycle)
            }
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => {
                let Some(queue) = queue.as_ref() else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "the stream writer is closed",
                    ));
                };
                queue.try_push(frame)
            }
        }
    }

    /// Drain queued frames and half-close the socket's write side.
    ///
    /// For multiplexed sockets this completes asynchronously on the I/O thread
    /// without blocking the GPU serving thread and returns `true` (indicating
    /// the multiplexer owns the final `shutdown(Shutdown::Write)`). For
    /// closure-based test writers it joins the thread and returns `false` so
    /// the caller shuts down its own socket handle.
    pub(crate) fn finish_and_shutdown(mut self) -> bool {
        match &mut self.kind {
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => {
                if let Some(q) = queue.take() {
                    q.close(true);
                }
                true
            }
            StreamOutKind::Thread { queue, handle } => {
                if let Some(q) = queue.take() {
                    q.close();
                }
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
                false
            }
        }
    }

    /// Synchronously wait until the writer has released its socket clone. Used
    /// only by `LaneSink::into_stream` on admission retries.
    pub(crate) fn drain_blocking(mut self) {
        match &mut self.kind {
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => {
                if let Some(q) = queue.take() {
                    q.drain_blocking();
                }
            }
            StreamOutKind::Thread { queue, handle } => {
                if let Some(q) = queue.take() {
                    q.close();
                }
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
        }
    }

    /// Whether the writer still accepts new frames.
    pub(crate) fn is_open(&self) -> bool {
        match &self.kind {
            StreamOutKind::Thread { queue, .. } => queue.is_some(),
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => queue.is_some(),
        }
    }

    /// Wait until the writer has exited / retired (e.g. after a disconnect).
    #[cfg(test)]
    pub(crate) fn wait_until_retired(&mut self) {
        match &mut self.kind {
            StreamOutKind::Thread { handle, .. } => {
                if let Some(h) = handle.take() {
                    h.join().expect("writer returned");
                }
            }
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => {
                if let Some(q) = queue.as_ref() {
                    q.wait_until_removed();
                }
            }
        }
    }

    /// Whether the writer task observed a failed write. The producer usually
    /// learns the same fact from the next enqueue; this is for the finish path,
    /// where no enqueue remains.
    pub(crate) fn failed(&self) -> bool {
        self.failed.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether this writer is monitored by the background Linux `StreamMux`
    /// (`POLLRDHUP` + non-blocking sends).
    pub(crate) fn is_mux(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self.kind, StreamOutKind::Mux { .. })
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// The queue the publication thread delivers this lane's batched frames
    /// into. `None` once the writer is closed.
    pub(crate) fn queue(&self) -> Option<super::round_publisher::LaneQueue> {
        let kind = match &self.kind {
            StreamOutKind::Thread { queue, .. } => super::round_publisher::LaneQueueKind::Thread(
                std::sync::Arc::clone(queue.as_ref()?),
            ),
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => {
                super::round_publisher::LaneQueueKind::Mux(std::sync::Arc::clone(queue.as_ref()?))
            }
        };
        Some(super::round_publisher::LaneQueue { kind })
    }
}

impl std::io::Write for StreamOut {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let len = buf.len();
        self.send_frame(buf.to_vec()).map(|()| len)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for StreamOut {
    fn drop(&mut self) {
        match &mut self.kind {
            // Closing the queue lets the multiplexer drain remaining frames
            // asynchronously and drop its socket clone without blocking the
            // GPU serving thread.
            #[cfg(target_os = "linux")]
            StreamOutKind::Mux { queue } => {
                if let Some(q) = queue.take() {
                    q.close(false);
                }
            }
            StreamOutKind::Thread { queue, handle } => {
                if let Some(q) = queue.take() {
                    q.close();
                }
                if let Some(handle) = handle.take() {
                    let _ = handle.join();
                }
            }
        }
    }
}

/// Pre-token keep-alive for a single-request stream.
///
/// The batch path owns its socket through `StreamOut`; the single-request path
/// writes its frames inline and blocks its own thread inside the prefill. This
/// guard runs one timer thread that owns a cloned socket and writes a comment
/// frame every interval while the request has published nothing. The clone and
/// the guard share one mutex, and [`Self::pause`] takes the clone out of it, so
/// once `pause` returns the timer can no longer write: the publisher's first
/// frame can never be split by a late keep-alive. `pause` is idempotent, and the
/// sink calls it before its first write; the request's exits call it before the
/// tail or the terminal error frame.
pub(crate) struct StreamKeepAlive {
    // The sink and its terminal path share this guard on the request thread.
    // Retire it at the first publication instead of locking an empty timer
    // for every subsequent token.
    inner: std::cell::Cell<Option<std::sync::Arc<KeepAliveInner>>>,
}

pub(crate) struct KeepAliveInner {
    pub(crate) frame: &'static [u8],
    stream: std::sync::Mutex<Option<journal::direct::Writer<std::net::TcpStream>>>,
    pub(crate) stop: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
    pub(crate) handle: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl StreamKeepAlive {
    /// A no-op guard for a non-streaming request, an interval of zero, or a
    /// client that already left.
    pub(crate) fn disabled() -> Self {
        Self { inner: None.into() }
    }

    /// Start the timer on a socket clone. The frame is the wire shape of the
    /// keep-alive for this stream (`SSE_KEEPALIVE_FRAME` or the NDJSON blank
    /// line).
    #[cfg(test)]
    pub(crate) fn spawn(
        stream: std::net::TcpStream,
        interval: std::time::Duration,
        frame: &'static [u8],
    ) -> Self {
        Self::spawn_writer(
            journal::direct::Writer {
                socket: stream,
                capture: None,
            },
            interval,
            frame,
        )
    }

    pub(super) fn spawn_writer(
        stream: journal::direct::Writer<std::net::TcpStream>,
        interval: std::time::Duration,
        frame: &'static [u8],
    ) -> Self {
        if interval.is_zero() {
            return Self::disabled();
        }
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let inner = std::sync::Arc::new(KeepAliveInner {
            frame,
            stream: std::sync::Mutex::new(Some(stream)),
            stop: std::sync::Mutex::new(Some(tx)),
            handle: std::sync::Mutex::new(None),
        });
        let timer = {
            let inner = std::sync::Arc::clone(&inner);
            std::thread::spawn(move || {
                use std::io::Write;
                loop {
                    match rx.recv_timeout(interval) {
                        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            let mut guard = match inner.stream.lock() {
                                Ok(guard) => guard,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            let Some(stream) = guard.as_mut() else {
                                return;
                            };
                            if stream
                                .write_all(inner.frame)
                                .and_then(|()| stream.flush())
                                .is_err()
                            {
                                // The client left during the prefill: stopping
                                // the timer is the early detection the committed
                                // header used to give. The publisher's next write
                                // reports the cancellation.
                                *guard = None;
                                return;
                            }
                        }
                    }
                }
            })
        };
        if let Ok(mut handle) = inner.handle.lock() {
            *handle = Some(timer);
        }
        Self {
            inner: Some(inner).into(),
        }
    }

    /// Stop the timer and wait for any in-flight keep-alive write. After this
    /// returns, no keep-alive byte can reach the socket.
    pub(crate) fn pause(&self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        // Dropping the sender wakes `recv_timeout` immediately; taking the
        // socket clone (under the same mutex the timer writes under) makes a
        // concurrent tick observe `None` and exit without writing.
        let stop = inner.stop.lock().ok().and_then(|mut guard| guard.take());
        drop(stop);
        let stream = inner.stream.lock().ok().and_then(|mut guard| guard.take());
        drop(stream);
        let handle = inner.handle.lock().ok().and_then(|mut guard| guard.take());
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

impl Drop for StreamKeepAlive {
    fn drop(&mut self) {
        self.pause();
    }
}

/// Project one publication for the contract single-request sink (the one
/// shared by chat, single-choice completions and contract image/audio chat).
///
/// A complete stop string cuts first, before any holdback: `cut_at_stop`
/// matches the empty stop at byte 0, so `stop: ""` (or any list containing it)
/// publishes exactly the empty buffered answer and the reply reports
/// `finish_reason: "stop"`. Only a suffix that could still become a stop is
/// withheld; the final flush releases an unmatched suffix. Template replay
/// keeps its historical cut-only branch and does not call this.
#[cfg(test)]
pub(crate) fn single_request_stream_text<'a>(
    text: &'a str,
    stops: &[String],
    finalizing: bool,
) -> &'a str {
    if let Some(cut) = cut_at_stop(stops, text) {
        return cut;
    }
    if stops.is_empty() {
        return text;
    }
    crate::mtp_serve::streamable_text(text, stops, finalizing)
}

/// The contract single-request sink's non-logprob projection and delta
/// publication. The production sink and its regressions drive this exact
/// state, so a sink-only cut/holdback regression cannot hide behind a
/// test-only projection helper.
pub(crate) struct SingleRequestNonLogprobSink<'a> {
    pub(crate) stream: &'a mut dyn std::io::Write,
    /// The request's one frame buffer: each publication serializes in place
    /// and hands the whole buffer to the writer, so a warmed publication adds
    /// no allocation. The batch lane recycles frames the same way.
    pub(crate) frame: &'a mut Vec<u8>,
    pub(crate) tokenizer: &'a ember_core::Tokenizer,
    pub(crate) chunk: &'a ChunkMeta,
    pub(crate) stops: &'a [String],
    pub(crate) stop_final: &'a std::cell::Cell<Option<FinalFlush>>,
    pub(crate) publication: &'a mut PublicationState,
    pub(crate) sent: &'a mut usize,
    /// The lane's first answer-content publication clock, set once on the
    /// first non-empty content delta this sink writes.
    pub(crate) first_content: &'a mut Option<std::time::Instant>,
    pub(crate) role_sent: &'a mut bool,
    /// Bytes of `delta.reasoning_content` already published on this stream.
    pub(crate) reasoning_sent: &'a mut usize,
    pub(crate) reasoning_expected: bool,
    pub(crate) responses_stream: Option<&'a mut protocols::ResponsesStream>,
    pub(crate) messages_stream: Option<&'a mut protocols::MessagesStream>,
    pub(crate) completion_plan: Option<&'a CompletionPlan>,
    pub(crate) responses_sent: &'a mut usize,
    pub(crate) messages_sent: &'a mut usize,
    pub(crate) prompt_len: usize,
    pub(crate) continuous_usage_stats: bool,
    /// The completion count already published on this stream.
    pub(crate) usage_sent: &'a mut u64,
}

impl SingleRequestNonLogprobSink<'_> {
    pub(crate) fn publish(&mut self, ids: &[u32]) -> Result<()> {
        let finalizing = self.stop_final.get().is_some();
        let plain_chat = self.responses_stream.is_none()
            && self.messages_stream.is_none()
            && self.completion_plan.is_none();
        let usage = self
            .continuous_usage_stats
            .then(|| super::wire::ChatUsage::new(self.prompt_len as u64, ids.len() as u64))
            .filter(|usage| usage.completion_tokens > *self.usage_sent);
        if plain_chat && self.reasoning_expected {
            self.publication
                .visible
                .ingest_with_ends::<false>(self.tokenizer, ids, finalizing)?;
            let text = self.publication.visible.text();
            let answer = self
                .publication
                .answer
                .update(self.tokenizer, ids, text, finalizing)?;
            let channel_seen = self.publication.answer.channel_open;
            let before = (*self.sent, *self.reasoning_sent);
            self.frame.clear();
            let result = super::render::publish_chat_reasoning_with_cached_head_into(
                self.frame,
                &mut self.publication.cached_head,
                text,
                self.chunk,
                self.stops,
                finalizing,
                answer,
                &self.publication.trimmed,
                channel_seen,
                &mut self.publication.stops,
                self.reasoning_sent,
                self.sent,
                self.role_sent,
                usage,
            )
            .and_then(|()| self.write_frame());
            if *self.sent > before.0 && self.first_content.is_none() {
                *self.first_content = Some(std::time::Instant::now());
            }
            if result.is_ok() && (*self.sent, *self.reasoning_sent) != before {
                if let Some(usage) = usage {
                    *self.usage_sent = usage.completion_tokens;
                }
            }
            return result;
        }
        if plain_chat {
            self.publication
                .visible
                .ingest_with_ends::<false>(self.tokenizer, ids, finalizing)?;
            let text = self.publication.visible.text();
            let (_cut, safe_end) = self
                .publication
                .stops
                .cut_and_safe_end(text, self.stops, finalizing, 0);
            let delta = text.get(*self.sent..safe_end).unwrap_or("");
            *self.sent = (*self.sent).max(safe_end);
            if delta.is_empty() {
                if let Some(usage) = usage {
                    self.frame.clear();
                    write_sse_usage_with_cached_head_into(
                        self.frame,
                        &mut self.publication.cached_head,
                        self.chunk,
                        usage,
                    );
                    self.write_frame()?;
                    *self.usage_sent = usage.completion_tokens;
                }
                return Ok(());
            }
            if self.first_content.is_none() {
                *self.first_content = Some(std::time::Instant::now());
            }
            self.frame.clear();
            write_sse_delta_with_cached_head_into::<serde_json::Value>(
                self.frame,
                &mut self.publication.cached_head,
                delta,
                self.chunk,
                !*self.role_sent,
                None,
                usage,
            )?;
            self.write_frame()?;
            if let Some(usage) = usage {
                *self.usage_sent = usage.completion_tokens;
            }
            *self.role_sent = true;
            return Ok(());
        }
        let delta: &str = if self.responses_stream.is_some() {
            self.publication.protocol_stream_delta_str(
                self.tokenizer,
                ids,
                self.stops,
                self.reasoning_expected,
                finalizing,
                self.responses_sent,
            )?
        } else if self.messages_stream.is_some() {
            self.publication.protocol_stream_delta_str(
                self.tokenizer,
                ids,
                self.stops,
                self.reasoning_expected,
                finalizing,
                self.messages_sent,
            )?
        } else {
            self.publication
                .visible
                .ingest_with_ends::<false>(self.tokenizer, ids, finalizing)?;
            let text = self.publication.visible.text();
            let (_cut, safe_end) = self
                .publication
                .stops
                .cut_and_safe_end(text, self.stops, finalizing, 0);
            let slice = text.get(*self.sent..safe_end).unwrap_or("");
            *self.sent = (*self.sent).max(safe_end);
            slice
        };
        if delta.is_empty() {
            return Ok(());
        }
        if self.first_content.is_none() {
            *self.first_content = Some(std::time::Instant::now());
        }
        if let Some(state) = self.responses_stream.as_mut() {
            if write_responses_delta(self.stream, state, delta).is_err() {
                return Err(client_gone());
            }
        } else if let Some(state) = self.messages_stream.as_mut() {
            if write_messages_delta(self.stream, state, delta).is_err() {
                return Err(client_gone());
            }
        } else if let Some(plan) = self.completion_plan {
            if write_completions_delta_with_logprobs(
                self.stream,
                self.chunk,
                0,
                delta,
                None::<&serde_json::Value>,
                plan.request.include_usage,
                (plan.request.include_usage && plan.request.continuous_usage_stats)
                    .then(|| {
                        protocols::completions_usage(self.prompt_len as u64, ids.len() as u64, 0, 0)
                    })
                    .as_ref(),
            )
            .is_err()
            {
                return Err(client_gone());
            }
        }
        *self.role_sent = true;
        Ok(())
    }

    /// Hand the frame this publication built to the writer. One `write_all` per
    /// frame keeps the sink's one-frame-per-queue-slot contract; an empty frame
    /// (no reasoning and no answer bytes yet) writes nothing.
    fn write_frame(&mut self) -> Result<()> {
        if self.frame.is_empty() {
            return Ok(());
        }
        self.stream
            .write_all(self.frame.as_slice())
            .and_then(|()| self.stream.flush())
            .map_err(|_| client_gone())
    }
}

/// Map already projected entries through the merged response contract. The
/// token vector is derived from the entries themselves, which makes a stale or
/// mis-indexed row fail the independent `published_entries` token-id check.
pub(crate) fn projected_logprobs_value(
    entries: &[TokenLogprob],
    request: &ChatLogprobRequest,
    tokenizer: &ember_core::Tokenizer,
) -> Result<serde_json::Value> {
    let published: Vec<u32> = entries.iter().map(|entry| entry.token).collect();
    Ok(chat_logprobs_value(
        entries,
        &published,
        request.response_options(),
        &|id| tokenizer.token_bytes(id),
    )?)
}

/// Zero-allocation streaming variant of [`projected_logprobs_value`].
pub(crate) fn projected_logprobs_wire<'a>(
    entries: &'a [TokenLogprob],
    request: &ChatLogprobRequest,
    tokenizer: &'a ember_core::Tokenizer,
) -> Result<ember_core::logprobs::ChatContentWire<'a, impl Fn(u32) -> Option<&'a [u8]>>> {
    crate::logprobs_serve::ensure_finite(entries)?;
    Ok(
        ember_core::logprobs::chat_content_wire(entries, request.response_options(), move |id| {
            tokenizer.token_bytes_slice(id)
        })
        .map_err(|error| {
            crate::logprobs_serve::LogprobHttpError::invalid_output(error.to_string())
        })?,
    )
}

/// Drain the entries one SSE delta (or a stop-closed frame) must carry. `None`
/// means no logprobs were requested or no entry is owed yet.
#[allow(dead_code)]
pub(crate) fn drained_logprobs(
    request: Option<&ChatLogprobRequest>,
    stream: &mut StreamLogprobs,
    tokenizer: &ember_core::Tokenizer,
    has_delta: bool,
) -> Result<Option<serde_json::Value>> {
    let Some(request) = request else {
        return Ok(None);
    };
    let entries = if has_delta {
        stream.take_for_delta(true)
    } else {
        Vec::new()
    };
    if entries.is_empty() {
        return Ok(None);
    }
    Ok(Some(projected_logprobs_value(
        &entries, request, tokenizer,
    )?))
}

/// Drain raw [`TokenLogprob`] entries for one SSE delta so callers can render
/// them through [`projected_logprobs_wire`] with zero intermediate allocations.
pub(crate) fn drain_logprob_entries(
    request: Option<&ChatLogprobRequest>,
    stream: &mut StreamLogprobs,
    has_delta: bool,
) -> Vec<TokenLogprob> {
    if request.is_none() || !has_delta {
        return Vec::new();
    }
    stream.take_for_delta(true)
}

/// Flush the final SSE logprob state at response finish. Sends any text the
/// delta path held back (a final split character), then releases the entries
/// still owed on a content-empty frame. Without logprobs this is a no-op.
#[allow(clippy::too_many_arguments)]
/// The finish flush is an SSE operation: never write an event onto a JSON
/// response or a stream whose client already left.
pub(crate) fn logprob_flush_enabled(streaming: bool, gone: bool) -> bool {
    streaming && !gone
}

/// Flush the final `/v1/completions` logprob state at response finish.
///
/// The chat flush writes a `{"content":[...]}` object; this route writes the
/// legacy arrays and advances the absolute `text_offset`. It is otherwise the
/// same held-tail release: a final split character (or a stop-clipped token
/// that published no text) is written with its entries on one final chunk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_completion_logprob_stream(
    conn: &mut NetConn,
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    entries: &[TokenLogprob],
    sent: &mut usize,
    gone: &mut bool,
    chunk: &ChunkMeta,
    request: Option<&ChatLogprobRequest>,
    stream: &mut StreamLogprobs,
    stops: &[String],
    offset: &mut usize,
) -> Result<()> {
    let Some(request) = request else {
        return Ok(());
    };
    let full = tokenizer.decode_visible(out)?;
    let stop_at = cut_at_stop(stops, &full).map(|cut| cut.len());
    if !stream.is_closed() && *sent == 0 {
        stream.restart();
        stream.offer(tokenizer, out, entries, 0, stop_at)?;
    }
    let limit = match stop_at {
        Some(stop) => stop.min(full.len()),
        None => full.len(),
    };
    let text = if limit > *sent {
        let text = full[*sent..limit].to_string();
        *sent = limit;
        text
    } else {
        String::new()
    };
    let owed = stream.take_pending();
    if text.is_empty() && owed.is_empty() {
        return Ok(());
    }
    let (wire, used) = crate::logprobs_serve::legacy_logprobs_wire(
        &owed,
        *offset,
        request.response_options(),
        |id| tokenizer.token_bytes_slice(id),
    )?;
    *offset += used;
    let include_usage = false;
    if write_completions_delta_with_logprobs(
        conn,
        chunk,
        0,
        &text,
        Some(&wire),
        include_usage,
        None,
    )
    .is_err()
    {
        *gone = true;
        serve_err!("[  warn  ] client hung up before the final completion logprob delta");
    }
    Ok(())
}

/// Flush the final SSE logprob state at response finish. Sends any text the
/// delta path held back (a final split character or a reasoning-gated prefix),
/// then releases the entries still owed on a content-empty frame. Without
/// logprobs this is a no-op.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_logprob_stream(
    writer: &mut dyn std::io::Write,
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    entries: &[TokenLogprob],
    sent: &mut usize,
    role_sent: &mut bool,
    gone: &mut bool,
    chunk: &ChunkMeta,
    request: Option<&ChatLogprobRequest>,
    stream: &mut StreamLogprobs,
    reasoning_expected: bool,
    stops: &[String],
    usage: Option<ChatUsage>,
) -> Result<()> {
    let Some(request) = request else {
        return Ok(());
    };
    let full = tokenizer.decode_visible(out)?;
    let (content_start, marker_seen) = answer_content_state(tokenizer, out)?;
    let answer_start = if reasoning_expected && !marker_seen {
        0
    } else {
        content_start
    };
    let stop_at = cut_at_stop(stops, full.get(answer_start..).unwrap_or(""))
        .map(|cut| answer_start + cut.len());
    if !stream.is_closed() && *sent == 0 && reasoning_expected {
        // The reasoning gate held the whole stream: reproject once with the
        // final answer/stop boundary so a stop string is honoured and the
        // entries match the text that is about to be sent.
        stream.restart();
        stream.offer(tokenizer, out, entries, answer_start, stop_at)?;
    }
    let limit = match (stream.is_closed(), stop_at) {
        (true, Some(stop)) => stop.min(full.len()),
        (true, None) => *sent,
        (false, Some(stop)) => stop.min(full.len()),
        (false, None) => full.len(),
    };
    if limit > *sent {
        let delta = full[*sent..limit].to_string();
        *sent = limit;
        let entries = stream.take_pending();
        let wire = projected_logprobs_wire(&entries, request, tokenizer)?;
        if write_sse_delta_with_logprobs(writer, &delta, chunk, !*role_sent, Some(&wire), usage)
            .is_err()
        {
            *gone = true;
            serve_err!("[  warn  ] client hung up before the final logprob delta");
            return Ok(());
        }
        *role_sent = true;
        return Ok(());
    }
    let entries = stream.take_pending();
    if !entries.is_empty() {
        let wire = projected_logprobs_wire(&entries, request, tokenizer)?;
        if write_sse_delta_with_logprobs(writer, "", chunk, !*role_sent, Some(&wire), usage)
            .is_err()
        {
            *gone = true;
            serve_err!("[  warn  ] client hung up before the final logprob frame");
            return Ok(());
        }
        *role_sent = true;
    }
    Ok(())
}

/// Commit every streaming lane's response at the point its prefill starts.
///
/// Everything a request can be refused for before this seam - validation, the
/// context limit, a full queue, no capacity, a staging refusal - has already
/// been decided, so an unstarted connection here no longer needs to keep its
/// status line. Sending the 200 now is what gives a 450k-token prefill a
/// response: the writer task then sends `: keep-alive` every interval until the
/// first real frame, so a client, proxy or load balancer never sees a committed
/// 200 with no bytes. A write failure is this lane's client leaving, not a
/// batch-wide failure: mark that lane finished so its prefill/decode work is
/// skipped and its leases return, and keep every sibling lane.
pub(crate) fn start_batch_streams(lives: &mut [Live], keepalive: std::time::Duration) {
    for live in lives.iter_mut() {
        if !live.streaming || live.gone {
            continue;
        }
        live.stream_keepalive = keepalive;
        if live.sink.peer_closed() {
            live.gone = true;
            live.done = true;
            serve_err!("[  warn  ] client hung up before the stream started");
            continue;
        }
        let _ = begin_lane_stream(live);
    }
}

/// Attach a lane's bounded writer if it is committed and writes straight to its
/// socket. A deferred lane must not get one yet: its response bytes are buffered
/// until the world confirms the lane, and a writer would let a keep-alive or a
/// delta overtake that buffered header. [`release_lane_deferred`] attaches it
/// after the flush.
pub(crate) fn attach_lane_writer(live: &mut Live) -> bool {
    if live.sink.has_writer() {
        return true;
    }
    if live.sink.deferred() {
        return true;
    }
    if live.sink.start_writer(live.stream_keepalive) {
        true
    } else {
        live.gone = true;
        live.done = true;
        false
    }
}

/// Commit a streaming lane's 200 header and hand its SSE bytes to the bounded
/// writer. Called once the request is admitted and its prefill is about to
/// start - never at admission, so every pre-prefill refusal still has a typed
/// status line.
pub(crate) fn begin_lane_stream(live: &mut Live) -> Result<bool> {
    if !live.streaming || live.gone {
        return Ok(false);
    }
    if !live.sink.started() {
        if let Err(error) = live.sink.begin_sse() {
            // A client that left before its first byte is a cancellation, not a
            // world failure: mark the lane gone and stop prefetching it.
            live.gone = true;
            live.done = true;
            serve_err!("[  warn  ] client hung up before the stream started: {error}");
            return Ok(false);
        }
    }
    if !live.sink.started() {
        // The sink's hold suppressed the 200: this lane still owes the world a
        // plan before it may frame anything. Do not attach a writer, or its
        // keep-alive would be the first bytes on an uncommitted connection.
        return Ok(false);
    }
    if !attach_lane_writer(live) {
        return Ok(false);
    }
    Ok(true)
}

/// Flush a deferred lane's buffered response and attach its bounded writer, in
/// that order: the header is the first byte in the buffer, so the writer starts
/// only after it is on the wire. A continuous-admission join that publishes its
/// first delta after release therefore writes through the queue, never on the
/// shared decode step.
pub(crate) fn release_lane_deferred(lane: &mut Live) {
    lane.sink.release_deferred();
    if lane.sink.started() && lane.sink.is_sse() && !lane.gone {
        let _ = attach_lane_writer(lane);
    }
}

/// Commit a lane that missed [`start_batch_streams`] - the final tail of a
/// successful answer with no published delta, or a lane released before the
/// seam - and make sure the writer exists. Returns whether the lane still has a
/// client to write to.
pub(crate) fn ensure_lane_stream(live: &mut Live) -> Result<bool> {
    begin_lane_stream(live)
}

/// Witness that the stream's transforms get one final publication. It has no
/// public constructor, so production cannot finalize on a bare `bool`: a call
/// site must go through [`final_flush`], which carries the predicate.
#[derive(Clone, Copy)]
pub(crate) struct FinalFlush;

/// Decide whether the streaming transform needs a final, flushing publication.
/// Every transform with held text is listed here; the plain visible sink needs
/// one too, but only when it is not a tool call (its JSON is a separate tail
/// delta) and not a logprob stream (which cuts in the answer itself).
pub(crate) fn final_flush(
    streaming: bool,
    mtp: bool,
    responses: bool,
    messages: bool,
    ollama: bool,
    native: bool,
    plain_visible: bool,
    tool: bool,
) -> Option<FinalFlush> {
    (streaming && (mtp || responses || messages || ollama || native || (plain_visible && !tool)))
        .then_some(FinalFlush)
}

/// The visible text of one publication. The plain visible sink keeps
/// `IncrementalVisibleText`'s state so a split UTF-8 character is not published
/// early; a logprob or Responses sink decodes the whole prefix and holds back
/// only a trailing replacement.
#[cfg(test)]
pub(crate) fn visible_stream_text<'a>(
    visible: &'a mut IncrementalVisibleText,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    has_logprobs: bool,
    responses_stream: bool,
    finalizing: bool,
) -> anyhow::Result<std::borrow::Cow<'a, str>> {
    if !has_logprobs && !responses_stream {
        return Ok(visible.update(tokenizer, ids, finalizing)?.into());
    }
    let mut text = tokenizer.decode_visible(ids)?;
    // Hold a trailing split character until the next token completes it
    // instead of publishing U+FFFD early.
    if let Some(whole) = text.strip_suffix('\u{FFFD}') {
        text.truncate(whole.len());
    }
    Ok(text.into())
}

/// Send the next MTP content delta through the same batch transform a dense
/// lane uses. The transform gains the MTP stop holdback from
/// [`stream_safe_end`]: a round publishes several tokens at
/// once, so a suffix that could still become a host stop is withheld until the
/// next round or finalisation. Delegating keeps tool suppression, reasoning
/// gating, split-character buffering and the finalisation flush in one place.
pub(crate) fn stream_mtp_text(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    debug_assert!(live.mtp.is_some(), "MTP streaming without a sidecar");
    stream_delta(live, tokenizer, finalizing)
}

pub(crate) fn stream_mtp_delta(live: &mut Live, tokenizer: &ember_core::Tokenizer) -> Result<()> {
    stream_mtp_text(live, tokenizer, live.done || live.stopped)
}

pub(crate) fn flush_mtp_stream(live: &mut Live, tokenizer: &ember_core::Tokenizer) -> Result<()> {
    stream_mtp_text(live, tokenizer, true)
}

/// Send this request's new text, if it is streaming.
///
/// A non-final publication holds back a trailing U+FFFD that may only be the
/// first byte(s) of a split UTF-8 character. The final publication
/// (`finalizing`) releases it so the stream ends with exactly the bytes
/// `decode_visible` yields for the whole prefix.
/// Write one choice's prompt echo when the stream begins. Returns false when
/// the client is gone; the caller cancels the whole group. The echo is written
/// once per choice, with that choice's own index and prompt text.
pub(crate) fn write_completion_echo(lane: &mut Live) -> bool {
    let (index, prompt_text, include_usage, usage) = {
        let Some(choice) = lane.completion.as_mut() else {
            return true;
        };
        if choice.echo_sent {
            return true;
        }
        choice.echo_sent = true;
        let group = choice.group.borrow();
        (
            choice.index,
            choice.prompt_text.clone(),
            group.include_usage,
            group.continuous_usage_stats.then(|| group.usage()),
        )
    };
    let mut frame = lane.sink.frame();
    let _ = write_completions_delta(
        &mut frame,
        &lane.chunk,
        index,
        &prompt_text,
        include_usage,
        usage.as_ref(),
    );
    if frame.is_empty() {
        lane.sink.recycle_frame(frame);
        return true;
    }
    lane.sink
        .send_frame(LaneReplyRoute::CompletionDelta, frame)
        .is_ok()
}

/// Send one completion choice's new visible text. The group supplies the
/// cumulative usage snapshot when `continuous_usage_stats` asked for it; a
/// write failure cancels the shared request because there is one socket.
pub(crate) fn stream_completion_delta(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    // The cursor (`sent`) is only advanced when the frame is published: a held
    // lane's later release must still carry the tokens it withheld.
    if live.sink.is_held() || !live.streaming || live.gone {
        return Ok(());
    }
    let Some(choice) = live.completion.as_ref() else {
        return Ok(());
    };
    if choice.group.borrow().cancelled {
        return Ok(());
    }
    let stops: &[String] = live
        .publication
        .cached_stops
        .get_or_insert_with(|| stop_strings(&live.req));
    live.publication
        .visible
        .ingest_with_ends::<false>(tokenizer, &live.out, finalizing)?;
    let text = live.publication.visible.text();
    // A stop string may straddle tokens, and a byte once written cannot be
    // retracted. Hold back a suffix that is still a proper prefix of a stop
    // until the next token completes it (cut) or the answer finalizes
    // (release). Without this, the stream publishes bytes the buffered reply
    // cuts away. The cursor searches only bytes that arrived since the last
    // publication.
    let (cut, ac_safe_end) = live
        .publication
        .stops
        .cut_and_safe_end(text, stops, finalizing, 0);
    let mut safe_end = cut.unwrap_or(text.len());
    if cut.is_none() && !stops.is_empty() {
        safe_end = ac_safe_end;
        if safe_end < live.sent {
            // Already-published bytes cannot be retracted; never rewind.
            return Ok(());
        }
    }
    let delta = text.get(live.sent..safe_end).unwrap_or("");
    live.sent = safe_end;
    if delta.is_empty() {
        return Ok(());
    }
    let (index, group, include_usage, usage) = {
        let mut state = choice.group.borrow_mut();
        state.set_generated(choice.index, live.usage_generated());
        (
            choice.index,
            std::rc::Rc::clone(&choice.group),
            state.include_usage,
            state.continuous_usage_stats.then(|| state.usage()),
        )
    };
    let mut frame = live.sink.frame();
    write_completions_delta_with_cached_head_into(
        &mut frame,
        &mut live.publication.cached_head,
        &live.chunk,
        index,
        delta,
        include_usage,
        usage.as_ref(),
    );
    if frame.is_empty() {
        live.sink.recycle_frame(frame);
        return Ok(());
    }
    if live
        .sink
        .send_frame(LaneReplyRoute::CompletionDelta, frame)
        .is_err()
    {
        group.borrow_mut().cancelled = true;
        return Err(client_gone());
    }
    Ok(())
}

/// Render one completion choice's buffered text and finish reason. The
/// transform is the same one the single-choice route uses: visible text, cut at
/// the first host stop string, `stop` for a model stop id or a stop string,
/// `length` otherwise.
pub(crate) fn completion_choice_text(
    tokenizer: &ember_core::Tokenizer,
    lane: &Live,
) -> Result<(String, &'static str)> {
    let visible = tokenizer.decode_visible(&lane.out)?;
    let (answer, stopped_by_string) = match cut_at_stop(&stop_strings(&lane.req), &visible) {
        Some(cut) => (cut.to_string(), true),
        None => (visible, false),
    };
    let finish = if lane.stopped || stopped_by_string {
        "stop"
    } else {
        "length"
    };
    let choice = lane
        .completion
        .as_ref()
        .expect("a completion lane carries its choice state");
    let echo = choice.group.borrow().echo;
    let text = if echo {
        format!("{}{answer}", choice.prompt_text)
    } else {
        answer
    };
    Ok((text, finish))
}

/// Record one choice in the shared answer and write its terminal chunk (or the
/// buffered body once every sibling finished). Returns the request-level usage
/// when this was the last choice, so the caller can count one answer.
pub(crate) fn publish_completion_choice(
    conn: &mut NetConn,
    lane: &mut Live,
    group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    text: String,
    finish: &'static str,
) -> Option<(usize, usize, usize)> {
    // A held choice contributes no bytes **and no usage**: recording it here
    // would count a state the world is about to retire in the request's
    // `usage.completion_tokens`.
    if lane.sink.is_held() {
        return None;
    }
    let (index, first_choice) = {
        let meta = lane.completion.as_ref()?;
        (meta.index, meta.first_choice)
    };
    let chunk = lane.chunk.clone();
    let generated = lane.usage_generated();
    let mut state = group.borrow_mut();
    if state.cancelled {
        return None;
    }
    state.set_generated(index, generated);
    state.note_lane_timing(first_choice, &lane.per_request, &lane.timing);
    state.record_choice(index, text, finish);
    let complete = state.finished == state.total;
    let include_usage = state.include_usage;
    let continuous = state.continuous_usage_stats;
    let streaming = state.streaming;
    let usage = state.usage();
    if streaming {
        let mut frame = lane.sink.frame();
        let _ = write_completions_finish(
            &mut frame,
            &chunk,
            index,
            finish,
            &usage,
            include_usage,
            continuous,
        );
        if frame.is_empty() {
            lane.sink.recycle_frame(frame);
        } else if lane
            .sink
            .send_frame(LaneReplyRoute::CompletionChoice, frame)
            .is_err()
        {
            state.cancelled = true;
            return None;
        }
        if complete {
            let mut tail = lane.sink.frame();
            state.finish_stream(&mut tail);
            if lane
                .sink
                .send_frame(LaneReplyRoute::CompletionChoice, tail)
                .is_err()
            {
                state.cancelled = true;
                return None;
            }
        }
    } else if complete {
        let body = state.response().to_string();
        let cors = conn.cors_block();
        let bytes = http_response_bytes(
            "200 OK",
            &body,
            conn.keep_alive,
            conn.head,
            conn.request_id.as_deref(),
            None,
            &cors,
        );
        conn.mark_started();
        if lane
            .sink
            .send_frame(LaneReplyRoute::CompletionChoice, bytes)
            .is_err()
        {
            state.cancelled = true;
            return None;
        }
    }
    complete.then(|| {
        (
            state.prompt_tokens.iter().sum::<u64>() as usize,
            state.generated.iter().sum::<u64>() as usize,
            state.cached_tokens.iter().sum::<u64>() as usize,
        )
    })
}

/// Send one content-free cumulative-usage chunk and record it.
fn publish_chat_usage_only(live: &mut Live, usage: super::wire::ChatUsage) -> Result<()> {
    let mut frame = live.sink.frame();
    write_sse_usage_with_cached_head_into(
        &mut frame,
        &mut live.publication.cached_head,
        &live.chunk,
        usage,
    );
    if live
        .sink
        .send_frame(LaneReplyRoute::ChatDelta, frame)
        .is_err()
    {
        return Err(client_gone());
    }
    live.note_chat_usage(usage);
    Ok(())
}

pub(crate) fn stream_delta(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    // The publication choke point. A lane holding a rank-local fact the step
    // plan has not applied publishes nothing at all: its remaining rungs still
    // stage and launch (the launch sequence must stay lockstep with the peers),
    // but every byte waits for the plan. `sent` is not advanced, so the first
    // publication after the release carries everything accumulated, exactly
    // once. This is the delta half of the sink's gate; the sink enforces it
    // again per write, so a future route cannot bypass it.
    if live.sink.is_held() {
        return Ok(());
    }
    if live.completion.is_some() {
        return stream_completion_delta(live, tokenizer, finalizing);
    }
    if live.chat_group.is_some() {
        return stream_chat_group_delta(live, tokenizer, finalizing);
    }
    if !live.streaming || live.gone {
        return Ok(());
    }
    // The first byte this request publishes commits the 200. Before it there is
    // still a status line left for a typed refusal.
    if !ensure_lane_stream(live)? {
        return Ok(());
    }
    if matches!(live.reply, LaneReply::Responses { .. }) && (live.native.is_some() || live.tool) {
        // Use the same parser and holdback as chat, with the Responses event
        // encoder. A JSON-grammar lane publishes its complete call at finish.
        return stream_chat_delta(live, tokenizer, finalizing);
    }
    if !matches!(live.reply, LaneReply::Chat) {
        // `/v1/messages` and `/v1/responses` keep their own SSE lifecycle on
        // the same lane: the answer suffix is the single path's projection, and
        // the protocol state renders the frames.
        return stream_protocol_delta(live, tokenizer, finalizing);
    }
    stream_chat_delta(live, tokenizer, finalizing)?;
    // If the content writer withheld text (e.g. a split UTF-8 scalar), send
    // the outstanding count on this already-started SSE stream.
    if let Some(usage) = live.chat_stream_usage() {
        publish_chat_usage_only(live, usage)?;
    }
    Ok(())
}

fn stream_chat_delta(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    if live.native.is_some() {
        // A native-family tool lane owns its own parser: reasoning, prose and
        // append-only argument fragments are published as they become
        // decidable. The legacy JSON grammar path below is never mixed in.
        let content_started = live
            .native
            .as_ref()
            .is_some_and(|native| native.content_started);
        let result = stream_native_delta(live, tokenizer, finalizing);
        if !content_started
            && live
                .native
                .as_ref()
                .is_some_and(|native| native.content_started)
        {
            live.timing.note_content_now();
        }
        return result;
    }
    if live.tool {
        // The tool-call JSON is emitted once, in the tail's `tool_calls`
        // delta; streaming its bytes as content would be a second, wrong
        // answer.
        return Ok(());
    }
    let usage = live.chat_stream_usage();
    let stops: &[String] = live
        .publication
        .cached_stops
        .get_or_insert_with(|| stop_strings(&live.req));
    if live.logprobs.is_some() {
        live.publication
            .visible
            .ingest(tokenizer, &live.out, finalizing)?;
    } else {
        live.publication
            .visible
            .ingest_with_ends::<false>(tokenizer, &live.out, finalizing)?;
    }
    let text = live.publication.visible.text();
    let answer = if live.logprobs.is_some() || live.reasoning_expected {
        live.publication
            .answer
            .update(tokenizer, &live.out, text, finalizing)?
    } else {
        AnswerState {
            start: 0,
            marker_seen: false,
            marker: None,
            pending_close: None,
        }
    };
    if live.reasoning_expected && live.logprobs.is_none() {
        // The plain sink owns the reasoning-then-content projection: the
        // preamble becomes `delta.reasoning_content` and only the answer after
        // the close marker becomes `delta.content`. A native lane returned
        // above; a logprob lane keeps its own gated transform below.
        let channel_seen = live.publication.answer.channel_open;
        let sent_before = live.sent;
        let mut frame = live.sink.frame();
        let result = super::render::publish_chat_reasoning_with_cached_head_into(
            &mut frame,
            &mut live.publication.cached_head,
            text,
            &live.chunk,
            stops,
            finalizing,
            answer,
            &live.publication.trimmed,
            channel_seen,
            &mut live.publication.stops,
            &mut live.reasoning_sent,
            &mut live.sent,
            &mut live.sent_role,
            usage,
        );
        if live.sent > sent_before {
            // The publish call advanced the answer cursor: the reasoning
            // preamble is published on its own channel, so this is content.
            live.timing.note_content_now();
        }
        if frame.is_empty() {
            live.sink.recycle_frame(frame);
        } else if live
            .sink
            .send_frame(LaneReplyRoute::ChatDelta, frame)
            .is_err()
        {
            return Err(client_gone());
        } else if let Some(usage) = usage {
            live.note_chat_usage(usage);
        }
        return result;
    }
    // The answer boundary is needed for a client stop even without logprobs:
    // a stop string in the reasoning preamble must not truncate the stream, and
    // the buffered reply cuts only the answer.
    let (mut content_start, marker_seen) = (answer.start, answer.marker_seen);
    if live.reasoning_expected && !marker_seen {
        if live.logprobs.is_some() {
            // The reasoning close marker has not appeared, so nothing in this
            // prefix can be attributed to the answer yet. Accumulate entries and
            // send no text; at finish without a marker the whole prefix is answer.
            live.stream_logprobs.offer_ends(
                tokenizer,
                &live.out,
                &live.logprob_entries,
                0,
                None,
                live.publication.visible.ends(),
            )?;
            return Ok(());
        }
        if !finalizing {
            // The plain sink has no separate reasoning channel. Withhold the
            // preamble like the logprob sink; on the final publication
            // `split_answer` makes the whole prefix the answer when no marker
            // exists, and `content_start` below is that boundary.
            return Ok(());
        }
    }
    if live.logprobs.is_some() && live.reasoning_expected && !live.logprob_answer_started {
        // The marker just appeared: drop the reasoning entries and start the
        // visible answer at the content boundary.
        live.stream_logprobs.discard_before_answer();
        live.logprob_answer_started = true;
        live.sent = content_start;
    }
    if !live.reasoning_expected && !marker_seen {
        content_start = 0;
    }
    if (live.logprobs.is_some() || live.reasoning_expected) && content_start > live.sent {
        // `split_answer` trims the newlines that follow the close marker; skip
        // them too instead of publishing them as answer content.
        live.sent = content_start;
    }
    let (stop_char, ac_safe_end) =
        live.publication
            .stops
            .cut_and_safe_end(text, stops, finalizing, content_start);
    if live.logprobs.is_some() {
        live.stream_logprobs.offer_ends(
            tokenizer,
            &live.out,
            &live.logprob_entries,
            content_start,
            stop_char,
            live.publication.visible.ends(),
        )?;
    }
    // A client stop cuts the stream where it cuts the JSON reply, with or
    // without logprobs. The cut is in answer content, never in reasoning text.
    let mut safe_end = stop_char.unwrap_or(text.len());
    // A speculative round publishes several tokens at once. A suffix that is
    // still a proper prefix of a host stop cannot be sent: the next round may
    // complete it, and a sent byte cannot be retracted. The dense path needs
    // the same rule because one token can also end in a partial match. Apply
    // it to answer content only; a stop in the reasoning preamble must not
    // truncate the answer. `finalizing` releases an unmatched suffix so the
    // stream ends with the buffered answer.
    if stop_char.is_none() && live.logprobs.is_none() && !stops.is_empty() {
        safe_end = ac_safe_end;
        if safe_end < live.sent {
            // The safe boundary moved behind the cursor. This is only possible
            // when a later publication completed a stop whose prefix was
            // already held; never rewind or resend.
            return Ok(());
        }
    }
    let delta = text.get(live.sent..safe_end).unwrap_or("");
    live.sent = safe_end;
    if !delta.is_empty() {
        live.timing.note_content_now();
    }
    let drained_entries = drain_logprob_entries(
        live.logprobs.as_ref(),
        &mut live.stream_logprobs,
        !delta.is_empty(),
    );
    let logprobs =
        if let (Some(request), false) = (live.logprobs.as_ref(), drained_entries.is_empty()) {
            Some(projected_logprobs_wire(
                &drained_entries,
                request,
                tokenizer,
            )?)
        } else {
            None
        };
    if delta.is_empty() {
        if let Some(logprobs) = logprobs {
            // A token clipped by a stop string publishes no text; its entry goes
            // on a content-empty frame so the streamed list matches the JSON list.
            let mut frame = live.sink.frame();
            let _ = write_sse_delta_with_cached_head_into(
                &mut frame,
                &mut live.publication.cached_head,
                "",
                &live.chunk,
                !live.sent_role,
                Some(&logprobs),
                usage,
            );
            live.sent_role = true;
            if live
                .sink
                .send_frame(LaneReplyRoute::ChatDelta, frame)
                .is_err()
            {
                return Err(client_gone());
            }
            if let Some(usage) = usage {
                live.note_chat_usage(usage);
            }
        }
        return Ok(());
    }
    let delta_after_content = safe_end > content_start;
    let empty_lp = ember_core::logprobs::ChatContentWire::empty(|_: u32| None);
    let mut frame = live.sink.frame();
    match (live.logprobs.as_ref(), logprobs.as_ref()) {
        (Some(_), Some(value)) => {
            let _ = write_sse_delta_with_cached_head_into(
                &mut frame,
                &mut live.publication.cached_head,
                delta,
                &live.chunk,
                !live.sent_role,
                Some(value),
                usage,
            );
        }
        (Some(_), None) if delta_after_content => {
            live.sink.recycle_frame(frame);
            return Err(LogprobHttpError::invalid_output(
                "an answer-content SSE delta has no matching published logprob entry",
            )
            .into());
        }
        (Some(_), None) => {
            let _ = write_sse_delta_with_cached_head_into(
                &mut frame,
                &mut live.publication.cached_head,
                delta,
                &live.chunk,
                !live.sent_role,
                Some(&empty_lp),
                usage,
            );
        }
        _ => {
            let _ = write_sse_delta_with_cached_head_into::<serde_json::Value>(
                &mut frame,
                &mut live.publication.cached_head,
                delta,
                &live.chunk,
                !live.sent_role,
                None,
                usage,
            );
        }
    };
    // The first delta that carries content also carries the role.
    live.sent_role = true;
    if live
        .sink
        .send_frame(LaneReplyRoute::ChatDelta, frame)
        .is_err()
    {
        return Err(client_gone());
    }
    if let Some(usage) = usage {
        live.note_chat_usage(usage);
    }
    Ok(())
}

/// Publish one streamed `/v1/messages` or `/v1/responses` delta.
///
/// The answer suffix is the single-request stream's projection
/// ([`responses_stream_delta`]: reasoning hold-back, partial UTF-8, stop
/// straddle, close markers), advanced over the publication's new bytes by
/// [`protocol_delta`]; the protocol's stream state renders the named frames. On
/// `/v1/responses` that projection is also the buffered reply's transform. The
/// state is created on first publication, so a deferred `message_start` reports
/// the count the wave kept rather than the one the local admission hoped for.
pub(crate) fn stream_protocol_delta(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    let ids_len = live.ids.len() as u64;
    let cached = live.reported_cached_tokens() as u64;
    let stops: &[String] = live
        .publication
        .cached_responses_stops
        .get_or_insert_with(|| responses_stop_strings(&live.req));
    live.publication
        .visible
        .ingest(tokenizer, &live.out, finalizing)?;
    let text = live.publication.visible.text();
    let ends = live.publication.visible.ends();
    let (delta, sent, _) = protocol_delta_str(
        &mut live.publication.answer,
        &mut live.publication.stripper,
        &mut live.publication.protocol_stops,
        &mut live.publication.protocol_base,
        &mut live.publication.protocol_channel,
        tokenizer,
        &live.out,
        text,
        ends,
        live.reasoning_expected,
        stops,
        finalizing,
        live.sent,
    )?;
    live.sent = sent;
    if delta.is_empty() {
        return Ok(());
    }
    // A non-empty Messages/Responses delta is published answer content, never
    // answer-channel framing.
    live.timing.note_content_now();
    let mut bytes = live.sink.frame();
    match &mut live.reply {
        LaneReply::Chat => {}
        LaneReply::Messages { plan, stream } => {
            let state = stream.get_or_insert_with(|| {
                protocols::MessagesStream::new(
                    plan.id.clone(),
                    live.chunk.model.clone(),
                    ids_len,
                    cached,
                )
            });
            state.write_delta_into(delta, &mut bytes);
        }
        LaneReply::Responses { plan, stream } => {
            let state = stream.get_or_insert_with(|| plan.stream(&live.chunk.model));
            state.write_delta_into(delta, &mut bytes);
        }
    }
    if bytes.is_empty() {
        live.sink.recycle_frame(bytes);
        return Ok(());
    }
    if live
        .sink
        .send_frame(LaneReplyRoute::ProtocolDelta, bytes)
        .is_err()
    {
        return Err(client_gone());
    }
    Ok(())
}

/// Queue protocol frames as one gated lane publication. They ride behind every
/// earlier frame on the lane's writer, exactly like a chat delta.
#[allow(dead_code)]
pub(crate) fn publish_lane_frames(
    live: &mut Live,
    route: LaneReplyRoute,
    frames: &[protocols::SseFrame],
) -> Result<()> {
    if frames.is_empty() {
        return Ok(());
    }
    // One buffer per lane, built in place and handed to the writer by move:
    // no payload String, no per-frame String, no concatenation copy, and no
    // `to_vec` in the sink. The bytes are exactly `render()`'s.
    let mut bytes = live.sink.frame();
    for frame in frames {
        frame.render_into(&mut bytes);
    }
    if live.sink.send_frame(route, bytes).is_err() {
        return Err(client_gone());
    }
    Ok(())
}
