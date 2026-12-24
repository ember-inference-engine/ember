//! Linux O(1)-thread `epoll(7)` non-blocking HTTP accept reader (`#2008`).
//!
//! Multiplexes client HTTP header and body reads for all accepted connections
//! on a single named `world-accept-io` thread so silent or slow-loris clients
//! never occupy `AcceptPool` worker threads and never head-of-line block
//! `/health`, `/metrics`, or generation admission.
//!
//! Completed generation requests are handed directly to `IncomingSink` (fast,
//! non-blocking); completed non-generation requests (`/health`, `/metrics`,
//! `/internal/*`) are dispatched onto the bounded `AcceptPool` (`world-accept-*`)
//! so blocking rank loopback RPCs never stall the accept-reader loop.

use std::collections::VecDeque;
use std::io::{self, Read};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::rank_group::RankWorld;

use super::admission::{
    finish_accepted_request, AcceptedConnections, ConnectionGuard, HeadArcGuard, HeadArrivals,
    IncomingSink, CLIENT_READ_TIMEOUT, FAILED_HEALTH_IO,
};
use super::*;

const TOKEN_WAKE: u64 = u64::MAX;
/// Keep `slot < u32::MAX - 1` so `((gen as u64) << 32) | (slot as u64)` can
/// never collide with [`TOKEN_WAKE`] (`u64::MAX`) for any generation.
const MAX_CLIENT_SLOTS: usize = (u32::MAX - 1) as usize;
const EPOLL_BATCH: usize = 128;
/// Reusable shard-local scratch buffer for reading HTTP request heads.
const HEAD_SCRATCH_BYTES: usize = 16 * 1024;
/// Cap recycled header accumulation buffers kept in `world-accept-io`.
const HEAD_BUF_POOL_MAX: usize = 32;
const HEAD_BUF_POOL_CAP_LIMIT: usize = 16 * 1024;
/// Cap bytes read from any single client per epoll turn so one multi-MiB upload
/// yields cleanly to sibling `/health` probes and smaller generation requests.
const MAX_ACCEPT_READ_PER_TICK: usize = 256 * 1024;
/// Periodic sweep cadence for the 60 s per-client inactivity timeout.
const SWEEP_SLICE: Duration = Duration::from_millis(250);

#[inline]
fn encode_client_token(slot: u32, gen: u32) -> u64 {
    debug_assert!((slot as usize) < MAX_CLIENT_SLOTS);
    ((gen as u64) << 32) | (slot as u64)
}

#[inline]
fn decode_client_token(token: u64) -> (u32, u32) {
    ((token & 0xffff_ffff) as u32, (token >> 32) as u32)
}

struct ClientSlot<T> {
    gen: u32,
    entry: Option<T>,
}

/// O(1) generation-tagged slot table for pending accepted sockets.
///
/// Replaces `HashMap<u64, PendingClient>` so every intermediate HTTP chunk
/// mutates its `PendingClient` in place without SipHash lookups or struct
/// moves, while rejecting stale epoll tokens from recycled slots.
struct ClientSlab<T> {
    slots: Vec<ClientSlot<T>>,
    free: Vec<u32>,
    len: usize,
}

impl<T> ClientSlab<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn insert(&mut self, value: T) -> (u32, u32) {
        if let Some(slot) = self.free.pop() {
            let s = &mut self.slots[slot as usize];
            debug_assert!(s.entry.is_none());
            s.entry = Some(value);
            self.len += 1;
            return (slot, s.gen);
        }
        let slot = u32::try_from(self.slots.len()).expect("accept client slab slot overflow");
        assert!(
            (slot as usize) < MAX_CLIENT_SLOTS,
            "accept client slab exceeded token slot capacity"
        );
        self.slots.push(ClientSlot {
            gen: 1,
            entry: Some(value),
        });
        self.len += 1;
        (slot, 1)
    }

    #[inline]
    fn get_mut(&mut self, slot: u32, gen: u32) -> Option<&mut T> {
        let s = self.slots.get_mut(slot as usize)?;
        if s.gen != gen {
            return None;
        }
        s.entry.as_mut()
    }

    #[inline]
    fn remove(&mut self, slot: u32, gen: u32) -> Option<T> {
        let s = self.slots.get_mut(slot as usize)?;
        if s.gen != gen {
            return None;
        }
        let entry = s.entry.take()?;
        s.gen = s.gen.wrapping_add(1).max(1);
        self.free.push(slot);
        self.len -= 1;
        Some(entry)
    }

    fn iter(&self) -> impl Iterator<Item = (u32, u32, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| s.entry.as_ref().map(|entry| (idx as u32, s.gen, entry)))
    }

    fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.free.clear();
        self.len = 0;
        self.slots.drain(..).filter_map(|s| s.entry)
    }
}

#[inline]
fn take_head_buf(pool: &mut Vec<Vec<u8>>, min_cap: usize) -> Vec<u8> {
    if let Some(mut buf) = pool.pop() {
        buf.clear();
        if buf.capacity() < min_cap {
            buf.reserve(min_cap);
        }
        buf
    } else {
        Vec::with_capacity(min_cap.max(1024))
    }
}

#[inline]
fn recycle_head_buf(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    if buf.capacity() > 0
        && buf.capacity() <= HEAD_BUF_POOL_CAP_LIMIT
        && pool.len() < HEAD_BUF_POOL_MAX
    {
        buf.clear();
        pool.push(buf);
    }
}

pub(super) struct AcceptHttpJob {
    pub(super) stream: TcpStream,
    pub(super) ports: Vec<u16>,
    pub(super) world: Arc<RankWorld>,
    pub(super) sink: IncomingSink,
    pub(super) heads: Option<Arc<HeadArrivals>>,
    pub(super) guard: Option<ConnectionGuard>,
    pub(super) connections: Arc<AcceptedConnections>,
    /// True when this socket already served at least one response on a
    /// persistent HTTP/1.1 Keep-Alive connection: clean idle EOF, timeout, or
    /// shutdown before any byte of the next request closes silently (RFC 9112
    /// §9.8).
    pub(super) reused: bool,
    /// Any pipelined bytes already read past the previous request's body.
    pub(super) initial_bytes: Vec<u8>,
    #[cfg(test)]
    pub(super) initial_cohort: Option<Arc<super::cohort_gate::CohortGate>>,
}

struct ReaderCounters {
    spawned: AtomicUsize,
    active: AtomicUsize,
}

impl Default for ReaderCounters {
    fn default() -> Self {
        Self {
            spawned: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
        }
    }
}

struct ReaderQueue {
    incoming: VecDeque<AcceptHttpJob>,
    stopping: bool,
    wake_armed: bool,
}

struct ReaderRuntime {
    queue: Arc<Mutex<ReaderQueue>>,
    wake_fd: Arc<OwnedFd>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct ReaderState {
    runtime: Option<ReaderRuntime>,
    stopped: bool,
}

/// Lazily-spawned single-thread Linux `epoll(7)` HTTP head/body reader.
pub(super) struct AcceptReader {
    state: Mutex<ReaderState>,
    counters: Arc<ReaderCounters>,
}

impl Default for AcceptReader {
    fn default() -> Self {
        Self {
            state: Mutex::new(ReaderState {
                runtime: None,
                stopped: false,
            }),
            counters: Arc::new(ReaderCounters::default()),
        }
    }
}

impl AcceptReader {
    /// Submit an accepted socket to the non-blocking epoll HTTP reader.
    /// Returns `Err(Box::new(job))` only if the `world-accept-io` thread
    /// cannot be spawned (e.g. `EAGAIN`) or the reader is already stopping.
    pub(super) fn submit(&self, job: AcceptHttpJob) -> Result<(), Box<AcceptHttpJob>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.stopped {
            return Err(Box::new(job));
        }
        if st.runtime.is_none() {
            let wake_fd = match create_eventfd() {
                Ok(fd) => Arc::new(fd),
                Err(err) => {
                    serve_err!("[  warn  ] World front accept: create eventfd failed: {err}");
                    return Err(Box::new(job));
                }
            };
            let epfd = match create_epoll() {
                Ok(fd) => fd,
                Err(err) => {
                    serve_err!("[  warn  ] World front accept: create epoll failed: {err}");
                    return Err(Box::new(job));
                }
            };
            let queue = Arc::new(Mutex::new(ReaderQueue {
                incoming: VecDeque::new(),
                stopping: false,
                wake_armed: false,
            }));
            let q_clone = Arc::clone(&queue);
            let wake_clone = Arc::clone(&wake_fd);
            let counters = Arc::clone(&self.counters);
            counters.spawned.store(1, Ordering::SeqCst);
            match std::thread::Builder::new()
                .name("world-accept-io".to_string())
                .spawn(move || run_accept_reader(epfd, q_clone, wake_clone, counters))
            {
                Ok(thread) => {
                    st.runtime = Some(ReaderRuntime {
                        queue,
                        wake_fd,
                        thread: Some(thread),
                    });
                }
                Err(err) => {
                    self.counters.spawned.store(0, Ordering::SeqCst);
                    serve_err!(
                        "[  warn  ] World front accept: failed to spawn world-accept-io: {err}"
                    );
                    return Err(Box::new(job));
                }
            }
        }
        let rt = st.runtime.as_ref().expect("accept reader runtime present");
        let need_wake = {
            let mut q = rt
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if q.stopping {
                return Err(Box::new(job));
            }
            self.counters.active.fetch_add(1, Ordering::SeqCst);
            q.incoming.push_back(job);
            let wake = !q.wake_armed;
            q.wake_armed = true;
            wake
        };
        let wake_fd = need_wake.then(|| Arc::clone(&rt.wake_fd));
        drop(st);
        if let Some(wake_fd) = wake_fd {
            signal_eventfd(&wake_fd);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> (usize, usize) {
        (
            self.counters.spawned.load(Ordering::SeqCst),
            self.counters.active.load(Ordering::SeqCst),
        )
    }

    /// Wake the epoll reader, drain every parked client with its typed shutdown
    /// or abort response, and join the `world-accept-io` thread.
    pub(super) fn stop(&self) {
        let rt = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.stopped = true;
            st.runtime.take()
        };
        if let Some(mut rt) = rt {
            let need_wake = {
                let mut q = rt
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.stopping = true;
                let wake = !q.wake_armed;
                q.wake_armed = true;
                wake
            };
            if need_wake {
                signal_eventfd(&rt.wake_fd);
            }
            if let Some(handle) = rt.thread.take() {
                let _ = handle.join();
            }
        }
    }
}

fn create_eventfd() -> io::Result<OwnedFd> {
    // SAFETY: `eventfd` takes plain integer flags and returns a new owned fd or -1.
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd >= 0` is a freshly created file descriptor owned by us.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn create_epoll() -> io::Result<OwnedFd> {
    // SAFETY: `epoll_create1` takes plain integer flags and returns a new owned fd or -1.
    let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd >= 0` is a freshly created file descriptor owned by us.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn signal_eventfd(fd: &OwnedFd) {
    let val: u64 = 1;
    // SAFETY: `val` is an initialized 8-byte buffer and `fd` is a valid eventfd.
    let _ = unsafe {
        libc::write(
            fd.as_raw_fd(),
            (&val as *const u64).cast::<libc::c_void>(),
            std::mem::size_of::<u64>(),
        )
    };
}

fn drain_eventfd(fd: &OwnedFd) {
    let mut buf: u64 = 0;
    loop {
        // SAFETY: `buf` is an 8-byte stack buffer and `fd` is a valid nonblocking eventfd.
        let n = unsafe {
            libc::read(
                fd.as_raw_fd(),
                (&mut buf as *mut u64).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
        if n >= 0 {
            // Non-semaphore eventfd resets its counter to zero on a single read.
            break;
        }
        if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            break;
        }
    }
}

fn epoll_add(epfd: RawFd, fd: RawFd, token: u64, events: u32) -> bool {
    let mut ev = libc::epoll_event { events, u64: token };
    // SAFETY: `ev` is an initialized `epoll_event` and `epfd`/`fd` are live open descriptors.
    unsafe { libc::epoll_ctl(epfd, libc::EPOLL_CTL_ADD, fd, &mut ev) == 0 }
}

fn epoll_del(epfd: RawFd, fd: RawFd) {
    // SAFETY: deleting an fd registered on `epfd`; kernel ignores event pointer on DEL.
    unsafe {
        libc::epoll_ctl(epfd, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
    }
}

enum ReadPhase {
    Head {
        buf: Vec<u8>,
        last_progress: Instant,
    },
    Body {
        request: Request,
        body: Vec<u8>,
        have: usize,
        length: usize,
        head_at: Instant,
        keep_alive: bool,
        extra: Vec<u8>,
        announced: Option<HeadArcGuard>,
        lane_protocol: crate::protocols::WireProtocol,
        last_progress: Instant,
    },
}

struct PendingClient {
    job: AcceptHttpJob,
    phase: ReadPhase,
    registered: bool,
}

impl PendingClient {
    fn last_progress(&self) -> Instant {
        match &self.phase {
            ReadPhase::Head { last_progress, .. } | ReadPhase::Body { last_progress, .. } => {
                *last_progress
            }
        }
    }

    fn is_idle_reused(&self) -> bool {
        self.job.reused && matches!(&self.phase, ReadPhase::Head { buf, .. } if buf.is_empty())
    }
}

enum StepOutcome {
    Pending,
    Failed,
    IdleClosed,
    Ready,
}

fn answer_head_failure(stream: &mut TcpStream, world: &RankWorld, error: &anyhow::Error) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(FAILED_HEALTH_IO));
    if crate::serve::shutdown::requested() {
        write_json_error(
            stream,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        return;
    }
    if let Some(reason) = world.abort_reason() {
        write_abort_json_error(stream, "rank_world_aborted", &reason);
        return;
    }
    let (code, kind) = read_failure_status(error);
    write_json_error(stream, code, kind, &error.to_string());
}

fn answer_body_failure(
    stream: &mut TcpStream,
    world: &RankWorld,
    lane_protocol: crate::protocols::WireProtocol,
    error: &anyhow::Error,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(FAILED_HEALTH_IO));
    if crate::serve::shutdown::requested() {
        write_json_error(
            stream,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        return;
    }
    if let Some(reason) = world.abort_reason() {
        write_lane_abort_error(stream, lane_protocol, "rank_world_aborted", &reason);
        return;
    }
    let (code, kind) = read_failure_status(error);
    write_json_error(stream, code, kind, &error.to_string());
}

#[allow(clippy::too_many_arguments)]
fn finalize_body_and_dispatch(
    job: AcceptHttpJob,
    mut request: Request,
    mut body: Vec<u8>,
    length: usize,
    head_at: Instant,
    keep_alive: bool,
    extra: Vec<u8>,
    announced: Option<HeadArcGuard>,
) {
    body.truncate(length);
    let header_salt = super::dp_ep::request_header_cache_salt(&request);
    let (summary, body_cache_salt) =
        super::json_scan::scan_request_json_with_header_and_body_salt(&body, header_salt);
    super::wire::apply_request_json_scan(&mut request, summary, body_cache_salt);
    request.body = body;
    let _ = job.stream.set_nonblocking(false);
    let _ = job.stream.set_read_timeout(Some(CLIENT_READ_TIMEOUT));
    let _ = job.stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
    let connections = Arc::clone(&job.connections);
    finish_accepted_request(
        job.stream,
        request,
        head_at,
        keep_alive,
        extra,
        announced,
        job.guard,
        job.ports,
        job.world,
        job.sink,
        job.heads,
        &connections,
        #[cfg(test)]
        job.initial_cohort,
    );
}

fn recycle_client_head_buf(client: &mut PendingClient, head_buf_pool: &mut Vec<Vec<u8>>) {
    if let ReadPhase::Head { buf, .. } = &mut client.phase {
        recycle_head_buf(head_buf_pool, std::mem::take(buf));
    }
}

fn advance_client(
    client: &mut PendingClient,
    head_scratch: &mut [u8],
    head_buf_pool: &mut Vec<Vec<u8>>,
    now: Instant,
) -> StepOutcome {
    let mut read_this_tick = 0usize;
    loop {
        if read_this_tick >= MAX_ACCEPT_READ_PER_TICK {
            return StepOutcome::Pending;
        }
        let transition = match &mut client.phase {
            ReadPhase::Head { buf, last_progress } => {
                let pre_parsed = if !buf.is_empty() {
                    if let Some(rel) = find_header_end(buf) {
                        match parse_client_head(buf, rel) {
                            Ok(head) => Some(head),
                            Err(err) => {
                                answer_head_failure(
                                    &mut client.job.stream,
                                    &client.job.world,
                                    &err,
                                );
                                return StepOutcome::Failed;
                            }
                        }
                    } else if buf.len() >= MAX_HEADER {
                        let err = anyhow::anyhow!("header block exceeds {MAX_HEADER} B");
                        answer_head_failure(&mut client.job.stream, &client.job.world, &err);
                        return StepOutcome::Failed;
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(head) = pre_parsed {
                    Some(head)
                } else {
                    let cap = head_scratch
                        .len()
                        .min(MAX_ACCEPT_READ_PER_TICK - read_this_tick);
                    match client.job.stream.read(&mut head_scratch[..cap]) {
                        Ok(0) => {
                            if client.job.reused && buf.is_empty() {
                                return StepOutcome::IdleClosed;
                            }
                            let err =
                                anyhow::anyhow!("connection closed before the header block ended");
                            answer_head_failure(&mut client.job.stream, &client.job.world, &err);
                            return StepOutcome::Failed;
                        }
                        Ok(n) => {
                            read_this_tick += n;
                            *last_progress = now;
                            if buf.is_empty() {
                                if let Some(rel) = find_header_end(&head_scratch[..n]) {
                                    match parse_client_head(&head_scratch[..n], rel) {
                                        Ok(head) => Some(head),
                                        Err(err) => {
                                            answer_head_failure(
                                                &mut client.job.stream,
                                                &client.job.world,
                                                &err,
                                            );
                                            return StepOutcome::Failed;
                                        }
                                    }
                                } else if n >= MAX_HEADER {
                                    let err =
                                        anyhow::anyhow!("header block exceeds {MAX_HEADER} B");
                                    answer_head_failure(
                                        &mut client.job.stream,
                                        &client.job.world,
                                        &err,
                                    );
                                    return StepOutcome::Failed;
                                } else {
                                    *buf = take_head_buf(head_buf_pool, n);
                                    buf.extend_from_slice(&head_scratch[..n]);
                                    None
                                }
                            } else {
                                let scan_from = buf.len().saturating_sub(3);
                                buf.extend_from_slice(&head_scratch[..n]);
                                if let Some(rel) = find_header_end(&buf[scan_from..]) {
                                    match parse_client_head(buf, scan_from + rel) {
                                        Ok(head) => Some(head),
                                        Err(err) => {
                                            answer_head_failure(
                                                &mut client.job.stream,
                                                &client.job.world,
                                                &err,
                                            );
                                            return StepOutcome::Failed;
                                        }
                                    }
                                } else if buf.len() >= MAX_HEADER {
                                    let err =
                                        anyhow::anyhow!("header block exceeds {MAX_HEADER} B");
                                    answer_head_failure(
                                        &mut client.job.stream,
                                        &client.job.world,
                                        &err,
                                    );
                                    return StepOutcome::Failed;
                                } else {
                                    None
                                }
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            return StepOutcome::Pending;
                        }
                        Err(e) => {
                            if client.job.reused
                                && buf.is_empty()
                                && matches!(
                                    e.kind(),
                                    io::ErrorKind::ConnectionReset
                                        | io::ErrorKind::BrokenPipe
                                        | io::ErrorKind::UnexpectedEof
                                )
                            {
                                return StepOutcome::IdleClosed;
                            }
                            let err = anyhow::Error::new(e);
                            answer_head_failure(&mut client.job.stream, &client.job.world, &err);
                            return StepOutcome::Failed;
                        }
                    }
                }
            }
            ReadPhase::Body {
                body,
                have,
                length,
                lane_protocol,
                last_progress,
                ..
            } => {
                if *have >= *length {
                    break;
                }
                let target = (*length).min(have.saturating_add(BODY_READ_STEP));
                if body.len() < target {
                    body.resize(target, 0);
                }
                let step_end = target.min(*have + (MAX_ACCEPT_READ_PER_TICK - read_this_tick));
                match client.job.stream.read(&mut body[*have..step_end]) {
                    Ok(0) => {
                        let err = anyhow::anyhow!(
                            "connection closed with {} of {} body bytes",
                            *have,
                            *length
                        );
                        let proto = *lane_protocol;
                        answer_body_failure(&mut client.job.stream, &client.job.world, proto, &err);
                        return StepOutcome::Failed;
                    }
                    Ok(n) => {
                        *have += n;
                        read_this_tick += n;
                        *last_progress = now;
                        if *have >= *length {
                            break;
                        }
                        continue;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        return StepOutcome::Pending;
                    }
                    Err(e) => {
                        let err = anyhow::Error::new(e);
                        let proto = *lane_protocol;
                        answer_body_failure(&mut client.job.stream, &client.job.world, proto, &err);
                        return StepOutcome::Failed;
                    }
                }
            }
        };

        if let Some(head) = transition {
            recycle_client_head_buf(client, head_buf_pool);
            let announced = client
                .job
                .heads
                .as_ref()
                .and_then(|heads| heads.announce_owned(head.request.is_generation()));
            let lane_protocol = crate::protocols::WireProtocol::from_path(&head.request.path);
            if head.length > MAX_BODY {
                let err = anyhow::Error::new(RequestTooLarge {
                    length: head.length,
                });
                answer_body_failure(
                    &mut client.job.stream,
                    &client.job.world,
                    lane_protocol,
                    &err,
                );
                drop(announced);
                return StepOutcome::Failed;
            }
            let have = head.body.len();
            client.phase = ReadPhase::Body {
                request: head.request,
                body: head.body,
                have,
                length: head.length,
                head_at: head.head_at,
                keep_alive: head.keep_alive,
                extra: head.extra,
                announced,
                lane_protocol,
                last_progress: now,
            };
            if have >= head.length {
                break;
            }
        }
    }
    StepOutcome::Ready
}

fn finish_completed_client(
    epfd: RawFd,
    mut client: PendingClient,
    outcome: StepOutcome,
    head_buf_pool: &mut Vec<Vec<u8>>,
    counters: &ReaderCounters,
) {
    if client.registered {
        epoll_del(epfd, client.job.stream.as_raw_fd());
        client.registered = false;
    }
    match outcome {
        StepOutcome::IdleClosed => {
            super::keep_alive::note_keep_alive_connection_closed();
            recycle_client_head_buf(&mut client, head_buf_pool);
            counters.active.fetch_sub(1, Ordering::SeqCst);
        }
        StepOutcome::Failed => {
            recycle_client_head_buf(&mut client, head_buf_pool);
            counters.active.fetch_sub(1, Ordering::SeqCst);
        }
        StepOutcome::Ready => {
            if let ReadPhase::Body {
                request,
                body,
                length,
                head_at,
                keep_alive,
                extra,
                announced,
                ..
            } = client.phase
            {
                finalize_body_and_dispatch(
                    client.job, request, body, length, head_at, keep_alive, extra, announced,
                );
            }
            counters.active.fetch_sub(1, Ordering::SeqCst);
        }
        StepOutcome::Pending => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_client(
    epfd: RawFd,
    mut client: PendingClient,
    clients: &mut ClientSlab<PendingClient>,
    head_scratch: &mut [u8],
    head_buf_pool: &mut Vec<Vec<u8>>,
    now: Instant,
    counters: &ReaderCounters,
) {
    match advance_client(&mut client, head_scratch, head_buf_pool, now) {
        StepOutcome::Pending => {
            let (slot, gen) = clients.insert(client);
            let added = {
                let c = clients
                    .get_mut(slot, gen)
                    .expect("freshly inserted accepted client present");
                let fd = c.job.stream.as_raw_fd();
                c.registered = epoll_add(
                    epfd,
                    fd,
                    encode_client_token(slot, gen),
                    (libc::EPOLLIN | libc::EPOLLRDHUP) as u32,
                );
                c.registered
            };
            if !added {
                if let Some(mut c) = clients.remove(slot, gen) {
                    let err = anyhow::anyhow!("failed to register accepted socket in epoll");
                    match &c.phase {
                        ReadPhase::Head { .. } => {
                            answer_head_failure(&mut c.job.stream, &c.job.world, &err);
                        }
                        ReadPhase::Body { lane_protocol, .. } => {
                            answer_body_failure(
                                &mut c.job.stream,
                                &c.job.world,
                                *lane_protocol,
                                &err,
                            );
                        }
                    }
                    recycle_client_head_buf(&mut c, head_buf_pool);
                    counters.active.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
        outcome => finish_completed_client(epfd, client, outcome, head_buf_pool, counters),
    }
}

fn fail_client_on_stop_or_timeout(
    epfd: RawFd,
    mut client: PendingClient,
    head_buf_pool: &mut Vec<Vec<u8>>,
    counters: &ReaderCounters,
    err: &anyhow::Error,
) {
    if client.registered {
        epoll_del(epfd, client.job.stream.as_raw_fd());
        client.registered = false;
    }
    if client.is_idle_reused() {
        // RFC 9112 §9.8: close idle persistent connections silently on timeout
        // or server stop without writing an unsolicited 400 or 503 frame.
        super::keep_alive::note_keep_alive_connection_closed();
        recycle_client_head_buf(&mut client, head_buf_pool);
        counters.active.fetch_sub(1, Ordering::SeqCst);
        return;
    }
    match client.phase {
        ReadPhase::Head { buf, .. } => {
            recycle_head_buf(head_buf_pool, buf);
            answer_head_failure(&mut client.job.stream, &client.job.world, err);
        }
        ReadPhase::Body {
            lane_protocol,
            announced,
            ..
        } => {
            answer_body_failure(
                &mut client.job.stream,
                &client.job.world,
                lane_protocol,
                err,
            );
            drop(announced);
        }
    }
    counters.active.fetch_sub(1, Ordering::SeqCst);
}

fn run_accept_reader(
    epfd_owned: OwnedFd,
    queue: Arc<Mutex<ReaderQueue>>,
    wake_fd: Arc<OwnedFd>,
    counters: Arc<ReaderCounters>,
) {
    let epfd = epfd_owned.as_raw_fd();
    let _ = epoll_add(epfd, wake_fd.as_raw_fd(), TOKEN_WAKE, libc::EPOLLIN as u32);

    let mut clients: ClientSlab<PendingClient> = ClientSlab::new();
    let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; EPOLL_BATCH];
    let mut head_scratch = vec![0u8; HEAD_SCRATCH_BYTES];
    let mut head_buf_pool: Vec<Vec<u8>> = Vec::new();
    let mut expired: Vec<(u32, u32)> = Vec::new();
    let mut pending_jobs: VecDeque<AcceptHttpJob> = VecDeque::new();
    let mut stopping = false;
    let mut wake_fired = true;
    let mut last_sweep = Instant::now();

    loop {
        if wake_fired {
            wake_fired = false;
            // Drain eventfd BEFORE locking queue and clearing `wake_armed` so
            // any producer locking after us sees `wake_armed == false` and
            // re-arms `wake_fd` strictly after this drain.
            drain_eventfd(&wake_fd);
            {
                let mut q = queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pending_jobs.append(&mut q.incoming);
                if q.stopping {
                    stopping = true;
                }
                q.wake_armed = false;
            }
            if !pending_jobs.is_empty() {
                let now = Instant::now();
                while let Some(mut job) = pending_jobs.pop_front() {
                    let _ = job.stream.set_nodelay(true);
                    let _ = job.stream.set_nonblocking(true);
                    let initial_buf = std::mem::take(&mut job.initial_bytes);
                    let client = PendingClient {
                        job,
                        phase: ReadPhase::Head {
                            buf: initial_buf,
                            last_progress: now,
                        },
                        registered: false,
                    };
                    if stopping {
                        let err = anyhow::anyhow!("world front stopped before request completed");
                        fail_client_on_stop_or_timeout(
                            epfd,
                            client,
                            &mut head_buf_pool,
                            &counters,
                            &err,
                        );
                    } else {
                        admit_client(
                            epfd,
                            client,
                            &mut clients,
                            &mut head_scratch,
                            &mut head_buf_pool,
                            now,
                            &counters,
                        );
                    }
                }
            }
        }

        if stopping {
            let stop_err = anyhow::anyhow!("world front stopped before request completed");
            for client in clients.drain() {
                fail_client_on_stop_or_timeout(
                    epfd,
                    client,
                    &mut head_buf_pool,
                    &counters,
                    &stop_err,
                );
            }
            break;
        }

        let timeout_ms: libc::c_int = if clients.is_empty() {
            -1
        } else {
            SWEEP_SLICE.as_millis().clamp(1, i32::MAX as u128) as libc::c_int
        };
        // SAFETY: `events` holds `EPOLL_BATCH` valid `epoll_event` slots and `epfd` is open.
        let n = unsafe {
            libc::epoll_wait(
                epfd,
                events.as_mut_ptr(),
                EPOLL_BATCH as libc::c_int,
                timeout_ms,
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            serve_err!("[  warn  ] World front accept epoll_wait error: {err}");
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }

        let now = Instant::now();
        for ev in &events[..(n as usize)] {
            if ev.u64 == TOKEN_WAKE {
                wake_fired = true;
                continue;
            }
            let (slot, gen) = decode_client_token(ev.u64);
            let outcome = {
                let Some(client) = clients.get_mut(slot, gen) else {
                    continue;
                };
                advance_client(client, &mut head_scratch, &mut head_buf_pool, now)
            };
            if !matches!(outcome, StepOutcome::Pending) {
                if let Some(client) = clients.remove(slot, gen) {
                    finish_completed_client(epfd, client, outcome, &mut head_buf_pool, &counters);
                }
            }
        }

        if !clients.is_empty()
            && (n == 0 || now.saturating_duration_since(last_sweep) >= SWEEP_SLICE)
        {
            last_sweep = now;
            expired.clear();
            for (slot, gen, c) in clients.iter() {
                if now.saturating_duration_since(c.last_progress()) >= CLIENT_READ_TIMEOUT {
                    expired.push((slot, gen));
                }
            }
            if !expired.is_empty() {
                let err = anyhow::Error::new(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "client read timed out",
                ));
                for &(slot, gen) in &expired {
                    if let Some(client) = clients.remove(slot, gen) {
                        fail_client_on_stop_or_timeout(
                            epfd,
                            client,
                            &mut head_buf_pool,
                            &counters,
                            &err,
                        );
                    }
                }
            }
        }
    }

    epoll_del(epfd, wake_fd.as_raw_fd());
    counters.spawned.store(0, Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn client_slab_rejects_stale_generation_and_never_collides_with_wake_token() {
        let mut slab: ClientSlab<u32> = ClientSlab::new();
        let (slot0, gen0) = slab.insert(10);
        let (slot1, gen1) = slab.insert(20);
        assert_ne!(slot0, slot1);
        assert_eq!(
            decode_client_token(encode_client_token(slot0, gen0)),
            (slot0, gen0)
        );
        assert_ne!(encode_client_token(slot0, gen0), TOKEN_WAKE);
        assert_ne!(encode_client_token(slot0, u32::MAX), TOKEN_WAKE);

        assert_eq!(slab.remove(slot0, gen0), Some(10));
        // Stale token lookup & remove after free must return None.
        assert!(slab.get_mut(slot0, gen0).is_none());
        assert!(slab.remove(slot0, gen0).is_none());

        // Reusing slot0 bumps its generation so the old token still cannot touch the new entry.
        let (reused_slot, gen2) = slab.insert(30);
        assert_eq!(reused_slot, slot0);
        assert_ne!(gen2, gen0);
        assert!(slab.get_mut(slot0, gen0).is_none());
        assert!(slab.remove(slot0, gen0).is_none());
        assert_eq!(slab.get_mut(slot0, gen2), Some(&mut 30));

        // Wrap generation past u32::MAX and ensure gen never becomes 0.
        slab.slots[slot0 as usize].gen = u32::MAX;
        assert_eq!(slab.remove(slot0, u32::MAX), Some(30));
        let (wrapped_slot, wrapped_gen) = slab.insert(40);
        assert_eq!(wrapped_slot, slot0);
        assert_eq!(wrapped_gen, 1);
        assert_eq!(slab.remove(slot1, gen1), Some(20));
        assert_eq!(slab.remove(wrapped_slot, wrapped_gen), Some(40));
        assert!(slab.is_empty());
    }

    #[test]
    fn accept_reader_burst_wake_coalescing_delivers_all_multi_chunk_requests() {
        const PRODUCERS: usize = 4;
        const PER_PRODUCER: usize = 16;
        const TOTAL: usize = PRODUCERS * PER_PRODUCER;

        let world = RankWorld::new(vec![0]).unwrap();
        let reader = Arc::new(AcceptReader::default());
        let (sink_tx, sink_rx) = std::sync::mpsc::sync_channel::<Incoming>(TOTAL + 8);
        let connections = Arc::new(AcceptedConnections::default());
        let listener = Arc::new(TcpListener::bind("127.0.0.1:0").unwrap());
        let addr = listener.local_addr().unwrap();

        let mut handles = Vec::with_capacity(PRODUCERS);
        for p in 0..PRODUCERS {
            let reader = Arc::clone(&reader);
            let world = Arc::clone(&world);
            let sink_tx = sink_tx.clone();
            let connections = Arc::clone(&connections);
            let listener = Arc::clone(&listener);
            handles.push(std::thread::spawn(move || {
                let mut clients = Vec::with_capacity(PER_PRODUCER);
                for i in 0..PER_PRODUCER {
                    let c = TcpStream::connect(addr).unwrap();
                    c.set_nodelay(true).unwrap();
                    let (s, _) = listener.accept().unwrap();
                    assert!(reader
                        .submit(AcceptHttpJob {
                            stream: s,
                            ports: vec![1],
                            world: Arc::clone(&world),
                            sink: IncomingSink::Bounded(sink_tx.clone()),
                            heads: None,
                            guard: None,
                            connections: Arc::clone(&connections),
                            reused: false,
                            initial_bytes: Vec::new(),
                            initial_cohort: None,
                        })
                        .is_ok());
                    clients.push((p * PER_PRODUCER + i, c));
                }
                // Split headers across two writes and body across two writes to exercise
                // both head_buf_pool recycling and in-place Body phase slab updates.
                for (id, c) in &mut clients {
                    let body = format!(
                        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"req-{id}-{}\"}}]}}",
                        "x".repeat(512)
                    );
                    let head1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n";
                    let head2 = format!("Content-Length: {}\r\n\r\n", body.len());
                    c.write_all(head1.as_bytes()).unwrap();
                    c.write_all(head2.as_bytes()).unwrap();
                    let mid = body.len() / 2;
                    c.write_all(&body.as_bytes()[..mid]).unwrap();
                    c.write_all(&body.as_bytes()[mid..]).unwrap();
                }
                clients
            }));
        }

        let mut received = 0usize;
        while received < TOTAL {
            let inc = sink_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("accept reader must not drop wakeups under concurrent submit burst");
            assert!(inc.request.body.len() > 512);
            received += 1;
        }
        for h in handles {
            let _keep_open_until_received = h.join().unwrap();
        }
        reader.stop();
        assert_eq!(reader.counts(), (0, 0));
    }

    #[test]
    fn take_head_buf_reserves_full_min_cap_on_recycled_buffer() {
        let mut pool = Vec::new();
        let mut recycled = Vec::with_capacity(1024);
        recycled.extend_from_slice(b"stale-header-bytes");
        recycle_head_buf(&mut pool, recycled);

        // `min_cap = 1536` satisfies `old_cap < min_cap <= 2 * old_cap`, where
        // `buf.reserve(min_cap - old_cap)` after `buf.clear()` was previously a
        // no-op because `len == 0` and `0 + 512 <= 1024`.
        let grown = take_head_buf(&mut pool, 1536);
        assert!(grown.is_empty());
        assert!(
            grown.capacity() >= 1536,
            "recycled head buffer capacity {} < requested 1536",
            grown.capacity()
        );

        // Smaller request reuses the recycled allocation without shrinking or reallocating.
        let prev_cap = grown.capacity();
        let prev_ptr = grown.as_ptr();
        recycle_head_buf(&mut pool, grown);
        let reused = take_head_buf(&mut pool, 512);
        assert!(reused.is_empty());
        assert_eq!(reused.capacity(), prev_cap);
        assert_eq!(reused.as_ptr(), prev_ptr);

        // Request larger than `2 * old_cap` also meets `min_cap`.
        recycle_head_buf(&mut pool, reused);
        let large = take_head_buf(&mut pool, 8192);
        assert!(large.is_empty());
        assert!(large.capacity() >= 8192);
    }
}
