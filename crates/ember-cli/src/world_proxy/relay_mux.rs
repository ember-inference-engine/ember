//! Bounded O(1)-thread DP-EP relay multiplexer (`#2008`).
//!
//! Replaces one dedicated OS thread per active DP-EP request (`1,024+` unnamed
//! threads at C1024, `2,048+` at C2048) with `W` named shard threads
//! (`world-relay-r0` .. `world-relay-r{W-1}`), one per DP rank.
//!
//! On Linux each shard drives all active rank connections, client sockets, and
//! idle DP-EP barriers through a single `epoll(7)` loop woken by `eventfd(2)`:
//! - Non-blocking loopback `connect` (`SOCK_NONBLOCK`) and bounded-slice
//!   vectored request writes yield every `256 KiB` so large uploads never stall
//!   sibling lanes, and free unjournaled prompt bodies immediately once handed
//!   to the owner rank (retaining authenticated journaled bodies until capture).
//! - SSE and buffered replies forward on a zero-copy fast path via
//!   `send(..., MSG_DONTWAIT | MSG_NOSIGNAL)` without mutating `O_NONBLOCK` on
//!   the client socket; backpressured clients spill only the unwritten tail and
//!   pause upstream reads until `EPOLLOUT` drains it (bounded by
//!   `STREAM_WRITE_TIMEOUT`).
//! - Client disconnects (`EPOLLRDHUP` / `EPOLLHUP` / `EPOLLERR`) immediately
//!   half-close the rank socket (`Shutdown::Write`) while draining rank EOF so
//!   `DpLaneLease`, `DpEpJoinGuard`, and `InflightGuard` stay aligned with the
//!   GPU slot.
//! - Journal capture submission (`client_capture::finish`) is offloaded onto a
//!   single lazily-spawned `world-relay-journal` thread so bounded journal
//!   backpressure never stalls an epoll relay shard, while preserving exact
//!   per-lane drop ordering: `DpLaneLease` releases BEFORE client FIN
//!   (`shutdown_write`), then `incoming` -> `DpEpJoinGuard` -> `InflightGuard`
//!   -> wave completion, and `DpEpRelayMux::finish` drains all captures before
//!   returning.

use std::collections::VecDeque;
use std::io::{self, IoSlice, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::rank_group::{DpLaneLease, RankWorld};

use super::dp_ep::{
    captured_reply_end, format_non_200_barrier_response, BARRIER_POLL_SLICE, RELAY_BUF_BYTES,
};
use super::*;

/// Tracks completion of a closed DP-EP wave across multiplexed shards.
pub(super) struct WaveCompletion {
    remaining: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl WaveCompletion {
    pub(super) fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            remaining: AtomicUsize::new(count),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    pub(super) fn complete_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cv.notify_all();
        }
    }

    pub(super) fn wait(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while self.remaining.load(Ordering::Acquire) > 0 {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Decrements a [`WaveCompletion`] counter on drop so callers never hang even
/// on early error returns.
pub(super) struct WaveCompletionGuard(Arc<WaveCompletion>);

impl Drop for WaveCompletionGuard {
    fn drop(&mut self) {
        self.0.complete_one();
    }
}

/// Releases `join_wave_id` from `pending_joins` when a continuous join relay
/// exits. Idempotent with rank-side ingestion.
pub(super) struct DpEpJoinGuard {
    world: Arc<RankWorld>,
    owner: usize,
    join_wave_id: u64,
}

impl DpEpJoinGuard {
    pub(super) fn new(world: Arc<RankWorld>, owner: usize, join_wave_id: u64) -> Self {
        Self {
            world,
            owner,
            join_wave_id,
        }
    }
}

impl Drop for DpEpJoinGuard {
    fn drop(&mut self) {
        self.world
            .dp_ep_join_consumed(self.owner, self.join_wave_id);
    }
}

/// Releases one active lane from [`InflightBudget`] on drop.
pub(super) struct ArcInflightGuard(Arc<InflightBudget>);

impl ArcInflightGuard {
    pub(super) fn new(budget: Arc<InflightBudget>) -> Self {
        Self(budget)
    }
}

impl Drop for ArcInflightGuard {
    fn drop(&mut self) {
        self.0.release(1);
    }
}

/// One client↔rank DP-EP lane submitted to a rank's relay shard.
///
/// Field declaration order matches the required drop order on error/unwind:
/// `lease` drops before `incoming` (client socket), before `join_guard`, before
/// `inflight_guard`, before `completion`.
pub(super) struct LaneJob {
    pub(super) rank: usize,
    pub(super) owner_port: u16,
    pub(super) wave_id: u64,
    pub(super) lane_idx: usize,
    pub(super) lane_count: usize,
    pub(super) join_epoch: Option<u64>,
    pub(super) lease: Option<DpLaneLease>,
    pub(super) warm_mark: Option<super::dp_ep_queue::WarmSessionMark>,
    pub(super) incoming: Incoming,
    pub(super) join_guard: Option<DpEpJoinGuard>,
    pub(super) inflight_guard: Option<ArcInflightGuard>,
    pub(super) completion: Option<WaveCompletionGuard>,
}

/// One idle-rank DP-EP barrier sentinel submitted to a rank's relay shard.
pub(super) struct BarrierJob {
    pub(super) rank: usize,
    pub(super) port: u16,
    pub(super) wave_id: u64,
    pub(super) continuous: bool,
    pub(super) _completion: Option<WaveCompletionGuard>,
}

pub(super) enum RelayTask {
    Lane(LaneJob),
    Barrier(BarrierJob),
}

#[cfg(target_os = "linux")]
struct ShardQueue {
    tasks: VecDeque<RelayTask>,
    draining: bool,
    wake_armed: bool,
}

/// Maximum queued completed request/response captures buffered ahead of the
/// `world-relay-journal` worker before applying lossless backpressure.
///
/// Absorbs a full 240-cell completion burst off the shared epoll relay shards
/// without stalling sibling lanes while preventing unbounded `RssAnon` growth
/// if disk I/O pauses behind `Journal`'s own bounded `sync_channel`
/// under heavy concurrent completion bursts.
#[cfg(target_os = "linux")]
const JOURNAL_OFFLOAD_CAPACITY: usize = 256;

#[cfg(target_os = "linux")]
struct CaptureOffloadJob {
    capture: super::client_capture::IncomingCapture,
    request: Request,
    captured: (Vec<u8>, bool),
}

#[cfg(target_os = "linux")]
fn finish_capture_offload_job(mut item: CaptureOffloadJob) {
    let end = item.capture.end.unwrap_or("incomplete");
    super::client_capture::finish(
        &item.capture.journal,
        &item.capture.capture_id,
        &mut item.request,
        item.capture.rewritten,
        item.capture.request_id.as_deref(),
        item.capture.lane_id.as_deref(),
        item.capture.stamp.as_deref(),
        item.capture.authenticated,
        end,
        item.capture.complete,
        item.captured,
    );
}

/// Lazily-spawned single O(1) background worker (`world-relay-journal`) with a
/// bounded lossless `sync_channel` that runs `client_capture::finish` /
/// `journal.submit_row` off the shared epoll relay shard threads.
///
/// Absorbs normal bursts without stalling sibling lanes sharing a shard, and
/// applies lossless backpressure (never dropping records) if the bounded queue
/// fills during sustained disk stalls. Joined by [`DpEpRelayMux::shutdown_and_join`]
/// strictly after all relay shard threads have exited.
#[cfg(target_os = "linux")]
struct BoundedOffload<T: Send + 'static> {
    capacity: usize,
    runner: Arc<dyn Fn(T) + Send + Sync>,
    full_events: AtomicU64,
    state: Mutex<Option<BoundedOffloadInner<T>>>,
}

#[cfg(target_os = "linux")]
struct BoundedOffloadInner<T> {
    tx: std::sync::mpsc::SyncSender<T>,
    handle: std::thread::JoinHandle<()>,
}

#[cfg(target_os = "linux")]
type JournalOffload = BoundedOffload<CaptureOffloadJob>;

#[cfg(target_os = "linux")]
impl JournalOffload {
    fn new() -> Arc<Self> {
        Self::with_capacity_and_runner(
            JOURNAL_OFFLOAD_CAPACITY,
            Arc::new(finish_capture_offload_job),
        )
    }
}

#[cfg(target_os = "linux")]
impl<T: Send + 'static> BoundedOffload<T> {
    fn with_capacity_and_runner(
        capacity: usize,
        runner: Arc<dyn Fn(T) + Send + Sync>,
    ) -> Arc<Self> {
        Arc::new(Self {
            capacity: capacity.max(1),
            runner,
            full_events: AtomicU64::new(0),
            state: Mutex::new(None),
        })
    }

    fn submit(&self, job: T) {
        let tx = {
            let mut slot = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                let (tx, rx) = std::sync::mpsc::sync_channel::<T>(self.capacity);
                let worker_runner = Arc::clone(&self.runner);
                match std::thread::Builder::new()
                    .name("world-relay-journal".to_string())
                    .spawn(move || {
                        while let Ok(item) = rx.recv() {
                            worker_runner(item);
                        }
                    }) {
                    Ok(handle) => {
                        *slot = Some(BoundedOffloadInner { tx, handle });
                    }
                    Err(err) => {
                        serve_err!(
                            "[  warn  ] DP-EP relay mux: failed to spawn world-relay-journal: {err}"
                        );
                        drop(slot);
                        (self.runner)(job);
                        return;
                    }
                }
            }
            slot.as_ref().expect("journal offload present").tx.clone()
        };
        match tx.try_send(job) {
            Ok(()) => {}
            Err(std::sync::mpsc::TrySendError::Full(item)) => {
                // Full: apply lossless backpressure rather than unbounded RAM
                // growth or silent sampling (matching `serve::journal`).
                self.full_events.fetch_add(1, Ordering::Relaxed);
                if let Err(std::sync::mpsc::SendError(item)) = tx.send(item) {
                    (self.runner)(item);
                }
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(item)) => {
                (self.runner)(item);
            }
        }
    }

    #[cfg(test)]
    fn full_events(&self) -> u64 {
        self.full_events.load(Ordering::Relaxed)
    }

    fn finish(&self) {
        let inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(inner) = inner {
            drop(inner.tx);
            let _ = inner.handle.join();
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
static TEST_RELAY_SHARDS_SPAWNED: AtomicUsize = AtomicUsize::new(0);
#[cfg(all(test, target_os = "linux"))]
static TEST_RELAY_SHARDS_JOINED: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "linux")]
struct ShardHandle {
    queue: Arc<Mutex<ShardQueue>>,
    wake_fd: Arc<std::os::fd::OwnedFd>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Bounded O(1)-thread multiplexer for DP-EP client↔rank relays and barriers on
/// Linux, with a concurrent per-task thread fallback on non-Linux dev targets.
pub(super) struct DpEpRelayMux {
    #[cfg(target_os = "linux")]
    shards: Vec<ShardHandle>,
    #[cfg(target_os = "linux")]
    journal_offload: Arc<JournalOffload>,
    #[cfg(not(target_os = "linux"))]
    world: Arc<RankWorld>,
    #[cfg(not(target_os = "linux"))]
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl DpEpRelayMux {
    pub(super) fn new(degree: usize, world: Arc<RankWorld>) -> Self {
        #[cfg(target_os = "linux")]
        {
            let count = degree.max(1);
            let journal_offload = JournalOffload::new();
            let mut shards = Vec::with_capacity(count);
            for rank in 0..count {
                shards.push(spawn_shard(
                    rank,
                    Arc::clone(&world),
                    Arc::clone(&journal_offload),
                ));
            }
            Self {
                shards,
                journal_offload,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = degree;
            Self {
                world,
                workers: Mutex::new(Vec::new()),
            }
        }
    }

    pub(super) fn submit_lane(&self, job: LaneJob) {
        #[cfg(target_os = "linux")]
        {
            let shard = job.rank % self.shards.len();
            self.push(shard, RelayTask::Lane(job));
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.spawn_portable_task(RelayTask::Lane(job));
        }
    }

    pub(super) fn submit_barrier(&self, job: BarrierJob) {
        #[cfg(target_os = "linux")]
        {
            let shard = job.rank % self.shards.len();
            self.push(shard, RelayTask::Barrier(job));
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.spawn_portable_task(RelayTask::Barrier(job));
        }
    }

    pub(super) fn attach_completion(completion: &Arc<WaveCompletion>) -> WaveCompletionGuard {
        WaveCompletionGuard(Arc::clone(completion))
    }

    #[cfg(target_os = "linux")]
    fn push(&self, shard_idx: usize, task: RelayTask) {
        let shard = &self.shards[shard_idx];
        let need_wake = {
            let mut q = shard
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.tasks.push_back(task);
            let wake = !q.wake_armed;
            q.wake_armed = true;
            wake
        };
        if need_wake {
            signal_eventfd(&shard.wake_fd);
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn spawn_portable_task(&self, task: RelayTask) {
        let world = Arc::clone(&self.world);
        let name = match &task {
            RelayTask::Lane(job) => format!("world-relay-r{}-w{}", job.rank, job.wave_id),
            RelayTask::Barrier(job) => format!("world-barrier-r{}-w{}", job.rank, job.wave_id),
        };
        let handle = std::thread::Builder::new()
            .name(name)
            .spawn(move || run_portable_task(task, &world))
            .expect("spawn portable world-relay task thread");
        let mut workers = self
            .workers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Reap finished handles so long-lived dev boots stay bounded.
        let mut i = 0;
        while i < workers.len() {
            if workers[i].is_finished() {
                let done = workers.swap_remove(i);
                let _ = done.join();
            } else {
                i += 1;
            }
        }
        workers.push(handle);
    }

    /// Signal all shards to drain in-flight relays and join every shard thread.
    pub(super) fn finish(mut self) {
        self.shutdown_and_join();
    }

    fn shutdown_and_join(&mut self) {
        #[cfg(target_os = "linux")]
        {
            for shard in &self.shards {
                let need_wake = {
                    let mut q = shard
                        .queue
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.draining = true;
                    let wake = !q.wake_armed;
                    q.wake_armed = true;
                    wake
                };
                if need_wake {
                    signal_eventfd(&shard.wake_fd);
                }
            }
            for shard in &mut self.shards {
                if let Some(handle) = shard.thread.take() {
                    let _ = handle.join();
                    #[cfg(test)]
                    TEST_RELAY_SHARDS_JOINED.fetch_add(1, Ordering::SeqCst);
                }
            }
            self.journal_offload.finish();
        }
        #[cfg(not(target_os = "linux"))]
        {
            let handles = {
                let mut workers = self
                    .workers
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                std::mem::take(&mut *workers)
            };
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for DpEpRelayMux {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}

fn lane_delivery_abort_msg(job: &LaneJob, err: &str) -> String {
    if let Some(epoch_wave) = job.join_epoch {
        format!(
            "DP-EP continuous join {} (epoch {epoch_wave}) delivery to rank {} failed: {err}",
            job.wave_id, job.rank
        )
    } else {
        format!(
            "DP-EP wave {} lane {}/{} delivery to rank {} failed: {err}",
            job.wave_id, job.lane_idx, job.lane_count, job.rank
        )
    }
}

fn barrier_abort_msg(rank: usize, wave_id: u64, err: &str) -> String {
    format!("DP-EP idle barrier on rank {rank} wave {wave_id}: {err}")
}

#[cfg(target_os = "linux")]
const HEAD_POOL_MAX: usize = 32;
#[cfg(target_os = "linux")]
const HEAD_POOL_CAP_LIMIT: usize = 4096;

#[cfg(target_os = "linux")]
#[inline]
fn take_head_buf(pool: &mut Vec<Vec<u8>>, default_cap: usize) -> Vec<u8> {
    if let Some(mut buf) = pool.pop() {
        buf.clear();
        buf
    } else {
        Vec::with_capacity(default_cap)
    }
}

#[cfg(target_os = "linux")]
#[inline]
fn recycle_head_buf(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    if buf.capacity() > 0 && buf.capacity() <= HEAD_POOL_CAP_LIMIT && pool.len() < HEAD_POOL_MAX {
        buf.clear();
        pool.push(buf);
    }
}

#[cfg(target_os = "linux")]
fn build_barrier_head_pooled(port: u16, wave_id: u64, pool: &mut Vec<Vec<u8>>) -> Vec<u8> {
    let barrier = Request {
        method: "POST".to_string(),
        path: crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH.to_string(),
        headers: Vec::new(),
        body: Vec::new(),
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let wave = WaveHeaders {
        tag: crate::serve::WaveTag {
            id: wave_id,
            lane: 0,
            lanes: 1,
        },
        join_epoch: None,
        stamp_override: None,
    };
    let mut head = take_head_buf(pool, 256);
    build_request_head_into(&mut head, port, &barrier, Some(wave));
    head
}

#[cfg(target_os = "linux")]
fn build_lane_head_pooled(job: &LaneJob, pool: &mut Vec<Vec<u8>>) -> Vec<u8> {
    let wave = WaveHeaders {
        tag: crate::serve::WaveTag {
            id: job.wave_id,
            lane: job.lane_idx,
            lanes: job.lane_count,
        },
        join_epoch: job.join_epoch,
        stamp_override: None,
    };
    let mut head = take_head_buf(pool, 512);
    build_request_head_into(&mut head, job.owner_port, &job.incoming.request, Some(wave));
    head
}

#[cfg(target_os = "linux")]
fn offload_capture(
    journal_offload: &JournalOffload,
    incoming: &mut Incoming,
    capture: super::client_capture::IncomingCapture,
    captured: (Vec<u8>, bool),
) {
    let request = std::mem::replace(
        &mut incoming.request,
        Request {
            method: String::new(),
            path: String::new(),
            headers: Vec::new(),
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
    );
    journal_offload.submit(CaptureOffloadJob {
        capture,
        request,
        captured,
    });
}

#[cfg(target_os = "linux")]
fn fail_lane_before_relay(
    job: &mut LaneJob,
    world: &RankWorld,
    journal_offload: &JournalOffload,
    code: &str,
    client_msg: &str,
    abort_err: &str,
) {
    write_json_error(&mut job.incoming.stream, 502, code, client_msg);
    if let Some(mut capture) = job.incoming.capture.take() {
        capture.mark("world_abort", false);
        let captured = job.incoming.stream.take_captured();
        offload_capture(journal_offload, &mut job.incoming, capture, captured);
    }
    world.abort(job.rank, lane_delivery_abort_msg(job, abort_err));
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn finalize_relayed_lane(
    mut job: LaneJob,
    world: &RankWorld,
    journal_offload: &JournalOffload,
    client_alive: bool,
    client_write_failed: bool,
    dropped_upstream_bytes: bool,
    read_error: bool,
    reply_complete: bool,
    encoder: Option<super::keep_alive::KeepAliveRelayEncoder>,
) {
    // Release the DP router lease BEFORE sending TCP FIN (`shutdown_write`) or
    // the chunked keep-alive terminator (`0\r\n\r\n`) so an immediate follow-up
    // turn from the client observes the prior turn's slot and active-prefix
    // lease already released. Record clean, framing-complete HTTP 2xx turn
    // completion in the warm-session tracker before completion signaling as
    // well so immediate Turn-2 arrivals are recognized as warm while 4xx/5xx
    // error replies and clean-EOF truncated 2xx replies never mark a session
    // warm.
    drop(job.lease.take());
    if !read_error
        && reply_complete
        && (client_alive || (!client_write_failed && !dropped_upstream_bytes))
    {
        if let Some(mark) = job.warm_mark.take() {
            mark.record();
        }
    }

    let needs_terminator = encoder
        .as_ref()
        .is_some_and(super::keep_alive::KeepAliveRelayEncoder::needs_chunk_terminator);
    let mut can_recycle = client_alive
        && !client_write_failed
        && !dropped_upstream_bytes
        && !read_error
        && !crate::serve::shutdown::requested()
        && world.abort_reason().is_none()
        && encoder
            .as_ref()
            .is_some_and(super::keep_alive::KeepAliveRelayEncoder::can_finish_cleanly)
        && (!needs_terminator || reply_complete);
    if can_recycle
        && needs_terminator
        && job
            .incoming
            .stream
            .write_all_wire_only(b"0\r\n\r\n")
            .is_err()
    {
        can_recycle = false;
    }

    if !can_recycle {
        job.incoming.stream.shutdown_write();
    }
    if let Some(mut capture) = job.incoming.capture.take() {
        let captured = job.incoming.stream.take_captured();
        if !client_alive {
            if !client_write_failed && !dropped_upstream_bytes && !read_error {
                let (end, complete) = captured_reply_end(&job.incoming.request.path, &captured.0);
                if complete {
                    capture.mark(end, true);
                } else {
                    capture.mark("client_gone", false);
                }
            } else {
                capture.client_gone();
            }
        } else if read_error {
            capture.mark("incomplete", false);
        } else {
            let (end, complete) = captured_reply_end(&job.incoming.request.path, &captured.0);
            capture.mark(end, complete);
        }
        offload_capture(journal_offload, &mut job.incoming, capture, captured);
    }
    let keep_alive_wanted = job.incoming.stream.wants_keep_alive();
    let recycled = can_recycle
        .then(|| job.incoming.stream.take_keep_alive_recycle())
        .flatten();
    // Explicit drop order: incoming (_lane) -> join_guard -> inflight_guard -> completion
    // BEFORE re-submitting the persistent client socket to `world-accept-io`.
    drop(job.incoming);
    drop(job.join_guard);
    drop(job.inflight_guard);
    drop(job.completion);
    if let Some((stream, recycler)) = recycled {
        let _ = recycler.recycle(stream);
    } else if keep_alive_wanted {
        super::keep_alive::note_keep_alive_connection_closed();
    }
}

// ===========================================================================
// Linux epoll(7) + eventfd(2) shard implementation
// ===========================================================================

#[cfg(target_os = "linux")]
const TOKEN_WAKE: u64 = u64::MAX;
#[cfg(target_os = "linux")]
const KIND_UPSTREAM: u64 = 0;
#[cfg(target_os = "linux")]
const KIND_CLIENT: u64 = 1;
#[cfg(target_os = "linux")]
const KIND_BARRIER: u64 = 2;
/// 30-bit slot space (`bits 2..32`); `kind` uses `0..=2` so no encoded token
/// can ever collide with [`TOKEN_WAKE`] (`u64::MAX`, whose low 2 bits are `3`).
#[cfg(target_os = "linux")]
const MAX_SLAB_SLOTS: usize = 1 << 30;
#[cfg(target_os = "linux")]
const EPOLL_BATCH: usize = 128;
/// Cap request bytes written to one rank socket per epoll tick so multi-MiB
/// vision/image payloads yield cleanly to sibling lanes on the same shard.
#[cfg(target_os = "linux")]
const MAX_REQUEST_WRITE_PER_TICK: usize = 256 * 1024;

#[cfg(target_os = "linux")]
#[inline]
fn encode_token(slot: u32, gen: u32, kind: u64) -> u64 {
    debug_assert!((slot as usize) < MAX_SLAB_SLOTS);
    debug_assert!(kind <= 2);
    ((gen as u64) << 32) | (((slot as u64) & 0x3fff_ffff) << 2) | (kind & 0b11)
}

#[cfg(target_os = "linux")]
#[inline]
fn decode_token(token: u64) -> (u32, u32, u64) {
    let kind = token & 0b11;
    let slot = ((token >> 2) & 0x3fff_ffff) as u32;
    let gen = (token >> 32) as u32;
    (slot, gen, kind)
}

#[cfg(target_os = "linux")]
struct SlabSlot<T> {
    gen: u32,
    entry: Option<T>,
}

/// O(1) generation-tagged slot table for shard-local lanes and barriers.
///
/// Mutates active entries in place on every epoll event (avoiding per-chunk
/// SipHash lookups and `HashMap::remove`/`insert` copies) while rejecting stale
/// epoll tokens after slot reuse.
#[cfg(target_os = "linux")]
struct RelaySlab<T> {
    slots: Vec<SlabSlot<T>>,
    free: Vec<u32>,
    len: usize,
}

#[cfg(target_os = "linux")]
impl<T> RelaySlab<T> {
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
        let slot = u32::try_from(self.slots.len()).expect("relay slab slot overflow");
        assert!(
            (slot as usize) < MAX_SLAB_SLOTS,
            "relay slab slot index exceeded 30-bit token space"
        );
        self.slots.push(SlabSlot {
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
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct SweepScratch {
    expired_lanes: Vec<(u32, u32)>,
    stalled_clients: Vec<(u32, u32)>,
    expired_barriers: Vec<(u32, u32)>,
}

#[cfg(target_os = "linux")]
fn create_eventfd() -> io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    // SAFETY: `eventfd` takes plain integer flags and returns a new owned fd or -1.
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd >= 0` is a freshly created file descriptor owned by us.
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn create_epoll() -> io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    // SAFETY: `epoll_create1` takes plain integer flags and returns a new owned fd or -1.
    let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd >= 0` is a freshly created file descriptor owned by us.
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn signal_eventfd(fd: &std::os::fd::OwnedFd) {
    use std::os::fd::AsRawFd;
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

#[cfg(target_os = "linux")]
fn drain_eventfd(fd: &std::os::fd::OwnedFd) {
    use std::os::fd::AsRawFd;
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

#[cfg(target_os = "linux")]
fn epoll_sync(
    epfd: std::os::fd::RawFd,
    fd: std::os::fd::RawFd,
    token: u64,
    registered: &mut Option<u32>,
    want: u32,
) {
    if want == 0 {
        if registered.is_some() {
            // SAFETY: deleting an fd registered on `epfd`; kernel ignores event pointer on DEL.
            unsafe {
                libc::epoll_ctl(epfd, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
            }
            *registered = None;
        }
        return;
    }
    if *registered == Some(want) {
        return;
    }
    let op = if registered.is_some() {
        libc::EPOLL_CTL_MOD
    } else {
        libc::EPOLL_CTL_ADD
    };
    let mut ev = libc::epoll_event {
        events: want,
        u64: token,
    };
    // SAFETY: `ev` is an initialized `epoll_event` and `epfd`/`fd` are live open descriptors.
    let rc = unsafe { libc::epoll_ctl(epfd, op, fd, &mut ev) };
    if rc == 0 {
        *registered = Some(want);
    } else if op == libc::EPOLL_CTL_MOD {
        // SAFETY: `ev` is an initialized `epoll_event` and `epfd`/`fd` are live open
        // descriptors; retrying with `EPOLL_CTL_ADD` handles the case where the fd
        // was implicitly removed from the epoll interest list.
        let rc2 = unsafe { libc::epoll_ctl(epfd, libc::EPOLL_CTL_ADD, fd, &mut ev) };
        if rc2 == 0 {
            *registered = Some(want);
        }
    }
}

#[cfg(target_os = "linux")]
fn connect_rank_nonblocking(port: u16) -> Result<(TcpStream, bool), String> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    // SAFETY: creating a new IPv4 non-blocking TCP socket.
    let raw = unsafe {
        libc::socket(
            libc::AF_INET,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    if raw < 0 {
        return Err(format!(
            "connect to rank port {port}: {}",
            io::Error::last_os_error()
        ));
    }
    // SAFETY: `raw >= 0` is a freshly created socket fd owned by `owned`.
    let owned = unsafe { OwnedFd::from_raw_fd(raw) };
    let one: libc::c_int = 1;
    // SAFETY: valid socket fd and initialized `c_int` option value.
    unsafe {
        libc::setsockopt(
            owned.as_raw_fd(),
            libc::IPPROTO_TCP,
            libc::TCP_NODELAY,
            (&one as *const libc::c_int).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    // SAFETY: `libc::sockaddr_in` is a plain C POD struct where all-zero bytes
    // is a valid initial representation before setting family, port, and addr.
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    addr.sin_family = libc::AF_INET as libc::sa_family_t;
    addr.sin_port = port.to_be();
    addr.sin_addr = libc::in_addr {
        s_addr: u32::from_be_bytes([127, 0, 0, 1]).to_be(),
    };
    // SAFETY: `addr` is an initialized `sockaddr_in` matching `sizeof(sockaddr_in)`.
    let rc = unsafe {
        libc::connect(
            owned.as_raw_fd(),
            (&addr as *const libc::sockaddr_in).cast::<libc::sockaddr>(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    if rc == 0 {
        return Ok((TcpStream::from(owned), true));
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EINPROGRESS) {
        return Ok((TcpStream::from(owned), false));
    }
    Err(format!("connect to rank port {port}: {err}"))
}

#[cfg(target_os = "linux")]
fn take_socket_error(stream: &TcpStream) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let mut err: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: valid socket fd and properly sized `c_int` out-buffer.
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_ERROR,
            (&mut err as *mut libc::c_int).cast::<libc::c_void>(),
            &mut len,
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    if err != 0 {
        return Err(io::Error::from_raw_os_error(err));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
enum LanePhase {
    Connecting {
        started: Instant,
    },
    WritingRequest {
        head: Vec<u8>,
        written: usize,
        last_progress: Instant,
    },
    Relaying {
        client_alive: bool,
        client_write_failed: bool,
        dropped_upstream_bytes: bool,
        read_error: bool,
        watch_client: bool,
        reply_tracker: Option<super::dp_ep_queue::ReplyCompletenessTracker>,
        encoder: Option<super::keep_alive::KeepAliveRelayEncoder>,
        pending_client: Vec<u8>,
        pending_offset: usize,
        client_stalled_since: Option<Instant>,
        last_progress: Instant,
    },
}

#[cfg(target_os = "linux")]
struct ActiveLane {
    slot: u32,
    gen: u32,
    upstream: TcpStream,
    upstream_reg: Option<u32>,
    client_reg: Option<u32>,
    phase: LanePhase,
    job: LaneJob,
}

#[cfg(target_os = "linux")]
enum BarrierPhase {
    Connecting {
        started: Instant,
    },
    Writing {
        head: Vec<u8>,
        written: usize,
        last_progress: Instant,
    },
    Reading {
        raw: Vec<u8>,
        started: Instant,
    },
}

#[cfg(target_os = "linux")]
struct ActiveBarrier {
    slot: u32,
    gen: u32,
    upstream: TcpStream,
    upstream_reg: Option<u32>,
    phase: BarrierPhase,
    job: BarrierJob,
}

#[cfg(target_os = "linux")]
fn spawn_shard(
    rank: usize,
    world: Arc<RankWorld>,
    journal_offload: Arc<JournalOffload>,
) -> ShardHandle {
    let queue = Arc::new(Mutex::new(ShardQueue {
        tasks: VecDeque::new(),
        draining: false,
        wake_armed: false,
    }));
    let wake_fd = Arc::new(create_eventfd().expect("create relay mux eventfd"));
    let q_clone = Arc::clone(&queue);
    let wake_clone = Arc::clone(&wake_fd);
    #[cfg(test)]
    TEST_RELAY_SHARDS_SPAWNED.fetch_add(1, Ordering::SeqCst);
    let thread = std::thread::Builder::new()
        .name(format!("world-relay-r{rank}"))
        .spawn(move || run_epoll_shard(rank, world, journal_offload, q_clone, wake_clone))
        .expect("spawn world-relay shard thread");
    ShardHandle {
        queue,
        wake_fd,
        thread: Some(thread),
    }
}

#[cfg(target_os = "linux")]
fn run_epoll_shard(
    _rank: usize,
    world: Arc<RankWorld>,
    journal_offload: Arc<JournalOffload>,
    queue: Arc<Mutex<ShardQueue>>,
    wake_fd: Arc<std::os::fd::OwnedFd>,
) {
    use std::os::fd::AsRawFd;

    let epfd_owned = create_epoll().expect("create relay mux epoll");
    let epfd = epfd_owned.as_raw_fd();
    let mut wake_reg = None;
    epoll_sync(
        epfd,
        wake_fd.as_raw_fd(),
        TOKEN_WAKE,
        &mut wake_reg,
        libc::EPOLLIN as u32,
    );

    let mut lanes: RelaySlab<ActiveLane> = RelaySlab::new();
    let mut barriers: RelaySlab<ActiveBarrier> = RelaySlab::new();
    let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; EPOLL_BATCH];
    let mut scratch = vec![0u8; RELAY_BUF_BYTES];
    let mut wire_buf: Vec<u8> = Vec::with_capacity(RELAY_BUF_BYTES + 64);
    let mut head_pool: Vec<Vec<u8>> = Vec::new();
    let mut sweep = SweepScratch::default();
    let mut pending_tasks: VecDeque<RelayTask> = VecDeque::new();
    let mut draining = false;
    let mut wake_fired = true;
    let mut last_sweep = Instant::now();

    loop {
        if wake_fired {
            wake_fired = false;
            // 1. Drain eventfd BEFORE locking queue and clearing `wake_armed` so any
            //    producer locking after us observes `wake_armed == false` and re-arms
            //    `wake_fd` strictly after this drain.
            drain_eventfd(&wake_fd);
            {
                let mut q = queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pending_tasks.append(&mut q.tasks);
                if q.draining {
                    draining = true;
                }
                q.wake_armed = false;
            }
            if !pending_tasks.is_empty() {
                let now = Instant::now();
                while let Some(task) = pending_tasks.pop_front() {
                    match task {
                        RelayTask::Lane(job) => {
                            admit_lane(
                                epfd,
                                now,
                                job,
                                &world,
                                &journal_offload,
                                &mut lanes,
                                &mut scratch,
                                &mut wire_buf,
                                &mut head_pool,
                            );
                        }
                        RelayTask::Barrier(job) => {
                            admit_barrier(
                                epfd,
                                now,
                                job,
                                &world,
                                &mut barriers,
                                &mut scratch,
                                &mut head_pool,
                            );
                        }
                    }
                }
            }
        }

        if draining && lanes.is_empty() && barriers.is_empty() {
            break;
        }

        let timeout_ms: libc::c_int = if lanes.is_empty() && barriers.is_empty() {
            -1
        } else {
            BARRIER_POLL_SLICE.as_millis().clamp(1, i32::MAX as u128) as libc::c_int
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
            serve_err!("[  warn  ] DP-EP relay mux epoll_wait error: {err}");
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }

        let now = Instant::now();
        for ev in &events[..(n as usize)] {
            if ev.u64 == TOKEN_WAKE {
                wake_fired = true;
                continue;
            }
            let (slot, gen, kind) = decode_token(ev.u64);
            match kind {
                KIND_UPSTREAM => {
                    drive_lane_upstream(
                        epfd,
                        slot,
                        gen,
                        ev.events,
                        now,
                        &world,
                        &journal_offload,
                        &mut lanes,
                        &mut scratch,
                        &mut wire_buf,
                        &mut head_pool,
                    );
                }
                KIND_CLIENT => {
                    drive_lane_client(
                        epfd,
                        slot,
                        gen,
                        ev.events,
                        now,
                        &world,
                        &journal_offload,
                        &mut lanes,
                        &mut scratch,
                        &mut wire_buf,
                    );
                }
                KIND_BARRIER => {
                    drive_barrier(
                        epfd,
                        slot,
                        gen,
                        ev.events,
                        now,
                        &world,
                        &mut barriers,
                        &mut scratch,
                        &mut head_pool,
                    );
                }
                _ => {}
            }
        }

        if (!lanes.is_empty() || !barriers.is_empty())
            && (n == 0 || now.saturating_duration_since(last_sweep) >= BARRIER_POLL_SLICE)
        {
            last_sweep = now;
            sweep_timeouts(
                epfd,
                now,
                &world,
                &journal_offload,
                &mut lanes,
                &mut barriers,
                &mut head_pool,
                &mut sweep,
            );
        }
    }

    epoll_sync(epfd, wake_fd.as_raw_fd(), TOKEN_WAKE, &mut wake_reg, 0);
}

#[cfg(target_os = "linux")]
fn sync_lane_interest(epfd: std::os::fd::RawFd, lane: &mut ActiveLane) {
    use std::os::fd::AsRawFd;
    let up_fd = lane.upstream.as_raw_fd();
    let up_tok = encode_token(lane.slot, lane.gen, KIND_UPSTREAM);
    let client_fd = lane.job.incoming.stream.raw_tcp_fd();
    let cl_tok = encode_token(lane.slot, lane.gen, KIND_CLIENT);

    let (want_up, want_cl): (u32, u32) = match &lane.phase {
        LanePhase::Connecting { .. } | LanePhase::WritingRequest { .. } => {
            (libc::EPOLLOUT as u32, 0)
        }
        LanePhase::Relaying {
            client_alive,
            watch_client,
            pending_client,
            pending_offset,
            ..
        } => {
            let has_pending = *pending_offset < pending_client.len();
            let up = if has_pending {
                0
            } else {
                (libc::EPOLLIN | libc::EPOLLRDHUP) as u32
            };
            let cl = if *client_alive && client_fd.is_some() {
                let mut mask = if *watch_client {
                    libc::EPOLLRDHUP as u32
                } else {
                    0
                };
                if has_pending {
                    mask |= libc::EPOLLOUT as u32;
                }
                mask
            } else {
                0
            };
            (up, cl)
        }
    };
    epoll_sync(epfd, up_fd, up_tok, &mut lane.upstream_reg, want_up);
    if let Some(cfd) = client_fd {
        epoll_sync(epfd, cfd, cl_tok, &mut lane.client_reg, want_cl);
    }
}

#[cfg(target_os = "linux")]
fn unregister_lane(epfd: std::os::fd::RawFd, lane: &mut ActiveLane) {
    use std::os::fd::AsRawFd;
    epoll_sync(
        epfd,
        lane.upstream.as_raw_fd(),
        encode_token(lane.slot, lane.gen, KIND_UPSTREAM),
        &mut lane.upstream_reg,
        0,
    );
    if let Some(cfd) = lane.job.incoming.stream.raw_tcp_fd() {
        epoll_sync(
            epfd,
            cfd,
            encode_token(lane.slot, lane.gen, KIND_CLIENT),
            &mut lane.client_reg,
            0,
        );
    }
}

#[cfg(target_os = "linux")]
fn recycle_lane_head(phase: &mut LanePhase, head_pool: &mut Vec<Vec<u8>>) {
    if let LanePhase::WritingRequest { head, .. } = phase {
        recycle_head_buf(head_pool, std::mem::take(head));
    }
}

#[cfg(target_os = "linux")]
fn recycle_barrier_head(phase: &mut BarrierPhase, head_pool: &mut Vec<Vec<u8>>) {
    if let BarrierPhase::Writing { head, .. } = phase {
        recycle_head_buf(head_pool, std::mem::take(head));
    }
}

#[cfg(target_os = "linux")]
fn signal_lane_client_gone(lane: &mut ActiveLane) {
    if let LanePhase::Relaying {
        client_alive,
        pending_client,
        pending_offset,
        client_stalled_since,
        ..
    } = &mut lane.phase
    {
        if *client_alive {
            *client_alive = false;
            pending_client.clear();
            *pending_offset = 0;
            *client_stalled_since = None;
            let _ = lane.upstream.shutdown(Shutdown::Write);
        }
    }
}

#[cfg(target_os = "linux")]
fn enter_relaying(lane: &mut ActiveLane, now: Instant, head_pool: &mut Vec<Vec<u8>>) {
    recycle_lane_head(&mut lane.phase, head_pool);
    // Only drop the prompt JSON early when no authenticated journal capture
    // still needs `request.body` at finish (when `rewritten.is_some()`,
    // `client_capture::finish` emits `rewritten.bytes` instead).
    let body_needed_for_capture = lane
        .job
        .incoming
        .capture
        .as_ref()
        .is_some_and(|cap| cap.authenticated && cap.rewritten.is_none());
    if !body_needed_for_capture {
        lane.job.incoming.request.body = Vec::new();
    }
    lane.job
        .incoming
        .stream
        .set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
    let mut client_alive = true;
    if lane.job.incoming.stream.peer_closed() {
        client_alive = false;
        let _ = lane.upstream.shutdown(Shutdown::Write);
    }
    let encoder = lane.job.incoming.stream.wants_keep_alive().then(|| {
        super::keep_alive::KeepAliveRelayEncoder::new(lane.job.incoming.request.method == "HEAD")
    });
    let track_reply = lane.job.warm_mark.is_some() || encoder.is_some();
    lane.phase = LanePhase::Relaying {
        client_alive,
        client_write_failed: false,
        dropped_upstream_bytes: false,
        read_error: false,
        watch_client: true,
        reply_tracker: track_reply.then(|| {
            super::dp_ep_queue::ReplyCompletenessTracker::new(&lane.job.incoming.request.path)
        }),
        encoder,
        pending_client: Vec::new(),
        pending_offset: 0,
        client_stalled_since: None,
        last_progress: now,
    };
}

/// Try to advance non-blocking request write up to [`MAX_REQUEST_WRITE_PER_TICK`].
/// Returns `Ok(true)` if finished, `Ok(false)` if `WouldBlock` or tick budget
/// exhausted (leaving `EPOLLOUT` armed so sibling lanes share the shard), or
/// `Err(msg)` on fatal write error.
#[cfg(target_os = "linux")]
fn try_write_lane_request(lane: &mut ActiveLane, now: Instant) -> Result<bool, String> {
    let LanePhase::WritingRequest {
        head,
        written,
        last_progress,
    } = &mut lane.phase
    else {
        return Ok(false);
    };
    let body = lane.job.incoming.request.body.as_slice();
    let head_len = head.len();
    let total = head_len + body.len();
    let mut wrote_this_tick = 0usize;
    while *written < total {
        if wrote_this_tick >= MAX_REQUEST_WRITE_PER_TICK {
            return Ok(false);
        }
        let budget = MAX_REQUEST_WRITE_PER_TICK - wrote_this_tick;
        let res = if *written < head_len {
            let a = &head[*written..];
            let a_slice = &a[..a.len().min(budget)];
            let rem_budget = budget.saturating_sub(a_slice.len());
            if body.is_empty() || rem_budget == 0 {
                lane.upstream.write(a_slice)
            } else {
                let b_slice = &body[..body.len().min(rem_budget)];
                lane.upstream
                    .write_vectored(&[IoSlice::new(a_slice), IoSlice::new(b_slice)])
            }
        } else {
            let b = &body[*written - head_len..];
            let b_slice = &b[..b.len().min(budget)];
            lane.upstream.write(b_slice)
        };
        match res {
            Ok(0) => {
                return Err(format!(
                    "write to rank port {} failed: write zero",
                    lane.job.owner_port
                ));
            }
            Ok(n) => {
                *written += n;
                wrote_this_tick += n;
                *last_progress = now;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
            Err(e) => {
                return Err(format!(
                    "write to rank port {} failed: {e}",
                    lane.job.owner_port
                ));
            }
        }
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn admit_lane(
    epfd: std::os::fd::RawFd,
    now: Instant,
    mut job: LaneJob,
    world: &RankWorld,
    journal_offload: &JournalOffload,
    lanes: &mut RelaySlab<ActiveLane>,
    scratch: &mut [u8],
    wire_buf: &mut Vec<u8>,
    head_pool: &mut Vec<Vec<u8>>,
) {
    let (upstream, connected) = match connect_rank_nonblocking(job.owner_port) {
        Ok(pair) => pair,
        Err(err) => {
            let client_msg = format!(
                "assigned DP rank port {} unreachable: {err}",
                job.owner_port
            );
            let abort_err = format!("rank port {} unreachable: {err}", job.owner_port);
            fail_lane_before_relay(
                &mut job,
                world,
                journal_offload,
                "dp_ep_rank_unreachable",
                &client_msg,
                &abort_err,
            );
            return;
        }
    };
    let phase = if connected {
        LanePhase::WritingRequest {
            head: build_lane_head_pooled(&job, head_pool),
            written: 0,
            last_progress: now,
        }
    } else {
        LanePhase::Connecting { started: now }
    };
    let mut lane = ActiveLane {
        slot: 0,
        gen: 0,
        upstream,
        upstream_reg: None,
        client_reg: None,
        phase,
        job,
    };
    if connected {
        match try_write_lane_request(&mut lane, now) {
            Ok(true) => {
                enter_relaying(&mut lane, now, head_pool);
                if pump_upstream_reads(&mut lane, scratch, wire_buf, now) {
                    finish_active_lane(epfd, lane, world, journal_offload);
                    return;
                }
            }
            Ok(false) => {}
            Err(err) => {
                recycle_lane_head(&mut lane.phase, head_pool);
                let client_msg = format!(
                    "write to assigned DP rank port {} failed: {err}",
                    lane.job.owner_port
                );
                fail_lane_before_relay(
                    &mut lane.job,
                    world,
                    journal_offload,
                    "dp_ep_rank_write_failed",
                    &client_msg,
                    &err,
                );
                return;
            }
        }
    }
    let (slot, gen) = lanes.insert(lane);
    let lane = lanes
        .get_mut(slot, gen)
        .expect("freshly inserted relay lane present");
    lane.slot = slot;
    lane.gen = gen;
    sync_lane_interest(epfd, lane);
}

#[cfg(target_os = "linux")]
fn finish_active_lane(
    epfd: std::os::fd::RawFd,
    mut lane: ActiveLane,
    world: &RankWorld,
    journal_offload: &JournalOffload,
) {
    unregister_lane(epfd, &mut lane);
    let (
        client_alive,
        client_write_failed,
        dropped_upstream_bytes,
        read_error,
        reply_complete,
        encoder,
    ) = match lane.phase {
        LanePhase::Relaying {
            client_alive,
            client_write_failed,
            dropped_upstream_bytes,
            read_error,
            reply_tracker,
            encoder,
            ..
        } => (
            client_alive,
            client_write_failed,
            dropped_upstream_bytes,
            read_error,
            reply_tracker
                .as_ref()
                .is_some_and(super::dp_ep_queue::ReplyCompletenessTracker::is_complete),
            encoder,
        ),
        _ => (true, false, false, true, false, None),
    };
    drop(lane.upstream);
    finalize_relayed_lane(
        lane.job,
        world,
        journal_offload,
        client_alive,
        client_write_failed,
        dropped_upstream_bytes,
        read_error,
        reply_complete,
        encoder,
    );
}

/// Drain up to 8 chunks from `upstream`, forwarding immediately to `client`.
/// Returns `true` when the lane is finished and ready to be removed.
#[cfg(target_os = "linux")]
fn pump_upstream_reads(
    lane: &mut ActiveLane,
    scratch: &mut [u8],
    wire_buf: &mut Vec<u8>,
    now: Instant,
) -> bool {
    for _ in 0..8 {
        let LanePhase::Relaying {
            pending_client,
            pending_offset,
            ..
        } = &lane.phase
        else {
            return false;
        };
        if *pending_offset < pending_client.len() {
            return false;
        }
        match lane.upstream.read(scratch) {
            Ok(0) => return true,
            Ok(n) => {
                let mut went_dead = false;
                let mut stalled = false;
                if let LanePhase::Relaying {
                    client_alive,
                    client_write_failed,
                    dropped_upstream_bytes,
                    reply_tracker,
                    encoder,
                    pending_client,
                    pending_offset,
                    client_stalled_since,
                    last_progress,
                    ..
                } = &mut lane.phase
                {
                    *last_progress = now;
                    if let Some(tracker) = reply_tracker.as_mut() {
                        tracker.feed(&scratch[..n]);
                    }
                    if *client_alive {
                        let (wire_slice, wire_only) = if let Some(enc) = encoder.as_mut() {
                            lane.job.incoming.stream.record_capture(&scratch[..n]);
                            match enc.encode(&scratch[..n], wire_buf) {
                                super::keep_alive::EncodedWire::NeedMore => (&[][..], true),
                                super::keep_alive::EncodedWire::Direct(slice) => (slice, true),
                                super::keep_alive::EncodedWire::Buffered => {
                                    (wire_buf.as_slice(), true)
                                }
                            }
                        } else {
                            (&scratch[..n], false)
                        };
                        let mut off = 0usize;
                        while off < wire_slice.len() {
                            let res = if wire_only {
                                lane.job
                                    .incoming
                                    .stream
                                    .write_nonblocking_wire_only(&wire_slice[off..])
                            } else {
                                lane.job
                                    .incoming
                                    .stream
                                    .write_nonblocking(&wire_slice[off..])
                            };
                            match res {
                                Ok(0) => {
                                    *client_write_failed = true;
                                    lane.job.incoming.stream.mark_capture_failed();
                                    went_dead = true;
                                    break;
                                }
                                Ok(k) => {
                                    off += k;
                                }
                                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                                    pending_client.clear();
                                    pending_client.extend_from_slice(&wire_slice[off..]);
                                    *pending_offset = 0;
                                    *client_stalled_since = Some(now);
                                    stalled = true;
                                    break;
                                }
                                Err(_) => {
                                    *client_write_failed = true;
                                    went_dead = true;
                                    break;
                                }
                            }
                        }
                    } else if n > 0 {
                        *dropped_upstream_bytes = true;
                    }
                }
                if went_dead {
                    signal_lane_client_gone(lane);
                }
                if stalled {
                    return false;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return false,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                if let LanePhase::Relaying {
                    client_alive,
                    read_error,
                    ..
                } = &mut lane.phase
                {
                    *read_error = true;
                    if *client_alive {
                        serve_err!(
                            "[  warn  ] DP-EP relay read error from rank port {}: {e}",
                            lane.job.owner_port
                        );
                    }
                }
                return true;
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn drive_lane_upstream(
    epfd: std::os::fd::RawFd,
    slot: u32,
    gen: u32,
    ev_mask: u32,
    now: Instant,
    world: &RankWorld,
    journal_offload: &JournalOffload,
    lanes: &mut RelaySlab<ActiveLane>,
    scratch: &mut [u8],
    wire_buf: &mut Vec<u8>,
    head_pool: &mut Vec<Vec<u8>>,
) {
    enum Action {
        Keep,
        Finish,
        FailBeforeRelay {
            code: &'static str,
            client_msg: String,
            abort_err: String,
        },
    }

    let action = {
        let Some(lane) = lanes.get_mut(slot, gen) else {
            return;
        };
        match &lane.phase {
            LanePhase::Connecting { .. } => {
                if let Err(err) = take_socket_error(&lane.upstream) {
                    Action::FailBeforeRelay {
                        code: "dp_ep_rank_unreachable",
                        client_msg: format!(
                            "assigned DP rank port {} unreachable: connect to rank port {}: {err}",
                            lane.job.owner_port, lane.job.owner_port
                        ),
                        abort_err: format!(
                            "rank port {} unreachable: connect to rank port {}: {err}",
                            lane.job.owner_port, lane.job.owner_port
                        ),
                    }
                } else {
                    lane.phase = LanePhase::WritingRequest {
                        head: build_lane_head_pooled(&lane.job, head_pool),
                        written: 0,
                        last_progress: now,
                    };
                    match try_write_lane_request(lane, now) {
                        Ok(true) => {
                            enter_relaying(lane, now, head_pool);
                            if pump_upstream_reads(lane, scratch, wire_buf, now) {
                                Action::Finish
                            } else {
                                sync_lane_interest(epfd, lane);
                                Action::Keep
                            }
                        }
                        Ok(false) => {
                            sync_lane_interest(epfd, lane);
                            Action::Keep
                        }
                        Err(err) => Action::FailBeforeRelay {
                            code: "dp_ep_rank_write_failed",
                            client_msg: format!(
                                "write to assigned DP rank port {} failed: {err}",
                                lane.job.owner_port
                            ),
                            abort_err: err,
                        },
                    }
                }
            }
            LanePhase::WritingRequest { .. } => match try_write_lane_request(lane, now) {
                Ok(true) => {
                    enter_relaying(lane, now, head_pool);
                    if pump_upstream_reads(lane, scratch, wire_buf, now) {
                        Action::Finish
                    } else {
                        sync_lane_interest(epfd, lane);
                        Action::Keep
                    }
                }
                Ok(false) => {
                    sync_lane_interest(epfd, lane);
                    Action::Keep
                }
                Err(err) => Action::FailBeforeRelay {
                    code: "dp_ep_rank_write_failed",
                    client_msg: format!(
                        "write to assigned DP rank port {} failed: {err}",
                        lane.job.owner_port
                    ),
                    abort_err: err,
                },
            },
            LanePhase::Relaying { .. } => {
                let _ = ev_mask;
                if pump_upstream_reads(lane, scratch, wire_buf, now) {
                    Action::Finish
                } else {
                    sync_lane_interest(epfd, lane);
                    Action::Keep
                }
            }
        }
    };

    match action {
        Action::Keep => {}
        Action::Finish => {
            if let Some(lane) = lanes.remove(slot, gen) {
                finish_active_lane(epfd, lane, world, journal_offload);
            }
        }
        Action::FailBeforeRelay {
            code,
            client_msg,
            abort_err,
        } => {
            if let Some(mut lane) = lanes.remove(slot, gen) {
                unregister_lane(epfd, &mut lane);
                recycle_lane_head(&mut lane.phase, head_pool);
                fail_lane_before_relay(
                    &mut lane.job,
                    world,
                    journal_offload,
                    code,
                    &client_msg,
                    &abort_err,
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn drive_lane_client(
    epfd: std::os::fd::RawFd,
    slot: u32,
    gen: u32,
    ev_mask: u32,
    now: Instant,
    world: &RankWorld,
    journal_offload: &JournalOffload,
    lanes: &mut RelaySlab<ActiveLane>,
    scratch: &mut [u8],
    wire_buf: &mut Vec<u8>,
) {
    const GONE_MASK: u32 = (libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32;

    let finished = {
        let Some(lane) = lanes.get_mut(slot, gen) else {
            return;
        };
        let mut drained_pending = false;
        let mut went_dead = false;
        if let LanePhase::Relaying {
            client_alive,
            client_write_failed,
            watch_client,
            encoder,
            pending_client,
            pending_offset,
            client_stalled_since,
            ..
        } = &mut lane.phase
        {
            let wire_only = encoder.is_some();
            if *client_alive
                && (ev_mask & libc::EPOLLOUT as u32) != 0
                && *pending_offset < pending_client.len()
            {
                while *pending_offset < pending_client.len() {
                    let res = if wire_only {
                        lane.job
                            .incoming
                            .stream
                            .write_nonblocking_wire_only(&pending_client[*pending_offset..])
                    } else {
                        lane.job
                            .incoming
                            .stream
                            .write_nonblocking(&pending_client[*pending_offset..])
                    };
                    match res {
                        Ok(0) => {
                            *client_write_failed = true;
                            lane.job.incoming.stream.mark_capture_failed();
                            went_dead = true;
                            break;
                        }
                        Ok(k) => {
                            *pending_offset += k;
                            *client_stalled_since = Some(now);
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                        Err(_) => {
                            *client_write_failed = true;
                            went_dead = true;
                            break;
                        }
                    }
                }
                if !went_dead && *pending_offset >= pending_client.len() {
                    pending_client.clear();
                    *pending_offset = 0;
                    *client_stalled_since = None;
                    drained_pending = true;
                }
            }
            if !went_dead && *client_alive && (ev_mask & GONE_MASK) != 0 {
                if *pending_offset < pending_client.len() {
                    *client_write_failed = true;
                    lane.job.incoming.stream.mark_capture_failed();
                }
                went_dead = true;
            }
            let _ = watch_client;
        }
        if went_dead {
            signal_lane_client_gone(lane);
        }
        if (drained_pending || went_dead) && pump_upstream_reads(lane, scratch, wire_buf, now) {
            true
        } else {
            sync_lane_interest(epfd, lane);
            false
        }
    };
    if finished {
        if let Some(lane) = lanes.remove(slot, gen) {
            finish_active_lane(epfd, lane, world, journal_offload);
        }
    }
}

#[cfg(target_os = "linux")]
fn sync_barrier_interest(epfd: std::os::fd::RawFd, barrier: &mut ActiveBarrier) {
    use std::os::fd::AsRawFd;
    let fd = barrier.upstream.as_raw_fd();
    let tok = encode_token(barrier.slot, barrier.gen, KIND_BARRIER);
    let want = match &barrier.phase {
        BarrierPhase::Connecting { .. } | BarrierPhase::Writing { .. } => libc::EPOLLOUT as u32,
        BarrierPhase::Reading { .. } => (libc::EPOLLIN | libc::EPOLLRDHUP) as u32,
    };
    epoll_sync(epfd, fd, tok, &mut barrier.upstream_reg, want);
}

#[cfg(target_os = "linux")]
fn unregister_barrier(epfd: std::os::fd::RawFd, barrier: &mut ActiveBarrier) {
    use std::os::fd::AsRawFd;
    epoll_sync(
        epfd,
        barrier.upstream.as_raw_fd(),
        encode_token(barrier.slot, barrier.gen, KIND_BARRIER),
        &mut barrier.upstream_reg,
        0,
    );
}

#[cfg(target_os = "linux")]
fn try_write_barrier(barrier: &mut ActiveBarrier, now: Instant) -> Result<bool, String> {
    let BarrierPhase::Writing {
        head,
        written,
        last_progress,
    } = &mut barrier.phase
    else {
        return Ok(false);
    };
    while *written < head.len() {
        match barrier.upstream.write(&head[*written..]) {
            Ok(0) => return Err("writing barrier request: write zero".to_string()),
            Ok(n) => {
                *written += n;
                *last_progress = now;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
            Err(e) => return Err(format!("writing barrier request: {e}")),
        }
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn pump_barrier_reads(
    barrier: &mut ActiveBarrier,
    scratch: &mut [u8],
) -> Option<Result<(), String>> {
    let BarrierPhase::Reading { raw, .. } = &mut barrier.phase else {
        return None;
    };
    loop {
        let cap = scratch.len().min(512);
        match barrier.upstream.read(&mut scratch[..cap]) {
            Ok(0) => {
                let head = String::from_utf8_lossy(&raw[..raw.len().min(64)]);
                if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
                    return Some(Err(format_non_200_barrier_response(raw)));
                }
                return Some(Ok(()));
            }
            Ok(n) => {
                if raw.len() < 4096 {
                    raw.extend_from_slice(&scratch[..n]);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return None,
            Err(e) => return Some(Err(format!("reading barrier response: {e}"))),
        }
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn admit_barrier(
    epfd: std::os::fd::RawFd,
    now: Instant,
    job: BarrierJob,
    world: &RankWorld,
    barriers: &mut RelaySlab<ActiveBarrier>,
    scratch: &mut [u8],
    head_pool: &mut Vec<Vec<u8>>,
) {
    let (upstream, connected) = match connect_rank_nonblocking(job.port) {
        Ok(pair) => pair,
        Err(err) => {
            world.abort(job.rank, barrier_abort_msg(job.rank, job.wave_id, &err));
            return;
        }
    };
    let phase = if connected {
        BarrierPhase::Writing {
            head: build_barrier_head_pooled(job.port, job.wave_id, head_pool),
            written: 0,
            last_progress: now,
        }
    } else {
        BarrierPhase::Connecting { started: now }
    };
    let mut barrier = ActiveBarrier {
        slot: 0,
        gen: 0,
        upstream,
        upstream_reg: None,
        phase,
        job,
    };
    if connected {
        match try_write_barrier(&mut barrier, now) {
            Ok(true) => {
                recycle_barrier_head(&mut barrier.phase, head_pool);
                barrier.phase = BarrierPhase::Reading {
                    raw: Vec::new(),
                    started: now,
                };
                if let Some(res) = pump_barrier_reads(&mut barrier, scratch) {
                    if let Err(err) = res {
                        world.abort(
                            barrier.job.rank,
                            barrier_abort_msg(barrier.job.rank, barrier.job.wave_id, &err),
                        );
                    }
                    return;
                }
            }
            Ok(false) => {}
            Err(err) => {
                recycle_barrier_head(&mut barrier.phase, head_pool);
                world.abort(
                    barrier.job.rank,
                    barrier_abort_msg(barrier.job.rank, barrier.job.wave_id, &err),
                );
                return;
            }
        }
    }
    let (slot, gen) = barriers.insert(barrier);
    let barrier = barriers
        .get_mut(slot, gen)
        .expect("freshly inserted relay barrier present");
    barrier.slot = slot;
    barrier.gen = gen;
    sync_barrier_interest(epfd, barrier);
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn drive_barrier(
    epfd: std::os::fd::RawFd,
    slot: u32,
    gen: u32,
    _ev_mask: u32,
    now: Instant,
    world: &RankWorld,
    barriers: &mut RelaySlab<ActiveBarrier>,
    scratch: &mut [u8],
    head_pool: &mut Vec<Vec<u8>>,
) {
    let done: Option<Result<(), String>> = {
        let Some(barrier) = barriers.get_mut(slot, gen) else {
            return;
        };
        match &barrier.phase {
            BarrierPhase::Connecting { .. } => {
                if let Err(err) = take_socket_error(&barrier.upstream) {
                    Some(Err(format!(
                        "connect to rank port {}: {err}",
                        barrier.job.port
                    )))
                } else {
                    barrier.phase = BarrierPhase::Writing {
                        head: build_barrier_head_pooled(
                            barrier.job.port,
                            barrier.job.wave_id,
                            head_pool,
                        ),
                        written: 0,
                        last_progress: now,
                    };
                    match try_write_barrier(barrier, now) {
                        Ok(true) => {
                            recycle_barrier_head(&mut barrier.phase, head_pool);
                            barrier.phase = BarrierPhase::Reading {
                                raw: Vec::new(),
                                started: now,
                            };
                            match pump_barrier_reads(barrier, scratch) {
                                Some(res) => Some(res),
                                None => {
                                    sync_barrier_interest(epfd, barrier);
                                    None
                                }
                            }
                        }
                        Ok(false) => {
                            sync_barrier_interest(epfd, barrier);
                            None
                        }
                        Err(err) => Some(Err(err)),
                    }
                }
            }
            BarrierPhase::Writing { .. } => match try_write_barrier(barrier, now) {
                Ok(true) => {
                    recycle_barrier_head(&mut barrier.phase, head_pool);
                    barrier.phase = BarrierPhase::Reading {
                        raw: Vec::new(),
                        started: now,
                    };
                    match pump_barrier_reads(barrier, scratch) {
                        Some(res) => Some(res),
                        None => {
                            sync_barrier_interest(epfd, barrier);
                            None
                        }
                    }
                }
                Ok(false) => {
                    sync_barrier_interest(epfd, barrier);
                    None
                }
                Err(err) => Some(Err(err)),
            },
            BarrierPhase::Reading { .. } => match pump_barrier_reads(barrier, scratch) {
                Some(res) => Some(res),
                None => {
                    sync_barrier_interest(epfd, barrier);
                    None
                }
            },
        }
    };

    if let Some(res) = done {
        if let Some(mut barrier) = barriers.remove(slot, gen) {
            unregister_barrier(epfd, &mut barrier);
            recycle_barrier_head(&mut barrier.phase, head_pool);
            if let Err(err) = res {
                world.abort(
                    barrier.job.rank,
                    barrier_abort_msg(barrier.job.rank, barrier.job.wave_id, &err),
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn sweep_timeouts(
    epfd: std::os::fd::RawFd,
    now: Instant,
    world: &RankWorld,
    journal_offload: &JournalOffload,
    lanes: &mut RelaySlab<ActiveLane>,
    barriers: &mut RelaySlab<ActiveBarrier>,
    head_pool: &mut Vec<Vec<u8>>,
    sweep: &mut SweepScratch,
) {
    let stopping = crate::serve::shutdown::requested() || world.abort_reason().is_some();

    sweep.expired_lanes.clear();
    sweep.stalled_clients.clear();
    for (slot, gen, lane) in lanes.iter() {
        match &lane.phase {
            LanePhase::Connecting { started } => {
                if now.saturating_duration_since(*started) >= LANE_CONNECT_TIMEOUT {
                    sweep.expired_lanes.push((slot, gen));
                }
            }
            LanePhase::WritingRequest { last_progress, .. } => {
                if now.saturating_duration_since(*last_progress) >= LANE_WRITE_TIMEOUT {
                    sweep.expired_lanes.push((slot, gen));
                }
            }
            LanePhase::Relaying {
                client_alive,
                client_stalled_since,
                last_progress,
                ..
            } => {
                if now.saturating_duration_since(*last_progress) >= REQUEST_TIMEOUT
                    || (!*client_alive && stopping)
                {
                    sweep.expired_lanes.push((slot, gen));
                } else if *client_alive
                    && client_stalled_since
                        .is_some_and(|t| now.saturating_duration_since(t) >= STREAM_WRITE_TIMEOUT)
                {
                    sweep.stalled_clients.push((slot, gen));
                }
            }
        }
    }

    for &(slot, gen) in &sweep.stalled_clients {
        if let Some(lane) = lanes.get_mut(slot, gen) {
            if let LanePhase::Relaying {
                client_write_failed,
                ..
            } = &mut lane.phase
            {
                *client_write_failed = true;
            }
            lane.job.incoming.stream.mark_capture_failed();
            signal_lane_client_gone(lane);
            sync_lane_interest(epfd, lane);
        }
    }

    for &(slot, gen) in &sweep.expired_lanes {
        let Some(mut lane) = lanes.remove(slot, gen) else {
            continue;
        };
        match &mut lane.phase {
            LanePhase::Connecting { .. } => {
                unregister_lane(epfd, &mut lane);
                let client_msg = format!(
                    "assigned DP rank port {} unreachable: connect timed out",
                    lane.job.owner_port
                );
                let abort_err = format!("rank port {} unreachable: timed out", lane.job.owner_port);
                fail_lane_before_relay(
                    &mut lane.job,
                    world,
                    journal_offload,
                    "dp_ep_rank_unreachable",
                    &client_msg,
                    &abort_err,
                );
            }
            LanePhase::WritingRequest { .. } => {
                unregister_lane(epfd, &mut lane);
                recycle_lane_head(&mut lane.phase, head_pool);
                let client_msg = format!(
                    "write to assigned DP rank port {} failed: timed out",
                    lane.job.owner_port
                );
                let abort_err = format!(
                    "write to rank port {} failed: timed out",
                    lane.job.owner_port
                );
                fail_lane_before_relay(
                    &mut lane.job,
                    world,
                    journal_offload,
                    "dp_ep_rank_write_failed",
                    &client_msg,
                    &abort_err,
                );
            }
            LanePhase::Relaying {
                client_alive,
                read_error,
                last_progress,
                ..
            } => {
                if now.saturating_duration_since(*last_progress) >= REQUEST_TIMEOUT {
                    *read_error = true;
                    if *client_alive {
                        serve_err!(
                            "[  warn  ] DP-EP relay read error from rank port {}: timed out",
                            lane.job.owner_port
                        );
                    }
                }
                finish_active_lane(epfd, lane, world, journal_offload);
            }
        }
    }

    sweep.expired_barriers.clear();
    for (slot, gen, barrier) in barriers.iter() {
        match &barrier.phase {
            BarrierPhase::Connecting { started } => {
                if now.saturating_duration_since(*started) >= LANE_CONNECT_TIMEOUT {
                    sweep.expired_barriers.push((slot, gen));
                }
            }
            BarrierPhase::Writing { last_progress, .. } => {
                if now.saturating_duration_since(*last_progress) >= LANE_WRITE_TIMEOUT {
                    sweep.expired_barriers.push((slot, gen));
                }
            }
            BarrierPhase::Reading { started, .. } => {
                if stopping
                    || (!barrier.job.continuous
                        && now.saturating_duration_since(*started) >= REQUEST_TIMEOUT)
                {
                    sweep.expired_barriers.push((slot, gen));
                }
            }
        }
    }
    for &(slot, gen) in &sweep.expired_barriers {
        let Some(mut barrier) = barriers.remove(slot, gen) else {
            continue;
        };
        unregister_barrier(epfd, &mut barrier);
        recycle_barrier_head(&mut barrier.phase, head_pool);
        match &barrier.phase {
            BarrierPhase::Connecting { .. } => {
                let err = format!("connect to rank port {}: timed out", barrier.job.port);
                world.abort(
                    barrier.job.rank,
                    barrier_abort_msg(barrier.job.rank, barrier.job.wave_id, &err),
                );
            }
            BarrierPhase::Writing { .. } => {
                let err = "writing barrier request: timed out";
                world.abort(
                    barrier.job.rank,
                    barrier_abort_msg(barrier.job.rank, barrier.job.wave_id, err),
                );
            }
            BarrierPhase::Reading { .. } => {
                if !stopping {
                    let err = "reading barrier response: timed out";
                    world.abort(
                        barrier.job.rank,
                        barrier_abort_msg(barrier.job.rank, barrier.job.wave_id, err),
                    );
                }
            }
        }
    }
}

// ===========================================================================
// Non-Linux portable concurrent fallback
// ===========================================================================

#[cfg(not(target_os = "linux"))]
fn run_portable_task(task: RelayTask, world: &RankWorld) {
    match task {
        RelayTask::Lane(mut job) => {
            if let Err(err) = super::dp_ep::relay_tagged_rank_blocking(&mut job, world) {
                world.abort(job.rank, lane_delivery_abort_msg(&job, &err));
            }
        }
        RelayTask::Barrier(job) => {
            if let Err(err) =
                super::dp_ep::send_dp_ep_barrier(job.port, job.wave_id, world, job.continuous)
            {
                world.abort(job.rank, barrier_abort_msg(job.rank, job.wave_id, &err));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn dp4_contract() -> ember_core::ParallelismContract {
        ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
    }

    #[cfg(target_os = "linux")]
    fn live_thread_names_with_prefix(prefix: &str) -> Vec<String> {
        let mut names = Vec::new();
        for entry in std::fs::read_dir("/proc/self/task").expect("read /proc/self/task") {
            let Ok(entry) = entry else {
                continue;
            };
            if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) {
                let name = comm.trim();
                if name.starts_with(prefix) {
                    names.push(name.to_string());
                }
            }
        }
        names
    }

    /// 256 simultaneously active DP4-EP4 streaming lanes (64/rank) multiplexed
    /// across 4 named `world-relay-r*` shard threads instead of 256 OS threads.
    #[test]
    fn relay_mux_handles_256_concurrent_streaming_lanes_with_o1_threads() {
        use std::sync::Condvar;

        const DEGREE: usize = 4;
        const PER_RANK: usize = 64;
        const TOTAL: usize = DEGREE * PER_RANK;

        // Panic-safe synchronization: unlike `std::sync::Barrier`, these guards
        // wake waiting peers immediately on unwind so a test failure can never
        // leave 256 upstream sockets open and deadlock `DpEpRelayMux::drop`
        // for `REQUEST_TIMEOUT` (3,600 s).
        struct AcceptGate {
            state: Mutex<(usize, bool)>,
            cv: Condvar,
        }
        struct AcceptAbortGuard(Arc<AcceptGate>, bool);
        impl Drop for AcceptAbortGuard {
            fn drop(&mut self) {
                if !self.1 {
                    let mut g = self
                        .0
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.1 = true;
                    self.0.cv.notify_all();
                }
            }
        }
        struct ReleaseGate {
            released: Mutex<bool>,
            cv: Condvar,
        }
        struct ReleaseGuard(Arc<ReleaseGate>);
        impl ReleaseGuard {
            fn release(&self) {
                let mut g = self
                    .0
                    .released
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *g = true;
                self.0.cv.notify_all();
            }
        }
        impl Drop for ReleaseGuard {
            fn drop(&mut self) {
                self.release();
            }
        }

        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(PER_RANK, 16_384);
        let inflight = Arc::new(InflightBudget::new());

        let mut rank_listeners = Vec::with_capacity(DEGREE);
        let mut ports = Vec::with_capacity(DEGREE);
        for _ in 0..DEGREE {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(l.local_addr().unwrap().port());
            rank_listeners.push(l);
        }

        // Single mock-rank thread per rank accepts all 64 lanes, holds them
        // open simultaneously until every lane across the fleet is active,
        // then streams multi-chunk SSE replies and closes.
        let accept_gate = Arc::new(AcceptGate {
            state: Mutex::new((0, false)),
            cv: Condvar::new(),
        });
        let release_gate = Arc::new(ReleaseGate {
            released: Mutex::new(false),
            cv: Condvar::new(),
        });
        let mut rank_threads = Vec::with_capacity(DEGREE);
        for (rank, listener) in rank_listeners.into_iter().enumerate() {
            let accepted = Arc::clone(&accept_gate);
            let release = Arc::clone(&release_gate);
            rank_threads.push(std::thread::spawn(move || {
                let mut abort_guard = AcceptAbortGuard(Arc::clone(&accepted), false);
                let mut socks = Vec::with_capacity(PER_RANK);
                for _ in 0..PER_RANK {
                    let (mut sock, _) = listener.accept().unwrap();
                    sock.set_read_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    let req = read_request(&mut sock).unwrap();
                    assert!(req.stream, "rank {rank} lane must preserve stream=true");
                    socks.push((sock, req.body));
                }
                {
                    let mut g = accepted.state.lock().unwrap();
                    g.0 += 1;
                    abort_guard.1 = true;
                    accepted.cv.notify_all();
                }
                {
                    let mut g = release.released.lock().unwrap();
                    while !*g {
                        g = release.cv.wait(g).unwrap();
                    }
                }
                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                for (idx, (sock, _)) in socks.iter_mut().enumerate() {
                    let _ = sock.write_all(header.as_bytes());
                    let chunk = format!("data: {{\"rank\":{rank},\"idx\":{idx}}}\n\n");
                    let _ = sock.write_all(chunk.as_bytes());
                }
                for (sock, _) in socks.iter_mut() {
                    let _ = sock.write_all(b"data: [DONE]\n\n");
                    let _ = sock.flush();
                }
                drop(socks);
            }));
        }

        // Declare `mux` BEFORE `release_guard` so on any unwind `release_guard`
        // drops FIRST (waking all 4 rank threads to close their sockets) before
        // `DpEpRelayMux::drop` joins the shard threads.
        let mux = DpEpRelayMux::new(DEGREE, Arc::clone(&world));
        let release_guard = ReleaseGuard(Arc::clone(&release_gate));

        // Build 256 concurrent Incoming lanes backed by in-memory TestSinks
        // (zero client-thread noise in the thread measurement).
        let mut sinks = Vec::with_capacity(TOTAL);
        let mut wave = Vec::with_capacity(TOTAL);
        for i in 0..TOTAL {
            let sink = TestSink::default();
            sinks.push(sink.clone());
            let body = format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"session-{i}\"}}],\"stream\":true}}"
            );
            wave.push(Incoming {
                stream: ClientStream::Sink(sink),
                request: Request {
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    headers: vec![("X-Session-Id".into(), format!("sess-{i}"))],
                    body: body.into_bytes(),
                    stream: true,
                    body_affinity_hash: None,
                    body_content_prefixes: None,
                },
                head_at: Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
            });
        }

        let submitted =
            super::dp_ep::spawn_dp_ep_continuous_batch(&mux, wave, &ports, &world, &inflight);
        assert_eq!(submitted, TOTAL);

        // Wait until all 256 lanes are simultaneously connected & in flight.
        {
            let deadline = Instant::now() + Duration::from_secs(20);
            let mut g = accept_gate.state.lock().unwrap();
            while g.0 < DEGREE && !g.1 {
                let rem = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !rem.is_zero(),
                    "timed out waiting for mock ranks to accept {TOTAL} lanes (accepted={}/{DEGREE})",
                    g.0
                );
                let (next, _) = accept_gate.cv.wait_timeout(g, rem).unwrap();
                g = next;
            }
            assert!(
                !g.1,
                "a mock rank thread panicked before accepting all lanes"
            );
        }
        assert_eq!(inflight.load(), TOTAL);
        assert_eq!(
            world.dp_ep_router_snapshot().unwrap().active_lanes,
            vec![PER_RANK; DEGREE]
        );

        #[cfg(target_os = "linux")]
        {
            assert_eq!(
                mux.shards.len(),
                DEGREE,
                "mux must own exactly {DEGREE} shard threads"
            );
            let mut shard_ids = std::collections::HashSet::with_capacity(DEGREE);
            for (r, shard) in mux.shards.iter().enumerate() {
                let handle = shard
                    .thread
                    .as_ref()
                    .unwrap_or_else(|| panic!("shard {r} handle missing"));
                assert!(!handle.is_finished(), "shard {r} thread exited early");
                assert!(
                    shard_ids.insert(handle.thread().id()),
                    "shard {r} reused a duplicate ThreadId"
                );
            }
            // Race-free O(1) OS thread bound under arbitrary `cargo test --workspace`
            // parallelism: any legitimate `DpEpRelayMux` shard visible in `/proc/self/task`
            // during `[j0, s1]` was spawned before `s1` and joined after `j0`, so
            // `relay_names.len() <= s1 - j0` holds exactly with zero fudge margin regardless
            // of how many sibling tests run concurrently.
            let joined_before = TEST_RELAY_SHARDS_JOINED.load(Ordering::SeqCst);
            let relay_names = live_thread_names_with_prefix("world-relay-");
            let spawned_after = TEST_RELAY_SHARDS_SPAWNED.load(Ordering::SeqCst);
            let exact_shard_ceiling = spawned_after.saturating_sub(joined_before);
            for r in 0..DEGREE {
                let expected = format!("world-relay-r{r}");
                assert!(
                    relay_names.iter().any(|n| n == &expected),
                    "expected named shard thread {expected} in {relay_names:?}"
                );
            }
            assert!(
                !relay_names.iter().any(|n| n.contains("-w")),
                "expected no per-lane world-relay-r*-w* threads while {TOTAL} lanes active: {relay_names:?}"
            );
            assert!(
                relay_names.len() <= exact_shard_ceiling,
                "observed more world-relay-* OS threads ({}) than live mux shards ({exact_shard_ceiling}) \
                 while {TOTAL} lanes active; names={relay_names:?}",
                relay_names.len()
            );
        }

        release_guard.release();
        drop(release_guard);
        for t in rank_threads {
            t.join().unwrap();
        }
        mux.finish();

        assert_eq!(inflight.load(), 0);
        assert_eq!(
            world.dp_ep_router_snapshot().unwrap().active_lanes,
            vec![0; DEGREE]
        );
        assert!(world.abort_reason().is_none());
        for (i, sink) in sinks.iter().enumerate() {
            let text = String::from_utf8(sink.bytes()).unwrap();
            assert!(
                text.starts_with("HTTP/1.1 200 OK\r\n") && text.ends_with("data: [DONE]\n\n"),
                "lane {i} incomplete reply: {text:?}"
            );
        }
    }

    /// A backpressured/stalled client on shard 0 (`EPOLLOUT` pending buffer)
    /// must not delay or block sibling SSE lanes sharing the same mux shard.
    #[test]
    fn relay_mux_backpressured_client_does_not_stall_sibling_lanes() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(8, 16_384);
        let _ = world.dp_ep_start_or_join_batch(&[0], || 200);
        let inflight = Arc::new(InflightBudget::new());

        let rank_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ports = [rank_listener.local_addr().unwrap().port(); 4];
        let mux = DpEpRelayMux::new(4, Arc::clone(&world));

        // Lane A: real TCP client that intentionally stops reading until Lane B finishes.
        let pub_a = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client_a = TcpStream::connect(pub_a.local_addr().unwrap()).unwrap();
        client_a
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let (server_a, _) = pub_a.accept().unwrap();

        let incoming_a = Incoming {
            stream: ClientStream::tcp(server_a, false),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![("X-Session-Id".into(), "slow-a".into())],
                body: br#"{"messages":[{"role":"user","content":"slow"}],"stream":true}"#.to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };
        assert_eq!(
            super::dp_ep::spawn_dp_ep_continuous_batch(
                &mux,
                vec![incoming_a],
                &ports,
                &world,
                &inflight
            ),
            1
        );
        let (mut rank_a, _) = rank_listener.accept().unwrap();
        let _ = read_request(&mut rank_a).unwrap();

        // Blast a 4 MiB payload from rank_a in a helper thread so server_a's
        // kernel send buffer fills and puts Lane A into `pending_client` + `EPOLLOUT`.
        let payload_len = 4 * 1024 * 1024;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {payload_len}\r\nConnection: close\r\n\r\n"
        );
        let expected_a_len = header.len() + payload_len;
        let writer_a = std::thread::spawn(move || {
            rank_a.write_all(header.as_bytes()).unwrap();
            let block = vec![b'x'; 65_536];
            for _ in 0..(payload_len / block.len()) {
                rank_a.write_all(&block).unwrap();
            }
            rank_a.flush().unwrap();
        });
        std::thread::sleep(Duration::from_millis(30));

        // Lane B on the same rank/shard must stream and finish immediately
        // while Lane A is still backpressured with unread megabytes.
        let pub_b = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client_b = TcpStream::connect(pub_b.local_addr().unwrap()).unwrap();
        client_b
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (server_b, _) = pub_b.accept().unwrap();
        let incoming_b = Incoming {
            stream: ClientStream::tcp(server_b, false),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![("X-Session-Id".into(), "fast-b".into())],
                body: br#"{"messages":[{"role":"user","content":"fast"}],"stream":true}"#.to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };
        let b_start = Instant::now();
        assert_eq!(
            super::dp_ep::spawn_dp_ep_continuous_batch(
                &mux,
                vec![incoming_b],
                &ports,
                &world,
                &inflight
            ),
            1
        );
        let (mut rank_b, _) = rank_listener.accept().unwrap();
        let _ = read_request(&mut rank_b).unwrap();
        let reply_b = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: fast\n\ndata: [DONE]\n\n";
        rank_b.write_all(reply_b.as_bytes()).unwrap();
        drop(rank_b);

        let mut got_b = String::new();
        client_b.read_to_string(&mut got_b).unwrap();
        assert_eq!(got_b, reply_b);
        assert!(
            b_start.elapsed() < Duration::from_secs(2),
            "sibling lane B stalled behind backpressured lane A: {:?}",
            b_start.elapsed()
        );

        // Now drain Lane A and confirm all 4 MiB arrived byte-for-byte intact.
        let mut got_a = Vec::with_capacity(expected_a_len);
        client_a.read_to_end(&mut got_a).unwrap();
        writer_a.join().unwrap();
        assert_eq!(got_a.len(), expected_a_len);
        assert!(got_a.ends_with(&[b'x'; 64]));

        mux.finish();
        assert_eq!(inflight.load(), 0);
        assert!(world.abort_reason().is_none());
    }

    /// Closed-wave DP-EP dispatch with idle barriers runs over O(1) mux shards
    /// and delivers both active replies and idle rank barriers cleanly.
    #[test]
    fn relay_mux_closed_wave_with_idle_barriers_completes_on_o1_shards() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(8, 16_384);

        let mut listeners = Vec::new();
        let mut ports = Vec::new();
        for _ in 0..4 {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(l.local_addr().unwrap().port());
            listeners.push(l);
        }

        let barrier_hits = Arc::new(AtomicUsize::new(0));
        let lane_hits = Arc::new(AtomicUsize::new(0));
        let mut servers = Vec::new();
        for listener in listeners {
            let b_hits = Arc::clone(&barrier_hits);
            let l_hits = Arc::clone(&lane_hits);
            servers.push(std::thread::spawn(move || {
                let (mut sock, _) = listener.accept().unwrap();
                sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let req = read_request(&mut sock).unwrap();
                if req.path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                    b_hits.fetch_add(1, Ordering::Relaxed);
                    sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                        .unwrap();
                } else {
                    l_hits.fetch_add(1, Ordering::Relaxed);
                    sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n\"ok\"")
                        .unwrap();
                }
            }));
        }

        let mux = DpEpRelayMux::new(4, Arc::clone(&world));
        let sink0 = TestSink::default();
        let sink1 = TestSink::default();
        let wave = vec![
            Incoming {
                stream: ClientStream::Sink(sink0.clone()),
                request: Request {
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    headers: vec![("X-Session-Id".into(), "w0".into())],
                    body: br#"{"messages":[{"role":"user","content":"a"}]}"#.to_vec(),
                    stream: false,
                    body_affinity_hash: None,
                    body_content_prefixes: None,
                },
                head_at: Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
            },
            Incoming {
                stream: ClientStream::Sink(sink1.clone()),
                request: Request {
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    headers: vec![("X-Session-Id".into(), "w1".into())],
                    body: br#"{"messages":[{"role":"user","content":"b"}]}"#.to_vec(),
                    stream: false,
                    body_affinity_hash: None,
                    body_content_prefixes: None,
                },
                head_at: Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
            },
        ];
        super::dp_ep::dispatch_dp_ep_wave_with_mux(&mux, wave, &ports, &world);
        mux.finish();
        for s in servers {
            s.join().unwrap();
        }
        assert_eq!(lane_hits.load(Ordering::Relaxed), 2);
        assert_eq!(barrier_hits.load(Ordering::Relaxed), 2);
        assert_eq!(
            sink0.bytes(),
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n\"ok\""
        );
        assert_eq!(
            sink1.bytes(),
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n\"ok\""
        );
        assert!(world.abort_reason().is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn relay_slab_rejects_stale_generation_and_preserves_token_encoding() {
        let mut slab: RelaySlab<u32> = RelaySlab::new();
        let (slot0, gen0) = slab.insert(100);
        let (slot1, gen1) = slab.insert(200);
        assert_ne!(slot0, slot1);

        for kind in [KIND_UPSTREAM, KIND_CLIENT, KIND_BARRIER] {
            let tok = encode_token(slot0, gen0, kind);
            assert_ne!(tok, TOKEN_WAKE);
            assert_eq!(decode_token(tok), (slot0, gen0, kind));
            let max_tok = encode_token((MAX_SLAB_SLOTS - 1) as u32, u32::MAX, kind);
            assert_ne!(max_tok, TOKEN_WAKE);
            assert_eq!(
                decode_token(max_tok),
                ((MAX_SLAB_SLOTS - 1) as u32, u32::MAX, kind)
            );
        }

        assert_eq!(slab.remove(slot0, gen0), Some(100));
        assert!(slab.get_mut(slot0, gen0).is_none());
        assert!(slab.remove(slot0, gen0).is_none());

        // Reusing slot0 advances its generation so stale tokens from prior lifetime fail.
        let (reused, gen2) = slab.insert(300);
        assert_eq!(reused, slot0);
        assert_ne!(gen2, gen0);
        assert!(slab.get_mut(slot0, gen0).is_none());
        assert!(slab.remove(slot0, gen0).is_none());
        assert_eq!(slab.get_mut(slot0, gen2), Some(&mut 300));

        // Wrap generation across u32::MAX without ever yielding generation 0.
        slab.slots[slot0 as usize].gen = u32::MAX;
        assert_eq!(slab.remove(slot0, u32::MAX), Some(300));
        let (wrapped, wrapped_gen) = slab.insert(400);
        assert_eq!(wrapped, slot0);
        assert_eq!(wrapped_gen, 1);
        assert_eq!(slab.remove(slot1, gen1), Some(200));
        assert_eq!(slab.remove(wrapped, wrapped_gen), Some(400));
        assert!(slab.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn relay_mux_concurrent_burst_wake_coalescing_never_loses_tasks() {
        const PRODUCERS: usize = 4;
        const PER_PRODUCER: usize = 24;
        const TOTAL: usize = PRODUCERS * PER_PRODUCER;

        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(TOTAL, 16_384);

        let rank_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let rank_port = rank_listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for _ in 0..TOTAL {
                let (mut sock, _) = rank_listener.accept().unwrap();
                sock.set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                let req = read_request(&mut sock).unwrap();
                if req.path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                    sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                        .unwrap();
                } else {
                    sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n\"ok\"")
                        .unwrap();
                }
            }
        });

        // Share a single shard across 4 concurrent producer threads to hammer
        // `wake_armed` coalescing under simultaneous Lane + Barrier bursts.
        let mux = Arc::new(DpEpRelayMux::new(1, Arc::clone(&world)));
        let completion = WaveCompletion::new(TOTAL);
        let mut producers = Vec::with_capacity(PRODUCERS);
        let mut sinks = Vec::new();
        for p in 0..PRODUCERS {
            let mut local_sinks = Vec::new();
            let mut local_tasks = Vec::with_capacity(PER_PRODUCER);
            for i in 0..PER_PRODUCER {
                let wave_id = (p * PER_PRODUCER + i + 1) as u64;
                if i % 3 == 0 {
                    local_tasks.push(RelayTask::Barrier(BarrierJob {
                        rank: 0,
                        port: rank_port,
                        wave_id,
                        continuous: false,
                        _completion: Some(DpEpRelayMux::attach_completion(&completion)),
                    }));
                } else {
                    let sink = TestSink::default();
                    local_sinks.push(sink.clone());
                    local_tasks.push(RelayTask::Lane(LaneJob {
                        rank: 0,
                        owner_port: rank_port,
                        wave_id,
                        lane_idx: i,
                        lane_count: PER_PRODUCER,
                        join_epoch: None,
                        lease: None,
                        warm_mark: None,
                        incoming: Incoming {
                            stream: ClientStream::Sink(sink),
                            request: Request {
                                method: "POST".into(),
                                path: "/v1/chat/completions".into(),
                                headers: vec![("X-Session-Id".into(), format!("burst-{wave_id}"))],
                                body: br#"{"messages":[{"role":"user","content":"ping"}]}"#
                                    .to_vec(),
                                stream: false,
                                body_affinity_hash: None,
                                body_content_prefixes: None,
                            },
                            head_at: Instant::now(),
                            _lane: crate::serve::drain::Lane::untracked(),
                            capture: None,
                        },
                        join_guard: None,
                        inflight_guard: None,
                        completion: Some(DpEpRelayMux::attach_completion(&completion)),
                    }));
                }
            }
            sinks.extend(local_sinks);
            let mux = Arc::clone(&mux);
            producers.push(std::thread::spawn(move || {
                for task in local_tasks {
                    match task {
                        RelayTask::Lane(job) => mux.submit_lane(job),
                        RelayTask::Barrier(job) => mux.submit_barrier(job),
                    }
                }
            }));
        }
        for h in producers {
            h.join().unwrap();
        }
        completion.wait();
        Arc::try_unwrap(mux)
            .ok()
            .expect("single mux owner at finish")
            .finish();
        server.join().unwrap();

        assert!(world.abort_reason().is_none());
        for sink in sinks {
            assert_eq!(
                sink.bytes(),
                b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n\"ok\""
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "opt-in world-proxy relay_mux + accept_mux benchmark"]
    fn relay_mux_sse_and_accept_bench() {
        const LANES: usize = 64;
        const ROUNDS: usize = 256;
        const SSE_HEAD: &[u8] =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        const SSE_FRAME: &[u8] = b"data: {\"id\":\"chatcmpl-bench\",\"object\":\"chat.completion.chunk\",\"created\":1730000000,\"model\":\"dsv41\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" token\"},\"finish_reason\":null}]}\n\n";
        const SSE_TAIL: &[u8] = b"data: [DONE]\n\n";

        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(LANES * 2, 16_384);
        let _ = world.dp_ep_start_or_join_batch(&[0], || 500);
        let inflight = Arc::new(InflightBudget::new());

        let rank_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let rank_port = rank_listener.local_addr().unwrap().port();
        let mux = DpEpRelayMux::new(1, Arc::clone(&world));

        // Open `LANES` concurrent TCP client↔mux↔rank lanes on shard 0.
        let pub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let pub_addr = pub_listener.local_addr().unwrap();
        let mut client_socks = Vec::with_capacity(LANES);
        let mut jobs = Vec::with_capacity(LANES);
        let completion = WaveCompletion::new(LANES);
        for i in 0..LANES {
            let client = TcpStream::connect(pub_addr).unwrap();
            client.set_nodelay(true).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let (server, _) = pub_listener.accept().unwrap();
            server.set_nodelay(true).unwrap();
            client_socks.push(client);
            jobs.push(LaneJob {
                rank: 0,
                owner_port: rank_port,
                wave_id: 500 + i as u64,
                lane_idx: i,
                lane_count: LANES,
                join_epoch: None,
                lease: None,
                warm_mark: None,
                incoming: Incoming {
                    stream: ClientStream::tcp(server, false),
                    request: Request {
                        method: "POST".into(),
                        path: "/v1/chat/completions".into(),
                        headers: vec![("X-Session-Id".into(), format!("bench-{i}"))],
                        body: br#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#
                            .to_vec(),
                        stream: true,
                        body_affinity_hash: None,
                        body_content_prefixes: None,
                    },
                    head_at: Instant::now(),
                    _lane: crate::serve::drain::Lane::untracked(),
                    capture: None,
                },
                join_guard: None,
                inflight_guard: Some(ArcInflightGuard::new(Arc::clone(&inflight))),
                completion: Some(DpEpRelayMux::attach_completion(&completion)),
            });
        }
        inflight.add(LANES);
        for job in jobs {
            mux.submit_lane(job);
        }

        let mut rank_socks = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let (mut rs, _) = rank_listener.accept().unwrap();
            rs.set_nodelay(true).unwrap();
            rs.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let _ = read_request(&mut rs).unwrap();
            rank_socks.push(rs);
        }

        // Send HTTP headers first and drain them so every lane is cleanly in `Relaying`.
        let mut head_buf = vec![0u8; SSE_HEAD.len()];
        for (rs, cs) in rank_socks.iter_mut().zip(client_socks.iter_mut()) {
            rs.write_all(SSE_HEAD).unwrap();
            cs.read_exact(&mut head_buf).unwrap();
        }

        // Measure `ROUNDS` lockstep SSE waves across all `LANES` concurrent streams
        // (`LANES * ROUNDS = 16,384` relayed SSE frames over real TCP_NODELAY loopback).
        let frame_len = SSE_FRAME.len();
        let reader = std::thread::spawn(move || {
            let mut buf = vec![0u8; frame_len];
            let mut total_bytes = 0u64;
            for _round in 0..ROUNDS {
                for cs in &mut client_socks {
                    cs.read_exact(&mut buf).unwrap();
                    total_bytes += buf.len() as u64;
                }
            }
            let mut tail = vec![0u8; SSE_TAIL.len()];
            for cs in &mut client_socks {
                cs.read_exact(&mut tail).unwrap();
                total_bytes += tail.len() as u64;
            }
            total_bytes
        });

        let t0 = Instant::now();
        for _round in 0..ROUNDS {
            for rs in &mut rank_socks {
                rs.write_all(SSE_FRAME).unwrap();
            }
        }
        for rs in &mut rank_socks {
            rs.write_all(SSE_TAIL).unwrap();
        }
        drop(rank_socks);
        let total_bytes = reader.join().unwrap();
        let relay_elapsed = t0.elapsed();
        completion.wait();
        mux.finish();

        let total_frames = (LANES * ROUNDS) as f64;
        let expected_bytes = (LANES * (ROUNDS * SSE_FRAME.len() + SSE_TAIL.len())) as u64;
        assert_eq!(total_bytes, expected_bytes);
        let relay_ns_per_frame = relay_elapsed.as_nanos() as f64 / total_frames;

        // Bench 2: `AcceptReader` ingesting 256 multi-chunk HTTP POST requests
        // (`16 KiB` JSON body delivered in 4 x 4 KiB chunks per request).
        const ACCEPT_REQS: usize = 256;
        const CHUNKS: usize = 4;
        let body_payload = format!(
            "{{\"model\":\"dsv41\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
            "a".repeat(16_300)
        );
        let raw_http = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body_payload.len(),
            body_payload
        );
        let raw_bytes = raw_http.into_bytes();
        let chunk_size = raw_bytes.len().div_ceil(CHUNKS);

        let accept_reader = super::accept_mux::AcceptReader::default();
        let (sink_tx, sink_rx) = std::sync::mpsc::sync_channel::<Incoming>(ACCEPT_REQS + 16);
        let connections = Arc::new(super::admission::AcceptedConnections::default());
        let acc_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let acc_addr = acc_listener.local_addr().unwrap();

        let t1 = Instant::now();
        let mut accept_checksum = 0u64;
        // Run in waves of 32 concurrent clients to stay well below ulimit -n = 1024.
        for _wave in 0..(ACCEPT_REQS / 32) {
            let mut writers = Vec::with_capacity(32);
            for _ in 0..32 {
                let c = TcpStream::connect(acc_addr).unwrap();
                c.set_nodelay(true).unwrap();
                let (s, _) = acc_listener.accept().unwrap();
                assert!(accept_reader
                    .submit(super::accept_mux::AcceptHttpJob {
                        stream: s,
                        ports: vec![rank_port],
                        world: Arc::clone(&world),
                        sink: super::admission::IncomingSink::Bounded(sink_tx.clone()),
                        heads: None,
                        guard: None,
                        connections: Arc::clone(&connections),
                        reused: false,
                        initial_bytes: Vec::new(),
                        initial_cohort: None,
                    })
                    .is_ok());
                writers.push(c);
            }
            for c_idx in 0..CHUNKS {
                let lo = c_idx * chunk_size;
                let hi = ((c_idx + 1) * chunk_size).min(raw_bytes.len());
                if lo >= hi {
                    break;
                }
                for w in &mut writers {
                    w.write_all(&raw_bytes[lo..hi]).unwrap();
                }
            }
            for _ in 0..32 {
                let inc = sink_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                accept_checksum = accept_checksum.wrapping_add(inc.request.body.len() as u64);
            }
            drop(writers);
        }
        let accept_elapsed = t1.elapsed();
        accept_reader.stop();
        assert_eq!(accept_checksum, (ACCEPT_REQS * body_payload.len()) as u64);
        let accept_us_per_req = accept_elapsed.as_nanos() as f64 / (ACCEPT_REQS as f64 * 1000.0);

        println!(
            "[world_mux_bench] relay_sse={relay_ns_per_frame:.1}ns/frame ({:.0} frames/s, bytes={total_bytes}) \
             accept_4chunk={accept_us_per_req:.2}us/req (ck={accept_checksum})",
            1e9 / relay_ns_per_frame
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn journal_offload_bounds_queue_with_lossless_backpressure_and_drains_on_finish() {
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let delivered = Arc::new(Mutex::new(Vec::<usize>::new()));

        let gate_worker = Arc::clone(&gate);
        let delivered_worker = Arc::clone(&delivered);
        let offload = BoundedOffload::<usize>::with_capacity_and_runner(
            2,
            Arc::new(move |item| {
                if item == 0 {
                    let (mu, cv) = &*gate_worker;
                    let mut st = mu.lock().unwrap();
                    st.0 = true; // worker entered item 0
                    cv.notify_all();
                    while !st.1 {
                        st = cv.wait(st).unwrap();
                    }
                }
                delivered_worker.lock().unwrap().push(item);
            }),
        );

        // Item 0 enters the worker and pauses on `gate`.
        offload.submit(0);
        {
            let (mu, cv) = &*gate;
            let mut st = mu.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !st.0 {
                let rem = deadline.saturating_duration_since(Instant::now());
                assert!(!rem.is_zero(), "worker never started item 0");
                let (next, _) = cv.wait_timeout(st, rem).unwrap();
                st = next;
            }
        }

        // Items 1 and 2 fill the bounded `sync_channel(2)` without blocking.
        offload.submit(1);
        offload.submit(2);
        assert_eq!(offload.full_events(), 0);

        // Item 3 hits the bound and blocks in lossless backpressure until the
        // worker drains item 0 (never dropping item 3 and never growing unbounded).
        let offload_p = Arc::clone(&offload);
        let blocked_sent = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let blocked_sent_p = Arc::clone(&blocked_sent);
        let producer = std::thread::spawn(move || {
            offload_p.submit(3);
            blocked_sent_p.store(true, Ordering::Release);
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while offload.full_events() == 0 {
            assert!(
                Instant::now() < deadline,
                "4th submit never observed bounded queue backpressure"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        // Still gated -> item 3 must still be waiting on lossless backpressure.
        assert!(
            !blocked_sent.load(Ordering::Acquire),
            "item 3 must block while bounded queue is full"
        );

        // Release worker gate -> producer unblocks and `finish()` drains all 4 items FIFO.
        {
            let (mu, cv) = &*gate;
            mu.lock().unwrap().1 = true;
            cv.notify_all();
        }
        producer
            .join()
            .expect("producer thread must unblock cleanly");
        assert!(blocked_sent.load(Ordering::Acquire));
        offload.finish();

        assert_eq!(offload.full_events(), 1);
        assert_eq!(*delivered.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn journal_offload_runs_inline_if_worker_disconnects() {
        let delivered = Arc::new(Mutex::new(Vec::<usize>::new()));
        let delivered_w = Arc::clone(&delivered);
        let offload = BoundedOffload::<usize>::with_capacity_and_runner(
            1,
            Arc::new(move |item| {
                delivered_w.lock().unwrap().push(item);
            }),
        );
        // Install a disconnected SyncSender directly into `state` to simulate a
        // worker that exited unexpectedly, proving zero silent drops on submit.
        let (tx, rx) = std::sync::mpsc::sync_channel::<usize>(1);
        drop(rx);
        let noop_handle = std::thread::spawn(|| {});
        *offload.state.lock().unwrap() = Some(BoundedOffloadInner {
            tx,
            handle: noop_handle,
        });

        offload.submit(42);
        offload.finish();
        assert_eq!(*delivered.lock().unwrap(), vec![42]);
    }
}
