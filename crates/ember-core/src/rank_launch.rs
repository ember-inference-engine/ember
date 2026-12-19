//! Executable rank-launch harness for the two shapes in `docs/57` §3.9.
//!
//! Slice 1 (`rank.rs` + `rank_transport.rs`) defined the rank/device contract
//! and a coordinator-side state machine. This module adds the missing half: a
//! **rank-side actor**, two real CPU transports, and a launch harness that runs
//! the protocol end to end:
//!
//! * **same-process TP** — one thread per rank, an `mpsc` link, shared host
//!   staging. This is the shape the real B2 executor will use (one context and
//!   one stream domain per rank thread).
//! * **multi-host** — one rank per host, an actual TCP loopback wire carrying a
//!   length-prefixed JSON frame. The descriptor carries counts and names only;
//!   the type has no address/tensor variant. This is the rank-transport shape
//!   of B3, **not** a claim that ember runs across hosts.
//!
//! `rank::RankPlacements` is the ownership table. It is host-scoped because a
//! CUDA ordinal is only unique on its host: the normal multi-host deployment
//! uses ordinal 0 on every host, which a global `DeviceSet` cannot represent.
//!
//! The harness is CPU-only and test-facing. It does **not** create a CUDA
//! context, launch a graph, execute a collective, distribute a package, open a
//! rank-zero HTTP listener, or measure anything. `serve`/`infer` still refuse
//! every multi-rank package before mapping (`rank::refuse_multi_rank`); no CLI
//! selects one of these topologies. See `docs/79-rank-launch-slice2.md`.

use crate::rank::{
    BufferDecl, DevicePlacement, GraphDecl, LayoutDigest, RankId, RankPlacements, Topology,
};
use crate::rank_transport::{
    Coordinator, Fence, LaneRecord, LaunchError, LinkKind, Message, Staging, StepId, StepRecords,
    Transport, TransportError,
};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The wire's maximum frame body, matching the upstream 64 MiB packet bound
/// named in `docs/57` §3.9. A larger length prefix is refused before allocation.
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Rank-side actor

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Hello,
    Prepare,
    Commit,
    Drain,
    Other,
}

impl Stage {
    fn of(message: &Message) -> Self {
        match message {
            Message::Hello { .. } => Stage::Hello,
            Message::Prepare { .. } => Stage::Prepare,
            Message::Commit { .. } => Stage::Commit,
            Message::Drain { .. } => Stage::Drain,
            _ => Stage::Other,
        }
    }
}

/// A deliberate actor-side violation, so a test can prove the coordinator
/// catches it rather than merely exercising the happy path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActorFault {
    None,
    /// Receive the message, never reply. The coordinator must time out.
    Silent {
        at: Stage,
    },
    /// Receive the message, reply `FAILED`.
    Fail {
        at: Stage,
        reason: String,
    },
    /// Reply with a different rank.
    WrongRank {
        at: Stage,
    },
    /// Reply with a step that does not match the request.
    WrongStep {
        at: Stage,
        delta: u64,
    },
    /// Reply with a fence that does not match the request.
    WrongFence {
        at: Stage,
        delta: u64,
    },
    /// Same step and fence, but one lane's `consumed` differs.
    DisagreeRecords {
        consumed_delta: i64,
    },
    /// Same step and fence, but a duplicate slot makes the records invalid.
    MalformedRecords,
    /// Answer HELLO with a layout that differs from the coordinator's.
    LayoutMismatch,
}

/// What an actor saw and what it said. Shared with the harness/test so a
/// failure can be checked at the rank side, not inferred from the coordinator.
#[derive(Debug, Default)]
pub struct ActorLog {
    seen: Mutex<Vec<Message>>,
    #[cfg(test)]
    seen_changed: std::sync::Condvar,
    replies: Mutex<Vec<Message>>,
}

impl ActorLog {
    fn record_seen(&self, message: &Message) {
        self.seen
            .lock()
            .expect("actor log mutex")
            .push(message.clone());
        #[cfg(test)]
        self.seen_changed.notify_all();
    }

    fn record_reply(&self, message: &Message) {
        self.replies
            .lock()
            .expect("actor log mutex")
            .push(message.clone());
    }

    pub fn seen(&self) -> Vec<Message> {
        self.seen.lock().expect("actor log mutex").clone()
    }

    pub fn replies(&self) -> Vec<Message> {
        self.replies.lock().expect("actor log mutex").clone()
    }

    pub fn count_seen(&self, predicate: impl Fn(&Message) -> bool) -> usize {
        self.seen()
            .iter()
            .filter(|message| predicate(message))
            .count()
    }

    pub fn count_replies(&self, predicate: impl Fn(&Message) -> bool) -> usize {
        self.replies()
            .iter()
            .filter(|message| predicate(message))
            .count()
    }
}

/// The deterministic per-slot records a synthetic rank returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordPlan {
    pub lanes: Vec<u32>,
}

impl RecordPlan {
    pub fn new(lanes: impl IntoIterator<Item = u32>) -> Self {
        Self {
            lanes: lanes.into_iter().collect(),
        }
    }

    pub fn empty() -> Self {
        Self { lanes: Vec::new() }
    }

    pub fn records(&self, step: StepId, fence: Fence) -> StepRecords {
        StepRecords::new(
            self.lanes
                .iter()
                .map(|slot| LaneRecord {
                    slot: *slot,
                    generation: (fence % u32::MAX as u64) as u32,
                    consumed: (step as u32).wrapping_mul(1000).wrapping_add(*slot),
                    status: 0,
                    error_code: 0,
                })
                .collect(),
        )
    }
}

/// Static description of one rank actor.
#[derive(Debug, Clone)]
pub struct ActorConfig {
    pub rank: RankId,
    pub placement: DevicePlacement,
    pub link: LinkKind,
    pub degree: usize,
    pub expected_layout: LayoutDigest,
    pub records: RecordPlan,
    pub fault: ActorFault,
    pub log: Arc<ActorLog>,
}

impl ActorConfig {
    pub fn new(
        rank: RankId,
        placement: DevicePlacement,
        link: LinkKind,
        degree: usize,
        expected_layout: LayoutDigest,
    ) -> Self {
        Self {
            rank,
            placement,
            link,
            degree,
            expected_layout,
            records: RecordPlan::empty(),
            fault: ActorFault::None,
            log: Arc::new(ActorLog::default()),
        }
    }

    pub fn with_records(mut self, records: RecordPlan) -> Self {
        self.records = records;
        self
    }

    pub fn with_fault(mut self, fault: ActorFault) -> Self {
        self.fault = fault;
        self
    }

    pub fn with_layout(mut self, layout: LayoutDigest) -> Self {
        self.expected_layout = layout;
        self
    }

    pub fn log(&self) -> Arc<ActorLog> {
        Arc::clone(&self.log)
    }
}

/// The rank side of the HELLO/PREPARE/READY/COMMIT/COMPLETE/DRAIN protocol.
///
/// It is a pure state machine: `handle` consumes one coordinator message and
/// returns the one reply (or `None` when the message has no reply, or when the
/// injected fault is silent). It enforces the same ownership rules as the
/// coordinator: the addressed rank, the declared degree, the layout, the
/// staging kind for this link, increasing fences/steps, COMMIT only after
/// READY, and RELEASE only after DRAINED.
#[derive(Debug)]
pub struct RankActor {
    config: ActorConfig,
    hello: bool,
    ready: Option<(StepId, Fence)>,
    last_step: Option<StepId>,
    last_fence: Option<Fence>,
    drained: bool,
    released: bool,
    aborted: bool,
}

impl RankActor {
    pub fn new(config: ActorConfig) -> Self {
        Self {
            config,
            hello: false,
            ready: None,
            last_step: None,
            last_fence: None,
            drained: false,
            released: false,
            aborted: false,
        }
    }

    pub fn config(&self) -> &ActorConfig {
        &self.config
    }

    pub fn handle(&mut self, message: Message) -> Option<Message> {
        self.config.log.record_seen(&message);
        if message.rank() != self.config.rank {
            return self.reply(self.failed(
                message.step(),
                format!(
                    "message addressed to rank {} but this actor is rank {}",
                    message.rank(),
                    self.config.rank
                ),
            ));
        }
        if self.released {
            return self.reply(self.failed(
                message.step(),
                "rank was released; the protocol is terminal",
            ));
        }
        if self.aborted && !matches!(message, Message::Abort { .. }) {
            return self
                .reply(self.failed(message.step(), "rank was aborted; the protocol is terminal"));
        }
        if self.drained && !matches!(message, Message::Release { .. } | Message::Abort { .. }) {
            return self.reply(self.failed(
                message.step(),
                "rank was drained; only RELEASE or ABORT may follow",
            ));
        }
        let stage = Stage::of(&message);
        match &self.config.fault {
            ActorFault::Silent { at } if *at == stage => return None,
            ActorFault::Fail { at, reason } if *at == stage => {
                return self.reply(self.failed(message.step(), reason.clone()))
            }
            _ => {}
        }

        let mut reply = self.normal_reply(message)?;
        reply = self.apply_fault(reply, stage);
        self.reply(reply)
    }

    fn reply(&self, message: Message) -> Option<Message> {
        self.config.log.record_reply(&message);
        Some(message)
    }

    fn failed(&self, step: Option<StepId>, reason: impl Into<String>) -> Message {
        Message::Failed {
            rank: self.config.rank,
            step,
            reason: reason.into(),
        }
    }

    fn normal_reply(&mut self, message: Message) -> Option<Message> {
        match message {
            Message::Hello {
                degree,
                layout,
                rank,
            } => {
                if self.hello {
                    return Some(self.failed(None, "HELLO was already acknowledged"));
                }
                if rank != self.config.rank {
                    return Some(self.failed(
                        None,
                        format!("HELLO names rank {rank}, expected {}", self.config.rank),
                    ));
                }
                if degree != self.config.degree {
                    return Some(self.failed(
                        None,
                        format!(
                            "HELLO declares degree {degree}, expected {}",
                            self.config.degree
                        ),
                    ));
                }
                if let Err(error) = self
                    .config
                    .expected_layout
                    .agree(&layout, self.config.rank, 0)
                {
                    return Some(self.failed(None, format!("layout disagreement: {error}")));
                }
                self.hello = true;
                Some(Message::HelloAck {
                    rank: self.config.rank,
                    degree: self.config.degree,
                    layout: self.config.expected_layout.clone(),
                })
            }
            Message::Prepare {
                step,
                fence,
                staging,
                ..
            } => {
                if self.aborted {
                    return Some(self.failed(Some(step), "rank was aborted"));
                }
                if !self.hello {
                    return Some(self.failed(Some(step), "PREPARE before a successful HELLO"));
                }
                if let Some((ready_step, ready_fence)) = self.ready {
                    return Some(self.failed(
                        Some(step),
                        format!("PREPARE while step {ready_step}/{ready_fence} is already staged"),
                    ));
                }
                if let Some(last) = self.last_step {
                    if step <= last {
                        return Some(self.failed(
                            Some(step),
                            format!("step {step} must be greater than the last step {last}"),
                        ));
                    }
                }
                if let Some(last) = self.last_fence {
                    if fence <= last {
                        return Some(self.failed(
                            Some(step),
                            format!("fence {fence} must be greater than the last fence {last}"),
                        ));
                    }
                }
                if !staging.fits(self.config.link) {
                    return Some(self.failed(
                        Some(step),
                        format!(
                            "{:?} cannot carry {}",
                            self.config.link,
                            staging.kind().name()
                        ),
                    ));
                }
                self.ready = Some((step, fence));
                Some(Message::Ready {
                    rank: self.config.rank,
                    step,
                    fence,
                })
            }
            Message::Commit { step, fence, .. } => {
                if self.aborted {
                    return Some(self.failed(Some(step), "rank was aborted"));
                }
                match self.ready {
                    Some((ready_step, ready_fence))
                        if ready_step == step && ready_fence == fence => {}
                    Some((ready_step, ready_fence)) => {
                        return Some(self.failed(
                            Some(step),
                            format!(
                                "COMMIT {step}/{fence} does not match the staged READY {ready_step}/{ready_fence}"
                            ),
                        ))
                    }
                    None => {
                        return Some(self.failed(
                            Some(step),
                            "COMMIT without a staged READY",
                        ))
                    }
                }
                self.ready = None;
                self.last_step = Some(step);
                self.last_fence = Some(fence);
                Some(Message::Complete {
                    rank: self.config.rank,
                    step,
                    fence,
                    records: self.config.records.records(step, fence),
                })
            }
            Message::Drain { step, .. } => {
                if self.aborted {
                    return Some(self.failed(Some(step), "rank was aborted"));
                }
                if self.ready.is_some() {
                    return Some(
                        self.failed(Some(step), "DRAIN while a step is staged but not committed"),
                    );
                }
                if self.drained {
                    return Some(self.failed(Some(step), "DRAIN was already acknowledged"));
                }
                if let Some(last) = self.last_step {
                    if step < last {
                        return Some(self.failed(
                            Some(step),
                            format!("DRAIN step {step} is older than the last step {last}"),
                        ));
                    }
                }
                self.drained = true;
                Some(Message::Drained {
                    rank: self.config.rank,
                    step,
                })
            }
            Message::Release { step, .. } => {
                if self.aborted {
                    return Some(self.failed(Some(step), "rank was aborted"));
                }
                if !self.drained {
                    return Some(self.failed(Some(step), "RELEASE before DRAINED"));
                }
                if self.released {
                    return Some(self.failed(Some(step), "RELEASE was already delivered"));
                }
                self.released = true;
                None
            }
            Message::Abort { .. } => {
                self.aborted = true;
                self.ready = None;
                None
            }
            other => Some(self.failed(other.step(), "unexpected message at the rank")),
        }
    }

    fn apply_fault(&self, reply: Message, stage: Stage) -> Message {
        match &self.config.fault {
            ActorFault::WrongRank { at } if *at == stage => rewrite_rank(reply),
            ActorFault::WrongStep { at, delta } if *at == stage => rewrite_step(reply, *delta),
            ActorFault::WrongFence { at, delta } if *at == stage => rewrite_fence(reply, *delta),
            ActorFault::DisagreeRecords { consumed_delta } => match reply {
                Message::Complete {
                    rank,
                    step,
                    fence,
                    mut records,
                } => {
                    if let Some(lane) = records.lanes.first_mut() {
                        lane.consumed = if *consumed_delta < 0 {
                            lane.consumed
                                .saturating_sub(consumed_delta.unsigned_abs() as u32)
                        } else {
                            lane.consumed.saturating_add(*consumed_delta as u32)
                        };
                    }
                    Message::Complete {
                        rank,
                        step,
                        fence,
                        records,
                    }
                }
                other => other,
            },
            ActorFault::MalformedRecords => match reply {
                Message::Complete {
                    rank,
                    step,
                    fence,
                    mut records,
                } => {
                    if let Some(lane) = records.lanes.first().cloned() {
                        records.lanes.push(lane);
                    }
                    Message::Complete {
                        rank,
                        step,
                        fence,
                        records,
                    }
                }
                other => other,
            },
            ActorFault::LayoutMismatch => match reply {
                Message::HelloAck {
                    rank,
                    degree,
                    mut layout,
                } => {
                    layout.concurrency = layout.concurrency.saturating_add(1);
                    Message::HelloAck {
                        rank,
                        degree,
                        layout,
                    }
                }
                other => other,
            },
            _ => reply,
        }
    }
}

fn rewrite_rank(message: Message) -> Message {
    let rank = message.rank().wrapping_add(1);
    match message {
        Message::HelloAck { degree, layout, .. } => Message::HelloAck {
            rank,
            degree,
            layout,
        },
        Message::Ready { step, fence, .. } => Message::Ready { rank, step, fence },
        Message::Complete {
            step,
            fence,
            records,
            ..
        } => Message::Complete {
            rank,
            step,
            fence,
            records,
        },
        Message::Drained { step, .. } => Message::Drained { rank, step },
        Message::Failed { step, reason, .. } => Message::Failed { rank, step, reason },
        other => other,
    }
}

fn rewrite_step(message: Message, delta: u64) -> Message {
    let bump = |step: StepId| step.wrapping_add(delta);
    match message {
        Message::Ready { rank, step, fence } => Message::Ready {
            rank,
            step: bump(step),
            fence,
        },
        Message::Complete {
            rank,
            step,
            fence,
            records,
        } => Message::Complete {
            rank,
            step: bump(step),
            fence,
            records,
        },
        Message::Drained { rank, step } => Message::Drained {
            rank,
            step: bump(step),
        },
        other => other,
    }
}

fn rewrite_fence(message: Message, delta: u64) -> Message {
    let bump = |fence: Fence| fence.wrapping_add(delta);
    match message {
        Message::Ready { rank, step, fence } => Message::Ready {
            rank,
            step,
            fence: bump(fence),
        },
        Message::Complete {
            rank,
            step,
            fence,
            records,
        } => Message::Complete {
            rank,
            step,
            fence: bump(fence),
            records,
        },
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Wire codec

/// Encode one message as a 4-byte big-endian length followed by JSON.
pub fn encode_frame(message: &Message) -> Result<Vec<u8>, TransportError> {
    let body = serde_json::to_vec(message)
        .map_err(|error| TransportError::Wire(format!("encode: {error}")))?;
    if body.len() > MAX_FRAME_BYTES {
        return Err(TransportError::Wire(format!(
            "frame body {} B exceeds the {MAX_FRAME_BYTES} B maximum",
            body.len()
        )));
    }
    let length = u32::try_from(body.len())
        .map_err(|error| TransportError::Wire(format!("frame length: {error}")))?;
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&length.to_be_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

/// Decode a complete frame (length prefix + body). A short, oversized,
/// trailing-byte or non-JSON frame is refused before any message is trusted.
pub fn decode_frame(frame: &[u8]) -> Result<Message, TransportError> {
    if frame.len() < 4 {
        return Err(TransportError::Wire(format!(
            "frame has {} B, shorter than the 4 B length prefix",
            frame.len()
        )));
    }
    let length = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if length > MAX_FRAME_BYTES {
        return Err(TransportError::Wire(format!(
            "frame length {length} B exceeds the {MAX_FRAME_BYTES} B maximum"
        )));
    }
    if frame.len() != 4 + length {
        return Err(TransportError::Wire(format!(
            "frame length prefix says {length} B but the frame carries {} body B",
            frame.len().saturating_sub(4)
        )));
    }
    serde_json::from_slice(&frame[4..])
        .map_err(|error| TransportError::Wire(format!("decode: {error}")))
}

fn write_message(stream: &mut TcpStream, message: &Message) -> Result<(), TransportError> {
    let frame = encode_frame(message)?;
    stream.write_all(&frame).map_err(io_error)
}

/// A single wire connection with a resumable frame buffer. A read timeout can
/// arrive after part of the 4-byte header or body has been consumed; the bytes
/// stay in `frame` so the next `read_frame` resumes rather than treating
/// mid-frame JSON as a new length prefix.
#[derive(Debug)]
struct WireState {
    stream: TcpStream,
    frame: Vec<u8>,
    expected: Option<usize>,
}

impl WireState {
    fn new(stream: TcpStream) -> Self {
        Self {
            stream,
            frame: Vec::new(),
            expected: None,
        }
    }

    fn shutdown(&self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }

    fn read_frame(&mut self, timeout: Duration) -> Result<Message, TransportError> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.expected.is_none() && self.frame.len() >= 4 {
                let length = u32::from_be_bytes([
                    self.frame[0],
                    self.frame[1],
                    self.frame[2],
                    self.frame[3],
                ]) as usize;
                if length > MAX_FRAME_BYTES {
                    self.frame.clear();
                    return Err(TransportError::Wire(format!(
                        "frame length {length} B exceeds the {MAX_FRAME_BYTES} B maximum"
                    )));
                }
                self.expected = Some(4 + length);
            }

            let (need, have) = match self.expected {
                Some(expected) => (expected - self.frame.len(), self.frame.len()),
                None => (4 - self.frame.len(), self.frame.len()),
            };
            if need == 0 {
                let frame = std::mem::take(&mut self.frame);
                self.expected = None;
                return decode_frame(&frame);
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(TransportError::Timeout);
            }
            self.stream
                .set_read_timeout(Some(remaining))
                .map_err(io_error)?;
            let mut chunk = [0u8; 8192];
            let want = need.min(chunk.len());
            match self.stream.read(&mut chunk[..want]) {
                Ok(0) => {
                    if have == 0 {
                        return Err(TransportError::Closed);
                    }
                    return Err(TransportError::Wire(
                        "connection closed in the middle of a frame".into(),
                    ));
                }
                Ok(n) => self.frame.extend_from_slice(&chunk[..n]),
                Err(error) => return Err(io_error(error)),
            }
        }
    }
}

fn io_error(error: std::io::Error) -> TransportError {
    match error.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => TransportError::Timeout,
        _ => TransportError::Closed,
    }
}

// ---------------------------------------------------------------------------
// Transports

/// A coordinator-side transport for one of the two harness shapes.
#[derive(Debug)]
pub enum HarnessTransport {
    Thread(ThreadTransport),
    Wire(WireTransport),
}

impl Transport for HarnessTransport {
    fn kind(&self) -> LinkKind {
        match self {
            HarnessTransport::Thread(transport) => transport.kind(),
            HarnessTransport::Wire(transport) => transport.kind(),
        }
    }

    fn send(&mut self, message: Message) -> Result<(), TransportError> {
        match self {
            HarnessTransport::Thread(transport) => transport.send(message),
            HarnessTransport::Wire(transport) => transport.send(message),
        }
    }

    fn recv(&mut self, rank: RankId, timeout: Duration) -> Result<Message, TransportError> {
        match self {
            HarnessTransport::Thread(transport) => transport.recv(rank, timeout),
            HarnessTransport::Wire(transport) => transport.recv(rank, timeout),
        }
    }
}

/// Same-process transport: one OS thread per rank and an `mpsc` channel pair.
/// There is no socket and no serialization; shared host staging is a count, the
/// same `Staging::SharedHostBytes` contract slice 1 defined.
#[derive(Debug)]
pub struct ThreadTransport {
    senders: Vec<Sender<Message>>,
    receiver: Receiver<Message>,
    pending: BTreeMap<RankId, VecDeque<Message>>,
    kind: LinkKind,
    #[cfg(test)]
    expire_next_recv_from: Option<RankId>,
}

impl ThreadTransport {
    pub fn spawn(actors: Vec<ActorConfig>) -> Result<Self, LaunchError> {
        validate_actor_order(&actors)?;
        let (reply_sender, receiver) = mpsc::channel();
        let mut senders = Vec::with_capacity(actors.len());
        for actor in actors {
            let rank = actor.rank;
            let (sender, receiver_for_rank) = mpsc::channel();
            senders.push(sender);
            let reply = reply_sender.clone();
            std::thread::Builder::new()
                .name(format!("ember-rank-{rank}"))
                .spawn(move || {
                    let mut actor = RankActor::new(actor);
                    while let Ok(message) = receiver_for_rank.recv() {
                        if let Some(response) = actor.handle(message) {
                            if reply.send(response).is_err() {
                                break;
                            }
                        }
                    }
                })
                .map_err(|error| LaunchError::Transport(format!("rank {rank} thread: {error}")))?;
        }
        drop(reply_sender);
        Ok(Self {
            senders,
            receiver,
            pending: BTreeMap::new(),
            kind: LinkKind::SameProcess,
            #[cfg(test)]
            expire_next_recv_from: None,
        })
    }
}

impl Transport for ThreadTransport {
    fn kind(&self) -> LinkKind {
        self.kind
    }

    fn send(&mut self, message: Message) -> Result<(), TransportError> {
        let rank = message.rank();
        let sender = self.senders.get(rank).ok_or(TransportError::Closed)?;
        sender.send(message).map_err(|_| TransportError::Closed)
    }

    fn recv(&mut self, rank: RankId, timeout: Duration) -> Result<Message, TransportError> {
        if let Some(pending) = self.pending.get_mut(&rank) {
            if let Some(message) = pending.pop_front() {
                return Ok(message);
            }
        }
        #[cfg(test)]
        let timeout = if self.expire_next_recv_from == Some(rank) {
            self.expire_next_recv_from = None;
            Duration::ZERO
        } else {
            timeout
        };
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(TransportError::Timeout);
            }
            match self.receiver.recv_timeout(remaining) {
                Ok(message) if message.rank() == rank => return Ok(message),
                Ok(message) => self
                    .pending
                    .entry(message.rank())
                    .or_default()
                    .push_back(message),
                Err(RecvTimeoutError::Timeout) => return Err(TransportError::Timeout),
                Err(RecvTimeoutError::Disconnected) => return Err(TransportError::Closed),
            }
        }
    }
}

/// Multi-host-shaped transport: one TCP loopback connection per rank, each
/// carrying length-prefixed JSON frames. The rank actor runs behind the socket
/// on its own thread; no tensors, pointers or CUDA addresses can be encoded
/// because `Message` has no such variant.
#[derive(Debug)]
pub struct WireTransport {
    states: Vec<WireState>,
    kind: LinkKind,
}

fn validate_actor_order(actors: &[ActorConfig]) -> Result<(), LaunchError> {
    for (rank, actor) in actors.iter().enumerate() {
        if actor.rank != rank {
            return Err(LaunchError::Topology(format!(
                "actor list position {rank} carries rank {}; the transport indexes by rank",
                actor.rank
            )));
        }
        if actor.degree != actors.len() {
            return Err(LaunchError::Topology(format!(
                "rank {rank} actor declares degree {} but the transport has {} actor(s)",
                actor.degree,
                actors.len()
            )));
        }
    }
    Ok(())
}

fn wake_listeners(ports: &[u16]) {
    for port in ports {
        let address = SocketAddr::from(([127, 0, 0, 1], *port));
        if let Ok(stream) = TcpStream::connect_timeout(&address, Duration::from_millis(200)) {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

impl WireTransport {
    pub fn spawn(actors: Vec<ActorConfig>) -> Result<Self, LaunchError> {
        validate_actor_order(&actors)?;
        let mut listeners = Vec::with_capacity(actors.len());
        for (rank, _) in actors.iter().enumerate() {
            let listener = TcpListener::bind(("127.0.0.1", 0))
                .map_err(|error| LaunchError::Transport(format!("rank {rank} bind: {error}")))?;
            listeners.push(listener);
        }
        let mut ports = Vec::with_capacity(listeners.len());
        for (rank, listener) in listeners.iter().enumerate() {
            let port = listener
                .local_addr()
                .map_err(|error| LaunchError::Transport(format!("rank {rank} addr: {error}")))?
                .port();
            ports.push(port);
        }

        let mut spawned_ports = Vec::with_capacity(ports.len());
        for (rank, (listener, actor)) in listeners.into_iter().zip(actors).enumerate() {
            let port = ports[rank];
            let spawned = std::thread::Builder::new()
                .name(format!("ember-rank-{rank}-wire"))
                .spawn(move || {
                    let Ok((stream, _peer)) = listener.accept() else {
                        return;
                    };
                    let _ = stream.set_nodelay(true);
                    let mut state = WireState::new(stream);
                    let mut actor = RankActor::new(actor);
                    // A rank connection is one long-lived stream. Any read
                    // error, including a timeout after the coordinator is gone,
                    // stops the actor rather than retrying on a partial frame.
                    while let Ok(message) = state.read_frame(Duration::from_secs(120)) {
                        if let Some(reply) = actor.handle(message) {
                            if write_message(&mut state.stream, &reply).is_err() {
                                break;
                            }
                        }
                    }
                })
                .map_err(|error| {
                    LaunchError::Transport(format!("rank {rank} wire thread: {error}"))
                });
            match spawned {
                Ok(_) => spawned_ports.push(port),
                Err(error) => {
                    wake_listeners(&spawned_ports);
                    return Err(error);
                }
            }
        }

        let mut states = Vec::with_capacity(ports.len());
        for (rank, port) in ports.iter().enumerate() {
            let address = SocketAddr::from(([127, 0, 0, 1], *port));
            match TcpStream::connect_timeout(&address, Duration::from_secs(2)) {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    states.push(WireState::new(stream));
                }
                Err(error) => {
                    drop(states);
                    wake_listeners(&ports[rank..]);
                    return Err(LaunchError::Transport(format!(
                        "rank {rank} connect {address}: {error}"
                    )));
                }
            }
        }
        Ok(Self {
            states,
            kind: LinkKind::MultiHost,
        })
    }
}

impl Drop for WireTransport {
    fn drop(&mut self) {
        for state in &self.states {
            state.shutdown();
        }
    }
}

impl Transport for WireTransport {
    fn kind(&self) -> LinkKind {
        self.kind
    }

    fn send(&mut self, message: Message) -> Result<(), TransportError> {
        let rank = message.rank();
        let state = self.states.get_mut(rank).ok_or(TransportError::Closed)?;
        write_message(&mut state.stream, &message)
    }

    fn recv(&mut self, rank: RankId, timeout: Duration) -> Result<Message, TransportError> {
        let state = self.states.get_mut(rank).ok_or(TransportError::Closed)?;
        state.read_frame(timeout)
    }
}

// ---------------------------------------------------------------------------
// Launch harness

/// One complete harness configuration: the topology, the host-scoped ownership
/// table, the boot layout, and one actor per rank.
#[derive(Debug, Clone)]
pub struct LaunchConfig {
    pub topology: Topology,
    pub placements: RankPlacements,
    pub layout: LayoutDigest,
    pub timeout: Duration,
    pub actors: Vec<ActorConfig>,
}

impl LaunchConfig {
    pub fn new(
        topology: Topology,
        placements: RankPlacements,
        layout: LayoutDigest,
        timeout: Duration,
        actors: Vec<ActorConfig>,
    ) -> Result<Self, LaunchError> {
        if topology == Topology::SingleRank {
            return Err(LaunchError::UnsupportedTopology(
                "the launch harness is only for multi-rank topologies; the single-rank path is untouched"
                    .into(),
            ));
        }
        if placements.topology() != topology {
            return Err(LaunchError::Topology(format!(
                "placements describe {:?} but the launch declares {topology:?}",
                placements.topology()
            )));
        }
        if actors.len() != placements.degree() {
            return Err(LaunchError::Topology(format!(
                "{} actor(s) for a {}-rank placement",
                actors.len(),
                placements.degree()
            )));
        }
        let link = match topology {
            Topology::SameProcessTp => LinkKind::SameProcess,
            Topology::MultiHost { .. } => LinkKind::MultiHost,
            Topology::SingleRank => unreachable!("checked above"),
        };
        for (rank, actor) in actors.iter().enumerate() {
            if actor.rank != rank {
                return Err(LaunchError::Topology(format!(
                    "actor list position {rank} carries rank {}",
                    actor.rank
                )));
            }
            if actor.degree != placements.degree() {
                return Err(LaunchError::Topology(format!(
                    "rank {rank} actor declares degree {}, placements have {}",
                    actor.degree,
                    placements.degree()
                )));
            }
            if actor.placement
                != placements
                    .get(rank)
                    .map_err(|error| LaunchError::Topology(error.to_string()))?
            {
                return Err(LaunchError::Topology(format!(
                    "rank {rank} actor placement {:?} does not match {:?}",
                    actor.placement,
                    placements
                        .get(rank)
                        .map_err(|error| { LaunchError::Topology(error.to_string()) })?
                )));
            }
            if actor.link != link {
                return Err(LaunchError::Topology(format!(
                    "rank {rank} actor link {:?} does not match {link:?}",
                    actor.link
                )));
            }
        }
        Ok(Self {
            topology,
            placements,
            layout,
            timeout,
            actors,
        })
    }

    pub fn logs(&self) -> Vec<Arc<ActorLog>> {
        self.actors.iter().map(|actor| actor.log()).collect()
    }
}

/// Spawn the rank actors on the transport selected by the topology and build
/// the coordinator over them. The caller drives `hello`, `step` and `drain`
/// exactly as in `rank_transport`.
pub fn spawn(config: &LaunchConfig) -> Result<Coordinator<HarnessTransport>, LaunchError> {
    let transport = match config.topology {
        Topology::SameProcessTp => {
            HarnessTransport::Thread(ThreadTransport::spawn(config.actors.clone())?)
        }
        Topology::MultiHost { .. } => {
            HarnessTransport::Wire(WireTransport::spawn(config.actors.clone())?)
        }
        Topology::SingleRank => {
            return Err(LaunchError::UnsupportedTopology(
                "the launch harness is only for multi-rank topologies".into(),
            ))
        }
    };
    Coordinator::with_placements(
        config.topology,
        config.placements.clone(),
        config.layout.clone(),
        config.timeout,
        transport,
    )
}

/// Build a layout fixture. Public so both in-crate tests and a future B1/B2
/// integration test can use the same shape; it is not a package parser.
pub fn synthetic_layout(concurrency: u64) -> LayoutDigest {
    LayoutDigest {
        magic: vec![0x11; 32],
        scheduler_version: 3,
        concurrency,
        state_pool_bytes: 16 * 1024 * 1024,
        graphs: vec![
            GraphDecl {
                name: "decode1".into(),
                kind: 1,
                edge_records: 4,
                non_edge_records: 2,
            },
            GraphDecl {
                name: "prefill1".into(),
                kind: 2,
                edge_records: 8,
                non_edge_records: 3,
            },
        ],
        buffers: vec![
            BufferDecl {
                name: "page_tables".into(),
                capacity: 64,
                dtype: "i32".into(),
                shape: vec![16],
            },
            BufferDecl {
                name: "row_slot_ids".into(),
                capacity: 128,
                dtype: "i32".into(),
                shape: vec![16],
            },
        ],
    }
}

/// A staging value of the right kind for `link`, carrying only counts/names.
pub fn staging_for(link: LinkKind) -> Staging {
    match link {
        LinkKind::SameProcess => Staging::SharedHostBytes { bytes: 4096 },
        LinkKind::MultiHost => Staging::WireDescriptor {
            uploads: 3,
            grammar: true,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::Topology;

    const WATCHDOG: Duration = Duration::from_secs(30);

    fn layout() -> LayoutDigest {
        synthetic_layout(4)
    }

    fn placements_same(degree: usize) -> RankPlacements {
        RankPlacements::same_process(&(0..degree as i32).collect::<Vec<_>>()).unwrap()
    }

    fn placements_multi(degree: usize) -> RankPlacements {
        // Every host owns ordinal 0: the normal multi-host case that a global
        // DeviceSet cannot express.
        RankPlacements::multi_host(&vec![0; degree]).unwrap()
    }

    fn actors(
        placements: &RankPlacements,
        link: LinkKind,
        faults: Vec<ActorFault>,
    ) -> Vec<ActorConfig> {
        let degree = placements.degree();
        (0..degree)
            .map(|rank| {
                let mut actor =
                    ActorConfig::new(rank, placements.get(rank).unwrap(), link, degree, layout())
                        .with_records(RecordPlan::new([0, 2]));
                if let Some(fault) = faults.get(rank).cloned() {
                    actor = actor.with_fault(fault);
                }
                actor
            })
            .collect()
    }

    fn config(
        topology: Topology,
        placements: RankPlacements,
        link: LinkKind,
        faults: Vec<ActorFault>,
    ) -> LaunchConfig {
        LaunchConfig::new(
            topology,
            placements.clone(),
            layout(),
            WATCHDOG,
            actors(&placements, link, faults),
        )
        .unwrap()
    }

    fn run_rounds(
        topology: Topology,
        placements: RankPlacements,
        link: LinkKind,
    ) -> (
        Coordinator<HarnessTransport>,
        Vec<Arc<ActorLog>>,
        StepRecords,
    ) {
        let config = config(topology, placements, link, Vec::new());
        let logs = config.logs();
        let mut coordinator = spawn(&config).unwrap();
        coordinator.hello().unwrap();
        let mut last = StepRecords::empty();
        for step in 1..=3 {
            last = coordinator
                .step(step, step * 10, "decode1", staging_for(link))
                .unwrap();
            assert_eq!(last.lanes.len(), 2, "both lanes returned");
        }
        coordinator.drain().unwrap();
        (coordinator, logs, last)
    }

    fn wait_for_abort(log: &ActorLog) {
        let saw_abort = |seen: &[Message]| seen.iter().any(|m| matches!(m, Message::Abort { .. }));
        let seen = log.seen.lock().expect("actor log mutex");
        let (seen, _) = log
            .seen_changed
            .wait_timeout_while(seen, WATCHDOG, |seen| !saw_abort(seen))
            .expect("actor log mutex");
        assert!(
            saw_abort(&seen),
            "timed out waiting for abort; saw {seen:?}"
        );
    }

    #[test]
    fn same_process_harness_runs_three_steps_and_drains() {
        let (coordinator, logs, records) = run_rounds(
            Topology::SameProcessTp,
            placements_same(3),
            LinkKind::SameProcess,
        );
        assert_eq!(coordinator.phase(), crate::rank_transport::Phase::Released);
        assert_eq!(records.lanes[0].slot, 0);
        assert_eq!(records.lanes[1].slot, 2);
        assert_eq!(records.lanes[1].consumed, 3002);
        for (rank, log) in logs.iter().enumerate() {
            let seen = log.seen();
            assert_eq!(
                seen.iter()
                    .filter(|message| matches!(message, Message::Prepare { .. }))
                    .count(),
                3,
                "rank {rank} prepared every step"
            );
            assert_eq!(
                seen.iter()
                    .filter(|message| matches!(message, Message::Commit { .. }))
                    .count(),
                3,
                "rank {rank} committed every step"
            );
            assert!(
                !seen
                    .iter()
                    .any(|message| matches!(message, Message::Abort { .. })),
                "rank {rank} was not aborted on the happy path"
            );
            assert_eq!(
                log.replies()
                    .iter()
                    .filter(|message| matches!(message, Message::Drained { .. }))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn multi_host_loopback_harness_reuses_ordinal_zero_on_every_host() {
        let placements = placements_multi(3);
        assert_eq!(placements.ordinals(), vec![0, 0, 0]);
        assert_eq!(placements.owner(1, 0), Some(1));
        let (coordinator, logs, records) = run_rounds(
            Topology::MultiHost { hosts: 3 },
            placements,
            LinkKind::MultiHost,
        );
        assert_eq!(coordinator.phase(), crate::rank_transport::Phase::Released);
        assert_eq!(records.lanes[0].consumed, 3000);
        for (rank, log) in logs.iter().enumerate() {
            let seen = log.seen();
            assert!(seen.iter().any(|message| matches!(
                message,
                Message::Hello { layout: got, .. } if got == &layout()
            )));
            assert!(seen.iter().any(|message| matches!(
                message,
                Message::Prepare {
                    staging: Staging::WireDescriptor {
                        uploads: 3,
                        grammar: true
                    },
                    ..
                }
            )));
            assert_eq!(
                log.replies()
                    .iter()
                    .filter(|message| matches!(message, Message::Drained { .. }))
                    .count(),
                1,
                "rank {rank} drained"
            );
        }
    }

    #[test]
    fn partial_ready_failure_is_lowest_rank_and_sends_no_commit() {
        let placements = placements_same(3);
        let config = config(
            Topology::SameProcessTp,
            placements,
            LinkKind::SameProcess,
            vec![
                ActorFault::Silent { at: Stage::Prepare },
                ActorFault::None,
                ActorFault::Fail {
                    at: Stage::Prepare,
                    reason: "rank 2 refused staging".into(),
                },
            ],
        );
        let logs = config.logs();
        let mut coordinator = spawn(&config).unwrap();
        coordinator.hello().unwrap();
        // Expire only the silent rank's READY receive. The other ranks still
        // run normally, and their real receive deadlines are hang watchdogs.
        let HarnessTransport::Thread(transport) = coordinator.transport_mut() else {
            panic!("expected thread transport");
        };
        transport.expire_next_recv_from = Some(0);
        let error = coordinator
            .step(1, 10, "decode1", staging_for(LinkKind::SameProcess))
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, reason, .. } => {
                assert_eq!(rank, 0);
                assert_eq!(reason, "timeout");
            }
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert_eq!(coordinator.phase(), crate::rank_transport::Phase::Refused);
        assert_eq!(coordinator.world().poisoned_by().unwrap().0, 0);
        for (rank, log) in logs.iter().enumerate() {
            wait_for_abort(log);
            assert_eq!(
                log.count_seen(|message| matches!(message, Message::Commit { .. })),
                0,
                "rank {rank} must not receive COMMIT after a failed READY"
            );
        }
        // ABORT is processed after PREPARE on each actor's FIFO, so silence
        // here cannot just be a READY reply that hasn't run yet.
        assert_eq!(
            logs[0].count_seen(|m| matches!(m, Message::Prepare { .. })),
            1
        );
        assert!(matches!(
            logs[0].replies().as_slice(),
            [Message::HelloAck { .. }]
        ));
        assert!(coordinator.drain().is_err());
    }

    #[test]
    fn partial_complete_failure_at_commit_publishes_nothing_and_aborts() {
        let placements = placements_multi(3);
        let config = config(
            Topology::MultiHost { hosts: 3 },
            placements,
            LinkKind::MultiHost,
            vec![
                ActorFault::None,
                ActorFault::Fail {
                    at: Stage::Commit,
                    reason: "rank 1 launch refused".into(),
                },
                ActorFault::None,
            ],
        );
        let logs = config.logs();
        let mut coordinator = spawn(&config).unwrap();
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", staging_for(LinkKind::MultiHost))
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, step, reason } => {
                assert_eq!((rank, step), (1, 1));
                assert_eq!(reason, "rank 1 launch refused");
            }
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert_eq!(coordinator.phase(), crate::rank_transport::Phase::Refused);
        assert_eq!(coordinator.world().poisoned_by().unwrap().0, 1);
        for log in &logs {
            wait_for_abort(log);
        }
    }

    #[test]
    fn records_disagreement_poisons_before_publish() {
        let placements = placements_multi(3);
        let config = config(
            Topology::MultiHost { hosts: 3 },
            placements,
            LinkKind::MultiHost,
            vec![
                ActorFault::None,
                ActorFault::None,
                ActorFault::DisagreeRecords { consumed_delta: 1 },
            ],
        );
        let logs = config.logs();
        let mut coordinator = spawn(&config).unwrap();
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", staging_for(LinkKind::MultiHost))
            .unwrap_err();
        match error {
            LaunchError::RankDisagreement { rank, step, .. } => {
                assert_eq!((rank, step), (2, 1));
            }
            other => panic!("expected RankDisagreement, got {other:?}"),
        }
        for log in &logs {
            wait_for_abort(log);
        }
    }

    #[test]
    fn boot_layout_disagreement_refuses_before_any_prepare() {
        let placements = placements_multi(3);
        let mut config = config(
            Topology::MultiHost { hosts: 3 },
            placements,
            LinkKind::MultiHost,
            vec![
                ActorFault::None,
                ActorFault::LayoutMismatch,
                ActorFault::None,
            ],
        );
        // Keep the coordinator's expected layout at the baseline; the actor
        // answers with a mutated layout.
        config.layout = layout();
        let logs = config.logs();
        let mut coordinator = spawn(&config).unwrap();
        let error = coordinator.hello().unwrap_err();
        match error {
            LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected BootRefused, got {other:?}"),
        }
        assert_eq!(coordinator.phase(), crate::rank_transport::Phase::Refused);
        for log in &logs {
            assert_eq!(
                log.count_seen(|message| matches!(message, Message::Prepare { .. })),
                0,
                "no PREPARE after a boot refusal"
            );
        }
    }

    #[test]
    fn wrong_rank_reply_is_a_partial_failure_of_the_expected_rank() {
        let placements = placements_multi(3);
        let config = config(
            Topology::MultiHost { hosts: 3 },
            placements,
            LinkKind::MultiHost,
            vec![
                ActorFault::None,
                ActorFault::WrongRank { at: Stage::Prepare },
                ActorFault::None,
            ],
        );
        let mut coordinator = spawn(&config).unwrap();
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", staging_for(LinkKind::MultiHost))
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, reason, .. } => {
                assert_eq!(rank, 1);
                assert!(reason.contains("READY came from rank"), "{reason}");
            }
            other => panic!("expected PartialRank, got {other:?}"),
        }
    }

    #[test]
    fn malformed_records_are_refused_before_publish() {
        let placements = placements_same(2);
        let config = config(
            Topology::SameProcessTp,
            placements,
            LinkKind::SameProcess,
            vec![ActorFault::None, ActorFault::MalformedRecords],
        );
        let mut coordinator = spawn(&config).unwrap();
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", staging_for(LinkKind::SameProcess))
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, reason, .. } => {
                assert_eq!(rank, 1);
                assert!(reason.contains("malformed COMPLETE"), "{reason}");
            }
            other => panic!("expected PartialRank, got {other:?}"),
        }
    }

    #[test]
    fn actor_refuses_wrong_staging_before_ready() {
        let placements = placements_same(2);
        let actor_config = ActorConfig::new(
            0,
            placements.get(0).unwrap(),
            LinkKind::SameProcess,
            2,
            layout(),
        );
        let mut actor = RankActor::new(actor_config);
        assert!(matches!(
            actor.handle(Message::Hello {
                rank: 0,
                degree: 2,
                layout: layout(),
            }),
            Some(Message::HelloAck { .. })
        ));
        let reply = actor
            .handle(Message::Prepare {
                rank: 0,
                step: 1,
                fence: 10,
                graph: "decode1".into(),
                staging: staging_for(LinkKind::MultiHost),
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => {
                assert!(reason.contains("cannot carry"), "{reason}")
            }
            other => panic!("expected FAILED, got {other:?}"),
        }
    }

    #[test]
    fn commit_before_ready_is_refused_by_the_actor() {
        let placements = placements_same(2);
        let mut actor = RankActor::new(ActorConfig::new(
            1,
            placements.get(1).unwrap(),
            LinkKind::SameProcess,
            2,
            layout(),
        ));
        actor.handle(Message::Hello {
            rank: 1,
            degree: 2,
            layout: layout(),
        });
        let reply = actor
            .handle(Message::Commit {
                rank: 1,
                step: 1,
                fence: 10,
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => {
                assert!(reason.contains("without a staged READY"), "{reason}")
            }
            other => panic!("expected FAILED, got {other:?}"),
        }
    }

    #[test]
    fn frame_codec_roundtrips_and_refuses_bad_frames() {
        let message = Message::Prepare {
            rank: 1,
            step: 7,
            fence: 70,
            graph: "decode1".into(),
            staging: Staging::WireDescriptor {
                uploads: 2,
                grammar: false,
            },
        };
        let frame = encode_frame(&message).unwrap();
        assert_eq!(decode_frame(&frame).unwrap(), message);
        let json = String::from_utf8(frame[4..].to_vec()).unwrap();
        assert!(json.contains("\"WireDescriptor\""), "{json}");
        assert!(!json.contains("0x"), "no address-like payload: {json}");

        assert!(decode_frame(&[]).is_err());
        let truncated = &frame[..frame.len() - 1];
        assert!(decode_frame(truncated).is_err());
        let mut trailing = frame.clone();
        trailing.push(0);
        assert!(decode_frame(&trailing).is_err());

        let mut oversized = 0u32.to_be_bytes().to_vec();
        oversized[..4].copy_from_slice(&((MAX_FRAME_BYTES as u32) + 1).to_be_bytes());
        assert!(decode_frame(&oversized).is_err());

        let mut malformed = 4u32.to_be_bytes().to_vec();
        malformed.extend_from_slice(b"nope");
        assert!(decode_frame(&malformed).is_err());
    }

    #[test]
    fn launch_config_refuses_topology_and_actor_mismatches() {
        let placements = placements_same(2);
        let actor_configs = actors(&placements, LinkKind::SameProcess, Vec::new());
        let error = LaunchConfig::new(
            Topology::MultiHost { hosts: 2 },
            placements.clone(),
            layout(),
            Duration::from_millis(25),
            actor_configs,
        )
        .unwrap_err();
        assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");

        let actor_configs = actors(&placements, LinkKind::MultiHost, Vec::new());
        let error = LaunchConfig::new(
            Topology::SameProcessTp,
            placements.clone(),
            layout(),
            Duration::from_millis(25),
            actor_configs,
        )
        .unwrap_err();
        assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");

        let error = LaunchConfig::new(
            Topology::SingleRank,
            RankPlacements::same_process(&[0]).unwrap(),
            layout(),
            Duration::from_millis(25),
            Vec::new(),
        )
        .unwrap_err();
        assert!(
            matches!(error, LaunchError::UnsupportedTopology(_)),
            "{error:?}"
        );
    }

    #[test]
    fn actor_refuses_a_message_for_another_rank() {
        let placements = placements_same(2);
        let mut actor = RankActor::new(ActorConfig::new(
            0,
            placements.get(0).unwrap(),
            LinkKind::SameProcess,
            2,
            layout(),
        ));
        let reply = actor
            .handle(Message::Hello {
                rank: 1,
                degree: 2,
                layout: layout(),
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => {
                assert!(reason.contains("addressed to rank 1"), "{reason}")
            }
            other => panic!("expected FAILED, got {other:?}"),
        }
    }

    #[test]
    fn actor_requires_hello_and_release_after_drain() {
        let placements = placements_same(2);
        let mut actor = RankActor::new(ActorConfig::new(
            0,
            placements.get(0).unwrap(),
            LinkKind::SameProcess,
            2,
            layout(),
        ));
        let reply = actor
            .handle(Message::Prepare {
                rank: 0,
                step: 1,
                fence: 10,
                graph: "decode1".into(),
                staging: staging_for(LinkKind::SameProcess),
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => {
                assert!(reason.contains("before a successful HELLO"), "{reason}")
            }
            other => panic!("expected FAILED, got {other:?}"),
        }

        actor.handle(Message::Hello {
            rank: 0,
            degree: 2,
            layout: layout(),
        });
        let reply = actor.handle(Message::Release { rank: 0, step: 0 }).unwrap();
        match reply {
            Message::Failed { reason, .. } => {
                assert!(reason.contains("RELEASE before DRAINED"), "{reason}")
            }
            other => panic!("expected FAILED, got {other:?}"),
        }
    }

    #[test]
    fn release_and_abort_are_terminal_for_the_actor() {
        let placements = placements_same(2);
        let mut released = RankActor::new(ActorConfig::new(
            0,
            placements.get(0).unwrap(),
            LinkKind::SameProcess,
            2,
            layout(),
        ));
        released.handle(Message::Hello {
            rank: 0,
            degree: 2,
            layout: layout(),
        });
        released.handle(Message::Prepare {
            rank: 0,
            step: 1,
            fence: 10,
            graph: "decode1".into(),
            staging: staging_for(LinkKind::SameProcess),
        });
        released.handle(Message::Commit {
            rank: 0,
            step: 1,
            fence: 10,
        });
        released.handle(Message::Drain { rank: 0, step: 1 });
        let reply = released
            .handle(Message::Prepare {
                rank: 0,
                step: 2,
                fence: 20,
                graph: "decode1".into(),
                staging: staging_for(LinkKind::SameProcess),
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => assert!(reason.contains("drained"), "{reason}"),
            other => panic!("expected FAILED, got {other:?}"),
        }
        assert!(released
            .handle(Message::Release { rank: 0, step: 1 })
            .is_none());
        let reply = released
            .handle(Message::Prepare {
                rank: 0,
                step: 2,
                fence: 20,
                graph: "decode1".into(),
                staging: staging_for(LinkKind::SameProcess),
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => assert!(reason.contains("released"), "{reason}"),
            other => panic!("expected FAILED, got {other:?}"),
        }

        let mut aborted = RankActor::new(ActorConfig::new(
            0,
            placements.get(0).unwrap(),
            LinkKind::SameProcess,
            2,
            layout(),
        ));
        aborted.handle(Message::Hello {
            rank: 0,
            degree: 2,
            layout: layout(),
        });
        assert!(aborted
            .handle(Message::Abort { rank: 0, step: 0 })
            .is_none());
        let reply = aborted
            .handle(Message::Prepare {
                rank: 0,
                step: 1,
                fence: 10,
                graph: "decode1".into(),
                staging: staging_for(LinkKind::SameProcess),
            })
            .unwrap();
        match reply {
            Message::Failed { reason, .. } => assert!(reason.contains("aborted"), "{reason}"),
            other => panic!("expected FAILED, got {other:?}"),
        }
    }

    #[test]
    fn transports_refuse_an_out_of_order_actor_list() {
        let placements = placements_same(2);
        let mut thread_actors = actors(&placements, LinkKind::SameProcess, Vec::new());
        thread_actors.swap(0, 1);
        let error = ThreadTransport::spawn(thread_actors).unwrap_err();
        assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");

        let mut wire_actors = actors(&placements, LinkKind::MultiHost, Vec::new());
        wire_actors.swap(0, 1);
        let error = WireTransport::spawn(wire_actors).unwrap_err();
        assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");
    }

    #[test]
    fn wire_reader_resumes_a_fragmented_frame_after_a_timeout() {
        fn one_fragment(split_at: usize) {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let address = listener.local_addr().unwrap();
            let message = Message::HelloAck {
                rank: 1,
                degree: 2,
                layout: layout(),
            };
            let frame = encode_frame(&message).unwrap();
            assert!(split_at < frame.len());
            let mut writer = TcpStream::connect(address).unwrap();
            let (stream, _peer) = listener.accept().unwrap();
            let mut state = WireState::new(stream);
            writer.write_all(&frame[..split_at]).unwrap();
            // TCP may segment the prefix. Wait for at least one actual byte,
            // then let the real reader consume all available bytes: with the
            // suffix withheld, WouldBlock maps to the transport's Timeout.
            while state.frame.len() < split_at {
                state.stream.set_read_timeout(Some(WATCHDOG)).unwrap();
                assert_eq!(state.stream.peek(&mut [0]).unwrap(), 1);
                state.stream.set_nonblocking(true).unwrap();
                let before = state.frame.len();
                assert_eq!(state.read_frame(WATCHDOG), Err(TransportError::Timeout));
                assert!(state.frame.len() > before, "reader lost buffered bytes");
                state.stream.set_nonblocking(false).unwrap();
            }
            assert_eq!(state.frame, frame[..split_at]);
            writer.write_all(&frame[split_at..]).unwrap();
            assert_eq!(state.read_frame(WATCHDOG).unwrap(), message);
        }
        one_fragment(2);
        one_fragment(6);
    }

    #[test]
    fn single_rank_placement_adapts_the_legacy_device_set() {
        let devices = crate::rank::choose_devices(&[5], 1, None).unwrap();
        let placements = RankPlacements::from_device_set(Topology::SingleRank, &devices).unwrap();
        assert_eq!(placements.degree(), 1);
        assert_eq!(placements.host(0).unwrap(), 0);
        assert_eq!(placements.ordinal(0).unwrap(), 5);
        let coordinator = Coordinator::with_placements(
            Topology::SingleRank,
            placements,
            layout(),
            Duration::from_millis(25),
            HarnessTransport::Thread(ThreadTransport::spawn(Vec::new()).unwrap()),
        );
        assert!(matches!(
            coordinator,
            Err(LaunchError::UnsupportedTopology(_))
        ));

        // The legacy constructor must keep the slice-1 refusal even when it is
        // handed a multi-device set: the single-rank path never enters the
        // coordinator, and the error kind does not change.
        let multi = crate::rank::choose_devices(&[0, 1], 2, None).unwrap();
        let coordinator = Coordinator::new(
            Topology::SingleRank,
            multi,
            layout(),
            Duration::from_millis(25),
            HarnessTransport::Thread(ThreadTransport::spawn(Vec::new()).unwrap()),
        );
        assert!(matches!(
            coordinator,
            Err(LaunchError::UnsupportedTopology(_))
        ));
    }
}
