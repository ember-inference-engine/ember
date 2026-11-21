//! The multi-rank launch/transport contract, as a pure state machine.
//!
//!   describes two shapes:
//!
//! * **same-process TP** — N rank threads in one process, one coordinator, shared
//!   host staging, one scheduler/sampling site, graph execution replicated per
//!   rank; and
//! * **multi-host** — rank zero owns the HTTP front, one process/GPU per host, the
//!   step descriptor and per-slot records cross a wire, and tensors or CUDA
//!   addresses never do.
//!
//! This module is the **contract**, not an implementation of either executor. It
//! defines the messages, their ordering, the staging each path may carry, and the
//! failure rule: if any rank fails to answer, the world is poisoned, an ABORT is
//! broadcast, no COMMIT follows a failed READY, no result is published from a
//! partial COMPLETE, and the reported rank is the lowest failing rank (so the
//! failure is deterministic, not arrival order).
//!
//! The coordinator is generic over a [`Transport`]. This module's own transports
//! are the CPU reply scripts in its test block; `crate::rank_launch` adds the
//! executable rank actor, a thread/channel transport for the same-process shape
//! and a TCP-loopback JSON-frame transport for the multi-host shape. There is
//! **no production transport, no CUDA context and no collective**.
//! `crate::rank::package::plan_rank` is the product selection seam; the CLI
//! refuses a selected multi-rank rank after verification until TP-5. See
//!  and
//!  for the explicit non-claims.

use crate::rank::{DeviceSet, LayoutDigest, RankId, RankPlacements, Topology, World};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// A decode/launch step identifier. Strictly increases per coordinator.
pub type StepId = u64;
/// The step's fence. Every rank of a step sees the same value; strictly
/// increases per coordinator.
pub type Fence = u64;

/// Which transport shape a message belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LinkKind {
    /// Shared host memory / channels between rank threads in one process.
    SameProcess,
    /// A framed wire between hosts; only the step descriptor and records cross.
    MultiHost,
}

impl LinkKind {
    pub fn expected_staging(self) -> StagingKind {
        match self {
            LinkKind::SameProcess => StagingKind::SharedHostBytes,
            LinkKind::MultiHost => StagingKind::WireDescriptor,
        }
    }
}

/// The kind tag of [`Staging`], for error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingKind {
    SharedHostBytes,
    WireDescriptor,
}

impl StagingKind {
    pub fn name(self) -> &'static str {
        match self {
            StagingKind::SharedHostBytes => "shared host staging",
            StagingKind::WireDescriptor => "a multi-host wire descriptor",
        }
    }
}

/// What one rank is told about the step it must launch.
///
/// The same-process path shares staged host bytes; the multi-host path sends a
/// descriptor of *counts and names* only. There is deliberately no variant that
/// carries a CUDA address, a pointer or a tensor, so "addresses never cross a
/// rank boundary" is a property of the type, not a convention.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Staging {
    SharedHostBytes { bytes: u64 },
    WireDescriptor { uploads: u64, grammar: bool },
}

impl Staging {
    pub fn kind(&self) -> StagingKind {
        match self {
            Staging::SharedHostBytes { .. } => StagingKind::SharedHostBytes,
            Staging::WireDescriptor { .. } => StagingKind::WireDescriptor,
        }
    }

    pub fn fits(&self, link: LinkKind) -> bool {
        self.kind() == link.expected_staging()
    }
}

/// One lane's completion record. Every rank must return the same values for the
/// same fence/slot before a step is published.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneRecord {
    pub slot: u32,
    pub generation: u32,
    pub consumed: u32,
    pub status: u32,
    pub error_code: u32,
}

/// The per-slot records of one step. Sorted by slot so comparison is stable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepRecords {
    pub lanes: Vec<LaneRecord>,
}

impl StepRecords {
    pub fn new(mut lanes: Vec<LaneRecord>) -> Self {
        lanes.sort_by_key(|lane| lane.slot);
        Self { lanes }
    }

    pub fn empty() -> Self {
        Self { lanes: Vec::new() }
    }

    /// Validate the completed rows before they are compared or published:
    /// slots must be unique and strictly increasing. `new` sorts, so a duplicate
    /// slot remains adjacent and is caught here.
    pub fn validate(&self) -> Result<(), String> {
        for pair in self.lanes.windows(2) {
            if pair[0].slot >= pair[1].slot {
                return Err(format!(
                    "records must have unique, strictly increasing slots ({} then {})",
                    pair[0].slot, pair[1].slot
                ));
            }
        }
        Ok(())
    }
}

/// Every message the contract allows. All variants carry the target rank; the
/// coordinator sends one message per rank and expects one reply per rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Message {
    /// Coordinator -> rank: declare the degree and the rank-zero layout.
    Hello {
        rank: RankId,
        degree: usize,
        layout: LayoutDigest,
    },
    /// Rank -> coordinator: accept the layout/degree or fail the boot.
    HelloAck {
        rank: RankId,
        degree: usize,
        layout: LayoutDigest,
    },
    /// Coordinator -> rank: validate the step without touching CUDA, then stage.
    Prepare {
        rank: RankId,
        step: StepId,
        fence: Fence,
        graph: String,
        staging: Staging,
    },
    /// Rank -> coordinator: the submission passed validation and is staged.
    Ready {
        rank: RankId,
        step: StepId,
        fence: Fence,
    },
    /// Coordinator -> rank: every rank is ready; launch your own graph now.
    Commit {
        rank: RankId,
        step: StepId,
        fence: Fence,
    },
    /// Rank -> coordinator: the step completed; this rank's records.
    Complete {
        rank: RankId,
        step: StepId,
        fence: Fence,
        records: StepRecords,
    },
    /// Coordinator -> rank: stop after the last step and report completion.
    Drain { rank: RankId, step: StepId },
    /// Rank -> coordinator: nothing is in flight.
    Drained { rank: RankId, step: StepId },
    /// Coordinator -> rank: a sibling failed; stop launching.
    Abort { rank: RankId, step: StepId },
    /// Coordinator -> rank: release this rank's resources (only after DRAINED).
    Release { rank: RankId, step: StepId },
    /// Rank -> coordinator: this rank cannot proceed.
    Failed {
        rank: RankId,
        step: Option<StepId>,
        reason: String,
    },
}

impl Message {
    pub fn rank(&self) -> RankId {
        match self {
            Message::Hello { rank, .. }
            | Message::HelloAck { rank, .. }
            | Message::Prepare { rank, .. }
            | Message::Ready { rank, .. }
            | Message::Commit { rank, .. }
            | Message::Complete { rank, .. }
            | Message::Drain { rank, .. }
            | Message::Drained { rank, .. }
            | Message::Abort { rank, .. }
            | Message::Release { rank, .. }
            | Message::Failed { rank, .. } => *rank,
        }
    }

    pub fn step(&self) -> Option<StepId> {
        match self {
            Message::Hello { .. } | Message::HelloAck { .. } | Message::Failed { .. } => None,
            Message::Prepare { step, .. }
            | Message::Ready { step, .. }
            | Message::Commit { step, .. }
            | Message::Complete { step, .. }
            | Message::Drain { step, .. }
            | Message::Drained { step, .. }
            | Message::Abort { step, .. }
            | Message::Release { step, .. } => Some(*step),
        }
    }
}

/// Transport-level refusal. `Protocol` means the message/frame does not match
/// the link's contract; `Wire` means the multi-host codec rejected it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TransportError {
    #[error("timeout")]
    Timeout,
    #[error("closed")]
    Closed,
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("wire: {0}")]
    Wire(String),
}

/// Coordinator outcome. `PartialRank` is the deterministic partial-rank failure;
/// `RankDisagreement` is a same-fence records mismatch (also fail-closed).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LaunchError {
    #[error("unsupported topology: {0}")]
    UnsupportedTopology(String),
    #[error("topology: {0}")]
    Topology(String),
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("rank {rank} failed at step {step}: {reason}")]
    PartialRank {
        rank: RankId,
        step: StepId,
        reason: String,
    },
    #[error("rank {rank} disagreed at step {step}: {reason}")]
    RankDisagreement {
        rank: RankId,
        step: StepId,
        reason: String,
    },
    #[error("world poisoned by rank {rank}: {reason}")]
    Poisoned { rank: RankId, reason: String },
    #[error("transport: {0}")]
    Transport(String),
    #[error("boot refused by rank {rank}: {reason}")]
    BootRefused { rank: RankId, reason: String },
}

impl From<TransportError> for LaunchError {
    fn from(error: TransportError) -> Self {
        match error {
            TransportError::Protocol(reason) => LaunchError::Protocol(reason),
            other => LaunchError::Transport(other.to_string()),
        }
    }
}

/// The coordinator's lifecycle. A refused/poisoned coordinator is terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Boot,
    Idle,
    Preparing,
    Committing,
    Released,
    Refused,
}

/// The only transport surface the coordinator needs. Production has no impl;
/// the test transports below are the CPU model.
pub trait Transport: std::fmt::Debug {
    fn kind(&self) -> LinkKind;
    fn send(&mut self, message: Message) -> Result<(), TransportError>;
    fn recv(&mut self, rank: RankId, timeout: Duration) -> Result<Message, TransportError>;
}

/// The launch coordinator: HELLO/READY/COMMIT/COMPLETE with one outstanding
/// step, an all-ranks gate before COMMIT, and a permanent world poison on any
/// partial failure.
///
/// This is the contract model. It is **not** reachable from `serve`/`infer`;
/// those select and verify a rank with `rank::package::plan_rank`, then refuse
/// execution until rank-aware graph lowering (TP-5) exists.
#[derive(Debug)]
pub struct Coordinator<T: Transport> {
    topology: Topology,
    degree: usize,
    placements: RankPlacements,
    expected_layout: LayoutDigest,
    timeout: Duration,
    transport: T,
    world: World,
    phase: Phase,
    last_fence: Option<Fence>,
    last_step: Option<StepId>,
}

impl<T: Transport> Coordinator<T> {
    /// Compatibility constructor for a global [`DeviceSet`]. It adapts the set
    /// to host-scoped placements: same-process keeps host 0, multi-host puts
    /// rank `r` on host `r`. A multi-host deployment that reuses ordinal 0 on
    /// every host must use [`Self::with_placements`].
    pub fn new(
        topology: Topology,
        devices: DeviceSet,
        expected_layout: LayoutDigest,
        timeout: Duration,
        transport: T,
    ) -> Result<Self, LaunchError> {
        // Keep the slice-1 single-rank refusal first: the legacy constructor
        // must not turn `UnsupportedTopology` into a placement error merely
        // because the caller handed it more than one device.
        if topology == Topology::SingleRank {
            return Err(LaunchError::UnsupportedTopology(
                "the rank coordinator is only for multi-rank topologies; the single-rank path is untouched".into(),
            ));
        }
        let placements = RankPlacements::from_device_set(topology, &devices)
            .map_err(|error| LaunchError::Topology(error.to_string()))?;
        Self::with_placements(topology, placements, expected_layout, timeout, transport)
    }

    /// Construct the coordinator from the host-scoped ownership table. This is
    /// the constructor the launch harness uses; it accepts the normal
    /// multi-host case where every host owns ordinal 0.
    pub fn with_placements(
        topology: Topology,
        placements: RankPlacements,
        expected_layout: LayoutDigest,
        timeout: Duration,
        transport: T,
    ) -> Result<Self, LaunchError> {
        let degree = placements.degree();
        if topology == Topology::SingleRank {
            return Err(LaunchError::UnsupportedTopology(
                "the rank coordinator is only for multi-rank topologies; the single-rank path is untouched".into(),
            ));
        }
        if placements.topology() != topology {
            return Err(LaunchError::Topology(format!(
                "placements describe {:?} but the launch declares {topology:?}",
                placements.topology()
            )));
        }
        if degree < 2 {
            return Err(LaunchError::Topology(format!(
                "a multi-rank topology needs at least 2 device assignments, got {degree}"
            )));
        }
        match topology {
            Topology::SameProcessTp => {}
            Topology::MultiHost { hosts } if hosts == degree => {}
            Topology::MultiHost { hosts } => {
                return Err(LaunchError::Topology(format!(
                "multi-host topology declares {hosts} host(s) but {degree} device placement(s) were assigned"
            )))
            }
            Topology::SingleRank => unreachable!("checked above"),
        }
        let expected = match topology {
            Topology::SameProcessTp => LinkKind::SameProcess,
            Topology::MultiHost { .. } => LinkKind::MultiHost,
            Topology::SingleRank => unreachable!("checked above"),
        };
        if transport.kind() != expected {
            return Err(LaunchError::Topology(format!(
                "topology {topology:?} requires {:?} transport, got {:?}",
                expected,
                transport.kind()
            )));
        }
        let timeout = if timeout.is_zero() {
            Duration::from_secs(120)
        } else {
            timeout
        };
        Ok(Self {
            topology,
            degree,
            placements,
            expected_layout,
            timeout,
            transport,
            world: World::new(),
            phase: Phase::Boot,
            last_fence: None,
            last_step: None,
        })
    }

    /// HELLO every rank and compare its layout with rank zero's before any step.
    /// A disagreement (or a missing/failed rank) refuses at boot, not at launch.
    pub fn hello(&mut self) -> Result<(), LaunchError> {
        if !self.world.admits() {
            return Err(self.poisoned_error());
        }
        if self.phase != Phase::Boot {
            return Err(LaunchError::Protocol(format!(
                "HELLO is only valid at boot (phase {:?})",
                self.phase
            )));
        }
        for rank in 0..self.degree {
            let message = Message::Hello {
                rank,
                degree: self.degree,
                layout: self.expected_layout.clone(),
            };
            if let Err(error) = self.send(message) {
                return Err(self.refuse_boot(rank, error.to_string()));
            }
        }

        let mut failures: Vec<(RankId, String)> = Vec::new();
        for rank in 0..self.degree {
            match self.recv(rank) {
                Ok(Message::HelloAck {
                    rank: got,
                    degree,
                    layout,
                }) => {
                    if got != rank {
                        failures.push((
                            rank,
                            format!("HELLO_ACK came from rank {got}, expected {rank}"),
                        ));
                    } else if degree != self.degree {
                        failures.push((
                            rank,
                            format!(
                                "HELLO_ACK declares degree {degree}, expected {}",
                                self.degree
                            ),
                        ));
                    } else if let Err(error) = self.expected_layout.agree(&layout, 0, rank) {
                        failures.push((rank, error.to_string()));
                    }
                }
                Ok(Message::Failed {
                    rank: got, reason, ..
                }) => failures.push((got, reason)),
                Ok(other) => failures.push((rank, format!("expected HELLO_ACK, got {other:?}"))),
                Err(error) => failures.push((rank, error.to_string())),
            }
        }
        if !failures.is_empty() {
            let (rank, reason) = lowest(failures);
            return Err(self.refuse_boot(rank, reason));
        }
        self.phase = Phase::Idle;
        Ok(())
    }

    /// One coordinated step. PREPARE every rank; only if every rank is READY
    /// send COMMIT; publish only if every rank's records agree.
    pub fn step(
        &mut self,
        step: StepId,
        fence: Fence,
        graph: impl Into<String>,
        staging: Staging,
    ) -> Result<StepRecords, LaunchError> {
        if !self.world.admits() {
            return Err(self.poisoned_error());
        }
        if self.phase != Phase::Idle {
            return Err(LaunchError::Protocol(format!(
                "a step requires phase Idle, got {:?}",
                self.phase
            )));
        }
        if let Some(last) = self.last_fence {
            if fence <= last {
                return Err(LaunchError::Protocol(format!(
                    "fence {fence} must be greater than the last fence {last}"
                )));
            }
        }
        if let Some(last) = self.last_step {
            if step <= last {
                return Err(LaunchError::Protocol(format!(
                    "step {step} must be greater than the last step {last}"
                )));
            }
        }
        if !staging.fits(self.transport.kind()) {
            return Err(LaunchError::Protocol(format!(
                "{:?} transport cannot carry {}",
                self.transport.kind(),
                staging.kind().name()
            )));
        }

        let graph = graph.into();
        self.phase = Phase::Preparing;
        for rank in 0..self.degree {
            let message = Message::Prepare {
                rank,
                step,
                fence,
                graph: graph.clone(),
                staging: staging.clone(),
            };
            if let Err(error) = self.send(message) {
                return Err(self.fail_step(step, vec![(rank, error.to_string())]));
            }
        }

        let mut failures: Vec<(RankId, String)> = Vec::new();
        for rank in 0..self.degree {
            match self.recv(rank) {
                Ok(Message::Ready {
                    rank: got,
                    step: got_step,
                    fence: got_fence,
                }) => {
                    if got != rank {
                        failures
                            .push((rank, format!("READY came from rank {got}, expected {rank}")));
                    } else if got_step != step {
                        failures.push((rank, format!("READY step {got_step}, expected {step}")));
                    } else if got_fence != fence {
                        failures.push((rank, format!("READY fence {got_fence}, expected {fence}")));
                    }
                }
                Ok(Message::Failed {
                    rank: got, reason, ..
                }) => failures.push((got, reason)),
                Ok(other) => failures.push((rank, format!("expected READY, got {other:?}"))),
                Err(error) => failures.push((rank, error.to_string())),
            }
        }
        if !failures.is_empty() {
            return Err(self.fail_step(step, failures));
        }

        self.phase = Phase::Committing;
        for rank in 0..self.degree {
            let message = Message::Commit { rank, step, fence };
            if let Err(error) = self.send(message) {
                return Err(self.fail_step(step, vec![(rank, error.to_string())]));
            }
        }

        let mut reference: Option<StepRecords> = None;
        let mut reference_rank = 0usize;
        let mut failures: Vec<(RankId, String)> = Vec::new();
        let mut disagreements: Vec<(RankId, String)> = Vec::new();
        for rank in 0..self.degree {
            match self.recv(rank) {
                Ok(Message::Complete {
                    rank: got,
                    step: got_step,
                    fence: got_fence,
                    records,
                }) => {
                    if got != rank {
                        failures.push((
                            rank,
                            format!("COMPLETE came from rank {got}, expected {rank}"),
                        ));
                    } else if got_step != step || got_fence != fence {
                        failures.push((
                            rank,
                            format!(
                                "COMPLETE step/fence {got_step}/{got_fence}, expected {step}/{fence}"
                            ),
                        ));
                    } else if let Err(reason) = records.validate() {
                        failures.push((rank, format!("malformed COMPLETE records: {reason}")));
                    } else if let Some(first) = &reference {
                        if *first != records {
                            disagreements.push((
                                rank,
                                format!(
                                    "per-slot records differ from rank {reference_rank}: {}",
                                    first_record_difference(first, &records)
                                        .unwrap_or_else(|| "records differ".into())
                                ),
                            ));
                        }
                    } else {
                        reference = Some(records);
                        reference_rank = rank;
                    }
                }
                Ok(Message::Failed {
                    rank: got, reason, ..
                }) => failures.push((got, reason)),
                Ok(other) => failures.push((rank, format!("expected COMPLETE, got {other:?}"))),
                Err(error) => failures.push((rank, error.to_string())),
            }
        }
        if !failures.is_empty() {
            return Err(self.fail_step(step, failures));
        }
        if !disagreements.is_empty() {
            let (rank, reason) = lowest(disagreements);
            self.world.on_rank_error(rank, reason.clone());
            self.phase = Phase::Refused;
            self.abort(step);
            return Err(LaunchError::RankDisagreement { rank, step, reason });
        }
        let records = reference
            .ok_or_else(|| LaunchError::Protocol("no rank produced COMPLETE records".into()))?;
        self.phase = Phase::Idle;
        self.last_fence = Some(fence);
        self.last_step = Some(step);
        Ok(records)
    }

    /// DRAIN every rank, then RELEASE. A poisoned world refuses to drain; the
    /// caller leaves the transport/owner leaked rather than freeing memory the
    /// GPU may still reference.
    pub fn drain(&mut self) -> Result<(), LaunchError> {
        if !self.world.admits() {
            return Err(self.poisoned_error());
        }
        if self.phase != Phase::Idle {
            return Err(LaunchError::Protocol(format!(
                "DRAIN requires phase Idle, got {:?}",
                self.phase
            )));
        }
        let step = self.last_step.unwrap_or(0);
        for rank in 0..self.degree {
            if let Err(error) = self.send(Message::Drain { rank, step }) {
                return Err(self.fail_step(step, vec![(rank, error.to_string())]));
            }
        }

        let mut failures: Vec<(RankId, String)> = Vec::new();
        for rank in 0..self.degree {
            match self.recv(rank) {
                Ok(Message::Drained {
                    rank: got,
                    step: got_step,
                }) => {
                    if got != rank || got_step != step {
                        failures.push((
                            rank,
                            format!(
                                "DRAINED from rank {got} at step {got_step}, expected {rank}/{step}"
                            ),
                        ));
                    }
                }
                Ok(Message::Failed {
                    rank: got, reason, ..
                }) => failures.push((got, reason)),
                Ok(other) => failures.push((rank, format!("expected DRAINED, got {other:?}"))),
                Err(error) => failures.push((rank, error.to_string())),
            }
        }
        if !failures.is_empty() {
            return Err(self.fail_step(step, failures));
        }

        for rank in 0..self.degree {
            if let Err(error) = self.send(Message::Release { rank, step }) {
                return Err(self.fail_step(step, vec![(rank, error.to_string())]));
            }
        }
        self.phase = Phase::Released;
        Ok(())
    }

    /// Record an external rank failure (e.g. a rank thread panicked). Poison is
    /// permanent and idempotent.
    pub fn on_rank_error(&mut self, rank: RankId, reason: impl Into<String>) {
        self.world.on_rank_error(rank, reason);
        self.phase = Phase::Refused;
    }

    pub fn topology(&self) -> Topology {
        self.topology
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The host-scoped ownership table for this launch.
    pub fn placements(&self) -> &RankPlacements {
        &self.placements
    }

    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn last_fence(&self) -> Option<Fence> {
        self.last_fence
    }

    pub fn last_step(&self) -> Option<StepId> {
        self.last_step
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    fn send(&mut self, message: Message) -> Result<(), LaunchError> {
        self.transport.send(message).map_err(LaunchError::from)
    }

    fn recv(&mut self, rank: RankId) -> Result<Message, TransportError> {
        self.transport.recv(rank, self.timeout)
    }

    fn poisoned_error(&self) -> LaunchError {
        match self.world.poisoned_by() {
            Some((rank, reason)) => LaunchError::Poisoned {
                rank,
                reason: reason.to_string(),
            },
            None => LaunchError::Protocol("world is healthy but poisoned_error was called".into()),
        }
    }

    fn refuse_boot(&mut self, rank: RankId, reason: String) -> LaunchError {
        self.world.on_rank_error(rank, reason.clone());
        self.phase = Phase::Refused;
        self.abort(0);
        LaunchError::BootRefused { rank, reason }
    }

    fn fail_step(&mut self, step: StepId, failures: Vec<(RankId, String)>) -> LaunchError {
        let (rank, reason) = lowest(failures);
        self.world.on_rank_error(rank, reason.clone());
        self.phase = Phase::Refused;
        self.abort(step);
        LaunchError::PartialRank { rank, step, reason }
    }

    fn abort(&mut self, step: StepId) {
        for rank in 0..self.degree {
            let _ = self.transport.send(Message::Abort { rank, step });
        }
    }
}

fn lowest(mut failures: Vec<(RankId, String)>) -> (RankId, String) {
    failures.sort_by_key(|(rank, _)| *rank);
    failures
        .into_iter()
        .next()
        .unwrap_or((0, "unknown failure".into()))
}

/// The first per-slot difference between two COMPLETE record sets, mirroring
/// the rank simulator's `_record_difference`. `None` when equal; a slot
/// present on only one side is reported as a missing-slot difference, with the
/// record-count clause prefixed only when the two lane counts really differ.
pub(crate) fn first_record_difference(
    reference: &StepRecords,
    other: &StepRecords,
) -> Option<String> {
    let (mut i, mut j) = (0, 0);
    while i < reference.lanes.len() && j < other.lanes.len() {
        let (left, right) = (&reference.lanes[i], &other.lanes[j]);
        match left.slot.cmp(&right.slot) {
            std::cmp::Ordering::Equal => {
                let fields = lane_field_differences(left, right);
                if !fields.is_empty() {
                    return Some(format!(
                        "slot {} differs ({})",
                        left.slot,
                        fields.join(", ")
                    ));
                }
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                return Some(slot_only_difference(
                    reference,
                    other,
                    left.slot,
                    "reference",
                ));
            }
            std::cmp::Ordering::Greater => {
                return Some(slot_only_difference(reference, other, right.slot, "other"));
            }
        }
    }
    if let Some(lane) = reference.lanes.get(i) {
        return Some(slot_only_difference(
            reference,
            other,
            lane.slot,
            "reference",
        ));
    }
    if let Some(lane) = other.lanes.get(j) {
        return Some(slot_only_difference(reference, other, lane.slot, "other"));
    }
    None
}

/// `slot N present only in <side>`, prefixed with the count-difference
/// clause only when the two record sets really disagree on lane count.
fn slot_only_difference(
    reference: &StepRecords,
    other: &StepRecords,
    slot: u32,
    side: &str,
) -> String {
    let mut message = String::new();
    if reference.lanes.len() != other.lanes.len() {
        message.push_str(&format!(
            "record count differs ({} != {}); ",
            reference.lanes.len(),
            other.lanes.len()
        ));
    }
    message.push_str(&format!("slot {slot} present only in {side}"));
    message
}

/// The differing-field descriptions (`generation 1!=2` style) of two lanes at
/// the same slot. Empty when the lanes are equal.
fn lane_field_differences(left: &LaneRecord, right: &LaneRecord) -> Vec<String> {
    let mut fields = Vec::new();
    for (name, a, b) in [
        ("generation", left.generation, right.generation),
        ("consumed", left.consumed, right.consumed),
        ("status", left.status, right.status),
        ("error_code", left.error_code, right.error_code),
    ] {
        if a != b {
            fields.push(format!("{name} {a}!={b}"));
        }
    }
    fields
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{Backing, Directory, Footer, GraphRow, SchedulerBuffer, SchedulerLayout};
    use crate::rank::choose_devices;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread::{self, JoinHandle};

    // ---------------------------------------------------------- fixtures

    fn test_layout(kind: u64) -> LayoutDigest {
        let directory = Directory {
            magic: vec![0x0c, 0],
            reservations: Vec::new(),
            context: Default::default(),
            scheduler: Some(SchedulerLayout {
                abi_version: 1,
                concurrency: 4,
                state_pool_bytes: 1024,
                buffers: vec![SchedulerBuffer {
                    name: "page_tables".into(),
                    capacity: 64,
                    dtype: "u32".into(),
                    shape: vec![16],
                    layout: Vec::new(),
                    backing: Backing::Other {
                        name: String::new(),
                        extra: Vec::new(),
                    },
                }],
                graphs: Vec::new(),
                tuning_graphs: Vec::new(),
            }),
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: vec![GraphRow {
                name: "decode1".into(),
                kind,
                flags: None,
                file: String::new(),
                non_edge_records: 11,
                edge_records: 22,
                kernel_ids: Vec::new(),
            }],
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        LayoutDigest::from_directory(&directory).unwrap()
    }

    fn records() -> StepRecords {
        StepRecords::new(vec![
            LaneRecord {
                slot: 0,
                generation: 1,
                consumed: 4,
                status: 0,
                error_code: 0,
            },
            LaneRecord {
                slot: 1,
                generation: 1,
                consumed: 7,
                status: 0,
                error_code: 0,
            },
        ])
    }

    fn other_records() -> StepRecords {
        let mut records = records();
        records.lanes[1].consumed = 8;
        records
    }

    fn devices(n: usize) -> DeviceSet {
        let visible: Vec<i32> = (0..n as i32).collect();
        choose_devices(&visible, n, None).unwrap()
    }

    // ------------------------------------------------ CPU test transports

    #[derive(Clone, Debug)]
    enum Behavior {
        Normal,
        FailHello(String),
        WrongDegree,
        LayoutMismatch,
        FailPrepare(String),
        SilentPrepare,
        WrongRank,
        WrongStep,
        ExtraReady,
        EarlyComplete,
        FailCommit(String),
        FailComplete(String),
        SilentComplete,
        WrongRecords(StepRecords),
        FailDrain(String),
    }

    #[derive(Clone, Debug)]
    struct Script {
        behavior: Behavior,
        records: StepRecords,
    }

    impl Script {
        fn normal(records: StepRecords) -> Self {
            Self {
                behavior: Behavior::Normal,
                records,
            }
        }

        fn with(behavior: Behavior, records: StepRecords) -> Self {
            Self { behavior, records }
        }
    }

    enum Frame {
        Direct(Message),
        Wire(Vec<u8>),
    }

    #[derive(Debug)]
    struct ThreadTransport {
        kind: LinkKind,
        senders: Vec<Sender<Frame>>,
        receivers: Vec<Receiver<Frame>>,
        handles: Option<Vec<JoinHandle<()>>>,
        sent: Vec<Vec<Message>>,
    }

    impl ThreadTransport {
        fn new(kind: LinkKind, layout: LayoutDigest, scripts: Vec<Script>) -> Self {
            let degree = scripts.len();
            let mut senders = Vec::new();
            let mut receivers = Vec::new();
            let mut handles = Vec::new();
            for (rank, script) in scripts.into_iter().enumerate() {
                let (rtx, rrx) = mpsc::channel();
                let (ctx, crx) = mpsc::channel();
                senders.push(rtx);
                receivers.push(crx);
                let layout = layout.clone();
                let wire = kind == LinkKind::MultiHost;
                handles.push(thread::spawn(move || {
                    rank_loop(rank, degree, wire, layout, script, rrx, ctx)
                }));
            }
            Self {
                kind,
                senders,
                receivers,
                handles: Some(handles),
                sent: vec![vec![]; degree],
            }
        }

        fn sent(&self, rank: RankId) -> &[Message] {
            &self.sent[rank]
        }
    }

    impl Transport for ThreadTransport {
        fn kind(&self) -> LinkKind {
            self.kind
        }

        fn send(&mut self, message: Message) -> Result<(), TransportError> {
            let rank = message.rank();
            if rank >= self.senders.len() {
                return Err(TransportError::Protocol(format!(
                    "message targets rank {rank}, but this world has {} ranks",
                    self.senders.len()
                )));
            }
            if let Message::Prepare { staging, .. } = &message {
                if !staging.fits(self.kind) {
                    return Err(match self.kind {
                        LinkKind::SameProcess => TransportError::Protocol(format!(
                            "same-process rank cannot carry {}",
                            staging.kind().name()
                        )),
                        LinkKind::MultiHost => TransportError::Wire(format!(
                            "multi-host wire cannot carry {}",
                            staging.kind().name()
                        )),
                    });
                }
            }
            self.sent[rank].push(message.clone());
            let frame = encode(self.kind, message)?;
            self.senders[rank]
                .send(frame)
                .map_err(|_| TransportError::Closed)
        }

        fn recv(&mut self, rank: RankId, timeout: Duration) -> Result<Message, TransportError> {
            let frame =
                self.receivers[rank]
                    .recv_timeout(timeout)
                    .map_err(|error| match error {
                        mpsc::RecvTimeoutError::Timeout => TransportError::Timeout,
                        mpsc::RecvTimeoutError::Disconnected => TransportError::Closed,
                    })?;
            let message = decode(self.kind, frame)?;
            if message.rank() != rank {
                return Err(TransportError::Protocol(format!(
                    "a message for rank {} arrived on rank {rank}'s link",
                    message.rank()
                )));
            }
            Ok(message)
        }
    }

    impl Drop for ThreadTransport {
        fn drop(&mut self) {
            for (rank, sender) in self.senders.iter().enumerate() {
                let message = Message::Release { rank, step: 0 };
                if let Ok(frame) = encode(self.kind, message) {
                    let _ = sender.send(frame);
                }
            }
            if let Some(handles) = self.handles.take() {
                for handle in handles {
                    let _ = handle.join();
                }
            }
        }
    }

    fn encode(kind: LinkKind, message: Message) -> Result<Frame, TransportError> {
        match kind {
            LinkKind::SameProcess => Ok(Frame::Direct(message)),
            LinkKind::MultiHost => serde_json::to_vec(&message)
                .map(Frame::Wire)
                .map_err(|error| TransportError::Wire(error.to_string())),
        }
    }

    fn decode(kind: LinkKind, frame: Frame) -> Result<Message, TransportError> {
        match (kind, frame) {
            (LinkKind::SameProcess, Frame::Direct(message)) => Ok(message),
            (LinkKind::MultiHost, Frame::Wire(bytes)) => serde_json::from_slice(&bytes)
                .map_err(|error| TransportError::Wire(error.to_string())),
            _ => Err(TransportError::Protocol(
                "frame kind does not match the transport kind".into(),
            )),
        }
    }

    fn send_frame(tx: &Sender<Frame>, wire: bool, message: Message) {
        let frame = if wire {
            Frame::Wire(serde_json::to_vec(&message).expect("wire encode"))
        } else {
            Frame::Direct(message)
        };
        let _ = tx.send(frame);
    }

    fn send_failed(
        tx: &Sender<Frame>,
        wire: bool,
        rank: RankId,
        step: Option<StepId>,
        reason: impl Into<String>,
    ) {
        send_frame(
            tx,
            wire,
            Message::Failed {
                rank,
                step,
                reason: reason.into(),
            },
        );
    }

    fn decode_frame(wire: bool, frame: Frame) -> Result<Message, String> {
        match (wire, frame) {
            (false, Frame::Direct(message)) => Ok(message),
            (true, Frame::Wire(bytes)) => {
                serde_json::from_slice(&bytes).map_err(|error| error.to_string())
            }
            _ => Err("frame kind does not match the rank loop".into()),
        }
    }

    fn rank_loop(
        rank: RankId,
        degree: usize,
        wire: bool,
        layout: LayoutDigest,
        script: Script,
        rx: Receiver<Frame>,
        tx: Sender<Frame>,
    ) {
        while let Ok(frame) = rx.recv() {
            let message = match decode_frame(wire, frame) {
                Ok(message) => message,
                Err(reason) => {
                    send_failed(&tx, wire, rank, None, reason);
                    break;
                }
            };
            match message {
                Message::Hello { rank: got, .. } => {
                    if got != rank {
                        send_failed(
                            &tx,
                            wire,
                            rank,
                            None,
                            format!("HELLO for rank {got} arrived on rank {rank}"),
                        );
                        continue;
                    }
                    match &script.behavior {
                        Behavior::FailHello(reason) => {
                            send_failed(&tx, wire, rank, None, reason.clone())
                        }
                        Behavior::WrongDegree => send_frame(
                            &tx,
                            wire,
                            Message::HelloAck {
                                rank,
                                degree: degree + 1,
                                layout: layout.clone(),
                            },
                        ),
                        Behavior::LayoutMismatch => {
                            let mut layout = layout.clone();
                            if let Some(graph) = layout.graphs.first_mut() {
                                graph.kind += 1;
                            }
                            send_frame(
                                &tx,
                                wire,
                                Message::HelloAck {
                                    rank,
                                    degree,
                                    layout,
                                },
                            );
                        }
                        _ => send_frame(
                            &tx,
                            wire,
                            Message::HelloAck {
                                rank,
                                degree,
                                layout: layout.clone(),
                            },
                        ),
                    }
                }
                Message::Prepare {
                    rank: got,
                    step,
                    fence,
                    ..
                } => {
                    if got != rank {
                        send_failed(
                            &tx,
                            wire,
                            rank,
                            Some(step),
                            format!("PREPARE for rank {got} arrived on rank {rank}"),
                        );
                        continue;
                    }
                    match &script.behavior {
                        Behavior::FailPrepare(reason) => {
                            send_failed(&tx, wire, rank, Some(step), reason.clone())
                        }
                        Behavior::SilentPrepare => {}
                        Behavior::WrongRank => send_frame(
                            &tx,
                            wire,
                            Message::Ready {
                                rank: rank + 1,
                                step,
                                fence,
                            },
                        ),
                        Behavior::WrongStep => send_frame(
                            &tx,
                            wire,
                            Message::Ready {
                                rank,
                                step: step + 1,
                                fence,
                            },
                        ),
                        Behavior::ExtraReady => {
                            send_frame(&tx, wire, Message::Ready { rank, step, fence });
                            send_frame(&tx, wire, Message::Ready { rank, step, fence });
                        }
                        Behavior::EarlyComplete => send_frame(
                            &tx,
                            wire,
                            Message::Complete {
                                rank,
                                step,
                                fence,
                                records: script.records.clone(),
                            },
                        ),
                        _ => send_frame(&tx, wire, Message::Ready { rank, step, fence }),
                    }
                }
                Message::Commit {
                    rank: got,
                    step,
                    fence,
                } => {
                    if got != rank {
                        send_failed(
                            &tx,
                            wire,
                            rank,
                            Some(step),
                            format!("COMMIT for rank {got} arrived on rank {rank}"),
                        );
                        continue;
                    }
                    match &script.behavior {
                        Behavior::FailCommit(reason) | Behavior::FailComplete(reason) => {
                            send_failed(&tx, wire, rank, Some(step), reason.clone())
                        }
                        Behavior::SilentComplete => {}
                        Behavior::WrongRecords(records) => send_frame(
                            &tx,
                            wire,
                            Message::Complete {
                                rank,
                                step,
                                fence,
                                records: records.clone(),
                            },
                        ),
                        _ => send_frame(
                            &tx,
                            wire,
                            Message::Complete {
                                rank,
                                step,
                                fence,
                                records: script.records.clone(),
                            },
                        ),
                    }
                }
                Message::Drain { rank: got, step } => {
                    if got != rank {
                        send_failed(
                            &tx,
                            wire,
                            rank,
                            Some(step),
                            format!("DRAIN for rank {got} arrived on rank {rank}"),
                        );
                        continue;
                    }
                    match &script.behavior {
                        Behavior::FailDrain(reason) => {
                            send_failed(&tx, wire, rank, Some(step), reason.clone())
                        }
                        _ => send_frame(&tx, wire, Message::Drained { rank, step }),
                    }
                }
                Message::Abort { .. } | Message::Release { .. } => break,
                _ => {}
            }
        }
    }

    fn coordinator(kind: LinkKind, scripts: Vec<Script>) -> Coordinator<ThreadTransport> {
        let layout = test_layout(1);
        let degree = scripts.len();
        let topology = match kind {
            LinkKind::SameProcess => Topology::SameProcessTp,
            LinkKind::MultiHost => Topology::MultiHost { hosts: degree },
        };
        let transport = ThreadTransport::new(kind, layout.clone(), scripts);
        Coordinator::new(
            topology,
            devices(degree),
            layout,
            Duration::from_millis(25),
            transport,
        )
        .expect("coordinator config")
    }

    fn staging(kind: LinkKind) -> Staging {
        match kind {
            LinkKind::SameProcess => Staging::SharedHostBytes { bytes: 4096 },
            LinkKind::MultiHost => Staging::WireDescriptor {
                uploads: 4,
                grammar: true,
            },
        }
    }

    fn assert_happy(kind: LinkKind) {
        let records = records();
        let mut coordinator = coordinator(
            kind,
            vec![
                Script::normal(records.clone()),
                Script::normal(records.clone()),
            ],
        );
        coordinator.hello().expect("layout agrees");
        let got = coordinator
            .step(1, 10, "decode1", staging(kind))
            .expect("all ranks ready, then complete");
        assert_eq!(got, records);
        assert_eq!(coordinator.phase(), Phase::Idle);
        assert_eq!(coordinator.last_fence(), Some(10));
        assert_eq!(coordinator.last_step(), Some(1));
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(sent.iter().any(|m| matches!(m, Message::Prepare { .. })));
            assert!(sent.iter().any(|m| matches!(m, Message::Commit { .. })));
            assert!(!sent.iter().any(|m| matches!(m, Message::Drain { .. })));
        }
        coordinator.drain().expect("drain after a completed step");
        assert_eq!(coordinator.phase(), Phase::Released);
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(sent.iter().any(|m| matches!(m, Message::Drain { .. })));
        }
    }

    // ---------------------------------------------------------- tests

    #[test]
    fn same_process_path_reaches_commit_and_agrees_records() {
        assert_happy(LinkKind::SameProcess);
    }

    #[test]
    fn multi_host_path_reaches_commit_and_agrees_records() {
        assert_happy(LinkKind::MultiHost);
    }

    #[test]
    fn same_process_refuses_a_wire_descriptor_before_prepare() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![Script::normal(records.clone()), Script::normal(records)],
        );
        coordinator.hello().unwrap();
        let before: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        assert!(matches!(error, LaunchError::Protocol(_)), "{error:?}");
        let after: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        assert_eq!(before, after, "a staging mismatch must not send PREPARE");
    }

    #[test]
    fn multi_host_refuses_shared_host_staging_before_prepare() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![Script::normal(records.clone()), Script::normal(records)],
        );
        coordinator.hello().unwrap();
        let before: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        assert!(matches!(error, LaunchError::Protocol(_)), "{error:?}");
        let after: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        assert_eq!(before, after, "a staging mismatch must not send PREPARE");
    }

    #[test]
    fn partial_ready_failure_sends_no_commit_and_poisons() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::FailPrepare("refused".into()), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, step, .. } => {
                assert_eq!(rank, 1);
                assert_eq!(step, 1);
            }
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert_eq!(coordinator.phase(), Phase::Refused);
        assert!(!coordinator.world().admits());
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(
                !sent.iter().any(|m| matches!(m, Message::Commit { .. })),
                "no rank may receive COMMIT after a failed READY"
            );
            assert!(
                sent.iter().any(|m| matches!(m, Message::Abort { .. })),
                "peers are aborted"
            );
        }
        let step_error = coordinator
            .step(2, 11, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        assert!(
            matches!(step_error, LaunchError::Poisoned { rank: 1, .. }),
            "{step_error:?}"
        );
        let drain_before: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        let drain_error = coordinator.drain().unwrap_err();
        assert!(
            matches!(drain_error, LaunchError::Poisoned { rank: 1, .. }),
            "{drain_error:?}"
        );
        let drain_after: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        assert_eq!(
            drain_before, drain_after,
            "DRAIN sends nothing after poison"
        );
    }

    #[test]
    fn partial_complete_failure_does_not_publish_or_drain() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::FailComplete("device lost".into()), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(
                sent.iter().any(|m| matches!(m, Message::Commit { .. })),
                "COMMIT was sent before the complete failure"
            );
            assert!(
                !sent.iter().any(|m| matches!(m, Message::Drain { .. })),
                "a failed step is never drained"
            );
        }
        assert_eq!(coordinator.phase(), Phase::Refused);
    }

    #[test]
    fn commit_failure_does_not_publish_or_drain() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::FailCommit("commit refused".into()), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
        for rank in 0..2 {
            assert!(
                !coordinator
                    .transport()
                    .sent(rank)
                    .iter()
                    .any(|m| matches!(m, Message::Drain { .. })),
                "a failed COMMIT is never drained"
            );
        }
    }

    #[test]
    fn silent_complete_is_a_partial_failure() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::SilentComplete, records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
        assert_eq!(coordinator.phase(), Phase::Refused);
    }

    #[test]
    fn wrong_step_in_a_ready_is_a_partial_failure_before_commit() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongStep, records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        for rank in 0..2 {
            assert!(
                !coordinator
                    .transport()
                    .sent(rank)
                    .iter()
                    .any(|m| matches!(m, Message::Commit { .. })),
                "no COMMIT after a wrong-step READY"
            );
        }
    }

    #[test]
    fn duplicate_ready_is_rejected_at_complete_before_publish() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::ExtraReady, records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
    }

    #[test]
    fn complete_before_ready_is_rejected_before_commit() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::EarlyComplete, records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        for rank in 0..2 {
            assert!(
                !coordinator
                    .transport()
                    .sent(rank)
                    .iter()
                    .any(|m| matches!(m, Message::Commit { .. })),
                "no COMMIT after an unsolicited COMPLETE"
            );
        }
    }

    #[test]
    fn malformed_complete_records_are_refused_before_publish() {
        let agreed = records();
        let duplicate = StepRecords {
            lanes: vec![
                LaneRecord {
                    slot: 0,
                    generation: 1,
                    consumed: 1,
                    status: 0,
                    error_code: 0,
                },
                LaneRecord {
                    slot: 0,
                    generation: 1,
                    consumed: 2,
                    status: 0,
                    error_code: 0,
                },
            ],
        };
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(agreed),
                Script::with(Behavior::WrongRecords(duplicate), records()),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
    }

    #[test]
    fn three_rank_disagreement_reports_the_lowest_differing_rank() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongRecords(other_records()), records.clone()),
                Script::with(Behavior::WrongRecords(other_records()), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::RankDisagreement { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected RankDisagreement, got {other:?}"),
        }
    }

    #[test]
    fn partial_ready_failure_is_deterministic_by_lowest_rank() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::with(Behavior::SilentPrepare, records.clone()),
                Script::normal(records.clone()),
                Script::with(Behavior::FailPrepare("late refusal".into()), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(3, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => {
                assert_eq!(rank, 0, "the lowest failing rank wins, not the first reply")
            }
            other => panic!("expected PartialRank, got {other:?}"),
        }
    }

    #[test]
    fn layout_disagreement_refuses_at_boot_with_zero_launches() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::LayoutMismatch, records),
            ],
        );
        let error = coordinator.hello().unwrap_err();
        match error {
            LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected BootRefused, got {other:?}"),
        }
        assert_eq!(coordinator.phase(), Phase::Refused);
        assert!(!coordinator.world().admits());
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(sent.iter().any(|m| matches!(m, Message::Hello { .. })));
            assert!(
                !sent.iter().any(|m| matches!(m, Message::Prepare { .. })),
                "layout disagreement must not launch"
            );
            assert!(
                sent.iter().any(|m| matches!(m, Message::Abort { .. })),
                "a boot layout disagreement broadcasts ABORT"
            );
        }
    }

    #[test]
    fn records_disagreement_poisons_before_publish() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongRecords(other_records()), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::RankDisagreement { rank, reason, .. } => {
                assert_eq!(rank, 1);
                assert!(
                    reason.contains("slot 1") && reason.contains("consumed"),
                    "reason must name the first differing slot/field: {reason}"
                );
            }
            other => panic!("expected RankDisagreement, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
        assert_eq!(coordinator.phase(), Phase::Refused);
        let error = coordinator
            .step(
                2,
                11,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        assert!(matches!(error, LaunchError::Poisoned { .. }), "{error:?}");
    }

    #[test]
    fn records_disagreement_reason_names_the_first_differing_lane_only() {
        let records = records();
        let mut other = records.clone();
        other.lanes[0].error_code = 9;
        other.lanes[1].status = 3;
        assert_eq!(
            first_record_difference(&records, &other).as_deref(),
            Some("slot 0 differs (error_code 0!=9)")
        );

        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongRecords(other), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::RankDisagreement { reason, .. } => {
                assert!(
                    reason.contains("slot 0") && reason.contains("error_code"),
                    "reason must name the first differing slot/field: {reason}"
                );
                assert!(
                    !reason.contains("slot 1"),
                    "reason must be first-only: {reason}"
                );
            }
            other => panic!("expected RankDisagreement, got {other:?}"),
        }
    }

    #[test]
    fn records_disagreement_reason_names_a_missing_slot() {
        let records = records();
        let mut extra = records.clone();
        extra.lanes.push(LaneRecord {
            slot: 5,
            generation: 1,
            consumed: 1,
            status: 0,
            error_code: 0,
        });
        assert_eq!(
            first_record_difference(&records, &extra).as_deref(),
            Some("record count differs (2 != 3); slot 5 present only in other")
        );

        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongRecords(extra), records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap_err();
        match error {
            LaunchError::RankDisagreement { reason, .. } => assert_eq!(
                reason,
                "per-slot records differ from rank 0: record count differs (2 != 3); slot 5 present only in other"
            ),
            other => panic!("expected RankDisagreement, got {other:?}"),
        }
    }

    #[test]
    fn records_disagreement_reason_distinguishes_a_slot_set_mismatch_from_a_count_mismatch() {
        let records = records();
        // Equal lane counts, different slot ids: the count clause must not
        // appear (2 == 2 would be a false statement).
        let mut other = records.clone();
        other.lanes[1].slot = 2;
        assert_eq!(
            first_record_difference(&records, &other).as_deref(),
            Some("slot 1 present only in reference")
        );
        assert_eq!(
            first_record_difference(&other, &records).as_deref(),
            Some("slot 1 present only in other")
        );

        // Unequal lane counts keep the count clause alongside the slot.
        let mut fewer = records.clone();
        fewer.lanes.pop();
        assert_eq!(
            first_record_difference(&records, &fewer).as_deref(),
            Some("record count differs (2 != 1); slot 1 present only in reference")
        );
    }

    #[test]
    fn wrong_rank_in_a_ready_is_a_partial_failure_of_the_expected_rank() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongRank, records),
            ],
        );
        coordinator.hello().unwrap();
        let error = coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
    }

    #[test]
    fn fences_must_strictly_increase_and_a_bad_fence_sends_nothing() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![Script::normal(records.clone()), Script::normal(records)],
        );
        coordinator.hello().unwrap();
        coordinator
            .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap();
        let before: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        let error = coordinator
            .step(2, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
            .unwrap_err();
        assert!(matches!(error, LaunchError::Protocol(_)), "{error:?}");
        let after: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        assert_eq!(before, after);
    }

    #[test]
    fn drain_after_poison_sends_nothing() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![Script::normal(records.clone()), Script::normal(records)],
        );
        coordinator.hello().unwrap();
        coordinator.on_rank_error(0, "external");
        let before: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        let error = coordinator.drain().unwrap_err();
        assert!(
            matches!(error, LaunchError::Poisoned { rank: 0, .. }),
            "{error:?}"
        );
        let after: usize = (0..2)
            .map(|rank| coordinator.transport().sent(rank).len())
            .sum();
        assert_eq!(before, after);
    }

    #[test]
    fn hello_degree_mismatch_refuses_the_boot() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::WrongDegree, records),
            ],
        );
        let error = coordinator.hello().unwrap_err();
        match error {
            LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected BootRefused, got {other:?}"),
        }
    }

    #[test]
    fn hello_failure_refuses_boot_before_any_prepare() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::SameProcess,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::FailHello("layout unavailable".into()), records),
            ],
        );
        let error = coordinator.hello().unwrap_err();
        match error {
            LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected BootRefused, got {other:?}"),
        }
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(
                !sent.iter().any(|m| matches!(m, Message::Prepare { .. })),
                "a failed HELLO must not prepare a step"
            );
            assert!(
                sent.iter().any(|m| matches!(m, Message::Abort { .. })),
                "a failed HELLO broadcasts ABORT"
            );
        }
    }

    #[test]
    fn drain_failure_poisons_and_sends_no_release() {
        let records = records();
        let mut coordinator = coordinator(
            LinkKind::MultiHost,
            vec![
                Script::normal(records.clone()),
                Script::with(Behavior::FailDrain("cannot drain".into()), records),
            ],
        );
        coordinator.hello().unwrap();
        coordinator
            .step(
                1,
                10,
                "decode1",
                Staging::WireDescriptor {
                    uploads: 1,
                    grammar: false,
                },
            )
            .unwrap();
        let error = coordinator.drain().unwrap_err();
        match error {
            LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
            other => panic!("expected PartialRank, got {other:?}"),
        }
        assert!(!coordinator.world().admits());
        assert_eq!(coordinator.phase(), Phase::Refused);
        for rank in 0..2 {
            let sent = coordinator.transport().sent(rank);
            assert!(sent.iter().any(|m| matches!(m, Message::Drain { .. })));
            assert!(
                !sent.iter().any(|m| matches!(m, Message::Release { .. })),
                "a failed drain must leak, not release"
            );
        }
    }

    #[test]
    fn single_rank_topology_never_enters_the_protocol() {
        let layout = test_layout(1);
        let transport = ThreadTransport::new(
            LinkKind::SameProcess,
            layout.clone(),
            vec![Script::normal(records())],
        );
        let error = Coordinator::new(
            Topology::SingleRank,
            devices(1),
            layout,
            Duration::from_millis(10),
            transport,
        )
        .unwrap_err();
        assert!(
            matches!(error, LaunchError::UnsupportedTopology(_)),
            "{error:?}"
        );
    }

    #[test]
    fn topology_and_transport_must_agree() {
        let layout = test_layout(1);
        let transport = ThreadTransport::new(
            LinkKind::MultiHost,
            layout.clone(),
            vec![Script::normal(records()), Script::normal(records())],
        );
        let error = Coordinator::new(
            Topology::SameProcessTp,
            devices(2),
            layout,
            Duration::from_millis(10),
            transport,
        )
        .unwrap_err();
        assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");

        let layout = test_layout(1);
        let transport = ThreadTransport::new(
            LinkKind::MultiHost,
            layout.clone(),
            vec![Script::normal(records()), Script::normal(records())],
        );
        let error = Coordinator::new(
            Topology::MultiHost { hosts: 3 },
            devices(2),
            layout,
            Duration::from_millis(10),
            transport,
        )
        .unwrap_err();
        assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");
    }

    #[test]
    fn the_multi_host_wire_roundtrips_only_the_descriptor() {
        let message = Message::Prepare {
            rank: 0,
            step: 1,
            fence: 10,
            graph: "decode1".into(),
            staging: Staging::WireDescriptor {
                uploads: 4,
                grammar: true,
            },
        };
        let bytes = serde_json::to_vec(&message).unwrap();
        let decoded: Message = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, message);
        let json = serde_json::to_string(&message).unwrap();
        assert!(json.contains("\"uploads\":4"), "{json}");
        assert!(json.contains("\"grammar\":true"), "{json}");
        assert!(!json.contains("SharedHostBytes"), "{json}");
        assert!(!json.contains("\"va\""), "{json}");
    }
}
