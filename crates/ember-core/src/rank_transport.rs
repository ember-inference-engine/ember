//! The multi-rank launch/transport contract, as a pure state machine.
//!
//! `docs/57-scaling-design.md` §3.4-§3.9 describes two shapes:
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
//! `docs/77-rank-safety-implementation.md` and
//! `docs/79-rank-launch-slice2.md` for the explicit non-claims.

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
/// same fence/slot before a step is published (`docs/57` §3.4 step 4).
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
    /// GPU may still reference (`docs/57` §3.8).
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
/// `tools/scaling/rank_sim.py::_record_difference`. `None` when equal; a slot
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
mod tests;
