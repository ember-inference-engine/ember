//! Pure CPU N-rank executor: executed schedules plus bounded exchanges.
//!
//! This is the composition layer over four already-merged contracts:
//!
//! * [`crate::rank::schedule`] derives one schedule per rank (reserve,
//!   allocate/map, view from a validated per-rank section table;
//! * [`crate::rank::transport`] establishes one pairwise [`RankLinks`] per rank;
//! * [`crate::rank::tensor_transport`] moves one bounded tensor frame over an
//!   established [`crate::rank::transport::PeerLink`];
//! * [`crate::rank::collective`] defines typed all-reduce/all-gather semantics
//!   over any ordered per-peer [`crate::rank::collective::Link`].
//!
//! No CUDA context, device memory, package payload, serving path or socket is
//! created here. A run is CPU-only: it validates the world, materialises the
//! schedule's placement, and then moves CPU tensors over the links that the
//! production rendezvous already established.
//!
//! # Fail-closed ordering
//!
//! [`Executor::new`] refuses a wrong rank, world size, protocol or model
//! identity, an incomplete peer set, a wrong schedule count or slot, or an
//! invalid schedule before any tensor is exchanged. [`Executor::run`] then
//! validates the complete exchange program — every view must be owned by this
//! rank, every explicit exchange peer must be a live other rank, and every
//! tensor/descriptor must match the scheduled dtype and byte extent —
//! *before* the first byte is written. A malformed program is therefore a local
//! error with no exchange.
//!
//! # Transactional, pairwise outcomes
//!
//! A successful [`Executor::run`] returns one [`RunOutput`] containing every
//! step result and the executed placement. On any runtime error the call returns
//! the typed error and publishes no partial [`RunOutput`]; the executor is then
//! poisoned and cannot run again, because a failed frame may leave the stream
//! desynchronised.
//!
//! This is a local decision, not a global commit. Frames written before the
//! failure may already have been consumed by a peer, and a sibling whose own
//! program completed can return a complete output while this rank fails (or the
//! reverse). There is no quorum, failure barrier, rollback or claim that a
//! sibling committed; the transport cannot prove more than the direct pairs it
//! observed.
//!
//! # Determinism
//!
//! Steps execute in program order. Collectives address peers in ascending rank
//! order and return gathered tensors indexed by rank, exactly as
//! [`crate::rank::collective`] specifies. Every exchange uses the one run
//! deadline established when [`Executor::run`] began; a step cannot reset the
//! budget. An explicit [`ExchangeStep::Send`]/[`ExchangeStep::Recv`] peer must
//! be a live other rank of the declared world; the executor never invents or
//! reroutes an exchange to a different peer.
//!
//! The collective [`crate::rank::collective::Link`] implementation below sends
//! synchronously through [`send_tensor`]. [`crate::rank::collective`] sends to
//! the peer before receiving, so ranks can block in `send` when a frame is
//! larger than the kernel socket buffers; the one run deadline turns that into
//! a typed timeout, but [`FrameLimits`] is only a hard upper bound, not a
//! socket-buffer guarantee. Keep collective frames comfortably below the
//! platform's loopback buffer, or let a future non-blocking adapter lift this
//! limitation. The tests use frames far below that bound.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::rank::collective::{
    self, all_gather, all_reduce_sum, CollectiveError, DType, Link, Tensor as DataTensor,
};
use crate::rank::plan::{DeviceRange, Tensor as ScheduledTensor, VaRange};
use crate::rank::schedule::{RankSchedule, ScheduleStep};
use crate::rank::tensor_transport::{
    recv_tensor, send_tensor, FrameError, FrameLimits, TensorDescriptor,
};
use crate::rank::transport::{RankLinks, PROTOCOL_VERSION};
use crate::rank::RankId;

/// Default total budget for one [`Executor::run`] when the caller does not set
/// a tighter one. The value matches the rendezvous default.
pub const DEFAULT_EXECUTOR_DEADLINE: Duration = Duration::from_secs(30);

/// The identity and resource bounds a rank declares before execution.
///
/// `rank`, `world_size`, `protocol_version` and `model_id` are checked against
/// the established [`RankLinks`]; they are the executor's half of the
/// rendezvous identity, not a second handshake. `limits` bounds every complete
/// tensor frame and `deadline` bounds the whole run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutorConfig {
    pub rank: RankId,
    pub world_size: usize,
    pub protocol_version: u32,
    pub model_id: String,
    pub limits: FrameLimits,
    pub deadline: Duration,
    /// ABI5 ranks are separate processes: identical virtual addresses on
    /// different ranks are legitimate, so the same-process cross-rank VA
    /// disjointness checks are skipped. Format-4/6 same-process TP keeps
    /// `false`.
    pub shared_va_across_ranks: bool,
}

impl ExecutorConfig {
    /// Config for one rank of a `world_size`-rank world with a
    /// caller-selected frame bound.
    pub fn for_world(
        rank: RankId,
        world_size: usize,
        model_id: impl Into<String>,
        limits: FrameLimits,
    ) -> Self {
        Self {
            rank,
            world_size,
            protocol_version: PROTOCOL_VERSION,
            model_id: model_id.into(),
            limits,
            deadline: DEFAULT_EXECUTOR_DEADLINE,
            shared_va_across_ranks: false,
        }
    }

    /// Config for the two-rank world with a caller-selected frame bound.
    pub fn two_rank(rank: RankId, model_id: impl Into<String>, limits: FrameLimits) -> Self {
        Self::for_world(rank, 2, model_id, limits)
    }

    /// Declare that ranks are separate processes (ABI5), so identical VAs on
    /// different ranks are not a same-process overlap.
    pub fn with_shared_va_across_ranks(mut self, shared: bool) -> Self {
        self.shared_va_across_ranks = shared;
        self
    }

    /// Replace the declared world size (used to declare a wrong world).
    pub fn with_world_size(mut self, world_size: usize) -> Self {
        self.world_size = world_size;
        self
    }

    /// Replace the declared rendezvous protocol version.
    pub fn with_protocol_version(mut self, protocol_version: u32) -> Self {
        self.protocol_version = protocol_version;
        self
    }

    /// Replace the declared model identity.
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = model_id.into();
        self
    }

    /// Replace the per-frame hard bound.
    pub fn with_limits(mut self, limits: FrameLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Replace the one total run budget.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = deadline;
        self
    }

    fn validate(&self) -> Result<(), ExecutorError> {
        if self.world_size == 0 {
            return Err(ExecutorError::UnsupportedWorld {
                expected: 1,
                actual: 0,
            });
        }
        if self.rank >= self.world_size {
            return Err(ExecutorError::ConfigRank {
                rank: self.rank,
                world: self.world_size,
            });
        }
        if self.model_id.is_empty() {
            return Err(ExecutorError::EmptyModelId);
        }
        if self.deadline.is_zero() {
            return Err(ExecutorError::InvalidDeadline);
        }
        if Instant::now().checked_add(self.deadline).is_none() {
            return Err(ExecutorError::InvalidDeadline);
        }
        Ok(())
    }
}

/// One rank's executed schedule: the ordered metadata that was proved before
/// any exchange.
///
/// The fields are resolved from [`RankSchedule`] steps in order; `views` keep
/// schedule order and `allocation_index` points at the allocation each view
/// binds to when it has one. A signed payload-backed view (ABI5 Engram shard)
/// has no allocation copy, so its index is `None`. `va` resolution is already
/// part of the scheduled tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankPlacement {
    pub rank: RankId,
    pub reservations: Vec<VaRange>,
    pub allocations: Vec<PlacedAllocation>,
    pub views: Vec<PlacedView>,
}

/// One allocation or peer mapping in a [`RankPlacement`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacedAllocation {
    pub allocation: DeviceRange,
    /// True for a PEER mapping, false for a local DEVICE/MAPPED_HOST allocation.
    pub peer: bool,
}

/// One scheduled weight view and the allocation it binds to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacedView {
    pub tensor: ScheduledTensor,
    /// Index into [`RankPlacement::allocations`], or `None` for a signed
    /// payload-backed view.
    pub allocation_index: Option<usize>,
}

/// One exchange in a run program.
///
/// `view` names a tensor that this rank owns in its validated schedule. The
/// executor refuses an unknown or peer-owned name, a dtype that is not one of
/// the four CPU transport dtypes, a byte extent that disagrees with the
/// schedule, a frame over the configured limit, and — for the explicit
/// send/receive steps — a peer that is not a live other rank of the declared
/// world, all before any exchange.
#[derive(Debug, Clone)]
pub enum ExchangeStep<'a> {
    /// Send one scheduled view to the named peer rank.
    Send {
        peer: RankId,
        view: &'a str,
        tensor: &'a DataTensor,
    },
    /// Receive one frame from the named peer rank and check it against
    /// `expected` (dtype then shape, inside the bounded frame decoder).
    Recv {
        peer: RankId,
        view: &'a str,
        expected: &'a TensorDescriptor,
    },
    /// Rank-ordered all-reduce sum over every rank of the world.
    AllReduceSum {
        view: &'a str,
        tensor: &'a DataTensor,
    },
    /// Rank-ordered all-gather over every rank of the world.
    AllGather {
        view: &'a str,
        tensor: &'a DataTensor,
    },
}

/// One completed exchange, in program order.
#[derive(Debug, Clone, PartialEq)]
pub enum ExchangeOutput {
    Sent {
        view: String,
    },
    Received {
        view: String,
        tensor: DataTensor,
    },
    Reduced {
        view: String,
        tensor: DataTensor,
    },
    Gathered {
        view: String,
        tensors: Vec<DataTensor>,
    },
}

/// The complete local result of one successful run.
///
/// The value is constructed only after every program step succeeded. There is
/// no partially filled variant and no publication of earlier step results when
/// a later step fails.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOutput {
    pub rank: RankId,
    pub placement: RankPlacement,
    pub steps: Vec<ExchangeOutput>,
}

/// Typed executor refusal or failure.
#[derive(Debug, Error)]
pub enum ExecutorError {
    #[error("an executor requires a non-empty world; world size {actual} is unsupported (minimum {expected})")]
    UnsupportedWorld { expected: usize, actual: usize },

    #[error("executor rank {rank} is outside a {world}-rank world")]
    ConfigRank { rank: RankId, world: usize },

    #[error("executor model identity must not be empty")]
    EmptyModelId,

    #[error("executor deadline must be non-zero and representable on the monotonic clock")]
    InvalidDeadline,

    #[error(
        "executor expects rank {expected} but the value came from {origin} with rank {actual}"
    )]
    RankMismatch {
        expected: RankId,
        actual: RankId,
        origin: &'static str,
    },

    #[error("executor expected world size {expected} but the links declare {actual}")]
    WorldSizeMismatch { expected: usize, actual: usize },

    #[error("executor expected protocol version {expected} but the links declare {actual}")]
    ProtocolMismatch { expected: u32, actual: u32 },

    #[error("executor expected model {expected:?} but the links declare {actual:?}")]
    ModelMismatch { expected: String, actual: String },

    #[error("rank {rank} peer set is incomplete or wrong: expected exactly {expected:?}, got {actual:?}")]
    IncompletePeerSet {
        rank: RankId,
        expected: Vec<RankId>,
        actual: Vec<RankId>,
    },

    #[error("schedule slot {slot} names rank {actual}; expected rank {expected}")]
    ScheduleSlotMismatch {
        slot: usize,
        expected: RankId,
        actual: RankId,
    },

    #[error("executor expected {expected} rank schedules but the table carries {actual}")]
    ScheduleCount { expected: usize, actual: usize },

    #[error(
        "step {step} on rank {rank} names peer {peer}, which is not a live other rank of the {world}-rank world"
    )]
    InvalidPeer {
        step: usize,
        rank: RankId,
        peer: RankId,
        world: usize,
    },

    #[error("rank {rank} schedule step {step} is invalid: {detail}")]
    InvalidSchedule {
        rank: RankId,
        step: usize,
        detail: String,
    },

    #[error(
        "tensor {tensor} is owned by rank {first_rank} and rank {second_rank}; the executor refuses duplicate ownership"
    )]
    DuplicateTensorOwnership {
        tensor: String,
        first_rank: RankId,
        second_rank: RankId,
    },

    #[error(
        "rank {rank} maps PEER allocation {name} at {va:#x}+{bytes}, but no other rank owns such a physical allocation"
    )]
    UnbackedPeerMapping {
        rank: RankId,
        name: String,
        va: u64,
        bytes: u64,
    },

    #[error("step {step} names view {view}, which rank {rank} does not own")]
    UnknownView {
        step: usize,
        rank: RankId,
        view: String,
    },

    #[error(
        "step {step} view {view} is scheduled as {dtype:?}, which is not a CPU transport dtype (f32/f64/i32/i64)"
    )]
    UnsupportedViewDtype {
        step: usize,
        view: String,
        dtype: String,
    },

    #[error(
        "step {step} view {view} is scheduled as {scheduled_dtype:?} with {scheduled_bytes} bytes, but the local tensor is {actual_dtype:?} with {actual_bytes} bytes"
    )]
    ViewTensorMismatch {
        step: usize,
        view: String,
        scheduled_dtype: String,
        scheduled_bytes: u64,
        actual_dtype: DType,
        actual_bytes: usize,
    },

    #[error(
        "step {step} view {view} is scheduled as {scheduled_dtype:?} with {scheduled_bytes} bytes, but the expected descriptor is {actual_dtype:?} with {actual_bytes} bytes"
    )]
    ViewDescriptorMismatch {
        step: usize,
        view: String,
        scheduled_dtype: String,
        scheduled_bytes: u64,
        actual_dtype: DType,
        actual_bytes: usize,
    },

    #[error("run deadline expired before step {step} ({view})")]
    DeadlineExpired { step: usize, view: String },

    #[error("step {step} ({view}) tensor frame failed: {source}")]
    Frame {
        step: usize,
        view: String,
        #[source]
        source: Box<FrameError>,
    },

    #[error("step {step} ({view}) collective failed: {source}")]
    Collective {
        step: usize,
        view: String,
        #[source]
        source: Box<CollectiveError>,
    },

    #[error("executor is poisoned by an earlier failed run; rebuild it from fresh links")]
    Poisoned,
}

/// A validated N-rank executor.
///
/// Construction consumes the whole schedule table and the rank's
/// [`RankLinks`]. That value is single-owner, but [`RankLinks::peer`] exposes
/// its sockets, so a caller that cloned a stream before construction can still
/// write to it; the executor cannot prove socket exclusivity. The caller must
/// not run an external writer concurrently with [`Executor::run`]. All identity,
/// peer-set and schedule checks run here; no tensor is exchanged.
#[derive(Debug)]
pub struct Executor {
    config: ExecutorConfig,
    links: RankLinks,
    schedules: Vec<RankSchedule>,
    placement: RankPlacement,
    local_views: BTreeMap<String, usize>,
    poisoned: bool,
}

impl Executor {
    /// Validate the identity, peer set and whole-world schedule.
    ///
    /// The table must contain exactly `world_size` schedules and
    /// `schedules[slot].rank` must be `slot`, regardless of how the caller
    /// stored it. Every schedule is checked for local step order,
    /// allocation/view containment, cross-rank tensor ownership, disjoint owned
    /// ranges, and that every PEER mapping is backed by another rank's physical
    /// allocation.
    pub fn new(
        config: ExecutorConfig,
        links: RankLinks,
        schedules: impl Into<Vec<RankSchedule>>,
    ) -> Result<Self, ExecutorError> {
        let actual_peers: Vec<RankId> = links.peer_ranks().collect();
        Self::build(config, links, schedules.into(), &actual_peers)
    }

    /// Shared constructor body. `actual_peers` is the snapshot from the links;
    /// the public constructor always passes the real `RankLinks` peer ranks,
    /// while the private seam lets tests exercise the incomplete-peer refusal
    /// that a production `RankLinks` cannot represent.
    fn build(
        config: ExecutorConfig,
        links: RankLinks,
        schedules: Vec<RankSchedule>,
        actual_peers: &[RankId],
    ) -> Result<Self, ExecutorError> {
        config.validate()?;

        if config.rank != links.rank() {
            return Err(ExecutorError::RankMismatch {
                expected: config.rank,
                actual: links.rank(),
                origin: "rendezvous links",
            });
        }
        if config.world_size != links.world_size() {
            return Err(ExecutorError::WorldSizeMismatch {
                expected: config.world_size,
                actual: links.world_size(),
            });
        }
        if config.protocol_version != links.protocol_version() {
            return Err(ExecutorError::ProtocolMismatch {
                expected: config.protocol_version,
                actual: links.protocol_version(),
            });
        }
        if config.model_id != links.model_id() {
            return Err(ExecutorError::ModelMismatch {
                expected: config.model_id.clone(),
                actual: links.model_id().to_owned(),
            });
        }

        validate_peer_set(config.rank, config.world_size, actual_peers)?;

        if schedules.len() != config.world_size {
            return Err(ExecutorError::ScheduleCount {
                expected: config.world_size,
                actual: schedules.len(),
            });
        }
        for (slot, schedule) in schedules.iter().enumerate() {
            if schedule.rank != slot {
                return Err(ExecutorError::ScheduleSlotMismatch {
                    slot,
                    expected: slot,
                    actual: schedule.rank,
                });
            }
        }

        let placements: Vec<RankPlacement> = schedules
            .iter()
            .map(parse_schedule)
            .collect::<Result<_, _>>()?;
        // Ownership and PEER-backing always run. The ABI decides the tensor
        // namespace, not whether ownership is checked.
        validate_world_ownership_and_peer_backing(&placements, config.shared_va_across_ranks)?;
        // Only same-process ranks must keep VAs disjoint. An ABI that runs one
        // rank per process may legitimately map identical VAs on every rank.
        if !config.shared_va_across_ranks {
            validate_cross_rank_va_disjointness(&placements)?;
        }

        let local_views = placements[config.rank]
            .views
            .iter()
            .enumerate()
            .map(|(index, view)| (view.tensor.name.clone(), index))
            .collect();
        let placement = placements[config.rank].clone();

        Ok(Self {
            config,
            links,
            schedules,
            placement,
            local_views,
            poisoned: false,
        })
    }

    /// This rank.
    pub fn rank(&self) -> RankId {
        self.config.rank
    }

    /// The local schedule that was validated.
    pub fn schedule(&self) -> &RankSchedule {
        &self.schedules[self.config.rank]
    }

    /// Any rank's validated schedule, indexed by rank id.
    pub fn schedule_of(&self, rank: RankId) -> Option<&RankSchedule> {
        self.schedules.get(rank)
    }

    /// Every other rank of the world, ascending.
    pub fn peer_ranks(&self) -> impl Iterator<Item = RankId> + '_ {
        let me = self.config.rank;
        self.schedules
            .iter()
            .enumerate()
            .filter_map(move |(rank, _)| (rank != me).then_some(rank))
    }

    /// The local placement proved at construction.
    pub fn placement(&self) -> &RankPlacement {
        &self.placement
    }

    /// The established links. Exposed for diagnostics and the production
    /// handoff; no executor path accepts a peer that is not a live other rank.
    pub fn links(&self) -> &RankLinks {
        &self.links
    }

    /// Validate the complete program, then execute it in order.
    ///
    /// The run deadline covers preflight and every step. Once a runtime error
    /// is returned, the executor is poisoned and publishes no output.
    pub fn run(&mut self, steps: &[ExchangeStep<'_>]) -> Result<RunOutput, ExecutorError> {
        if self.poisoned {
            return Err(ExecutorError::Poisoned);
        }

        let end = Instant::now()
            .checked_add(self.config.deadline)
            .ok_or(ExecutorError::InvalidDeadline)?;
        self.preflight(steps)?;

        let mut outputs = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            match self.execute_step(index, step, end) {
                Ok(output) => outputs.push(output),
                Err(error) => {
                    self.poisoned = true;
                    return Err(error);
                }
            }
        }

        Ok(RunOutput {
            rank: self.config.rank,
            placement: self.placement.clone(),
            steps: outputs,
        })
    }

    fn preflight(&self, steps: &[ExchangeStep<'_>]) -> Result<(), ExecutorError> {
        let present: Vec<RankId> = self.links.peer_ranks().collect();
        for (index, step) in steps.iter().enumerate() {
            match step {
                ExchangeStep::Send { peer, view, tensor } => {
                    check_exchange_peer(
                        index,
                        self.config.rank,
                        *peer,
                        self.config.world_size,
                        &present,
                    )?;
                    let placed = self.local_view(index, view)?;
                    self.check_tensor(index, view, placed, tensor)?;
                }
                ExchangeStep::Recv {
                    peer,
                    view,
                    expected,
                } => {
                    check_exchange_peer(
                        index,
                        self.config.rank,
                        *peer,
                        self.config.world_size,
                        &present,
                    )?;
                    let placed = self.local_view(index, view)?;
                    self.check_descriptor(index, view, placed, expected)?;
                }
                ExchangeStep::AllReduceSum { view, tensor }
                | ExchangeStep::AllGather { view, tensor } => {
                    let placed = self.local_view(index, view)?;
                    self.check_tensor(index, view, placed, tensor)?;
                }
            }
        }
        Ok(())
    }

    fn local_view(&self, step: usize, view: &str) -> Result<&PlacedView, ExecutorError> {
        let index =
            self.local_views
                .get(view)
                .copied()
                .ok_or_else(|| ExecutorError::UnknownView {
                    step,
                    rank: self.config.rank,
                    view: view.to_owned(),
                })?;
        Ok(&self.placement.views[index])
    }

    fn check_tensor(
        &self,
        step: usize,
        view: &str,
        placed: &PlacedView,
        tensor: &DataTensor,
    ) -> Result<(), ExecutorError> {
        let dtype = scheduled_dtype(step, view, placed)?;
        let scheduled_bytes = placed.tensor.bytes;
        let descriptor =
            TensorDescriptor::from_tensor(tensor).map_err(|source| ExecutorError::Frame {
                step,
                view: view.to_owned(),
                source: Box::new(source),
            })?;

        if tensor.dtype() != dtype || !descriptor_fits(descriptor.payload_bytes(), scheduled_bytes)
        {
            return Err(ExecutorError::ViewTensorMismatch {
                step,
                view: view.to_owned(),
                scheduled_dtype: placed.tensor.dtype.clone(),
                scheduled_bytes,
                actual_dtype: tensor.dtype(),
                actual_bytes: descriptor.payload_bytes(),
            });
        }
        self.check_limit(step, view, descriptor.frame_bytes())
    }

    fn check_descriptor(
        &self,
        step: usize,
        view: &str,
        placed: &PlacedView,
        expected: &TensorDescriptor,
    ) -> Result<(), ExecutorError> {
        let dtype = scheduled_dtype(step, view, placed)?;
        if expected.dtype() != dtype
            || !descriptor_fits(expected.payload_bytes(), placed.tensor.bytes)
        {
            return Err(ExecutorError::ViewDescriptorMismatch {
                step,
                view: view.to_owned(),
                scheduled_dtype: placed.tensor.dtype.clone(),
                scheduled_bytes: placed.tensor.bytes,
                actual_dtype: expected.dtype(),
                actual_bytes: expected.payload_bytes(),
            });
        }
        self.check_limit(step, view, expected.frame_bytes())
    }

    fn check_limit(
        &self,
        step: usize,
        view: &str,
        frame_bytes: usize,
    ) -> Result<(), ExecutorError> {
        if frame_bytes > self.config.limits.max_frame_bytes() {
            return Err(ExecutorError::Frame {
                step,
                view: view.to_owned(),
                source: Box::new(FrameError::OversizedFrame {
                    declared: frame_bytes,
                    limit: self.config.limits.max_frame_bytes(),
                }),
            });
        }
        Ok(())
    }

    fn execute_step(
        &mut self,
        step: usize,
        exchange: &ExchangeStep<'_>,
        end: Instant,
    ) -> Result<ExchangeOutput, ExecutorError> {
        match exchange {
            ExchangeStep::Send { peer, view, tensor } => {
                let budget = remaining(end, step, view)?;
                send_tensor(&self.links, *peer, tensor, self.config.limits, budget).map_err(
                    |source| ExecutorError::Frame {
                        step,
                        view: (*view).to_owned(),
                        source: Box::new(source),
                    },
                )?;
                Ok(ExchangeOutput::Sent {
                    view: (*view).to_owned(),
                })
            }
            ExchangeStep::Recv {
                peer,
                view,
                expected,
            } => {
                let budget = remaining(end, step, view)?;
                let tensor = recv_tensor(
                    &self.links,
                    *peer,
                    self.config.limits,
                    Some(expected),
                    budget,
                )
                .map_err(|source| ExecutorError::Frame {
                    step,
                    view: (*view).to_owned(),
                    source: Box::new(source),
                })?;
                Ok(ExchangeOutput::Received {
                    view: (*view).to_owned(),
                    tensor,
                })
            }
            ExchangeStep::AllReduceSum { view, tensor } => {
                let budget = remaining(end, step, view)?;
                let (result, transport, deadline_expired) = {
                    let mut link = ExecutorLink::new(
                        &mut self.links,
                        self.config.rank,
                        self.config.world_size,
                        self.config.limits,
                        end,
                        self.config.deadline,
                    );
                    let result = all_reduce_sum(&mut link, tensor, budget);
                    (result, link.take_frame_error(), link.deadline_expired())
                };
                if deadline_expired {
                    return Err(ExecutorError::DeadlineExpired {
                        step,
                        view: (*view).to_owned(),
                    });
                }
                match result {
                    Ok(tensor) => Ok(ExchangeOutput::Reduced {
                        view: (*view).to_owned(),
                        tensor,
                    }),
                    Err(source) => match transport {
                        Some(frame) => Err(ExecutorError::Frame {
                            step,
                            view: (*view).to_owned(),
                            source: Box::new(frame),
                        }),
                        None => Err(ExecutorError::Collective {
                            step,
                            view: (*view).to_owned(),
                            source: Box::new(source),
                        }),
                    },
                }
            }
            ExchangeStep::AllGather { view, tensor } => {
                let budget = remaining(end, step, view)?;
                let (result, transport, deadline_expired) = {
                    let mut link = ExecutorLink::new(
                        &mut self.links,
                        self.config.rank,
                        self.config.world_size,
                        self.config.limits,
                        end,
                        self.config.deadline,
                    );
                    let result = all_gather(&mut link, tensor, budget);
                    (result, link.take_frame_error(), link.deadline_expired())
                };
                if deadline_expired {
                    return Err(ExecutorError::DeadlineExpired {
                        step,
                        view: (*view).to_owned(),
                    });
                }
                match result {
                    Ok(tensors) => Ok(ExchangeOutput::Gathered {
                        view: (*view).to_owned(),
                        tensors,
                    }),
                    Err(source) => match transport {
                        Some(frame) => Err(ExecutorError::Frame {
                            step,
                            view: (*view).to_owned(),
                            source: Box::new(frame),
                        }),
                        None => Err(ExecutorError::Collective {
                            step,
                            view: (*view).to_owned(),
                            source: Box::new(source),
                        }),
                    },
                }
            }
        }
    }
}

/// Every other rank of a `world`-rank world must appear exactly once.
fn validate_peer_set(rank: RankId, world: usize, actual: &[RankId]) -> Result<(), ExecutorError> {
    let expected: Vec<RankId> = (0..world).filter(|candidate| *candidate != rank).collect();
    let mut ordered = actual.to_vec();
    ordered.sort_unstable();
    if ordered != expected {
        return Err(ExecutorError::IncompletePeerSet {
            rank,
            expected,
            actual: ordered,
        });
    }
    Ok(())
}

/// Preflight an explicit [`ExchangeStep::Send`]/[`ExchangeStep::Recv`] peer.
///
/// A peer must be a distinct rank inside the declared world and must have a
/// live link. `present` is the link's peer snapshot, so a peer that the
/// schedule or the caller names but the world never established is refused
/// before any byte is written.
fn check_exchange_peer(
    step: usize,
    rank: RankId,
    peer: RankId,
    world: usize,
    present: &[RankId],
) -> Result<(), ExecutorError> {
    if peer == rank || peer >= world || !present.contains(&peer) {
        return Err(ExecutorError::InvalidPeer {
            step,
            rank,
            peer,
            world,
        });
    }
    Ok(())
}

fn scheduled_dtype(step: usize, view: &str, placed: &PlacedView) -> Result<DType, ExecutorError> {
    match placed.tensor.dtype.as_str() {
        "f32" | "float32" => Ok(DType::F32),
        "f64" | "float64" => Ok(DType::F64),
        "i32" | "int32" => Ok(DType::I32),
        "i64" | "int64" => Ok(DType::I64),
        other => Err(ExecutorError::UnsupportedViewDtype {
            step,
            view: view.to_owned(),
            dtype: other.to_owned(),
        }),
    }
}

fn descriptor_fits(actual: usize, scheduled: u64) -> bool {
    u64::try_from(actual).ok() == Some(scheduled)
}

fn remaining(end: Instant, step: usize, view: &str) -> Result<Duration, ExecutorError> {
    let left = end.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(ExecutorError::DeadlineExpired {
            step,
            view: view.to_owned(),
        });
    }
    Ok(left)
}

/// Execute one rank's schedule steps into a placement without touching a
/// device, a mapping or a payload.
fn parse_schedule(schedule: &RankSchedule) -> Result<RankPlacement, ExecutorError> {
    let rank = schedule.rank;
    let mut reservations = Vec::new();
    let mut allocations = Vec::new();
    let mut allocation_names: BTreeMap<&str, usize> = BTreeMap::new();
    let mut allocation_set = BTreeSet::new();
    let mut views = Vec::new();
    let mut view_names = BTreeSet::new();
    let mut phase = 0u8;

    for (index, step) in schedule.steps.iter().enumerate() {
        match step {
            ScheduleStep::Reserve { range } => {
                if phase != 0 {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "a reservation appears after an allocation, mapping or view",
                    ));
                }
                if range.base.checked_add(range.bytes).is_none() {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "reservation base plus bytes overflows the address space",
                    ));
                }
                reservations.push(*range);
            }
            ScheduleStep::Allocate { allocation } => {
                if phase > 1 {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "an allocation appears after a view",
                    ));
                }
                if allocation.name.is_empty() {
                    return Err(invalid_schedule(rank, index, "allocation name is empty"));
                }
                if allocation.memory != 0 && allocation.memory != 1 {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "an Allocate step must carry DEVICE (0) or MAPPED_HOST (1) memory",
                    ));
                }
                check_allocation_arithmetic(rank, index, allocation)?;
                if !allocation_set.insert(allocation.name.as_str()) {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "allocation name is repeated within this rank",
                    ));
                }
                let slot = allocations.len();
                allocation_names.insert(allocation.name.as_str(), slot);
                allocations.push(PlacedAllocation {
                    allocation: allocation.clone(),
                    peer: false,
                });
                phase = 1;
            }
            ScheduleStep::MapPeer { allocation } => {
                if phase > 1 {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "a peer mapping appears after a view",
                    ));
                }
                if allocation.name.is_empty() {
                    return Err(invalid_schedule(rank, index, "allocation name is empty"));
                }
                if allocation.memory != 2 {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "a MapPeer step must carry PEER (2) memory",
                    ));
                }
                check_allocation_arithmetic(rank, index, allocation)?;
                if !allocation_set.insert(allocation.name.as_str()) {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "allocation name is repeated within this rank",
                    ));
                }
                let slot = allocations.len();
                allocation_names.insert(allocation.name.as_str(), slot);
                allocations.push(PlacedAllocation {
                    allocation: allocation.clone(),
                    peer: true,
                });
                phase = 1;
            }
            ScheduleStep::View { tensor } => {
                if tensor.name.is_empty() {
                    return Err(invalid_schedule(rank, index, "tensor name is empty"));
                }
                if !view_names.insert(tensor.name.as_str()) {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "tensor name is repeated within this rank",
                    ));
                }
                let allocation_index = allocation_names
                    .get(tensor.allocation.as_str())
                    .copied()
                    .ok_or_else(|| {
                        invalid_schedule(
                            rank,
                            index,
                            "view names an allocation that the schedule never allocates",
                        )
                    })?;
                let allocation = &allocations[allocation_index].allocation;
                if tensor.offset.checked_add(tensor.bytes).is_none() {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "view offset plus bytes overflows the address space",
                    ));
                }
                if tensor.offset + tensor.bytes > allocation.bytes {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "view extends beyond its allocation",
                    ));
                }
                if let Some(actual) = tensor.va {
                    if actual.base.checked_add(actual.bytes).is_none() {
                        return Err(invalid_schedule(
                            rank,
                            index,
                            "tensor VA base plus bytes overflows the address space",
                        ));
                    }
                }
                let expected = if allocation.va == 0 {
                    None
                } else {
                    let base = allocation.va.checked_add(tensor.offset).ok_or_else(|| {
                        invalid_schedule(
                            rank,
                            index,
                            "allocation VA plus tensor offset overflows the address space",
                        )
                    })?;
                    base.checked_add(tensor.bytes).ok_or_else(|| {
                        invalid_schedule(
                            rank,
                            index,
                            "tensor VA base plus bytes overflows the address space",
                        )
                    })?;
                    Some(VaRange::new(base, tensor.bytes))
                };
                if expected != tensor.va {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "view VA is not allocation VA plus offset",
                    ));
                }
                views.push(PlacedView {
                    tensor: tensor.clone(),
                    allocation_index: Some(allocation_index),
                });
                phase = 2;
            }
            ScheduleStep::ViewPayload { tensor } => {
                if tensor.name.is_empty() || tensor.bytes == 0 {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "payload-backed view has an empty name or extent",
                    ));
                }
                if !view_names.insert(tensor.name.as_str()) {
                    return Err(invalid_schedule(
                        rank,
                        index,
                        "tensor name is repeated within this rank",
                    ));
                }
                views.push(PlacedView {
                    tensor: ScheduledTensor {
                        name: tensor.name.clone(),
                        dtype: tensor.dtype.clone(),
                        bytes: tensor.bytes,
                        allocation: String::new(),
                        offset: 0,
                        va: tensor.va,
                    },
                    allocation_index: None,
                });
                phase = 2;
            }
        }
    }

    if views.is_empty() {
        return Err(invalid_schedule(
            rank,
            schedule.steps.len(),
            "schedule contains no tensor views",
        ));
    }

    Ok(RankPlacement {
        rank,
        reservations,
        allocations,
        views,
    })
}

fn check_allocation_arithmetic(
    rank: RankId,
    index: usize,
    allocation: &DeviceRange,
) -> Result<(), ExecutorError> {
    if allocation.va != 0 && allocation.va.checked_add(allocation.bytes).is_none() {
        return Err(invalid_schedule(
            rank,
            index,
            "allocation VA plus bytes overflows the address space",
        ));
    }
    Ok(())
}

fn invalid_schedule(rank: RankId, step: usize, detail: &str) -> ExecutorError {
    ExecutorError::InvalidSchedule {
        rank,
        step,
        detail: detail.to_owned(),
    }
}

/// Prove the world facts that hold whether or not ranks share an address
/// space: one owner per tensor name in the ABI's namespace, and every PEER
/// mapping backed by another rank's owned physical allocation.
///
/// These checks are never skipped. A separate-process ABI changes which
/// virtual addresses and tensor names may coincide: ABI5 rank bodies reuse
/// execution-buffer names such as `completion_records` on every rank, so the
/// ownership namespace is rank-local. The same-process ABI keeps the original
/// one-global-namespace rule.
fn validate_world_ownership_and_peer_backing(
    placements: &[RankPlacement],
    rank_local_tensor_names: bool,
) -> Result<(), ExecutorError> {
    let mut owners: BTreeMap<(&str, RankId), RankId> = BTreeMap::new();
    for placement in placements {
        for view in &placement.views {
            // Each rank still has exactly one owner for a name. Only the
            // separate-process ABI may reuse that name on another rank.
            let namespace = if rank_local_tensor_names {
                placement.rank
            } else {
                0
            };
            if let Some(first_rank) =
                owners.insert((view.tensor.name.as_str(), namespace), placement.rank)
            {
                return Err(ExecutorError::DuplicateTensorOwnership {
                    tensor: view.tensor.name.clone(),
                    first_rank,
                    second_rank: placement.rank,
                });
            }
        }
    }

    for placement in placements {
        for allocation in &placement.allocations {
            if !allocation.peer {
                continue;
            }
            let backed = placements.iter().any(|other| {
                other.rank != placement.rank
                    && other.allocations.iter().any(|candidate| {
                        !candidate.peer
                            && candidate.allocation.va == allocation.allocation.va
                            && candidate.allocation.bytes == allocation.allocation.bytes
                    })
            });
            if !backed {
                return Err(ExecutorError::UnbackedPeerMapping {
                    rank: placement.rank,
                    name: allocation.allocation.name.clone(),
                    va: allocation.allocation.va,
                    bytes: allocation.allocation.bytes,
                });
            }
        }
    }

    Ok(())
}

/// Prove that same-process ranks do not reserve or own overlapping virtual
/// address ranges.
///
/// Only this check may be skipped, and only when the ABI explicitly declares
/// that each rank runs in its own process (ABI5 payload-2 ranks). Separate
/// processes can legitimately map the same VA in each address space.
fn validate_cross_rank_va_disjointness(placements: &[RankPlacement]) -> Result<(), ExecutorError> {
    for (first_index, first) in placements.iter().enumerate() {
        for second in &placements[first_index + 1..] {
            for first_range in &first.reservations {
                for second_range in &second.reservations {
                    if first_range.overlaps(second_range) {
                        return Err(invalid_schedule(
                            first.rank,
                            0,
                            "a reservation overlaps another rank's reservation",
                        ));
                    }
                }
            }
            for first_allocation in &first.allocations {
                if first_allocation.peer || first_allocation.allocation.va == 0 {
                    continue;
                }
                for second_allocation in &second.allocations {
                    if second_allocation.peer || second_allocation.allocation.va == 0 {
                        continue;
                    }
                    let a = VaRange::new(
                        first_allocation.allocation.va,
                        first_allocation.allocation.bytes,
                    );
                    let b = VaRange::new(
                        second_allocation.allocation.va,
                        second_allocation.allocation.bytes,
                    );
                    if a.overlaps(&b) {
                        return Err(invalid_schedule(
                            first.rank,
                            0,
                            "an owned allocation overlaps the other rank's owned allocation",
                        ));
                    }
                }
            }
        }
    }

    Ok(())
}

/// A socket-backed [`Link`] that uses only the bounded tensor frame functions.
///
/// It is deliberately private to the executor: the collective algorithms stay
/// in `rank::collective`, the codec stays in `rank::tensor_transport`, and this
/// adapter only gives them the established peers, the declared world and the
/// shared deadline.
struct ExecutorLink<'a> {
    links: &'a mut RankLinks,
    rank: RankId,
    world: usize,
    limits: FrameLimits,
    end: Instant,
    total_budget: Duration,
    last_frame_error: Option<FrameError>,
    deadline_expired: bool,
}

impl<'a> ExecutorLink<'a> {
    fn new(
        links: &'a mut RankLinks,
        rank: RankId,
        world: usize,
        limits: FrameLimits,
        end: Instant,
        total_budget: Duration,
    ) -> Self {
        Self {
            links,
            rank,
            world,
            limits,
            end,
            total_budget,
            last_frame_error: None,
            deadline_expired: false,
        }
    }

    fn take_frame_error(&mut self) -> Option<FrameError> {
        self.last_frame_error.take()
    }

    fn budget(&mut self, _peer: RankId) -> collective::CollectiveResult<Duration> {
        let left = self.end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            self.deadline_expired = true;
            return Err(CollectiveError::Timeout(self.total_budget));
        }
        Ok(left)
    }

    fn deadline_expired(&self) -> bool {
        self.deadline_expired
    }

    fn map_frame_error(&mut self, peer: RankId, error: FrameError) -> CollectiveError {
        let mapped = match &error {
            FrameError::Timeout { budget, .. } => CollectiveError::Timeout(*budget),
            FrameError::WrongPeer { .. } | FrameError::UnknownPeer { .. } => {
                CollectiveError::WrongPeer {
                    rank: self.rank,
                    peer,
                    world: self.world,
                }
            }
            FrameError::SelfPeer { .. } => CollectiveError::SelfPeer { rank: self.rank },
            FrameError::Closed { .. } | FrameError::Truncated { .. } | FrameError::Io { .. } => {
                CollectiveError::Closed
            }
            _ => CollectiveError::Closed,
        };
        self.last_frame_error = Some(error);
        mapped
    }
}

impl Link for ExecutorLink<'_> {
    fn rank(&self) -> RankId {
        self.rank
    }

    fn world(&self) -> usize {
        self.world
    }

    fn send(&mut self, peer: RankId, tensor: DataTensor) -> collective::CollectiveResult<()> {
        self.check_peer(peer)?;
        let budget = self.budget(peer)?;
        match send_tensor(self.links, peer, &tensor, self.limits, budget) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.map_frame_error(peer, error)),
        }
    }

    fn recv(
        &mut self,
        peer: RankId,
        _timeout: Duration,
    ) -> collective::CollectiveResult<DataTensor> {
        self.check_peer(peer)?;
        let budget = self.budget(peer)?;
        match recv_tensor(self.links, peer, self.limits, None, budget) {
            Ok(tensor) => Ok(tensor),
            Err(error) => Err(self.map_frame_error(peer, error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::collective::TensorData;
    use crate::rank::plan::{RankSection, RankTable as PlanTable};
    use crate::rank::transport::{
        RankEndpoint, RankTable, Rendezvous, RendezvousConfig, PROTOCOL_VERSION,
    };
    use std::io::{ErrorKind, Read, Write};
    use std::thread;

    const MODEL: &str = "executor-test-model";
    const DEADLINE: Duration = Duration::from_secs(5);

    fn limits() -> FrameLimits {
        FrameLimits::new(1 << 20).expect("valid test frame limit")
    }

    fn config(rank: RankId, deadline: Duration) -> ExecutorConfig {
        ExecutorConfig::two_rank(rank, MODEL, limits()).with_deadline(deadline)
    }

    fn config_for(rank: RankId, world: usize, deadline: Duration) -> ExecutorConfig {
        ExecutorConfig::for_world(rank, world, MODEL, limits()).with_deadline(deadline)
    }

    fn two_links() -> (RankLinks, RankLinks) {
        let rank0 = Rendezvous::bind(
            RendezvousConfig::loopback(0, 2, PROTOCOL_VERSION, MODEL)
                .with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 0");
        let rank1 = Rendezvous::bind(
            RendezvousConfig::loopback(1, 2, PROTOCOL_VERSION, MODEL)
                .with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 1");
        let table = RankTable::new([
            RankEndpoint::new(0, rank0.local_addr()),
            RankEndpoint::new(1, rank1.local_addr()),
        ])
        .expect("two-rank table");

        let table0 = table.clone();
        let table1 = table;
        let handle0 = thread::spawn(move || rank0.handshake(&table0));
        let handle1 = thread::spawn(move || rank1.handshake(&table1));
        (
            handle0
                .join()
                .expect("rank 0 thread")
                .expect("rank 0 links"),
            handle1
                .join()
                .expect("rank 1 thread")
                .expect("rank 1 links"),
        )
    }

    fn three_links() -> Vec<RankLinks> {
        let mut rendezvous = Vec::new();
        for rank in 0..3 {
            rendezvous.push(
                Rendezvous::bind(
                    RendezvousConfig::loopback(rank, 3, PROTOCOL_VERSION, MODEL)
                        .with_timeout(Duration::from_secs(2)),
                )
                .expect("bind rank"),
            );
        }
        let table = RankTable::new(
            rendezvous
                .iter()
                .enumerate()
                .map(|(rank, bound)| RankEndpoint::new(rank, bound.local_addr())),
        )
        .expect("three-rank table");
        let handles: Vec<_> = rendezvous
            .into_iter()
            .map(|bound| {
                let table = table.clone();
                thread::spawn(move || bound.handshake(&table))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread").expect("rank links"))
            .collect()
    }

    fn four_links() -> Vec<RankLinks> {
        let mut rendezvous = Vec::new();
        for rank in 0..4 {
            rendezvous.push(
                Rendezvous::bind(
                    RendezvousConfig::loopback(rank, 4, PROTOCOL_VERSION, MODEL)
                        .with_timeout(Duration::from_secs(2)),
                )
                .expect("bind rank"),
            );
        }
        let table = RankTable::new(
            rendezvous
                .iter()
                .enumerate()
                .map(|(rank, bound)| RankEndpoint::new(rank, bound.local_addr())),
        )
        .expect("four-rank table");
        let handles: Vec<_> = rendezvous
            .into_iter()
            .map(|bound| {
                let table = table.clone();
                thread::spawn(move || bound.handshake(&table))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread").expect("rank links"))
            .collect()
    }

    fn spawn_executor<F>(
        rank: RankId,
        links: RankLinks,
        schedules: Vec<RankSchedule>,
        deadline: Duration,
        body: F,
    ) -> thread::JoinHandle<Result<RunOutput, ExecutorError>>
    where
        F: FnOnce(&mut Executor) -> Result<RunOutput, ExecutorError> + Send + 'static,
    {
        spawn_executor_world(rank, 2, links, schedules, deadline, body)
    }

    fn spawn_executor_world<F>(
        rank: RankId,
        world: usize,
        links: RankLinks,
        schedules: Vec<RankSchedule>,
        deadline: Duration,
        body: F,
    ) -> thread::JoinHandle<Result<RunOutput, ExecutorError>>
    where
        F: FnOnce(&mut Executor) -> Result<RunOutput, ExecutorError> + Send + 'static,
    {
        thread::spawn(move || {
            let mut executor = Executor::new(config_for(rank, world, deadline), links, schedules)?;
            body(&mut executor)
        })
    }

    fn allocation(name: &str, va: u64, bytes: u64, memory: u64) -> DeviceRange {
        DeviceRange {
            name: name.into(),
            va,
            bytes,
            memory,
        }
    }

    fn view(
        name: &str,
        dtype: &str,
        bytes: u64,
        allocation: &str,
        offset: u64,
        va: u64,
    ) -> ScheduledTensor {
        ScheduledTensor {
            name: name.into(),
            dtype: dtype.into(),
            bytes,
            allocation: allocation.into(),
            offset,
            va: Some(VaRange::new(va, bytes)),
        }
    }

    fn section(
        rank: RankId,
        tensors: Vec<ScheduledTensor>,
        devices: Vec<DeviceRange>,
        va_ranges: Vec<VaRange>,
    ) -> RankSection {
        RankSection {
            rank,
            tensors,
            devices,
            va_ranges,
        }
    }

    /// A valid two-rank world: four dtypes on each rank, a distinct view set per
    /// rank, disjoint reservations and owned allocations, and rank 1 mapping
    /// rank 0's first allocation as PEER.
    fn world_table() -> PlanTable {
        let first = section(
            0,
            vec![
                view("w_f32", "f32", 16, "a0", 0, 0x1_0000),
                view("w_f64", "f64", 16, "b0", 0, 0x1_0100),
                view("w_i32", "i32", 12, "c0", 0, 0x1_0200),
                view("w_i64", "i64", 16, "d0", 0, 0x1_0300),
                view("w_shape", "f32", 16, "a0", 16, 0x1_0010),
            ],
            vec![
                allocation("a0", 0x1_0000, 0x100, 0),
                allocation("b0", 0x1_0100, 0x100, 0),
                allocation("c0", 0x1_0200, 0x100, 0),
                allocation("d0", 0x1_0300, 0x100, 0),
            ],
            vec![VaRange::new(0x1_0000, 0x1000)],
        );
        let second = section(
            1,
            vec![
                view("w1_f32", "f32", 16, "a1", 0, 0x2_0000),
                view("w1_f64", "f64", 16, "b1", 0, 0x2_0100),
                view("w1_i32", "i32", 12, "c1", 0, 0x2_0200),
                view("w1_i64", "i64", 16, "d1", 0, 0x2_0300),
                view("w1_shape", "f32", 16, "a1", 16, 0x2_0010),
                view("w1_only", "f32", 16, "e1", 0, 0x2_0400),
                view("w1_peer", "f32", 16, "peer0", 0, 0x1_0000),
            ],
            vec![
                allocation("a1", 0x2_0000, 0x100, 0),
                allocation("b1", 0x2_0100, 0x100, 0),
                allocation("c1", 0x2_0200, 0x100, 0),
                allocation("d1", 0x2_0300, 0x100, 0),
                allocation("e1", 0x2_0400, 0x100, 0),
                allocation("peer0", 0x1_0000, 0x100, 2),
            ],
            vec![VaRange::new(0x2_0000, 0x1000)],
        );
        PlanTable {
            declared_tp: 2,
            sections: vec![first, second],
        }
    }

    fn schedules() -> Vec<RankSchedule> {
        RankSchedule::for_world(&world_table())
            .expect("valid two-rank schedule")
            .to_vec()
    }

    /// A valid four-rank world: each rank owns one disjoint reservation and
    /// allocation, and rank 3 maps rank 0's allocation as PEER, proving that a
    /// peer mapping may be backed by any other rank.
    fn four_schedules() -> Vec<RankSchedule> {
        let mut schedules = Vec::new();
        for rank in 0..4usize {
            let base = 0x1_0000 + rank as u64 * 0x1_0000;
            let mut steps = vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(base, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation(&format!("a{rank}"), base, 0x100, 0),
                },
            ];
            if rank == 3 {
                steps.push(ScheduleStep::MapPeer {
                    allocation: allocation("peer0", 0x1_0000, 0x100, 2),
                });
            }
            steps.push(ScheduleStep::View {
                tensor: view(&format!("w{rank}"), "f32", 16, &format!("a{rank}"), 0, base),
            });
            if rank == 3 {
                steps.push(ScheduleStep::View {
                    tensor: view("w3_peer", "f32", 16, "peer0", 0, 0x1_0000),
                });
            }
            schedules.push(RankSchedule { rank, steps });
        }
        schedules
    }

    fn view_names(schedule: &RankSchedule) -> Vec<&str> {
        schedule
            .steps
            .iter()
            .filter_map(|step| match step {
                ScheduleStep::View { tensor } => Some(tensor.name.as_str()),
                _ => None,
            })
            .collect()
    }

    fn reduced<'a>(output: &'a ExchangeOutput, view: &str) -> &'a DataTensor {
        match output {
            ExchangeOutput::Reduced { view: name, tensor } if name == view => tensor,
            other => panic!("expected reduced {view}, got {other:?}"),
        }
    }

    fn gathered<'a>(output: &'a ExchangeOutput, view: &str) -> &'a [DataTensor] {
        match output {
            ExchangeOutput::Gathered {
                view: name,
                tensors,
            } if name == view => tensors,
            other => panic!("expected gathered {view}, got {other:?}"),
        }
    }

    fn received<'a>(output: &'a ExchangeOutput, view: &str) -> &'a DataTensor {
        match output {
            ExchangeOutput::Received { view: name, tensor } if name == view => tensor,
            other => panic!("expected received {view}, got {other:?}"),
        }
    }

    fn sent(output: &ExchangeOutput, view: &str) {
        match output {
            ExchangeOutput::Sent { view: name } if name == view => {}
            other => panic!("expected sent {view}, got {other:?}"),
        }
    }

    fn f32_tensor(shape: &[usize], data: &[f32]) -> DataTensor {
        DataTensor::f32(shape.to_vec(), data.to_vec()).expect("valid f32 tensor")
    }

    fn f64_tensor(shape: &[usize], data: &[f64]) -> DataTensor {
        DataTensor::f64(shape.to_vec(), data.to_vec()).expect("valid f64 tensor")
    }

    fn i32_tensor(shape: &[usize], data: &[i32]) -> DataTensor {
        DataTensor::i32(shape.to_vec(), data.to_vec()).expect("valid i32 tensor")
    }

    fn i64_tensor(shape: &[usize], data: &[i64]) -> DataTensor {
        DataTensor::i64(shape.to_vec(), data.to_vec()).expect("valid i64 tensor")
    }

    fn assert_f32(tensor: &DataTensor, shape: &[usize], data: &[f32]) {
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::F32(values) => assert_eq!(values, data),
            other => panic!("expected f32 data, got {other:?}"),
        }
    }

    fn assert_f64(tensor: &DataTensor, shape: &[usize], data: &[f64]) {
        assert_eq!(tensor.dtype(), DType::F64);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::F64(values) => assert_eq!(values, data),
            other => panic!("expected f64 data, got {other:?}"),
        }
    }

    fn assert_i32(tensor: &DataTensor, shape: &[usize], data: &[i32]) {
        assert_eq!(tensor.dtype(), DType::I32);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::I32(values) => assert_eq!(values, data),
            other => panic!("expected i32 data, got {other:?}"),
        }
    }

    fn assert_i64(tensor: &DataTensor, shape: &[usize], data: &[i64]) {
        assert_eq!(tensor.dtype(), DType::I64);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::I64(values) => assert_eq!(values, data),
            other => panic!("expected i64 data, got {other:?}"),
        }
    }

    fn simple_schedule(
        rank: RankId,
        reservation_base: u64,
        allocation_name: &str,
        allocation_base: u64,
        tensor_name: &str,
    ) -> RankSchedule {
        simple_schedule_view(
            rank,
            reservation_base,
            allocation_name,
            allocation_base,
            tensor_name,
            "f32",
            4,
        )
    }

    fn simple_schedule_view(
        rank: RankId,
        reservation_base: u64,
        allocation_name: &str,
        allocation_base: u64,
        tensor_name: &str,
        dtype: &str,
        bytes: u64,
    ) -> RankSchedule {
        let allocation = allocation(allocation_name, allocation_base, 0x100, 0);
        let tensor = view(
            tensor_name,
            dtype,
            bytes,
            allocation_name,
            0,
            allocation_base,
        );
        RankSchedule {
            rank,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(reservation_base, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation.clone(),
                },
                ScheduleStep::View { tensor },
            ],
        }
    }

    fn assert_no_bytes(links: &RankLinks) {
        let mut probe = links
            .peers()
            .next()
            .expect("peer")
            .stream()
            .try_clone()
            .expect("clone");
        probe
            .set_read_timeout(Some(Duration::from_millis(50)))
            .expect("read timeout");
        let mut byte = [0u8; 1];
        match probe.read(&mut byte) {
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            other => panic!("a refused program wrote bytes to the peer: {other:?}"),
        }
    }

    // ------------------------------------------------------ valid execution

    #[test]
    fn every_dtype_all_reduces_and_all_gathers_in_rank_order() {
        let (links0, links1) = two_links();
        let schedule = schedules();

        let first = spawn_executor(0, links0, schedule.clone(), DEADLINE, |executor| {
            let t32 = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            let t64 = f64_tensor(&[2], &[1.5, -2.5]);
            let ti32 = i32_tensor(&[3], &[1, 2, 3]);
            let ti64 = i64_tensor(&[2], &[10, 20]);
            let steps = [
                ExchangeStep::AllReduceSum {
                    view: "w_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllReduceSum {
                    view: "w_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w_i64",
                    tensor: &ti64,
                },
                ExchangeStep::AllGather {
                    view: "w_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllGather {
                    view: "w_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllGather {
                    view: "w_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllGather {
                    view: "w_i64",
                    tensor: &ti64,
                },
            ];
            executor.run(&steps)
        });
        let second = spawn_executor(1, links1, schedule, DEADLINE, |executor| {
            let t32 = f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]);
            let t64 = f64_tensor(&[2], &[0.5, 2.5]);
            let ti32 = i32_tensor(&[3], &[10, 20, 30]);
            let ti64 = i64_tensor(&[2], &[1, 2]);
            let steps = [
                ExchangeStep::AllReduceSum {
                    view: "w1_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w1_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllReduceSum {
                    view: "w1_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w1_i64",
                    tensor: &ti64,
                },
                ExchangeStep::AllGather {
                    view: "w1_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllGather {
                    view: "w1_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllGather {
                    view: "w1_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllGather {
                    view: "w1_i64",
                    tensor: &ti64,
                },
            ];
            executor.run(&steps)
        });

        let output0 = first.join().expect("rank 0 thread").expect("rank 0 run");
        let output1 = second.join().expect("rank 1 thread").expect("rank 1 run");
        assert_eq!(output0.rank, 0);
        assert_eq!(output1.rank, 1);
        assert_eq!(output0.steps.len(), 8);
        assert_eq!(output1.steps.len(), 8);

        assert_f32(
            reduced(&output0.steps[0], "w_f32"),
            &[4],
            &[11.0, 22.0, 33.0, 44.0],
        );
        assert_f64(reduced(&output0.steps[1], "w_f64"), &[2], &[2.0, 0.0]);
        assert_i32(reduced(&output0.steps[2], "w_i32"), &[3], &[11, 22, 33]);
        assert_i64(reduced(&output0.steps[3], "w_i64"), &[2], &[11, 22]);

        assert_eq!(
            gathered(&output0.steps[4], "w_f32"),
            &[
                f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]),
                f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]),
            ]
        );
        assert_eq!(
            gathered(&output0.steps[5], "w_f64"),
            &[
                f64_tensor(&[2], &[1.5, -2.5]),
                f64_tensor(&[2], &[0.5, 2.5]),
            ]
        );
        assert_eq!(
            gathered(&output0.steps[6], "w_i32"),
            &[
                i32_tensor(&[3], &[1, 2, 3]),
                i32_tensor(&[3], &[10, 20, 30]),
            ]
        );
        assert_eq!(
            gathered(&output0.steps[7], "w_i64"),
            &[i64_tensor(&[2], &[10, 20]), i64_tensor(&[2], &[1, 2])]
        );

        assert_f32(
            reduced(&output1.steps[0], "w1_f32"),
            &[4],
            &[11.0, 22.0, 33.0, 44.0],
        );
        assert_f64(reduced(&output1.steps[1], "w1_f64"), &[2], &[2.0, 0.0]);
        assert_i32(reduced(&output1.steps[2], "w1_i32"), &[3], &[11, 22, 33]);
        assert_i64(reduced(&output1.steps[3], "w1_i64"), &[2], &[11, 22]);
        assert_eq!(
            gathered(&output1.steps[4], "w1_f32"),
            &[
                f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]),
                f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]),
            ]
        );
        assert_eq!(
            gathered(&output1.steps[5], "w1_f64"),
            &[
                f64_tensor(&[2], &[1.5, -2.5]),
                f64_tensor(&[2], &[0.5, 2.5]),
            ]
        );
        assert_eq!(
            gathered(&output1.steps[6], "w1_i32"),
            &[
                i32_tensor(&[3], &[1, 2, 3]),
                i32_tensor(&[3], &[10, 20, 30]),
            ]
        );
        assert_eq!(
            gathered(&output1.steps[7], "w1_i64"),
            &[i64_tensor(&[2], &[10, 20]), i64_tensor(&[2], &[1, 2])]
        );
    }

    #[test]
    fn mixed_send_and_receive_steps_preserve_program_order_and_every_dtype() {
        let (links0, links1) = two_links();
        let schedule = schedules();

        let first = spawn_executor(0, links0, schedule.clone(), DEADLINE, |executor| {
            let f64 = f64_tensor(&[2], &[1.5, -2.5]);
            let i64 = i64_tensor(&[2], &[7, 8]);
            let i32_expected = TensorDescriptor::new(DType::I32, vec![3]).unwrap();
            let f32_expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
            let steps = [
                ExchangeStep::Send {
                    peer: 1,
                    view: "w_f64",
                    tensor: &f64,
                },
                ExchangeStep::Recv {
                    peer: 1,
                    view: "w_i32",
                    expected: &i32_expected,
                },
                ExchangeStep::Send {
                    peer: 1,
                    view: "w_i64",
                    tensor: &i64,
                },
                ExchangeStep::Recv {
                    peer: 1,
                    view: "w_shape",
                    expected: &f32_expected,
                },
            ];
            executor.run(&steps)
        });
        let second = spawn_executor(1, links1, schedule, DEADLINE, |executor| {
            let i32 = i32_tensor(&[3], &[3, 4, 5]);
            let f32 = f32_tensor(&[4], &[9.0, 8.0, 7.0, 6.0]);
            let f64_expected = TensorDescriptor::new(DType::F64, vec![2]).unwrap();
            let i64_expected = TensorDescriptor::new(DType::I64, vec![2]).unwrap();
            let steps = [
                ExchangeStep::Recv {
                    peer: 0,
                    view: "w1_f64",
                    expected: &f64_expected,
                },
                ExchangeStep::Send {
                    peer: 0,
                    view: "w1_i32",
                    tensor: &i32,
                },
                ExchangeStep::Recv {
                    peer: 0,
                    view: "w1_i64",
                    expected: &i64_expected,
                },
                ExchangeStep::Send {
                    peer: 0,
                    view: "w1_f32",
                    tensor: &f32,
                },
            ];
            executor.run(&steps)
        });

        let output0 = first.join().expect("rank 0 thread").expect("rank 0 run");
        let output1 = second.join().expect("rank 1 thread").expect("rank 1 run");

        sent(&output0.steps[0], "w_f64");
        assert_i32(received(&output0.steps[1], "w_i32"), &[3], &[3, 4, 5]);
        sent(&output0.steps[2], "w_i64");
        assert_f32(
            received(&output0.steps[3], "w_shape"),
            &[4],
            &[9.0, 8.0, 7.0, 6.0],
        );

        assert_f64(received(&output1.steps[0], "w1_f64"), &[2], &[1.5, -2.5]);
        sent(&output1.steps[1], "w1_i32");
        assert_i64(received(&output1.steps[2], "w1_i64"), &[2], &[7, 8]);
        sent(&output1.steps[3], "w1_f32");
    }

    #[test]
    fn placement_matches_the_independent_schedule_and_ownership_is_disjoint() {
        let schedule = schedules();
        let (links0, links1) = two_links();
        let output0 = spawn_executor(0, links0, schedule.clone(), DEADLINE, |executor| {
            executor.run(&[])
        })
        .join()
        .expect("thread")
        .expect("run");
        let output1 = spawn_executor(1, links1, schedule.clone(), DEADLINE, |executor| {
            executor.run(&[])
        })
        .join()
        .expect("thread")
        .expect("run");

        for (rank, output) in [(0, &output0), (1, &output1)] {
            assert_eq!(output.placement.rank, rank);
            assert_eq!(
                output
                    .placement
                    .views
                    .iter()
                    .map(|view| view.tensor.name.as_str())
                    .collect::<Vec<_>>(),
                view_names(&schedule[rank])
            );
            for (expected, placed) in schedule[rank]
                .steps
                .iter()
                .filter_map(|step| match step {
                    ScheduleStep::View { tensor } => Some(tensor),
                    _ => None,
                })
                .zip(&output.placement.views)
            {
                assert_eq!(&placed.tensor, expected);
                let allocation_index = placed
                    .allocation_index
                    .expect("this test's views are allocation-backed");
                let allocation = &output.placement.allocations[allocation_index];
                assert_eq!(allocation.allocation.name, placed.tensor.allocation);
                if let Some(va) = placed.tensor.va {
                    assert_eq!(
                        va,
                        VaRange::new(
                            allocation.allocation.va + placed.tensor.offset,
                            placed.tensor.bytes
                        )
                    );
                }
            }
        }

        assert_eq!(
            output0.placement.reservations,
            vec![VaRange::new(0x1_0000, 0x1000)]
        );
        assert_eq!(
            output1.placement.reservations,
            vec![VaRange::new(0x2_0000, 0x1000)]
        );
        assert!(!output0
            .placement
            .allocations
            .iter()
            .any(|allocation| allocation.peer));
        let mapped = output1
            .placement
            .allocations
            .iter()
            .find(|allocation| allocation.peer)
            .expect("rank 1 maps a peer allocation");
        assert_eq!(mapped.allocation.name, "peer0");
        assert_eq!(mapped.allocation.va, 0x1_0000);
        assert_eq!(mapped.allocation.bytes, 0x100);
        let owner = output0
            .placement
            .allocations
            .iter()
            .find(|allocation| allocation.allocation.name == "a0")
            .expect("rank 0 owns a0");
        assert_eq!(owner.allocation.va, mapped.allocation.va);
        assert_eq!(owner.allocation.bytes, mapped.allocation.bytes);

        let names0: BTreeSet<&str> = view_names(&schedule[0]).into_iter().collect();
        let names1: BTreeSet<&str> = view_names(&schedule[1]).into_iter().collect();
        assert!(names0.is_disjoint(&names1));
        assert_eq!(
            names0.len(),
            schedule[0]
                .steps
                .iter()
                .filter(|step| matches!(step, ScheduleStep::View { .. }))
                .count()
        );
    }

    #[test]
    fn four_rank_all_reduce_and_all_gather_are_rank_ordered() {
        let schedules = four_schedules();
        let mut links = four_links().into_iter();
        let mut handles = Vec::new();
        for rank in 0..4 {
            let rank_links = links.next().expect("rank links");
            let schedules = schedules.clone();
            handles.push(spawn_executor_world(
                rank,
                4,
                rank_links,
                schedules,
                DEADLINE,
                move |executor| {
                    let peers: Vec<RankId> = executor.peer_ranks().collect();
                    assert_eq!(
                        peers,
                        (0..4).filter(|peer| *peer != rank).collect::<Vec<_>>()
                    );
                    assert_eq!(executor.schedule().rank, rank);
                    assert_eq!(
                        executor.schedule_of(rank).map(|schedule| schedule.rank),
                        Some(rank)
                    );
                    assert_eq!(
                        executor
                            .schedule_of((rank + 1) % 4)
                            .map(|schedule| schedule.rank),
                        Some((rank + 1) % 4)
                    );
                    assert!(executor.schedule_of(4).is_none());

                    let view = format!("w{rank}");
                    let data: Vec<f32> =
                        (0..4).map(|index| (rank * 4 + index + 1) as f32).collect();
                    let tensor = f32_tensor(&[4], &data);
                    let steps = [
                        ExchangeStep::AllReduceSum {
                            view: &view,
                            tensor: &tensor,
                        },
                        ExchangeStep::AllGather {
                            view: &view,
                            tensor: &tensor,
                        },
                    ];
                    executor.run(&steps)
                },
            ));
        }

        let mut outputs = Vec::new();
        for handle in handles {
            outputs.push(handle.join().expect("rank thread").expect("rank run"));
        }

        let expected: Vec<DataTensor> = (0..4)
            .map(|rank| {
                let data: Vec<f32> = (0..4).map(|index| (rank * 4 + index + 1) as f32).collect();
                f32_tensor(&[4], &data)
            })
            .collect();

        for (rank, output) in outputs.iter().enumerate() {
            assert_eq!(output.rank, rank);
            assert_eq!(output.steps.len(), 2);
            let view = format!("w{rank}");
            assert_f32(
                reduced(&output.steps[0], &view),
                &[4],
                &[28.0, 32.0, 36.0, 40.0],
            );
            let gathered = gathered(&output.steps[1], &view);
            assert_eq!(gathered, expected.as_slice());
            assert_eq!(&gathered[rank], &expected[rank]);
        }
    }

    // ------------------------------------------------------ construction refusals

    #[test]
    fn wrong_rank_is_refused_before_any_exchange() {
        let (links0, _links1) = two_links();
        let error = Executor::new(config(1, DEADLINE), links0, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::RankMismatch {
                    expected: 1,
                    actual: 0,
                    origin: "rendezvous links"
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn wrong_world_protocol_and_model_are_refused_before_any_exchange() {
        let (links, _) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_world_size(0), links, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::UnsupportedWorld {
                    expected: 1,
                    actual: 0
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_world_size(3), links, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::WorldSizeMismatch {
                    expected: 3,
                    actual: 2
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE).with_protocol_version(PROTOCOL_VERSION + 1),
            links,
            schedules(),
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ProtocolMismatch { .. }),
            "{error}"
        );

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE).with_model_id("other-model"),
            links,
            schedules(),
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ModelMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn incomplete_peer_set_is_refused() {
        // A production RankLinks is only returned after every peer completed
        // the handshake, so an incomplete live value cannot be constructed.
        // The constructor's exact-set check is exercised directly, and the
        // full set from real loopback links is accepted.
        let error = validate_peer_set(0, 2, &[]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
        let error = validate_peer_set(0, 2, &[0]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
        let error = validate_peer_set(0, 2, &[1, 1]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
        validate_peer_set(0, 2, &[1]).unwrap();
        validate_peer_set(1, 2, &[0]).unwrap();

        // N-rank: every other rank exactly once, whatever the input order.
        validate_peer_set(0, 4, &[3, 1, 2]).unwrap();
        validate_peer_set(2, 4, &[0, 1, 3]).unwrap();
        for (rank, actual) in [
            (0, vec![1, 2]),
            (0, vec![1, 2, 2, 3]),
            (3, vec![0, 1, 2, 3]),
            (1, vec![0, 2, 3, 4]),
        ] {
            let error = validate_peer_set(rank, 4, &actual).unwrap_err();
            assert!(
                matches!(error, ExecutorError::IncompletePeerSet { .. }),
                "{error}"
            );
        }

        let (links0, links1) = two_links();
        validate_peer_set(0, 2, &links0.peer_ranks().collect::<Vec<_>>()).unwrap();
        validate_peer_set(1, 2, &links1.peer_ranks().collect::<Vec<_>>()).unwrap();

        // Exercise the constructor's own peer-set arm with a real link value
        // and the only peer snapshot that production transport cannot produce.
        let (links0, _links1) = two_links();
        let error = Executor::build(config(0, DEADLINE), links0, schedules(), &[]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
    }

    #[test]
    fn links_from_a_three_rank_world_are_refused_by_world_size() {
        let mut links = three_links();
        let rank0 = links.remove(0);
        let error = Executor::new(config(0, DEADLINE), rank0, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::WorldSizeMismatch {
                    expected: 2,
                    actual: 3
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn invalid_schedules_are_refused_without_exchange() {
        let out_of_order = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Allocate {
                    allocation: allocation("a", 0x1000, 0x100, 0),
                },
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 4, "a", 0, 0x1000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&out_of_order),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let unknown_view = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 4, "missing", 0, 0x1000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&unknown_view),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let bad_peer = RankSchedule {
            rank: 1,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x2_0000, 0x1000),
                },
                ScheduleStep::MapPeer {
                    allocation: allocation("ghost", 0x9_0000, 0x100, 2),
                },
                ScheduleStep::View {
                    tensor: view("ghost_view", "f32", 4, "ghost", 0, 0x9_0000),
                },
            ],
        };
        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "local"),
                bad_peer,
            ],
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::UnbackedPeerMapping { .. }),
            "{error}"
        );

        let outside_allocation = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation("a", 0x1000, 16, 0),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 32, "a", 0, 0x1000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&outside_allocation),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let wrong_va = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation("a", 0x1000, 0x100, 0),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 4, "a", 0, 0x2000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&wrong_va),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "shared"),
                simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "shared"),
            ],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::DuplicateTensorOwnership {
                    first_rank: 0,
                    second_rank: 1,
                    ..
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![
                simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "one"),
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "zero"),
            ],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleSlotMismatch {
                    slot: 0,
                    expected: 0,
                    actual: 1
                }
            ),
            "{error}"
        );

        // Negative controls: a missing rank schedule, an empty table and a
        // duplicated rank schedule.
        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "solo")],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleCount {
                    expected: 2,
                    actual: 1
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error =
            Executor::new(config(0, DEADLINE), links, Vec::<RankSchedule>::new()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleCount {
                    expected: 2,
                    actual: 0
                }
            ),
            "{error}"
        );

        let duplicated = simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "again");
        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![duplicated.clone(), duplicated],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleSlotMismatch {
                    slot: 1,
                    expected: 1,
                    actual: 0
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn shared_va_mode_still_refuses_unbacked_peer_mapping() {
        // `shared_va_across_ranks` skipped the whole world check,
        // so an unbacked PEER mapping was accepted in the ABI5/rank-check
        // mode. Only same-process VA disjointness may be skipped.
        let unbacked_peer = RankSchedule {
            rank: 1,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x2_0000, 0x1000),
                },
                ScheduleStep::MapPeer {
                    allocation: allocation("ghost", 0x9_0000, 0x100, 2),
                },
                ScheduleStep::View {
                    tensor: view("ghost_view", "f32", 4, "ghost", 0, 0x9_0000),
                },
            ],
        };
        let (_, links) = two_links();
        let error = Executor::new(
            config(1, DEADLINE).with_shared_va_across_ranks(true),
            links,
            vec![
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "local"),
                unbacked_peer,
            ],
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::UnbackedPeerMapping { .. }),
            "shared-VA mode accepted an unbacked PEER mapping: {error}"
        );
    }

    #[test]
    fn shared_va_mode_accepts_a_backed_peer_mapping() {
        // The positive control: the same mode that refuses an unbacked
        // mapping still accepts a PEER mapping owned by another rank.
        let (_, links) = two_links();
        let executor = Executor::new(
            config(1, DEADLINE).with_shared_va_across_ranks(true),
            links,
            schedules(),
        )
        .expect("a backed PEER mapping remains valid in shared-VA mode");
        let peer = executor
            .placement
            .allocations
            .iter()
            .find(|allocation| allocation.peer)
            .expect("rank 1 maps rank 0's a0 as PEER");
        assert_eq!(peer.allocation.name, "peer0");
        assert_eq!(peer.allocation.va, 0x1_0000);
    }

    #[test]
    fn shared_va_mode_skips_only_same_process_va_disjointness() {
        // Two ranks with identical reservations and owned VAs are invalid in
        // one process and legitimate when each rank has its own address space.
        let same_va = vec![
            simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "left"),
            simple_schedule(1, 0x1_0000, "a1", 0x1_0000, "right"),
        ];
        let (links, _) = two_links();
        let error = Executor::new(config(0, DEADLINE), links, same_va.clone()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidSchedule { ref detail, .. }
                    if detail.contains("reservation overlaps")
            ),
            "{error}"
        );

        let (links, _) = two_links();
        Executor::new(
            config(0, DEADLINE).with_shared_va_across_ranks(true),
            links,
            same_va,
        )
        .expect("separate-process ranks may map the same VA");
    }

    #[test]
    fn shared_va_mode_uses_rank_local_tensor_names() {
        // ABI5 rank bodies legitimately reuse buffer names (for example
        // `completion_records`), so ownership is one-owner-per-name *within*
        // a rank. The same-process namespace still refuses a duplicate.
        let duplicate_names = vec![
            simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "completion_records"),
            simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "completion_records"),
        ];
        let (links, _) = two_links();
        let error = Executor::new(config(0, DEADLINE), links, duplicate_names.clone()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::DuplicateTensorOwnership {
                    first_rank: 0,
                    second_rank: 1,
                    ..
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        Executor::new(
            config(0, DEADLINE).with_shared_va_across_ranks(true),
            links,
            duplicate_names,
        )
        .expect("separate-process ranks may reuse a rank-local tensor name");
    }

    #[test]
    fn a_wrong_schedule_count_is_refused_in_a_four_rank_world() {
        let links = four_links();
        let mut links = links.into_iter();
        let rank0 = links.next().expect("rank 0 links");
        let full = four_schedules();
        let short = full[..3].to_vec();
        let error = Executor::new(config_for(0, 4, DEADLINE), rank0, short).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleCount {
                    expected: 4,
                    actual: 3
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn wrong_exchange_peers_are_refused_before_any_exchange() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);

        // Self.
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 0,
                view: "w_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidPeer {
                    step: 0,
                    rank: 0,
                    peer: 0,
                    world: 2
                }
            ),
            "{error}"
        );
        assert_no_bytes(&links1);

        // Out of the declared world.
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 7,
                view: "w_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidPeer {
                    step: 0,
                    rank: 0,
                    peer: 7,
                    world: 2
                }
            ),
            "{error}"
        );
        assert_no_bytes(&links1);

        // Someone inside the world but absent from this link table. Production
        // transport returns a link to every other rank, so the decision
        // function is exercised directly with a smaller peer snapshot.
        let error = check_exchange_peer(3, 0, 2, 4, &[1, 3]).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidPeer {
                    step: 3,
                    rank: 0,
                    peer: 2,
                    world: 4
                }
            ),
            "{error}"
        );
        check_exchange_peer(0, 0, 1, 2, &[1]).unwrap();
        check_exchange_peer(0, 2, 3, 4, &[0, 1, 3]).unwrap();

        // The refusal did not poison the executor: a valid peer still works.
        let output = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .expect("a valid peer still exchanges");
        sent(&output.steps[0], "w_f32");
    }

    // ------------------------------------------------------ program preflight

    #[test]
    fn peer_owned_and_mismatched_views_are_refused_before_exchange() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w1_only",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::UnknownView {
                    step: 0,
                    rank: 0,
                    ..
                }
            ),
            "{error}"
        );

        // The local refusal wrote nothing; the peer's socket has no bytes.
        assert_no_bytes(&links1);

        let (links0, _links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let wrong_dtype = f64_tensor(&[2], &[1.0, 2.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &wrong_dtype,
            }])
            .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ViewTensorMismatch { .. }),
            "{error}"
        );

        let (links0, _links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let wrong_bytes = f32_tensor(&[3], &[1.0, 2.0, 3.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &wrong_bytes,
            }])
            .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ViewTensorMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn whole_program_preflight_refuses_a_late_invalid_step_without_writing() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[
                ExchangeStep::Send {
                    peer: 1,
                    view: "w_f32",
                    tensor: &tensor,
                },
                ExchangeStep::Send {
                    peer: 1,
                    view: "w1_only",
                    tensor: &tensor,
                },
            ])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::UnknownView {
                    step: 1,
                    rank: 0,
                    ..
                }
            ),
            "{error}"
        );
        assert_no_bytes(&links1);

        // A preflight refusal happens before any exchange and does not poison;
        // a corrected program can still exchange on the same links, proving the
        // refused program left the stream synchronised at a frame boundary.
        let output = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .expect("corrected program runs on the same links");
        sent(&output.steps[0], "w_f32");
    }

    #[test]
    fn unclassified_dtype_descriptor_mismatch_and_frame_limit_are_refused() {
        let (links0, links1) = two_links();
        let mut executor = Executor::new(
            config(0, DEADLINE),
            links0,
            vec![
                simple_schedule_view(0, 0x1_0000, "a0", 0x1_0000, "bf16_view", "bf16", 16),
                simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "peer_view"),
            ],
        )
        .expect("valid bf16 schedule");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "bf16_view",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(&error, ExecutorError::UnsupportedViewDtype { step: 0, .. }),
            "{error}"
        );
        assert_no_bytes(&links1);

        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let expected = TensorDescriptor::new(DType::F64, vec![2]).expect("descriptor");
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 1,
                view: "w_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::ViewDescriptorMismatch { step: 0, .. }
            ),
            "{error}"
        );
        assert_no_bytes(&links1);

        let (links0, links1) = two_links();
        let mut executor = Executor::new(
            config(0, DEADLINE).with_limits(FrameLimits::new(8).expect("limit")),
            links0,
            schedules(),
        )
        .expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::OversizedFrame { .. })
            ),
            "{error}"
        );
        assert_no_bytes(&links1);
    }

    #[test]
    fn collective_transport_failures_are_frame_errors_and_poison() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(1, Duration::from_millis(150)), links1, schedules())
                .expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::AllReduceSum {
                view: "w1_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
        assert!(matches!(
            executor.run(&[]).unwrap_err(),
            ExecutorError::Poisoned
        ));
        drop(links0);

        let (links0, links1) = two_links();
        drop(links0);
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let error = executor
            .run(&[ExchangeStep::AllReduceSum {
                view: "w1_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(
                        source.as_ref(),
                        FrameError::Closed { .. }
                            | FrameError::Truncated { .. }
                            | FrameError::Io { .. }
                    )
            ),
            "{error}"
        );

        let (links0, links1) = two_links();
        let mut writer = links0
            .peer(1)
            .expect("peer")
            .stream()
            .try_clone()
            .expect("clone");
        writer
            .write_all(&[0u8; 32])
            .expect("write malformed header");
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let error = executor
            .run(&[ExchangeStep::AllReduceSum {
                view: "w1_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::BadMagic)
            ),
            "{error}"
        );
    }

    #[test]
    fn deadline_expired_before_the_first_step_is_typed() {
        let (links0, _links1) = two_links();
        let mut executor = Executor::new(config(0, Duration::from_nanos(1)), links0, schedules())
            .expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(&error, ExecutorError::DeadlineExpired { step: 0, .. }),
            "{error}"
        );
    }

    #[test]
    fn collective_adapter_reports_expired_deadline_without_a_frame_error() {
        let (mut links0, _links1) = two_links();
        let end = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .expect("a past instant");
        let mut link = ExecutorLink::new(&mut links0, 0, 2, limits(), end, DEADLINE);
        let error = link.budget(1).unwrap_err();
        assert_eq!(error, CollectiveError::Timeout(DEADLINE));
        assert!(link.deadline_expired());
        assert!(link.take_frame_error().is_none());
    }

    #[test]
    fn invalid_config_values_are_refused() {
        let (links0, _links1) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_world_size(0), links0, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::UnsupportedWorld {
                    expected: 1,
                    actual: 0
                }
            ),
            "{error}"
        );

        let (links0, _links1) = two_links();
        let error = Executor::new(config_for(4, 4, DEADLINE), links0, schedules()).unwrap_err();
        assert!(
            matches!(error, ExecutorError::ConfigRank { rank: 4, world: 4 }),
            "{error}"
        );

        let (links0, _links1) = two_links();
        let error = Executor::new(
            ExecutorConfig {
                rank: 2,
                ..config(0, DEADLINE)
            },
            links0,
            schedules(),
        )
        .unwrap_err();
        assert!(matches!(error, ExecutorError::ConfigRank { .. }), "{error}");

        let (links0, _links1) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_model_id(""), links0, schedules()).unwrap_err();
        assert!(matches!(error, ExecutorError::EmptyModelId), "{error}");

        let (links0, _links1) = two_links();
        let error = Executor::new(
            config(0, DEADLINE).with_deadline(Duration::ZERO),
            links0,
            schedules(),
        )
        .unwrap_err();
        assert!(matches!(error, ExecutorError::InvalidDeadline), "{error}");
    }

    // ------------------------------------------------------ transport failures

    #[test]
    fn malformed_frame_aborts_and_publishes_nothing() {
        let (links0, links1) = two_links();
        let mut writer = links0
            .peer(1)
            .expect("peer")
            .stream()
            .try_clone()
            .expect("clone");
        writer
            .write_all(&[0u8; 32])
            .expect("write malformed header");

        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::BadMagic)
            ),
            "{error}"
        );
        assert!(matches!(
            executor.run(&[]).unwrap_err(),
            ExecutorError::Poisoned
        ));
    }

    #[test]
    fn wrong_dtype_and_shape_abort_without_output() {
        let (links0, links1) = two_links();
        let sender = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let receiver = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let expected = TensorDescriptor::new(DType::F64, vec![2]).unwrap();
            executor.run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f64",
                expected: &expected,
            }])
        });
        let sender = sender.join().expect("sender thread");
        let error = receiver.join().expect("receiver thread").unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(source.as_ref(), FrameError::DtypeMismatch { .. })
            ),
            "{error}"
        );
        // Pairwise: the sender may have completed its own step. It makes no
        // claim that the receiver committed.
        let _ = sender;

        let (links0, links1) = two_links();
        let sender = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let receiver = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let expected = TensorDescriptor::new(DType::F32, vec![2, 2]).unwrap();
            executor.run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_shape",
                expected: &expected,
            }])
        });
        let _ = sender.join().expect("sender thread");
        let error = receiver.join().expect("receiver thread").unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(source.as_ref(), FrameError::ShapeMismatch { .. })
            ),
            "{error}"
        );
    }

    #[test]
    fn collective_dtype_mismatch_aborts_both_ranks() {
        let (links0, links1) = two_links();
        let first = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let second = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let tensor = f64_tensor(&[2], &[1.0, 2.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w1_f64",
                tensor: &tensor,
            }])
        });
        let error0 = first.join().expect("thread").unwrap_err();
        let error1 = second.join().expect("thread").unwrap_err();
        for error in [error0, error1] {
            assert!(
                matches!(
                    &error,
                    ExecutorError::Collective { source, .. }
                        if matches!(source.as_ref(), CollectiveError::DtypeMismatch { .. })
                ),
                "{error}"
            );
        }

        let (links0, links1) = two_links();
        let first = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let second = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w1_shape",
                tensor: &tensor,
            }])
        });
        let error0 = first.join().expect("thread").unwrap_err();
        let error1 = second.join().expect("thread").unwrap_err();
        for error in [error0, error1] {
            assert!(
                matches!(
                    &error,
                    ExecutorError::Collective { source, .. }
                        if matches!(source.as_ref(), CollectiveError::ShapeMismatch { .. })
                ),
                "{error}"
            );
        }
    }

    #[test]
    fn timeout_and_closed_link_abort_without_output() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(1, Duration::from_millis(150)), links1, schedules())
                .expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
        drop(links0);

        let (links0, links1) = two_links();
        drop(links0);
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(
                        source.as_ref(),
                        FrameError::Closed { .. } | FrameError::Io { .. }
                    )
            ),
            "{error}"
        );
    }

    #[test]
    fn later_step_timeout_publishes_nothing_while_the_peer_may_complete() {
        let (links0, links1) = two_links();
        let first = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            let output = executor.run(&[ExchangeStep::AllReduceSum {
                view: "w_f32",
                tensor: &tensor,
            }]);
            // Keep the link alive long enough for the peer's second step to
            // time out rather than observe EOF.
            thread::sleep(Duration::from_millis(400));
            output
        });
        let second = spawn_executor(
            1,
            links1,
            schedules(),
            Duration::from_millis(150),
            |executor| {
                let tensor = f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]);
                let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
                let steps = [
                    ExchangeStep::AllReduceSum {
                        view: "w1_f32",
                        tensor: &tensor,
                    },
                    ExchangeStep::Recv {
                        peer: 0,
                        view: "w1_f32",
                        expected: &expected,
                    },
                ];
                executor.run(&steps)
            },
        );
        let output0 = first.join().expect("thread").expect("rank 0 run");
        let error = second.join().expect("thread").unwrap_err();
        assert_eq!(output0.steps.len(), 1);
        assert_f32(
            reduced(&output0.steps[0], "w_f32"),
            &[4],
            &[11.0, 22.0, 33.0, 44.0],
        );
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 1, source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
    }

    #[test]
    fn one_deadline_covers_the_whole_run() {
        let (links0, links1) = two_links();
        let writer = thread::spawn(move || {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            thread::sleep(Duration::from_millis(1000));
            let _ = send_tensor(&links0, 1, &tensor, limits(), Duration::from_secs(1));
            thread::sleep(Duration::from_millis(1500));
            let _ = send_tensor(&links0, 1, &tensor, limits(), Duration::from_secs(1));
        });
        let mut executor = Executor::new(config(1, Duration::from_secs(2)), links1, schedules())
            .expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let steps = [
            ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            },
            ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            },
        ];
        let error = executor.run(&steps).unwrap_err();
        writer.join().expect("writer thread");
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 1, source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
    }
}
