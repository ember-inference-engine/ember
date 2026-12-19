//! Pure CPU N-rank executor: executed schedules plus bounded exchanges.
//!
//! This is the composition layer over four already-merged contracts:
//!
//! * [`crate::rank::schedule`] derives one schedule per rank (reserve,
//!   allocate/map, view) from a validated per-rank section table;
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

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::rank::collective::{
    self, all_gather, all_reduce_sum, CollectiveError, DType, Link, Tensor as DataTensor,
};
use crate::rank::plan::{find_cross_rank_overlap, DeviceRange, Tensor as ScheduledTensor, VaRange};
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
    local_views: HashMap<String, usize>,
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

        #[cfg(test)]
        use super::test_clock as Instant;
        let end = Instant::now()
            .checked_add(self.config.deadline)
            .ok_or(ExecutorError::InvalidDeadline)?;
        self.preflight(steps)?;

        let mut outputs = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            #[cfg(test)]
            super::test_clock::enter_step(index);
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
    #[cfg(test)]
    use super::test_clock as Instant;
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
    let mut allocation_names: HashMap<&str, usize> = HashMap::new();
    let mut views = Vec::new();
    let mut view_names: HashSet<&str> = HashSet::new();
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
                let slot = allocations.len();
                match allocation_names.entry(allocation.name.as_str()) {
                    Entry::Occupied(_) => {
                        return Err(invalid_schedule(
                            rank,
                            index,
                            "allocation name is repeated within this rank",
                        ));
                    }
                    Entry::Vacant(vacant) => {
                        vacant.insert(slot);
                    }
                }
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
                let slot = allocations.len();
                match allocation_names.entry(allocation.name.as_str()) {
                    Entry::Occupied(_) => {
                        return Err(invalid_schedule(
                            rank,
                            index,
                            "allocation name is repeated within this rank",
                        ));
                    }
                    Entry::Vacant(vacant) => {
                        vacant.insert(slot);
                    }
                }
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
    let total_views: usize = placements.iter().map(|p| p.views.len()).sum();
    let mut owners: HashMap<(&str, RankId), RankId> = HashMap::with_capacity(total_views);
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

    let any_peers = placements
        .iter()
        .any(|placement| placement.allocations.iter().any(|alloc| alloc.peer));
    if any_peers {
        // Track whether `(va, bytes)` is owned by one specific rank (`Some(owner)`)
        // or by at least two distinct ranks (`None`, in which case any rank has
        // another rank backing it).
        let total_owned: usize = placements
            .iter()
            .map(|p| p.allocations.iter().filter(|a| !a.peer).count())
            .sum();
        let mut owned_by_range: HashMap<(u64, u64), Option<RankId>> =
            HashMap::with_capacity(total_owned);
        for placement in placements {
            for candidate in &placement.allocations {
                if candidate.peer {
                    continue;
                }
                let key = (candidate.allocation.va, candidate.allocation.bytes);
                owned_by_range
                    .entry(key)
                    .and_modify(|owner| {
                        if let Some(existing) = *owner {
                            if existing != placement.rank {
                                *owner = None;
                            }
                        }
                    })
                    .or_insert(Some(placement.rank));
            }
        }

        for placement in placements {
            for allocation in &placement.allocations {
                if !allocation.peer {
                    continue;
                }
                let key = (allocation.allocation.va, allocation.allocation.bytes);
                let backed = match owned_by_range.get(&key) {
                    Some(Some(owner)) => *owner != placement.rank,
                    Some(None) => true,
                    None => false,
                };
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
    if let Some(((first_rank, ()), _)) =
        find_cross_rank_overlap(placements.iter().flat_map(|placement| {
            placement.reservations.iter().map(|range| {
                (
                    range.base,
                    range.base.saturating_add(range.bytes),
                    placement.rank,
                    (),
                )
            })
        }))
    {
        return Err(invalid_schedule(
            first_rank,
            0,
            "a reservation overlaps another rank's reservation",
        ));
    }

    if let Some(((first_rank, ()), _)) =
        find_cross_rank_overlap(placements.iter().flat_map(|placement| {
            placement
                .allocations
                .iter()
                .filter(|allocation| !allocation.peer && allocation.allocation.va != 0)
                .map(|allocation| {
                    (
                        allocation.allocation.va,
                        allocation
                            .allocation
                            .va
                            .saturating_add(allocation.allocation.bytes),
                        placement.rank,
                        (),
                    )
                })
        }))
    {
        return Err(invalid_schedule(
            first_rank,
            0,
            "an owned allocation overlaps the other rank's owned allocation",
        ));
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
        #[cfg(test)]
        use super::test_clock as Instant;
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
#[rustfmt::skip]
mod tests;
