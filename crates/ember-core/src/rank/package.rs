//! Per-rank package selection, signed shard spans, and the CPU rank probe.
//!
//! This module is the consumer half of the multi-rank packaging contract:
//!
//! * [`select_local_rank`] answers "which rank is this process?" from an
//!   explicit request, never from the fact that rank 0 happens to be first;
//! * [`stored_spans`] reads the per-rank signed `StoredData` ranges and
//!   refuses a package whose rank spans overlap or leave the payload;
//! * [`plan_rank`] selects one rank's signed directory and derives its
//!   `LoadPlan`/`LoadSchedule` without touching a device;
//! * [`run_rank_probe`] is the CPU reference execution: `N` real
//!   `RankSchedule`s (one per rank of the world), `N` loopback rendezvous
//!   listeners, and an all-reduce over a tensor every rank owns. Each rank
//!   contributes `rank + 1`, so the reduced value must be `N*(N+1)/2`. It
//!   proves every rank participates; it is not a graph launcher and makes no
//!   GPU claim.
//!
//! The product refusal is [`RankExecutionError`]: a build without rank-aware
//! graph lowering and a wired GPU executor must refuse a selected rank rather
//! than serve a partial model.

use std::time::Duration;

use thiserror::Error;

use crate::format6::StoredData;
use crate::payload::Metadata;
use crate::rank::collective::{DType, Tensor as DataTensor, TensorData};
use crate::rank::executor::{
    ExchangeOutput, ExchangeStep, Executor, ExecutorConfig, ExecutorError,
};
use crate::rank::schedule::{RankSchedule, ScheduleError};
use crate::rank::tensor_transport::FrameLimits;
use crate::rank::transport::{
    RankEndpoint, RankLinks, RankTable, Rendezvous, RendezvousConfig, RendezvousError,
    PROTOCOL_VERSION,
};
use crate::rank::{LoadRankPlan, RankId, RankSet};
use crate::Error;

/// A rank chosen for this process, plus the package degree it was checked
/// against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankSelection {
    pub rank: RankId,
    pub degree: usize,
}

/// Why a local rank could not be selected.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RankSelectionError {
    #[error("the package has no rank records")]
    NoRanks,

    #[error(
        "tensor-parallel package ({degree} ranks): select the local rank with --rank or \
         EMBER_RANK; ember does not assume rank 0"
    )]
    RankRequired { degree: usize },

    #[error("rank {rank} is outside 0..{degree} (the package declares {degree} rank(s))")]
    RankOutsidePackage { rank: RankId, degree: usize },

    #[error("EMBER_RANK is set to {value:?}, which is not a rank index")]
    EnvRankInvalid { value: String },
}

/// Resolve an explicit flag or `EMBER_RANK` to one optional rank request.
///
/// The parsing lives here so the CLI's environment read has one typed
/// implementation. An explicit flag wins over the environment.
pub fn requested_rank(
    flag: Option<RankId>,
    env: Option<&str>,
) -> std::result::Result<Option<RankId>, RankSelectionError> {
    if let Some(rank) = flag {
        return Ok(Some(rank));
    }
    let Some(raw) = env else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(RankSelectionError::EnvRankInvalid {
            value: raw.to_owned(),
        });
    }
    trimmed
        .parse::<RankId>()
        .map(Some)
        .map_err(|_| RankSelectionError::EnvRankInvalid {
            value: raw.to_owned(),
        })
}

/// Select the local rank. A single-rank package is rank 0 by construction; a
/// multi-rank package requires an explicit selection.
pub fn select_local_rank(
    degree: usize,
    requested: Option<RankId>,
) -> std::result::Result<RankSelection, RankSelectionError> {
    if degree == 0 {
        return Err(RankSelectionError::NoRanks);
    }
    let rank = match requested {
        Some(rank) => {
            if rank >= degree {
                return Err(RankSelectionError::RankOutsidePackage { rank, degree });
            }
            rank
        }
        None if degree == 1 => 0,
        None => return Err(RankSelectionError::RankRequired { degree }),
    };
    Ok(RankSelection { rank, degree })
}

/// One rank's signed weight range inside the primary payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankStoredSpan {
    pub rank: RankId,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// Why the per-rank signed shard spans are not a valid table.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RankSpanError {
    #[error(
        "format 4 carries no per-rank StoredData span; shard spans are a format-6 signed field"
    )]
    NotFormat6,

    #[error(
        "rank section {position} declares stored rank {declared}; rank spans must be in rank order"
    )]
    OutOfOrder { position: usize, declared: u64 },

    #[error("rank {rank} has no primary-payload weight span; a servable rank must own weights")]
    EmptyRank { rank: RankId },

    #[error(
        "rank {rank} splits its primary weights across {parts} parts; the rank span is          ambiguous, so a consumer cannot state one range"
    )]
    MultiPart { rank: RankId, parts: usize },

    #[error("rank {rank} stored span {offset:#x}+{bytes} exceeds the {payload_len} B payload")]
    OutsidePayload {
        rank: RankId,
        offset: u64,
        bytes: u64,
        payload_len: u64,
    },

    #[error(
        "rank {first_rank} ends at {first_end:#x} but rank {second_rank} starts at \
         {second_offset:#x}; per-rank weight spans must be disjoint and in rank order"
    )]
    Overlap {
        first_rank: RankId,
        first_end: u64,
        second_rank: RankId,
        second_offset: u64,
    },
}

/// Read and validate the signed `StoredData` range of every rank.
///
/// Format 6 signs one range per rank; format 4 has no equivalent field and
/// yields an empty table. The returned vector is in rank order.
pub fn stored_spans(
    metadata: &Metadata<'_>,
) -> std::result::Result<Vec<RankStoredSpan>, RankSpanError> {
    if let Some(p2) = metadata.as_payload2() {
        // ABI5 has no payload-global per-rank `StoredData` span: every rank's
        // materialized bytes are appended to one authenticated synthetic image
        // and addressed by that rank's absolute step offsets. Report the bytes
        // each rank owns rather than inventing a contiguous payload range.
        return Ok(p2
            .rank_views()
            .iter()
            .map(|view| RankStoredSpan {
                rank: view.rank as usize,
                offset: 0,
                bytes: view.storage_bytes(),
                sha256: view.body_sha256,
            })
            .collect());
    }
    let Some(f6) = metadata.as_format6() else {
        return Ok(Vec::new());
    };
    let mut spans = Vec::with_capacity(f6.ranks.len());
    for (position, protection) in f6.ranks.iter().enumerate() {
        if protection.rank as usize != position {
            return Err(RankSpanError::OutOfOrder {
                position,
                declared: protection.rank,
            });
        }
        let data: &StoredData = &protection.data;
        // The shorthand `{offset, nbytes}` carries the primary range; when the
        // record uses `parts`, the parser forces `offset = 0` and the parts are
        // the only real ranges. Read the primary-file part rather than the
        // zero shorthand; a companion-file-only record cannot state a primary
        // span, and multiple primary parts are ambiguous.
        let primary: Vec<&crate::format6::Span> = data
            .parts
            .iter()
            .filter(|part| part.filename.is_empty())
            .collect();
        let (offset, bytes) = match primary.as_slice() {
            [] => return Err(RankSpanError::EmptyRank { rank: position }),
            [part] => (part.offset, part.nbytes),
            _ => {
                return Err(RankSpanError::MultiPart {
                    rank: position,
                    parts: primary.len(),
                })
            }
        };
        let end = offset
            .checked_add(bytes)
            .ok_or(RankSpanError::OutsidePayload {
                rank: position,
                offset,
                bytes,
                payload_len: f6.payload_len,
            })?;
        if end > f6.payload_len {
            return Err(RankSpanError::OutsidePayload {
                rank: position,
                offset,
                bytes,
                payload_len: f6.payload_len,
            });
        }
        spans.push(RankStoredSpan {
            rank: position,
            offset,
            bytes,
            sha256: data.sha256,
        });
    }
    for pair in spans.windows(2) {
        let first = &pair[0];
        let second = &pair[1];
        let first_end = first.offset.saturating_add(first.bytes);
        if first_end > second.offset {
            return Err(RankSpanError::Overlap {
                first_rank: first.rank,
                first_end,
                second_rank: second.rank,
                second_offset: second.offset,
            });
        }
    }
    Ok(spans)
}

/// Select a rank from the package's signed records without building a plan.
///
/// The serving path uses this to verify the selected rank **before** any
/// `LoadPlan` work, preserving the fail-closed order: signatures, then plan.
pub fn select_package_rank(
    metadata: &Metadata<'_>,
    requested: Option<RankId>,
) -> std::result::Result<RankSelection, RankPackageError> {
    // Payload format 2 plans every signed rank of the selected deployment. Its
    // world is the ordered committed rank set, checked structurally here; an
    // explicit --rank selects that rank's own view rather than being clamped to
    // rank 0. Execution still refuses TP>1 after selection.
    if let Some(p2) = metadata.as_payload2() {
        p2.validate_rank_set()?;
        return Ok(select_local_rank(p2.world(), requested)?);
    }
    let set = RankSet::from_metadata(metadata)?;
    Ok(select_local_rank(set.degree(), requested)?)
}

/// One selected rank's signed directory and derived load metadata.
#[derive(Debug, Clone)]
pub struct RankPlanView {
    pub selection: RankSelection,
    pub load: LoadRankPlan,
}

/// Why one rank's package view could not be prepared.
#[derive(Debug, Error)]
pub enum RankPackageError {
    #[error(transparent)]
    Selection(#[from] RankSelectionError),

    #[error(transparent)]
    Span(#[from] RankSpanError),

    #[error(transparent)]
    Package(#[from] Error),

    #[error("rank {rank} load plan has violations: {detail}")]
    PlanViolations { rank: RankId, detail: String },
}

/// Select one rank from the package's signed rank records and derive its
/// `LoadPlan`/`LoadSchedule`.
///
/// This is the non-rank-0 path: the directory comes from the rank's own
/// signed bundle, and the rank's `StoredData` span is checked before a plan is
/// built.
pub fn plan_rank(
    metadata: &Metadata<'_>,
    requested: Option<RankId>,
) -> std::result::Result<RankPlanView, RankPackageError> {
    if let Some(p2) = metadata.as_payload2() {
        // Each ABI5 rank has its own signed directory, allocation extents,
        // graph rows and Engram shards. Build the selected rank's plan, not
        // rank 0's, so a two-rank serve cannot pass a rank-0-only check.
        let selection = select_package_rank(metadata, requested)?;
        let directory = p2.directory_for_rank(selection.rank as u32)?;
        let plan = crate::LoadPlan::build(&directory)?;
        let schedule = crate::LoadSchedule::build(&directory, &plan)?;
        if !plan.violations.is_empty() {
            return Err(RankPackageError::PlanViolations {
                rank: selection.rank,
                detail: plan.violations.join("; "),
            });
        }
        return Ok(RankPlanView {
            selection,
            load: crate::rank::LoadRankPlan {
                rank: selection.rank,
                directory,
                plan,
                schedule,
            },
        });
    }
    let set = RankSet::from_metadata(metadata)?;
    let selection = select_local_rank(set.degree(), requested)?;
    // Validate the signed span table even when this caller only wants a plan;
    // a package whose rank spans overlap is refused here, not at upload.
    stored_spans(metadata)?;
    let load = LoadRankPlan::build(&set, selection.rank)?;
    if !load.plan.violations.is_empty() {
        return Err(RankPackageError::PlanViolations {
            rank: selection.rank,
            detail: load.plan.violations.join("; "),
        });
    }
    Ok(RankPlanView { selection, load })
}

/// The typed refusal at the boundary of what this build can execute.
#[derive(Debug, Error)]
pub enum RankExecutionError {
    #[error(
        "rank {rank} of {degree} was selected and verified ({weights} signed weight bytes), \
         but this build cannot execute a tensor-parallel rank: per-rank graphs keep \
         single-rank launch arithmetic (flarepack TP-4 boundary; TP-5 rank-aware lowering \
         is absent) and ember's executor moves CPU tensors only — it does not launch \
         graphs. Refusing rather than serving a partial model"
    )]
    Unavailable {
        rank: RankId,
        degree: usize,
        weights: u64,
    },

    #[error(
        "rank {rank} of {degree} was selected and verified, but a multi-rank serving boot \
         needs its peers: pass --peer <peer-address> for the two-rank shorthand, or one \
         --peer <rank>=<peer-address> per other rank for a larger world, plus \
         --rendezvous-bind <this-address>; starting this rank alone is a rank-0-only boot \
         and is not a substitute"
    )]
    PeerRequired { rank: RankId, degree: usize },

    #[error(
        "rank {rank} of {degree} was selected and verified, but the serving boot supports \
         at most {supported} ranks; this package declares {degree} rank(s). Refusing to \
         boot a multi-rank subset of the declared world rather than serve a partial model"
    )]
    UnsupportedDegree {
        rank: RankId,
        degree: usize,
        supported: usize,
    },
}

impl RankSelection {
    /// Refuse, by name, to serve a rank whose graph execution is not wired.
    pub fn execution_refusal(&self, weights: u64) -> RankExecutionError {
        RankExecutionError::Unavailable {
            rank: self.rank,
            degree: self.degree,
            weights,
        }
    }

    /// Refuse a serving boot for a package whose declared degree is outside
    /// the degree range the boot contract implements. The caller checks this
    /// before it binds a listener, so a larger package cannot prove a smaller
    /// multi-rank subset.
    pub fn unsupported_boot_degree(&self) -> RankExecutionError {
        RankExecutionError::UnsupportedDegree {
            rank: self.rank,
            degree: self.degree,
            supported: crate::rank::MAX_BOOT_DEGREE,
        }
    }
}

/// One rank's result from [`run_rank_probe`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankProbe {
    pub rank: RankId,
    /// Number of weight views in this rank's validated schedule.
    pub views: usize,
    /// Sum of the rank's owned (DEVICE/MAPPED_HOST) allocations.
    pub owned_bytes: u64,
    /// The view the collective used.
    pub view: String,
    /// The all-reduced tensor, rank-major values.
    pub reduced: Vec<f64>,
}

/// Why the CPU rank probe could not run.
#[derive(Debug, Error)]
pub enum RankProbeError {
    #[error("a rank probe requires a non-empty world of rank schedules")]
    EmptyWorld,

    #[error("the probe collected {actual} rank result(s); expected {expected}")]
    Incomplete { expected: usize, actual: usize },

    #[error(transparent)]
    Schedule(#[from] ScheduleError),

    #[error(transparent)]
    Rendezvous(#[from] RendezvousError),

    #[error(transparent)]
    Executor(#[from] ExecutorError),

    #[error(
        "rank {rank} has no f32/f64/i32/i64 view of at most {max_bytes} B to probe; \
         a CPU collective cannot be built over this schedule"
    )]
    NoProbeView { rank: RankId, max_bytes: u64 },

    #[error("rank {rank} probe thread panicked: {message}")]
    Thread { rank: RankId, message: String },
}

const MAX_PROBE_VIEW_BYTES: u64 = 4096;

/// Run `N` rank schedules through a real TCP rendezvous and one all-reduce.
///
/// The world size is `schedules.len()` and the schedules must be in rank
/// order (slot `rank` carries `rank`'s schedule, which the executor also
/// enforces). Every rank sends `rank + 1` in the selected view, so the reduced
/// value on every side must be `N*(N+1)/2`: `3` for two ranks, `10` for four.
/// A package that only ran rank 0 cannot produce this result: its `handshake`
/// blocks until the deadline and returns a typed timeout.
///
/// Results are returned in rank order. An empty schedule list is refused with
/// [`RankProbeError::EmptyWorld`] before any listener is bound.
pub fn run_rank_probe(
    schedules: Vec<RankSchedule>,
    model_id: &str,
    timeout: Duration,
) -> std::result::Result<Vec<RankProbe>, RankProbeError> {
    run_rank_probe_inner(schedules, model_id, timeout, false)
}

/// [`run_rank_probe`] for ABI5 ranks, which are separate processes and may
/// legitimately share virtual addresses. The collective and rendezvous are the
/// same; the same-process cross-rank VA-disjointness check is skipped.
pub fn run_rank_probe_shared_va(
    schedules: Vec<RankSchedule>,
    model_id: &str,
    timeout: Duration,
) -> std::result::Result<Vec<RankProbe>, RankProbeError> {
    run_rank_probe_inner(schedules, model_id, timeout, true)
}

fn run_rank_probe_inner(
    schedules: Vec<RankSchedule>,
    model_id: &str,
    timeout: Duration,
    shared_va: bool,
) -> std::result::Result<Vec<RankProbe>, RankProbeError> {
    let world = schedules.len();
    if world == 0 {
        return Err(RankProbeError::EmptyWorld);
    }
    let mut listeners = Vec::with_capacity(world);
    for rank in 0..world {
        let config = RendezvousConfig::loopback(rank, world, PROTOCOL_VERSION, model_id)
            .with_timeout(timeout);
        listeners.push(Rendezvous::bind(config)?);
    }
    let table = RankTable::new(
        listeners
            .iter()
            .enumerate()
            .map(|(rank, listener)| RankEndpoint::new(rank, listener.local_addr())),
    )?;
    let model_id = model_id.to_owned();
    let mut handles = Vec::with_capacity(world);
    for (rank, bound) in listeners.into_iter().enumerate() {
        let table = table.clone();
        let schedules = schedules.clone();
        let model_id = model_id.clone();
        handles.push(std::thread::spawn(move || {
            probe_one_rank(
                rank, bound, &table, &schedules, &model_id, timeout, shared_va,
            )
        }));
    }
    let mut results = Vec::with_capacity(world);
    let mut first_error = None;
    for (rank, handle) in handles.into_iter().enumerate() {
        match handle.join() {
            Ok(Ok(result)) => results.push(result),
            Ok(Err(error)) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
            Err(_) => {
                if first_error.is_none() {
                    first_error = Some(RankProbeError::Thread {
                        rank,
                        message: "panic in rank probe thread".into(),
                    });
                }
            }
        }
    }
    if let Some(error) = first_error {
        // Preserve the rank's typed failure (rendezvous timeout, executor
        // refusal) rather than flattening it into a count mismatch.
        return Err(error);
    }
    let got = results.len();
    if got != world {
        return Err(RankProbeError::Incomplete {
            expected: world,
            actual: got,
        });
    }
    // Threads were joined in rank order and every rank appended exactly one
    // result, so the vector is already ordered by rank.
    Ok(results)
}

fn probe_one_rank(
    rank: RankId,
    bound: Rendezvous,
    table: &RankTable,
    schedules: &[RankSchedule],
    model_id: &str,
    timeout: Duration,
    shared_va: bool,
) -> std::result::Result<RankProbe, RankProbeError> {
    let world = schedules.len();
    let links: RankLinks = bound.handshake(table)?;
    let limits = FrameLimits::new(1 << 20).map_err(|error| {
        RankProbeError::Executor(ExecutorError::Frame {
            step: 0,
            view: "<probe>".into(),
            source: Box::new(error),
        })
    })?;
    let config = ExecutorConfig::for_world(rank, world, model_id, limits)
        .with_deadline(timeout)
        .with_shared_va_across_ranks(shared_va);
    let mut executor = Executor::new(config, links, schedules.to_vec())?;
    let schedule = schedules.get(rank).ok_or(RankProbeError::Incomplete {
        expected: world,
        actual: rank,
    })?;
    let (view, tensor) = probe_tensor(schedule, rank)?;
    let steps = [ExchangeStep::AllReduceSum {
        view: &view,
        tensor: &tensor,
    }];
    let output = executor.run(&steps)?;
    let reduced = match output.steps.into_iter().next() {
        Some(ExchangeOutput::Reduced { tensor, .. }) => tensor_values(&tensor),
        _ => {
            return Err(RankProbeError::Executor(ExecutorError::Collective {
                step: 0,
                view,
                source: Box::new(crate::rank::collective::CollectiveError::Closed),
            }))
        }
    };
    let (views, owned_bytes) = schedule_summary(schedule);
    Ok(RankProbe {
        rank,
        views,
        owned_bytes,
        view,
        reduced,
    })
}

fn schedule_summary(schedule: &RankSchedule) -> (usize, u64) {
    let mut views = 0usize;
    let mut owned = 0u64;
    for step in &schedule.steps {
        match step {
            crate::rank::schedule::ScheduleStep::View { .. }
            | crate::rank::schedule::ScheduleStep::ViewPayload { .. } => views += 1,
            crate::rank::schedule::ScheduleStep::Allocate { allocation } => {
                owned = owned.saturating_add(allocation.bytes);
            }
            _ => {}
        }
    }
    (views, owned)
}

fn probe_tensor(
    schedule: &RankSchedule,
    rank: RankId,
) -> std::result::Result<(String, DataTensor), RankProbeError> {
    let attempt = |name: &str,
                   dtype: &str,
                   bytes: u64|
     -> std::result::Result<Option<(String, DataTensor)>, RankProbeError> {
        if bytes == 0 || bytes > MAX_PROBE_VIEW_BYTES {
            return Ok(None);
        }
        let Some((dtype, element_bytes)) = probe_dtype(dtype) else {
            return Ok(None);
        };
        if !bytes.is_multiple_of(element_bytes) {
            return Ok(None);
        }
        let elements = (bytes / element_bytes) as usize;
        // Distinct local values make every rank's contribution visible: rank
        // `r` sends `r + 1`, so a correct all-reduce of an N-rank world yields
        // `N*(N+1)/2`: 3 for two ranks, 10 for four.
        let value = (rank as f64) + 1.0;
        let tensor = match dtype {
            DType::F32 => DataTensor::f32(vec![elements], vec![value as f32; elements]),
            DType::F64 => DataTensor::f64(vec![elements], vec![value; elements]),
            DType::I32 => DataTensor::i32(vec![elements], vec![value as i32; elements]),
            DType::I64 => DataTensor::i64(vec![elements], vec![value as i64; elements]),
        }
        .map_err(|error| {
            RankProbeError::Executor(ExecutorError::Collective {
                step: 0,
                view: name.to_string(),
                source: Box::new(error),
            })
        })?;
        Ok(Some((name.to_string(), tensor)))
    };
    for step in &schedule.steps {
        let candidate = match step {
            crate::rank::schedule::ScheduleStep::View { tensor } => {
                attempt(&tensor.name, &tensor.dtype, tensor.bytes)?
            }
            crate::rank::schedule::ScheduleStep::ViewPayload { tensor } => {
                attempt(&tensor.name, &tensor.dtype, tensor.bytes)?
            }
            _ => None,
        };
        if let Some(found) = candidate {
            return Ok(found);
        }
    }
    Err(RankProbeError::NoProbeView {
        rank,
        max_bytes: MAX_PROBE_VIEW_BYTES,
    })
}

fn probe_dtype(dtype: &str) -> Option<(DType, u64)> {
    match dtype {
        "f32" | "float32" => Some((DType::F32, 4)),
        "f64" | "float64" => Some((DType::F64, 8)),
        "i32" | "int32" => Some((DType::I32, 4)),
        "i64" | "int64" => Some((DType::I64, 8)),
        _ => None,
    }
}

fn tensor_values(tensor: &DataTensor) -> Vec<f64> {
    match tensor.data() {
        TensorData::F32(values) => values.iter().map(|value| *value as f64).collect(),
        TensorData::F64(values) => values.clone(),
        TensorData::I32(values) => values.iter().map(|value| *value as f64).collect(),
        TensorData::I64(values) => values.iter().map(|value| *value as f64).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format6::tests::build_two_rank;
    use crate::rank::plan::{DeviceRange, RankSection, RankTable as PlanTable, Tensor, VaRange};
    use crate::rank::transport::{
        RankEndpoint, RankTable, Rendezvous, RendezvousConfig, PROTOCOL_VERSION,
    };
    use std::time::Duration;

    fn two_rank_metadata() -> (Vec<u8>, u64) {
        let f = build_two_rank();
        let payload_len = f.payload.len() as u64;
        (f.envelope, payload_len)
    }

    #[test]
    fn selection_refuses_to_assume_rank_zero() {
        assert_eq!(
            select_local_rank(2, None),
            Err(RankSelectionError::RankRequired { degree: 2 })
        );
        assert_eq!(
            select_local_rank(2, Some(2)),
            Err(RankSelectionError::RankOutsidePackage { rank: 2, degree: 2 })
        );
        assert_eq!(
            select_local_rank(2, Some(1)).unwrap(),
            RankSelection { rank: 1, degree: 2 }
        );
    }

    #[test]
    fn a_single_rank_package_accepts_only_rank_zero() {
        assert_eq!(
            select_local_rank(1, None).unwrap(),
            RankSelection { rank: 0, degree: 1 }
        );
        assert_eq!(
            select_local_rank(1, Some(0)).unwrap(),
            RankSelection { rank: 0, degree: 1 }
        );
        assert_eq!(
            select_local_rank(1, Some(1)),
            Err(RankSelectionError::RankOutsidePackage { rank: 1, degree: 1 })
        );
        assert_eq!(select_local_rank(0, None), Err(RankSelectionError::NoRanks));
    }

    #[test]
    fn the_environment_is_parsed_once_and_the_flag_wins() {
        assert_eq!(requested_rank(None, None).unwrap(), None);
        assert_eq!(requested_rank(None, Some("1")).unwrap(), Some(1));
        assert_eq!(requested_rank(Some(0), Some("1")).unwrap(), Some(0));
        assert_eq!(
            requested_rank(None, Some("rank-1")),
            Err(RankSelectionError::EnvRankInvalid {
                value: "rank-1".into()
            })
        );
        assert_eq!(
            requested_rank(None, Some("")),
            Err(RankSelectionError::EnvRankInvalid {
                value: String::new()
            })
        );
    }

    #[test]
    fn plan_rank_selects_rank_ones_own_bundle() {
        let (envelope, payload_len) = two_rank_metadata();
        let meta = Metadata::parse(&envelope, payload_len).unwrap();
        let view = plan_rank(&meta, Some(1)).unwrap();
        assert_eq!(view.selection.rank, 1);
        assert_eq!(view.selection.degree, 2);
        let modules: Vec<&str> = view
            .load
            .directory
            .modules
            .iter()
            .map(|module| module.name.as_str())
            .collect();
        assert_eq!(modules, vec!["module-1"]);
    }

    #[test]
    fn two_signed_rank_spans_are_disjoint_and_in_rank_order() {
        let (envelope, payload_len) = two_rank_metadata();
        let meta = Metadata::parse(&envelope, payload_len).unwrap();
        let spans = stored_spans(&meta).unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].rank, 0);
        assert_eq!(spans[1].rank, 1);
        assert_eq!(spans[0].offset, 0);
        assert_eq!(spans[0].bytes, 4096);
        assert_eq!(spans[1].offset, 4096);
        assert_eq!(spans[1].bytes, 4096);
        assert_ne!(spans[0].sha256, spans[1].sha256);
    }

    #[test]
    fn explicit_stored_parts_are_read_not_the_zero_shorthand() {
        let f = crate::format6::tests::build_two_rank_parts();
        let meta = Metadata::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let spans = stored_spans(&meta).unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].offset, 0);
        assert_eq!(spans[1].offset, 4096);
        assert_eq!(spans[1].bytes, 4096);
    }

    #[test]
    fn multiple_primary_parts_are_refused_not_collapsed() {
        let f = crate::format6::tests::build_two_rank_multipart();
        let meta = Metadata::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let error = stored_spans(&meta).unwrap_err();
        assert_eq!(error, RankSpanError::MultiPart { rank: 0, parts: 2 });
    }

    #[test]
    fn a_single_rank_fixture_has_one_span_and_no_rank_ambiguity() {
        let f = crate::format6::tests::build(crate::format6::tests::Opts::default());
        let meta = Metadata::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let spans = stored_spans(&meta).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].rank, 0);
        assert_eq!(spans[0].bytes, f.weights.len() as u64);
    }

    fn probe_table(degree: usize) -> PlanTable {
        let section = |rank: RankId| RankSection {
            rank,
            tensors: vec![Tensor {
                name: format!("w{rank}"),
                dtype: "f32".into(),
                bytes: 16,
                allocation: format!("a{rank}"),
                offset: 0,
                va: Some(VaRange::new(0x1000 * (rank as u64 + 1), 16)),
            }],
            devices: vec![DeviceRange {
                name: format!("a{rank}"),
                va: 0x1000 * (rank as u64 + 1),
                bytes: 16,
                memory: 0,
            }],
            va_ranges: vec![VaRange::new(0x1000 * (rank as u64 + 1), 16)],
        };
        PlanTable {
            declared_tp: degree,
            sections: (0..degree).map(section).collect(),
        }
    }

    #[test]
    fn both_ranks_participate_in_the_cpu_all_reduce() {
        let schedules = RankSchedule::for_world_n(&probe_table(2)).unwrap();
        let results = run_rank_probe(schedules, "probe-test", Duration::from_secs(2)).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].rank, 0);
        assert_eq!(results[1].rank, 1);
        assert_eq!(results[0].views, 1);
        assert_eq!(results[1].views, 1);
        assert_eq!(results[0].reduced, vec![3.0, 3.0, 3.0, 3.0]);
        assert_eq!(results[1].reduced, results[0].reduced);
    }

    #[test]
    fn four_ranks_reduce_their_rank_plus_one_contributions() {
        let schedules = RankSchedule::for_world_n(&probe_table(4)).unwrap();
        assert_eq!(schedules.len(), 4);
        let results = run_rank_probe(schedules, "probe-test", Duration::from_secs(5)).unwrap();
        assert_eq!(results.len(), 4, "every rank must report one result");
        for (slot, probe) in results.iter().enumerate() {
            assert_eq!(probe.rank, slot, "results are indexed by rank");
            assert_eq!(probe.views, 1);
            assert_eq!(probe.view, format!("w{slot}"), "rank-local view");
            // Rank `r` contributes `r + 1`; 1+2+3+4 = 10 over four elements.
            assert_eq!(probe.reduced, vec![10.0, 10.0, 10.0, 10.0]);
        }
    }

    #[test]
    fn shared_va_probe_refuses_unbacked_peer_and_accepts_backed_peer() {
        use crate::rank::schedule::ScheduleStep;

        let mut unbacked = RankSchedule::for_world_n(&probe_table(2)).unwrap();
        unbacked[1].steps.insert(
            1,
            ScheduleStep::MapPeer {
                allocation: DeviceRange {
                    name: "ghost".into(),
                    va: 0x9_0000,
                    bytes: 0x100,
                    memory: 2,
                },
            },
        );
        let error =
            run_rank_probe_shared_va(unbacked, "probe-test", Duration::from_secs(2)).unwrap_err();
        assert!(
            matches!(
                error,
                RankProbeError::Executor(ExecutorError::UnbackedPeerMapping { ref name, .. })
                    if name == "ghost"
            ),
            "shared-VA probe accepted an unbacked PEER mapping: {error}"
        );

        let mut backed = RankSchedule::for_world_n(&probe_table(2)).unwrap();
        backed[1].steps.insert(
            1,
            ScheduleStep::MapPeer {
                allocation: DeviceRange {
                    name: "peer0".into(),
                    va: 0x1000,
                    bytes: 16,
                    memory: 2,
                },
            },
        );
        let results =
            run_rank_probe_shared_va(backed, "probe-test", Duration::from_secs(2)).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].rank, 0);
        assert_eq!(results[1].rank, 1);
        assert_eq!(results[0].reduced, vec![3.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn an_empty_schedule_list_is_refused_before_binding() {
        let error = run_rank_probe(Vec::new(), "probe-test", Duration::from_secs(1)).unwrap_err();
        assert!(
            matches!(error, RankProbeError::EmptyWorld),
            "expected a typed empty-world refusal, got {error:?}"
        );
    }

    #[test]
    fn a_rank_without_its_peer_times_out_typed() {
        let schedules = RankSchedule::for_world_n(&probe_table(2)).unwrap();
        let bound = Rendezvous::bind(
            RendezvousConfig::loopback(0, 2, PROTOCOL_VERSION, "probe-test")
                .with_timeout(Duration::from_millis(40)),
        )
        .unwrap();
        let table = RankTable::new([
            RankEndpoint::new(0, bound.local_addr()),
            RankEndpoint::new(1, "127.0.0.1:1".parse().unwrap()),
        ])
        .unwrap();
        let error = probe_one_rank(
            0,
            bound,
            &table,
            &schedules,
            "probe-test",
            Duration::from_millis(40),
            false,
        )
        .unwrap_err();
        assert!(
            matches!(error, RankProbeError::Rendezvous(_)),
            "expected a typed rendezvous refusal, got {error:?}"
        );
    }
}
