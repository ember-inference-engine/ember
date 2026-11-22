//! Transactional speculative wave commit.
//!
//! `SpeculativeCatalog::plan` selects one captured `speculative{B}x{W}` graph
//! and reserves every live lane's own `QUERY_LENGTH`; this module owns the next
//! step: given that selected [`RoundPlan`], the ordered live [`ServingLane`]
//! values and the completion rows the device wrote, it commits each lane's own
//! transaction. [`commit_wave`] is the whole-wave atomic form retained from
//! MTP-B1; [`run_wave`]/[`commit_lanes`] are the serving batch's per-lane form,
//! where one refused lane must not roll back a valid sibling.
//!
//! Two rules shape the API:
//!
//! - **Records are addressed by `(frame, physical request slot)`.** A lane's
//!   physical serving slot is its completion row; the compact submission
//!   position is not. The launch maps submission
//!   positions through `row_slot_ids`, whose value is that physical slot
//!   (`helios/src/model/packing.rs:542`). The caller supplies one [`WaveLane`]
//!   per lane, in lane order, and the adapter reads the row at that binding; a
//!   duplicate, missing, out-of-table or unsubmitted-lane binding is a typed
//!   refusal, never a fallback to row 0.
//! - **Validate first, publish once per lane.** Every plan invariant, binding,
//!   record and per-lane round is validated against cloned lane state before
//!   that input lane is replaced. A stale, malformed, wrong-generation/sequence,
//!   over-budget/context, width-one or device-failing record leaves the lane's
//!   text, counters, grammar cursor, pending token and snapshot point unchanged.
//!   No raw record value is ever published: the returned [`CommitOutcome`]s are
//!   the only values serving may append.
//!
//! Grammar steps are a staged input, not a callback into live state. The caller
//! computes them from its own grammar cursor (for example on a scratch copy of
//! the request) and passes the exact `GrammarStep` sequence the committed
//! publication would advance over. The adapter validates that sequence against
//! the record's published prefix and applies it to the lane only in the same
//! all-or-nothing swap; the caller advances its real cursor afterwards, so a
//! refused lane cannot leave a grammar cursor moved.
//!
//! This is a pure host module: no CUDA, no session, no HTTP. `serve::decode_step`
//! supplies the launch closure that stages and reads the device; every decision
//! this module makes is testable on CPU.

use crate::mtp_serve::{
    CommitOutcome, RoundPlan, ServingLane, SpeculativeCatalog, VerificationPolicy,
};
use ember_core::completion::{self, ReadFault, RecordLayout};
use ember_core::grammar::GrammarStep;
use ember_core::mtp::{self, Record, RoundFault};

/// One completion row address: the frame and the physical request slot.
///
/// A slot is a physical row, not a submission position. The adapter reads
/// exactly this row and refuses a pair outside the declared table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalSlot {
    pub frame: usize,
    pub slot: usize,
}

/// The completion table copied from the device for one wave.
///
/// The layout is the package's declared `[frames, lanes, words]` shape; the
/// bytes are read only through [`ember_core::completion::read_record`] at the
/// bindings the caller supplies.
#[derive(Clone, Copy, Debug)]
pub struct WaveRecords<'a> {
    layout: RecordLayout,
    bytes: &'a [u8],
}

impl<'a> WaveRecords<'a> {
    #[must_use]
    pub fn new(layout: RecordLayout, bytes: &'a [u8]) -> Self {
        Self { layout, bytes }
    }

    /// Read the bound row. A pair outside the declared table is `NoRow`; the
    /// wave adapter maps that to [`SlotFault::OutsideTable`] with the lane that
    /// made the claim.
    fn read(&self, at: PhysicalSlot) -> Result<Record, ReadFault> {
        completion::read_record(self.bytes, &self.layout, at.frame, at.slot)
    }
}

/// What one lane contributes to a wave, in lane order.
///
/// `slot` is the lane's physical completion row, or `None` only for a finished
/// lane that is not submitted. `pending` is the device's
/// `request_pending_token` word for that slot, read after the wave; it is what
/// the existing per-lane commit uses to recognise a terminal token that rides
/// the pending slot instead of the record vector. `grammar` is the staged
/// `GrammarStep` sequence for a grammar lane, one step per token the record
/// would publish; an unconstrained lane supplies `None`.
#[derive(Clone, Copy, Debug)]
pub struct WaveLane<'a> {
    pub slot: Option<PhysicalSlot>,
    pub pending: i64,
    pub grammar: Option<&'a [GrammarStep]>,
}

impl<'a> WaveLane<'a> {
    /// A submitted lane at one physical completion row. `pending` is the
    /// device's pending word for the same slot.
    #[must_use]
    pub fn submitted(frame: usize, slot: usize, pending: i64) -> Self {
        Self {
            slot: Some(PhysicalSlot { frame, slot }),
            pending,
            grammar: None,
        }
    }

    /// A finished lane that is not part of the wave.
    #[must_use]
    #[allow(dead_code)] // used by the retained commit_wave API and its tests
    pub fn finished() -> Self {
        Self {
            slot: None,
            pending: -1,
            grammar: None,
        }
    }
}

/// The committed outcomes of one wave, indexed by lane.
///
/// `None` is a finished lane that was not submitted and published nothing;
/// `Some` is the exact [`CommitOutcome`] serving may append. Rejected and
/// offered draft ids are absent from `publish.published` by construction: the
/// outcome comes from [`ServingLane::commit`]/[`ServingLane::commit_with_grammar`],
/// never from the raw record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveCommit {
    outcomes: Vec<Option<CommitOutcome>>,
}

impl WaveCommit {
    /// One entry per input lane, in the input lane order.
    #[must_use]
    #[allow(dead_code)] // used by commit_wave tests
    pub fn outcomes(&self) -> &[Option<CommitOutcome>] {
        &self.outcomes
    }
}

/// Why a physical-slot binding is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotFault {
    /// A submitted lane has no completion row.
    Missing,
    /// Another lane already claimed the same `(frame, slot)` this wave.
    Duplicate { other: usize },
    /// A completion row was supplied for a finished or otherwise unsubmitted
    /// lane. It must not be committed or read as this wave's output.
    Unsubmitted,
    /// `(frame, slot)` is outside the declared completion table.
    OutsideTable,
    /// The wave's bindings use more than one frame. One launch writes one
    /// frame of the double-buffered table, so a mixed wave could commit a stale
    /// frame's row for one lane.
    MixedFrame { frame: usize, other: usize },
    /// The pending word is neither `-1` nor a token id in this lane's
    /// vocabulary. It is read from the device's `request_pending_token` row,
    /// not from the completion record; an out-of-range word would otherwise be
    /// truncated to a plausible terminal id.
    InvalidPending,
}

impl std::fmt::Display for SlotFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SlotFault::Missing => {
                write!(
                    f,
                    "no physical completion slot was supplied for a submitted lane"
                )
            }
            SlotFault::Duplicate { other } => write!(
                f,
                "the same physical completion slot is already bound to lane {other}"
            ),
            SlotFault::Unsubmitted => write!(
                f,
                "a physical completion slot was supplied for a finished or unsubmitted lane"
            ),
            SlotFault::OutsideTable => {
                write!(
                    f,
                    "the physical slot is outside the declared completion table"
                )
            }
            SlotFault::MixedFrame { frame, other } => write!(
                f,
                "the wave bound frame {frame} here but lane {other} bound another frame; \
                 one launch writes one frame"
            ),
            SlotFault::InvalidPending => write!(
                f,
                "the pending word is neither -1 nor a token id read from this slot"
            ),
        }
    }
}

/// A typed whole-wave refusal.
///
/// Every variant identifies the offending lane (or `None` for a plan-level
/// fault), the physical slot when one exists, and the reason. A refusal means
/// no input lane changed and no outcome may be published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaveRefusal {
    /// The selected plan, lane list and staged bindings do not describe one
    /// wave; `lane` is the first offending lane when one exists.
    Plan { lane: Option<usize>, detail: String },
    /// A lane's physical completion row is missing, duplicated, outside the
    /// table, or names a finished/unsubmitted lane.
    Slot {
        lane: usize,
        at: Option<PhysicalSlot>,
        fault: SlotFault,
    },
    /// The bound row is not a structurally valid ABI-4 record.
    Record {
        lane: usize,
        at: PhysicalSlot,
        fault: ReadFault,
    },
    /// The row was well formed but the per-lane round transaction refused it
    /// (stale epoch, non-advancing sequence, width/plan mismatch, budget,
    /// context, draft cursor, vocabulary, terminal placement, device error).
    Round {
        lane: usize,
        at: PhysicalSlot,
        fault: RoundFault,
    },
    /// The staged grammar steps do not describe the publication this record
    /// would commit (wrong count, all-zero mask, or completion before the end).
    Grammar {
        lane: usize,
        at: Option<PhysicalSlot>,
        detail: String,
    },
    /// The confirmed per-lane commit failed after the whole wave validated.
    /// Validation should make this unreachable; it is still a refusal, never a
    /// partial swap or a fabricated success.
    Commit {
        lane: usize,
        at: PhysicalSlot,
        detail: String,
    },
    /// An internal invariant of the validated wave failed. Refused rather than
    /// panicking or committing a prefix.
    Invariant { detail: String },
}

impl std::fmt::Display for WaveRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WaveRefusal::Plan {
                lane: Some(lane),
                detail,
            } => write!(f, "wave plan lane {lane}: {detail}"),
            WaveRefusal::Plan { lane: None, detail } => {
                write!(f, "wave plan: {detail}")
            }
            WaveRefusal::Slot { lane, at, fault } => match at {
                Some(at) => write!(
                    f,
                    "wave lane {lane} physical slot ({}, {}): {fault}",
                    at.frame, at.slot
                ),
                None => write!(f, "wave lane {lane}: {fault}"),
            },
            WaveRefusal::Record { lane, at, fault } => write!(
                f,
                "wave lane {lane} physical slot ({}, {}): {fault}",
                at.frame, at.slot
            ),
            WaveRefusal::Round { lane, at, fault } => write!(
                f,
                "wave lane {lane} physical slot ({}, {}): {fault}",
                at.frame, at.slot
            ),
            WaveRefusal::Grammar { lane, at, detail } => match at {
                Some(at) => write!(
                    f,
                    "wave lane {lane} physical slot ({}, {}) grammar: {detail}",
                    at.frame, at.slot
                ),
                None => write!(f, "wave lane {lane} grammar: {detail}"),
            },
            WaveRefusal::Commit { lane, at, detail } => write!(
                f,
                "wave lane {lane} physical slot ({}, {}): staged commit failed: {detail}",
                at.frame, at.slot
            ),
            WaveRefusal::Invariant { detail } => write!(f, "wave invariant: {detail}"),
        }
    }
}

impl std::error::Error for WaveRefusal {}

/// What one lane of a concurrent speculative wave did.
///
/// [`commit_lanes`] returns one of these per input lane. A refused lane is
/// isolated: its host state, text and snapshot point are unchanged while every
/// sibling that committed publishes normally. [`commit_wave`] remains the
/// whole-wave atomic form for callers that cannot continue after one refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaneCommit {
    /// This lane was submitted, its record validated, and its host transaction
    /// committed. Only `outcome.publish` may reach a sink.
    Committed(CommitOutcome),
    /// A finished/unsubmitted lane. It published nothing.
    Idle,
    /// This lane's binding, record, grammar or commit was refused. No part of
    /// its state moved.
    Refused(WaveRefusal),
}

impl WaveRefusal {
    /// The typed round fault, when this refusal came from the per-lane
    /// transaction rather than a binding, record-structure or grammar gate.
    #[must_use]
    pub fn round_fault(&self) -> Option<&RoundFault> {
        match self {
            WaveRefusal::Round { fault, .. } => Some(fault),
            _ => None,
        }
    }

    /// Whether the device declined the round without advancing it and without
    /// an error code. That is recoverable at width one; no record data was
    /// consumed, so the retry cannot duplicate a publication.
    #[must_use]
    pub fn suppressed(&self) -> bool {
        matches!(self.round_fault(), Some(RoundFault::Suppressed { .. }))
    }
}

/// The lanes one fully suppressed speculative wave should retry at width one.
///
/// A suppressed round is a rollback, so re-running it is safe only when
/// **nothing** in the wave committed: a sibling that advanced must not receive
/// a second round. An `Idle` lane contributed no evidence; a different refusal
/// is not this recovery's to hide. `None` means the caller handles the wave as
/// it always did (typed refusals, no retry).
#[must_use]
pub fn suppressed_retry(commits: &[LaneCommit]) -> Option<Vec<usize>> {
    let mut suppressed = Vec::new();
    for (lane, commit) in commits.iter().enumerate() {
        match commit {
            LaneCommit::Committed(_) => return None,
            LaneCommit::Idle => {}
            LaneCommit::Refused(refusal) if refusal.suppressed() => suppressed.push(lane),
            LaneCommit::Refused(_) => return None,
        }
    }
    (!suppressed.is_empty()).then_some(suppressed)
}

/// Commit one planned speculative wave lane by lane.
///
/// This is the serving batch's entry point. Unlike [`commit_wave`], a refusal
/// is scoped to the offending lane: a malformed, stale, device-failing or
/// over-plan record on lane 2 does not roll back lane 1's valid commit, because
/// the serving scheduler must let a sibling finish. Each lane is validated and
/// committed on a clone and only then swapped in, so:
///
/// - no rejected suffix or failed sibling can publish text, counters or a
///   snapshot point;
/// - a refused lane is byte-for-byte unchanged;
/// - the returned vector is in input lane order.
///
/// `Err` is reserved for a plan/wave-shape fault that makes lane identity
/// meaningless (a plan that does not describe `lanes`, or a binding slice of
/// the wrong length). Per-lane binding faults are `Refused` values.
pub fn commit_lanes(
    plan: &RoundPlan,
    lanes: &mut [ServingLane],
    wave: &[WaveLane<'_>],
    records: &WaveRecords<'_>,
) -> Result<Vec<LaneCommit>, WaveRefusal> {
    validate_plan(plan, lanes)?;
    commit_validated(plan, lanes, wave, records)
}

fn commit_validated(
    plan: &RoundPlan,
    lanes: &mut [ServingLane],
    wave: &[WaveLane<'_>],
    records: &WaveRecords<'_>,
) -> Result<Vec<LaneCommit>, WaveRefusal> {
    if wave.len() != lanes.len() {
        return Err(plan_refusal(
            None,
            format!("{} binding(s) for {} lane(s)", wave.len(), lanes.len()),
        ));
    }

    let mut outcomes: Vec<LaneCommit> = vec![LaneCommit::Idle; lanes.len()];
    let mut staged: Vec<Option<ServingLane>> = vec![None; lanes.len()];
    let mut seen: Vec<(PhysicalSlot, usize)> = Vec::new();
    let mut wave_frame: Option<(usize, usize)> = None;

    for (lane_index, binding) in wave.iter().enumerate() {
        let submitted = plan.lengths.get(lane_index).copied().flatten().is_some();
        if !submitted {
            if binding.slot.is_some() {
                outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                    lane: lane_index,
                    at: binding.slot,
                    fault: SlotFault::Unsubmitted,
                });
            } else if binding.grammar.is_some() {
                outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Grammar {
                    lane: lane_index,
                    at: None,
                    detail: "grammar steps were supplied for an unconstrained lane".to_string(),
                });
            }
            continue;
        }
        let Some(lane) = lanes.get(lane_index) else {
            return Err(invariant(format!(
                "lane {lane_index} is outside the lane list"
            )));
        };
        let Some(at) = binding.slot else {
            outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                lane: lane_index,
                at: None,
                fault: SlotFault::Missing,
            });
            continue;
        };
        if at.frame >= records.layout.frames() || at.slot >= records.layout.lanes() {
            outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                lane: lane_index,
                at: Some(at),
                fault: SlotFault::OutsideTable,
            });
            continue;
        }
        if let Some((_, other)) = seen.iter().find(|(slot, _)| *slot == at) {
            outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                lane: lane_index,
                at: Some(at),
                fault: SlotFault::Duplicate { other: *other },
            });
            continue;
        }
        match wave_frame {
            None => wave_frame = Some((at.frame, lane_index)),
            Some((frame, other)) if frame != at.frame => {
                outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                    lane: lane_index,
                    at: Some(at),
                    fault: SlotFault::MixedFrame { frame, other },
                });
                continue;
            }
            Some(_) => {}
        }
        let invalid_pending = binding.pending < -1
            || binding.pending > i64::from(u32::MAX)
            || u32::try_from(binding.pending).is_ok_and(|token| token >= lane.limits.vocab);
        if invalid_pending {
            outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                lane: lane_index,
                at: Some(at),
                fault: SlotFault::InvalidPending,
            });
            continue;
        }
        if lane.lane.grammar && binding.grammar.is_none() {
            outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Grammar {
                lane: lane_index,
                at: Some(at),
                detail: "a grammar lane requires staged grammar steps".to_string(),
            });
            continue;
        }
        if !lane.lane.grammar && binding.grammar.is_some() {
            outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Grammar {
                lane: lane_index,
                at: Some(at),
                detail: "grammar steps were supplied for an unconstrained lane".to_string(),
            });
            continue;
        }
        seen.push((at, lane_index));

        let record = match records.read(at) {
            Ok(record) => record,
            Err(ReadFault::NoRow { .. }) => {
                outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Slot {
                    lane: lane_index,
                    at: Some(at),
                    fault: SlotFault::OutsideTable,
                });
                continue;
            }
            Err(fault) => {
                outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Record {
                    lane: lane_index,
                    at,
                    fault,
                });
                continue;
            }
        };
        let planned = match planned_length(plan, lane_index) {
            Ok(length) => length,
            Err(refusal) => {
                outcomes[lane_index] = LaneCommit::Refused(refusal);
                continue;
            }
        };
        // Probe the same core transaction the confirmed commit uses. The probe
        // also yields the publication the staged grammar steps must describe.
        let mut probe = lane.lane.clone();
        let publish = match mtp::commit_round(
            &mut probe,
            &lane.limits,
            &plan.named.graph,
            planned,
            &record,
            binding.pending,
        ) {
            Ok(publish) => publish,
            Err(fault) => {
                outcomes[lane_index] = LaneCommit::Refused(WaveRefusal::Round {
                    lane: lane_index,
                    at,
                    fault,
                });
                continue;
            }
        };
        if let Some(steps) = binding.grammar {
            if let Err(refusal) = validate_grammar_steps(lane_index, at, steps, &publish.published)
            {
                outcomes[lane_index] = LaneCommit::Refused(refusal);
                continue;
            }
        }

        // Stage the confirmed commit on this lane's clone only. A failed
        // grammar callback or an unexpected commit error leaves the input lane
        // untouched; siblings never share this clone.
        let mut next = lane.clone();
        let commit = match binding.grammar {
            Some(steps) => {
                let mut next_step = steps.iter();
                let mut callback = |_token: u32| -> anyhow::Result<GrammarStep> {
                    next_step.next().cloned().ok_or_else(|| {
                        anyhow::anyhow!("staged grammar steps ended before the publication")
                    })
                };
                next.commit_with_grammar(
                    &plan.named.graph,
                    planned,
                    &record,
                    binding.pending,
                    Some(&mut callback),
                )
            }
            None => next.commit(&plan.named.graph, planned, &record, binding.pending),
        };
        match commit {
            Ok(outcome) => {
                outcomes[lane_index] = LaneCommit::Committed(outcome);
                staged[lane_index] = Some(next);
            }
            Err(error) => {
                outcomes[lane_index] = LaneCommit::Refused(commit_refusal(lane_index, at, error));
            }
        }
    }

    // Publication point for every lane that staged successfully. Refused and
    // idle lanes are untouched by construction.
    for (lane, next) in lanes.iter_mut().zip(staged) {
        if let Some(next) = next {
            *lane = next;
        }
    }
    Ok(outcomes)
}

/// Where one wave's wall clock went. The serving trace prints the split so the
/// round-cost ranking is measured, not inferred from a total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveTimings {
    /// Graph selection and per-lane prefix allocation.
    pub plan_us: u64,
    /// The caller's launch closure: staging, device launch, sync and readback.
    pub launch_us: u64,
    /// Record validation and the host-side per-lane commits.
    pub commit_us: u64,
}

/// Plan, launch and commit one concurrent speculative wave.
///
/// This is the scheduler seam the serving batch calls: `catalog` selects one
/// captured graph for the current lane cardinality, `launch` stages and runs
/// that one launch and returns the completion table plus each lane's pending
/// word, and `commit_lanes` publishes only the valid per-lane outcomes.
///
/// `slots` is the physical request slot of each lane in the launch, in lane
/// order: the value the host staged into `row_slot_ids` and the completion row
/// the recorded round was written to. A launch that returns a table too short
/// for a binding, a pending vector of the wrong length, or a plan that dropped
/// a live lane is an error and no lane commits.
#[allow(dead_code)] // compatibility/test entry point; serving passes costs
pub fn run_wave<F>(
    catalog: &SpeculativeCatalog,
    lanes: &mut [ServingLane],
    slots: &[usize],
    policy: &VerificationPolicy,
    launch: F,
) -> anyhow::Result<(Vec<LaneCommit>, WaveTimings)>
where
    F: FnOnce(
        &RoundPlan,
        &[ServingLane],
    ) -> anyhow::Result<(RecordLayout, usize, Vec<u8>, Vec<i64>)>,
{
    run_wave_with_costs(
        catalog,
        lanes,
        slots,
        policy,
        &crate::mtp_serve::RoundCosts::default(),
        launch,
    )
}

/// [`run_wave`] with the measured per-graph costs the planner uses. A wave of
/// two or more lanes prices its cohort mask from those costs; this is the
/// serving seam that carries the table without a second scheduler.
pub fn run_wave_with_costs<F>(
    catalog: &SpeculativeCatalog,
    lanes: &mut [ServingLane],
    slots: &[usize],
    policy: &VerificationPolicy,
    costs: &crate::mtp_serve::RoundCosts,
    launch: F,
) -> anyhow::Result<(Vec<LaneCommit>, WaveTimings)>
where
    F: FnOnce(
        &RoundPlan,
        &[ServingLane],
    ) -> anyhow::Result<(RecordLayout, usize, Vec<u8>, Vec<i64>)>,
{
    if lanes.is_empty() {
        return Ok((Vec::new(), WaveTimings::default()));
    }
    let plan_began = std::time::Instant::now();
    let plan = catalog
        .plan_with_costs(lanes, policy, costs)
        .map_err(|error| anyhow::anyhow!("planning a concurrent MTP wave: {error:#}"))?;
    let plan_us = plan_began
        .elapsed()
        .as_micros()
        .try_into()
        .unwrap_or(u64::MAX);
    let (commits, mut timings) = run_wave_with_plan(lanes, slots, &plan, launch)?;
    timings.plan_us = plan_us;
    Ok((commits, timings))
}

/// Execute exactly the graph and lengths the world selected. Validate the
/// plan against the current lanes before staging any input or issuing CUDA.
pub(crate) fn run_wave_with_plan<F>(
    lanes: &mut [ServingLane],
    slots: &[usize],
    plan: &RoundPlan,
    launch: F,
) -> anyhow::Result<(Vec<LaneCommit>, WaveTimings)>
where
    F: FnOnce(
        &RoundPlan,
        &[ServingLane],
    ) -> anyhow::Result<(RecordLayout, usize, Vec<u8>, Vec<i64>)>,
{
    if slots.len() != lanes.len() {
        anyhow::bail!(
            "{} completion slot(s) for {} speculative lane(s)",
            slots.len(),
            lanes.len()
        );
    }
    validate_plan(plan, lanes)?;
    let mut timings = WaveTimings::default();
    for &index in &plan.submitted {
        plan.named.apply_commit_lag(&mut lanes[index].limits);
    }
    let launch_began = std::time::Instant::now();
    let (layout, frame, table, pending) = launch(plan, lanes)?;
    timings.launch_us = std::time::Instant::now()
        .duration_since(launch_began)
        .as_micros()
        .try_into()
        .unwrap_or(u64::MAX);
    if pending.len() != lanes.len() {
        anyhow::bail!(
            "{} pending word(s) for {} speculative lane(s)",
            pending.len(),
            lanes.len()
        );
    }
    let records = WaveRecords::new(layout, &table);
    let wave: Vec<WaveLane<'_>> = slots
        .iter()
        .enumerate()
        .map(|(lane, &slot)| {
            if plan.lengths[lane].is_some() {
                WaveLane::submitted(frame, slot, pending[lane])
            } else {
                WaveLane::finished()
            }
        })
        .collect();
    let commit_began = std::time::Instant::now();
    let commits = commit_validated(plan, lanes, &wave, &records)?;
    timings.commit_us = std::time::Instant::now()
        .duration_since(commit_began)
        .as_micros()
        .try_into()
        .unwrap_or(u64::MAX);
    Ok((commits, timings))
}

/// Commit one planned speculative wave atomically.
///
/// `plan` is the selected [`RoundPlan`] (graph choice and per-lane lengths
/// remain `SpeculativeCatalog::plan`'s job). `lanes` must be the exact
/// admission-ordered slice the plan was built from, finished lanes included;
/// `wave` holds one binding per lane in that same order (`WaveLane::finished`
/// for a finished lane), and `records` is the device table read by physical
/// slot. All bindings in one wave must use the same frame: one launch writes
/// one frame of the double-buffered table.
///
/// All validation, row reads and per-lane probes complete before any candidate
/// lane is swapped in. On `Err` every input lane is unchanged; on `Ok` the
/// returned outcomes are in lane order and only the submitted lanes were
/// advanced.
#[allow(dead_code)] // retained whole-wave API; serving uses commit_lanes
pub fn commit_wave(
    plan: &RoundPlan,
    lanes: &mut [ServingLane],
    wave: &[WaveLane<'_>],
    records: &WaveRecords<'_>,
) -> Result<WaveCommit, WaveRefusal> {
    validate_plan(plan, lanes)?;
    validate_bindings(plan, lanes, wave, records)?;

    // Read every bound row before touching any lane. The read is the ABI-4
    // structural gate; a malformed row refuses the whole wave.
    let mut by_lane: Vec<Option<Record>> = vec![None; lanes.len()];
    for &lane_index in &plan.submitted {
        let binding = wave.get(lane_index).ok_or_else(|| {
            invariant(format!("submitted lane {lane_index} lost its wave binding"))
        })?;
        let at = binding.slot.ok_or_else(|| {
            invariant(format!("submitted lane {lane_index} has no physical slot"))
        })?;
        let record = match records.read(at) {
            Ok(record) => record,
            Err(ReadFault::NoRow { .. }) => {
                return Err(WaveRefusal::Slot {
                    lane: lane_index,
                    at: Some(at),
                    fault: SlotFault::OutsideTable,
                });
            }
            Err(fault) => {
                return Err(WaveRefusal::Record {
                    lane: lane_index,
                    at,
                    fault,
                });
            }
        };
        let Some(slot) = by_lane.get_mut(lane_index) else {
            return Err(invariant(format!(
                "lane {lane_index} is outside the read buffer"
            )));
        };
        *slot = Some(record);
    }

    // Probe every lane against cloned `Lane` state with the same core
    // transaction the confirmed commit uses. This is where a stale, malformed,
    // device-failing, over-budget/context or width-one record is refused,
    // before any grammar step or host lane is advanced. It also yields the
    // published prefix the staged grammar steps must describe.
    for &lane_index in &plan.submitted {
        let host = lanes.get(lane_index).ok_or_else(|| {
            invariant(format!(
                "submitted lane {lane_index} is outside the lane list"
            ))
        })?;
        let planned = planned_length(plan, lane_index)?;
        let binding = wave
            .get(lane_index)
            .ok_or_else(|| invariant(format!("submitted lane {lane_index} lost its binding")))?;
        let at = binding.slot.ok_or_else(|| {
            invariant(format!("submitted lane {lane_index} has no physical slot"))
        })?;
        let record = by_lane
            .get(lane_index)
            .and_then(Option::as_ref)
            .ok_or_else(|| invariant(format!("submitted lane {lane_index} has no record")))?;
        let mut probe = host.lane.clone();
        let publish = mtp::commit_round(
            &mut probe,
            &host.limits,
            &plan.named.graph,
            planned,
            record,
            binding.pending,
        )
        .map_err(|fault| WaveRefusal::Round {
            lane: lane_index,
            at,
            fault,
        })?;
        if let Some(steps) = binding.grammar {
            validate_grammar_steps(lane_index, at, steps, &publish.published)?;
        }
    }

    // Stage all lanes through the confirmed host commit on cloned values. No
    // `lanes` element is touched until every submitted lane has staged.
    let mut staged = lanes.to_vec();
    let mut outcomes: Vec<Option<CommitOutcome>> = vec![None; lanes.len()];
    for &lane_index in &plan.submitted {
        let planned = planned_length(plan, lane_index)?;
        let binding = wave
            .get(lane_index)
            .ok_or_else(|| invariant(format!("submitted lane {lane_index} lost its binding")))?;
        let at = binding.slot.ok_or_else(|| {
            invariant(format!("submitted lane {lane_index} has no physical slot"))
        })?;
        let record = by_lane
            .get(lane_index)
            .and_then(Option::as_ref)
            .ok_or_else(|| invariant(format!("submitted lane {lane_index} has no record")))?;
        let candidate = staged.get_mut(lane_index).ok_or_else(|| {
            invariant(format!(
                "submitted lane {lane_index} is outside the staged lanes"
            ))
        })?;
        let outcome = match binding.grammar {
            Some(steps) => {
                let mut next_step = steps.iter();
                let mut callback = |_token: u32| -> anyhow::Result<GrammarStep> {
                    next_step.next().cloned().ok_or_else(|| {
                        anyhow::anyhow!("staged grammar steps ended before the publication")
                    })
                };
                candidate
                    .commit_with_grammar(
                        &plan.named.graph,
                        planned,
                        record,
                        binding.pending,
                        Some(&mut callback),
                    )
                    .map_err(|error| commit_refusal(lane_index, at, error))?
            }
            None => candidate
                .commit(&plan.named.graph, planned, record, binding.pending)
                .map_err(|error| commit_refusal(lane_index, at, error))?,
        };
        let Some(slot) = outcomes.get_mut(lane_index) else {
            return Err(invariant(format!(
                "lane {lane_index} is outside the outcome buffer"
            )));
        };
        *slot = Some(outcome);
    }

    // Everything is validated and staged; this is the only host publication
    // point. It has no fallible step.
    for (lane, staged_lane) in lanes.iter_mut().zip(staged) {
        *lane = staged_lane;
    }
    Ok(WaveCommit { outcomes })
}

/// The plan's reserved length for one submitted lane.
fn planned_length(plan: &RoundPlan, lane: usize) -> Result<usize, WaveRefusal> {
    plan.lengths
        .get(lane)
        .copied()
        .flatten()
        .ok_or_else(|| invariant(format!("submitted lane {lane} has no planned length")))
}

/// Plan integrity: the selected plan and lane list must describe the same
/// live set, lengths and graph. Length selection itself stays in
/// `SpeculativeCatalog::plan`; this only refuses a plan that cannot be the
/// selected wave (a dropped live lane, a finished lane given inputs, a
/// width-one lane planned wide, or a reserved total past the graph).
fn validate_plan(plan: &RoundPlan, lanes: &[ServingLane]) -> Result<(), WaveRefusal> {
    let graph = plan.named.graph;
    if lanes.is_empty() {
        return Err(plan_refusal(
            None,
            "a speculative wave needs at least one lane",
        ));
    }
    if plan.lengths.len() != lanes.len() {
        return Err(plan_refusal(
            None,
            format!(
                "{} planned length(s) for {} lane(s)",
                plan.lengths.len(),
                lanes.len()
            ),
        ));
    }
    let mut submitted = Vec::new();
    let mut total = 0usize;
    for (index, (lane, planned)) in lanes.iter().zip(plan.lengths.iter()).enumerate() {
        if lane.lane.is_finished() {
            if planned.is_some() {
                return Err(plan_refusal(
                    Some(index),
                    "a finished lane carries a planned query length",
                ));
            }
            continue;
        }
        // A live lane with no length is outside the round's cohort mask. The
        // reference submits only the mask (`scheduler/rounds.rs:296-436`); the
        // lane keeps its host state and is planned again next round.
        let Some(length) = *planned else {
            continue;
        };
        if length == 0 {
            return Err(plan_refusal(
                Some(index),
                "a submitted lane planned zero inputs",
            ));
        }
        // The row is the compact submission position, not the lane index: a
        // permuted mask (lanes 1 and 3 in a two-row graph) is legal.
        let row = submitted.len();
        if row >= graph.batch {
            return Err(plan_refusal(
                Some(index),
                format!(
                    "submission row {row} is outside {}'s {} captured row(s)",
                    plan.named.name, graph.batch
                ),
            ));
        }
        if length > graph.lane_limit() {
            return Err(plan_refusal(
                Some(index),
                format!(
                    "planned {length} input(s), past the graph's {} lane limit",
                    graph.lane_limit()
                ),
            ));
        }
        if lane_pins_width_one(lane) && length != 1 {
            return Err(plan_refusal(
                Some(index),
                format!("a grammar/stop lane must plan width one, not {length}"),
            ));
        }
        let ceiling = mtp::lane_ceiling(&lane.lane, &lane.limits, &graph);
        if length > ceiling {
            return Err(plan_refusal(
                Some(index),
                format!(
                    "planned {length} input(s), past this lane's {ceiling}-input ceiling \
                     (budget, context or pending state)"
                ),
            ));
        }
        if lane.width_one() && graph.width != 1 {
            return Err(plan_refusal(
                Some(index),
                format!(
                    "a grammar/host-stop lane requires {}'s width-one graph, not width {}",
                    plan.named.name, graph.width
                ),
            ));
        }
        total = total.checked_add(length).ok_or_else(|| {
            plan_refusal(Some(index), "the planned query length total overflowed")
        })?;
        submitted.push(index);
    }
    if submitted.is_empty() {
        return Err(plan_refusal(
            None,
            "a speculative wave needs at least one submitted lane",
        ));
    }
    if plan.submitted != submitted {
        return Err(plan_refusal(
            None,
            "the submitted lane list is not the planned lanes in admission order",
        ));
    }
    if plan.total_rows != total {
        return Err(plan_refusal(
            None,
            format!(
                "the plan reserves {} row(s) but its lengths sum to {total}",
                plan.total_rows
            ),
        ));
    }
    if !plan.named.device_prefix && total > graph.packed {
        return Err(plan_refusal(
            None,
            format!(
                "the wave reserves {total} row(s), past {}'s packed capacity {}",
                plan.named.name, graph.packed
            ),
        ));
    }
    Ok(())
}

/// A lane the planner must submit at length one. `ServingLane::width_one`
/// covers the HTTP stop flag and grammar; core host-stop token strings also
/// force width one in `commit_round` and `lane_ceiling`.
fn lane_pins_width_one(lane: &ServingLane) -> bool {
    lane.width_one() || lane.lane.stop_strings.iter().any(|stop| !stop.is_empty())
}

/// Physical-slot and staged-grammar bindings, in lane order.
fn validate_bindings(
    plan: &RoundPlan,
    lanes: &[ServingLane],
    wave: &[WaveLane<'_>],
    records: &WaveRecords<'_>,
) -> Result<(), WaveRefusal> {
    if wave.len() != lanes.len() {
        return Err(plan_refusal(
            None,
            format!("{} binding(s) for {} lane(s)", wave.len(), lanes.len()),
        ));
    }
    let mut seen: Vec<(PhysicalSlot, usize)> = Vec::new();
    let mut wave_frame: Option<(usize, usize)> = None;
    for (index, binding) in wave.iter().enumerate() {
        let Some(lane) = lanes.get(index) else {
            return Err(invariant(format!("lane {index} is outside the lane list")));
        };
        let submitted = plan.lengths.get(index).copied().flatten().is_some();
        match (submitted, binding.slot) {
            (true, None) => {
                return Err(WaveRefusal::Slot {
                    lane: index,
                    at: None,
                    fault: SlotFault::Missing,
                });
            }
            (false, Some(at)) => {
                return Err(WaveRefusal::Slot {
                    lane: index,
                    at: Some(at),
                    fault: SlotFault::Unsubmitted,
                });
            }
            (true, Some(at)) => {
                if at.frame >= records.layout.frames() || at.slot >= records.layout.lanes() {
                    return Err(WaveRefusal::Slot {
                        lane: index,
                        at: Some(at),
                        fault: SlotFault::OutsideTable,
                    });
                }
                if let Some((_, other)) = seen.iter().find(|(slot, _)| *slot == at) {
                    return Err(WaveRefusal::Slot {
                        lane: index,
                        at: Some(at),
                        fault: SlotFault::Duplicate { other: *other },
                    });
                }
                match wave_frame {
                    None => wave_frame = Some((at.frame, index)),
                    Some((frame, other)) if frame != at.frame => {
                        return Err(WaveRefusal::Slot {
                            lane: index,
                            at: Some(at),
                            fault: SlotFault::MixedFrame { frame, other },
                        });
                    }
                    Some(_) => {}
                }
                let invalid_pending = binding.pending < -1
                    || binding.pending > i64::from(u32::MAX)
                    || u32::try_from(binding.pending).is_ok_and(|token| token >= lane.limits.vocab);
                if invalid_pending {
                    return Err(WaveRefusal::Slot {
                        lane: index,
                        at: Some(at),
                        fault: SlotFault::InvalidPending,
                    });
                }
                seen.push((at, index));
            }
            (false, None) => {}
        }
        match (lane.lane.grammar, binding.grammar) {
            (true, None) if submitted => {
                return Err(WaveRefusal::Grammar {
                    lane: index,
                    at: binding.slot,
                    detail: "a grammar lane requires staged grammar steps".to_string(),
                });
            }
            (false, Some(_)) => {
                return Err(WaveRefusal::Grammar {
                    lane: index,
                    at: binding.slot,
                    detail: "grammar steps were supplied for an unconstrained lane".to_string(),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

/// The staged steps must describe exactly the tokens the committed record
/// publishes, with completion only at the end.
fn validate_grammar_steps(
    lane: usize,
    at: PhysicalSlot,
    steps: &[GrammarStep],
    published: &[u32],
) -> Result<(), WaveRefusal> {
    if steps.len() != published.len() {
        return Err(WaveRefusal::Grammar {
            lane,
            at: Some(at),
            detail: format!(
                "{} staged grammar step(s) for {} published token(s)",
                steps.len(),
                published.len()
            ),
        });
    }
    for (index, step) in steps.iter().enumerate() {
        match step {
            GrammarStep::Tokens(row) => {
                if row.iter().all(|word| *word == 0) {
                    return Err(WaveRefusal::Grammar {
                        lane,
                        at: Some(at),
                        detail: format!("step {index} is an all-zero mask instead of Complete"),
                    });
                }
            }
            GrammarStep::Complete => {
                if index + 1 != steps.len() {
                    return Err(WaveRefusal::Grammar {
                        lane,
                        at: Some(at),
                        detail: format!(
                            "completion at step {index} precedes the end of the publication"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

fn plan_refusal(lane: Option<usize>, detail: impl Into<String>) -> WaveRefusal {
    WaveRefusal::Plan {
        lane,
        detail: detail.into(),
    }
}

fn invariant(detail: impl Into<String>) -> WaveRefusal {
    WaveRefusal::Invariant {
        detail: detail.into(),
    }
}

/// Keep a failed confirmed commit typed when it still carries the core
/// [`RoundFault`]; otherwise report the staged error without inventing one.
fn commit_refusal(lane: usize, at: PhysicalSlot, error: anyhow::Error) -> WaveRefusal {
    if let Some(fault) = error.downcast_ref::<RoundFault>() {
        return WaveRefusal::Round {
            lane,
            at,
            fault: *fault,
        };
    }
    WaveRefusal::Commit {
        lane,
        at,
        detail: format!("{error:#}"),
    }
}

/// The host bytes one request's speculative round already wrote, by device
/// address.
///
/// A round's frame contains the graph's control inputs plus the executor's
/// `submission_sequence` and `frame_index`. For one lane, only the sequence,
/// the frame parity and (when the adaptive policy changes its ceiling) the
/// length row differ from round to round; every other write is byte-identical.
/// Copying those again is pure host latency, not a device requirement: the
/// captured program reads the control buffers, and nothing in the graph writes
/// them back.
///
/// A write is skipped only when this same request wrote the **same address**
/// with the **same bytes in the immediately preceding round**. A gap (a buffer
/// that was not staged last round) forces a write, so a device-side mutation
/// cannot be preserved by a stale host image. This keeps the rule a local
/// property of the round loop rather than a package-specific whitelist.
#[derive(Debug, Default)]
pub struct RoundStager {
    previous: std::collections::HashMap<u64, std::sync::Arc<[u8]>>,
    next: std::collections::HashMap<u64, std::sync::Arc<[u8]>>,
    /// Writes issued this round.
    pub uploads: usize,
    /// Writes skipped because the previous round staged the same bytes.
    pub skipped: usize,
    /// Bytes in `uploads`.
    pub bytes: usize,
    /// Bytes in `skipped`.
    pub skipped_bytes: usize,
}

impl RoundStager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Start a round: clear the pending image and the per-round counters.
    pub fn begin_round(&mut self) {
        self.next.clear();
        self.uploads = 0;
        self.skipped = 0;
        self.bytes = 0;
        self.skipped_bytes = 0;
    }

    /// Record one write. `true` means the caller must copy it to `va`; `false`
    /// means the previous round's bytes are already there.
    pub fn changed(&mut self, va: u64, data: &[u8]) -> bool {
        if let Some(previous) = self.previous.get(&va) {
            if previous.as_ref() == data {
                self.skipped += 1;
                self.skipped_bytes += data.len();
                self.next.insert(va, std::sync::Arc::clone(previous));
                return false;
            }
        }
        self.uploads += 1;
        self.bytes += data.len();
        self.next.insert(va, std::sync::Arc::from(data));
        true
    }

    /// [`RoundStager::changed`] for a write whose data is the zero fill.
    pub fn changed_zero(&mut self, va: u64, len: usize) -> bool {
        if let Some(previous) = self.previous.get(&va) {
            if previous.len() == len && previous.iter().all(|&byte| byte == 0) {
                self.skipped += 1;
                self.skipped_bytes += len;
                self.next.insert(va, std::sync::Arc::clone(previous));
                return false;
            }
        }
        self.uploads += 1;
        self.bytes += len;
        self.next.insert(va, std::sync::Arc::from(vec![0u8; len]));
        true
    }

    /// Commit this round's image as the comparison point for the next round.
    pub fn end_round(&mut self) {
        self.previous = std::mem::take(&mut self.next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::mtp::{DeviceLane, SpecGraph};

    const EOS: u32 = 248044;
    const VOCAB: u32 = 248320;

    /// The round frame's static control inputs are written once; only the
    /// submission sequence, the frame parity and a changed length row are
    /// copied after that. A buffer absent for one round is rewritten when it
    /// returns, so a gap cannot preserve a device-side mutation.
    #[test]
    fn the_round_stager_uploads_only_bytes_that_changed() {
        const PAGE_VA: u64 = 0x1000;
        const STATE_VA: u64 = 0x2000;
        const SLOTS_VA: u64 = 0x3000;
        const LENGTH_VA: u64 = 0x4000;
        const SEQ_VA: u64 = 0x5000;
        const FRAME_VA: u64 = 0x6000;
        let page = vec![7u8; 1024];
        let state = vec![1u8; 64];
        let slots = vec![0xffu8; 128];
        let length = 8i64.to_le_bytes();
        let frame = 0i32.to_le_bytes();
        let mut stager = RoundStager::new();

        stager.begin_round();
        assert!(stager.changed(PAGE_VA, &page));
        assert!(stager.changed(STATE_VA, &state));
        assert!(stager.changed(SLOTS_VA, &slots));
        assert!(stager.changed(LENGTH_VA, &length));
        assert!(stager.changed(SEQ_VA, &1i64.to_le_bytes()));
        assert!(stager.changed(FRAME_VA, &frame));
        stager.end_round();
        assert_eq!(stager.uploads, 6);
        assert_eq!(stager.bytes, 1024 + 64 + 128 + 8 + 8 + 4);
        assert_eq!(stager.skipped, 0);

        // Round 2: only the submission sequence moves.
        stager.begin_round();
        assert!(!stager.changed(PAGE_VA, &page));
        assert!(!stager.changed(STATE_VA, &state));
        assert!(!stager.changed(SLOTS_VA, &slots));
        assert!(!stager.changed(LENGTH_VA, &length));
        assert!(stager.changed(SEQ_VA, &2i64.to_le_bytes()));
        assert!(!stager.changed(FRAME_VA, &frame));
        stager.end_round();
        assert_eq!(stager.uploads, 1);
        assert_eq!(stager.bytes, 8);
        assert_eq!(stager.skipped, 5);
        assert_eq!(stager.skipped_bytes, 1024 + 64 + 128 + 8 + 4);

        // Round 3: the sequence and the frame parity both move.
        stager.begin_round();
        assert!(!stager.changed(PAGE_VA, &page));
        assert!(!stager.changed(STATE_VA, &state));
        assert!(!stager.changed(SLOTS_VA, &slots));
        assert!(!stager.changed(LENGTH_VA, &length));
        assert!(stager.changed(SEQ_VA, &3i64.to_le_bytes()));
        assert!(stager.changed(FRAME_VA, &1i32.to_le_bytes()));
        stager.end_round();
        assert_eq!(stager.uploads, 2);
        assert_eq!(stager.bytes, 12);
        assert_eq!(stager.skipped, 4);

        // Round 4: the state write is absent. Round 5 reintroduces it with the
        // round-1 bytes; it must be copied again because it was not staged in
        // the immediately preceding round.
        stager.begin_round();
        assert!(!stager.changed(PAGE_VA, &page));
        assert!(!stager.changed(SLOTS_VA, &slots));
        assert!(!stager.changed(LENGTH_VA, &length));
        assert!(!stager.changed(SEQ_VA, &3i64.to_le_bytes()));
        assert!(!stager.changed(FRAME_VA, &1i32.to_le_bytes()));
        stager.end_round();
        assert_eq!(stager.uploads, 0);
        assert_eq!(stager.skipped, 5);

        stager.begin_round();
        assert!(!stager.changed(PAGE_VA, &page));
        assert!(stager.changed(STATE_VA, &state));
        assert!(!stager.changed(SLOTS_VA, &slots));
        assert!(!stager.changed(LENGTH_VA, &length));
        assert!(!stager.changed(SEQ_VA, &3i64.to_le_bytes()));
        assert!(!stager.changed(FRAME_VA, &1i32.to_le_bytes()));
        stager.end_round();
        assert_eq!(stager.uploads, 1);
        assert_eq!(stager.bytes, 64);
    }

    /// A zero-fill write is compared without allocating the fill on a hit and
    /// is copied when its length changes.
    #[test]
    fn the_round_stager_handles_zero_fill_writes() {
        let mut stager = RoundStager::new();
        stager.begin_round();
        assert!(stager.changed_zero(0x7000, 16));
        assert_eq!(stager.bytes, 16);
        stager.end_round();

        stager.begin_round();
        assert!(!stager.changed_zero(0x7000, 16));
        assert_eq!(stager.skipped, 1);
        assert_eq!(stager.skipped_bytes, 16);
        stager.end_round();

        stager.begin_round();
        assert!(stager.changed_zero(0x7000, 8));
        assert_eq!(stager.uploads, 1);
        assert_eq!(stager.bytes, 8);
        stager.end_round();
    }

    /// The admission record the prefill write leaves: consumed = prompt,
    /// generated = 1, one published/pending token, lag one draft-cache token.
    fn admission(generation: i64, prompt: usize, first: u32) -> Record {
        let mut tokens = [-1i64; 8];
        tokens[0] = first as i64;
        Record {
            generation,
            sequence: 5,
            consumed: prompt as i64,
            generated: 1,
            sampled: first as i64,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: prompt as i64 - 1,
            width: 1,
            tokens,
        }
    }

    pub(crate) fn lane(
        generation: i64,
        prompt: usize,
        first: u32,
        budget: usize,
        context: usize,
    ) -> anyhow::Result<(ServingLane, DeviceLane)> {
        let record = admission(generation, prompt, first);
        let host = ServingLane::from_admission_record(
            &record,
            generation,
            prompt,
            first,
            budget,
            context,
            vec![EOS],
            ember_core::mtp::EosPolicy::default(),
            VOCAB,
            false,
            false,
        )?;
        let device = DeviceLane::new(generation, 5, prompt, first, &host.limits);
        Ok((host, device))
    }

    fn record_words(record: &Record, capacity: usize) -> Vec<i64> {
        let mut w = vec![0i64; 16 + capacity];
        w[0] = record.generation;
        w[1] = record.sequence;
        w[2] = record.consumed;
        w[3] = record.generated;
        w[4] = record.sampled;
        w[5] = record.status;
        w[6] = record.error;
        w[8] = record.emitted as i64;
        w[9] = record.offered as i64;
        w[10] = record.accepted as i64;
        w[11] = record.copy_mask as i64;
        w[12] = -1;
        w[13] = record.draft_cursor;
        w[15] = record.width as i64;
        w[16..16 + capacity].copy_from_slice(&record.tokens[..capacity]);
        w
    }

    fn put_record(
        table: &mut [u8],
        layout: &RecordLayout,
        frame: usize,
        slot: usize,
        record: &Record,
    ) {
        let offset = layout
            .row_offset(frame, slot)
            .expect("the test's physical slot is inside the table");
        let capacity = layout.token_capacity().unwrap_or(8);
        for (index, word) in record_words(record, capacity).iter().enumerate() {
            let start = offset + index * 8;
            table[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
    }

    pub(crate) fn record_table(layout: &RecordLayout, rows: &[(usize, usize, Record)]) -> Vec<u8> {
        let mut table = vec![0u8; layout.table_bytes()];
        for (frame, slot, record) in rows {
            put_record(&mut table, layout, *frame, *slot, record);
        }
        table
    }

    pub(crate) fn layout() -> RecordLayout {
        RecordLayout::from_shape(&[2, 16, 24]).expect("the measured [2,16,24] table")
    }

    #[test]
    fn device_prefix_ceilings_may_exceed_the_captured_packed_budget() {
        let name = "packed-speculative2x8-drafts7-tokens10";
        let graph = SpecGraph::from_name(name).unwrap();
        let (a, _) = lane(7, 53, 900, 16, 512).unwrap();
        let (b, _) = lane(8, 17, 800, 16, 512).unwrap();
        let plan = RoundPlan {
            named: crate::mtp_serve::NamedSpecGraph {
                name: name.to_string(),
                graph,
                device_prefix: true,
                draft_bindings: true,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            },
            lengths: vec![Some(8), Some(8)],
            submitted: vec![0, 1],
            total_rows: 16,
        };
        assert!(
            validate_plan(&plan, &[a.clone(), b.clone()]).is_ok(),
            "two eight-row ceilings are legal for a ten-row device-prefix graph"
        );

        let mut host = plan;
        host.named.device_prefix = false;
        let err = validate_plan(&host, &[a, b]).unwrap_err();
        assert!(
            matches!(&err, WaveRefusal::Plan { detail, .. }
                if detail.contains("packed capacity")),
            "a host-allocated plan still has to fit P: {err:?}"
        );
    }
}

#[cfg(test)]
mod identity_tests;
