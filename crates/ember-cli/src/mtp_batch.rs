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
    use crate::mtp_serve::{PackageEligibility, SpecPackageFacts, SpeculativeCatalog};
    use ember_core::mtp::{DeviceLane, End, RecordFault, SpecGraph};
    use ember_core::{LoadPlan, Metadata};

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

    /// The measured gb202 catalog: real graph selection and real per-lane
    /// planning from `SpeculativeCatalog::plan`, not a hand-built wave.
    fn catalog() -> SpeculativeCatalog {
        let raw: &'static [u8] = include_bytes!("../../../fixtures/gb202-manifest.bin");
        let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
        let model = meta.model_contract().expect("model contract");
        let dir = meta.directory().expect("directory");
        let plan = LoadPlan::build(&dir).expect("load plan");
        let facts = SpecPackageFacts::from_metadata(&meta, VOCAB);
        match SpeculativeCatalog::validate_package(&model, &plan, &facts)
            .expect("the measured gb202 surface validates")
        {
            PackageEligibility::Eligible(catalog) => catalog,
            other => panic!("gb202 must be eligible, got {other:?}"),
        }
    }

    /// The measured gb202 surface with its four-row graph renamed to the
    /// ABI-6 packed four-by-eight shape: the cohort this test commits is the
    /// one the GPU pass ran, at the width the record must carry.
    fn packed_four_lane_catalog() -> SpeculativeCatalog {
        let raw: &'static [u8] = include_bytes!("../../../fixtures/gb202-manifest.bin");
        let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
        let mut model = meta.model_contract().expect("model contract");
        let mut graph = model
            .graphs
            .iter()
            .find(|graph| graph.name == "speculative4x4")
            .expect("the measured four-row graph")
            .clone();
        graph.name = "packed-speculative4x8-drafts7-tokens32".to_string();
        graph.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
        for input in &mut graph.inputs {
            if input.name == "query_lengths" {
                input.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
                input.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
            }
        }
        graph.state_rows_per_request = 8;
        model.graphs = vec![graph];
        model
            .cache
            .page_tables
            .retain(|view| view.buffer == "page_tables");
        model.cache.regions = 1;
        match SpeculativeCatalog::classify(&model) {
            PackageEligibility::Eligible(catalog) => catalog,
            other => panic!("the packed four-lane catalog must be eligible: {other:?}"),
        }
    }

    fn plan_for(catalog: &SpeculativeCatalog, lanes: &[ServingLane], width: usize) -> RoundPlan {
        catalog
            .plan(lanes, width)
            .expect("the measured catalog plans the wave")
    }

    fn fixed_policy(catalog: &SpeculativeCatalog) -> VerificationPolicy {
        VerificationPolicy {
            draft_tokens: catalog.max_drafts(),
            adaptive: false,
            max_verification_tokens: 0,
            alpha: 1.0,
        }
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

    fn assert_lanes_unchanged(lanes: &[ServingLane], before: &[ServingLane]) {
        assert_eq!(lanes.len(), before.len());
        for (lane, before) in lanes.iter().zip(before) {
            assert_eq!(lane.lane, before.lane, "lane state changed on refusal");
            assert_eq!(lane.limits, before.limits);
            assert_eq!(lane.host_stop, before.host_stop);
        }
    }

    #[test]
    fn two_physical_slots_commit_independently_in_lane_order() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(plan.named.name, "speculative2x3");
        assert_eq!(plan.lengths, vec![Some(3), Some(3)]);

        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        assert_eq!(rec_a.vector(), &[10, 11, 12]);
        assert_eq!(rec_b.vector(), &[22]);

        let layout = layout();
        // A is physical slot 7 and B is slot 2 even though they are submission
        // rows 0 and 1. Slot 0 holds a structurally valid decoy with another
        // generation: reading admission position instead of the binding would
        // refuse this wave.
        let mut decoy = rec_a.clone();
        decoy.generation = 99;
        let table = record_table(
            &layout,
            &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone()), (0, 0, decoy)],
        );
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes.len(), 2);

        let out_a = outcomes[0].as_ref().expect("lane 0 committed");
        let out_b = outcomes[1].as_ref().expect("lane 1 committed");
        assert_eq!(out_a.publish.published, vec![10, 11, 12]);
        assert_eq!(out_b.publish.published, vec![22]);
        assert_eq!(out_a.publish.end, Some(End::Length));
        assert_eq!(out_b.publish.end, None);
        assert_eq!(out_a.published_tokens, 4);
        assert_eq!(out_b.published_tokens, 2);
        assert_eq!(
            out_a.round_tokens, 3,
            "per-round, not the lane's 4-token text"
        );
        assert_eq!(out_b.round_tokens, 1);
        assert_eq!(out_a.snapshot_point, 56);
        assert_eq!(out_b.snapshot_point, 18);
        assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
        assert_eq!(lanes[1].lane.text, vec![800, 22]);
        assert!(!lanes[1].lane.text.contains(&20));
        assert!(!lanes[1].lane.text.contains(&21));
        assert!(!lanes[0].lane.text.contains(&99));
    }

    /// The same lane state and the same device record commit to the same
    /// publish whether the lane runs alone or as one of four rows of a packed
    /// 4x8 round. Different lanes carry different accepted lengths (3/0/2/1),
    /// so a cohort that read a sibling's row or shared a verdict fails.
    #[test]
    fn a_packed_four_lane_wave_commits_each_lane_as_its_solo_round() {
        let catalog = packed_four_lane_catalog();
        let named = catalog.graphs()[0].clone();
        assert_eq!(named.name, "packed-speculative4x8-drafts7-tokens32");
        assert_eq!(named.graph.width, 8);
        assert_eq!(named.graph.drafts, 7);
        let graph = named.graph;
        let accepted = [3usize, 0, 2, 1];
        let mut hosts = Vec::with_capacity(4);
        let mut records = Vec::with_capacity(4);
        for (index, &accepted) in accepted.iter().enumerate() {
            let (host, mut device) = lane(
                7 + index as i64,
                50 + 10 * index,
                900 + index as u32,
                64,
                512,
            )
            .unwrap();
            let drafts: Vec<u32> = (0..7)
                .map(|depth| 1_000 + 100 * index as u32 + depth)
                .collect();
            let record = device.round(
                &graph,
                &host.limits,
                &drafts,
                accepted,
                2_000 + index as u32,
            );
            assert_eq!(record.emitted, accepted + 1);
            assert_eq!(record.offered, 7);
            hosts.push(host);
            records.push(record);
        }
        let layout = layout();
        let rows: Vec<(usize, usize, Record)> = (0..4)
            .map(|index| (0, index, records[index].clone()))
            .collect();
        let table = record_table(&layout, &rows);
        let wave_records = WaveRecords::new(layout, &table);
        let plan = RoundPlan {
            named,
            lengths: vec![Some(8); 4],
            submitted: vec![0, 1, 2, 3],
            total_rows: 32,
        };
        let wave: Vec<WaveLane<'_>> = (0..4)
            .map(|index| WaveLane::submitted(0, index, rows[index].2.sampled))
            .collect();
        let mut lanes = hosts.clone();
        let commits = commit_lanes(&plan, &mut lanes, &wave, &wave_records)
            .expect("the packed four-lane wave commits");
        for index in 0..4 {
            let solo_plan = RoundPlan {
                named: plan.named.clone(),
                lengths: vec![Some(8)],
                submitted: vec![0],
                total_rows: 8,
            };
            let mut solo_lane = vec![hosts[index].clone()];
            let solo_wave = [WaveLane::submitted(0, index, rows[index].2.sampled)];
            let solo = commit_lanes(&solo_plan, &mut solo_lane, &solo_wave, &wave_records)
                .expect("the same lane commits alone");
            let (packed, alone) = match (&commits[index], &solo[0]) {
                (LaneCommit::Committed(packed), LaneCommit::Committed(alone)) => (packed, alone),
                other => panic!("lane {index} refused: {other:?}"),
            };
            assert_eq!(
                packed.publish.published, alone.publish.published,
                "lane {index} published a different vector when packed"
            );
            assert_eq!(packed.publish.accepted, accepted[index]);
            assert_eq!(packed.publish.accepted, alone.publish.accepted);
            assert_eq!(packed.publish.offered, alone.publish.offered);
            assert_eq!(packed.round_tokens, alone.round_tokens);
            assert_eq!(lanes[index].lane, solo_lane[0].lane);
        }
    }

    /// The same four-lane packed wave with the lanes at permuted physical
    /// slots, committed for two rounds. The module's packed test uses slots
    /// 0..3, so a row and its slot coincide inside its packed wave; a commit
    /// that reads the record by compact row instead of physical slot still
    /// fails that test, but only through its solo leg (each solo plan commits
    /// one lane at compact row 0 whose physical slot is above 0 for lanes
    /// 1..3). Here row `r` binds slot `[2, 0, 3, 1][r]`, so the row-for-slot
    /// read picks a sibling's record inside the packed wave itself. The
    /// per-lane ceilings `[8, 6, 4, 8]` exercise the plan's ceiling and total
    /// validation, not a staged value. Round 1 accepts `[3, 0, 2, 1]` and
    /// round 2 accepts `[1, 2, 0, 1]`, so every lane publishes a different
    /// per-round verdict and then advances its own counters. Each lane's
    /// round-2 commit is compared with the same lane committing alone against
    /// the same table.
    #[test]
    fn a_packed_four_lane_wave_commits_permuted_slots_and_advances_each_lane_alone() {
        let catalog = packed_four_lane_catalog();
        let named = catalog.graphs()[0].clone();
        assert_eq!(named.name, "packed-speculative4x8-drafts7-tokens32");
        assert_eq!(named.graph.width, 8);
        assert_eq!(named.graph.drafts, 7);
        let graph = named.graph;
        let slots = [2usize, 0, 3, 1];
        let accepted = [[3usize, 0, 2, 1], [1, 2, 0, 1]];
        let offered = [[7usize, 5, 3, 7], [7, 5, 3, 7]];
        let ceilings = [8usize, 6, 4, 8];
        let mut hosts = Vec::with_capacity(4);
        let mut devices = Vec::with_capacity(4);
        for (index, _) in slots.iter().enumerate() {
            let (host, device) = lane(
                7 + index as i64,
                50 + 10 * index,
                900 + index as u32,
                64,
                512,
            )
            .unwrap();
            hosts.push(host);
            devices.push(device);
        }
        let layout = layout();
        let round = |devices: &mut [ember_core::mtp::DeviceLane], index: usize, depth: usize| {
            let drafts: Vec<u32> = (0..offered[depth][index] as u32)
                .map(|draft| 1_000 + 100 * index as u32 + 10 * depth as u32 + draft)
                .collect();
            devices[index].round(
                &graph,
                &hosts[index].limits,
                &drafts,
                accepted[depth][index],
                2_000 + 10 * depth as u32 + index as u32,
            )
        };
        let mut hosts_after = hosts.clone();
        for (depth, verdicts) in accepted.iter().enumerate() {
            let records: Vec<Record> = (0..4)
                .map(|index| round(&mut devices, index, depth))
                .collect();
            for (index, record) in records.iter().enumerate() {
                assert_eq!(record.emitted, verdicts[index] + 1);
                assert_eq!(record.offered, offered[depth][index]);
            }
            let rows: Vec<(usize, usize, Record)> = (0..4)
                .map(|index| (depth, slots[index], records[index].clone()))
                .collect();
            let table = record_table(&layout, &rows);
            let wave_records = WaveRecords::new(layout, &table);
            let plan = RoundPlan {
                named: named.clone(),
                lengths: ceilings.iter().map(|ceiling| Some(*ceiling)).collect(),
                submitted: vec![0, 1, 2, 3],
                total_rows: ceilings.iter().sum(),
            };
            let wave: Vec<WaveLane<'_>> = (0..4)
                .map(|index| WaveLane::submitted(depth, slots[index], rows[index].2.sampled))
                .collect();
            let mut lanes = hosts_after.clone();
            let commits = commit_lanes(&plan, &mut lanes, &wave, &wave_records)
                .expect("the packed four-lane wave commits");
            for index in 0..4 {
                let solo_plan = RoundPlan {
                    named: plan.named.clone(),
                    lengths: vec![Some(ceilings[index])],
                    submitted: vec![0],
                    total_rows: ceilings[index],
                };
                let mut solo_lane = vec![hosts_after[index].clone()];
                let solo_wave = [WaveLane::submitted(
                    depth,
                    slots[index],
                    rows[index].2.sampled,
                )];
                let solo = commit_lanes(&solo_plan, &mut solo_lane, &solo_wave, &wave_records)
                    .expect("the same lane commits alone");
                let (packed, alone) = match (&commits[index], &solo[0]) {
                    (LaneCommit::Committed(packed), LaneCommit::Committed(alone)) => {
                        (packed, alone)
                    }
                    other => panic!("round {depth} lane {index} refused: {other:?}"),
                };
                assert_eq!(
                    packed.publish.published, alone.publish.published,
                    "round {depth} lane {index} published a different vector when packed"
                );
                assert_eq!(
                    packed.publish.accepted, verdicts[index],
                    "round {depth} lane {index} accepted a sibling's verdict"
                );
                assert_eq!(packed.publish.accepted, alone.publish.accepted);
                assert_eq!(packed.publish.offered, alone.publish.offered);
                assert_eq!(packed.round_tokens, alone.round_tokens);
                assert_eq!(lanes[index].lane, solo_lane[0].lane);
            }
            hosts_after = lanes;
        }
    }

    #[test]
    fn a_shallow_abi6_table_commits_a_three_token_round() {
        // The 4-draft package declares `T = 5`, so each row is 21 words. The
        // commit path must read the same `speculative1x3` round from the
        // shorter vector and publish all three ids.
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
        let plan = plan_for(&catalog, std::slice::from_ref(&a), 3);
        let graph = plan.named.graph;
        let rec = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        assert_eq!(rec.vector(), &[10, 11, 12]);

        let layout = RecordLayout::from_shape(&[2, 16, 21]).expect("a T=5 completion table");
        assert_eq!(layout.token_capacity(), Some(5));
        let table = record_table(&layout, &[(0, 7, rec.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [WaveLane::submitted(0, 7, rec.sampled)];
        let mut lanes = [a];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcome = commit.outcomes()[0].as_ref().expect("lane 0 committed");
        assert_eq!(outcome.publish.published, vec![10, 11, 12]);
        assert_eq!(outcome.published_tokens, 4);
        assert_eq!(outcome.round_tokens, 3);
        assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
    }

    #[test]
    fn a_width_five_round_commits_on_a_t5_table() {
        // The target package declares `T = 5` and its widest graph is
        // `speculative1x5`: four drafts plus the sample fill the five slots.
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 16, 512).unwrap();
        let plan = plan_for(&catalog, std::slice::from_ref(&a), 5);
        assert_eq!(plan.named.name, "speculative1x5");
        assert_eq!(plan.named.graph.drafts, 4);
        assert_eq!(plan.named.graph.width, 5);
        let graph = plan.named.graph;
        let rec = dev_a.round(&graph, &a.limits, &[10, 11, 12, 13], 4, 14);
        assert_eq!(rec.width, 5);
        assert_eq!(rec.offered, 4);
        assert_eq!(rec.vector(), &[10, 11, 12, 13, 14]);

        let layout = RecordLayout::from_shape(&[2, 16, 21]).expect("a T=5 completion table");
        assert_eq!(layout.token_capacity(), Some(5));
        let table = record_table(&layout, &[(0, 7, rec.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [WaveLane::submitted(0, 7, rec.sampled)];
        let mut lanes = [a];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcome = commit.outcomes()[0].as_ref().expect("lane 0 committed");
        assert_eq!(outcome.publish.published, vec![10, 11, 12, 13, 14]);
        assert_eq!(
            outcome.width, 5,
            "the batched trace's width is the committed record's width"
        );
        assert_eq!(outcome.published_tokens, 6);
        assert_eq!(outcome.round_tokens, 5);
        assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12, 13, 14]);
    }

    #[test]
    fn a_wave_reads_the_bound_frame_not_frame_zero() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let layout = layout();
        let mut decoy_a = rec_a.clone();
        decoy_a.generation = 99;
        let mut decoy_b = rec_b.clone();
        decoy_b.generation = 99;
        let table = record_table(
            &layout,
            &[
                (1, 7, rec_a.clone()),
                (1, 2, rec_b.clone()),
                (0, 7, decoy_a),
                (0, 2, decoy_b),
            ],
        );
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(1, 7, rec_a.sampled),
            WaveLane::submitted(1, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![12]);
        assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![22]);
        assert_eq!(lanes[0].lane.text, vec![900, 12]);
        assert_eq!(lanes[1].lane.text, vec![800, 22]);
    }

    #[test]
    fn grammar_tokens_step_advances_without_completing() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        b.lane.grammar = true;
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(plan.named.graph.width, 1);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
        let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let steps = [GrammarStep::Tokens(vec![u32::MAX])];
        let mut wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        wave[1].grammar = Some(&steps);
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![10]);
        let out_b = outcomes[1].as_ref().unwrap();
        assert_eq!(out_b.publish.published, vec![20]);
        assert_eq!(out_b.publish.end, None);
        assert_eq!(lanes[1].lane.end, None);
        assert_eq!(lanes[1].lane.text, vec![800, 20]);
        assert_eq!(lanes[1].lane.pending, Some(20));
    }

    #[test]
    fn one_lane_length_end_does_not_shrink_or_terminate_a_sibling() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);

        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        let out_a = outcomes[0].as_ref().unwrap();
        let out_b = outcomes[1].as_ref().unwrap();
        assert_eq!(out_a.publish.end, Some(End::Length));
        assert_eq!(out_b.publish.end, None);
        assert_eq!(lanes[0].lane.end, Some(End::Length));
        assert_eq!(lanes[1].lane.end, None);
        assert_eq!(lanes[1].lane.text, vec![800, 22]);

        // A finished lane is skipped by the planner. B keeps its own budget and
        // can end `stop` without A's `length` affecting it.
        let after_first = lanes.clone();
        let next_plan = plan_for(&catalog, lanes.as_ref(), 3);
        assert_eq!(next_plan.lengths, vec![None, Some(3)]);
        assert_eq!(next_plan.submitted, vec![1]);
        let stop = dev_b.round(&next_plan.named.graph, &lanes[1].limits, &[EOS], 0, EOS);
        assert_eq!(stop.vector(), &[EOS as i64]);
        let stop_table = record_table(&layout, &[(0, 2, stop.clone())]);
        let stop_records = WaveRecords::new(layout, &stop_table);
        let stop_wave = [
            WaveLane::finished(),
            WaveLane::submitted(0, 2, stop.sampled),
        ];
        let stop_commit = commit_wave(&next_plan, &mut lanes, &stop_wave, &stop_records).unwrap();
        let stop_outcomes = stop_commit.outcomes();
        assert!(stop_outcomes[0].is_none());
        let out = stop_outcomes[1].as_ref().unwrap();
        assert_eq!(out.publish.published, Vec::<u32>::new());
        assert_eq!(out.publish.end, Some(End::Stop));
        assert_eq!(lanes[0].lane, after_first[0].lane);
        assert_eq!(lanes[1].lane.text, vec![800, 22]);
        assert_eq!(lanes[1].lane.end, Some(End::Stop));
    }

    #[test]
    fn a_bad_second_record_rolls_back_the_first_lane() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);

        let mut lanes = [a, b];
        let before = lanes.clone();

        // A well-formed row whose counters disagree with the lane: the whole
        // wave must roll back, not commit lane 0 and then report lane 1.
        let mut bad = rec_b.clone();
        bad.consumed += 1;
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, bad)]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 1,
                at: PhysicalSlot { frame: 0, slot: 2 },
                fault: RoundFault::ConsumedDelta {
                    delta: 2,
                    emitted: 1
                },
            }
        );
        assert_lanes_unchanged(&lanes, &before);
        assert_eq!(lanes[0].lane.text, vec![900]);
        assert!(!lanes[0].lane.text.contains(&12));

        // The structural gate refuses before the round probe: a padded id that
        // is not -1.
        let mut malformed = rec_b.clone();
        malformed.tokens[1] = 0;
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, malformed)]);
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert!(
            matches!(
                err,
                WaveRefusal::Record {
                    lane: 1,
                    at: PhysicalSlot { frame: 0, slot: 2 },
                    fault: ReadFault::Record(RecordFault::VectorNotPadded),
                }
            ),
            "unexpected refusal: {err:?}"
        );
        assert_lanes_unchanged(&lanes, &before);

        // A device-suppressed round is a refusal, never a partial publish.
        let mut device = rec_b.clone();
        device.status = 3;
        device.error = 6;
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, device)]);
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 1,
                at: PhysicalSlot { frame: 0, slot: 2 },
                fault: RoundFault::Device { code: 6 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        // A structurally valid status-0 row on a submitted live slot means the
        // device suppressed the round; it is not a zero-length commit.
        let mut inactive = rec_b.clone();
        inactive.status = 0;
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, inactive)]);
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 1,
                at: PhysicalSlot { frame: 0, slot: 2 },
                fault: RoundFault::Inactive,
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn stale_generation_and_sequence_refuse_the_whole_wave() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let layout = layout();
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let before = lanes.clone();

        let mut stale = rec_a.clone();
        stale.generation = 8;
        let table = record_table(&layout, &[(0, 7, stale), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 0,
                at: PhysicalSlot { frame: 0, slot: 7 },
                fault: RoundFault::Epoch { record: 8, lane: 7 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        let mut replay = rec_a.clone();
        replay.sequence = 5;
        let table = record_table(&layout, &[(0, 7, replay), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 0,
                at: PhysicalSlot { frame: 0, slot: 7 },
                fault: RoundFault::Sequence { record: 5, last: 5 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn duplicate_missing_and_out_of_table_slots_are_typed_refusals() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let mut lanes = [a, b];
        let before = lanes.clone();

        let duplicate = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 7, rec_b.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &duplicate, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 7 }),
                fault: SlotFault::Duplicate { other: 0 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        let missing = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::finished(),
        ];
        let err = commit_wave(&plan, &mut lanes, &missing, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: None,
                fault: SlotFault::Missing,
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        let outside = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 16, rec_b.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &outside, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 16 }),
                fault: SlotFault::OutsideTable,
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        let outside_frame = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(2, 2, rec_b.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &outside_frame, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: Some(PhysicalSlot { frame: 2, slot: 2 }),
                fault: SlotFault::OutsideTable,
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        // One launch writes one frame; mixing frames could commit a stale
        // row from the other buffer.
        let mixed = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(1, 2, rec_b.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &mixed, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: Some(PhysicalSlot { frame: 1, slot: 2 }),
                fault: SlotFault::MixedFrame { frame: 0, other: 0 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        let bad_pending = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, -2),
        ];
        let err = commit_wave(&plan, &mut lanes, &bad_pending, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                fault: SlotFault::InvalidPending,
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        // A word above u32::MAX or outside the vocabulary would be truncated
        // to a plausible terminal id by the core commit.
        for pending in [i64::from(u32::MAX) + 1, i64::from(VOCAB)] {
            let bad_pending = [
                WaveLane::submitted(0, 7, rec_a.sampled),
                WaveLane::submitted(0, 2, pending),
            ];
            let err = commit_wave(&plan, &mut lanes, &bad_pending, &records).unwrap_err();
            assert_eq!(
                err,
                WaveRefusal::Slot {
                    lane: 1,
                    at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                    fault: SlotFault::InvalidPending,
                }
            );
            assert_lanes_unchanged(&lanes, &before);
        }
    }

    #[test]
    fn narrow_and_short_completion_tables_are_record_refusals() {
        let catalog = catalog();
        let (a, _) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, _) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let wave = [WaveLane::submitted(0, 7, 0), WaveLane::submitted(0, 2, 0)];
        let mut lanes = [a, b];
        let before = lanes.clone();

        // A reference-packed `[lanes, 8]` table has no fields 8..24; reading
        // 24 words would cross into the next lane's header.
        let narrow = RecordLayout::from_shape(&[16, 8]).unwrap();
        let table = vec![0u8; narrow.table_bytes()];
        let records = WaveRecords::new(narrow, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Record {
                lane: 0,
                at: PhysicalSlot { frame: 0, slot: 7 },
                fault: ReadFault::NarrowRow {
                    words: 8,
                    need: ember_core::completion::MIN_RECORD_WORDS,
                },
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        // A short copy refuses rather than reading a zero record.
        let layout = layout();
        let offset = layout.row_offset(0, 7).unwrap();
        let table = vec![0u8; offset];
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Record {
                lane: 0,
                at: PhysicalSlot { frame: 0, slot: 7 },
                fault: ReadFault::ShortBuffer { have: 0, need: 192 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn stop_string_lane_is_width_one_inside_a_wide_graph() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        b.lane.stop_strings = vec![vec![20, 21]];
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(plan.named.graph.width, 3);
        assert_eq!(
            plan.lengths,
            vec![Some(3), Some(1)],
            "the core stop-string lane reserves exactly one input"
        );
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 2, 22);
        assert_eq!(rec_b.vector(), &[20, 21, 22]);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let before = lanes.clone();
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 1,
                at: PhysicalSlot { frame: 0, slot: 2 },
                fault: RoundFault::WidthOne { emitted: 3 },
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn pending_terminal_stops_the_lane_without_publishing_it() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let mut rec_b = dev_b.round(&graph, &b.limits, &[], 0, 22);
        rec_b.status = 2;
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b)]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, EOS as i64),
        ];
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        let out_a = outcomes[0].as_ref().unwrap();
        let out_b = outcomes[1].as_ref().unwrap();
        assert_eq!(out_a.publish.end, None);
        assert_eq!(out_b.publish.published, vec![22]);
        assert_eq!(out_b.publish.end, Some(End::Stop));
        assert_eq!(lanes[1].lane.pending, Some(EOS));
        assert_eq!(lanes[1].lane.end, Some(End::Stop));
        assert!(!lanes[1].lane.text.contains(&EOS));
        assert_eq!(lanes[1].lane.text, vec![800, 22]);
        assert_eq!(lanes[0].lane.text, vec![900, 12]);
    }

    #[test]
    fn finished_middle_lane_keeps_outcome_ordering() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (finished, _) = lane(8, 41, 850, 1, 512).unwrap();
        let (c, mut dev_c) = lane(9, 29, 700, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), finished.clone(), c.clone()], 3);
        assert_eq!(plan.lengths, vec![Some(3), None, Some(3)]);
        assert_eq!(plan.submitted, vec![0, 2]);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let rec_c = dev_c.round(&graph, &c.limits, &[30, 31], 0, 32);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 9, rec_c.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::finished(),
            WaveLane::submitted(0, 9, rec_c.sampled),
        ];
        let mut lanes = [a, finished, c];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![12]);
        assert!(outcomes[1].is_none());
        assert_eq!(outcomes[2].as_ref().unwrap().publish.published, vec![32]);
        assert_eq!(lanes[0].lane.text, vec![900, 12]);
        assert_eq!(lanes[1].lane.text, vec![850]);
        assert_eq!(lanes[2].lane.text, vec![700, 32]);
        assert_eq!(lanes[1].lane.end, Some(End::Length));
    }

    #[test]
    fn per_lane_budget_and_context_do_not_shrink_a_sibling() {
        let catalog = catalog();
        // Lane 0's prompt already fills its backed context; lane 1 has room.
        let (a, mut dev_a) = lane(7, 53, 900, 8, 54).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(
            plan.lengths,
            vec![Some(1), Some(3)],
            "the planner's per-lane ceilings must survive the wave"
        );
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 2, 22);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        let out_a = outcomes[0].as_ref().unwrap();
        let out_b = outcomes[1].as_ref().unwrap();
        assert_eq!(out_a.publish.published, vec![10]);
        assert_eq!(out_a.publish.end, Some(End::Length));
        assert_eq!(out_b.publish.published, vec![20, 21, 22]);
        assert_eq!(out_b.publish.end, None);
        assert_eq!(lanes[1].lane.text, vec![800, 20, 21, 22]);
        assert_eq!(lanes[0].lane.end, Some(End::Length));
        assert_eq!(lanes[1].lane.end, None);
    }

    #[test]
    fn over_reserved_plan_and_over_plan_record_are_refused() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 2, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(plan.lengths, vec![Some(1), Some(3)]);
        let graph = plan.named.graph;

        // Lane 0 has one token of budget left. A plan that reserves two inputs
        // would let a record offer a draft the host never staged; the adapter
        // refuses such an over-reserved plan before reading any row.
        let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let mut lanes = [a, b];
        let before = lanes.clone();

        let mut over_plan = plan.clone();
        over_plan.lengths[0] = Some(2);
        over_plan.total_rows = 5;
        let err = commit_wave(&over_plan, &mut lanes, &wave, &records).unwrap_err();
        assert!(
            matches!(err, WaveRefusal::Plan { lane: Some(0), .. }),
            "unexpected refusal: {err:?}"
        );
        assert_lanes_unchanged(&lanes, &before);

        // A record past the planner's reserved length is refused by the round
        // transaction for the whole wave, even though lane 1 is valid.
        let mut over = rec_a.clone();
        over.emitted = 2;
        over.offered = 1;
        over.accepted = 1;
        over.consumed = 55;
        over.generated = 3;
        over.status = 2;
        over.draft_cursor = 54;
        over.width = 3;
        over.tokens = [-1i64; 8];
        over.tokens[0] = 10;
        over.tokens[1] = 12;
        over.sampled = 12;
        let table = record_table(&layout, &[(0, 7, over.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, over.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 0,
                at: PhysicalSlot { frame: 0, slot: 7 },
                fault: RoundFault::BeyondPlan {
                    emitted: 2,
                    offered: 1,
                    planned: 1
                },
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn width_one_sibling_uses_the_planner_graph_and_refuses_a_wide_record() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        b.host_stop = true;
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(plan.named.name, "speculative2x1");
        assert_eq!(plan.named.graph.width, 1);
        assert_eq!(plan.lengths, vec![Some(1), Some(1)]);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
        let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
        let layout = layout();
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];

        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let mut fresh = [a.clone(), b.clone()];
        let fresh_before = fresh.clone();

        // A hand-built plan that planned a host-stop lane wide is refused
        // before any lane moves. The planner would never produce it.
        let mut wide_plan = plan.clone();
        wide_plan.lengths[1] = Some(3);
        wide_plan.total_rows = 4;
        let err = commit_wave(&wide_plan, &mut fresh, &wave, &records).unwrap_err();
        assert!(
            matches!(err, WaveRefusal::Plan { lane: Some(1), .. }),
            "unexpected refusal: {err:?}"
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        // A width-one-only lane may not be run through a wider captured graph,
        // even when the reserved length happens to be one.
        let mut wrong_graph = plan.clone();
        wrong_graph.named.graph = SpecGraph::from_name("speculative2x3").unwrap();
        wrong_graph.total_rows = 2;
        let err = commit_wave(&wrong_graph, &mut fresh, &wave, &records).unwrap_err();
        assert!(
            matches!(err, WaveRefusal::Plan { lane: Some(1), .. }),
            "unexpected refusal: {err:?}"
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        // Even if the table claims width two, the selected width-one graph
        // refuses the record structurally and the sibling stays untouched.
        let mut wide = rec_b.clone();
        wide.width = 2;
        wide.emitted = 2;
        wide.accepted = 1;
        wide.offered = 1;
        wide.tokens[0] = 20;
        wide.tokens[1] = 21;
        wide.sampled = 21;
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, wide)]);
        let records = WaveRecords::new(layout, &table);
        let err = commit_wave(&plan, &mut fresh, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Round {
                lane: 1,
                at: PhysicalSlot { frame: 0, slot: 2 },
                fault: RoundFault::Width {
                    record: 2,
                    graph: 1
                },
            }
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![10]);
        assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![20]);
        assert_eq!(lanes[0].lane.text, vec![900, 10]);
        assert_eq!(lanes[1].lane.text, vec![800, 20]);
    }

    #[test]
    fn finished_lane_is_not_submitted_and_publishes_nothing() {
        let catalog = catalog();
        // max_tokens = 1 admits ended; it has no round and publishes only the
        // admission token.
        let (finished, _) = lane(7, 53, 900, 1, 512).unwrap();
        assert_eq!(finished.lane.end, Some(End::Length));
        let (live, mut dev_live) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[finished.clone(), live.clone()], 3);
        assert_eq!(plan.lengths, vec![None, Some(3)]);
        assert_eq!(plan.submitted, vec![1]);
        let rec_live = dev_live.round(&plan.named.graph, &live.limits, &[20, 21], 0, 22);
        let layout = layout();
        // A valid-looking row sits in the finished lane's old physical slot;
        // it is not bound and must not be read or published.
        let mut stale = rec_live.clone();
        stale.generation = 7;
        stale.consumed = 53;
        stale.generated = 1;
        stale.emitted = 1;
        stale.sampled = 900;
        stale.tokens = [-1i64; 8];
        stale.tokens[0] = 900;
        stale.draft_cursor = 52;
        stale.width = 1;
        stale.status = 1;
        let table = record_table(&layout, &[(0, 0, stale), (0, 2, rec_live.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::finished(),
            WaveLane::submitted(0, 2, rec_live.sampled),
        ];
        let mut lanes = [finished, live];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert!(outcomes[0].is_none());
        assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![22]);
        assert_eq!(lanes[0].lane.text, vec![900]);
        assert_eq!(lanes[0].lane.end, Some(End::Length));
        assert_eq!(lanes[1].lane.text, vec![800, 22]);

        // A record binding for that finished lane is a typed refusal, not a
        // silent read or a second publication.
        let before = lanes.clone();
        let bound_finished = [
            WaveLane::submitted(0, 0, 900),
            WaveLane::submitted(0, 2, rec_live.sampled),
        ];
        let err = commit_wave(&plan, &mut lanes, &bound_finished, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 0,
                at: Some(PhysicalSlot { frame: 0, slot: 0 }),
                fault: SlotFault::Unsubmitted,
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        // Dropping the only live lane from `submitted` leaves no lane in the
        // round: that is a plan refusal, never a silent skip.
        let mut skipped = plan.clone();
        skipped.lengths[1] = None;
        skipped.submitted.clear();
        skipped.total_rows = 0;
        let err = commit_wave(&skipped, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Plan {
                lane: None,
                detail: "a speculative wave needs at least one submitted lane".to_string(),
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn grammar_lane_uses_staged_steps_and_a_bad_plan_rolls_back_the_wave() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        // Budget two: the admitted token leaves one, so the round spends the
        // budget and `commit_round` says Length; a staged Complete upgrades it
        // to Grammar.
        let (mut b, mut dev_b) = lane(8, 17, 800, 2, 512).unwrap();
        b.lane.grammar = true;
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        assert_eq!(plan.named.graph.width, 1);
        assert_eq!(plan.lengths, vec![Some(1), Some(1)]);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
        let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);

        let steps = [GrammarStep::Complete];
        let mut fresh = [a.clone(), b.clone()];
        let fresh_before = fresh.clone();

        // The grammar step sequence is validated against the probed published
        // prefix before any lane is swapped: an all-zero mask refuses the whole
        // wave even though lane 0's record alone would have committed.
        let all_zero = [GrammarStep::Tokens(vec![0])];
        let mut bad = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        bad[1].grammar = Some(&all_zero);
        let err = commit_wave(&plan, &mut fresh, &bad, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Grammar {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                detail: "step 0 is an all-zero mask instead of Complete".to_string(),
            }
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        // The step count must equal the published prefix, not just be nonzero.
        let too_many = [
            GrammarStep::Tokens(vec![u32::MAX]),
            GrammarStep::Tokens(vec![u32::MAX]),
        ];
        let mut count_bad = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        count_bad[1].grammar = Some(&too_many);
        let err = commit_wave(&plan, &mut fresh, &count_bad, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Grammar {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                detail: "2 staged grammar step(s) for 1 published token(s)".to_string(),
            }
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        let mut missing = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        missing[1].grammar = None;
        let err = commit_wave(&plan, &mut fresh, &missing, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Grammar {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                detail: "a grammar lane requires staged grammar steps".to_string(),
            }
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        let mut unexpected = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        unexpected[0].grammar = Some(&steps);
        let err = commit_wave(&plan, &mut fresh, &unexpected, &records).unwrap_err();
        assert!(
            matches!(err, WaveRefusal::Grammar { lane: 0, .. }),
            "unexpected refusal: {err:?}"
        );
        assert_lanes_unchanged(&fresh, &fresh_before);

        let mut wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        wave[1].grammar = Some(&steps);
        let mut lanes = [a, b];
        let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![20]);
        assert_eq!(
            outcomes[1].as_ref().unwrap().publish.end,
            Some(End::Grammar)
        );
        assert_eq!(lanes[1].lane.end, Some(End::Grammar));
        assert_eq!(lanes[1].lane.text, vec![800, 20]);
        assert_eq!(lanes[0].lane.text, vec![900, 10]);
    }

    #[test]
    fn clean_retry_publishes_each_target_bonus_exactly_once() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let layout = layout();
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let before = lanes.clone();

        let mut bad = rec_b.clone();
        bad.consumed += 1;
        let bad_table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, bad)]);
        let bad_records = WaveRecords::new(layout, &bad_table);
        let err = commit_wave(&plan, &mut lanes, &wave, &bad_records).unwrap_err();
        assert!(matches!(
            err,
            WaveRefusal::Round {
                lane: 1,
                fault: RoundFault::ConsumedDelta { .. },
                ..
            }
        ));
        assert_lanes_unchanged(&lanes, &before);
        assert_eq!(lanes[0].lane.text, vec![900]);
        assert_eq!(lanes[1].lane.text, vec![800]);

        let good_table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let good_records = WaveRecords::new(layout, &good_table);
        let commit = commit_wave(&plan, &mut lanes, &wave, &good_records).unwrap();
        let outcomes = commit.outcomes();
        assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![12]);
        assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![22]);
        assert_eq!(lanes[0].lane.text, vec![900, 12]);
        assert_eq!(lanes[1].lane.text, vec![800, 22]);
        assert_eq!(lanes[0].lane.text.iter().filter(|t| **t == 12).count(), 1);
        assert_eq!(lanes[1].lane.text.iter().filter(|t| **t == 22).count(), 1);
        assert!(!lanes[0].lane.text.contains(&10));
        assert!(!lanes[0].lane.text.contains(&11));
        assert!(!lanes[1].lane.text.contains(&20));
        assert!(!lanes[1].lane.text.contains(&21));

        // Replaying the same wave must refuse (stale sequence) and publish
        // nothing a second time.
        let after = lanes.clone();
        let err = commit_wave(&plan, &mut lanes, &wave, &good_records).unwrap_err();
        assert!(matches!(
            err,
            WaveRefusal::Round {
                lane: 0,
                fault: RoundFault::Sequence { .. },
                ..
            }
        ));
        assert_lanes_unchanged(&lanes, &after);
    }

    #[test]
    fn plan_shape_and_reserved_rows_are_validated_before_any_lane_moves() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let before = lanes.clone();

        let mut short = plan.clone();
        short.lengths.pop();
        let err = commit_wave(&short, &mut lanes, &wave, &records).unwrap_err();
        assert!(matches!(err, WaveRefusal::Plan { lane: None, .. }));
        assert_lanes_unchanged(&lanes, &before);

        let mut wrong_total = plan.clone();
        wrong_total.total_rows += 1;
        let err = commit_wave(&wrong_total, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Plan {
                lane: None,
                detail: "the plan reserves 7 row(s) but its lengths sum to 6".to_string(),
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        let mut reordered = plan.clone();
        reordered.submitted.reverse();
        let err = commit_wave(&reordered, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Plan {
                lane: None,
                detail: "the submitted lane list is not the planned lanes in admission order"
                    .to_string(),
            }
        );
        assert_lanes_unchanged(&lanes, &before);

        // A live lane outside the cohort mask is legal: its length is `None`,
        // it is absent from `submitted`, and its binding is `finished`. The
        // reference submits only the round's mask (`scheduler/rounds.rs:296-436`).
        let mut masked = plan.clone();
        masked.lengths[1] = None;
        masked.submitted = vec![0];
        masked.total_rows = masked.lengths.iter().flatten().copied().sum();
        let mut dangling = masked.clone();
        dangling.submitted = vec![0, 1];
        let err = commit_wave(&dangling, &mut lanes, &wave, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Plan {
                lane: None,
                detail: "the submitted lane list is not the planned lanes in admission order"
                    .to_string(),
            }
        );
        assert_lanes_unchanged(&lanes, &before);
        let mut too_long = plan.clone();
        too_long.lengths[0] = Some(4);
        too_long.total_rows = 7;
        let err = commit_wave(&too_long, &mut lanes, &wave, &records).unwrap_err();
        assert!(
            matches!(err, WaveRefusal::Plan { lane: Some(0), .. }),
            "unexpected refusal: {err:?}"
        );
        assert_lanes_unchanged(&lanes, &before);

        let mut empty_plan = plan.clone();
        empty_plan.lengths.clear();
        empty_plan.submitted.clear();
        empty_plan.total_rows = 0;
        let mut no_lanes: [ServingLane; 0] = [];
        let err = commit_wave(&empty_plan, &mut no_lanes, &[], &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Plan {
                lane: None,
                detail: "a speculative wave needs at least one lane".to_string(),
            }
        );

        // The legal mask commits only its submitted lane; the masked-out lane
        // keeps its state and binding.
        let masked_wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::finished(),
        ];
        let commit = commit_wave(&masked, &mut lanes, &masked_wave, &records).unwrap();
        assert!(commit.outcomes()[1].is_none());
        assert_ne!(
            lanes[0].lane.text, before[0].lane.text,
            "the submitted lane committed its record"
        );
        assert_eq!(
            lanes[1].lane.text, before[1].lane.text,
            "the masked-out lane is untouched"
        );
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

    #[test]
    fn one_refused_record_does_not_roll_back_a_committed_sibling() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 6, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 6, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
        let graph = plan.named.graph;
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);

        let layout = layout();
        let mut bad = rec_b.clone();
        bad.consumed += 1;
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, bad)]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
        ];
        let mut lanes = [a, b];
        let untouched = lanes[1].clone();
        let outcomes = commit_lanes(&plan, &mut lanes, &wave, &records).unwrap();
        assert!(
            matches!(outcomes[0], LaneCommit::Committed(_)),
            "the valid sibling must commit: {outcomes:?}"
        );
        assert!(
            matches!(
                outcomes[1],
                LaneCommit::Refused(WaveRefusal::Round {
                    lane: 1,
                    fault: RoundFault::ConsumedDelta { .. },
                    ..
                })
            ),
            "the bad record must be refused: {outcomes:?}"
        );
        assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
        assert_eq!(
            lanes[1].lane, untouched.lane,
            "a refused lane does not move"
        );
        assert_eq!(lanes[1].lane.text, vec![800]);
        assert!(!lanes[0].lane.text.contains(&20));
        assert!(!lanes[0].lane.text.contains(&21));
        assert!(!lanes[1].lane.text.contains(&10));
        assert!(!lanes[1].lane.text.contains(&11));

        // A refused lane is ended by serving, not retried against device state
        // that already advanced. The next wave replans only the sibling and
        // leaves the failed lane's text untouched.
        lanes[1].lane.end = Some(End::Length);
        let retry = plan_for(&catalog, &lanes, 3);
        assert_eq!(retry.submitted, vec![0]);
        assert_eq!(retry.lengths, vec![Some(2), None]);
        let rec_a2 = dev_a.round(&retry.named.graph, &lanes[0].limits, &[13], 1, 14);
        let table = record_table(&layout, &[(0, 7, rec_a2.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a2.sampled),
            WaveLane::finished(),
        ];
        let outcomes = commit_lanes(&retry, &mut lanes, &wave, &records).unwrap();
        assert!(
            matches!(outcomes[0], LaneCommit::Committed(_)),
            "{outcomes:?}"
        );
        assert_eq!(outcomes[1], LaneCommit::Idle);
        assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12, 13, 14]);
        assert_eq!(lanes[1].lane.text, vec![800]);
    }

    #[test]
    fn one_launch_holds_three_accepted_lengths_without_cross_publication() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
        let (c, mut dev_c) = lane(9, 31, 700, 8, 512).unwrap();
        let plan = plan_for(&catalog, &[a.clone(), b.clone(), c.clone()], 4);
        let graph = plan.named.graph;
        // accepted 2 of 2 drafts -> emitted 3; accepted 0 -> emitted 1;
        // accepted 1 of 2 -> emitted 2. One launch, three acceptance lengths.
        let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
        let rec_c = dev_c.round(&graph, &c.limits, &[30, 31], 1, 32);
        assert_eq!(rec_a.emitted, 3);
        assert_eq!(rec_b.emitted, 1);
        assert_eq!(rec_c.emitted, 2);

        let layout = layout();
        let table = record_table(
            &layout,
            &[
                (0, 7, rec_a.clone()),
                (0, 2, rec_b.clone()),
                (0, 5, rec_c.clone()),
            ],
        );
        let records = WaveRecords::new(layout, &table);
        let wave = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, rec_b.sampled),
            WaveLane::submitted(0, 5, rec_c.sampled),
        ];
        let mut lanes = [a, b, c];
        let before = lanes.clone();
        let outcomes = commit_lanes(&plan, &mut lanes, &wave, &records).unwrap();

        let published = |index: usize| {
            let LaneCommit::Committed(outcome) = &outcomes[index] else {
                panic!("lane {index} did not commit: {outcomes:?}");
            };
            outcome
        };
        assert_eq!(published(0).publish.published, vec![10, 11, 12]);
        assert_eq!(published(0).publish.offered, 2);
        assert_eq!(published(0).publish.accepted, 2);
        assert_eq!(published(1).publish.published, vec![22]);
        assert_eq!(published(1).publish.offered, 2);
        assert_eq!(published(1).publish.accepted, 0);
        assert_eq!(published(2).publish.published, vec![30, 32]);
        assert_eq!(published(2).publish.offered, 2);
        assert_eq!(published(2).publish.accepted, 1);

        assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
        assert_eq!(lanes[1].lane.text, vec![800, 22]);
        assert_eq!(lanes[2].lane.text, vec![700, 30, 32]);
        for (lane, before) in lanes.iter().zip(&before) {
            assert_eq!(
                lane.lane.snapshot_point(),
                lane.lane.consumed,
                "the snapshot cursor is the committed prefix"
            );
            assert_ne!(lane.lane, before.lane);
        }
        // Rejected drafts stay in the device record and never become text.
        for rejected in [20, 21, 31] {
            assert!(!lanes[0].lane.text.contains(&rejected));
            assert!(!lanes[1].lane.text.contains(&rejected));
            assert!(!lanes[2].lane.text.contains(&rejected));
        }
        assert!(!lanes[0].lane.text.contains(&22));
        assert!(!lanes[1].lane.text.contains(&12));
        assert!(!lanes[2].lane.text.contains(&12));
    }

    #[test]
    fn run_wave_plans_launches_once_and_commits_each_lane() {
        let catalog = catalog();
        let (a, mut dev_a) = lane(7, 53, 900, 6, 512).unwrap();
        let (b, mut dev_b) = lane(8, 17, 800, 6, 512).unwrap();
        let mut lanes = [a, b];
        let expected = plan_for(&catalog, &lanes, catalog.max_width());
        let rec_a = dev_a.round(&expected.named.graph, &lanes[0].limits, &[10], 1, 12);
        let rec_b = dev_b.round(&expected.named.graph, &lanes[1].limits, &[20], 1, 22);
        let layout = layout();
        let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
        let mut launches = 0usize;
        let policy = fixed_policy(&catalog);
        let (outcomes, _timings) =
            run_wave(&catalog, &mut lanes, &[7, 2], &policy, |plan, staged| {
                launches += 1;
                assert_eq!(staged.len(), 2, "one launch carries both lanes");
                assert_eq!(plan.named.name, expected.named.name);
                assert_eq!(plan.lengths, expected.lengths);
                Ok((layout, 0, table.clone(), vec![rec_a.sampled, rec_b.sampled]))
            })
            .unwrap();
        assert_eq!(launches, 1, "one speculative launch for the wave");
        assert!(matches!(outcomes[0], LaneCommit::Committed(_)));
        assert!(matches!(outcomes[1], LaneCommit::Committed(_)));
        assert_eq!(lanes[0].lane.text, vec![900, 10, 12]);
        assert_eq!(lanes[1].lane.text, vec![800, 20, 22]);

        // A launch failure is wave-level: no lane moves and the caller can
        // still answer every client through its abandon path.
        let before = lanes.clone();
        let error = run_wave(&catalog, &mut lanes, &[7, 2], &policy, |_plan, _staged| {
            Err(anyhow::anyhow!("device launch failed"))
        })
        .unwrap_err();
        assert!(error.to_string().contains("device launch failed"));
        assert_lanes_unchanged(&lanes, &before);
    }

    #[test]
    fn a_reused_physical_lane_rejects_the_previous_requests_record() {
        let catalog = catalog();
        // The old request ends `length`; its sidecar is replaced, not edited.
        let (old, mut old_dev) = lane(7, 53, 900, 3, 512).unwrap();
        let plan = plan_for(&catalog, std::slice::from_ref(&old), 2);
        let rec = old_dev.round(&plan.named.graph, &old.limits, &[10], 1, 11);
        let layout = layout();
        let table = record_table(&layout, &[(0, 0, rec.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [WaveLane::submitted(0, 0, rec.sampled)];
        let outcomes = commit_lanes(&plan, &mut [old.clone()], &wave, &records).unwrap();
        assert!(matches!(outcomes[0], LaneCommit::Committed(_)));

        // A new request reuses the physical slot with a new generation and its
        // own admission record. No previous draft/text may survive.
        let admission = admission(8, 10, 55);
        let fresh = ServingLane::from_admission_record(
            &admission,
            8,
            10,
            55,
            5,
            512,
            vec![EOS],
            ember_core::mtp::EosPolicy::default(),
            VOCAB,
            false,
            false,
        )
        .unwrap();
        assert_eq!(fresh.lane.text, vec![55]);
        assert_eq!(fresh.lane.pending, Some(55));
        let plan = plan_for(&catalog, std::slice::from_ref(&fresh), 2);
        // The old generation's row is not a valid transition for the new lane.
        let stale_table = record_table(&layout, &[(0, 0, rec.clone())]);
        let stale_records = WaveRecords::new(layout, &stale_table);
        let stale_wave = [WaveLane::submitted(0, 0, rec.sampled)];
        let before = fresh.clone();
        let outcomes =
            commit_lanes(&plan, &mut [fresh.clone()], &stale_wave, &stale_records).unwrap();
        assert!(matches!(
            outcomes[0],
            LaneCommit::Refused(WaveRefusal::Round {
                fault: RoundFault::Epoch { .. },
                ..
            })
        ));
        assert_eq!(fresh.lane, before.lane);

        // A valid new record publishes only the new request's token.
        let mut device = DeviceLane::new(8, 5, 10, 55, &fresh.limits);
        let rec = device.round(&plan.named.graph, &fresh.limits, &[66], 0, 67);
        let table = record_table(&layout, &[(0, 0, rec.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [WaveLane::submitted(0, 0, rec.sampled)];
        let mut reused = [fresh.clone()];
        let outcomes = commit_lanes(&plan, &mut reused, &wave, &records).unwrap();
        assert!(
            matches!(outcomes[0], LaneCommit::Committed(_)),
            "{outcomes:?}"
        );
        assert_eq!(reused[0].lane.text, vec![55, 67]);
        assert!(!reused[0].lane.text.contains(&900));
        assert!(!reused[0].lane.text.contains(&10));
        assert!(!reused[0].lane.text.contains(&11));
    }
}

#[cfg(test)]
mod identity_tests;
