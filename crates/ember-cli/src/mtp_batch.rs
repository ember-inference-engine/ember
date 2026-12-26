//! Transactional speculative wave commit (MTP-B1/B2, `docs/55` §4, `docs/69` §3).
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
//!   position is not (`docs/39`, `docs/72`). The launch maps submission
//!   positions through `row_slot_ids`, whose value is that physical slot
//!   (`helios/src/model/packing.rs:542`). The caller supplies one [`WaveLane`]
//!   per lane, in lane order, and the adapter reads the row at that binding; a
//!   duplicate, missing, out-of-table or unsubmitted-lane binding is a typed
//!   refusal, never a fallback to row 0.
//! - **Validate first, publish once per lane.** Plan and binding checks precede
//!   each per-lane transaction. Only the atomic `commit_wave` stages the
//!   entire wave. A stale, malformed, wrong-generation/sequence,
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

    /// Read the bound row into a caller-reused `Record`, avoiding per-lane
    /// `Vec<i64>` allocations across the wave.
    fn read_into(&self, at: PhysicalSlot, out: &mut Record) -> Result<(), ReadFault> {
        completion::read_record_into(self.bytes, &self.layout, at.frame, at.slot, out)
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
/// the serving scheduler must let a sibling finish. `ServingLane` commits
/// transactionally (in place without a grammar, on a candidate with one), so:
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
    if wave.len() != lanes.len() {
        return Err(plan_refusal(
            None,
            format!("{} binding(s) for {} lane(s)", wave.len(), lanes.len()),
        ));
    }
    Ok(commit_validated(plan, lanes, records, |index, _| {
        wave[index]
    }))
}

/// Thread-local generation-stamped O(1) duplicate-slot tracker for wide waves
/// (`slot < 512`), eliminating both per-wave `256 B` stack zeroing (`C2..C128`)
/// and per-wave `Box<WideSeenSlots>` heap allocations (`C129..C512`).
const SEEN_SLOTS_SMALL: usize = 8;
const SEEN_SLOTS_WIDE: usize = 512;

struct WideSeenScratch {
    gen: u32,
    slot_gen: [u32; SEEN_SLOTS_WIDE],
    slot_lane: [u16; SEEN_SLOTS_WIDE],
    overflow: Vec<(PhysicalSlot, usize)>,
}

impl WideSeenScratch {
    const EMPTY: Self = Self {
        gen: 0,
        slot_gen: [0; SEEN_SLOTS_WIDE],
        slot_lane: [0; SEEN_SLOTS_WIDE],
        overflow: Vec::new(),
    };

    #[inline]
    fn begin_wave(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.slot_gen.fill(0);
            self.gen = 1;
        }
        self.overflow.clear();
    }

    #[inline]
    fn find(&self, wave_frame: Option<(usize, usize)>, at: PhysicalSlot) -> Option<usize> {
        let (frame, _) = wave_frame?;
        if frame != at.frame {
            return None;
        }
        if at.slot < SEEN_SLOTS_WIDE {
            if self.slot_gen[at.slot] == self.gen {
                return Some(usize::from(self.slot_lane[at.slot]));
            }
            return None;
        }
        if self.overflow.is_empty() {
            return None;
        }
        self.overflow
            .iter()
            .find(|(slot, _)| *slot == at)
            .map(|(_, other)| *other)
    }

    #[inline]
    fn insert(&mut self, at: PhysicalSlot, lane_index: usize) {
        if at.slot < SEEN_SLOTS_WIDE {
            if let Ok(lane_u16) = u16::try_from(lane_index) {
                self.slot_gen[at.slot] = self.gen;
                self.slot_lane[at.slot] = lane_u16;
                return;
            }
        }
        self.overflow.push((at, lane_index));
    }
}

thread_local! {
    static WIDE_SEEN_SCRATCH: std::cell::RefCell<WideSeenScratch> =
        const { std::cell::RefCell::new(WideSeenScratch::EMPTY) };
    static COMMIT_RECORD_SCRATCH: std::cell::RefCell<Record> =
        std::cell::RefCell::new(Record::with_token_capacity(0));
}

/// Zero-allocation duplicate-slot tracker for one speculative wave:
/// - `Single` (`lane_count <= 1`): no-op.
/// - `Small` (`lane_count <= 8`): inline 8-entry scan with zero stack-bitset
///   zeroing and zero TLS access.
/// - `Wide` (`lane_count > 8`): O(1) generation-stamped lookup over slots
///   `0..512` (backed by TLS [`WIDE_SEEN_SCRATCH`], zero heap allocation).
enum SeenSlots<'a> {
    Single,
    Small {
        len: usize,
        entries: [(usize, u16); SEEN_SLOTS_SMALL],
    },
    Wide(&'a mut WideSeenScratch),
}

impl SeenSlots<'_> {
    #[inline]
    fn find(&self, wave_frame: Option<(usize, usize)>, at: PhysicalSlot) -> Option<usize> {
        match self {
            Self::Single => None,
            Self::Small { len, entries } => {
                let (frame, _) = wave_frame?;
                if frame != at.frame {
                    return None;
                }
                for &(slot, lane) in &entries[..*len] {
                    if slot == at.slot {
                        return Some(usize::from(lane));
                    }
                }
                None
            }
            Self::Wide(wide) => wide.find(wave_frame, at),
        }
    }

    #[inline]
    fn insert(&mut self, at: PhysicalSlot, lane_index: usize) {
        match self {
            Self::Single => {}
            Self::Small { len, entries } => {
                debug_assert!(*len < SEEN_SLOTS_SMALL);
                entries[*len] = (at.slot, lane_index as u16);
                *len += 1;
            }
            Self::Wide(wide) => wide.insert(at, lane_index),
        }
    }
}

fn with_seen_slots<R>(lane_count: usize, f: impl FnOnce(&mut SeenSlots<'_>) -> R) -> R {
    if lane_count <= 1 {
        let mut seen = SeenSlots::Single;
        f(&mut seen)
    } else if lane_count <= SEEN_SLOTS_SMALL {
        let mut seen = SeenSlots::Small {
            len: 0,
            entries: [(0, 0); SEEN_SLOTS_SMALL],
        };
        f(&mut seen)
    } else {
        WIDE_SEEN_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                guard.begin_wave();
                let mut seen = SeenSlots::Wide(&mut guard);
                f(&mut seen)
            } else {
                let mut fallback = Box::new(WideSeenScratch::EMPTY);
                fallback.begin_wave();
                let mut seen = SeenSlots::Wide(&mut fallback);
                f(&mut seen)
            }
        })
    }
}

fn with_commit_record<R>(token_cap: usize, f: impl FnOnce(&mut Record) -> R) -> R {
    COMMIT_RECORD_SCRATCH.with(|cell| {
        if let Ok(mut record) = cell.try_borrow_mut() {
            f(&mut record)
        } else {
            let mut fallback = Record::with_token_capacity(token_cap);
            f(&mut fallback)
        }
    })
}

fn commit_validated<'a>(
    plan: &RoundPlan,
    lanes: &mut [ServingLane],
    records: &WaveRecords<'_>,
    binding_for: impl Fn(usize, bool) -> WaveLane<'a>,
) -> Vec<LaneCommit> {
    let mut outcomes: Vec<LaneCommit> = Vec::with_capacity(lanes.len());
    let token_cap = records.layout.token_capacity().unwrap_or(0);
    with_seen_slots(lanes.len(), |seen| {
        with_commit_record(token_cap, |record| {
            let mut wave_frame: Option<(usize, usize)> = None;
            for (lane_index, (lane, &planned)) in lanes.iter_mut().zip(&plan.lengths).enumerate() {
                let binding = binding_for(lane_index, planned.is_some());
                let Some(planned) = planned else {
                    if binding.slot.is_some() {
                        outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                            lane: lane_index,
                            at: binding.slot,
                            fault: SlotFault::Unsubmitted,
                        }));
                    } else if binding.grammar.is_some() {
                        outcomes.push(LaneCommit::Refused(WaveRefusal::Grammar {
                            lane: lane_index,
                            at: None,
                            detail: "grammar steps were supplied for an unconstrained lane"
                                .to_string(),
                        }));
                    } else {
                        outcomes.push(LaneCommit::Idle);
                    }
                    continue;
                };
                let Some(at) = binding.slot else {
                    outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                        lane: lane_index,
                        at: None,
                        fault: SlotFault::Missing,
                    }));
                    continue;
                };
                if at.frame >= records.layout.frames() || at.slot >= records.layout.lanes() {
                    outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                        lane: lane_index,
                        at: Some(at),
                        fault: SlotFault::OutsideTable,
                    }));
                    continue;
                }
                if let Some(other) = seen.find(wave_frame, at) {
                    outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                        lane: lane_index,
                        at: Some(at),
                        fault: SlotFault::Duplicate { other },
                    }));
                    continue;
                }
                match wave_frame {
                    None => wave_frame = Some((at.frame, lane_index)),
                    Some((frame, other)) if frame != at.frame => {
                        outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                            lane: lane_index,
                            at: Some(at),
                            fault: SlotFault::MixedFrame { frame, other },
                        }));
                        continue;
                    }
                    Some(_) => {}
                }
                let invalid_pending = binding.pending < -1
                    || binding.pending > i64::from(u32::MAX)
                    || u32::try_from(binding.pending).is_ok_and(|token| token >= lane.limits.vocab);
                if invalid_pending {
                    outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                        lane: lane_index,
                        at: Some(at),
                        fault: SlotFault::InvalidPending,
                    }));
                    continue;
                }
                if lane.lane.grammar && binding.grammar.is_none() {
                    outcomes.push(LaneCommit::Refused(WaveRefusal::Grammar {
                        lane: lane_index,
                        at: Some(at),
                        detail: "a grammar lane requires staged grammar steps".to_string(),
                    }));
                    continue;
                }
                if !lane.lane.grammar && binding.grammar.is_some() {
                    outcomes.push(LaneCommit::Refused(WaveRefusal::Grammar {
                        lane: lane_index,
                        at: Some(at),
                        detail: "grammar steps were supplied for an unconstrained lane".to_string(),
                    }));
                    continue;
                }
                seen.insert(at, lane_index);

                match records.read_into(at, record) {
                    Ok(()) => {}
                    Err(ReadFault::NoRow { .. }) => {
                        outcomes.push(LaneCommit::Refused(WaveRefusal::Slot {
                            lane: lane_index,
                            at: Some(at),
                            fault: SlotFault::OutsideTable,
                        }));
                        continue;
                    }
                    Err(fault) => {
                        outcomes.push(LaneCommit::Refused(WaveRefusal::Record {
                            lane: lane_index,
                            at,
                            fault,
                        }));
                        continue;
                    }
                }
                let outcome = match binding.grammar {
                    Some(steps) => {
                        // Single-pass commit with O(1) rollback when `stop_strings` is
                        // empty: avoids both the `O(T)` `Lane::text` probe clone and
                        // running `mtp::commit_round` twice.
                        let completes_grammar = matches!(steps.last(), Some(GrammarStep::Complete));
                        match lane.commit_validated_grammar_steps(
                            &plan.named.graph,
                            planned,
                            record,
                            binding.pending,
                            completes_grammar,
                            |published| validate_grammar_steps(lane_index, at, steps, published),
                            |fault| WaveRefusal::Round {
                                lane: lane_index,
                                at,
                                fault,
                            },
                        ) {
                            Ok(outcome) => LaneCommit::Committed(outcome),
                            Err(refusal) => LaneCommit::Refused(refusal),
                        }
                    }
                    None => match lane.commit_plain_typed(
                        &plan.named.graph,
                        planned,
                        record,
                        binding.pending,
                    ) {
                        Ok(outcome) => LaneCommit::Committed(outcome),
                        Err(fault) => LaneCommit::Refused(WaveRefusal::Round {
                            lane: lane_index,
                            at,
                            fault,
                        }),
                    },
                };
                outcomes.push(outcome);
            }
        });
    });

    outcomes
}

/// Both launch adapters validate slot and pending cardinality before commit.
/// Bind the physical row and pending word only as that lane is consumed.
fn commit_readback(
    plan: &RoundPlan,
    lanes: &mut [ServingLane],
    records: &WaveRecords<'_>,
    frame: usize,
    slots: &[usize],
    pending: &[i64],
) -> Vec<LaneCommit> {
    commit_validated(plan, lanes, records, |index, submitted| {
        if submitted {
            WaveLane::submitted(frame, slots[index], pending[index])
        } else {
            WaveLane::finished()
        }
    })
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
#[allow(dead_code)] // compatibility/test entry point; serving uses run_wave_with_costs_reuse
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

/// [`run_wave_with_costs`] reusing caller-owned completion-table and pending
/// readback buffers across rounds without per-round heap allocations.
#[allow(dead_code)] // compatibility/test entry point; serving plans on borrowed catalog
pub(crate) fn run_wave_with_costs_reuse<F>(
    catalog: &SpeculativeCatalog,
    lanes: &mut [ServingLane],
    slots: &[usize],
    policy: &VerificationPolicy,
    costs: &crate::mtp_serve::RoundCosts,
    table: &mut Vec<u8>,
    pending: &mut Vec<i64>,
    launch: F,
) -> anyhow::Result<(Vec<LaneCommit>, WaveTimings)>
where
    F: FnOnce(
        &RoundPlan,
        &[ServingLane],
        &mut Vec<u8>,
        &mut Vec<i64>,
    ) -> anyhow::Result<(RecordLayout, usize)>,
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
    let (commits, mut timings) =
        run_wave_with_plan_reuse(lanes, slots, &plan, table, pending, launch)?;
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
    let mut table = Vec::new();
    let mut pending = Vec::new();
    run_wave_with_plan_reuse(
        lanes,
        slots,
        plan,
        &mut table,
        &mut pending,
        |plan, lanes, table_out, pending_out| {
            let (layout, frame, t, p) = launch(plan, lanes)?;
            *table_out = t;
            *pending_out = p;
            Ok((layout, frame))
        },
    )
}

/// [`run_wave_with_plan`] reusing caller-owned completion-table and pending
/// buffers across rounds.
pub(crate) fn run_wave_with_plan_reuse<F>(
    lanes: &mut [ServingLane],
    slots: &[usize],
    plan: &RoundPlan,
    table: &mut Vec<u8>,
    pending: &mut Vec<i64>,
    launch: F,
) -> anyhow::Result<(Vec<LaneCommit>, WaveTimings)>
where
    F: FnOnce(
        &RoundPlan,
        &[ServingLane],
        &mut Vec<u8>,
        &mut Vec<i64>,
    ) -> anyhow::Result<(RecordLayout, usize)>,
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
    let (layout, frame) = launch(plan, lanes, table, pending)?;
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
    let records = WaveRecords::new(layout, table);
    let commit_began = std::time::Instant::now();
    let commits = commit_readback(plan, lanes, &records, frame, slots, pending);
    timings.commit_us = std::time::Instant::now()
        .duration_since(commit_began)
        .as_micros()
        .try_into()
        .unwrap_or(u64::MAX);
    Ok((commits, timings))
}

/// Two-phase split speculative wave execution: the launch closure stages and
/// runs phase 1 (`packed-proposal`), reads round `t`'s `proposal_confidence`,
/// selects and runs phase 2 (`packed-verify`), and returns the actual executed
/// verify [`RoundPlan`] against which the completion records are validated and
/// committed.
pub(crate) fn run_wave_with_split_reuse<F>(
    lanes: &mut [ServingLane],
    slots: &[usize],
    initial_plan: &RoundPlan,
    table: &mut Vec<u8>,
    pending: &mut Vec<i64>,
    launch: F,
) -> anyhow::Result<(Vec<LaneCommit>, WaveTimings, RoundPlan)>
where
    F: FnOnce(
        &RoundPlan,
        &[ServingLane],
        &mut Vec<u8>,
        &mut Vec<i64>,
    ) -> anyhow::Result<(RecordLayout, usize, RoundPlan)>,
{
    if slots.len() != lanes.len() {
        anyhow::bail!(
            "{} completion slot(s) for {} speculative lane(s)",
            slots.len(),
            lanes.len()
        );
    }
    validate_plan(initial_plan, lanes)?;
    let mut timings = WaveTimings::default();
    for &index in &initial_plan.submitted {
        initial_plan
            .named
            .apply_commit_lag(&mut lanes[index].limits);
    }
    let launch_began = std::time::Instant::now();
    let (layout, frame, executed_plan) = launch(initial_plan, lanes, table, pending)?;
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
    validate_plan(&executed_plan, lanes)?;
    for &index in &executed_plan.submitted {
        executed_plan
            .named
            .apply_commit_lag(&mut lanes[index].limits);
    }
    let records = WaveRecords::new(layout, table);
    let commit_began = std::time::Instant::now();
    let commits = commit_readback(&executed_plan, lanes, &records, frame, slots, pending);
    timings.commit_us = std::time::Instant::now()
        .duration_since(commit_began)
        .as_micros()
        .try_into()
        .unwrap_or(u64::MAX);
    Ok((commits, timings, executed_plan))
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
    let mut submitted_count = 0usize;
    let mut submitted_matches = true;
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
        let row = submitted_count;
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
        if length != 1 && lane_pins_width_one(lane) {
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
        // Only a grammar, a suppressed retry, or a forced width-one lane needs
        // the width-one graph itself (`ServingLane::width_one_graph`).
        if graph.width != 1 && lane.width_one_graph() {
            return Err(plan_refusal(
                Some(index),
                format!(
                    "a grammar/retry lane requires {}'s width-one graph, not width {}",
                    plan.named.name, graph.width
                ),
            ));
        }
        total = total.checked_add(length).ok_or_else(|| {
            plan_refusal(Some(index), "the planned query length total overflowed")
        })?;
        if plan.submitted.get(row) != Some(&index) {
            submitted_matches = false;
        }
        submitted_count += 1;
    }
    if submitted_count == 0 {
        return Err(plan_refusal(
            None,
            "a speculative wave needs at least one submitted lane",
        ));
    }
    if !submitted_matches || plan.submitted.len() != submitted_count {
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
/// covers grammar, suppressed retry, and forced width-one lanes (HTTP host-stop
/// lanes speculate at full width); core token-id stop strings also force width
/// one in `commit_round` and `lane_ceiling`.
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
    with_seen_slots(lanes.len(), |seen| {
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
                    if let Some(other) = seen.find(wave_frame, at) {
                        return Err(WaveRefusal::Slot {
                            lane: index,
                            at: Some(at),
                            fault: SlotFault::Duplicate { other },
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
                        || u32::try_from(binding.pending)
                            .is_ok_and(|token| token >= lane.limits.vocab);
                    if invalid_pending {
                        return Err(WaveRefusal::Slot {
                            lane: index,
                            at: Some(at),
                            fault: SlotFault::InvalidPending,
                        });
                    }
                    seen.insert(at, index);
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
    })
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
#[derive(Debug, Default, Clone, Copy)]
struct U64FnvBuildHasher;

#[derive(Default)]
struct U64FnvHasher(u64);

impl std::hash::BuildHasher for U64FnvBuildHasher {
    type Hasher = U64FnvHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        U64FnvHasher(0xcbf2_9ce4_8422_2325)
    }
}

impl std::hash::Hasher for U64FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        // One Murmur3-style avalanche mix for fixed 64-bit device VA keys.
        let mut x = value ^ (value >> 30);
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = x ^ (x >> 31);
    }
}

#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        if u64::from_ne_bytes(chunk.try_into().expect("eight bytes")) != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

#[inline]
fn first_nonzero(bytes: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        if w != 0 {
            return Some(off + (w.trailing_zeros() as usize / 8));
        }
        off += 8;
    }
    chunks
        .remainder()
        .iter()
        .position(|&b| b != 0)
        .map(|i| off + i)
}

#[inline]
fn last_nonzero_end(bytes: &[u8]) -> Option<usize> {
    let mut end = bytes.len();
    while end >= 8 {
        let start = end - 8;
        let w = u64::from_le_bytes(bytes[start..end].try_into().expect("eight bytes"));
        if w != 0 {
            return Some(end - (w.leading_zeros() as usize / 8));
        }
        end = start;
    }
    bytes[..end].iter().rposition(|&b| b != 0).map(|i| i + 1)
}

#[inline]
fn diff_slice_span(a: &[u8], b: &[u8]) -> Option<(usize, usize)> {
    debug_assert_eq!(a.len(), b.len());
    // Fast path: leverage SIMD `memcmp` when buffers are unchanged (the common
    // case for large resident masks and steady-state page tables).
    if a == b {
        return None;
    }
    let len = a.len();
    let mut lo = 0usize;
    while lo + 8 <= len {
        let wa = u64::from_le_bytes(a[lo..lo + 8].try_into().expect("eight bytes"));
        let wb = u64::from_le_bytes(b[lo..lo + 8].try_into().expect("eight bytes"));
        let d = wa ^ wb;
        if d != 0 {
            lo += d.trailing_zeros() as usize / 8;
            let mut hi = len;
            while hi >= lo + 8 {
                let s = hi - 8;
                let ta = u64::from_le_bytes(a[s..hi].try_into().expect("eight bytes"));
                let tb = u64::from_le_bytes(b[s..hi].try_into().expect("eight bytes"));
                let td = ta ^ tb;
                if td != 0 {
                    hi -= td.leading_zeros() as usize / 8;
                    return Some((lo, hi));
                }
                hi = s;
            }
            while hi > lo && a[hi - 1] == b[hi - 1] {
                hi -= 1;
            }
            return Some((lo, hi));
        }
        lo += 8;
    }
    while lo < len && a[lo] == b[lo] {
        lo += 1;
    }
    if lo == len {
        return None;
    }
    let mut hi = len;
    while hi > lo && a[hi - 1] == b[hi - 1] {
        hi -= 1;
    }
    Some((lo, hi))
}

const INLINE_STAGED_BYTES: usize = 32;
const INLINE_STAGER_LIMIT: usize = 64;

#[derive(Debug)]
enum StagedValue {
    Inline {
        len: u8,
        buf: [u8; INLINE_STAGED_BYTES],
    },
    Bytes(Vec<u8>),
    AllZeros {
        len: usize,
        spare: Vec<u8>,
    },
}

impl StagedValue {
    #[inline]
    fn empty() -> Self {
        Self::AllZeros {
            len: 0,
            spare: Vec::new(),
        }
    }

    #[inline]
    fn from_bytes(data: &[u8]) -> Self {
        if data.len() <= INLINE_STAGED_BYTES {
            let mut buf = [0u8; INLINE_STAGED_BYTES];
            buf[..data.len()].copy_from_slice(data);
            Self::Inline {
                len: data.len() as u8,
                buf,
            }
        } else {
            Self::Bytes(data.to_vec())
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Bytes(prev) => prev.len(),
            Self::AllZeros { len, .. } => *len,
        }
    }

    #[inline]
    fn matches_bytes(&self, data: &[u8]) -> bool {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)] == data,
            Self::Bytes(prev) => prev.as_slice() == data,
            Self::AllZeros { len, .. } => *len == data.len() && is_all_zero(data),
        }
    }

    #[inline]
    fn matches_zero(&self, n: usize) -> bool {
        match self {
            Self::AllZeros { len, .. } => *len == n,
            Self::Inline { len, buf } => {
                usize::from(*len) == n && is_all_zero(&buf[..usize::from(*len)])
            }
            Self::Bytes(prev) => prev.len() == n && is_all_zero(prev),
        }
    }

    #[inline]
    fn diff_bytes_span(&self, data: &[u8]) -> Option<(usize, usize)> {
        if data.is_empty() {
            return None;
        }
        match self {
            Self::Inline { len, buf } => {
                let prev = &buf[..usize::from(*len)];
                let common = prev.len().min(data.len());
                if prev.len() >= data.len() {
                    diff_slice_span(&prev[..common], data)
                } else {
                    let lo = diff_slice_span(&prev[..common], &data[..common])
                        .map_or(common, |(lo, _)| lo);
                    Some((lo, data.len()))
                }
            }
            Self::Bytes(prev) => {
                let common = prev.len().min(data.len());
                if prev.len() >= data.len() {
                    diff_slice_span(&prev[..common], data)
                } else {
                    let lo = diff_slice_span(&prev[..common], &data[..common])
                        .map_or(common, |(lo, _)| lo);
                    Some((lo, data.len()))
                }
            }
            Self::AllZeros { len, .. } => {
                let common = (*len).min(data.len());
                if *len >= data.len() {
                    let lo = first_nonzero(data)?;
                    let hi = last_nonzero_end(data).expect("lo is nonzero");
                    Some((lo, hi))
                } else {
                    let lo = first_nonzero(&data[..common]).unwrap_or(common);
                    Some((lo, data.len()))
                }
            }
        }
    }

    #[inline]
    fn diff_zero_span(&self, n: usize) -> Option<(usize, usize)> {
        if n == 0 {
            return None;
        }
        match self {
            Self::AllZeros { len, .. } => (*len < n).then_some((*len, n)),
            Self::Inline { len, buf } => {
                let prev = &buf[..usize::from(*len)];
                let common = prev.len().min(n);
                if prev.len() >= n {
                    let lo = first_nonzero(&prev[..n])?;
                    let hi = last_nonzero_end(&prev[..n]).expect("lo is nonzero");
                    Some((lo, hi))
                } else {
                    let lo = first_nonzero(&prev[..common]).unwrap_or(common);
                    Some((lo, n))
                }
            }
            Self::Bytes(prev) => {
                let common = prev.len().min(n);
                if prev.len() >= n {
                    let lo = first_nonzero(&prev[..n])?;
                    let hi = last_nonzero_end(&prev[..n]).expect("lo is nonzero");
                    Some((lo, hi))
                } else {
                    let lo = first_nonzero(&prev[..common]).unwrap_or(common);
                    Some((lo, n))
                }
            }
        }
    }

    #[inline]
    fn set_bytes(&mut self, data: &[u8]) {
        if data.len() <= INLINE_STAGED_BYTES {
            match self {
                Self::Inline { len, buf } => {
                    *len = data.len() as u8;
                    buf[..data.len()].copy_from_slice(data);
                }
                Self::Bytes(buf) => {
                    buf.clear();
                    buf.extend_from_slice(data);
                }
                Self::AllZeros { spare, .. } => {
                    if spare.capacity() > 0 {
                        let mut buf = std::mem::take(spare);
                        buf.clear();
                        buf.extend_from_slice(data);
                        *self = Self::Bytes(buf);
                    } else {
                        *self = Self::from_bytes(data);
                    }
                }
            }
            return;
        }
        match self {
            Self::Bytes(buf) => {
                buf.clear();
                buf.extend_from_slice(data);
            }
            Self::AllZeros { spare, .. } => {
                let mut buf = std::mem::take(spare);
                buf.clear();
                buf.extend_from_slice(data);
                *self = Self::Bytes(buf);
            }
            Self::Inline { .. } => {
                *self = Self::Bytes(data.to_vec());
            }
        }
    }

    #[inline]
    fn patch_bytes_span(&mut self, data: &[u8], lo: usize, hi: usize) {
        match self {
            Self::Inline { len, buf } if usize::from(*len) == data.len() => {
                buf[lo..hi].copy_from_slice(&data[lo..hi]);
            }
            Self::Bytes(buf) if buf.len() == data.len() => {
                buf[lo..hi].copy_from_slice(&data[lo..hi]);
            }
            _ => self.set_bytes(data),
        }
    }

    #[inline]
    fn set_zero(&mut self, n: usize) {
        match self {
            Self::AllZeros { len, .. } => *len = n,
            Self::Inline { .. } => {
                *self = Self::AllZeros {
                    len: n,
                    spare: Vec::new(),
                };
            }
            Self::Bytes(buf) => {
                let mut spare = std::mem::take(buf);
                spare.clear();
                *self = Self::AllZeros { len: n, spare };
            }
        }
    }
}

#[derive(Debug)]
struct StagerSlot {
    prev_gen: u64,
    prev: StagedValue,
    prev_alias: u64,
    next_gen: u64,
    next: StagedValue,
}

#[derive(Debug)]
enum StagerStore {
    Linear {
        entries: Vec<(u64, StagerSlot)>,
        cursor: usize,
    },
    Map(std::collections::HashMap<u64, StagerSlot, U64FnvBuildHasher>),
}

impl Default for StagerStore {
    fn default() -> Self {
        Self::Linear {
            entries: Vec::new(),
            cursor: 0,
        }
    }
}

impl StagerStore {
    #[inline]
    fn reset_cursor(&mut self) {
        if let Self::Linear { cursor, .. } = self {
            *cursor = 0;
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Linear { entries, cursor } => {
                entries.clear();
                *cursor = 0;
            }
            Self::Map(map) => map.clear(),
        }
    }

    #[inline]
    fn get_mut(&mut self, va: u64) -> Option<&mut StagerSlot> {
        match self {
            Self::Linear { entries, cursor } => {
                let c = *cursor;
                if c < entries.len() && entries[c].0 == va {
                    *cursor = c + 1;
                    return Some(&mut entries[c].1);
                }
                if let Some(idx) = entries.iter().position(|(k, _)| *k == va) {
                    *cursor = idx + 1;
                    return Some(&mut entries[idx].1);
                }
                None
            }
            Self::Map(map) => map.get_mut(&va),
        }
    }

    fn insert(&mut self, va: u64, slot: StagerSlot) {
        match self {
            Self::Linear { entries, cursor } => {
                if entries.len() < INLINE_STAGER_LIMIT {
                    entries.push((va, slot));
                    *cursor = entries.len();
                    return;
                }
                let mut map = std::collections::HashMap::with_capacity_and_hasher(
                    entries.len() + 1,
                    U64FnvBuildHasher,
                );
                for (k, v) in entries.drain(..) {
                    map.insert(k, v);
                }
                map.insert(va, slot);
                *self = Self::Map(map);
            }
            Self::Map(map) => {
                map.insert(va, slot);
            }
        }
    }

    fn prune_stale(&mut self, prev_gen: u64) {
        if let Self::Map(map) = self {
            if map.len() > 256 {
                map.retain(|_, slot| slot.next_gen == prev_gen);
                if map.len() <= INLINE_STAGER_LIMIT {
                    let entries: Vec<(u64, StagerSlot)> = map.drain().collect();
                    *self = Self::Linear { entries, cursor: 0 };
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct RoundStager {
    slots: StagerStore,
    prev_gen: u64,
    next_gen: u64,
    next_id: u64,
    /// Writes issued this round.
    pub uploads: usize,
    /// Writes skipped because the previous round staged the same bytes.
    pub skipped: usize,
    /// Bytes in `uploads`.
    pub bytes: usize,
    /// Bytes in `skipped`.
    pub skipped_bytes: usize,
}

impl Default for RoundStager {
    fn default() -> Self {
        Self {
            slots: StagerStore::default(),
            prev_gen: 0,
            next_gen: 1,
            next_id: 2,
            uploads: 0,
            skipped: 0,
            bytes: 0,
            skipped_bytes: 0,
        }
    }
}

impl RoundStager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_gen(&mut self) -> u64 {
        let id = self.next_id;
        if id == 0 {
            self.slots.clear();
            self.prev_gen = 0;
            self.next_id = 2;
            return 1;
        }
        self.next_id = id.wrapping_add(1);
        id
    }

    /// Start a round: clear the pending image and the per-round counters.
    pub fn begin_round(&mut self) {
        self.next_gen = self.alloc_gen();
        self.slots.reset_cursor();
        self.uploads = 0;
        self.skipped = 0;
        self.bytes = 0;
        self.skipped_bytes = 0;
    }

    /// Record one write. `true` means the caller must copy it to `va`; `false`
    /// means the previous round's bytes are already there.
    pub fn changed(&mut self, va: u64, data: &[u8]) -> bool {
        let prev_gen = self.prev_gen;
        let next_gen = self.next_gen;
        if let Some(slot) = self.slots.get_mut(va) {
            if prev_gen != 0 && (slot.next_gen == prev_gen || slot.prev_alias == prev_gen) {
                if slot.next.matches_bytes(data) {
                    slot.prev_alias = prev_gen;
                    slot.next_gen = next_gen;
                    self.skipped += 1;
                    self.skipped_bytes += data.len();
                    return false;
                }
                std::mem::swap(&mut slot.prev, &mut slot.next);
                slot.prev_gen = prev_gen;
                slot.prev_alias = 0;
                slot.next_gen = next_gen;
                slot.next.set_bytes(data);
                self.uploads += 1;
                self.bytes += data.len();
                return true;
            }
            if prev_gen != 0 && slot.prev_gen == prev_gen {
                slot.next_gen = next_gen;
                slot.next.set_bytes(data);
                if slot.prev.matches_bytes(data) {
                    self.skipped += 1;
                    self.skipped_bytes += data.len();
                    return false;
                }
                self.uploads += 1;
                self.bytes += data.len();
                return true;
            }
            slot.next_gen = next_gen;
            slot.next.set_bytes(data);
            self.uploads += 1;
            self.bytes += data.len();
            return true;
        }
        self.uploads += 1;
        self.bytes += data.len();
        self.slots.insert(
            va,
            StagerSlot {
                prev_gen: 0,
                prev: StagedValue::empty(),
                prev_alias: 0,
                next_gen,
                next: StagedValue::from_bytes(data),
            },
        );
        true
    }

    /// [`RoundStager::changed`] for a write whose data is the zero fill.
    pub fn changed_zero(&mut self, va: u64, len: usize) -> bool {
        let prev_gen = self.prev_gen;
        let next_gen = self.next_gen;
        if let Some(slot) = self.slots.get_mut(va) {
            if prev_gen != 0 && (slot.next_gen == prev_gen || slot.prev_alias == prev_gen) {
                if slot.next.matches_zero(len) {
                    slot.next.set_zero(len);
                    slot.prev_alias = prev_gen;
                    slot.next_gen = next_gen;
                    self.skipped += 1;
                    self.skipped_bytes += len;
                    return false;
                }
                std::mem::swap(&mut slot.prev, &mut slot.next);
                slot.prev_gen = prev_gen;
                slot.prev_alias = 0;
                slot.next_gen = next_gen;
                slot.next.set_zero(len);
                self.uploads += 1;
                self.bytes += len;
                return true;
            }
            if prev_gen != 0 && slot.prev_gen == prev_gen {
                slot.next_gen = next_gen;
                slot.next.set_zero(len);
                if slot.prev.matches_zero(len) {
                    self.skipped += 1;
                    self.skipped_bytes += len;
                    return false;
                }
                self.uploads += 1;
                self.bytes += len;
                return true;
            }
            slot.next_gen = next_gen;
            slot.next.set_zero(len);
            self.uploads += 1;
            self.bytes += len;
            return true;
        }
        self.uploads += 1;
        self.bytes += len;
        self.slots.insert(
            va,
            StagerSlot {
                prev_gen: 0,
                prev: StagedValue::empty(),
                prev_alias: 0,
                next_gen,
                next: StagedValue::AllZeros {
                    len,
                    spare: Vec::new(),
                },
            },
        );
        true
    }

    /// Subrange-diffing form of [`Self::changed`]: returns `Some((lo, hi))`
    /// naming the minimal changed byte slice `data[lo..hi]` to upload to
    /// `va + lo`, or `None` when the previous round already left identical
    /// bytes at `va..va + data.len()`.
    ///
    /// A duplicate write to the same `va` within the same round always returns
    /// the full `(0, data.len())` span so last-write-wins semantics hold even
    /// if the earlier write in this round modified different bytes.
    pub fn changed_span(&mut self, va: u64, data: &[u8]) -> Option<(usize, usize)> {
        if data.is_empty() {
            return None;
        }
        let prev_gen = self.prev_gen;
        let next_gen = self.next_gen;
        if let Some(slot) = self.slots.get_mut(va) {
            if slot.next_gen == next_gen {
                slot.next.set_bytes(data);
                self.uploads += 1;
                self.bytes += data.len();
                return Some((0, data.len()));
            }
            if prev_gen != 0 && (slot.next_gen == prev_gen || slot.prev_alias == prev_gen) {
                let span = slot.next.diff_bytes_span(data);
                match span {
                    None => {
                        if slot.next.byte_len() == data.len() {
                            slot.prev_alias = prev_gen;
                            slot.next_gen = next_gen;
                        } else {
                            std::mem::swap(&mut slot.prev, &mut slot.next);
                            slot.prev_gen = prev_gen;
                            slot.prev_alias = 0;
                            slot.next_gen = next_gen;
                            slot.next.set_bytes(data);
                        }
                        self.skipped += 1;
                        self.skipped_bytes += data.len();
                        return None;
                    }
                    Some((lo, hi)) => {
                        // Patch only the changed subrange in place when the
                        // buffer length is unchanged; `changed_span` never
                        // consults `slot.prev` after an aborted round.
                        slot.prev_gen = 0;
                        slot.prev_alias = 0;
                        slot.next_gen = next_gen;
                        slot.next.patch_bytes_span(data, lo, hi);
                        let delta = hi - lo;
                        self.uploads += 1;
                        self.bytes += delta;
                        self.skipped_bytes += data.len() - delta;
                        return Some((lo, hi));
                    }
                }
            }
            slot.next_gen = next_gen;
            slot.next.set_bytes(data);
            self.uploads += 1;
            self.bytes += data.len();
            return Some((0, data.len()));
        }
        self.uploads += 1;
        self.bytes += data.len();
        self.slots.insert(
            va,
            StagerSlot {
                prev_gen: 0,
                prev: StagedValue::empty(),
                prev_alias: 0,
                next_gen,
                next: StagedValue::from_bytes(data),
            },
        );
        Some((0, data.len()))
    }

    /// Subrange-diffing form of [`Self::changed_zero`]: returns `Some((lo, hi))`
    /// naming the minimal byte range to zero at `va + lo`, or `None` when
    /// `va..va + len` was already zero in the previous round.
    pub fn changed_zero_span(&mut self, va: u64, len: usize) -> Option<(usize, usize)> {
        if len == 0 {
            return None;
        }
        let prev_gen = self.prev_gen;
        let next_gen = self.next_gen;
        if let Some(slot) = self.slots.get_mut(va) {
            if slot.next_gen == next_gen {
                slot.next.set_zero(len);
                self.uploads += 1;
                self.bytes += len;
                return Some((0, len));
            }
            if prev_gen != 0 && (slot.next_gen == prev_gen || slot.prev_alias == prev_gen) {
                let span = slot.next.diff_zero_span(len);
                match span {
                    None => {
                        if slot.next.byte_len() == len {
                            slot.next.set_zero(len);
                            slot.prev_alias = prev_gen;
                            slot.next_gen = next_gen;
                        } else {
                            std::mem::swap(&mut slot.prev, &mut slot.next);
                            slot.prev_gen = prev_gen;
                            slot.prev_alias = 0;
                            slot.next_gen = next_gen;
                            slot.next.set_zero(len);
                        }
                        self.skipped += 1;
                        self.skipped_bytes += len;
                        return None;
                    }
                    Some((lo, hi)) => {
                        slot.prev_gen = 0;
                        slot.prev_alias = 0;
                        slot.next_gen = next_gen;
                        slot.next.set_zero(len);
                        let delta = hi - lo;
                        self.uploads += 1;
                        self.bytes += delta;
                        self.skipped_bytes += len - delta;
                        return Some((lo, hi));
                    }
                }
            }
            slot.next_gen = next_gen;
            slot.next.set_zero(len);
            self.uploads += 1;
            self.bytes += len;
            return Some((0, len));
        }
        self.uploads += 1;
        self.bytes += len;
        self.slots.insert(
            va,
            StagerSlot {
                prev_gen: 0,
                prev: StagedValue::empty(),
                prev_alias: 0,
                next_gen,
                next: StagedValue::AllZeros {
                    len,
                    spare: Vec::new(),
                },
            },
        );
        Some((0, len))
    }

    /// Commit this round's image as the comparison point for the next round.
    pub fn end_round(&mut self) {
        self.prev_gen = self.next_gen;
        self.next_gen = self.alloc_gen();
        self.slots.prune_stale(self.prev_gen);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod identity_tests;
