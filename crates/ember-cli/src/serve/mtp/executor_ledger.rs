//! Executor-side planner-ledger observations: what actually ran after a plan
//! was selected. Every collector is off unless `EMBER_MTP_PLANNER_LEDGER`
//! opened this rank's stream; `planner_ledger::event` checks the TLS bit before
//! it evaluates a payload, and the sequence/stage maps below are touched only
//! from that guarded path.
//!
//! A launch owns one [`LaunchIdentity`], captured when the executor submits it
//! (or when a successor is staged) and moved into the post-wait outcome. The
//! result never re-infers the selected graph, mask or decision from the live
//! plan, so a queued/prefetched round whose successor was invalidated still
//! reports the identity the device was actually launched with.
use super::*;
use crate::mtp_cohort::LaneMask;
#[cfg(test)]
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

thread_local! {
    static NEXT_ATTEMPT: Cell<u64> = const { Cell::new(1) };
    static NEXT_STAGE: Cell<u64> = const { Cell::new(1) };
    static NEXT_ROUND: Cell<u64> = const { Cell::new(1) };
    static CURRENT_GROUP: Cell<Option<usize>> = const { Cell::new(None) };
    static CURRENT_DECISION: Cell<Option<u64>> = const { Cell::new(None) };
    static LAUNCHES: RefCell<BTreeMap<i64, LaunchIdentity>> = const { RefCell::new(BTreeMap::new()) };
    static STAGES: RefCell<BTreeMap<i64, StageIdentity>> = const { RefCell::new(BTreeMap::new()) };
}

/// The exact plan the executor submitted, owned until its outcome is written.
#[derive(Clone, Debug)]
pub(crate) struct LaunchIdentity {
    pub(crate) kind: &'static str,
    pub(crate) attempt: u64,
    pub(crate) stage: Option<u64>,
    pub(crate) decision: Option<u64>,
    pub(crate) role: Option<&'static str>,
    pub(crate) group: Option<usize>,
    pub(crate) step: Option<u64>,
    pub(crate) round: u64,
    pub(crate) sequence: i64,
    pub(crate) selected_graph: String,
    pub(crate) executed_graph: String,
    /// Lane positions in the submitted compact mask, in launch-row order.
    pub(crate) mask: Vec<usize>,
    /// The same positions as the wave choice's 0-based 512-lane bitmask.
    pub(crate) mask_bits: LaneMask,
    pub(crate) lengths: Vec<Option<usize>>,
    pub(crate) slots: Vec<i64>,
    pub(crate) generations: Vec<i64>,
    pub(crate) build: bool,
    /// The launch was submitted behind an earlier round. Only such an attempt
    /// can be retired by the queue custody paths without an observed outcome.
    pub(crate) queued: bool,
}

impl LaunchIdentity {
    fn mask_bits(mask: &[usize]) -> LaneMask {
        crate::planner_ledger::select::lane_mask_from_positions(mask)
    }
}

/// A successor staged while an earlier round ran. It is kept under its staging
/// sequence until the boundary launches it, fences it, or both; the identity
/// travels to the outcome even when the current plan has moved on.
#[derive(Clone, Debug)]
pub(crate) struct StageIdentity {
    pub(crate) stage: u64,
    pub(crate) sequence: i64,
    pub(crate) decision: Option<u64>,
    pub(crate) role: Option<&'static str>,
    pub(crate) group: Option<usize>,
    pub(crate) step: Option<u64>,
    pub(crate) round: u64,
    pub(crate) selected_graph: String,
    pub(crate) kind: &'static str,
}

/// Host wall phases for one executed plan. `round_us` is the span the leader
/// prices; the rest are the split the ledger keeps for diagnosis.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(crate) struct Wall {
    pub(crate) plan_us: u64,
    pub(crate) stage_us: u64,
    pub(crate) build_us: u64,
    pub(crate) launch_us: u64,
    pub(crate) sync_us: u64,
    pub(crate) read_us: u64,
    pub(crate) commit_us: u64,
    pub(crate) round_us: u64,
    pub(crate) gate_us: u64,
    pub(crate) board_us: u64,
    pub(crate) board_wake_us: u64,
}

/// The post-wait result attached to one launch identity.
#[derive(Clone, Debug)]
pub(crate) struct Outcome {
    pub(crate) result: &'static str,
    pub(crate) retried: bool,
    pub(crate) refusal: Option<String>,
    pub(crate) confidence_error: Option<String>,
    pub(crate) survival_error: Option<String>,
    pub(crate) wall: Wall,
    pub(crate) leader_wall_us: Option<u64>,
    pub(crate) leader_kind: Option<&'static str>,
    pub(crate) committed: usize,
}

impl Outcome {
    pub(crate) fn new(result: &'static str) -> Self {
        Self {
            result,
            retried: false,
            refusal: None,
            confidence_error: None,
            survival_error: None,
            wall: Wall::default(),
            leader_wall_us: None,
            leader_kind: None,
            committed: 0,
        }
    }
}

pub(crate) fn kind_name(kind: crate::mtp_serve::RoundKind) -> &'static str {
    match kind {
        crate::mtp_serve::RoundKind::Build => "build",
        crate::mtp_serve::RoundKind::Steady => "steady",
    }
}

pub(crate) fn next_round() -> u64 {
    if !crate::planner_ledger::enabled() {
        return 0;
    }
    NEXT_ROUND.with(|next| {
        let round = next.get();
        next.set(round.saturating_add(1));
        round
    })
}

pub(crate) fn set_group(group: Option<usize>) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    CURRENT_GROUP.with(|slot| slot.set(group));
}

pub(crate) fn group() -> Option<usize> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    CURRENT_GROUP.with(Cell::get)
}

/// The decision that selected the plan this executor context is running. It is
/// set from the carried outer plan (or its wave choice) and cleared on every
/// return, so a dense group with no `RoundPlan` cannot inherit a later cursor.
pub(crate) struct DecisionGuard(());

pub(crate) fn carry_decision(decision: Option<u64>) -> DecisionGuard {
    if crate::planner_ledger::enabled() {
        CURRENT_DECISION.with(|slot| slot.set(decision));
    }
    DecisionGuard(())
}

impl Drop for DecisionGuard {
    fn drop(&mut self) {
        if crate::planner_ledger::enabled() {
            CURRENT_DECISION.with(|slot| slot.set(None));
        }
    }
}

fn current_decision() -> Option<u64> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    CURRENT_DECISION.with(Cell::get)
}

fn next_attempt() -> u64 {
    NEXT_ATTEMPT.with(|next| {
        let attempt = next.get();
        next.set(attempt.saturating_add(1));
        attempt
    })
}

fn next_stage() -> u64 {
    NEXT_STAGE.with(|next| {
        let stage = next.get();
        next.set(stage.saturating_add(1));
        stage
    })
}

fn note_stage(sequence: i64, stage: StageIdentity) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    STAGES.with_borrow_mut(|stages| {
        stages.insert(sequence, stage);
    });
}

pub(crate) fn take_stage(sequence: i64) -> Option<StageIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    STAGES.with_borrow_mut(|stages| stages.remove(&sequence))
}

fn note_launch(sequence: i64, identity: LaunchIdentity) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    LAUNCHES.with_borrow_mut(|launches| {
        launches.insert(sequence, identity);
    });
}

pub(crate) fn take_launch(sequence: i64) -> Option<LaunchIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    LAUNCHES.with_borrow_mut(|launches| launches.remove(&sequence))
}

/// Number of launch/stage identities still owned by this rank. A fleet
/// segment must not publish while one exists: an orphaned queued successor
/// retired at a later boundary would close its attempt outside the stream.
pub(crate) fn pending_identity_count() -> usize {
    let launches = LAUNCHES.with_borrow(BTreeMap::len);
    let stages = STAGES.with_borrow(BTreeMap::len);
    launches.saturating_add(stages)
}

/// Clear every executor identity cursor at a fleet segment or skipped-wave
/// boundary. Counters restart with the segment, whose sequence starts at 0.
pub(crate) fn reset_segment_state() {
    NEXT_ATTEMPT.with(|next| next.set(1));
    NEXT_STAGE.with(|next| next.set(1));
    NEXT_ROUND.with(|next| next.set(1));
    CURRENT_GROUP.with(|slot| slot.set(None));
    CURRENT_DECISION.with(|slot| slot.set(None));
    LAUNCHES.with_borrow_mut(BTreeMap::clear);
    STAGES.with_borrow_mut(BTreeMap::clear);
}

/// The decision carried by `plan`, if the selector stamped it. A plan without
/// a carried id has no ledger linkage; never substitute a later cursor.
pub(crate) fn decision_for(plan: Option<&RoundPlan>) -> Option<u64> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    plan.and_then(|plan| plan.ledger_decision)
}

#[allow(clippy::too_many_arguments)]
fn group_identity(
    kind: &'static str,
    plan: &RoundPlan,
    executed_graph: &str,
    sequence: i64,
    stage: Option<u64>,
    decision: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    group_live: &[&Live],
    build: bool,
    queued: bool,
) -> LaunchIdentity {
    let mask = plan.submitted.clone();
    LaunchIdentity {
        kind,
        attempt: next_attempt(),
        stage,
        decision,
        role,
        group,
        step,
        round,
        sequence,
        selected_graph: plan.named.name.clone(),
        executed_graph: executed_graph.to_string(),
        mask_bits: LaunchIdentity::mask_bits(&mask),
        mask,
        lengths: plan.lengths.clone(),
        slots: group_live.iter().map(|lane| lane.slot).collect(),
        generations: group_live
            .iter()
            .map(|lane| lane.resume.generation)
            .collect(),
        build,
        queued,
    }
}

/// Zero-DOM borrowed serialization wire structs. Every field order matches the
/// original `preserve_order` JSON object layout verbatim so serialized bytes
/// are identical without allocating intermediate `serde_json::Value` trees.
#[derive(serde::Serialize)]
struct LaunchEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    selected_graph: &'a str,
    executed_graph: &'a str,
    mask: &'a [usize],
    mask_bits: LaneMask,
    slots: &'a [i64],
    lengths: &'a [Option<usize>],
    generations: &'a [i64],
    submitted: usize,
    attempt: u64,
    stage: Option<u64>,
    queued: bool,
    build: bool,
    build_us: u64,
    stage_us: u64,
}

#[derive(serde::Serialize)]
struct DenseLaunchEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    selected_graph: &'a str,
    executed_graph: &'a str,
    mask: &'a [usize],
    mask_bits: LaneMask,
    slots: &'a [i64],
    lengths: &'a [Option<usize>],
    generations: &'a [i64],
    submitted: usize,
    attempt: u64,
    stage: Option<u64>,
    queued: bool,
    build: bool,
    build_us: u64,
    plan_us: u64,
    stage_us: u64,
    launch_us: u64,
}

#[derive(serde::Serialize)]
struct StageEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    stage: u64,
    selected_graph: &'a str,
    executed_graph: &'a str,
    mask: &'a [usize],
    mask_bits: LaneMask,
    slots: [i64; 1],
    lengths: &'a [Option<usize>],
    generations: [i64; 1],
    submitted: usize,
    prepared: bool,
    build: bool,
    build_us: u64,
    stage_us: u64,
}

#[derive(serde::Serialize)]
struct OutcomeEvent<'a, R: serde::Serialize> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    selected_graph: &'a str,
    executed_graph: &'a str,
    mask: &'a [usize],
    mask_bits: LaneMask,
    slots: &'a [i64],
    lengths: &'a [Option<usize>],
    generations: &'a [i64],
    submitted: usize,
    attempt: u64,
    stage: Option<u64>,
    retried: bool,
    result: &'static str,
    refusal: Option<&'a str>,
    confidence_error: Option<&'a str>,
    survival_error: Option<&'a str>,
    wall: Wall,
    leader_wall_us: Option<u64>,
    leader_kind: Option<&'static str>,
    committed: usize,
    build: bool,
    lanes: R,
}

#[derive(serde::Serialize)]
struct TerminalEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    selected_graph: &'a str,
    executed_graph: &'a str,
    mask: &'a [usize],
    mask_bits: LaneMask,
    slots: &'a [i64],
    lengths: &'a [Option<usize>],
    generations: &'a [i64],
    submitted: usize,
    attempt: u64,
    stage: Option<u64>,
    queued: bool,
    build: bool,
    disposition: &'static str,
    reason: &'static str,
}

#[derive(serde::Serialize)]
struct FenceEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    stage: u64,
    selected_graph: &'a str,
    executed_graph: &'a str,
    mask: &'a [usize],
    mask_bits: LaneMask,
    slots: [i64; 0],
    lengths: &'a [Option<usize>],
    generations: [i64; 0],
    submitted: usize,
    reason: &'static str,
    planned_round: Option<&'a str>,
    prepared_used: bool,
    covers: Option<bool>,
    page_row_fits: Option<bool>,
    still_legal: Option<bool>,
    outcome_independent: Option<bool>,
}

#[derive(serde::Serialize)]
struct RetryEvent<'a> {
    decision_id: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    sequence: i64,
    attempt: u64,
    prior_graph: &'a str,
    refused_lanes: &'a [usize],
}

#[derive(serde::Serialize)]
struct DemoteEvent<'a> {
    step: Option<u64>,
    round: u64,
    lanes: &'a [i64],
    from: &'static str,
    to: &'static str,
    reason: &'a str,
    staged_fenced: bool,
    queued_dropped: bool,
}

#[derive(serde::Serialize)]
struct CostSampleEvent<'a> {
    source: &'static str,
    step: Option<u64>,
    round: u64,
    graph: Option<&'a str>,
    lanes: usize,
    emitted: usize,
    offered: usize,
    accepted: usize,
    round_us: u64,
    sample_kind: &'static str,
    applied: bool,
}

#[derive(serde::Serialize)]
struct LaneRow<'a> {
    row: usize,
    slot: i64,
    generation: i64,
    length: Option<usize>,
    masked: bool,
    offered: Option<usize>,
    accepted: Option<usize>,
    emitted: Option<usize>,
    bonus: Option<usize>,
    observed_extent: Option<usize>,
    confidence_bits: Option<FloatBits<'a>>,
    confidence_present: bool,
    survival_bits: Option<FloatBits<'a>>,
    survival_present: bool,
    survival_valid: Option<bool>,
    refusal: Option<&'a str>,
}

fn emit_launch(identity: &LaunchIdentity, build_us: u64, stage_us: u64, queued: bool) {
    crate::planner_ledger::event("launch", || LaunchEvent {
        kind: identity.kind,
        decision_id: identity.decision,
        role: identity.role,
        group: identity.group,
        step: identity.step,
        round: identity.round,
        sequence: identity.sequence,
        selected_graph: &identity.selected_graph,
        executed_graph: &identity.executed_graph,
        mask: &identity.mask,
        mask_bits: identity.mask_bits,
        slots: &identity.slots,
        lengths: &identity.lengths,
        generations: &identity.generations,
        submitted: identity.mask.len(),
        attempt: identity.attempt,
        stage: identity.stage,
        queued,
        build: identity.build,
        build_us,
        stage_us,
    });
}

/// Capture and emit one submitted group launch. The returned identity is the
/// one the outcome must reuse; `None` when the ledger is off.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(
    kind: &'static str,
    plan: &RoundPlan,
    executed_graph: &str,
    sequence: i64,
    stage: Option<u64>,
    decision: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    group_live: &[&Live],
    build: bool,
    build_us: u64,
    stage_us: u64,
    queued: bool,
) -> Option<LaunchIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    let identity = group_identity(
        kind,
        plan,
        executed_graph,
        sequence,
        stage,
        decision,
        role,
        group,
        step,
        round,
        group_live,
        build,
        queued,
    );
    note_launch(sequence, identity.clone());
    emit_launch(&identity, build_us, stage_us, queued);
    Some(identity)
}

/// Capture and emit the single-request `run_mtp` launch; no `Live` slice exists
/// on that path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_single(
    plan: &RoundPlan,
    sequence: i64,
    round: u64,
    slot: i64,
    generation: i64,
    length: usize,
    build: bool,
    build_us: u64,
    stage_us: u64,
) -> Option<LaunchIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    let decision = decision_for(Some(plan));
    let mask = vec![0usize];
    let identity = LaunchIdentity {
        kind: "single",
        attempt: next_attempt(),
        stage: None,
        queued: false,
        decision,
        role: decision.map(|_| "primary"),
        group: None,
        step: None,
        round,
        sequence,
        selected_graph: plan.named.name.clone(),
        executed_graph: plan.named.name.clone(),
        mask_bits: LaunchIdentity::mask_bits(&mask),
        mask,
        lengths: vec![Some(length)],
        slots: vec![slot],
        generations: vec![generation],
        build,
    };
    note_launch(sequence, identity.clone());
    emit_launch(&identity, build_us, stage_us, false);
    Some(identity)
}

/// Capture and emit a dense launch. `selected_graph` and `executed_graph` are
/// both the dense graph the executor chose; a demoted speculative arm is named
/// by the separate `demote` event.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_dense(
    graph: &str,
    sequence: i64,
    step: Option<u64>,
    round: u64,
    group_live: &[&Live],
    build: bool,
    build_us: u64,
    plan_us: u64,
    stage_us: u64,
    launch_us: u64,
    queued: bool,
) -> Option<LaunchIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    let group = group();
    let decision = current_decision();
    let mask: Vec<usize> = (0..group_live.len()).collect();
    let identity = LaunchIdentity {
        kind: "dense",
        attempt: next_attempt(),
        stage: None,
        queued,
        decision,
        role: decision.map(|_| "primary"),
        group,
        step,
        round,
        sequence,
        selected_graph: graph.to_string(),
        executed_graph: graph.to_string(),
        mask_bits: LaunchIdentity::mask_bits(&mask),
        mask,
        lengths: vec![None; group_live.len()],
        slots: group_live.iter().map(|lane| lane.slot).collect(),
        generations: group_live
            .iter()
            .map(|lane| lane.resume.generation)
            .collect(),
        build,
    };
    note_launch(sequence, identity.clone());
    crate::planner_ledger::event("launch", || DenseLaunchEvent {
        kind: identity.kind,
        decision_id: identity.decision,
        role: identity.role,
        group: identity.group,
        step: identity.step,
        round: identity.round,
        sequence: identity.sequence,
        selected_graph: &identity.selected_graph,
        executed_graph: &identity.executed_graph,
        mask: &identity.mask,
        mask_bits: identity.mask_bits,
        slots: &identity.slots,
        lengths: &identity.lengths,
        generations: &identity.generations,
        submitted: identity.mask.len(),
        attempt: identity.attempt,
        stage: None,
        queued,
        build,
        build_us,
        plan_us,
        stage_us,
        launch_us,
    });
    Some(identity)
}

/// Stage a successor ahead of its launch. The stage id is stored under the
/// staging sequence; `launch_from_stage` consumes exactly this identity, so a
/// later identical plan cannot be mistaken for an older invalidated successor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage(
    kind: &'static str,
    plan: &RoundPlan,
    sequence: i64,
    decision: Option<u64>,
    role: Option<&'static str>,
    group: Option<usize>,
    step: Option<u64>,
    round: u64,
    slot: i64,
    generation: i64,
    build: bool,
    build_us: u64,
    stage_us: u64,
    prepared: bool,
) -> Option<StageIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    let staged = StageIdentity {
        stage: next_stage(),
        sequence,
        decision,
        role,
        group,
        step,
        round,
        selected_graph: plan.named.name.clone(),
        kind,
    };
    note_stage(sequence, staged.clone());
    let mask_bits = LaunchIdentity::mask_bits(&plan.submitted);
    crate::planner_ledger::event("stage", || StageEvent {
        kind,
        decision_id: decision,
        role,
        group,
        step,
        round,
        sequence,
        stage: staged.stage,
        selected_graph: &staged.selected_graph,
        executed_graph: &staged.selected_graph,
        mask: &plan.submitted,
        mask_bits,
        slots: [slot],
        lengths: &plan.lengths,
        generations: [generation],
        submitted: plan.submitted.len(),
        prepared,
        build,
        build_us,
        stage_us,
    });
    Some(staged)
}

/// The single-lane staged launch (the pipelined steady state).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_from_stage_single(
    staged: StageIdentity,
    plan: &RoundPlan,
    sequence: i64,
    slot: i64,
    generation: i64,
    length: usize,
    build: bool,
    build_us: u64,
    stage_us: u64,
    queued: bool,
) -> Option<LaunchIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    let mask = vec![0usize];
    let identity = LaunchIdentity {
        kind: staged.kind,
        attempt: next_attempt(),
        stage: Some(staged.stage),
        queued,
        decision: staged.decision,
        role: staged.role,
        group: staged.group,
        step: staged.step,
        round: staged.round,
        sequence,
        selected_graph: staged.selected_graph,
        executed_graph: plan.named.name.clone(),
        mask_bits: LaunchIdentity::mask_bits(&mask),
        mask,
        lengths: vec![Some(length)],
        slots: vec![slot],
        generations: vec![generation],
        build,
    };
    note_launch(sequence, identity.clone());
    emit_launch(&identity, build_us, stage_us, queued);
    Some(identity)
}

/// Take the staged successor for `sequence` and build its single-lane launch
/// identity. `None` when the ledger is off or no stage was recorded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn take_staged_launch_single(
    sequence: i64,
    plan: &RoundPlan,
    slot: i64,
    generation: i64,
    length: usize,
    build: bool,
    build_us: u64,
    stage_us: u64,
    queued: bool,
) -> Option<LaunchIdentity> {
    if !crate::planner_ledger::enabled() {
        return None;
    }
    let staged = take_stage(sequence)?;
    launch_from_stage_single(
        staged, plan, sequence, slot, generation, length, build, build_us, stage_us, queued,
    )
}

// JSON numbers cannot distinguish NaNs or preserve their payload. A present
// but invalid row is evidence too; don't conflate it with an absent row.
struct FloatBits<'a>(&'a [f32]);

impl serde::Serialize for FloatBits<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|v| v.to_bits()))
    }
}

struct SpecRows<'a> {
    identity: &'a LaunchIdentity,
    group_live: &'a [Live],
    commits: &'a [crate::mtp_batch::LaneCommit],
    confidence_rows: Option<&'a [Vec<f32>]>,
    survival_rows: Option<&'a [Vec<f32>]>,
}

impl serde::Serialize for SpecRows<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        // Precompute `row -> first submission_row` in O(mask.len()) on the
        // stack (up to 64 lanes, covering all shipped concurrency limits)
        // instead of scanning `identity.mask` twice per lane (`O(L^2)`).
        let n = self.group_live.len();
        let mut inline = [None::<usize>; 512];
        let mut heap = if n > inline.len() {
            vec![None::<usize>; n]
        } else {
            Vec::new()
        };
        let row_to_submission: &mut [Option<usize>] = if n <= inline.len() {
            &mut inline[..n]
        } else {
            heap.as_mut_slice()
        };
        for (sub_row, &row_idx) in self.identity.mask.iter().enumerate() {
            if let Some(slot) = row_to_submission.get_mut(row_idx) {
                if slot.is_none() {
                    *slot = Some(sub_row);
                }
            }
        }
        let mut seq = serializer.serialize_seq(Some(n))?;
        for (row, live) in self.group_live.iter().enumerate() {
            let length = self.identity.lengths.get(row).copied().flatten();
            let submission_row = row_to_submission[row];
            let masked = submission_row.is_some();
            let slot = live.slot;
            let commit = self.commits.get(row);
            let (offered, accepted, emitted, extent, refusal) = match commit {
                Some(crate::mtp_batch::LaneCommit::Committed(outcome)) => {
                    let rejected = outcome.round_tokens > outcome.publish.accepted;
                    (
                        Some(outcome.publish.offered),
                        Some(outcome.publish.accepted),
                        Some(outcome.round_tokens),
                        Some(crate::mtp_serve::survival_extent(
                            outcome.publish.offered,
                            outcome.publish.accepted,
                            rejected,
                        )),
                        None,
                    )
                }
                Some(crate::mtp_batch::LaneCommit::Refused(_)) => {
                    (None, None, None, None, Some("lane_refused"))
                }
                Some(crate::mtp_batch::LaneCommit::Idle) | None => (None, None, None, None, None),
            };
            let confidence = submission_row
                .and_then(|sub_row| self.confidence_rows.and_then(|rows| rows.get(sub_row)))
                .map(Vec::as_slice);
            let survival = self
                .survival_rows
                .and_then(|rows| usize::try_from(slot).ok().and_then(|s| rows.get(s)))
                .map(Vec::as_slice);
            let survival_valid = match (survival, extent) {
                (Some(row), Some(extent)) => {
                    Some(crate::mtp_serve::validate_survival(row, extent).is_ok())
                }
                _ => None,
            };
            seq.serialize_element(&LaneRow {
                row,
                slot,
                generation: live.resume.generation,
                length,
                masked,
                offered,
                accepted,
                emitted,
                bonus: emitted.map(|emitted| emitted.saturating_sub(accepted.unwrap_or(0))),
                observed_extent: extent,
                confidence_bits: confidence.map(FloatBits),
                confidence_present: confidence.is_some(),
                survival_bits: survival.map(FloatBits),
                survival_present: survival.is_some(),
                survival_valid,
                refusal,
            })?;
        }
        seq.end()
    }
}

struct DenseRows<'a> {
    identity: &'a LaunchIdentity,
    emitted: &'a [usize],
    committed: &'a [bool],
}

impl serde::Serialize for DenseRows<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let n = self
            .identity
            .slots
            .len()
            .min(self.identity.generations.len());
        let mut seq = serializer.serialize_seq(Some(n))?;
        for (row, (&slot, &generation)) in self
            .identity
            .slots
            .iter()
            .zip(&self.identity.generations)
            .enumerate()
        {
            let emitted = self
                .emitted
                .get(row)
                .copied()
                .filter(|_| self.committed.get(row).copied().unwrap_or(false));
            seq.serialize_element(&LaneRow {
                row,
                slot,
                generation,
                length: None,
                masked: true,
                offered: None,
                accepted: None,
                emitted,
                bonus: None,
                observed_extent: None,
                confidence_bits: None,
                confidence_present: false,
                survival_bits: None,
                survival_present: false,
                survival_valid: None,
                refusal: None,
            })?;
        }
        seq.end()
    }
}

/// Emit the owned launch's post-wait outcome. `rows` runs only while the
/// ledger is enabled and only after the launch identity has been captured.
fn emit_outcome<R: serde::Serialize>(identity: &LaunchIdentity, tail: &Outcome, lanes: R) {
    crate::planner_ledger::event("outcome", || OutcomeEvent {
        kind: identity.kind,
        decision_id: identity.decision,
        role: identity.role,
        group: identity.group,
        step: identity.step,
        round: identity.round,
        sequence: identity.sequence,
        selected_graph: &identity.selected_graph,
        executed_graph: &identity.executed_graph,
        mask: &identity.mask,
        mask_bits: identity.mask_bits,
        slots: &identity.slots,
        lengths: &identity.lengths,
        generations: &identity.generations,
        submitted: identity.mask.len(),
        attempt: identity.attempt,
        stage: identity.stage,
        retried: tail.retried,
        result: tail.result,
        refusal: tail.refusal.as_deref(),
        confidence_error: tail.confidence_error.as_deref(),
        survival_error: tail.survival_error.as_deref(),
        wall: tail.wall,
        leader_wall_us: tail.leader_wall_us,
        leader_kind: tail.leader_kind,
        committed: tail.committed,
        build: identity.build,
        lanes,
    });
}

/// Emit a spec outcome from the owned identity and the committed lane slice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spec_outcome(
    identity: &LaunchIdentity,
    group_live: &[Live],
    commits: &[crate::mtp_batch::LaneCommit],
    confidence_rows: Option<&Vec<Vec<f32>>>,
    survival_rows: Option<&Vec<Vec<f32>>>,
    tail: Outcome,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    emit_outcome(
        identity,
        &tail,
        SpecRows {
            identity,
            group_live,
            commits,
            confidence_rows: confidence_rows.map(Vec::as_slice),
            survival_rows: survival_rows.map(Vec::as_slice),
        },
    );
}

/// Emit the single-request outcome from the owned identity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn single_outcome(
    identity: &LaunchIdentity,
    offered: usize,
    accepted: usize,
    emitted: usize,
    confidence: Option<&[f32]>,
    survival: Option<&[f32]>,
    survival_valid: Option<bool>,
    refusal: Option<&str>,
    tail: Outcome,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let extent = crate::mtp_serve::survival_extent(offered, accepted, emitted > accepted);
    let row = [LaneRow {
        row: 0,
        slot: identity.slots.first().copied().unwrap_or(0),
        generation: identity.generations.first().copied().unwrap_or(0),
        length: identity.lengths.first().copied().flatten(),
        masked: true,
        offered: Some(offered),
        accepted: Some(accepted),
        emitted: Some(emitted),
        bonus: Some(emitted.saturating_sub(accepted)),
        observed_extent: Some(extent),
        confidence_bits: confidence.map(FloatBits),
        confidence_present: confidence.is_some(),
        survival_bits: survival.map(FloatBits),
        survival_present: survival.is_some(),
        survival_valid,
        refusal,
    }];
    emit_outcome(identity, &tail, row);
}

/// The wall split of a pipelined round, from its staged record and the
/// post-sync phases the caller measured.
pub(crate) fn staged_wall(
    staged: &StagedSpecRound,
    sync_us: u64,
    read_us: u64,
    commit_us: u64,
    round_us: u64,
) -> Wall {
    Wall {
        plan_us: staged.plan_us,
        stage_us: staged.stage_us,
        build_us: staged.build_us,
        launch_us: staged.launch_us,
        sync_us,
        read_us,
        commit_us,
        round_us,
        gate_us: staged.gate_us,
        board_us: staged.board_wait_us,
        board_wake_us: staged.board_wake_us,
    }
}

/// Emit one pipelined lane result from the owned identity. The caller passes
/// the same wall/kind the leader's cost table was given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pipeline_result(
    identity: &LaunchIdentity,
    result: &'static str,
    offered: usize,
    accepted: usize,
    emitted: usize,
    confidence: Option<&[f32]>,
    survival: Option<&[f32]>,
    survival_valid: Option<bool>,
    refusal: Option<&str>,
    wall: Wall,
    leader_wall_us: Option<u64>,
    leader_kind: Option<&'static str>,
) {
    let mut tail = Outcome::new(result);
    tail.committed = usize::from(result == "success");
    tail.refusal = refusal.map(str::to_string);
    tail.wall = wall;
    tail.leader_wall_us = leader_wall_us;
    tail.leader_kind = leader_kind;
    single_outcome(
        identity,
        offered,
        accepted,
        emitted,
        confidence,
        survival,
        survival_valid,
        refusal,
        tail,
    );
}

/// Emit a dense outcome from the owned identity.
pub(crate) fn dense_outcome(
    identity: &LaunchIdentity,
    emitted: &[usize],
    committed: &[bool],
    tail: Outcome,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    emit_outcome(
        identity,
        &tail,
        DenseRows {
            identity,
            emitted,
            committed,
        },
    );
}

/// Close an emitted launch whose device result could not be observed. The
/// terminal event carries no lane rows (no invented yields) and a fixed error
/// reason; `false` means no launched attempt was pending for this sequence.
pub(crate) fn fail_attempt(sequence: i64, reason: &'static str) -> bool {
    if !crate::planner_ledger::enabled() {
        return false;
    }
    let Some(identity) = take_launch(sequence) else {
        return false;
    };
    let mut tail = Outcome::new("error");
    tail.refusal = Some(reason.to_string());
    emit_outcome(&identity, &tail, &[(); 0][..]);
    true
}

/// Close a launched queued attempt whose custody ends without a read or a
/// commit. The terminal row carries the exact submission identity and the
/// factual disposition (`retired`) with its local reason; it has no lane rows,
/// wall or token count, so replay cannot mistake it for an observed outcome.
/// `false` means no queued attempt was pending for this sequence (already
/// closed, or the submission never produced a launch row).
pub(crate) fn retire(sequence: i64, reason: &'static str) -> bool {
    if !crate::planner_ledger::enabled() {
        return false;
    }
    let identity = LAUNCHES.with_borrow_mut(|launches| {
        if launches
            .get(&sequence)
            .is_some_and(|identity| identity.queued)
        {
            launches.remove(&sequence)
        } else {
            None
        }
    });
    let Some(identity) = identity else {
        return false;
    };
    crate::planner_ledger::event("terminal", || TerminalEvent {
        kind: identity.kind,
        decision_id: identity.decision,
        role: identity.role,
        group: identity.group,
        step: identity.step,
        round: identity.round,
        sequence: identity.sequence,
        selected_graph: &identity.selected_graph,
        executed_graph: &identity.executed_graph,
        mask: &identity.mask,
        mask_bits: identity.mask_bits,
        slots: &identity.slots,
        lengths: &identity.lengths,
        generations: &identity.generations,
        submitted: identity.mask.len(),
        attempt: identity.attempt,
        stage: identity.stage,
        queued: true,
        build: identity.build,
        disposition: "retired",
        reason,
    });
    true
}

/// A staged successor this boundary will not launch; the identity is consumed
/// so a later stage with the same sequence gets its own stage id.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fence(
    staged: StageIdentity,
    plan: &RoundPlan,
    reason: &'static str,
    planned_round: Option<&str>,
    prepared_used: bool,
    covers: Option<bool>,
    page_row_fits: Option<bool>,
    still_legal: Option<bool>,
    outcome_independent: Option<bool>,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let mask_bits = LaunchIdentity::mask_bits(&plan.submitted);
    crate::planner_ledger::event("fence", || FenceEvent {
        kind: staged.kind,
        decision_id: staged.decision,
        role: staged.role,
        group: staged.group,
        step: staged.step,
        round: staged.round,
        sequence: staged.sequence,
        stage: staged.stage,
        selected_graph: &staged.selected_graph,
        executed_graph: &staged.selected_graph,
        mask: &plan.submitted,
        mask_bits,
        slots: [],
        lengths: &plan.lengths,
        generations: [],
        submitted: plan.submitted.len(),
        reason,
        planned_round,
        prepared_used,
        covers,
        page_row_fits,
        still_legal,
        outcome_independent,
    });
}

/// A suppressed round whose exact shape cannot be retried locally; the grouped
/// path emits this before it re-plans the same lanes at width one.
pub(crate) fn retry(identity: &LaunchIdentity, prior_graph: &str, refused_lanes: &[usize]) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    crate::planner_ledger::event("retry", || RetryEvent {
        decision_id: identity.decision,
        role: identity.role,
        group: identity.group,
        step: identity.step,
        round: identity.round,
        sequence: identity.sequence,
        attempt: identity.attempt,
        prior_graph,
        refused_lanes,
    });
}

/// A lane or group was demoted from the speculative/wide arm before it could
/// execute; any staged successor is fenced by the caller.
pub(crate) fn demote(
    step: Option<u64>,
    lanes: &[i64],
    from: &'static str,
    to: &'static str,
    reason: &str,
    staged_fenced: bool,
    queued_dropped: bool,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let round = next_round();
    crate::planner_ledger::event("demote", || DemoteEvent {
        step,
        round,
        lanes,
        from,
        to,
        reason,
        staged_fenced,
        queued_dropped,
    });
}

/// The exact wall/kind the leader fed to its cost tables. `applied` is false
/// on followers and on a refused/empty round the table must not learn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cost_sample(
    source: &'static str,
    graph: Option<&str>,
    step: Option<u64>,
    lanes: usize,
    emitted: usize,
    offered: usize,
    accepted: usize,
    round_us: u64,
    kind: crate::mtp_serve::RoundKind,
    applied: bool,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let round = next_round();
    crate::planner_ledger::event("cost_sample", || CostSampleEvent {
        source,
        step,
        round,
        graph,
        lanes,
        emitted,
        offered,
        accepted,
        round_us,
        sample_kind: match kind {
            crate::mtp_serve::RoundKind::Build => "build",
            crate::mtp_serve::RoundKind::Steady => "steady",
        },
        applied,
    });
}

#[derive(serde::Serialize)]
struct PricingTraceWire {
    changed: bool,
    factor_bins: [u16; 5],
    calibration_cap_hits: usize,
    calibration_factor_reads: usize,
}

#[derive(serde::Serialize)]
struct CohortGroupWire<'a> {
    ordinal: usize,
    kind: &'static str,
    graph: Option<&'a str>,
    mask: &'a [usize],
    slots: [i64; 0],
    lengths: Option<&'a [Option<usize>]>,
    submitted: usize,
}

struct CohortGroupsSeq<'a>(&'a [CohortGroup]);

impl serde::Serialize for CohortGroupsSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for (ordinal, group) in self.0.iter().enumerate() {
            let spec = group.spec.as_ref();
            seq.serialize_element(&CohortGroupWire {
                ordinal,
                kind: match group.kind {
                    CohortKind::Dense => "dense",
                    CohortKind::Packed => "packed",
                    CohortKind::WidthOne => "width_one",
                },
                graph: spec.map(|plan| plan.named.name.as_str()),
                mask: &group.lanes,
                slots: [],
                lengths: spec.map(|plan| plan.lengths.as_slice()),
                submitted: spec.map_or(0, |plan| plan.submitted.len()),
            })?;
        }
        seq.end()
    }
}

#[derive(serde::Serialize)]
struct CohortLaneWire {
    slot: i64,
    generation: i64,
    speculable: bool,
}

struct CohortLanesSeq<'a>(&'a [CohortLane]);

impl serde::Serialize for CohortLanesSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for lane in self.0 {
            seq.serialize_element(&CohortLaneWire {
                slot: lane.slot,
                generation: lane.generation,
                speculable: lane.speculable,
            })?;
        }
        seq.end()
    }
}

#[derive(serde::Serialize)]
struct SelectedCohortEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    step: Option<u64>,
    round: u64,
    priced: bool,
    staged_next: bool,
    wide_min: usize,
    pricing_trace: Option<PricingTraceWire>,
    groups: CohortGroupsSeq<'a>,
    lanes: CohortLanesSeq<'a>,
}

/// The wide/legacy plan that entered the executor, before any group runs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn selected_cohort(
    plan: &CohortPlan,
    step: Option<u64>,
    decision: Option<u64>,
    role: Option<&'static str>,
    staged_next: bool,
    wide_min: usize,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let round = next_round();
    crate::planner_ledger::event("selected", || SelectedCohortEvent {
        kind: "cohort",
        decision_id: decision,
        role,
        step,
        round,
        priced: plan.priced,
        staged_next,
        wide_min,
        pricing_trace: plan.pricing_trace.as_ref().map(|trace| PricingTraceWire {
            changed: trace.changed,
            factor_bins: trace.factor_bins,
            calibration_cap_hits: trace.calibration.hits,
            calibration_factor_reads: trace.calibration.reads,
        }),
        groups: CohortGroupsSeq(&plan.groups),
        lanes: CohortLanesSeq(&plan.lanes),
    });
}

struct LegacySlotsSeq<'a>(&'a [CohortLane]);
impl serde::Serialize for LegacySlotsSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|lane| lane.slot))
    }
}

struct LegacyGenerationsSeq<'a>(&'a [CohortLane]);
impl serde::Serialize for LegacyGenerationsSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|lane| lane.generation))
    }
}

struct LegacySpeculableSeq<'a>(&'a [CohortLane]);
impl serde::Serialize for LegacySpeculableSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|lane| lane.speculable))
    }
}

#[derive(serde::Serialize)]
struct SelectedLegacyEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    step: Option<u64>,
    round: u64,
    legacy_kind: &'static str,
    graph: Option<&'a str>,
    mask: Option<&'a [usize]>,
    lengths: Option<&'a [Option<usize>]>,
    slots: LegacySlotsSeq<'a>,
    generations: LegacyGenerationsSeq<'a>,
    speculable: LegacySpeculableSeq<'a>,
}

/// The legacy (`< wide floor`) decision carried to the executor.
pub(crate) fn selected_legacy(round: &LegacyRound, step: Option<u64>) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let ledger_round = next_round();
    let decision = round.ledger_decision;
    crate::planner_ledger::event("selected", || SelectedLegacyEvent {
        kind: "legacy",
        decision_id: decision,
        role: decision.map(|_| "primary"),
        step,
        round: ledger_round,
        legacy_kind: match round.kind {
            LegacyKind::Dense => "dense",
            LegacyKind::Packed => "packed",
            LegacyKind::WidthOne => "width_one",
        },
        graph: round.plan.as_ref().map(|plan| plan.named.name.as_str()),
        mask: round.plan.as_ref().map(|plan| plan.submitted.as_slice()),
        lengths: round.plan.as_ref().map(|plan| plan.lengths.as_slice()),
        slots: LegacySlotsSeq(&round.lanes),
        generations: LegacyGenerationsSeq(&round.lanes),
        speculable: LegacySpeculableSeq(&round.lanes),
    });
}

#[derive(serde::Serialize)]
struct GroupedEntryWire<'a> {
    ordinal: usize,
    mask: &'a [usize],
}

struct GroupedEntriesSeq<'a>(&'a [Vec<usize>]);

impl serde::Serialize for GroupedEntriesSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for (ordinal, group) in self.0.iter().enumerate() {
            seq.serialize_element(&GroupedEntryWire {
                ordinal,
                mask: group.as_slice(),
            })?;
        }
        seq.end()
    }
}

#[derive(serde::Serialize)]
struct SelectedGroupedEvent<'a> {
    kind: &'static str,
    decision_id: Option<u64>,
    role: Option<&'static str>,
    step: Option<u64>,
    round: u64,
    width_one: bool,
    pipeline_refusal: Option<&'static str>,
    groups: GroupedEntriesSeq<'a>,
}

/// One grouped wave partition (the pre-wide path, not a wave-choice group).
pub(crate) fn selected_grouped(
    groups: &[Vec<usize>],
    step: Option<u64>,
    width_one: bool,
    pipeline_refusal: Option<&'static str>,
) {
    if !crate::planner_ledger::enabled() {
        return;
    }
    let round = next_round();
    crate::planner_ledger::event("selected", || SelectedGroupedEvent {
        kind: "grouped",
        decision_id: None,
        role: None,
        step,
        round,
        width_one,
        pipeline_refusal,
        groups: GroupedEntriesSeq(groups),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};

    fn synthetic_plan() -> RoundPlan {
        let graph = ember_core::mtp::SpecGraph::from_name("speculative1x1").unwrap();
        RoundPlan {
            named: crate::mtp_serve::NamedSpecGraph {
                name: "speculative1x1".into(),
                graph,
                device_prefix: false,
                draft_bindings: false,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
            },
            lengths: vec![Some(2)],
            submitted: vec![0],
            total_rows: 2,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        }
    }

    fn open_fixture(dir: &std::path::Path) -> crate::planner_ledger::Recording {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let sha = "1".repeat(64);
        let manifest = json!({
            "main": {"sha": "1".repeat(40)},
            "merged_tree": "2".repeat(40),
            "build": {"sha256": sha, "dirty": false, "skipped": false},
        });
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
        crate::planner_ledger::open_at(dir, 0, json!({"fixture": true}), &sha).unwrap()
    }

    fn read_rows(dir: &std::path::Path) -> Vec<Value> {
        BufReader::new(std::fs::File::open(dir.join("rank-0.jsonl")).unwrap())
            .lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect()
    }

    #[test]
    fn identical_plan_staged_twice_fences_the_first_and_reports_the_second() {
        let dir =
            std::env::temp_dir().join(format!("ember-planner-executor-{}", std::process::id()));
        let writer = open_fixture(&dir);
        let plan = synthetic_plan();
        let sequence = 41;
        let slot = 7;
        let generation = 3;
        let first = stage(
            "spec",
            &plan,
            sequence,
            Some(9),
            Some("primary"),
            None,
            Some(5),
            next_round(),
            slot,
            generation,
            false,
            2,
            3,
            true,
        )
        .unwrap();
        fence(
            first,
            &plan,
            "plan_changed",
            Some("other"),
            false,
            Some(true),
            Some(true),
            Some(true),
            Some(true),
        );
        let second = stage(
            "spec",
            &plan,
            sequence,
            Some(9),
            Some("primary"),
            None,
            Some(5),
            next_round(),
            slot,
            generation,
            false,
            2,
            3,
            true,
        )
        .unwrap();
        let identity = launch_from_stage_single(
            second, &plan, sequence, slot, generation, 2, false, 2, 3, true,
        )
        .unwrap();
        let mut tail = Outcome::new("success");
        tail.committed = 1;
        tail.leader_wall_us = Some(11);
        tail.leader_kind = Some("steady");
        tail.wall.round_us = 11;
        single_outcome(
            &identity,
            3,
            2,
            4,
            Some(&[0.5, 0.25]),
            Some(&[0.5, f32::from_bits(0x7fc0_0042)]),
            Some(false),
            None,
            tail,
        );
        writer.finish().unwrap();
        let rows = read_rows(&dir);
        let stages: Vec<_> = rows.iter().filter(|row| row["kind"] == "stage").collect();
        let fences: Vec<_> = rows.iter().filter(|row| row["kind"] == "fence").collect();
        assert_eq!(stages.len(), 2);
        assert_eq!(fences.len(), 1);
        assert_eq!(fences[0]["data"]["sequence"], 41);
        assert_eq!(stages[0]["data"]["stage"], 1);
        assert_eq!(stages[1]["data"]["stage"], 2);
        let outcome = rows
            .iter()
            .find(|row| row["kind"] == "outcome")
            .expect("the second launch committed");
        assert_eq!(outcome["data"]["attempt"], 1);
        assert_eq!(outcome["data"]["leader_wall_us"], 11);
        assert_eq!(outcome["data"]["lanes"][0]["emitted"], 4);
        assert_eq!(outcome["data"]["lanes"][0]["accepted"], 2);
        assert_eq!(outcome["data"]["lanes"][0]["confidence_present"], true);
        assert_eq!(
            outcome["data"]["lanes"][0]["survival_bits"][1],
            0x7fc0_0042u32
        );
        assert_eq!(outcome["data"]["lanes"][0]["survival_valid"], false);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_launch_gets_one_error_outcome_with_no_lane_yields() {
        let dir = std::env::temp_dir().join(format!(
            "ember-planner-executor-error-{}",
            std::process::id()
        ));
        let writer = open_fixture(&dir);
        let plan = synthetic_plan();
        let identity = launch_single(&plan, 77, next_round(), 4, 9, 2, false, 1, 2)
            .expect("the fixture ledger is active");
        assert!(fail_attempt(77, "read_failed"));
        assert!(
            !fail_attempt(77, "read_failed"),
            "the attempt is terminal once"
        );
        writer.finish().unwrap();
        let rows = read_rows(&dir);
        assert_eq!(rows.iter().filter(|row| row["kind"] == "launch").count(), 1);
        let outcomes: Vec<_> = rows.iter().filter(|row| row["kind"] == "outcome").collect();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0]["data"]["attempt"], identity.attempt);
        assert_eq!(outcomes[0]["data"]["result"], "error");
        assert_eq!(outcomes[0]["data"]["refusal"], "read_failed");
        assert_eq!(outcomes[0]["data"]["leader_wall_us"], Value::Null);
        assert_eq!(outcomes[0]["data"]["lanes"], json!([]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_retired_queued_attempt_gets_one_terminal_without_observed_yield() {
        let dir = std::env::temp_dir().join(format!(
            "ember-planner-executor-retired-{}",
            std::process::id()
        ));
        let writer = open_fixture(&dir);
        let plan = synthetic_plan();
        let staged = stage(
            "spec",
            &plan,
            41,
            Some(9),
            Some("primary"),
            None,
            Some(5),
            next_round(),
            7,
            3,
            false,
            2,
            3,
            true,
        )
        .unwrap();
        let identity =
            launch_from_stage_single(staged, &plan, 41, 7, 3, 2, false, 2, 3, true).unwrap();
        assert!(retire(41, "lane_ended"));
        assert!(!retire(41, "lane_ended"), "the attempt is terminal once");
        writer.finish().unwrap();
        let rows = read_rows(&dir);
        let launches: Vec<_> = rows.iter().filter(|row| row["kind"] == "launch").collect();
        let terminals: Vec<_> = rows
            .iter()
            .filter(|row| row["kind"] == "terminal")
            .collect();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0]["data"]["queued"], true);
        assert_eq!(terminals.len(), 1);
        let terminal = &terminals[0]["data"];
        assert_eq!(terminal["attempt"], identity.attempt);
        assert_eq!(terminal["disposition"], "retired");
        assert_eq!(terminal["reason"], "lane_ended");
        assert_eq!(terminal["queued"], true);
        for key in ["lanes", "result", "committed", "wall", "refusal"] {
            assert!(
                terminal.get(key).is_none(),
                "a retirement carries no {key}: {terminal}"
            );
        }
        for key in [
            "kind",
            "sequence",
            "decision_id",
            "role",
            "group",
            "stage",
            "step",
            "round",
            "selected_graph",
            "executed_graph",
            "mask",
            "mask_bits",
            "lengths",
            "slots",
            "generations",
            "submitted",
            "build",
        ] {
            assert_eq!(terminal[key], launches[0]["data"][key], "identity {key}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_retirement_does_not_close_a_non_queued_launch() {
        let dir = std::env::temp_dir().join(format!(
            "ember-planner-executor-live-{}",
            std::process::id()
        ));
        let writer = open_fixture(&dir);
        let plan = synthetic_plan();
        let identity = launch_single(&plan, 77, next_round(), 4, 9, 2, false, 1, 2)
            .expect("the fixture ledger is active");
        assert!(!retire(77, "lane_ended"));
        writer.finish().unwrap();
        let rows = read_rows(&dir);
        assert_eq!(rows.iter().filter(|row| row["kind"] == "launch").count(), 1);
        assert_eq!(
            rows.iter().filter(|row| row["kind"] == "terminal").count(),
            0
        );
        assert_eq!(
            rows.iter().find(|row| row["kind"] == "launch").unwrap()["data"]["attempt"],
            identity.attempt
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn zero_dom_emitters_preserve_key_order_and_handle_over_64_lanes() {
        let dir = std::env::temp_dir().join(format!(
            "ember-planner-executor-zerodom-{}",
            std::process::id()
        ));
        reset_segment_state();
        let writer = open_fixture(&dir);

        // 68 lanes exercises the heap fallback past the 64-lane stack array in
        // `SpecRows`, plus duplicate mask entries to confirm first-position match.
        let n_lanes = 68usize;
        let live_lanes: Vec<Live> = (0..n_lanes)
            .map(|i| {
                let (conn, _peer) = crate::serve::tests::deferred_pair();
                let mut lane = crate::serve::tests::test_live(conn);
                lane.slot = i as i64;
                lane.resume.generation = 200 + i as i64;
                lane
            })
            .collect();
        let group_live_refs: Vec<&Live> = live_lanes.iter().collect();
        let mut plan = synthetic_plan();
        plan.submitted = vec![0, 5, 65, 5]; // duplicate 5 must resolve to sub_row 1
        plan.lengths = (0..n_lanes)
            .map(|i| matches!(i, 0 | 5 | 65).then_some(3))
            .collect();

        let cohort_lanes: Vec<CohortLane> = (0..3)
            .map(|i| CohortLane {
                slot: i as i64,
                generation: 200 + i as i64,
                speculable: i != 2,
            })
            .collect();
        let cohort_plan = CohortPlan {
            lanes: cohort_lanes.clone(),
            groups: vec![
                CohortGroup {
                    kind: CohortKind::Packed,
                    lanes: vec![0, 1],
                    spec: Some(plan.clone()),
                },
                CohortGroup {
                    kind: CohortKind::Dense,
                    lanes: vec![2],
                    spec: None,
                },
            ],
            priced: true,
            pricing_trace: Some(PricingTrace {
                changed: false,
                factor_bins: [1, 2, 3, 4, 5],
                calibration: crate::mtp_serve::crowded::FactorCounts { hits: 2, reads: 10 },
            }),
            device_window: false,
        };
        selected_cohort(&cohort_plan, Some(7), Some(99), Some("primary"), true, 4);
        selected_legacy(
            &LegacyRound {
                lanes: cohort_lanes,
                kind: LegacyKind::WidthOne,
                plan: Some(plan.clone()),
                ledger_decision: Some(99),
            },
            Some(7),
        );
        selected_grouped(&[vec![0, 1], vec![2]], Some(7), true, Some("budget"));

        let staged = stage(
            "spec",
            &plan,
            10,
            Some(99),
            Some("primary"),
            Some(0),
            Some(7),
            next_round(),
            0,
            200,
            false,
            1,
            2,
            true,
        )
        .unwrap();
        let identity = launch(
            "spec",
            &plan,
            "speculative1x1",
            10,
            Some(staged.stage),
            Some(99),
            Some("primary"),
            Some(0),
            Some(7),
            next_round(),
            &group_live_refs,
            false,
            1,
            2,
            false,
        )
        .unwrap();
        let commits: Vec<crate::mtp_batch::LaneCommit> = (0..n_lanes)
            .map(|i| {
                if i == 5 {
                    crate::mtp_batch::LaneCommit::Refused(crate::mtp_batch::WaveRefusal::Plan {
                        lane: Some(i),
                        detail: "refused".into(),
                    })
                } else if i == 0 || i == 65 {
                    crate::mtp_batch::LaneCommit::Committed(crate::mtp_serve::CommitOutcome {
                        width: 3,
                        publish: ember_core::mtp::Publish {
                            published: vec![11, 12],
                            published_usage: vec![1, 2],
                            pending: Some(13),
                            offered: 2,
                            accepted: 1,
                            copy_mask: 0,
                            usage: 2,
                            end: None,
                            cause: ember_core::mtp::CommitCause::Continuing,
                            device_emitted: 2,
                        },
                        snapshot_point: 0,
                        published_tokens: 2,
                        round_tokens: 2,
                    })
                } else {
                    crate::mtp_batch::LaneCommit::Idle
                }
            })
            .collect();
        let confidence_rows = vec![
            vec![0.9f32, 0.8],
            vec![0.5f32, 0.4],
            vec![0.7f32, 0.6],
            vec![0.1f32, 0.2],
        ];
        let mut survival_rows = vec![vec![0.9f32, 0.7, 0.5]; n_lanes];
        survival_rows[65] = vec![0.85, 0.65, 0.45];
        let mut tail = Outcome::new("success");
        tail.committed = 2;
        tail.leader_wall_us = Some(555);
        tail.leader_kind = Some("steady");
        spec_outcome(
            &identity,
            &live_lanes,
            &commits,
            Some(&confidence_rows),
            Some(&survival_rows),
            tail.clone(),
        );
        let d_id = launch_dense(
            "decode1",
            11,
            Some(7),
            next_round(),
            &group_live_refs[..2],
            false,
            1,
            2,
            3,
            4,
            false,
        )
        .unwrap();
        dense_outcome(&d_id, &[1, 1], &[true, false], tail);
        retry(&identity, "speculative1x1", &[5]);
        demote(Some(7), &[5], "spec", "dense", "cap", false, false);
        cost_sample(
            "wave",
            Some("speculative1x1"),
            Some(7),
            2,
            4,
            4,
            2,
            555,
            crate::mtp_serve::RoundKind::Build,
            true,
        );
        writer.finish().unwrap();

        let rows = read_rows(&dir);
        let spec_out = rows
            .iter()
            .find(|row| row["kind"] == "outcome" && row["data"]["kind"] == "spec")
            .expect("spec outcome row");
        // Confirm exact key order of `outcome` object (`preserve_order`).
        let outcome_keys: Vec<&str> = spec_out["data"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            outcome_keys,
            vec![
                "kind",
                "decision_id",
                "role",
                "group",
                "step",
                "round",
                "sequence",
                "selected_graph",
                "executed_graph",
                "mask",
                "mask_bits",
                "slots",
                "lengths",
                "generations",
                "submitted",
                "attempt",
                "stage",
                "retried",
                "result",
                "refusal",
                "confidence_error",
                "survival_error",
                "wall",
                "leader_wall_us",
                "leader_kind",
                "committed",
                "build",
                "lanes",
            ]
        );
        let lanes = spec_out["data"]["lanes"].as_array().unwrap();
        assert_eq!(lanes.len(), n_lanes);
        // Row 5 appears twice in `submitted` ([0, 5, 65, 5]); must bind to
        // first submission row (index 1 -> [0.5, 0.4]), not index 3.
        assert_eq!(lanes[5]["masked"], true);
        assert_eq!(lanes[5]["refusal"], "lane_refused");
        assert_eq!(
            lanes[5]["confidence_bits"],
            json!([0.5f32.to_bits(), 0.4f32.to_bits()])
        );
        // Row 65 (> 64 stack limit) must resolve to submission row 2.
        assert_eq!(lanes[65]["masked"], true);
        assert_eq!(lanes[65]["emitted"], 2);
        assert_eq!(
            lanes[65]["confidence_bits"],
            json!([0.7f32.to_bits(), 0.6f32.to_bits()])
        );
        assert_eq!(
            lanes[65]["survival_bits"],
            json!([0.85f32.to_bits(), 0.65f32.to_bits(), 0.45f32.to_bits()])
        );
        assert_eq!(lanes[66]["masked"], false);
        assert_eq!(lanes[66]["confidence_present"], false);
        // `submitted` = [0, 5, 65, 5] must preserve bit 65 in word 1 (`1 << 1 = 2`).
        assert_eq!(
            spec_out["data"]["mask_bits"],
            json!([33u64, 2u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64])
        );

        let dense_out = rows
            .iter()
            .find(|row| row["kind"] == "outcome" && row["data"]["kind"] == "dense")
            .expect("dense outcome row");
        // Dense launch had 2 lanes (< 64), so `mask_bits` stays a legacy plain u64.
        assert_eq!(dense_out["data"]["mask_bits"], json!(3u64));
        assert_eq!(dense_out["data"]["lanes"][0]["emitted"], 1);
        assert_eq!(dense_out["data"]["lanes"][1]["emitted"], Value::Null);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn launch_mask_bits_preserves_all_512_lanes_without_dropping_high_bits() {
        let positions = vec![0usize, 63, 64, 128, 255, 256, 511];
        let mask = LaunchIdentity::mask_bits(&positions);
        assert_eq!(mask.iter_ones().collect::<Vec<_>>(), positions);
        assert!(!mask.fits_u64());
        let json = serde_json::to_value(mask).unwrap();
        assert_eq!(
            json,
            json!([
                1u64 | (1u64 << 63),
                1u64,
                1u64,
                1u64 << 63,
                1u64,
                0u64,
                0u64,
                1u64 << 63
            ])
        );
        assert_eq!(serde_json::from_value::<LaneMask>(json).unwrap(), mask);

        let low = LaunchIdentity::mask_bits(&[0, 63]);
        assert!(low.fits_u64());
        assert_eq!(
            serde_json::to_value(low).unwrap(),
            json!(1u64 | (1u64 << 63))
        );
    }
}
