//! SIM4's targeted C32 wide-cohort rehearsal: one real carried full-wave group,
//! the real launch gate and the production per-lane transaction, with the
//! device completion row replaced by a scripted one.
//!
//! The catalogue is the real Wave-6 DSV41 graph set extracted from HF revision
//! `72a332e7` (`fixtures/mtp-catalogue-72a332e7.txt`); the boot cap, the
//! production `Serving::wide_cohort_plan`, the launch gate and
//! `mtp_batch::run_wave_with_plan` are the serving paths. This is a host-plane
//! proof only: there is no `Session`, no device launch and no device completion
//! row. A synthetic row is deliberately **pending-only** (one emitted token,
//! zero accepted drafts), because a CPU rehearsal cannot claim the captured
//! 32x8 program verified rows it never ran.
//!
//! The seam is enabled only on the dedicated F1 front:
//!
//! ```sh
//! SIM4_REHEARSE_F1=1 EMBER_TRACE_ROUND=1 \
//!   tools/gpu-run/run.sh tools/gpu-run/examples/f1-wide-c32-cpu.json --rehearse
//! ```
//!
//! The external cell reads `<boot>/server.log`; the front itself does not keep
//! a process-global line capture.

use anyhow::{bail, Context, Result};

use crate::mtp_batch::{run_wave_with_plan, LaneCommit};
use crate::mtp_serve::{
    seeded_dense_fallback, DenseFallbackPolicy, RoundPlan, ServingLane, SpecSampler,
    SpeculativeCatalog, VerificationPolicy, REQUIRED_INPUTS, SPECULATIVE_KIND,
};
use crate::serve::mtp::CohortPlan;
use crate::serve::{DecodeWave, Live, RoundArm, RoundSpan, Serving};
use ember_core::completion::RecordLayout;
use ember_core::contract::{
    CacheContract, ContractInput, FrontendContract, GraphContract, ModelContract, PageTableView,
    VisionCapacity, SPECULATIVE_PREFIX_LIMIT, SPECULATIVE_PREFIX_LIMIT_BUFFER,
};
use ember_core::mtp::{Record, SpecGraph};

const CATALOGUE: &str = include_str!("../../../../../fixtures/mtp-catalogue-72a332e7.txt");
const LANES: usize = 32;

/// The catalogue, policy and resolved boot cap the F1 rehearsal front installs
/// on every rank. The measured tables stay empty: the planner sees the same
/// cold package a real boot does. The rehearsal is not a cost measurement.
#[derive(Clone, Debug)]
pub(crate) struct SimWideSpec {
    pub(crate) catalogue: SpeculativeCatalog,
    pub(crate) policy: VerificationPolicy,
    pub(crate) costs: DenseFallbackPolicy,
}

impl SimWideSpec {
    pub(crate) fn rehearsal() -> Self {
        // Simulate the qualified verifier as well as the signed graph shapes.
        // This host-only fixture does not detect a device verifier.
        let catalogue = catalogue().with_sampler(SpecSampler::VocabularyUnfiltered);
        let policy = VerificationPolicy {
            draft_tokens: 7,
            adaptive: true,
            max_verification_tokens: 128,
            alpha: 0.6,
        };
        let (costs, _) = seeded_dense_fallback(&policy, Some(&catalogue));
        Self {
            catalogue,
            policy,
            costs,
        }
    }

    pub(crate) fn install(&self, serving: &mut Serving) {
        serving.mtp = true;
        serving.mtp_catalog = Some(self.catalogue.clone());
        serving.mtp_policy = self.policy;
        serving.mtp_costs = self.costs.clone();
        let rounds = crate::mtp_serve::RoundCosts::new();
        serving.mtp_round_costs = rounds.clone();
        serving.measured_round_costs = rounds;
        // The F1 device files boot the shipped default; price and trace the
        // same cover here rather than the batched template pin.
        serving.decode_wave = DecodeWave::Cover;
        serving.prefill_split = 0;
    }
}

/// The extracted speculative names as an ABI-6-shaped package contract. The
/// eight bindings are the production upstream ABI-6 packed set; `classify` is
/// the same package gate a signed boot runs.
fn catalogue() -> SpeculativeCatalog {
    let graphs = CATALOGUE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter(|name| SpecGraph::from_name(name).is_some())
        .map(|name| {
            let graph = SpecGraph::from_name(name).expect("the fixture name parses");
            GraphContract {
                name: name.to_string(),
                kind: SPECULATIVE_KIND,
                state_rows_per_request: if graph.width > 1 { 8 } else { 1 },
                draft_cursor_lag: Some(0),
                pending_token: None,
                inputs: abi6_inputs(),
            }
        })
        .collect();
    let model = ModelContract {
        version: 6,
        vocabulary: 248_320,
        vision: VisionCapacity::default(),
        cache: CacheContract {
            page_tokens: 128,
            page_tables: vec![PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: FrontendContract::default(),
        audio: None,
        graphs,
    };
    match SpeculativeCatalog::classify(&model) {
        crate::mtp_serve::PackageEligibility::Eligible(catalogue) => catalogue,
        other => panic!("the extracted ABI-6 catalogue must be eligible, got {other:?}"),
    }
}

fn abi6_inputs() -> Vec<ContractInput> {
    let mut inputs: Vec<ContractInput> = REQUIRED_INPUTS
        .iter()
        .filter(|required| {
            matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29) || required.buffer == "page_tables"
        })
        .map(|required| ContractInput {
            name: required.buffer.to_string(),
            source: required.source,
            indexing: required.indexing,
            value_offset: 0,
            padding: required.padding,
            tensor: None,
        })
        .collect();
    inputs.push(ContractInput {
        name: SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        source: SPECULATIVE_PREFIX_LIMIT,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    inputs
}

/// Consume the production carried wide plan. The F1 family emits exactly one
/// full-wave group; anything else is a typed error rather than a local
/// re-partition and never silently falls back to a dense step.
pub(crate) fn decode_spec_replay(
    serving: &mut Serving,
    live: &mut Vec<Live>,
    trace_step: i64,
) -> Option<Result<Vec<Live>>> {
    // A package with no dense decode graphs has no scripted-dense fallback:
    // its carried legacy speculative round is the only executable decision,
    // so the replay runs it whatever the fixture's wave family.
    if !serving.dense_decode {
        if let Some(legacy) = serving.legacy_round.take() {
            let Some(exact) = legacy.plan.as_ref() else {
                return Some(Err(anyhow::anyhow!(
                    "a package with no dense decode graphs carried a dense legacy round"
                )));
            };
            if !legacy.matches(live) {
                return Some(Err(anyhow::anyhow!(
                    "the carried legacy round no longer matches the live wave"
                )));
            }
            return Some(serving.replay_exact_round(live, trace_step, exact));
        }
    }
    // Only the dedicated F1 CPU front installs the wide family. The historical
    // wide/replay fixtures keep `wide_cohort=false` and must reach the real
    // production executor (or the plain scripted-dense replay).
    if !serving.mtp_costs.wide_cohort {
        return None;
    }
    if let Some(plan) = serving.wide_round.take() {
        return Some(serving.replay_full_wave_group(live, trace_step, &plan));
    }
    if let Some(plan) = serving.spec_round.take() {
        return Some(serving.replay_one_plan(live, trace_step, &plan));
    }
    None
}

/// Run the width-one cover a package with no dense decode graphs steps a
/// would-be-dense wave on (`Serving::decode_width_one_cover`). The cover is
/// one unpriced group whose rows are every sidecar lane.
pub(crate) fn replay_width_one_cover(
    serving: &mut Serving,
    live: &mut Vec<Live>,
    trace_step: i64,
    plan: &CohortPlan,
) -> Result<Vec<Live>> {
    serving.replay_full_wave_group(live, trace_step, plan)
}

impl Serving {
    fn replay_one_plan(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        plan: &RoundPlan,
    ) -> Result<Vec<Live>> {
        if live.len() != 1 || plan.lengths.len() != 1 {
            bail!(
                "the F1 lone-lane round has {} lane(s) and {} length row(s)",
                live.len(),
                plan.lengths.len()
            );
        }
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        let mut lanes: Vec<ServingLane> = live
            .iter()
            .map(|lane| {
                lane.mtp
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("the lone lane has no sidecar"))
            })
            .collect::<Result<_>>()?;
        let slots: Vec<usize> = live
            .iter()
            .map(|lane| usize::try_from(lane.slot).context("lone lane slot"))
            .collect::<Result<_>>()?;
        let prior = self.spec_forecast_prior(1);
        for lane in &mut lanes {
            lane.seed_forecast(prior, lane.lane.generated as u32);
        }
        let this: &Serving = self;
        let (commits, _timings) =
            run_wave_with_plan(&mut lanes, &slots, plan, |plan, wave_lanes| {
                let records = pending_only_table(plan, wave_lanes, &slots);
                this.launch(0, &plan.named.name)?;
                Ok(records)
            })?;
        self.note_round_graph(&plan.named.name, RoundArm::Spec);
        let mut done = Vec::new();
        for (row, (lane, commit)) in live.iter_mut().zip(commits.iter()).enumerate() {
            match commit {
                LaneCommit::Committed(outcome) => {
                    if self.is_leader() {
                        self.mtp_acceptance = lanes[row].acceptance;
                    }
                    let generated_after =
                        u32::try_from(lanes[row].lane.generated).unwrap_or(u32::MAX);
                    lanes[row].observe_round(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.publish.device_emitted > outcome.publish.accepted,
                        generated_after,
                        None,
                    );
                    lanes[row].skipped = 0;
                    lane.mtp = Some(lanes[row].clone());
                    self.note_round_lane(
                        lane,
                        RoundArm::Spec,
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.round_tokens,
                        None,
                    );
                    self.apply_mtp_commit(lane, outcome, trace_step, &plan.named.name, false)?;
                }
                LaneCommit::Idle => {
                    lanes[row].skipped = lanes[row].skipped.saturating_add(1);
                    lane.mtp = Some(lanes[row].clone());
                }
                LaneCommit::Refused(refusal) => {
                    bail!(
                        "the F1 rehearsal's lone {} row was refused: {refusal:?}",
                        plan.named.name
                    );
                }
            }
        }
        let mut keep = Vec::new();
        for lane in std::mem::take(live) {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        Ok(done)
    }

    fn replay_full_wave_group(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        plan: &CohortPlan,
    ) -> Result<Vec<Live>> {
        if plan.groups.len() != 1
            || plan.groups[0].lanes.len() != live.len()
            || plan.groups[0].spec.is_none()
        {
            bail!(
                "the F1 rehearsal expected one carried full-wave speculative group, got {} group(s)",
                plan.groups.len()
            );
        }
        if !plan.matches(live) {
            bail!("the carried F1 wide plan no longer matches the live wave");
        }
        let exact = plan.groups[0]
            .spec
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the full-wave group lost its exact plan"))?;
        let done = self.replay_exact_round(live, trace_step, exact)?;
        if plan.priced {
            self.note_wide_dispatch(plan);
        }
        Ok(done)
    }

    /// One exact speculative round over every live lane, through the real
    /// gate and the production commit, with a pending-only completion table.
    fn replay_exact_round(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        exact: &RoundPlan,
    ) -> Result<Vec<Live>> {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        let mut lanes: Vec<ServingLane> = live
            .iter()
            .map(|lane| {
                lane.mtp
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("a dense lane entered the F1 wide group"))
            })
            .collect::<Result<_>>()?;
        let slots: Vec<usize> = live
            .iter()
            .map(|lane| {
                usize::try_from(lane.slot)
                    .with_context(|| format!("speculative lane has negative slot {}", lane.slot))
            })
            .collect::<Result<_>>()?;
        let prior = self.spec_forecast_prior(lanes.len());
        for lane in &mut lanes {
            lane.seed_forecast(prior, lane.lane.generated as u32);
        }
        let this: &Serving = self;
        // The replay has no device: the gated launch is the round's
        // completion, so the round account cuts at its return.
        let (commits, _timings) =
            run_wave_with_plan(&mut lanes, &slots, exact, |plan, wave_lanes| {
                let records = pending_only_table(plan, wave_lanes, &slots);
                this.acct(RoundSpan::Launch);
                this.launch(0, &plan.named.name)?;
                this.acct_cut(RoundSpan::Commit);
                Ok(records)
            })?;
        // The previous round's deferred writes, rendered and handed off after
        // this round's launch and before its commits, the order
        // `stage_spec_wave` makes them in.
        self.hand_off_publications(live)?;
        self.acct(RoundSpan::Learn);
        self.note_round_graph(&exact.named.name, RoundArm::Spec);
        let mut tokens = 0;
        let mut done = Vec::new();
        let mut keep = Vec::new();
        for (row, (live, commit)) in live.iter_mut().zip(commits.iter()).enumerate() {
            match commit {
                LaneCommit::Committed(outcome) => {
                    if self.is_leader() {
                        self.mtp_acceptance = lanes[row].acceptance;
                    }
                    let generated_after =
                        u32::try_from(lanes[row].lane.generated).unwrap_or(u32::MAX);
                    lanes[row].observe_round(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.publish.device_emitted > outcome.publish.accepted,
                        generated_after,
                        None,
                    );
                    lanes[row].skipped = 0;
                    live.mtp = Some(lanes[row].clone());
                    self.note_round_lane(
                        live,
                        RoundArm::Spec,
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.round_tokens,
                        None,
                    );
                    tokens += outcome.round_tokens;
                    let span = self.acct(RoundSpan::Publish);
                    self.apply_mtp_commit(live, outcome, trace_step, &exact.named.name, true)?;
                    self.acct(span);
                }
                LaneCommit::Idle => {
                    lanes[row].skipped = lanes[row].skipped.saturating_add(1);
                    live.mtp = Some(lanes[row].clone());
                }
                LaneCommit::Refused(refusal) => {
                    bail!(
                        "the F1 rehearsal's synthetic {} row was refused: {refusal:?}",
                        exact.named.name
                    );
                }
            }
        }
        self.acct(RoundSpan::Record);
        for lane in std::mem::take(live) {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        if self.step_log.is_some() {
            let rec = crate::profile::StepRec {
                lanes: commits.len(),
                tokens,
                account: self.acct_cycle(),
                ..crate::profile::StepRec::default()
            }
            .close();
            if let Some(log) = self.step_log.as_mut() {
                log.record(&rec);
            }
        }
        self.acct_leave();
        Ok(done)
    }

    /// Execute one lockstep DP-EP speculative round in CPU SIM4 replay through
    /// the real `LaunchGate` (`self.launch`) and real `mtp_batch` commit path.
    ///
    /// When `exact.named.graph.width > 1`, each submitted lane commits up to
    /// `min(len, 3, remaining)` tokens (`1 + accepted` drafts) so DP-EP MTP
    /// acceptance tests exercise real multi-token speculative verification,
    /// acceptance profile updates, and step-count reduction.
    pub(crate) fn replay_dp_ep_spec_round(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        exact: &RoundPlan,
    ) -> Result<Vec<Live>> {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        let mut lanes: Vec<ServingLane> = live
            .iter()
            .map(|lane| {
                lane.mtp
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("a dense lane entered a DP-EP speculative step"))
            })
            .collect::<Result<_>>()?;
        let slots: Vec<usize> = live
            .iter()
            .map(|lane| {
                usize::try_from(lane.slot)
                    .with_context(|| format!("speculative lane has negative slot {}", lane.slot))
            })
            .collect::<Result<_>>()?;
        let prior = self.spec_forecast_prior(lanes.len());
        for lane in &mut lanes {
            lane.seed_forecast(prior, lane.lane.generated as u32);
        }
        let this: &Serving = self;
        let (commits, _timings) =
            run_wave_with_plan(&mut lanes, &slots, exact, |plan, wave_lanes| {
                let records = dp_ep_spec_replay_table(plan, wave_lanes, &slots);
                this.launch(0, &plan.named.name)?;
                Ok(records)
            })?;
        self.hand_off_publications(live)?;
        self.note_round_graph(&exact.named.name, RoundArm::Spec);
        let mut done = Vec::new();
        let mut keep = Vec::new();
        for (row, (mut lane, commit)) in std::mem::take(live).into_iter().zip(commits).enumerate() {
            match commit {
                LaneCommit::Committed(outcome) => {
                    if self.is_leader() {
                        self.mtp_acceptance = lanes[row].acceptance;
                    }
                    let generated_after =
                        u32::try_from(lanes[row].lane.generated).unwrap_or(u32::MAX);
                    lanes[row].observe_round(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.publish.device_emitted > outcome.publish.accepted,
                        generated_after,
                        None,
                    );
                    lanes[row].skipped = 0;
                    lane.mtp = Some(lanes[row].clone());
                    self.note_round_lane(
                        &lane,
                        RoundArm::Spec,
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.round_tokens,
                        None,
                    );
                    self.apply_mtp_commit(
                        &mut lane,
                        &outcome,
                        trace_step,
                        &exact.named.name,
                        false,
                    )?;
                }
                LaneCommit::Idle => {
                    lanes[row].skipped = lanes[row].skipped.saturating_add(1);
                    lane.mtp = Some(lanes[row].clone());
                }
                LaneCommit::Refused(refusal) => {
                    bail!(
                        "DP-EP speculative replay {} row was refused: {refusal:?}",
                        exact.named.name
                    );
                }
            }
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        Ok(done)
    }
}

/// Deterministic multi-token ABI-4 completion table for CPU DP-EP MTP replay.
///
/// For draft-bearing graphs (`width > 1`), commits `min(planned_len, 3, remaining)`
/// tokens per lane (`offered = planned_len - 1`, `accepted = emitted - 1`);
/// for width-1 continuations, emits 1 guaranteed target token (`offered = 0`).
fn dp_ep_spec_replay_table(
    plan: &RoundPlan,
    lanes: &[ServingLane],
    slots: &[usize],
) -> (RecordLayout, usize, Vec<u8>, Vec<i64>) {
    let max_slot = plan
        .submitted
        .iter()
        .filter_map(|&index| slots.get(index).copied())
        .max()
        .unwrap_or(0);
    let layout = RecordLayout::from_shape(&[2, max_slot as u64 + 1, 24])
        .expect("DP-EP spec replay completion layout");
    let mut table = vec![0u8; layout.table_bytes()];
    let mut pending = vec![-1i64; lanes.len()];
    for &index in &plan.submitted {
        let lane = &lanes[index];
        let slot = slots[index];
        let planned_len = plan
            .lengths
            .get(index)
            .copied()
            .flatten()
            .unwrap_or(1)
            .max(1);
        let remaining = lane
            .limits
            .max_new_tokens
            .saturating_sub(lane.lane.generated)
            .max(1);
        let offered = planned_len.saturating_sub(1);
        let emitted = if plan.named.graph.width > 1 && offered > 0 {
            planned_len.min(3).min(remaining).max(1)
        } else {
            1
        };
        let accepted = emitted.saturating_sub(1);
        let consumed = lane.lane.consumed.saturating_add(emitted);
        let generated = lane.lane.generated.saturating_add(emitted);
        let cursor = match lane.limits.lag_tokens {
            Some(lag) => consumed.saturating_sub(lag) as i64,
            None => -1,
        };
        let toks: Vec<i64> = (0..emitted)
            .map(|k| {
                i64::from(super::sim_token(
                    i64::try_from(slot).unwrap_or(0),
                    lane.lane.generated + k,
                ))
            })
            .collect();
        let last_tok = *toks.last().unwrap_or(&toks[0]);
        let record = Record {
            generation: lane.lane.generation,
            sequence: lane.lane.last_sequence.unwrap_or(0).saturating_add(1),
            consumed: i64::try_from(consumed).unwrap_or(i64::MAX),
            generated: i64::try_from(generated).unwrap_or(i64::MAX),
            sampled: last_tok,
            status: if emitted >= remaining { 2 } else { 1 },
            error: 0,
            emitted,
            offered,
            accepted,
            copy_mask: 0,
            draft_cursor: cursor,
            width: plan.named.graph.width,
            tokens: ember_core::mtp::padded_tokens(ember_core::mtp::ABI4_RECORD_TOKENS, &toks),
        };
        let offset = layout
            .row_offset(0, slot)
            .expect("DP-EP spec replay physical slot is inside table");
        let mut words = [0i64; 24];
        words[0] = record.generation;
        words[1] = record.sequence;
        words[2] = record.consumed;
        words[3] = record.generated;
        words[4] = record.sampled;
        words[5] = record.status;
        words[6] = record.error;
        words[8] = record.emitted as i64;
        words[9] = record.offered as i64;
        words[10] = record.accepted as i64;
        words[11] = i64::from(record.copy_mask);
        words[12] = -1;
        words[13] = record.draft_cursor;
        words[15] = record.width as i64;
        words[16..24].copy_from_slice(&record.tokens[..8]);
        for (word, value) in words.iter().enumerate() {
            let at = offset + word * 8;
            table[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        pending[index] = record.sampled;
    }
    (layout, 0, table, pending)
}

/// A pending-only completion table: every submitted lane emits the guaranteed
/// target token and zero drafts. The plan's length is a legal ceiling, not a
/// claim that the CPU ran its verification rows.
fn pending_only_table(
    plan: &RoundPlan,
    lanes: &[ServingLane],
    slots: &[usize],
) -> (RecordLayout, usize, Vec<u8>, Vec<i64>) {
    let max_slot = plan
        .submitted
        .iter()
        .filter_map(|&index| slots.get(index).copied())
        .max()
        .unwrap_or(LANES.saturating_sub(1));
    let layout = RecordLayout::from_shape(&[2, max_slot as u64 + 1, 24])
        .expect("the F1 rehearsal completion layout");
    let mut table = vec![0u8; layout.table_bytes()];
    let mut pending = vec![-1i64; lanes.len()];
    for &index in &plan.submitted {
        let lane = &lanes[index];
        let slot = slots[index];
        let remaining = lane
            .limits
            .max_new_tokens
            .saturating_sub(lane.lane.generated)
            .max(1);
        let consumed = lane.lane.consumed.saturating_add(1);
        let generated = lane.lane.generated.saturating_add(1);
        let cursor = match lane.limits.lag_tokens {
            Some(lag) => consumed.saturating_sub(lag) as i64,
            None => -1,
        };
        let first = i64::from(super::sim_token(
            i64::try_from(slot).unwrap_or(0),
            lane.lane.generated,
        ));
        let record = Record {
            generation: lane.lane.generation,
            sequence: lane.lane.last_sequence.unwrap_or(0).saturating_add(1),
            consumed: i64::try_from(consumed).unwrap_or(i64::MAX),
            generated: i64::try_from(generated).unwrap_or(i64::MAX),
            sampled: first,
            status: if remaining == 1 { 2 } else { 1 },
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: cursor,
            width: plan.named.graph.width,
            tokens: ember_core::mtp::padded_tokens(ember_core::mtp::ABI4_RECORD_TOKENS, &[first]),
        };
        let offset = layout
            .row_offset(0, slot)
            .expect("the F1 rehearsal physical slot is inside the table");
        let mut words = [0i64; 24];
        words[0] = record.generation;
        words[1] = record.sequence;
        words[2] = record.consumed;
        words[3] = record.generated;
        words[4] = record.sampled;
        words[5] = record.status;
        words[6] = record.error;
        words[8] = record.emitted as i64;
        words[9] = record.offered as i64;
        words[10] = record.accepted as i64;
        words[11] = i64::from(record.copy_mask);
        words[12] = -1;
        words[13] = record.draft_cursor;
        words[15] = record.width as i64;
        words[16..24].copy_from_slice(&record.tokens[..8]);
        for (word, value) in words.iter().enumerate() {
            let at = offset + word * 8;
            table[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        pending[index] = record.sampled;
    }
    (layout, 0, table, pending)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::NamedSpecGraph;

    #[test]
    fn pending_only_table_advances_the_scripted_token_step() {
        let name = "speculative4x1";
        let graph = SpecGraph::from_name(name).expect("speculative graph name");
        let plan = RoundPlan {
            named: NamedSpecGraph {
                name: name.to_string(),
                graph,
                device_prefix: false,
                draft_bindings: false,
                state_rows_per_request: 1,
                draft_cursor_lag: Some(0),
            },
            lengths: vec![Some(2)],
            submitted: vec![0],
            total_rows: 2,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let (mut lane, _) = crate::serve::tests::mtp_seam_lane(7, 64, 65, 900, 1_024);
        lane.limits.lag_tokens = Some(0);
        assert_eq!(lane.lane.generated, 1, "admission published step 0");
        let lanes = [lane];
        let slots = [3usize];
        let (layout, _, table, pending) = pending_only_table(&plan, &lanes, &slots);
        let offset = layout
            .row_offset(0, slots[0])
            .expect("the lane's row is in the table");
        let word = |index: usize| {
            i64::from_le_bytes(
                table[offset + index * 8..offset + index * 8 + 8]
                    .try_into()
                    .expect("one i64 word"),
            )
        };
        let expected = i64::from(super::super::sim_token(slots[0] as i64, 1));
        assert_eq!(word(3), 2, "the completion advances generated to 2");
        assert_eq!(word(4), expected, "the published token is scripted step 1");
        assert_ne!(
            word(4),
            i64::from(super::super::sim_token(slots[0] as i64, 0)),
            "the table must not repeat the admission token"
        );
        assert_eq!(pending, vec![expected]);
    }
}
