//! Replay carried speculative plans through the real launch gate and commit
//! path. A scripted completion emits only the guaranteed target token: no
//! device ran the draft verification rows.

use anyhow::{bail, Context, Result};

use crate::mtp_batch::{run_wave_with_plan, LaneCommit};
use crate::mtp_serve::{RoundPlan, ServingLane};
use crate::serve::mtp::CohortPlan;
use crate::serve::{Live, RoundArm, RoundSpan, Serving};
use ember_core::completion::RecordLayout;
use ember_core::mtp::Record;

const LANES: usize = 32;

/// Consume the carried full-wave or single-lane speculative plan.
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
    // Only simulate wide plans when the fixture opted into wide cohorts.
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
                "the single-lane round has {} lane(s) and {} length row(s)",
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
                        "the replay's lone {} row was refused: {refusal:?}",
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
                "the replay expected one carried full-wave speculative group, got {} group(s)",
                plan.groups.len()
            );
        }
        if !plan.matches(live) {
            bail!("the carried wide plan no longer matches the live wave");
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
                    .ok_or_else(|| anyhow::anyhow!("a dense lane entered the wide group"))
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
                        "the replay's synthetic {} row was refused: {refusal:?}",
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
        .expect("the replay completion layout");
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
        let first = i64::from(super::sim_token(i64::try_from(slot).unwrap_or(0), 0));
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
            .expect("the replay physical slot is inside the table");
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
