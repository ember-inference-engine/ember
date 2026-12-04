//! Two-phase split speculative staging and execution (`packed-proposal` ->
//! `proposal_confidence` -> `SplitDepthController` -> `packed-verify`).
//!
//! Keeps fused-only packages on the untouched `stage_spec_wave` / `run_mtp`
//! paths while allowing packages exported with `--split-speculative` to choose
//! each round's `packed-verify` width `P_t` from round `t`'s own draft
//! confidence.
use super::*;
use crate::mtp_serve::split_depth::{
    SplitLaneInput, SplitLaneOutcome, SplitVerifyChoice, SplitVerifyReason,
};
use crate::mtp_serve::{NamedSpecGraph, RoundPlan, SpeculativeCatalog};

/// Per-round timing and selection record captured by [`Serving::stage_split_spec_wave`]
/// and consumed by [`Serving::observe_split_round_commit`] once completion records commit.
#[derive(Clone, Debug)]
pub(crate) struct SplitRoundTelemetry {
    pub(crate) batch: usize,
    pub(crate) packed: usize,
    pub(crate) draft_us: u64,
    pub(crate) mid_us: u64,
    pub(crate) verify_us: u64,
    pub(crate) steady: bool,
    pub(crate) confidence_ready: bool,
    pub(crate) proposal_name: String,
    pub(crate) verify_name: String,
    pub(crate) reason: SplitVerifyReason,
}

const INLINE_SPLIT_VERIFIERS: usize = 16;
const INLINE_SPLIT_LANES: usize = 32;

/// Borrow `verifiers` as `&[&NamedSpecGraph]` on the stack for typical ladders
/// (`<= 16` verifiers), falling back to a heap `Vec` only for wider ladders.
fn with_verifier_refs<'a, R>(
    verifiers: &'a [NamedSpecGraph],
    f: impl FnOnce(&[&'a NamedSpecGraph]) -> R,
) -> R {
    let Some(first) = verifiers.first() else {
        return f(&[]);
    };
    if verifiers.len() <= INLINE_SPLIT_VERIFIERS {
        let mut stack = [first; INLINE_SPLIT_VERIFIERS];
        for (dst, src) in stack.iter_mut().zip(verifiers.iter()) {
            *dst = src;
        }
        f(&stack[..verifiers.len()])
    } else {
        let heap: Vec<&'a NamedSpecGraph> = verifiers.iter().collect();
        f(&heap)
    }
}

impl Serving {
    /// Borrowed counterpart to [`Self::split_round_graphs`]: resolves the
    /// paired `(packed-proposal, [packed-verify...])` references directly from
    /// `catalog` without cloning any `NamedSpecGraph` or graph name `String`.
    pub(crate) fn split_round_graph_refs<'a>(
        &self,
        catalog: &'a SpeculativeCatalog,
        plan: &RoundPlan,
    ) -> Option<(&'a NamedSpecGraph, Vec<&'a NamedSpecGraph>)> {
        if !self.mtp_split_enabled || !self.mtp_confidence {
            return None;
        }
        if !plan.named.device_prefix
            || plan.named.graph.width <= 1
            || plan.named.graph.drafts == 0
            || plan.submitted.is_empty()
        {
            return None;
        }
        let proposal = catalog.split_proposal_for(
            plan.named.graph.batch,
            plan.named.graph.width,
            plan.named.graph.drafts,
        )?;
        let verifiers = catalog.split_verifiers_for(
            proposal,
            plan.submitted.len(),
            self.mtp_policy.max_verification_tokens,
        );
        if verifiers.is_empty() {
            return None;
        }
        Some((proposal, verifiers))
    }

    /// Resolve the paired `(packed-proposal, [packed-verify...])` graphs for a
    /// planned speculative wave when split depth-by-confidence is active.
    ///
    /// Returns `None` on fused-only packages, when `EMBER_MTP_SPLIT=0`, on
    /// width-one continuations, or when `proposal_confidence` is absent.
    pub(crate) fn split_round_graphs(
        &self,
        catalog: &SpeculativeCatalog,
        plan: &RoundPlan,
    ) -> Option<(NamedSpecGraph, Vec<NamedSpecGraph>)> {
        let (proposal, verifiers) = self.split_round_graph_refs(catalog, plan)?;
        Some((proposal.clone(), verifiers.into_iter().cloned().collect()))
    }

    /// Build the phase-1 `packed-proposal` plan with each submitted lane's
    /// full legal prefix ceiling so phase 1 always drafts the complete
    /// `D`-token block (preventing narrow-graph draft truncation).
    pub(crate) fn split_proposal_plan(
        proposal: &NamedSpecGraph,
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
    ) -> RoundPlan {
        let mut lengths = Vec::with_capacity(plan.lengths.len());
        let mut total_rows = 0usize;
        for (idx, planned) in plan.lengths.iter().enumerate() {
            if planned.is_none() {
                lengths.push(None);
                continue;
            }
            let lane = &lanes[idx];
            let len = if lane.width_one() {
                1
            } else {
                ember_core::mtp::lane_ceiling(&lane.lane, &lane.limits, &proposal.graph).max(1)
            };
            lengths.push(Some(len));
            total_rows = total_rows.saturating_add(len);
        }
        RoundPlan {
            named: proposal.clone(),
            lengths,
            submitted: plan.submitted.clone(),
            total_rows,
            width_reason: plan.width_reason,
            probe: false,
            ledger_decision: plan.ledger_decision,
        }
    }

    /// Select phase 2's `packed-verify` graph from round `t`'s freshly decoded
    /// `proposal_confidence` on rank 0 and agree on that exact capacity across
    /// all TP ranks in lockstep. Returns the index into `verifiers` together
    /// with the selection decision so callers avoid cloning `NamedSpecGraph`
    /// twice.
    fn choose_split_verifier(
        &self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
    ) -> Result<(usize, SplitVerifyChoice)> {
        let conf_matrix = self.wave_ahead.confidence_buf_ref();
        let leader_choice = if self.is_leader() || crate::rank_group::installed_ref().is_none() {
            let build_input = |sub_row: usize, lane_idx: usize| -> SplitLaneInput<'_> {
                let slot = usize::try_from(group[lane_idx].slot).unwrap_or(0);
                let generation = lanes[lane_idx].lane.generation;
                let ceiling = proposal_plan
                    .lengths
                    .get(lane_idx)
                    .copied()
                    .flatten()
                    .unwrap_or(1);
                let confidence = if have_confidence {
                    conf_matrix.row(sub_row).unwrap_or(&[])
                } else {
                    &[]
                };
                SplitLaneInput {
                    slot,
                    generation,
                    ceiling,
                    confidence,
                }
            };
            let n = proposal_plan.submitted.len();
            let mut inputs_stack = [SplitLaneInput {
                slot: 0,
                generation: 0,
                ceiling: 1,
                confidence: &[],
            }; INLINE_SPLIT_LANES];
            let inputs_heap: Vec<SplitLaneInput<'_>>;
            let inputs: &[SplitLaneInput<'_>] = if n <= INLINE_SPLIT_LANES {
                for (sub_row, &lane_idx) in proposal_plan.submitted.iter().enumerate() {
                    inputs_stack[sub_row] = build_input(sub_row, lane_idx);
                }
                &inputs_stack[..n]
            } else {
                inputs_heap = proposal_plan
                    .submitted
                    .iter()
                    .enumerate()
                    .map(|(sub_row, &lane_idx)| build_input(sub_row, lane_idx))
                    .collect();
                &inputs_heap
            };
            Some(with_verifier_refs(verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph(
                    proposal.graph.batch,
                    inputs,
                    verifier_refs,
                )
            }))
        } else {
            None
        };

        let agreed_packed = if let Some(world) = crate::rank_group::installed_ref() {
            world.agree_split_verify(self.rank, leader_choice.map(|c| c.packed))?
        } else {
            leader_choice
                .map(|c| c.packed)
                .unwrap_or_else(|| verifiers[0].graph.packed)
        };

        let (chosen_idx, chosen) = verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == agreed_packed)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "split verify agreement named packed={agreed_packed} which is not in {}'s verifiers",
                    proposal.name
                )
            })?;

        let choice = leader_choice.unwrap_or(SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen.graph.packed,
            expected_emitted: 0.0,
            estimated_us: self
                .mtp_split_depth
                .estimated_total_us(proposal.graph.batch, chosen.graph.packed),
            reason: SplitVerifyReason::Dinkelbach,
        });
        Ok((chosen_idx, choice))
    }

    /// Execute one two-phase split speculative wave:
    /// 1. Stage inputs once with full legal per-lane ceilings.
    /// 2. Launch phase 1 (`packed-proposal`), read `proposal_confidence`.
    /// 3. Select `P_t` on rank 0 via [`SplitDepthController`] and agree on TP.
    /// 4. Launch phase 2 (`packed-verify` at `P_t`) reusing the staged inputs.
    /// 5. Read completion table and pending words, returning the executed
    ///    verify [`RoundPlan`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_split_spec_wave(
        &mut self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
        trace_step: i64,
        execution_rows: u64,
        want_feedback: bool,
        table: &mut Vec<u8>,
        pending: &mut Vec<i64>,
    ) -> Result<(ember_core::completion::RecordLayout, usize, RoundPlan)> {
        if lanes.len() != group.len() {
            anyhow::bail!(
                "{} speculative lane(s) for {} serving lane(s)",
                lanes.len(),
                group.len()
            );
        }
        self.last_split_round = None;
        let t_round = std::time::Instant::now();
        let proposal_plan = Self::split_proposal_plan(proposal, plan, lanes);
        let max_verify_packed = verifiers
            .iter()
            .map(|v| v.graph.packed)
            .max()
            .unwrap_or(proposal.graph.packed);

        self.acct(RoundSpan::Ple);
        self.mtp_fetch_ple(max_verify_packed.max(1))?;

        self.acct(RoundSpan::Frame);
        let seq = self.wave_sequence(lanes);
        let (staged, report, packed, packed_epoch) =
            self.wave_frame(&proposal_plan, lanes, group, execution_rows, seq)?;

        self.acct(RoundSpan::H2d);
        let staged_zeros = self.enqueue_wave_frame(&staged, packed, packed_epoch)?;

        self.acct(RoundSpan::Build);
        let builds_before = self.graph_builds;
        let timed = self.step_timeline.is_some() || self.step_log.is_some();
        let t_build = timed.then(std::time::Instant::now);
        let proposal_exec = match self.ensure_built(&proposal.name, false, None, None) {
            Ok(exec) => exec,
            Err(err) => {
                self.wave_resident.invalidate();
                return Err(err);
            }
        };
        let mut build_us = t_build.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.submission = seq;
        let stage_us = u64::try_from(t_round.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Phase 1: packed-proposal ---
        let t_phase1 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let prop_engram = if self.engram_full() && self.engram_consumes(&proposal.name) {
            proposal.graph.packed
        } else {
            0
        };
        let t_submit = timed.then(std::time::Instant::now);
        let prop_launched =
            self.launch_with_engram(proposal_exec, &proposal.name, seq, prop_engram, prop_engram);
        let launch_us = t_submit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let _prop_ticket = match prop_launched {
            Ok(ticket) => ticket,
            Err(err) => {
                self.wave_resident.invalidate();
                return Err(err);
            }
        };
        let launched_at = std::time::Instant::now();
        self.spec_idle = idle_window(self.spec_ready_at, t_round, launched_at);
        let handoff = self.hand_off_publications(group);
        let read_conf =
            want_feedback || self.is_leader() || crate::rank_group::installed_ref().is_none();
        self.acct(RoundSpan::ReadEnqueue);
        let conf_ahead = if read_conf {
            self.wave_ahead
                .enqueue_confidence_only(&self.s, self.stream, report.frame)
        } else {
            Ok(())
        };
        self.acct(RoundSpan::Sync);
        let prop_waited =
            self.sync_stream_watched("mtp split proposal", super::stall::RoundShape::default());
        self.acct_cut(RoundSpan::EngramFinish);
        if read_conf {
            self.wave_ahead.passed(prop_waited.is_ok());
        }
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        if prop_waited.is_err() {
            self.wave_resident.invalidate();
        }
        self.finish_engram_after(prop_waited)?;
        drop(staged_zeros);
        self.wave_upload.synced();
        self.wave_resident.commit_synced();
        conf_ahead?;
        handoff?;
        let draft_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Midpoint: decode proposal_confidence (leader / traced) and select packed-verify P_t ---
        let t_mid = std::time::Instant::now();
        let have_confidence = if read_conf {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match self.wave_ahead.read_confidence_into_buf(
                &self.s,
                report.frame,
                proposal.graph.drafts,
            ) {
                Ok(present) => present,
                Err(error) => {
                    if self.trace_tokens {
                        serve_out!(
                            "[mtp] split confidence unavailable graph={} error={error:#}",
                            proposal.name
                        );
                    }
                    false
                }
            }
        } else {
            false
        };
        let (chosen_idx, choice) = self.choose_split_verifier(
            proposal,
            verifiers,
            &proposal_plan,
            lanes,
            group,
            have_confidence,
        )?;
        let chosen_verify = &verifiers[chosen_idx];
        let mid_us = u64::try_from(t_mid.elapsed().as_micros()).unwrap_or(u64::MAX);

        let verify_plan = RoundPlan {
            named: chosen_verify.clone(),
            lengths: proposal_plan.lengths,
            submitted: proposal_plan.submitted,
            total_rows: proposal_plan.total_rows,
            width_reason: proposal_plan.width_reason,
            probe: choice.reason
                == crate::mtp_serve::split_depth::SplitVerifyReason::CostCalibration,
            ledger_decision: proposal_plan.ledger_decision,
        };

        // --- Phase 2: packed-verify (all 8 inputs already staged on device) ---
        let t_vbuild = timed.then(std::time::Instant::now);
        let verify_exec = match self.ensure_built(&chosen_verify.name, false, None, None) {
            Ok(exec) => exec,
            Err(err) => {
                self.wave_resident.invalidate();
                return Err(err);
            }
        };
        build_us =
            build_us.saturating_add(t_vbuild.map_or(0u64, |t| t.elapsed().as_micros() as u64));

        if self.trace_batch {
            serve_out!(
                "[ batch ] split step {trace_step} proposal={} verify={} reason={} \
                 expected={:.2} est_us={:.0} draft_us={draft_us} mid_us={mid_us} lanes={}",
                proposal.name,
                chosen_verify.name,
                choice.reason.as_str(),
                choice.expected_emitted,
                choice.estimated_us,
                verify_plan.submitted.len()
            );
        }

        let t_phase2 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let verify_engram = if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
            chosen_verify.graph.packed
        } else {
            0
        };
        let launch_events = self.arm_spec_launch_events();
        let verify_launched = self.launch_with_engram(
            verify_exec,
            &chosen_verify.name,
            seq,
            verify_engram,
            verify_engram,
        );
        self.timeline_launch.set(None);
        let gate_ns = self.timeline_gate_ns.get();
        let events_ok = self.timeline_events_ok.get();
        let _verify_ticket = match verify_launched {
            Ok(ticket) => ticket,
            Err(err) => {
                self.wave_resident.invalidate();
                return Err(err);
            }
        };
        if crate::planner_ledger::enabled() {
            let group_refs: Vec<&Live> = group.iter().collect();
            let ledger_decision = executor_ledger::decision_for(Some(&verify_plan));
            let _ = executor_ledger::launch(
                "spec",
                &verify_plan,
                &chosen_verify.name,
                seq,
                None,
                ledger_decision,
                ledger_decision.map(|_| "primary"),
                executor_ledger::group(),
                u64::try_from(trace_step).ok(),
                executor_ledger::next_round(),
                &group_refs,
                self.graph_builds > builds_before,
                build_us,
                stage_us,
                false,
            );
        }
        self.acct(RoundSpan::ReadEnqueue);
        let verify_ahead = self.enqueue_split_verify_reads(
            report.frame,
            want_feedback && chosen_verify.graph.width > 1,
        );
        self.acct(RoundSpan::Sync);
        let verify_waited =
            self.sync_stream_watched("mtp split verify", super::stall::RoundShape::default());
        self.acct_cut(RoundSpan::EngramFinish);
        self.wave_ahead.passed(verify_waited.is_ok());
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        self.spec_ready_at = Some(std::time::Instant::now());
        if verify_waited.is_err() {
            self.wave_resident.invalidate();
        }
        self.finish_engram_after(verify_waited)?;
        verify_ahead?;
        let verify_us = u64::try_from(t_phase2.elapsed().as_micros()).unwrap_or(u64::MAX);
        let total_sync_us = draft_us.saturating_add(mid_us).saturating_add(verify_us);

        self.acct(RoundSpan::WakeProbe);
        self.spec_wake_us = if self.wants_wake_probe() {
            self.wake_after_wait(launch_events.as_ref(), events_ok, false)
        } else {
            None
        };
        if let Some((begin, end)) = launch_events {
            let graph = chosen_verify.graph;
            self.close_spec_timeline(
                begin,
                end,
                gate_ns,
                events_ok,
                self.round_lanes.max(1),
                Shape::spec(graph.batch, graph.width, graph.packed),
            );
        }
        self.spec_build_us = build_us;
        self.spec_launch_us = launch_us;
        self.spec_gate_us = gate_ns / 1_000;
        self.acct(RoundSpan::Read);
        if self.logits_dump.is_some() {
            self.dump_logits()?;
        }

        let t_read = std::time::Instant::now();
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        let frame = report.frame;
        const INLINE_LANES: usize = 32;
        let mut slots_stack = [0i64; INLINE_LANES];
        let slots_heap: Vec<i64>;
        let slots: &[i64] = if group.len() <= INLINE_LANES {
            for (dst, lane) in slots_stack.iter_mut().zip(group.iter()) {
                *dst = lane.slot;
            }
            &slots_stack[..group.len()]
        } else {
            slots_heap = group.iter().map(|lane| lane.slot).collect();
            &slots_heap
        };
        let copy = |table_buf: &mut Vec<u8>, pending_buf: &mut Vec<i64>| -> Result<_> {
            let ahead = self.wave_ahead.table();
            let (layout, _live) =
                crate::session::read_completion_frame_into(&self.s, frame, ahead, table_buf)?;
            let (page, ahead) = (&mut self.pending_page, self.wave_ahead.pending());
            crate::session::read_pending_words_into(&self.s, page, slots, ahead, pending_buf)?;
            Ok((layout, frame))
        };
        let mut rows_stack = [0usize; INLINE_LANES];
        let rows_heap: Vec<usize>;
        let rows: &[usize] = if group.len() <= INLINE_LANES {
            for (dst, lane) in rows_stack.iter_mut().zip(group.iter()) {
                *dst = usize::try_from(lane.slot).unwrap_or(usize::MAX);
            }
            &rows_stack[..group.len()]
        } else {
            rows_heap = group
                .iter()
                .map(|lane| usize::try_from(lane.slot).unwrap_or(usize::MAX))
                .collect();
            &rows_heap
        };
        let (layout, frame) =
            read_spec_wave_into(frame, &verify_plan, lanes, rows, table, pending, copy)?;
        for word in pending.iter_mut() {
            *word = crate::session::landed_or_unsampled(*word);
        }
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        self.spec_stage_us = stage_us;
        self.spec_sync_us = total_sync_us;
        self.spec_read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.last_split_round = Some(SplitRoundTelemetry {
            batch: chosen_verify.graph.batch,
            packed: chosen_verify.graph.packed,
            draft_us,
            mid_us,
            verify_us,
            steady: self.graph_builds == builds_before,
            confidence_ready: have_confidence,
            proposal_name: if self.trace_tokens {
                proposal.name.clone()
            } else {
                String::new()
            },
            verify_name: if self.trace_tokens {
                chosen_verify.name.clone()
            } else {
                String::new()
            },
            reason: choice.reason,
        });
        Ok((layout, frame, verify_plan))
    }

    /// Fold the committed split round's timings and per-lane censored outcomes
    /// back into [`Self::mtp_split_depth`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_split_round_commit(
        &mut self,
        telemetry: SplitRoundTelemetry,
        commits: &[crate::mtp_batch::LaneCommit],
        group: &[Live],
        slots: &[usize],
        row_to_submission: &[Option<usize>],
        confidence_matrix: Option<&crate::session::FeedbackMatrix>,
        survival_matrix: Option<&crate::session::FeedbackMatrix>,
        emitted: usize,
    ) {
        if !self.is_leader() && self.rank_world().is_some() {
            return;
        }
        let mut outcomes_stack = [SplitLaneOutcome {
            slot: 0,
            generation: 0,
            offered: 0,
            accepted: 0,
            confidence: &[],
            survival: None,
        }; INLINE_SPLIT_LANES];
        let mut outcomes_len = 0usize;
        let mut outcomes_heap: Vec<SplitLaneOutcome<'_>> = Vec::new();
        for (row, commit) in commits.iter().enumerate() {
            let crate::mtp_batch::LaneCommit::Committed(outcome) = commit else {
                continue;
            };
            let Some(sub_row) = row_to_submission.get(row).copied().flatten() else {
                continue;
            };
            let Some(confidence) = confidence_matrix.and_then(|m| m.row(sub_row)) else {
                continue;
            };
            let generation = group.get(row).map_or(0, cohort_generation);
            let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
            let extent = crate::mtp_serve::survival_extent(
                outcome.publish.offered,
                outcome.publish.accepted,
                rejected,
            );
            let survival = survival_matrix
                .and_then(|m| m.row(slots[row]))
                .filter(|r| !r.is_empty())
                .filter(|r| crate::mtp_serve::validate_survival(r, extent).is_ok());
            let entry = SplitLaneOutcome {
                slot: slots[row],
                generation,
                offered: extent,
                accepted: outcome.publish.accepted,
                confidence,
                survival,
            };
            if outcomes_heap.is_empty() && outcomes_len < INLINE_SPLIT_LANES {
                outcomes_stack[outcomes_len] = entry;
                outcomes_len += 1;
            } else {
                if outcomes_heap.is_empty() {
                    outcomes_heap.reserve(commits.len());
                    outcomes_heap.extend_from_slice(&outcomes_stack[..outcomes_len]);
                }
                outcomes_heap.push(entry);
            }
        }
        let outcomes: &[SplitLaneOutcome<'_>] = if outcomes_heap.is_empty() {
            &outcomes_stack[..outcomes_len]
        } else {
            &outcomes_heap
        };
        let extra_host_us = self
            .spec_stage_us
            .saturating_add(self.spec_read_us)
            .saturating_add(self.plan_board_wait_us)
            .saturating_add(self.plan_board_wake_us);
        self.mtp_split_depth.observe_round_with_host(
            telemetry.batch,
            telemetry.packed,
            telemetry.draft_us,
            telemetry.mid_us,
            telemetry.verify_us,
            extra_host_us,
            telemetry.steady,
            emitted,
            outcomes,
        );
        if self.trace_tokens {
            serve_out!(
                "[mtp] split proposal={} verify={} reason={} draft_us={} mid_us={} verify_us={} emitted={emitted}",
                telemetry.proposal_name,
                telemetry.verify_name,
                telemetry.reason.as_str(),
                telemetry.draft_us,
                telemetry.mid_us,
                telemetry.verify_us
            );
        }
    }

    /// Execute a two-phase split launch (`packed-proposal` -> `proposal_confidence`
    /// -> `SplitDepthController` -> `packed-verify`) for the single-request
    /// non-continuous `run_mtp` loop after inputs have already been uploaded to
    /// `self.stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_split_single_launch(
        &mut self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lane: &crate::mtp_serve::ServingLane,
        seq: i64,
        frame: usize,
        length: usize,
        builds_before: u64,
        arena_in_flight: bool,
        pageable_in_flight: bool,
        pageable_buf: &mut Vec<u8>,
    ) -> Result<(
        RoundPlan,
        Option<Vec<f32>>,
        SplitRoundTelemetry,
        u64,
        u64,
        u64,
        u64,
        Option<u64>,
    )> {
        let t_build = std::time::Instant::now();
        let proposal_exec = match self.ensure_built(&proposal.name, false, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                if (arena_in_flight || pageable_in_flight)
                    && self.s.cuda.stream_sync(self.stream).is_err()
                {
                    if arena_in_flight {
                        std::mem::forget(self.mtp_upload_arena.take());
                    }
                    if pageable_in_flight {
                        std::mem::forget(std::mem::take(pageable_buf));
                    }
                }
                return Err(error);
            }
        };
        let mut build_us = u64::try_from(t_build.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Phase 1: packed-proposal ---
        let t_phase1 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let prop_engram = if self.engram_full() && self.engram_consumes(&proposal.name) {
            proposal.graph.packed
        } else {
            0
        };
        let prop_launched =
            self.launch_with_engram(proposal_exec, &proposal.name, seq, prop_engram, prop_engram);
        let launch_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);
        let _prop_ticket = match prop_launched {
            Ok(ticket) => ticket,
            Err(error) => {
                if arena_in_flight || pageable_in_flight {
                    let synced = !shutdown::requested()
                        && self
                            .sync_stream_watched(
                                "mtp split proposal error drain",
                                super::stall::RoundShape::default(),
                            )
                            .is_ok();
                    if !synced {
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(pageable_buf));
                        }
                    }
                }
                return Err(error);
            }
        };
        self.acct(RoundSpan::ReadEnqueue);
        let conf_ahead = self
            .wave_ahead
            .enqueue_confidence_only(&self.s, self.stream, frame);
        self.acct(RoundSpan::Sync);
        let prop_waited = self.sync_stream_watched_one("mtp split proposal", length, frame);
        self.acct_cut(RoundSpan::EngramFinish);
        self.wave_ahead.passed(prop_waited.is_ok());
        if prop_waited.is_err() {
            self.wave_ahead.leak_if_inflight();
            if arena_in_flight {
                std::mem::forget(self.mtp_upload_arena.take());
            }
            if pageable_in_flight {
                std::mem::forget(std::mem::take(pageable_buf));
            }
        }
        self.finish_engram_after(prop_waited)?;
        conf_ahead?;
        let draft_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Midpoint: read slot-0 confidence and select packed-verify P_t ---
        let t_mid = std::time::Instant::now();
        let source = crate::session::FeedbackSource::Ahead(self.wave_ahead.confidence_ahead());
        let conf_values = match crate::session::read_proposal_confidence_from(
            &self.s,
            frame,
            0,
            proposal.graph.drafts,
            source,
        ) {
            Ok(values) => Some(values),
            Err(error) => {
                if self.trace_tokens {
                    serve_out!(
                        "[mtp] split confidence unavailable graph={} error={error:#}",
                        proposal.name
                    );
                }
                None
            }
        };
        let leader_choice = if self.is_leader() || crate::rank_group::installed_ref().is_none() {
            let input = [SplitLaneInput {
                slot: 0,
                generation: lane.lane.generation,
                ceiling: length,
                confidence: conf_values.as_deref().unwrap_or(&[]),
            }];
            Some(with_verifier_refs(verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph(
                    proposal.graph.batch,
                    &input,
                    verifier_refs,
                )
            }))
        } else {
            None
        };
        let agreed_packed = if let Some(world) = crate::rank_group::installed_ref() {
            world.agree_split_verify(self.rank, leader_choice.map(|c| c.packed))?
        } else {
            leader_choice
                .map(|c| c.packed)
                .unwrap_or_else(|| verifiers[0].graph.packed)
        };
        let (chosen_idx, chosen_verify) = verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == agreed_packed)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "split verify agreement named packed={agreed_packed} which is not in {}'s verifiers",
                    proposal.name
                )
            })?;
        let choice = leader_choice.unwrap_or(SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen_verify.graph.packed,
            expected_emitted: 0.0,
            estimated_us: self
                .mtp_split_depth
                .estimated_total_us(proposal.graph.batch, chosen_verify.graph.packed),
            reason: SplitVerifyReason::Dinkelbach,
        });
        let mid_us = u64::try_from(t_mid.elapsed().as_micros()).unwrap_or(u64::MAX);

        let verify_plan = RoundPlan {
            named: chosen_verify.clone(),
            lengths: proposal_plan.lengths.clone(),
            submitted: proposal_plan.submitted.clone(),
            total_rows: proposal_plan.total_rows,
            width_reason: proposal_plan.width_reason,
            probe: choice.reason == SplitVerifyReason::CostCalibration,
            ledger_decision: proposal_plan.ledger_decision,
        };

        // --- Phase 2: packed-verify ---
        let t_vbuild = std::time::Instant::now();
        let verify_exec = self.ensure_built(&chosen_verify.name, false, None, None)?;
        build_us = build_us
            .saturating_add(u64::try_from(t_vbuild.elapsed().as_micros()).unwrap_or(u64::MAX));

        let t_phase2 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let verify_engram = if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
            chosen_verify.graph.packed
        } else {
            0
        };
        let launch_events = self.arm_spec_launch_events();
        let _verify_ticket = self.launch_with_engram(
            verify_exec,
            &chosen_verify.name,
            seq,
            verify_engram,
            verify_engram,
        )?;
        self.timeline_launch.set(None);
        let gate_ns = self.timeline_gate_ns.get();
        let events_ok = self.timeline_events_ok.get();
        self.acct(RoundSpan::ReadEnqueue);
        let verify_ahead = self.enqueue_split_verify_reads(frame, chosen_verify.graph.width > 1);
        self.acct(RoundSpan::Sync);
        let verify_waited = self.sync_stream_watched_one("mtp split verify", length, frame);
        self.acct_cut(RoundSpan::EngramFinish);
        self.wave_ahead.passed(verify_waited.is_ok());
        if verify_waited.is_err() {
            self.wave_ahead.leak_if_inflight();
        }
        self.finish_engram_after(verify_waited)?;
        verify_ahead?;
        let verify_us = u64::try_from(t_phase2.elapsed().as_micros()).unwrap_or(u64::MAX);
        let total_sync_us = draft_us.saturating_add(mid_us).saturating_add(verify_us);

        self.acct(RoundSpan::WakeProbe);
        let wake_us = self
            .wants_wake_probe()
            .then(|| self.wake_after_wait(launch_events.as_ref(), events_ok, false))
            .flatten();
        if let Some((begin, end)) = launch_events {
            let graph = chosen_verify.graph;
            self.close_spec_timeline(
                begin,
                end,
                gate_ns,
                events_ok,
                1,
                Shape::spec(graph.batch, graph.width, graph.packed),
            );
        }

        let telemetry = SplitRoundTelemetry {
            batch: chosen_verify.graph.batch,
            packed: chosen_verify.graph.packed,
            draft_us,
            mid_us,
            verify_us,
            steady: self.graph_builds == builds_before,
            confidence_ready: conf_values.is_some(),
            proposal_name: if self.trace_tokens {
                proposal.name.clone()
            } else {
                String::new()
            },
            verify_name: if self.trace_tokens {
                chosen_verify.name.clone()
            } else {
                String::new()
            },
            reason: choice.reason,
        };
        Ok((
            verify_plan,
            conf_values,
            telemetry,
            build_us,
            launch_us,
            total_sync_us,
            gate_ns,
            wake_us,
        ))
    }

    /// Whether `plan`'s split execution graphs (proposal + every legal verify
    /// rung) all passed the boot outcome-independence probe. Falls back to the
    /// single-graph probe when split is inactive or does not apply to `plan`.
    pub(crate) fn split_plan_is_outcome_independent(
        &self,
        plan: &RoundPlan,
        catalog: Option<&SpeculativeCatalog>,
    ) -> bool {
        if let Some((proposal, verifiers)) =
            catalog.and_then(|cat| self.split_round_graph_refs(cat, plan))
        {
            return self.spec_frame_is_outcome_independent(&proposal.name)
                && verifiers
                    .iter()
                    .all(|v| self.spec_frame_is_outcome_independent(&v.name));
        }
        self.spec_frame_is_outcome_independent(&plan.named.name)
    }

    /// Lazily create the non-timing CUDA event recorded immediately after a
    /// pipelined split C1 `packed-proposal` launch.
    pub(crate) fn split_proposal_done_event(&mut self) -> Result<u64> {
        if let Some(event) = self.spec_queue.proposal_done_event {
            return Ok(event);
        }
        let event = self.s.cuda.event_create_disable_timing()?;
        self.spec_queue.proposal_done_event = Some(event);
        Ok(event)
    }

    /// Read round `t`'s `proposal_confidence` frame after `packed-proposal`
    /// finished on a pipelined C1 round. On mapped-host packages this reads
    /// straight from the host VA with zero D2H; on CPU tests it consumes any
    /// scripted confidence row from `spec_queue.test_split_confidences`.
    fn read_pipelined_split_confidence(
        &mut self,
        frame: usize,
        drafts: usize,
        proposal_name: &str,
    ) -> bool {
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(row) = self.spec_queue.test_split_confidences.pop_front() {
                self.wave_ahead.set_test_confidence_row(&row);
                return true;
            }
            return false;
        }
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        match self
            .wave_ahead
            .read_confidence_into_buf(&self.s, frame, drafts)
        {
            Ok(present) => present,
            Err(error) => {
                if self.trace_tokens {
                    serve_out!(
                        "[mtp] split confidence unavailable graph={proposal_name} error={error:#}"
                    );
                }
                false
            }
        }
    }

    /// Drain a launched split `packed-proposal` on error before returning so
    /// no in-flight staging bytes are freed while the GPU still reads them.
    fn drain_failed_split_proposal(&mut self) {
        self.wide_stage.clear_c1_resident_tracking();
        self.wave_resident.invalidate();
        if self.s.session.is_some()
            && !shutdown::requested()
            && self
                .sync_serving_stream_at(
                    "split proposal error drain",
                    super::stall::RoundShape::default(),
                )
                .is_ok()
        {
            self.wave_upload.synced();
            self.wide_stage.reap_c1_uploads(&self.s.cuda);
        }
    }

    /// Transition a launched one-lane split `packed-proposal` through the
    /// midpoint (`proposal_done_event` sync -> mapped-host `proposal_confidence`
    /// read -> `SplitDepthController` -> TP `agree_split_verify`) and launch
    /// phase 2 (`packed-verify`) reusing the already-staged ABI-6 inputs.
    pub(crate) fn complete_staged_split_to_verify(
        &mut self,
        staged: &mut StagedSpecRound,
        lane: &Live,
        queued: bool,
    ) -> Result<()> {
        let Some(split) = staged.split.take() else {
            return Ok(());
        };
        let round_started_at = split.round_started_at;
        let generation = lane.mtp.as_ref().map_or(0, |s| s.lane.generation);
        let ceiling = staged.lengths.first().copied().flatten().unwrap_or(1);
        let world = self.rank_world();
        let read_conf = self.needs_spec_feedback() || self.is_leader() || world.is_none();

        let (draft_us, prop_done_at, have_confidence) = if read_conf {
            if self.s.session.is_some() {
                if let Some(event) = self.spec_queue.proposal_done_event {
                    if let Err(error) = self.sync_raw_event_watched(
                        "mtp split proposal",
                        event,
                        super::stall::RoundShape::default(),
                    ) {
                        staged.split = Some(split);
                        self.drain_failed_split_proposal();
                        return Err(error);
                    }
                }
            }
            let done_at = std::time::Instant::now();
            let draft_us = u64::try_from(
                done_at
                    .saturating_duration_since(round_started_at)
                    .as_micros(),
            )
            .unwrap_or(u64::MAX);
            let have_conf = self.read_pipelined_split_confidence(
                staged.frame,
                split.proposal.graph.drafts,
                &split.proposal.name,
            );
            (draft_us, done_at, have_conf)
        } else {
            (0, std::time::Instant::now(), false)
        };

        let leader_choice = if self.is_leader() || world.is_none() {
            let slot = usize::try_from(lane.slot).unwrap_or(0);
            let conf_matrix = self.wave_ahead.confidence_buf_ref();
            let confidence = if have_confidence {
                conf_matrix.row(0).unwrap_or(&[])
            } else {
                &[]
            };
            let input = [SplitLaneInput {
                slot,
                generation,
                ceiling,
                confidence,
            }];
            Some(with_verifier_refs(&split.verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph(
                    split.proposal.graph.batch,
                    &input,
                    verifier_refs,
                )
            }))
        } else {
            None
        };

        let agreed_packed = if let Some(world) = world.as_ref() {
            match world.agree_split_verify(self.rank, leader_choice.map(|c| c.packed)) {
                Ok(packed) => packed,
                Err(error) => {
                    staged.split = Some(split);
                    self.drain_failed_split_proposal();
                    return Err(error);
                }
            }
        } else {
            leader_choice
                .map(|c| c.packed)
                .unwrap_or_else(|| split.verifiers[0].graph.packed)
        };

        self.launch_agreed_split_verify(
            staged,
            split,
            leader_choice,
            agreed_packed,
            draft_us,
            prop_done_at,
            read_conf,
            have_confidence,
            queued,
        )
    }

    /// Lockstep midpoint for a queued split `packed-proposal` entering
    /// `decode_queued_step`. Every rank participates in
    /// `agree_split_verify_or_discard` so a rank-local `lane.gone` / `!open`
    /// vetoes phase 2 on all ranks cleanly without deadlock.
    ///
    /// Returns `Ok(Some(done))` when the proposal was discarded, or `Ok(None)`
    /// once phase 2 (`packed-verify`) is in flight in `self.spec_inflight_round`.
    pub(crate) fn complete_queued_split_step(
        &mut self,
        live: &mut Vec<Live>,
        local_ok: bool,
    ) -> Result<Option<Vec<Live>>> {
        let lane = &live[0];
        let (mut split, frame, ceiling, generation, prop_started_at) = {
            let Some(round) = self.spec_queue.round.as_mut() else {
                anyhow::bail!("the queued split proposal lost its record");
            };
            let Some(split) = round.split.take() else {
                anyhow::bail!("queued round is missing split metadata");
            };
            (
                split,
                round.frame,
                round.lengths.first().copied().flatten().unwrap_or(1),
                lane.mtp.as_ref().map_or(0, |s| s.lane.generation),
                self.spec_ready_at.unwrap_or(round.launched_at),
            )
        };

        let world = self.rank_world();
        let read_conf =
            local_ok && (self.needs_spec_feedback() || self.is_leader() || world.is_none());

        let (draft_us, prop_done_at, have_confidence) = if read_conf {
            if self.s.session.is_some() {
                if let Some(event) = self.spec_queue.proposal_done_event {
                    if let Err(error) = self.sync_raw_event_watched(
                        "mtp split proposal",
                        event,
                        super::stall::RoundShape::default(),
                    ) {
                        self.discard_queued_round("proposal_sync_error");
                        return Err(error);
                    }
                }
            }
            let done_at = std::time::Instant::now();
            let draft_us = u64::try_from(
                done_at
                    .saturating_duration_since(prop_started_at)
                    .as_micros(),
            )
            .unwrap_or(u64::MAX);
            let have_conf = self.read_pipelined_split_confidence(
                frame,
                split.proposal.graph.drafts,
                &split.proposal.name,
            );
            (draft_us, done_at, have_conf)
        } else {
            (0, std::time::Instant::now(), false)
        };

        let leader_choice = if local_ok && (self.is_leader() || world.is_none()) {
            let slot = usize::try_from(lane.slot).unwrap_or(0);
            let conf_matrix = self.wave_ahead.confidence_buf_ref();
            let confidence = if have_confidence {
                conf_matrix.row(0).unwrap_or(&[])
            } else {
                &[]
            };
            let input = [SplitLaneInput {
                slot,
                generation,
                ceiling,
                confidence,
            }];
            Some(with_verifier_refs(&split.verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph(
                    split.proposal.graph.batch,
                    &input,
                    verifier_refs,
                )
            }))
        } else {
            None
        };

        let report = if !local_ok {
            Some(0usize)
        } else {
            leader_choice.map(|c| c.packed)
        };
        let agreed = if let Some(world) = world.as_ref() {
            match world.agree_split_verify_or_discard(self.rank, report) {
                Ok(choice) => choice,
                Err(error) => {
                    self.discard_queued_round("split_verify_agreement_error");
                    return Err(error);
                }
            }
        } else if local_ok {
            Some(
                leader_choice
                    .map(|c| c.packed)
                    .unwrap_or_else(|| split.verifiers[0].graph.packed),
            )
        } else {
            None
        };

        let Some(agreed_packed) = agreed else {
            self.acct_taint();
            self.note_queue_reason(super::queued::QueueRefusal::LaneEnded.token());
            self.discard_queued_round("lane_ended");
            if !local_ok {
                return Ok(Some(std::mem::take(live)));
            }
            return Ok(Some(Vec::new()));
        };

        self.spec_queue.next_serial = None;
        self.note_round_prepared(true, None);
        self.acct_queue(true, "none");
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        if self.spec_post_sync_tail.has_read() {
            self.spec_post_sync_tail.launch()?;
            self.spec_post_sync_tail.reset()?;
        }
        let Some(mut queued) = self.spec_queue.round.take() else {
            anyhow::bail!("the queued split proposal lost its record");
        };
        split.round_started_at = prop_started_at;
        self.spec_post_sync_launches = self.spec_post_sync_launches.saturating_add(1);
        self.spec_idle = IdleWindow {
            idle_us: Some(0),
            pre_us: 0,
            arm_us: 0,
        };

        self.launch_agreed_split_verify(
            &mut queued,
            split,
            leader_choice,
            agreed_packed,
            draft_us,
            prop_done_at,
            read_conf,
            have_confidence,
            true,
        )?;
        self.spec_inflight = true;
        self.spec_inflight_round = Some(queued);
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_agreed_split_verify(
        &mut self,
        staged: &mut StagedSpecRound,
        mut split: StagedSplitRound,
        leader_choice: Option<SplitVerifyChoice>,
        agreed_packed: usize,
        draft_us: u64,
        prop_done_at: std::time::Instant,
        read_conf: bool,
        have_confidence: bool,
        queued: bool,
    ) -> Result<()> {
        let (chosen_idx, chosen_verify) = match split
            .verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == agreed_packed)
        {
            Some(found) => found,
            None => {
                let proposal_name = split.proposal.name.clone();
                staged.split = Some(split);
                self.drain_failed_split_proposal();
                anyhow::bail!(
                    "split verify agreement named packed={agreed_packed} which is not in {proposal_name}'s verifiers"
                );
            }
        };
        let choice = leader_choice.unwrap_or(SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen_verify.graph.packed,
            expected_emitted: 0.0,
            estimated_us: self
                .mtp_split_depth
                .estimated_total_us(split.proposal.graph.batch, chosen_verify.graph.packed),
            reason: SplitVerifyReason::Dinkelbach,
        });
        let verify_exec = match self.ensure_built(&chosen_verify.name, false, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                staged.split = Some(split);
                self.drain_failed_split_proposal();
                return Err(error);
            }
        };
        staged.plan.named = chosen_verify.clone();
        staged.plan.probe = choice.reason == SplitVerifyReason::CostCalibration;
        staged.graph = chosen_verify.name.clone();
        staged.exec = verify_exec;
        staged.upload_event = None;
        split.draft_us = draft_us;
        split.reason = choice.reason;
        split.verify_launched = true;
        split.confidence = have_confidence.then(|| self.wave_ahead.take_confidence_matrix());
        staged.split = Some(split);
        let verify_launched_at = match self.submit_spec_round(staged, queued) {
            Ok(at) => at,
            Err(error) => {
                self.drain_failed_split_proposal();
                return Err(error);
            }
        };
        if let Some(split) = staged.split.as_mut() {
            split.mid_us = if read_conf {
                u64::try_from(
                    verify_launched_at
                        .saturating_duration_since(prop_done_at)
                        .as_micros(),
                )
                .unwrap_or(u64::MAX)
            } else {
                0
            };
        }
        Ok(())
    }

    /// Fold one settled pipelined split C1 round into [`Self::mtp_split_depth`]
    /// and emit `[mtp] split ...` under `EMBER_TRACE_TOKENS=1`.
    pub(crate) fn observe_pipelined_split_commit(
        &mut self,
        inflight: &StagedSpecRound,
        lane: &Live,
        outcome: &crate::mtp_serve::CommitOutcome,
        confidence: Option<&crate::session::FeedbackMatrix>,
        survival: Option<&[f32]>,
        verify_us: u64,
    ) {
        let Some(split) = inflight.split.as_ref() else {
            return;
        };
        if !self.is_leader() && self.rank_world().is_some() {
            return;
        }
        let steady = self.graph_builds == inflight.builds_before;
        let slot = usize::try_from(lane.slot).unwrap_or(0);
        let generation = lane.mtp.as_ref().map_or(0, |s| s.lane.generation);
        let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
        let extent = crate::mtp_serve::survival_extent(
            outcome.publish.offered,
            outcome.publish.accepted,
            rejected,
        );
        let lane_outcome = confidence.and_then(|m| m.row(0)).map(|conf| {
            [SplitLaneOutcome {
                slot,
                generation,
                offered: extent,
                accepted: outcome.publish.accepted,
                confidence: conf,
                survival,
            }]
        });
        let outcomes: &[SplitLaneOutcome<'_>] =
            lane_outcome.as_ref().map_or(&[], |slice| slice.as_slice());
        // On a pipelined split C1 round, `draft_us + mid_us + verify_us`
        // telescopes across consecutive `verify_done_at` timestamps with zero
        // unmeasured inter-round host gap, so `extra_host_us = 0`.
        self.mtp_split_depth.observe_round_with_host(
            inflight.plan.named.graph.batch,
            inflight.plan.named.graph.packed,
            split.draft_us,
            split.mid_us,
            verify_us,
            0,
            steady,
            outcome.round_tokens,
            outcomes,
        );
        if self.trace_tokens {
            serve_out!(
                "[mtp] split proposal={} verify={} reason={} draft_us={} mid_us={} verify_us={} emitted={}",
                split.proposal.name,
                inflight.graph,
                split.reason.as_str(),
                split.draft_us,
                split.mid_us,
                verify_us,
                outcome.round_tokens
            );
        }
    }
}
