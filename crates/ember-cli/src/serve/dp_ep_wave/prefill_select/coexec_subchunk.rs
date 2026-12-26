//! Dynamic production sub-chunking for wide DP-EP `coexec_prefill{T}[-no-mtp]`
//! rungs (`Refs #2334`, closing `#2370 rev 9342` NOTE 1).
//!
//! Cold long-context prompts are planned into `4096`-token non-terminal
//! encoder-only rungs (`prefill4096`). Under `R3` mixed prefill + decode
//! contention, `CoexecItlPacer` may elect a smaller `coexec_prefill{512,1024,2048}`
//! bucket (or `ep_coexec_prefill_max_tokens` may be `< 4096`) to bound sibling
//! decode ITL. Rather than forcing a full `4096`-token launch or dropping out of
//! co-execution, this module:
//!
//! 1. Fail-closed pre-validates Engram row budgets and the remainder
//!    `[prompt_start + C .. prompt_end)` on its smallest declared wide prefill
//!    rung **before** touching the upload arena or launching GPU work (`O(1)`
//!    zero-allocation `DirectPrefillPlan` proof on direct graphs; eager compile
//!    fallback on non-direct or failing graphs so any staging error still
//!    refuses atomically before GPU launch).
//! 2. Immediately stages and launches the exact prefix sub-chunk
//!    `[prompt_start .. prompt_start + C)` on `coexec_prefill{C}` (reusing any
//!    Phase-1 prearmed Engram gather for the exact sub-chunk window and
//!    overlapping Engram lookahead for the remainder) without stalling sibling
//!    decode ranks at `LaunchGate::launch` on remainder `Frame` allocation.
//! 3. Post-launch (during post-subchunk sibling-decode slack), materializes
//!    any deferred `(rem_frame, rem_report)`, infallibly inserts the completed
//!    sub-chunk report at `k`, splices `(rem_frame, rem_report)` at `k + 1`,
//!    advances `state.next = k + 1` (preserving `lane_in_progress`,
//!    `last_prefill`, `engram_rows`, trailing `snapshot1`/dual-checkpoint
//!    boundaries, and monotonic `submission_sequence`s), and invalidates any
//!    cached `PrefillState::staging.launch_index`.

use std::collections::BTreeSet;

use anyhow::Result;

use super::super::super::{lane_prefill_selected, Live, Serving};
use super::super::upcast_engram::{self, NextUpcastRung, UpcastRungSpec};
use super::next_prefill_report;

/// Only encoder-only coexec targets can peel a prefix. A terminal target
/// consumes the complete sampling report, even when a prefix would fit.
#[inline]
fn subchunk_capacity(graph: &str) -> Option<usize> {
    if crate::prefill_policy::is_coexec_terminal_prefill(graph) {
        return None;
    }
    crate::prefill_policy::coexec_prefill_capacity(graph)
}

/// Return `Some((run_tokens, split_end))` iff `graph` is a `coexec_prefill{C}`
/// graph that strictly sub-chunks `report`:
/// - On a non-terminal rung (`!report.sample`): requires `0 < C < tokens` and
///   returns `(C, prompt_start + C)`.
/// - On a sampling terminal rung (`report.sample`): reserves at least
///   [`crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS`] (`129`) tokens for
///   the re-staged complete/terminal remainder so YOCO decoder layers rebuild
///   the full sliding-window state, returning
///   `(run_tokens, prompt_start + run_tokens)` where
///   `run_tokens = C.min(tokens - TERMINAL_PREFILL_MIN_TOKENS) > 0`.
#[inline]
pub(super) fn coexec_subchunk_split_end(
    report: &crate::contract_stage::Report,
    graph: &str,
) -> Option<(usize, usize)> {
    let target_cap = subchunk_capacity(graph)?;
    if target_cap == 0 || report.pending_input || report.boundary.is_some() {
        return None;
    }
    let tokens = report.prompt_end.saturating_sub(report.prompt_start);
    if report.sample {
        let max_prefix = tokens.checked_sub(crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS)?;
        let run_tokens = target_cap.min(max_prefix);
        if run_tokens > 0 {
            let split_end = report.prompt_start.checked_add(run_tokens)?;
            Some((run_tokens, split_end))
        } else {
            None
        }
    } else if target_cap < tokens {
        let split_end = report.prompt_start.checked_add(target_cap)?;
        Some((target_cap, split_end))
    } else {
        None
    }
}

/// Fail-closed check ensuring `lane`'s front report is strictly non-terminal
/// (including `state.next < state.last_prefill` for MTP ladders).
#[inline]
pub(super) fn lane_supports_coexec_subchunk(
    lane: &Live,
    report: &crate::contract_stage::Report,
) -> bool {
    if report.sample
        || report.pending_input
        || report.boundary.is_some()
        || report.prompt_end <= report.prompt_start
        || report.prompt_end > lane.ids.len()
    {
        return false;
    }
    if let Some(state) = lane.mtp_prefill.as_ref() {
        if state.next >= state.last_prefill {
            return false;
        }
    }
    true
}

/// Fail-closed check ensuring `lane`'s front report is a sampling terminal
/// prefill rung wide enough to peel off a `coexec_prefill{C}` prefix while
/// leaving at least [`crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS`]
/// (`129`) tokens for the re-staged complete/terminal remainder.
#[inline]
pub(super) fn lane_supports_terminal_coexec_subchunk(
    lane: &Live,
    report: &crate::contract_stage::Report,
) -> bool {
    let tokens = report.prompt_end.saturating_sub(report.prompt_start);
    if !report.sample
        || report.pending_input
        || report.boundary.is_some()
        || tokens <= crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS
        || report.prompt_end > lane.ids.len()
    {
        return false;
    }
    if let Some(state) = lane.mtp_prefill.as_ref() {
        if state.next != state.last_prefill {
            return false;
        }
    }
    true
}

/// Splice `rem_frame` into `frame` at launch index `k + 1` after shifting every
/// trailing launch (`> k`) up by `+1` and dropping the superseded writes of
/// launch `k` (whose prefix sub-chunk has already executed).
pub(in crate::serve::dp_ep_wave) fn splice_subchunk_frame(
    frame: &mut ember_core::Frame,
    k: usize,
    rem_frame: ember_core::Frame,
) {
    frame.writes.retain_mut(|w| {
        if w.launch == k {
            false
        } else {
            if w.launch > k {
                w.launch = w.launch.saturating_add(1);
            }
            true
        }
    });
    frame.writes.reserve(rem_frame.writes.len());
    for mut w in rem_frame.writes {
        w.launch = k.saturating_add(1);
        frame.writes.push(w);
    }

    // `HostStage::launch` is 1-based (`1` precedes launch `0`), so launch `k`
    // corresponds to `host.launch == k + 1`.
    let host_k = k.saturating_add(1);
    frame.host.retain_mut(|h| {
        if h.launch == host_k {
            false
        } else {
            if h.launch > host_k {
                h.launch = h.launch.saturating_add(1);
            }
            true
        }
    });
    frame.host.reserve(rem_frame.host.len());
    for mut h in rem_frame.host {
        h.launch = host_k.saturating_add(1);
        frame.host.push(h);
    }

    // `launch_streams` is 1-based (index 0 unused; launch `k` lives at `k + 1`).
    if frame.launch_streams.len() > host_k {
        frame.launch_streams.insert(host_k, None);
    }
    frame.launches = frame.launches.max(host_k).saturating_add(1);
}

#[allow(clippy::too_many_arguments)]
pub(in crate::serve::dp_ep_wave) fn commit_coexec_subchunk_remainder(
    lane: &mut Live,
    is_mtp: bool,
    sub_report: crate::contract_stage::Report,
    rem_report: crate::contract_stage::Report,
    rem_frame: ember_core::Frame,
    sub_engram_rows: usize,
    rem_engram_rows: usize,
    rem_seq: i64,
    completion_frames: i64,
) {
    if is_mtp {
        let Some(state) = lane.mtp_prefill.as_mut() else {
            return;
        };
        let k = state.next;
        if k >= state.reports.len() {
            return;
        }
        splice_subchunk_frame(&mut state.frame, k, rem_frame);
        state.local_launches.shift_after(k);
        state.whole_ladder = false;
        state.page_table_window_len = 0;
        state.reports[k] = rem_report;
        state.reports.insert(k, sub_report);
        state.next = k.saturating_add(1);
        state.last_prefill = state.last_prefill.saturating_add(1);
        if k < state.engram_rows.len() {
            state.engram_rows[k] = rem_engram_rows;
            state.engram_rows.insert(k, sub_engram_rows);
        }
        state.bump_trailing_sequences(
            k.saturating_add(2),
            rem_seq.saturating_add(1),
            completion_frames,
        );
    } else {
        let Some(state) = lane.prefill.as_mut() else {
            return;
        };
        let k = state.next;
        if k >= state.reports.len() {
            return;
        }
        splice_subchunk_frame(&mut state.frame, k, rem_frame);
        state.local_launches.shift_after(k);
        state.staging.launch_index = None;
        state.first_rung = None;
        state.page_table_window_len = 0;
        state.whole_ladder = false;
        state.reports[k] = rem_report;
        state.reports.insert(k, sub_report);
        state.next = k.saturating_add(1);
        state.bump_trailing_sequences(
            k.saturating_add(2),
            rem_seq.saturating_add(1),
            completion_frames,
        );
    }
}

pub(in crate::serve::dp_ep_wave) enum PreparedCoexecRemainder {
    /// Remainder was validated in `O(1)` via `DirectPrefillPlan` with zero
    /// `FrameWrite` heap allocations; native/packed/CP execution streams its
    /// inputs directly into `WaveUpload` when launched.
    Deferred(crate::contract_stage::Report),
    /// Remainder was eagerly compiled pre-launch (non-direct contract).
    Materialized(ember_core::Frame, crate::contract_stage::Report),
}

impl Serving {
    /// True iff launching `graph` on `lane` must execute as a strict prefix
    /// sub-chunk of `lane`'s current prefill report (non-terminal rung with
    /// `target_cap < tokens`, or two-strip TBO terminal rung leaving at least
    /// `TERMINAL_PREFILL_MIN_TOKENS` for the re-staged terminal remainder).
    pub(super) fn is_coexec_subchunk_rung(&self, lane: &Live, graph: &str) -> bool {
        let Some((report, _)) = next_prefill_report(lane) else {
            return false;
        };
        if self
            .dp_ep_graph_index()
            .requires_complete_non_sampling_prefill(&report.graph, report.sample)
        {
            return false;
        }
        (lane_supports_coexec_subchunk(lane, report)
            || lane_supports_terminal_coexec_subchunk(lane, report))
            && coexec_subchunk_split_end(report, graph).is_some()
    }

    /// Execute the prefix sub-chunk `[prompt_start .. prompt_start + C)` of
    /// `lane`'s active non-terminal report on `graph` (`coexec_prefill{C}`),
    /// atomically re-staging and leaving `[prompt_start + C .. prompt_end)` at
    /// `state.reports[state.next]` for subsequent native, upcast, packed, or
    /// further sub-chunked co-execution steps.
    pub(super) fn dp_ep_run_coexec_subchunk_rung(
        &mut self,
        lane: &mut Live,
        graph: &str,
        refused_upcast: &mut BTreeSet<String>,
    ) -> Result<()> {
        self.note_plan_progress();
        let Some((report_graph, report_sample, report_pending_input, report_boundary, k)) =
            (if let Some(st) = lane.mtp_prefill.as_ref() {
                st.reports.get(st.next).map(|r| {
                    (
                        r.graph.clone(),
                        r.sample,
                        r.pending_input,
                        r.boundary,
                        st.next,
                    )
                })
            } else if let Some(st) = lane.prefill.as_ref() {
                st.reports.get(st.next).map(|r| {
                    (
                        r.graph.clone(),
                        r.sample,
                        r.pending_input,
                        r.boundary,
                        st.next,
                    )
                })
            } else {
                None
            })
        else {
            return self.launch_dp_ep_zero_live(graph);
        };
        let Some(spec) = upcast_engram::extract_upcast_rung(lane) else {
            return self.launch_dp_ep_zero_live(graph);
        };
        let Some(target_cap) = subchunk_capacity(graph) else {
            return self.launch_dp_ep_zero_live(graph);
        };
        let orig_start = spec.prompt_start;
        let orig_end = spec.prompt_end;
        let orig_tokens = orig_end.saturating_sub(orig_start);
        if self
            .dp_ep_graph_index()
            .requires_complete_non_sampling_prefill(&report_graph, report_sample)
        {
            return self.launch_dp_ep_zero_live(graph);
        }
        let split_plan = if report_sample {
            let mtp_ok = !spec.is_mtp
                || lane
                    .mtp_prefill
                    .as_ref()
                    .is_some_and(|st| st.next == st.last_prefill);
            if target_cap == 0
                || orig_end > lane.ids.len()
                || report_pending_input
                || report_boundary.is_some()
                || !mtp_ok
            {
                None
            } else {
                orig_tokens
                    .checked_sub(crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS)
                    .map(|mp| target_cap.min(mp))
                    .filter(|&rt| rt > 0)
                    .and_then(|rt| orig_start.checked_add(rt).map(|se| (rt, se)))
            }
        } else {
            let mtp_ok = !spec.is_mtp
                || lane
                    .mtp_prefill
                    .as_ref()
                    .is_some_and(|st| st.next < st.last_prefill);
            if target_cap == 0
                || target_cap >= orig_tokens
                || orig_end > lane.ids.len()
                || report_pending_input
                || report_boundary.is_some()
                || !mtp_ok
            {
                None
            } else {
                orig_start
                    .checked_add(target_cap)
                    .map(|se| (target_cap, se))
            }
        };
        let Some((run_tokens, split_end)) = split_plan else {
            // Never launch a sampling terminal rung onto a non-sampling
            // `coexec_prefill*` upcast path; fail closed to zero-live instead.
            if report_sample {
                return self.launch_dp_ep_zero_live(graph);
            }
            return self.dp_ep_run_upcast_prefill_rung(lane, graph, refused_upcast);
        };
        let rem_tokens = orig_end - split_end;
        let no_mtp = graph.ends_with("-no-mtp");
        let rem_graph = {
            let graph_index = self.dp_ep_graph_index();
            if report_sample {
                graph_index.smallest_wide_complete_prefill_for(rem_tokens, no_mtp, refused_upcast)
            } else {
                graph_index.smallest_wide_non_terminal_prefill_for(
                    rem_tokens,
                    no_mtp,
                    refused_upcast,
                )
            }
            .map(str::to_owned)
        }
        .unwrap_or_else(|| report_graph.clone());
        let cohort_seq = self.submission.max(spec.lane_seq).saturating_add(1).max(1);
        let rem_seq = cohort_seq.saturating_add(1);
        let completion_frames = self.completion_frame_count();

        #[cfg(test)]
        if let Some(script) = self.scripted.as_ref() {
            if script
                .prefill_errors
                .iter()
                .any(|(at, slot)| *at == k && *slot == lane.slot)
            {
                return Err(anyhow::anyhow!(
                    "injected prefill rung failure at launch {k} for slot {}",
                    lane.slot
                ));
            }
            if let Some(world) = self.rank_world_ref() {
                world.note_dp_ep_upcast_prefill();
            }
            if self.is_dp_ep_world() {
                self.launch(0, graph)?;
            }
            crate::serve::sim4::sleep_prefill();
            crate::serve::sim4::note_prefill(lane.slot, graph);
            self.submission = cohort_seq;
            self.spec_ready_at = None;
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            if lane.per_request.prefill_started.is_none() {
                lane.per_request.prefill_started = Some(std::time::Instant::now());
            }
            let frames = completion_frames.max(1);
            let sub_report = crate::contract_stage::Report {
                graph: graph.to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: orig_start,
                prompt_end: split_end,
                frame: cohort_seq.rem_euclid(frames) as usize,
                sequence: cohort_seq,
                boundary: None,
            };
            let rem_report = crate::contract_stage::Report {
                graph: rem_graph,
                bytes: 0,
                skipped: Vec::new(),
                sample: report_sample,
                pending_input: false,
                prompt_start: split_end,
                prompt_end: orig_end,
                frame: rem_seq.rem_euclid(frames) as usize,
                sequence: rem_seq,
                boundary: None,
            };
            commit_coexec_subchunk_remainder(
                lane,
                spec.is_mtp,
                sub_report,
                rem_report,
                ember_core::Frame::default(),
                0,
                0,
                rem_seq,
                completion_frames,
            );
            return Ok(());
        }
        #[cfg(not(test))]
        let _ = k;

        let eos_count = if lane.eos.suppresses(0) {
            0
        } else {
            self.eos.len()
        };

        let Some((sub_engram_rows, rem_engram_rows, prepared_rem)) = self
            .try_prepare_coexec_subchunk_remainder(
                lane,
                graph,
                &rem_graph,
                &report_graph,
                spec.is_mtp,
                report_sample,
                run_tokens,
                orig_tokens,
                split_end,
                orig_end,
                rem_seq,
                spec.execution_rows,
                eos_count,
                refused_upcast,
            )
        else {
            return self.launch_dp_ep_zero_live(graph);
        };

        let sub_lane_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: lane.slot,
            state_slot: lane.state_slot,
            generation: lane.resume.generation,
            consumed: orig_start as i64,
            tokens: &lane.ids[orig_start..split_end],
            pages: &lane.pages,
            sample: false,
            sampling: &lane.sampling,
            budget: lane.budget,
            eos_count,
        };
        let (frame, rung_report) = match self.stage_single_prefill_into_upload(
            graph,
            &sub_lane_ref,
            &lane.ids,
            cohort_seq,
            spec.execution_rows,
            true,
        ) {
            Ok(staged) => staged,
            Err(error) => {
                serve_err!(
                    "[  warn  ] DP-EP coexec sub-chunk.  {graph} ({run_tokens}/{orig_tokens} \
                     tokens) refused staging ({error:#}); falling back to zero-live participant"
                );
                if let Some(world) = self.rank_world_ref() {
                    world.note_dp_ep_upcast_refused();
                }
                refused_upcast.insert(graph.to_string());
                return self.launch_dp_ep_zero_live(graph);
            }
        };

        if let Some(world) = self.rank_world_ref() {
            world.note_dp_ep_upcast_prefill();
        }
        self.submission = cohort_seq;
        self.spec_ready_at = None;
        if lane.per_request.prefill_started.is_none() {
            lane.per_request.prefill_started = Some(std::time::Instant::now());
        }
        let raw_prearmed = upcast_engram::take_lane_prearmed_for_upcast(lane);
        self.prefill_launches = self.prefill_launches.saturating_add(1);

        let (enqueued_any, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "dp-ep coexec sub-chunk staging");
        let mut staged_owner = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, error)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                return Err(error);
            }
        };
        let use_lane_attn = lane_prefill_selected(self.lane_attn_available, true, graph);
        let exec = match self.ensure_built(graph, use_lane_attn, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                return Err(error);
            }
        };
        let sub_spec = UpcastRungSpec {
            is_mtp: spec.is_mtp,
            prompt_start: orig_start,
            prompt_end: split_end,
            sample: false,
            lane_seq: spec.lane_seq,
            execution_rows: spec.execution_rows,
            next_rung: Some(NextUpcastRung {
                graph: rem_graph.clone(),
                sequence: rem_seq,
                start: split_end,
                end: orig_end,
            }),
        };
        let wall_us = upcast_engram::launch_and_drain_upcast_rung(
            self,
            lane,
            &sub_spec,
            graph,
            exec,
            cohort_seq,
            rung_report.frame,
            run_tokens,
            raw_prearmed,
            &mut staged_owner,
            enqueued_any,
        )?;
        drop(staged_owner);
        self.note_gap_prefill(lane.slot, wall_us);
        if self.s.session.is_some() && !self.deterministic {
            self.prefill_rung_costs.observe(run_tokens, wall_us);
        }
        let (rem_frame, rem_report) = Self::into_coexec_subchunk_remainder(prepared_rem);
        commit_coexec_subchunk_remainder(
            lane,
            spec.is_mtp,
            rung_report,
            rem_report,
            rem_frame,
            sub_engram_rows,
            rem_engram_rows,
            rem_seq,
            completion_frames,
        );
        Ok(())
    }

    /// Fail-closed pre-launch preparation for a `coexec_prefill` sub-chunk:
    /// validates Engram row budgets and proves (in `O(1)` with zero heap
    /// allocations on `DirectPrefillPlan`-eligible graphs) or eagerly compiles
    /// the remainder `[split_end .. orig_end)` **before** touching
    /// `prefill_upload` or launching GPU work so any staging failure
    /// blacklists `graph`, increments `upcast_refused_steps`, and leaves
    /// `lane` completely untouched.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve::dp_ep_wave) fn try_prepare_coexec_subchunk_remainder(
        &mut self,
        lane: &Live,
        graph: &str,
        rem_graph: &str,
        orig_graph: &str,
        is_mtp: bool,
        rem_sample: bool,
        run_tokens: usize,
        orig_tokens: usize,
        split_end: usize,
        orig_end: usize,
        rem_seq: i64,
        execution_rows: u64,
        eos_count: usize,
        refused_upcast: &mut BTreeSet<String>,
    ) -> Option<(usize, usize, PreparedCoexecRemainder)> {
        let rem_tokens = orig_end.saturating_sub(split_end);
        let sub_engram_rows = if self.engram_full() && self.engram_consumes(graph) {
            match self.engram_rows_for(graph) {
                Ok(rows) => rows,
                Err(error) => {
                    serve_err!(
                        "[  warn  ] DP-EP coexec sub-chunk.  {graph} ({run_tokens}/{orig_tokens} \
                         tokens) Engram rows check failed ({error:#}); falling back to zero-live"
                    );
                    if let Some(world) = self.rank_world_ref() {
                        world.note_dp_ep_upcast_refused();
                    }
                    refused_upcast.insert(graph.to_string());
                    return None;
                }
            }
        } else {
            0
        };
        let rem_engram_rows = if is_mtp && self.engram_full() && self.engram_consumes(rem_graph) {
            match self.engram_rows_for(rem_graph) {
                Ok(rows) => rows,
                Err(error) => {
                    serve_err!(
                        "[  warn  ] DP-EP coexec sub-chunk.  remainder {rem_graph} ({rem_tokens} \
                         tokens) Engram rows check failed ({error:#}); falling back to zero-live"
                    );
                    if let Some(world) = self.rank_world_ref() {
                        world.note_dp_ep_upcast_refused();
                    }
                    refused_upcast.insert(graph.to_string());
                    if rem_graph != orig_graph {
                        refused_upcast.insert(rem_graph.to_string());
                    }
                    return None;
                }
            }
        } else {
            0
        };
        let rem_lane_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: lane.slot,
            state_slot: lane.state_slot,
            generation: lane.resume.generation,
            consumed: split_end as i64,
            tokens: &lane.ids[split_end..orig_end],
            pages: &lane.pages,
            sample: rem_sample,
            sampling: &lane.sampling,
            budget: lane.budget,
            eos_count,
        };
        let (contracts, plan, eos, cache) = self.contract_stage_parts();
        match crate::contract_stage::stage_single_prefill_rung_compiled_deferred(
            cache,
            contracts,
            plan,
            rem_graph,
            &rem_lane_ref,
            &lane.ids,
            eos,
            rem_seq,
            execution_rows,
        ) {
            Ok((_, rem_report, true)) => Some((
                sub_engram_rows,
                rem_engram_rows,
                PreparedCoexecRemainder::Deferred(rem_report),
            )),
            Ok((rem_frame, rem_report, false)) => Some((
                sub_engram_rows,
                rem_engram_rows,
                PreparedCoexecRemainder::Materialized(rem_frame, rem_report),
            )),
            Err(error) => {
                serve_err!(
                    "[  warn  ] DP-EP coexec sub-chunk.  remainder {rem_graph} ({rem_tokens} \
                     tokens) refused staging ({error:#}); falling back to zero-live participant"
                );
                if let Some(world) = self.rank_world_ref() {
                    world.note_dp_ep_upcast_refused();
                }
                refused_upcast.insert(graph.to_string());
                if rem_graph != orig_graph {
                    refused_upcast.insert(rem_graph.to_string());
                }
                None
            }
        }
    }

    /// Unwrap a prepared coexec remainder into `(Frame, Report)` with zero
    /// post-launch allocations for `DirectPrefillPlan`-deferred remainders.
    pub(in crate::serve::dp_ep_wave) fn into_coexec_subchunk_remainder(
        prepared: PreparedCoexecRemainder,
    ) -> (ember_core::Frame, crate::contract_stage::Report) {
        match prepared {
            PreparedCoexecRemainder::Materialized(rem_frame, rem_report) => (rem_frame, rem_report),
            PreparedCoexecRemainder::Deferred(rem_report) => {
                (ember_core::Frame::default(), rem_report)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::serve::dp_ep_wave::dp_ep_audit_tests::dp4_world;
    use crate::serve::dp_ep_wave::prefill_select::{
        lane_in_progress, FastU64Map, PrefillSelectContext,
    };
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
    use crate::serve::{MtpPrefillState, NetConn};

    fn graph_contract(name: &str, kind: u64) -> ember_core::GraphContract {
        ember_core::GraphContract {
            name: name.to_string(),
            kind,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        }
    }

    fn seed_coexec_graphs(serving: &mut Serving) {
        serving.contracts.model.graphs = [
            ("prefill512", crate::contract_stage::kind::PREFILL),
            ("prefill1024", crate::contract_stage::kind::PREFILL),
            ("prefill2048", crate::contract_stage::kind::PREFILL),
            ("prefill4096", crate::contract_stage::kind::PREFILL),
            (
                "terminal_prefill512",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "terminal_prefill1024",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "terminal_prefill2048",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "terminal_prefill4096",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            ("coexec_prefill512", crate::contract_stage::kind::PREFILL),
            ("coexec_prefill1024", crate::contract_stage::kind::PREFILL),
            ("coexec_prefill2048", crate::contract_stage::kind::PREFILL),
            ("coexec_prefill4096", crate::contract_stage::kind::PREFILL),
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
        ]
        .into_iter()
        .map(|(name, kind)| graph_contract(name, kind))
        .collect();
    }

    fn make_sim4_hooks(
        world: &Arc<crate::rank_group::RankWorld>,
        rank: usize,
    ) -> (
        crate::serve::sim4::Hooks,
        Arc<std::sync::Mutex<Vec<(u64, u64, String)>>>,
    ) {
        let launches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let hooks = crate::serve::sim4::Hooks {
            world: Arc::clone(world),
            rank,
            ordinal: 0,
            launches: Arc::clone(&launches),
            prefill_delay: std::time::Duration::ZERO,
            decode_delay: Arc::new(|_| std::time::Duration::ZERO),
            refuse_next_state: std::cell::Cell::new(false),
            perturbation: None,
            perturb_calls: std::cell::Cell::new(0),
            perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        (hooks, launches)
    }

    fn make_report(
        graph: &str,
        start: usize,
        end: usize,
        sample: bool,
        sequence: i64,
        boundary: Option<usize>,
    ) -> crate::contract_stage::Report {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: (sequence.rem_euclid(16)) as usize,
            sequence,
            boundary,
        }
    }

    fn make_frame_write(launch: usize, buffer: &str, val: i64) -> ember_core::frame::FrameWrite {
        ember_core::frame::FrameWrite {
            launch,
            buffer: buffer.to_string(),
            offset: 0,
            alloc: None,
            data: Some(val.to_le_bytes().to_vec()),
            len: 8,
            addr: 0,
            synchronous: false,
            stream: None,
        }
    }

    #[test]
    fn scripted_dense_subchunk_sequence_paces_4096_to_1024_512_2048_512_and_preserves_snapshot() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.begin_wave(1);
        seed_coexec_graphs(&mut serving);

        let (_peer, conn) = pair();
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = 701;
        lane.slot = 0;
        lane.ids = Arc::new((0u32..5120).collect());
        let mut st = pending_prefill_ladder(0, 5120);
        st.reports = vec![
            make_report("prefill4096", 0, 4096, false, 1, None),
            make_report("snapshot1", 0, 0, false, 2, Some(4096)),
            make_report("terminal_prefill1024", 4096, 5120, true, 3, None),
        ];
        st.frame.launches = 3;
        st.frame.writes = vec![
            make_frame_write(0, "token_ids", 0),
            make_frame_write(1, "submission_sequence", 2),
            make_frame_write(2, "submission_sequence", 3),
        ];
        st.next = 0;
        lane.prefill = Some(Box::new(st));

        assert!(!lane_in_progress(&lane));
        let mut refused = BTreeSet::new();

        // Step 1: pace 4096 down to coexec_prefill1024 -> runs [0..1024), leaves [1024..4096) on prefill4096.
        assert!(serving.is_coexec_subchunk_rung(&lane, "coexec_prefill1024"));
        serving
            .dp_ep_run_coexec_subchunk_rung(&mut lane, "coexec_prefill1024", &mut refused)
            .expect("step 1 subchunk 1024");
        assert!(
            lane_in_progress(&lane),
            "sub-chunked lane must immediately register as in-progress for SRPT protection"
        );
        let st = lane.prefill.as_ref().unwrap();
        assert_eq!(st.next, 1);
        assert_eq!(st.reports.len(), 4);
        assert_eq!(st.reports[0].graph, "coexec_prefill1024");
        assert_eq!(
            (st.reports[0].prompt_start, st.reports[0].prompt_end),
            (0, 1024)
        );
        assert_eq!(st.reports[1].graph, "prefill4096");
        assert_eq!(
            (st.reports[1].prompt_start, st.reports[1].prompt_end),
            (1024, 4096)
        );
        assert_eq!(st.reports[2].graph, "snapshot1");
        assert_eq!(st.reports[2].boundary, Some(4096));
        assert_eq!(st.reports[3].graph, "terminal_prefill1024");
        assert!(st.reports[0].sequence < st.reports[1].sequence);
        assert!(st.reports[1].sequence < st.reports[2].sequence);
        assert!(st.reports[2].sequence < st.reports[3].sequence);

        // Step 2: pace further down to coexec_prefill512 -> runs [1024..1536), leaves [1536..4096) (2560 tok -> prefill4096).
        serving
            .dp_ep_run_coexec_subchunk_rung(&mut lane, "coexec_prefill512", &mut refused)
            .expect("step 2 subchunk 512");
        let st = lane.prefill.as_ref().unwrap();
        assert_eq!(st.next, 2);
        assert_eq!(
            (st.reports[1].prompt_start, st.reports[1].prompt_end),
            (1024, 1536)
        );
        assert_eq!(st.reports[2].graph, "prefill4096");
        assert_eq!(
            (st.reports[2].prompt_start, st.reports[2].prompt_end),
            (1536, 4096)
        );

        // Step 3: sibling decode lightens -> ramp up to coexec_prefill2048 -> runs [1536..3584), leaves [3584..4096) (512 tok -> prefill512!).
        serving
            .dp_ep_run_coexec_subchunk_rung(&mut lane, "coexec_prefill2048", &mut refused)
            .expect("step 3 subchunk 2048");
        let st = lane.prefill.as_ref().unwrap();
        assert_eq!(st.next, 3);
        assert_eq!(
            (st.reports[2].prompt_start, st.reports[2].prompt_end),
            (1536, 3584)
        );
        assert_eq!(
            st.reports[3].graph, "prefill512",
            "512-tok remainder must re-target cleanly down to prefill512"
        );
        assert_eq!(
            (st.reports[3].prompt_start, st.reports[3].prompt_end),
            (3584, 4096)
        );

        // Step 4: final 512-tok remainder is now a whole-rung coexec_prefill512 (not a sub-chunk!).
        assert!(!serving.is_coexec_subchunk_rung(&lane, "coexec_prefill512"));
        let mut lanes = vec![lane];
        let mut first_seen = FastU64Map::default();
        first_seen.insert(701, 0);
        let ctx = PrefillSelectContext::continuous_with(&first_seen, 5);
        serving
            .dp_ep_run_active_prefill_rung(&mut lanes, "coexec_prefill512", &mut refused, ctx)
            .expect("step 4 final 512 remainder via whole-rung upcast");
        let st = lanes[0].prefill.as_ref().unwrap();
        assert_eq!(st.next, 4);
        assert_eq!(st.reports[3].graph, "coexec_prefill512");
        assert_eq!(
            (st.reports[3].prompt_start, st.reports[3].prompt_end),
            (3584, 4096)
        );
        assert_eq!(st.reports[4].graph, "snapshot1");
        assert_eq!(st.reports[4].boundary, Some(4096));
        assert_eq!(st.reports[5].graph, "terminal_prefill1024");
    }

    #[test]
    fn commit_subchunk_remainder_splices_mtp_frame_engram_rows_last_prefill_and_host_stages() {
        let (_peer, conn) = pair();
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = 808;
        lane.slot = 2;
        lane.ids = Arc::new((0u32..6144).collect());

        let mut frame = ember_core::Frame {
            writes: vec![
                make_frame_write(0, "init_cmd", 1),
                make_frame_write(1, "token_ids_old_k1", 111),
                make_frame_write(2, "submission_sequence", 3),
                make_frame_write(3, "submission_sequence", 4),
            ],
            host: vec![
                ember_core::frame::HostStage {
                    launch: 1,
                    addr: 0x100,
                    bytes: vec![1],
                },
                ember_core::frame::HostStage {
                    launch: 2,
                    addr: 0x200,
                    bytes: vec![2],
                },
                ember_core::frame::HostStage {
                    launch: 3,
                    addr: 0x300,
                    bytes: vec![3],
                },
            ],
            launch_streams: vec![None, Some(10), Some(20), Some(30), Some(40)],
            launches: 4,
            unresolved: Vec::new(),
        };
        let reports = vec![
            make_report("init1", 0, 0, false, 1, None),
            make_report("prefill4096", 0, 4096, false, 2, None),
            make_report("snapshot1", 0, 0, false, 3, Some(4096)),
            make_report("terminal_prefill2048", 4096, 6144, true, 4, None),
        ];
        let _ = &mut frame;
        lane.mtp_prefill = Some(Box::new(MtpPrefillState {
            frame,
            local_launches: Default::default(),
            reports,
            next: 1,
            last_prefill: 3,
            resume: lane.resume,
            slot: 2,
            state_slot: 3,
            execution_rows: 1,
            prompt_len: 6144,
            budget: 64,
            eos: crate::serve::EosPolicy::default(),
            host_stop: false,
            cache_boundary: 4096,
            admission: None,
            first_token: -1,
            engram_rows: vec![0, 4096, 0, 2048],
            prearmed: None,
            whole_ladder: true,
            cohort: 1,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 48,
            virtual_transfers: Default::default(),
        }));

        let rem_frame = ember_core::Frame {
            writes: vec![
                make_frame_write(0, "token_ids_rem_3072", 222),
                make_frame_write(0, "submission_sequence", 11),
            ],
            host: vec![ember_core::frame::HostStage {
                launch: 1,
                addr: 0x222,
                bytes: vec![9],
            }],
            launch_streams: Vec::new(),
            launches: 1,
            unresolved: Vec::new(),
        };
        let sub_report = make_report("coexec_prefill1024", 0, 1024, false, 10, None);
        let rem_report = make_report("prefill4096", 1024, 4096, false, 11, None);

        commit_coexec_subchunk_remainder(
            &mut lane, true, sub_report, rem_report, rem_frame, 1024, 4096, 11, 16,
        );

        let st = lane.mtp_prefill.as_ref().unwrap();
        assert_eq!(st.next, 2);
        assert_eq!(st.last_prefill, 4, "last_prefill must shift by +1");
        assert!(!st.whole_ladder);
        assert_eq!(st.page_table_window_len, 0);
        assert_eq!(st.engram_rows, vec![0, 1024, 4096, 0, 2048]);
        assert_eq!(st.reports.len(), 5);
        assert_eq!(st.reports[1].graph, "coexec_prefill1024");
        assert_eq!(st.reports[2].graph, "prefill4096");
        assert_eq!(
            (st.reports[2].prompt_start, st.reports[2].prompt_end),
            (1024, 4096)
        );
        assert_eq!(st.reports[3].graph, "snapshot1");
        assert_eq!(st.reports[3].sequence, 12);
        assert_eq!(st.reports[4].graph, "terminal_prefill2048");
        assert_eq!(st.reports[4].sequence, 13);

        // Verify LaunchIndex maps every launch cleanly:
        // 0 = init1, 1 = completed subchunk (empty), 2 = spliced rem_frame, 3 = snapshot1 (seq 12), 4 = terminal (seq 13).
        let li = st.frame.launch_index();
        assert_eq!(li.indices(0).len(), 1);
        assert_eq!(li.indices(1).len(), 0);
        assert_eq!(li.indices(2).len(), 2);
        assert!(li
            .indices(2)
            .iter()
            .any(|&i| st.frame.writes[i].buffer == "token_ids_rem_3072"));
        assert_eq!(li.indices(3).len(), 1);
        assert_eq!(
            st.frame.writes[li.indices(3)[0]].data.as_deref(),
            Some(12i64.to_le_bytes().as_slice())
        );
        assert_eq!(li.indices(4).len(), 1);
        assert_eq!(
            st.frame.writes[li.indices(4)[0]].data.as_deref(),
            Some(13i64.to_le_bytes().as_slice())
        );

        // Verify HostStage 1-based shift: launch 1 untouched, old launch 2 replaced by rem at launch 3, old launch 3 shifted to 4.
        let host_launches: Vec<(usize, u64)> =
            st.frame.host.iter().map(|h| (h.launch, h.addr)).collect();
        assert_eq!(host_launches, vec![(1, 0x100), (4, 0x300), (3, 0x222)]);
        assert_eq!(st.frame.launches, 5);
        assert_eq!(
            st.frame.launch_streams,
            vec![None, Some(10), None, Some(20), Some(30), Some(40)]
        );
    }

    #[test]
    fn coexec_terminal_targets_never_split_even_oversized_reports() {
        let sampling = make_report("terminal_prefill2048", 512, 2112, true, 2, None);
        let encoder = make_report("prefill2048", 512, 2112, false, 2, None);
        for cap in [256, 512, 1024] {
            for suffix in ["", "-no-mtp"] {
                let graph = format!("coexec_terminal_prefill{cap}{suffix}");
                assert_eq!(coexec_subchunk_split_end(&sampling, &graph), None);
                assert_eq!(coexec_subchunk_split_end(&encoder, &graph), None);
            }
        }
    }

    #[test]
    fn coexec_terminal_upcast_publishes_once_for_entire_sampling_window() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.begin_wave(1);
        seed_coexec_graphs(&mut serving);
        let graph = "coexec_terminal_prefill1024";
        serving.contracts.model.graphs.push(graph_contract(
            graph,
            crate::contract_stage::kind::TERMINAL_PREFILL,
        ));
        let (_peer, conn) = pair();
        let mut lane = test_live(NetConn::new(conn));
        lane.slot = 0;
        lane.streaming = false;
        lane.budget = 10;
        lane.ids = Arc::new((0u32..1112).collect());
        let mut state = pending_prefill_ladder(512, 1112);
        state.reports[0] = make_report("terminal_prefill1024", 512, 1112, true, 2, None);
        lane.prefill = Some(Box::new(state));
        serving
            .scripted
            .as_mut()
            .unwrap()
            .prefill_publications
            .push((0, 0, vec![11], 11));

        let meta = serving
            .dp_ep_run_active_prefill_rung_with_meta(
                std::slice::from_mut(&mut lane),
                graph,
                &mut BTreeSet::new(),
                PrefillSelectContext::closed(),
            )
            .unwrap();
        assert_eq!(meta, Some((1112, 600)));
        assert!(lane.prefill.is_none());
        assert_eq!(lane.out, vec![11]);
    }

    #[test]
    fn subchunk_refuses_terminal_and_mtp_last_prefill_fail_closed() {
        let (_peer, conn) = pair();
        let mut lane = test_live(NetConn::new(conn));
        lane.ids = Arc::new(vec![5u32; 4096]);
        let non_term = make_report("prefill4096", 0, 4096, false, 1, None);
        let term = make_report("terminal_prefill4096", 0, 4096, true, 1, None);
        let snap = make_report("snapshot1", 0, 4096, false, 1, Some(4096));

        let term_short = make_report("prefill256", 0, 129, true, 1, None);
        assert_eq!(
            coexec_subchunk_split_end(&non_term, "coexec_prefill1024"),
            Some((1024, 1024))
        );
        assert_eq!(
            coexec_subchunk_split_end(&non_term, "coexec_prefill4096"),
            None
        );
        assert_eq!(
            coexec_subchunk_split_end(&term, "coexec_prefill1024"),
            Some((1024, 1024))
        );
        assert_eq!(
            coexec_subchunk_split_end(&term_short, "coexec_prefill512"),
            None
        );
        assert_eq!(coexec_subchunk_split_end(&snap, "coexec_prefill1024"), None);
        assert!(lane_supports_coexec_subchunk(&lane, &non_term));
        assert!(!lane_supports_coexec_subchunk(&lane, &term));
        assert!(lane_supports_terminal_coexec_subchunk(&lane, &term));
        assert!(!lane_supports_terminal_coexec_subchunk(&lane, &term_short));

        // MTP lane with next == last_prefill must refuse sub-chunking fail-closed.
        lane.mtp_prefill = Some(Box::new(MtpPrefillState {
            frame: ember_core::Frame::default(),
            local_launches: Default::default(),
            reports: vec![make_report("prefill4096", 0, 4096, false, 1, None)],
            next: 0,
            last_prefill: 0,
            resume: lane.resume,
            slot: 0,
            state_slot: 1,
            execution_rows: 1,
            prompt_len: 4096,
            budget: 16,
            eos: crate::serve::EosPolicy::default(),
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows: vec![4096],
            prearmed: None,
            whole_ladder: false,
            cohort: 1,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }));
        assert!(!lane_supports_coexec_subchunk(&lane, &non_term));
    }

    #[test]
    fn subchunk_prelaunch_remainder_refusal_keeps_lane_intact_and_records_refusal() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.scripted = None; // exercise non-scripted pre-launch compile/refusal path
        serving.begin_wave(1);
        seed_coexec_graphs(&mut serving);

        let (_peer, conn) = pair();
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = 909;
        lane.slot = 0;
        lane.ids = Arc::new((0u32..5120).collect());
        let mut st = pending_prefill_ladder(0, 5120);
        st.reports = vec![
            make_report("prefill4096", 0, 4096, false, 1, None),
            make_report("terminal_prefill1024", 4096, 5120, true, 2, None),
        ];
        st.next = 0;
        lane.prefill = Some(Box::new(st));

        // 1. Valid remainder contract compiles cleanly with exact [1024..4096) bounds.
        let mut refused = BTreeSet::new();
        let before_refused = world.dp_ep_step_telemetry().upcast_refused_steps;
        let ok = serving.try_prepare_coexec_subchunk_remainder(
            &lane,
            "coexec_prefill1024",
            "prefill4096",
            "prefill4096",
            false,
            false,
            1024,
            4096,
            1024,
            4096,
            2,
            1,
            0,
            &mut refused,
        );
        let (sub_rows, rem_rows, prepared) =
            ok.expect("valid remainder contract must prepare cleanly");
        assert_eq!((sub_rows, rem_rows), (0, 0));
        assert!(
            matches!(prepared, PreparedCoexecRemainder::Deferred(_)),
            "direct-eligible remainder contract must skip Frame allocation"
        );
        let (rem_frame, rem_report) = Serving::into_coexec_subchunk_remainder(prepared);
        assert!(rem_frame.writes.is_empty());
        assert_eq!(
            (rem_report.prompt_start, rem_report.prompt_end),
            (1024, 4096)
        );
        assert_eq!(rem_report.sequence, 2);
        assert!(refused.is_empty());

        // 2. Unstageable/undeclared remainder fails closed BEFORE touching GPU or mutating
        // `lane.prefill`, blacklists both `coexec_prefill1024` and the bad re-targeted
        // remainder graph in `refused_upcast`, and increments `upcast_refused_steps` so
        // subsequent coexec buckets skip the bad remainder target immediately.
        let prepared = serving.try_prepare_coexec_subchunk_remainder(
            &lane,
            "coexec_prefill1024",
            "prefill_missing",
            "prefill4096",
            false,
            false,
            1024,
            4096,
            1024,
            4096,
            2,
            1,
            0,
            &mut refused,
        );
        assert!(prepared.is_none());
        assert!(
            refused.contains("coexec_prefill1024"),
            "pre-launch remainder refusal must blacklist graph in refused_upcast"
        );
        assert!(
            refused.contains("prefill_missing"),
            "pre-launch remainder refusal must blacklist bad re-targeted rem_graph"
        );
        assert_eq!(
            world.dp_ep_step_telemetry().upcast_refused_steps,
            before_refused + 1
        );
        let st_after = lane.prefill.as_ref().unwrap();
        assert_eq!(st_after.next, 0, "lane state must be untouched on refusal");
        assert_eq!(st_after.reports.len(), 2);
        assert_eq!(st_after.reports[0].graph, "prefill4096");
        assert_eq!(
            (
                st_after.reports[0].prompt_start,
                st_after.reports[0].prompt_end
            ),
            (0, 4096)
        );
    }

    #[test]
    fn subchunk_deferred_remainder_direct_dsv41_lookahead_matches_eager_and_refuses_overflow_prelaunch(
    ) {
        use ember_core::plan::{Allocation, BufferBinding, LoadPlan};
        use ember_core::stage_contract::indexing;

        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.scripted = None;
        serving.begin_wave(1);

        let mk_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64, off: u64| BufferBinding {
            name: name.to_string(),
            device: Some("device-0".to_string()),
            offset: Some(off),
            capacity: cap,
            dtype: dtype.to_string(),
            shape,
            arena_selector: None,
        };
        let mk_in = |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
            name: name.to_string(),
            tensor: None,
            source,
            indexing: idx,
            padding,
            value_offset: 0,
        };
        let direct_inputs = vec![
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("query_lengths", 5, indexing::SUBMISSION_ROW, 0),
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("page_tables", 14, indexing::REQUEST_ROW, -1),
            mk_in("token_ids", 7, indexing::PACKED_TOKEN, 0),
            mk_in(
                "lookahead_token_ids",
                ember_core::contract::PROMPT_LOOKAHEAD_TOKEN,
                indexing::PACKED_TOKEN,
                0,
            ),
            mk_in(
                "lookahead_query_lengths",
                ember_core::contract::PROMPT_LOOKAHEAD_LENGTH,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, -1),
        ];
        serving.contracts.model.graphs = vec![
            ember_core::GraphContract {
                name: "coexec_prefill1024".to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: direct_inputs.clone(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
            ember_core::GraphContract {
                name: "prefill4096".to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: direct_inputs.clone(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
            ember_core::GraphContract {
                name: "prefill2048".to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: direct_inputs,
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            },
        ];
        // `token_ids` capacity = 3072 tokens (24,576 B), `lookahead_token_ids` = 1024 tokens (8,192 B).
        serving.plan_override = Some(LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x100_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 3,
            concurrency: 8,
            state_pool_bytes: 0,
            scheduler_buffers: 8,
            buffers: vec![
                mk_buf("row_slot_ids", "int32", vec![8], 32, 0),
                mk_buf("query_lengths", "int32", vec![8], 32, 64),
                mk_buf("live_rows", "int32", vec![1], 4, 128),
                mk_buf("page_tables", "int32", vec![8, 64], 2048, 256),
                mk_buf("token_ids", "int64", vec![3072], 24_576, 4096),
                mk_buf("lookahead_token_ids", "int64", vec![1024], 8192, 32_768),
                mk_buf("lookahead_query_lengths", "int32", vec![8], 32, 45_056),
                mk_buf("sampling_grammar_mask", "uint32", vec![8, 64], 2048, 49_152),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        });

        let (_peer, conn) = pair();
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = 910;
        lane.slot = 2;
        lane.pages = vec![0, 1, 2, 3, 4, 5, 6, 7];
        lane.ids = Arc::new((0u32..5120).collect());
        let mut st = pending_prefill_ladder(0, 5120);
        st.reports = vec![make_report("prefill4096", 0, 4096, false, 1, None)];
        st.next = 0;
        lane.prefill = Some(Box::new(st));

        // 1. Valid 3072-token remainder on DSV4.1 lookahead contract takes zero-alloc `Deferred`,
        //    and post-launch materialization is byte-for-byte identical to eager staging.
        let mut refused = BTreeSet::new();
        let prepared = serving
            .try_prepare_coexec_subchunk_remainder(
                &lane,
                "coexec_prefill1024",
                "prefill4096",
                "prefill4096",
                false,
                false,
                1024,
                4096,
                1024,
                4096,
                2,
                1,
                0,
                &mut refused,
            )
            .expect("valid DSV4.1 lookahead remainder must pass pre-launch gate");
        assert!(
            matches!(prepared.2, PreparedCoexecRemainder::Deferred(_)),
            "DSV4.1 lookahead prefill graph must hit DirectPrefillPlan Deferred gate"
        );
        assert!(refused.is_empty());

        let (deferred_frame, deferred_report) = Serving::into_coexec_subchunk_remainder(prepared.2);
        assert!(
            deferred_frame.writes.is_empty(),
            "direct-eligible coexec remainder must emit 0 FrameWrites"
        );

        let eager_lane_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: lane.slot,
            state_slot: lane.state_slot,
            generation: lane.resume.generation,
            consumed: 1024,
            tokens: &lane.ids[1024..4096],
            pages: &lane.pages,
            sample: false,
            sampling: &lane.sampling,
            budget: lane.budget,
            eos_count: 0,
        };
        let (contracts, plan, eos, cache) = serving.contract_stage_parts();
        let (_eager_frame, eager_report) = crate::contract_stage::prefill_single_rung_compiled(
            cache,
            contracts,
            plan,
            "prefill4096",
            &eager_lane_ref,
            &lane.ids,
            eos,
            2,
            1,
        )
        .expect("eager reference compile");
        assert_eq!(deferred_report.bytes, eager_report.bytes);
        assert_eq!(deferred_report.sequence, eager_report.sequence);
        assert_eq!(deferred_report.frame, eager_report.frame);
        assert_eq!(
            (deferred_report.prompt_start, deferred_report.prompt_end),
            (1024, 4096)
        );

        // 2. Remainder overflowing `token_ids` capacity (3584 > 3072) fails closed PRE-LAUNCH!
        let before_refused = world.dp_ep_step_telemetry().upcast_refused_steps;
        let overflow = serving.try_prepare_coexec_subchunk_remainder(
            &lane,
            "coexec_prefill1024",
            "prefill2048",
            "prefill4096",
            false,
            false,
            512,
            4096,
            512,
            4096,
            2,
            1,
            0,
            &mut refused,
        );
        assert!(
            overflow.is_none(),
            "capacity overflow must refuse pre-launch"
        );
        assert!(refused.contains("coexec_prefill1024"));
        assert!(refused.contains("prefill2048"));
        assert_eq!(
            world.dp_ep_step_telemetry().upcast_refused_steps,
            before_refused + 1
        );

        // 3. Missing pages (`lane.pages.is_empty()`) fails closed PRE-LAUNCH!
        refused.clear();
        lane.pages.clear();
        let no_pages = serving.try_prepare_coexec_subchunk_remainder(
            &lane,
            "coexec_prefill1024",
            "prefill4096",
            "prefill4096",
            false,
            false,
            1024,
            4096,
            1024,
            4096,
            2,
            1,
            0,
            &mut refused,
        );
        assert!(no_pages.is_none(), "empty pages must refuse pre-launch");
        assert!(refused.contains("coexec_prefill1024"));
        assert_eq!(
            world.dp_ep_step_telemetry().upcast_refused_steps,
            before_refused + 2
        );
    }

    #[test]
    fn four_rank_lockstep_launch_gate_executes_coexec_subchunks_with_sibling_zero_live() {
        let world = dp4_world();
        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let fp1 =
            crate::rank_group::dp_ep_step_fingerprint(1, 1, "coexec_prefill1024", &[1024, 0, 0, 0]);
        let fp2 =
            crate::rank_group::dp_ep_step_fingerprint(1, 2, "coexec_prefill512", &[512, 0, 0, 0]);
        let fp3 =
            crate::rank_group::dp_ep_step_fingerprint(1, 3, "coexec_prefill2048", &[2048, 0, 0, 0]);
        let fp4 =
            crate::rank_group::dp_ep_step_fingerprint(1, 4, "coexec_prefill512", &[512, 0, 0, 0]);
        let steps = [
            ("coexec_prefill1024", fp1),
            ("coexec_prefill512", fp2),
            ("coexec_prefill2048", fp3),
            ("coexec_prefill512", fp4),
        ];

        let rank_graphs: Vec<Vec<String>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world_r = Arc::clone(&world);
                let cfg_r = cfg.clone();
                handles.push(scope.spawn(move || {
                    let (hooks, launches) = make_sim4_hooks(&world_r, rank);
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        seed_coexec_graphs(&mut serving);
                        let mut refused = BTreeSet::new();
                        if rank == 0 {
                            let (_peer, conn) = pair();
                            let mut lane = test_live(NetConn::new(conn));
                            lane.lane_uid = 1001;
                            lane.slot = 0;
                            lane.ids = Arc::new((0u32..5120).collect());
                            let mut st = pending_prefill_ladder(0, 5120);
                            st.reports = vec![
                                make_report("prefill4096", 0, 4096, false, 1, None),
                                make_report("terminal_prefill1024", 4096, 5120, true, 2, None),
                            ];
                            st.next = 0;
                            lane.prefill = Some(Box::new(st));
                            let mut lanes = vec![lane];
                            let first_seen: FastU64Map<u64> =
                                [(1001u64, 0u64)].into_iter().collect();
                            for (step_idx, &(graph, fp)) in steps.iter().enumerate() {
                                serving.launch_fingerprint = Some(fp);
                                serving.launch_gate_graph = Some(graph.to_string());
                                let ctx = PrefillSelectContext::continuous_with(
                                    &first_seen,
                                    step_idx as u64,
                                );
                                serving
                                    .dp_ep_run_active_prefill_rung(
                                        &mut lanes,
                                        graph,
                                        &mut refused,
                                        ctx,
                                    )
                                    .expect("owner rank lockstep coexec sub-chunk succeeds");
                            }
                            let st = lanes[0].prefill.as_ref().unwrap();
                            assert_eq!(st.next, 4);
                            assert_eq!(st.reports.len(), 5);
                            assert_eq!(st.reports[4].graph, "terminal_prefill1024");
                            assert_eq!(
                                (st.reports[4].prompt_start, st.reports[4].prompt_end),
                                (4096, 5120)
                            );
                        } else {
                            for &(graph, fp) in &steps {
                                serving.launch_fingerprint = Some(fp);
                                serving.launch_gate_graph = Some(graph.to_string());
                                serving
                                    .launch_dp_ep_zero_live(graph)
                                    .expect("sibling rank lockstep zero-live succeeds");
                            }
                        }
                    });
                    let out = launches
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|r| r.2.clone())
                        .collect::<Vec<_>>();
                    out
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("rank thread panicked"))
                .collect()
        });
        let expected = vec![
            "coexec_prefill1024".to_string(),
            "coexec_prefill512".to_string(),
            "coexec_prefill2048".to_string(),
            "coexec_prefill512".to_string(),
        ];
        for (rank, graphs) in rank_graphs.iter().enumerate() {
            assert_eq!(
                graphs, &expected,
                "rank {rank} LaunchGate sequence must match lockstep coexec sub-chunks"
            );
        }
    }

    #[test]
    fn terminal_two_strip_coexec_subchunk_preserves_min_tokens_sample_flag_and_retargets_single_strip(
    ) {
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp4-ep4 contract")
        .with_ep_hetero_recv_tokens(8_192)
        .expect("hetero")
        .with_ep_tbo_contract(1_023, 8_192, 1_024)
        .expect("tbo")
        .with_ep_coexec_prefill_max_tokens(2_048)
        .expect("coexec_max");
        let world = Arc::new(crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap());
        world.install_parallelism(contract).unwrap();
        world.init_dp_ep_router(64, 16_384);

        let cfg = SimConfig {
            official_contract: true,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        serving.begin_wave(1);
        seed_coexec_graphs(&mut serving);
        // Add single-strip complete `prefill256` (no `terminal_prefill256` twin).
        serving.contracts.model.graphs.push(graph_contract(
            "prefill256",
            crate::contract_stage::kind::PREFILL,
        ));

        let (_peer, conn) = pair();
        let mut refused = BTreeSet::new();

        // 1. 600-token two-strip `terminal_prefill1024`: `coexec_prefill512` runs
        //    471 tokens (`sample=false`), leaving exactly 129 tokens
        //    (`TERMINAL_PREFILL_MIN_TOKENS`) re-targeted to single-strip `prefill256` (`sample=true`).
        let mut lane_600 = test_live(NetConn::new(conn));
        lane_600.lane_uid = 2001;
        lane_600.slot = 0;
        lane_600.ids = Arc::new((0u32..600).collect());
        let mut st_600 = pending_prefill_ladder(0, 600);
        st_600.reports = vec![make_report("terminal_prefill1024", 0, 600, true, 1, None)];
        st_600.next = 0;
        lane_600.prefill = Some(Box::new(st_600));

        // Verify offer emission + lane selection parity under `tbo_min = 1024`.
        let mut first_seen = FastU64Map::default();
        let mut rep = crate::rank_group::DpEpRankStepReport::default();
        rep.ep_coexec_prefill_max_tokens = 2_048;
        rep.ep_prefill_tbo_min_tokens = 1_024;
        let _ = serving.dp_ep_prefill_offers(
            std::slice::from_ref(&lane_600),
            &refused,
            &refused,
            true,
            8_192,
            &mut first_seen,
            1,
            &mut rep,
        );
        assert_eq!(rep.coexec_prefill_candidates.len(), 1);
        assert_eq!(rep.coexec_prefill_candidates[0].graph, "coexec_prefill512");
        assert_eq!(rep.coexec_prefill_candidates[0].tokens, 471);

        let mut lanes = vec![lane_600];
        let ctx = PrefillSelectContext::continuous_with(&first_seen, 1);
        assert!(serving.is_coexec_subchunk_rung(&lanes[0], "coexec_prefill512"));
        let gate_world = Arc::new(crate::rank_group::RankWorld::new(vec![0]).unwrap());
        let (hooks, _) = make_sim4_hooks(&gate_world, 0);
        crate::serve::sim4::with_hooks(hooks, || {
            serving
                .dp_ep_run_active_prefill_rung(&mut lanes, "coexec_prefill512", &mut refused, ctx)
                .expect("600-tok terminal subchunk via coexec_prefill512");
        });
        let st = lanes[0].prefill.as_ref().unwrap();
        assert_eq!(st.next, 1);
        assert_eq!(st.reports.len(), 2);
        assert_eq!(st.reports[0].graph, "coexec_prefill512");
        assert!(!st.reports[0].sample);
        assert_eq!(
            (st.reports[0].prompt_start, st.reports[0].prompt_end),
            (0, 471)
        );
        assert_eq!(st.reports[1].graph, "prefill256");
        assert!(
            st.reports[1].sample,
            "remainder must stay sampling terminal"
        );
        assert_eq!(
            (st.reports[1].prompt_start, st.reports[1].prompt_end),
            (471, 600)
        );
        // Now on single-strip `prefill256` (129 tokens): must emit ZERO coexec offers!
        let mut rep_after = crate::rank_group::DpEpRankStepReport::default();
        rep_after.ep_coexec_prefill_max_tokens = 2_048;
        rep_after.ep_prefill_tbo_min_tokens = 1_024;
        let _ = serving.dp_ep_prefill_offers(
            &lanes,
            &refused,
            &refused,
            true,
            8_192,
            &mut first_seen,
            2,
            &mut rep_after,
        );
        assert!(
            rep_after.coexec_prefill_candidates.is_empty(),
            "single-strip prefill256 remainder must not emit coexec offers"
        );

        // 2. MTP two-strip `terminal_prefill2048` (1,800 tokens, `next == last_prefill`):
        //    Step 1: `coexec_prefill1024` runs [0..1024), leaves [1024..1800) (`terminal_prefill1024`, sample=true, last_prefill=1).
        //    Step 2: `coexec_prefill512` runs [1024..1536), leaves [1536..1800) (264 tok -> single-strip `terminal_prefill512`, sample=true, last_prefill=2).
        let (_peer2, conn2) = pair();
        let mut mtp_lane = test_live(NetConn::new(conn2));
        mtp_lane.lane_uid = 2002;
        mtp_lane.slot = 1;
        mtp_lane.ids = Arc::new((0u32..1_800).collect());
        mtp_lane.mtp_prefill = Some(Box::new(MtpPrefillState {
            frame: ember_core::Frame::default(),
            local_launches: Default::default(),
            reports: vec![make_report(
                "terminal_prefill2048",
                0,
                1_800,
                true,
                10,
                None,
            )],
            next: 0,
            last_prefill: 0,
            resume: mtp_lane.resume,
            slot: 1,
            state_slot: 1,
            execution_rows: 1,
            prompt_len: 1_800,
            budget: 16,
            eos: crate::serve::EosPolicy::default(),
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows: vec![2_048],
            prearmed: None,
            whole_ladder: false,
            cohort: 1,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }));
        let (hooks_mtp, _) = make_sim4_hooks(&gate_world, 0);
        crate::serve::sim4::with_hooks(hooks_mtp, || {
            serving
                .dp_ep_run_coexec_subchunk_rung(&mut mtp_lane, "coexec_prefill1024", &mut refused)
                .expect("MTP terminal step 1 coexec_prefill1024");
        });
        {
            let st = mtp_lane.mtp_prefill.as_ref().unwrap();
            assert_eq!((st.next, st.last_prefill), (1, 1));
            assert_eq!(st.reports[1].graph, "terminal_prefill1024");
            assert!(st.reports[1].sample);
            assert_eq!(
                (st.reports[1].prompt_start, st.reports[1].prompt_end),
                (1_024, 1_800)
            );
        }
        let (hooks_mtp2, _) = make_sim4_hooks(&gate_world, 0);
        crate::serve::sim4::with_hooks(hooks_mtp2, || {
            serving
                .dp_ep_run_coexec_subchunk_rung(&mut mtp_lane, "coexec_prefill512", &mut refused)
                .expect("MTP terminal step 2 coexec_prefill512");
        });
        {
            let st = mtp_lane.mtp_prefill.as_ref().unwrap();
            assert_eq!((st.next, st.last_prefill), (2, 2));
            assert_eq!(st.reports[2].graph, "terminal_prefill512");
            assert!(st.reports[2].sample);
            assert_eq!(
                (st.reports[2].prompt_start, st.reports[2].prompt_end),
                (1_536, 1_800)
            );
        }

        // 3. Non-scripted pre-launch compilation of a sampling terminal remainder
        //    must produce `rem_report.sample == true` and exact `[split_end..orig_end)`.
        serving.scripted = None;
        let (_peer3, conn3) = pair();
        let mut live_term = test_live(NetConn::new(conn3));
        live_term.lane_uid = 2003;
        live_term.slot = 0;
        live_term.ids = Arc::new((0u32..1_800).collect());
        let prepared = serving
            .try_prepare_coexec_subchunk_remainder(
                &live_term,
                "coexec_prefill1024",
                "terminal_prefill1024",
                "terminal_prefill2048",
                false,
                true,
                1_024,
                1_800,
                1_024,
                1_800,
                12,
                1,
                0,
                &mut refused,
            )
            .expect("sampling terminal remainder must compile cleanly");
        let (_rem_frame, rem_report) = Serving::into_coexec_subchunk_remainder(prepared.2);
        assert!(rem_report.sample);
        assert_eq!(
            (rem_report.prompt_start, rem_report.prompt_end),
            (1_024, 1_800)
        );
        assert_eq!(rem_report.graph, "terminal_prefill1024");
    }

    #[test]
    fn coexec_subchunk_refuses_presnapshot_complete_prefill_fail_closed() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.contracts.model = crate::contract_stage::terminal_39dbfb93_contract();
        let (_peer, conn) = pair();
        let mut live = test_live(NetConn::new(conn));
        live.ids = Arc::new((0u32..4_096).collect());
        live.mtp_prefill = Some(Box::new(crate::serve::MtpPrefillState {
            frame: ember_core::Frame::default(),
            local_launches: Default::default(),
            reports: vec![
                crate::contract_stage::Report {
                    graph: "terminal_prefill2048".to_string(),
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: false,
                    pending_input: false,
                    prompt_start: 0,
                    prompt_end: 2_048,
                    frame: 0,
                    sequence: 1,
                    boundary: None,
                },
                crate::contract_stage::Report {
                    graph: "snapshot1".to_string(),
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: false,
                    pending_input: false,
                    prompt_start: 0,
                    prompt_end: 0,
                    frame: 1,
                    sequence: 2,
                    boundary: Some(2_048),
                },
                crate::contract_stage::Report {
                    graph: "terminal_prefill2048".to_string(),
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: true,
                    pending_input: false,
                    prompt_start: 2_048,
                    prompt_end: 4_096,
                    frame: 0,
                    sequence: 3,
                    boundary: None,
                },
            ],
            next: 0,
            last_prefill: 2,
            resume: live.resume,
            slot: live.slot,
            state_slot: live.state_slot,
            execution_rows: 1,
            prompt_len: 4_096,
            budget: 16,
            eos: live.eos,
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows: vec![0, 0, 0],
            prearmed: None,
            whole_ladder: false,
            cohort: 1,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }));
        assert!(
            !serving.is_coexec_subchunk_rung(&live, "coexec_prefill1024"),
            "pre-snapshot terminal_prefill2048 (sample=false) must never sub-chunk into encoder-only coexec_prefill1024"
        );
    }
}
