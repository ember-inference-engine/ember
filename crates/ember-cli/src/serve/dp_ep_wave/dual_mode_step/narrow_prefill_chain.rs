//! Depth-2 event-fenced multi-chunk narrow prefill chaining and 4-rank
//! `STAGING_FRAMES == 2` Engram prearming (`david/ember#2008`, `#998`).
//!
//! Previously, every single `narrow-prefill*` / `narrow-terminal_prefill*`
//! chunk executed one synchronous `cuStreamSynchronize` plus two cross-rank
//! barriers (`exchange_outcomes` + `agree_step`), and the 3 follower ranks
//! never prearmed Engram (stalling `LaunchGate` on synchronous Engram gathers
//! for every multi-chunk narrow prefill).
//!
//! When [`crate::dual_mode::live::select_narrow_prefill_chain`] elects a
//! contiguous chain `[r_0, r_1, ..., r_{m-1}]` on one Narrow lane (for example
//! cold multi-chunk prompts when no decode lane waits, or a `[chunk, tail]`
//! suffix finishing within `NARROW_MAX_PREFILL_STREAK`), all `W` ranks execute
//! the chain back-to-back on `self.stream` with:
//!
//! 1. **Double-bank pinned staging** (`prefill_upload` <-> `prefill_upload_alt`)
//!    swapped when deferring rung `i` so rung `i + 1` packs into idle host
//!    memory while rung `i` executes on GPU.
//! 2. **Event-fenced depth-2 retirement** (`arm_spec_launch_events` +
//!    `wait_event_watched(&prev.end_event)`), retiring rung `i - 1` while rung
//!    `i` executes on GPU with zero intermediate `cuStreamSynchronize` or
//!    cross-rank barriers.
//! 3. **Strict `STAGING_FRAMES == 2` 4-rank Engram prearming** on BOTH owner
//!    and all 3 follower ranks: rung `i - 1`'s Engram ticket is retired and
//!    proven idle before `prefetch_prefill_lookahead(i + 1, whole_ladder=true)`
//!    arms the alternate Engram staging frame.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use super::narrow_cp4_tail::{
    plan_narrow_cp4_coalesce_span, select_partial_cp4_tail, NarrowCp4Span,
};
use super::upcast_engram;
use super::{
    dual_mode_lane_id, lane_device_eos_count, lane_is_dense_ready, lane_is_spec_ready,
    lane_remaining_budget, DualModeEpochState, Live, Serving,
};
use crate::dual_mode::live::{
    narrow_prefill_chain_fingerprint, DualModeOutcomeReport, NarrowPrefillChainRung,
    NarrowPrefillRungInfo, MAX_NARROW_PREFILL_CHAIN_TAIL,
};
use crate::dual_mode::runtime::NarrowStepOutcome;
use crate::engram_delivery::EngramTicketGuard;
use crate::serve::mtp::wave_upload::PageableUploadOwner;
use crate::serve::prefill::pipeline::{can_pipeline_prefill_rung, PrefillPipelineEligibility};
use crate::serve::{DenseEvent, PrearmedEngram, Shape};

/// Deferred in-flight owner rung waiting for event-fenced retirement while
/// rung `i + 1` executes on GPU.
struct PendingNarrowOwnerRung {
    graph: String,
    is_mtp: bool,
    chain_idx: usize,
    prompt_start: usize,
    prompt_end: usize,
    prearmed_tag: &'static str,
    stage_us: u64,
    copy_us: u64,
    launch_us: u64,
    cohort_seq: i64,
    rung_frame: usize,
    boundary: Option<usize>,
    consumed_reports: usize,
    launch_began: Instant,
    perf_started: Instant,
    host_return_shadow: bool,
    begin_event: DenseEvent,
    end_event: DenseEvent,
    engram_guard: Option<EngramTicketGuard>,
    staged_owner: PageableUploadOwner,
}

/// CPU-side ladder advancement deferred until *after* `chain_idx + 1`'s Engram
/// lookahead has been armed so owner and follower ranks arrive symmetrically
/// at `SharedEngramGather::stage_window`.
struct RetiredOwnerPostLaunch {
    graph: String,
    is_mtp: bool,
    cohort_seq: i64,
    rung_frame: usize,
    boundary: Option<usize>,
    consumed_reports: usize,
}

/// Deferred in-flight follower rung waiting for event-fenced retirement while
/// rung `i + 1` executes on GPU.
struct PendingNarrowMirrorRung {
    graph: String,
    chain_idx: usize,
    prompt_start: usize,
    prompt_end: usize,
    prearmed_tag: &'static str,
    stage_us: u64,
    copy_us: u64,
    launch_us: u64,
    perf_started: Instant,
    begin_event: DenseEvent,
    end_event: DenseEvent,
    engram_guard: Option<EngramTicketGuard>,
    staged_owner: PageableUploadOwner,
}

/// Immutable snapshot of a follower `LiveMirror`'s staging inputs across a
/// chained narrow prefill step (cloned once so `&mut Serving` is unblocked).
struct MirrorChainSnapshot {
    narrow_slot: usize,
    state_slot: i64,
    generation: i64,
    ids: Arc<Vec<u32>>,
    pages: Vec<i32>,
    sampling: ember_core::stage::Sampling,
    budget: u32,
    eos_count: usize,
    grammar_mask: Option<Arc<[u32]>>,
}

/// Map every executed [`NarrowPrefillChainRung`] in `steps` onto its exact
/// contiguous slice of owner `reports[cursor..end_cursor]`, validating that
/// interior reports never sample, transfer state or cross a boundary.
/// Only a signed CP4 terminal may consume the final sampling report.
///
/// Returns `(per_step_spans, after_cursor)` where each entry is
/// `(consumed_reports, max_boundary)`.
fn resolve_owner_chain_spans(
    reports: &[crate::contract_stage::Report],
    start_next: usize,
    last_prefill: Option<usize>,
    steps: &[NarrowPrefillChainRung],
    graph_index: &crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex,
) -> Result<(Vec<(usize, Option<usize>)>, usize)> {
    let mut cursor = start_next;
    let mut spans = Vec::with_capacity(steps.len());
    for (step_idx, step) in steps.iter().enumerate() {
        let first = reports.get(cursor).with_context(|| {
            format!(
                "owner narrow prefill chain step {step_idx} ({}) cursor {cursor} past {} reports",
                step.graph,
                reports.len()
            )
        })?;
        anyhow::ensure!(
            first.prompt_start == step.prompt_start,
            "owner narrow prefill chain step {step_idx} ({}) prompt_start {} != report[{cursor}] {}",
            step.graph,
            step.prompt_start,
            first.prompt_start,
        );
        let mut end_cursor = cursor;
        let mut prev_end = first.prompt_start;
        let mut max_boundary: Option<usize> = None;
        while let Some(rep) = reports.get(end_cursor) {
            if end_cursor > cursor && rep.prompt_start != prev_end {
                break;
            }
            if rep.prompt_end <= rep.prompt_start || rep.prompt_end > step.prompt_end {
                break;
            }
            if let Some(b) = rep.boundary {
                max_boundary = Some(max_boundary.map_or(b, |cur| cur.max(b)));
            }
            prev_end = rep.prompt_end;
            end_cursor += 1;
            if prev_end == step.prompt_end {
                break;
            }
        }
        let consumed = end_cursor.saturating_sub(cursor);
        anyhow::ensure!(
            consumed >= 1 && prev_end == step.prompt_end,
            "owner narrow prefill chain step {step_idx} ({}) span {}..{} does not align with \
             owner reports starting at index {cursor}",
            step.graph,
            step.prompt_start,
            step.prompt_end,
        );
        let cp_terminal =
            crate::prefill_policy::cp4_terminal_prefill_capacity(&step.graph).is_some();
        if cp_terminal {
            let closing = &reports[end_cursor - 1];
            anyhow::ensure!(
                step.sample
                    && step_idx + 1 == steps.len()
                    && closing.sample
                    && !closing.pending_input
                    && !graph_index.is_state_transfer(&closing.graph)
                    && last_prefill.is_none_or(|last| last == end_cursor - 1)
                    && graph_index.cp4_terminal_for(
                        step.prompt_end - step.prompt_start,
                        usize::MAX,
                        !step.is_mtp && closing.graph.ends_with("-no-mtp"),
                    ) == Some(step.graph.as_str()),
                "invalid CP4 terminal step {step_idx} ({})",
                step.graph,
            );
        }
        if consumed > 1 {
            anyhow::ensure!(
                !step.sample || cp_terminal,
                "only a CP4 terminal may coalesce a sampling narrow prefill step"
            );
            let interior_end = end_cursor - usize::from(cp_terminal);
            for (offset, rep) in reports[cursor..interior_end].iter().enumerate() {
                let idx = cursor + offset;
                anyhow::ensure!(
                    !rep.sample
                        && !rep.pending_input
                        && rep.boundary.is_none()
                        && !graph_index.is_state_transfer(&rep.graph)
                        && !graph_index
                            .requires_complete_non_sampling_prefill(&rep.graph, rep.sample)
                        && last_prefill != Some(idx),
                    "coalesced narrow prefill step {step_idx} ({}) cannot span terminal, boundary, \
                     or state-transfer report at index {idx} ({})",
                    step.graph,
                    rep.graph,
                );
            }
        }
        spans.push((consumed, max_boundary));
        cursor = end_cursor;
    }
    Ok((spans, cursor))
}

/// A coalesced terminal must retire at the original sampling report, not
/// the first encoder report: MTP admission keys off `next == last_prefill`.
fn position_terminal_report(lane: &mut Live, step: &NarrowPrefillChainRung, consumed: usize) {
    let (next, reports) = if step.is_mtp {
        let st = lane.mtp_prefill.as_mut().expect("validated MTP chain");
        (&mut st.next, &mut st.reports)
    } else {
        let st = lane.prefill.as_mut().expect("validated dense chain");
        (&mut st.next, &mut st.reports)
    };
    *next += consumed - 1;
    reports[*next].prompt_start = step.prompt_start;
}

/// Advance `lane`'s prefill ladder cursor past the remaining `consumed_reports - 1`
/// reports coalesced into a single `CP4-EP4` launch (after
/// `finish_packed_lane_post_launch` already stepped `state.next` by `1`) and
/// keep trailing ladder sequences strictly monotonic.
fn advance_coalesced_owner_reports(
    lane: &mut Live,
    is_mtp: bool,
    consumed_reports: usize,
    cohort_seq: i64,
    completion_frames: i64,
) {
    if consumed_reports <= 1 {
        return;
    }
    let extra = consumed_reports - 1;
    if is_mtp {
        if let Some(state) = lane.mtp_prefill.as_mut() {
            state.next = state.next.saturating_add(extra).min(state.reports.len());
            state.bump_trailing_sequences(
                state.next,
                cohort_seq.saturating_add(1),
                completion_frames,
            );
        }
    } else if let Some(state) = lane.prefill.as_mut() {
        state.next = state.next.saturating_add(extra).min(state.reports.len());
        state.bump_trailing_sequences(state.next, cohort_seq.saturating_add(1), completion_frames);
    }
}

/// Restore a partially-consumed non-CP `PendingPrefetch` into an internal
/// Narrow chain slot (`chain_prearmed` or `next_mirror_prearmed`) whenever
/// `next_start..next_end` is a prefix of (or equals) `pending`'s remaining
/// window; drops `pending` fail-closed otherwise.
fn restore_narrow_chain_prefix_slice(
    dest: &mut Option<PrearmedEngram>,
    next_graph: &str,
    next_seq: i64,
    next_start: usize,
    next_end: usize,
    pending: crate::engram_delivery::PendingPrefetch,
) {
    if next_end > next_start
        && pending
            .remaining_window()
            .is_some_and(|(rem_start, rem_end)| rem_start == next_start && next_end <= rem_end)
    {
        *dest = Some(PrearmedEngram::Gathered {
            graph: next_graph.to_owned(),
            sequence: next_seq,
            pending,
        });
    }
}

/// Maximum Narrow `cp4_prefill{T}` chunk span when at least one active
/// Narrow decoding lane is mid-response (`Refs #2516 c141094`): caps each CP4
/// step to `cp4_prefill4096` (`1,024` local tokens/GPU, ~95 ms) instead of
/// `cp4_prefill16384` (~358 ms) while preserving full `cp4_prefill16384`
/// throughput when no decoders are active.
pub(super) const NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS: usize = 4_096;

impl Serving {
    /// Fail-closed lane eligibility predicate for live Narrow `CP4-EP4`
    /// (`cp4_prefill{T}`) execution. Keeps `--deterministic`, refused restores,
    /// prompt logprobs, and multimodal lanes on the baseline `narrow-prefill*`
    /// path.
    fn lane_eligible_for_narrow_cp4(&self, lane: &Live) -> bool {
        !self.deterministic
            && !lane.restore_refused()
            && lane.logprobs.is_none()
            && !lane.had_images
            && lane.images.is_empty()
            && lane.media.is_empty()
            && !lane.mtp_prefill.as_ref().is_some_and(|st| st.media)
    }

    /// Coalesce contiguous reports starting at `reports[start_idx]` into either
    /// a high-utilization partial-live `cp4_prefill{T}` closing tail (leaving
    /// `129..=130` tokens for a tiny `narrow-prefill256` / `<= 512` closing
    /// terminal) or the widest exact-fit report-aligned `cp4_prefill{T}` rung.
    #[allow(clippy::too_many_arguments)]
    fn narrow_cp4_coalesce_span<'a>(
        parallelism: &ember_core::ParallelismContract,
        graph_index: &'a crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex,
        reports: &[crate::contract_stage::Report],
        start_idx: usize,
        ids_len: usize,
        is_mtp: bool,
        is_media: bool,
        prompt_logprobs: bool,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Option<NarrowCp4Span<'a>> {
        plan_narrow_cp4_coalesce_span(
            parallelism,
            graph_index,
            reports,
            start_idx,
            ids_len,
            is_mtp,
            is_media,
            prompt_logprobs,
            cp4_max_tokens_cap,
        )
    }

    /// Build `DualModeLaneReport::next_narrow_prefill` (and fallback
    /// `next_wide_prefill_graph`) for one owner lane's next pending prefill
    /// report, transparently upgrading eligible non-terminal multi-chunk spans
    /// (and high-utilization closing tails) to live `CP4-EP4` (`cp4_prefill{T}`)
    /// when the package declares it.
    #[cfg(test)]
    pub(super) fn build_next_narrow_prefill_rung(
        &self,
        graph_index: &crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex,
        lane: &Live,
        is_mtp: bool,
        rep: &crate::contract_stage::Report,
    ) -> (Option<NarrowPrefillRungInfo>, Option<bool>, Option<String>) {
        self.build_next_narrow_prefill_rung_with_cp4_cap(graph_index, lane, is_mtp, rep, None)
    }

    pub(super) fn build_next_narrow_prefill_rung_with_cp4_cap(
        &self,
        graph_index: &crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex,
        lane: &Live,
        is_mtp: bool,
        rep: &crate::contract_stage::Report,
        cp4_max_tokens_cap: Option<usize>,
    ) -> (Option<NarrowPrefillRungInfo>, Option<bool>, Option<String>) {
        if self.lane_eligible_for_narrow_cp4(lane) {
            if let Some(world) = self.rank_world_ref() {
                let state_reports = if is_mtp {
                    lane.mtp_prefill
                        .as_ref()
                        .map(|st| (st.reports.as_slice(), st.next))
                } else {
                    lane.prefill
                        .as_ref()
                        .map(|st| (st.reports.as_slice(), st.next))
                };
                if let Some((reports, start_next)) = state_reports {
                    if let Some(span) = Self::narrow_cp4_coalesce_span(
                        &world.parallelism(),
                        graph_index,
                        reports,
                        start_next,
                        lane.ids.len(),
                        is_mtp,
                        false,
                        false,
                        cp4_max_tokens_cap,
                    ) {
                        let chain_tail = if let Some((term_graph, term_start, term_end)) =
                            span.closing_terminal
                        {
                            vec![NarrowPrefillChainRung {
                                graph: term_graph.to_owned(),
                                prompt_start: term_start,
                                prompt_end: term_end,
                                sample: true,
                                is_mtp,
                            }]
                        } else {
                            self.collect_narrow_prefill_chain_tail_from_index(
                                graph_index,
                                lane,
                                is_mtp,
                                span.prompt_end,
                                start_next.saturating_add(span.consumed_reports),
                                cp4_max_tokens_cap,
                            )
                        };
                        return (
                            Some(NarrowPrefillRungInfo {
                                graph: span.graph.to_owned(),
                                prompt_start: span.prompt_start,
                                prompt_end: span.prompt_end,
                                complete: span.prompt_end == lane.ids.len(),
                                sample: span.prompt_end == lane.ids.len(),
                                is_mtp,
                                packable: false,
                                chain_tail,
                            }),
                            None,
                            None,
                        );
                    }
                }
            }
        }
        let tokens = rep.prompt_end.saturating_sub(rep.prompt_start).max(1);
        let is_final = rep.prompt_end >= lane.ids.len();
        let pre_snapshot_complete =
            graph_index.requires_complete_non_sampling_prefill(&rep.graph, is_final);
        let need_terminal = is_final || pre_snapshot_complete;
        let no_mtp = !is_mtp && rep.graph.ends_with("-no-mtp");
        if let Some(narrow_g) = graph_index.narrow_prefill_graph_for(tokens, need_terminal, no_mtp)
        {
            let complete = graph_index.resolve(narrow_g).is_complete_prefill;
            let packable = !pre_snapshot_complete
                && crate::serve::packed_prefill::lane_report_packable_fields(lane, rep)
                && graph_index.is_prefill_graph(&rep.graph);
            let chain_tail = self.collect_narrow_prefill_chain_tail_with_index_and_cp4_cap(
                graph_index,
                lane,
                is_mtp,
                rep,
                cp4_max_tokens_cap,
            );
            (
                Some(NarrowPrefillRungInfo {
                    graph: narrow_g.to_owned(),
                    prompt_start: rep.prompt_start,
                    prompt_end: rep.prompt_end,
                    complete,
                    sample: is_final,
                    is_mtp,
                    packable,
                    chain_tail,
                }),
                None,
                None,
            )
        } else {
            (None, None, Some(rep.graph.clone()))
        }
    }

    /// World-invariant active-decoder CP4 chunk cap at the start of
    /// `apply_narrow_joins`.
    ///
    /// Every already-enrolled Narrow decoding lane exists identically as an
    /// owned spec/dense-ready lane in `lives` (on its owner rank) and as a
    /// `budget > 0 && pending_token >= 0` mirror in `epoch.mirrors` (on the
    /// other `W - 1` ranks). Evaluating this once before the assignment loop
    /// keeps owner and mirror chunk-0 Engram prearms 100% aligned so all `W`
    /// ranks coalesce `cp4_prefill4096` 4->1 instead of prearming and
    /// discarding `cp4_prefill16384` when a long cold prompt joins alongside
    /// active decoders.
    pub(super) fn narrow_join_active_decode_cp4_cap(
        &self,
        epoch: &DualModeEpochState,
        lives: &[Live],
    ) -> Option<usize> {
        let has_active_decoder = lives.iter().any(|l| {
            !l.done
                && !l.host_return_pending()
                && epoch
                    .enrolled_lanes
                    .contains(&dual_mode_lane_id(self.rank, l.lane_uid))
                && (lane_is_spec_ready(l) || lane_is_dense_ready(l))
        }) || epoch
            .mirrors
            .values()
            .any(|m| m.budget > 0 && m.pending_token >= 0);
        has_active_decoder.then_some(NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS)
    }

    /// Predict a newly joined follower mirror's first Narrow prefill rung
    /// `(graph, start, end)` so all `W` ranks arm chunk-0 Deferred Engram
    /// prefetch symmetrically inside `apply_narrow_joins` (coalescing 4->1 via
    /// `SharedEngramGather::stage_window` while overlapping `init*`/`restore*`
    /// and `exchange_phase2_sync`). Any window mismatch fails closed inside
    /// `upcast_engram::take_upcast_prearmed_pending`.
    #[cfg(test)]
    pub(super) fn predict_mirror_first_narrow_rung(
        &self,
        ids_len: usize,
        hydrated_tokens: usize,
        initial_narrow_wave: bool,
        is_mtp: bool,
    ) -> Option<(String, usize, usize)> {
        self.predict_mirror_first_narrow_rung_with_cp4_cap(
            ids_len,
            hydrated_tokens,
            initial_narrow_wave,
            is_mtp,
            None,
        )
    }

    pub(super) fn predict_mirror_first_narrow_rung_with_cp4_cap(
        &self,
        ids_len: usize,
        hydrated_tokens: usize,
        initial_narrow_wave: bool,
        is_mtp: bool,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Option<(String, usize, usize)> {
        let remaining = ids_len.saturating_sub(hydrated_tokens);
        if remaining == 0 {
            return None;
        }
        let graph_index = self.dp_ep_graph_index();
        let narrow_max = graph_index.narrow_max_prefill_chunk()?;
        let boot = usize::try_from(self.prefill_chunk)
            .unwrap_or(usize::MAX)
            .max(1);
        let admission = self.admission_prefill_chunk.max(1);
        let cap = narrow_max.min(if initial_narrow_wave { boot } else { admission });
        if !self.deterministic {
            if let Some(world) = self.rank_world_ref() {
                let parallelism = world.parallelism();
                let mut effective_max = parallelism
                    .ep_cp_prefill_max_tokens()
                    .min(cap.saturating_mul(4));
                if let Some(max_cap) = cp4_max_tokens_cap {
                    effective_max = effective_max.min(max_cap);
                }
                if parallelism.supports_cp_group(4) {
                    if let Some(graph) =
                        graph_index.cp4_terminal_for(remaining, effective_max, !is_mtp)
                    {
                        return Some((graph.to_owned(), hydrated_tokens, ids_len));
                    }
                }
                let partial_tail = select_partial_cp4_tail(
                    &parallelism,
                    &graph_index,
                    remaining,
                    effective_max,
                    !is_mtp,
                )
                .or_else(|| {
                    if !is_mtp {
                        select_partial_cp4_tail(
                            &parallelism,
                            &graph_index,
                            remaining,
                            effective_max,
                            false,
                        )
                    } else {
                        None
                    }
                });
                if let Some((graph, enc_tokens, _)) = partial_tail {
                    return Some((
                        graph.to_owned(),
                        hydrated_tokens,
                        hydrated_tokens.saturating_add(enc_tokens),
                    ));
                }
                let empty_refused = BTreeSet::new();
                let cp4_probe =
                    crate::serve::dp_ep_wave::prefill_select::select_narrow_cp4_upgrade(
                        &parallelism,
                        &graph_index,
                        remaining,
                        !is_mtp,
                        false,
                        false,
                        &empty_refused,
                    )
                    .map(|(_, widest)| (!is_mtp, widest))
                    .or_else(|| {
                        if !is_mtp {
                            crate::serve::dp_ep_wave::prefill_select::select_narrow_cp4_upgrade(
                                &parallelism,
                                &graph_index,
                                remaining,
                                false,
                                false,
                                false,
                                &empty_refused,
                            )
                            .map(|(_, widest)| (false, widest))
                        } else {
                            None
                        }
                    });
                if let Some((no_mtp, widest_cap)) = cp4_probe {
                    let mut effective_max = widest_cap.min(cap.saturating_mul(4));
                    if let Some(max_cap) = cp4_max_tokens_cap {
                        effective_max = effective_max.min(max_cap);
                    }
                    let full_chunks = remaining.saturating_sub(1) / cap;
                    let mut best: Option<(&str, usize)> = None;
                    for k in 1..=full_chunks {
                        let span = k.saturating_mul(cap);
                        if span > effective_max {
                            break;
                        }
                        if let Some((graph, matched_cap)) = graph_index
                            .widest_non_terminal_cp_prefill_for(
                                4,
                                remaining,
                                no_mtp,
                                span,
                                &empty_refused,
                            )
                        {
                            if matched_cap == span {
                                best = Some((graph, span));
                            }
                        }
                    }
                    if let Some((graph, span)) = best {
                        return Some((
                            graph.to_owned(),
                            hydrated_tokens,
                            hydrated_tokens.saturating_add(span),
                        ));
                    }
                }
            }
        }
        let take = remaining.min(cap);
        let end = hydrated_tokens.saturating_add(take);
        let is_final = end >= ids_len;
        let graph = graph_index
            .narrow_prefill_graph_for(take, is_final, !is_mtp)
            .or_else(|| graph_index.narrow_prefill_graph_for(take, is_final, false))?
            .to_owned();
        Some((graph, hydrated_tokens, end))
    }

    /// Resolve the owner lane's leading Narrow `cp4_prefill{T}` span (if any)
    /// under `cp4_max_tokens_cap`, matching `build_next_narrow_prefill_rung_with_cp4_cap`
    /// and `predict_mirror_first_narrow_rung_with_cp4_cap`.
    fn plan_owner_first_narrow_cp4_span(
        &self,
        lane: &Live,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Option<(String, usize, usize)> {
        if !self.lane_eligible_for_narrow_cp4(lane) {
            return None;
        }
        self.rank_world_ref().and_then(|world| {
            let graph_index = self.dp_ep_graph_index();
            let (reports, start_next, is_mtp) = if let Some(st) = lane.mtp_prefill.as_ref() {
                (st.reports.as_slice(), st.next, true)
            } else if let Some(st) = lane.prefill.as_ref() {
                (st.reports.as_slice(), st.next, false)
            } else {
                return None;
            };
            let first_idx = (start_next..reports.len())
                .find(|&i| !graph_index.is_state_transfer(&reports[i].graph))?;
            let span = Self::narrow_cp4_coalesce_span(
                &world.parallelism(),
                &graph_index,
                reports,
                first_idx,
                lane.ids.len(),
                is_mtp,
                false,
                false,
                cp4_max_tokens_cap,
            )?;
            Some((span.graph.to_owned(), span.prompt_start, span.prompt_end))
        })
    }

    /// Arm chunk-0 Deferred Engram prefetch on an owner lane joining Narrow
    /// mode, matching `predict_mirror_first_narrow_rung_with_cp4_cap`
    /// (`cp4_prefill{T}` when live Narrow CP4 coalescing applies, or the
    /// baseline first Engram rung otherwise) so all `W` ranks coalesce 4->1 via
    /// `SharedEngramGather::stage_window`.
    pub(super) fn prefetch_first_narrow_engram_rung(
        &mut self,
        lane: &mut Live,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Result<()> {
        if self.engram_delivery.is_none() {
            return Ok(());
        }
        let cp4_target = self
            .plan_owner_first_narrow_cp4_span(lane, cp4_max_tokens_cap)
            .filter(|(graph, _, _)| self.engram_consumes(graph));
        let Live {
            ids,
            prefill,
            mtp_prefill,
            ..
        } = lane;
        if let Some((graph, start, end)) = cp4_target {
            if let Some(state) = mtp_prefill.as_mut() {
                return self.prefetch_prefill_lookahead(
                    ids,
                    &graph,
                    0,
                    start,
                    end,
                    false,
                    &mut state.prearmed,
                );
            } else if let Some(state) = prefill.as_mut() {
                return self.prefetch_prefill_lookahead(
                    ids,
                    &graph,
                    0,
                    start,
                    end,
                    false,
                    &mut state.prearmed,
                );
            }
            return Ok(());
        }
        if let Some(state) = mtp_prefill.as_mut() {
            self.prefetch_first_engram_rung(ids, &state.reports, false, &mut state.prearmed)?;
        } else if let Some(state) = prefill.as_mut() {
            self.prefetch_first_engram_rung(ids, &state.reports, false, &mut state.prearmed)?;
        }
        Ok(())
    }

    /// Collect contiguous continuation `cp4_prefill*` / `narrow-prefill*` /
    /// `narrow-terminal_prefill*` rungs following `first_rep` on `lane` for
    /// `DualModeLaneReport::next_narrow_prefill.chain_tail`.
    ///
    /// Fails closed to an empty tail under `--deterministic`, refused restore,
    /// per-token logprobs, state-transfer rungs, or when `first_rep` is already
    /// the final sampling rung.
    fn collect_narrow_prefill_chain_tail_with_index_and_cp4_cap(
        &self,
        graph_index: &crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex,
        lane: &Live,
        is_mtp: bool,
        first_rep: &crate::contract_stage::Report,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Vec<NarrowPrefillChainRung> {
        if self.deterministic
            || lane.restore_refused()
            || lane.logprobs.is_some()
            || first_rep.prompt_end >= lane.ids.len()
            || graph_index.is_state_transfer(&first_rep.graph)
        {
            return Vec::new();
        }
        let start_next = if is_mtp {
            let Some(st) = lane.mtp_prefill.as_ref() else {
                return Vec::new();
            };
            st.next
        } else {
            let Some(st) = lane.prefill.as_ref() else {
                return Vec::new();
            };
            st.next
        };
        self.collect_narrow_prefill_chain_tail_from_index(
            graph_index,
            lane,
            is_mtp,
            first_rep.prompt_end,
            start_next.saturating_add(1),
            cp4_max_tokens_cap,
        )
    }

    /// Collect continuation rungs starting at report index `start_idx` after
    /// `initial_prev_end`, coalescing eligible non-terminal multi-report spans
    /// into `cp4_prefill{T}` rungs whenever live Narrow CP4 is active.
    fn collect_narrow_prefill_chain_tail_from_index(
        &self,
        graph_index: &crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex,
        lane: &Live,
        is_mtp: bool,
        initial_prev_end: usize,
        start_idx: usize,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Vec<NarrowPrefillChainRung> {
        if self.deterministic
            || lane.restore_refused()
            || lane.logprobs.is_some()
            || initial_prev_end >= lane.ids.len()
        {
            return Vec::new();
        }
        let reports = if is_mtp {
            let Some(st) = lane.mtp_prefill.as_ref() else {
                return Vec::new();
            };
            st.reports.as_slice()
        } else {
            let Some(st) = lane.prefill.as_ref() else {
                return Vec::new();
            };
            st.reports.as_slice()
        };
        let cp4_parallelism = self
            .lane_eligible_for_narrow_cp4(lane)
            .then(|| self.rank_world_ref().map(|w| w.parallelism()))
            .flatten();
        let mut tail = Vec::new();
        let mut prev_end = initial_prev_end;
        let mut idx = start_idx;
        // Collect one extra rung beyond `MAX_NARROW_PREFILL_CHAIN_TAIL` so
        // `decide_dual_mode_step` can broadcast `next_after_chain` to all `W`
        // ranks for 4-rank coalesced chain-boundary Engram prearming.
        let collect_cap = MAX_NARROW_PREFILL_CHAIN_TAIL.saturating_add(1);
        while tail.len() < collect_cap {
            let Some(next_rep) = reports.get(idx) else {
                break;
            };
            if graph_index.is_state_transfer(&next_rep.graph)
                || next_rep.prompt_start != prev_end
                || next_rep.prompt_end <= next_rep.prompt_start
                || next_rep.prompt_end > lane.ids.len()
            {
                break;
            }
            if let Some(parallelism) = cp4_parallelism {
                if let Some(span) = Self::narrow_cp4_coalesce_span(
                    &parallelism,
                    graph_index,
                    reports,
                    idx,
                    lane.ids.len(),
                    is_mtp,
                    false,
                    false,
                    cp4_max_tokens_cap,
                ) {
                    tail.push(NarrowPrefillChainRung {
                        graph: span.graph.to_owned(),
                        prompt_start: span.prompt_start,
                        prompt_end: span.prompt_end,
                        sample: span.prompt_end == lane.ids.len(),
                        is_mtp,
                    });
                    if span.prompt_end == lane.ids.len() {
                        break;
                    }
                    if let Some((term_graph, term_start, term_end)) = span.closing_terminal {
                        if tail.len() < collect_cap {
                            tail.push(NarrowPrefillChainRung {
                                graph: term_graph.to_owned(),
                                prompt_start: term_start,
                                prompt_end: term_end,
                                sample: true,
                                is_mtp,
                            });
                        }
                        break;
                    }
                    prev_end = span.prompt_end;
                    idx = idx.saturating_add(span.consumed_reports);
                    continue;
                }
            }
            let tokens = next_rep.prompt_end - next_rep.prompt_start;
            let is_final = next_rep.prompt_end >= lane.ids.len();
            let need_terminal = is_final
                || graph_index.requires_complete_non_sampling_prefill(&next_rep.graph, is_final);
            let no_mtp = !is_mtp && next_rep.graph.ends_with("-no-mtp");
            let Some(narrow_g) =
                graph_index.narrow_prefill_graph_for(tokens, need_terminal, no_mtp)
            else {
                break;
            };
            tail.push(NarrowPrefillChainRung {
                graph: narrow_g.to_owned(),
                prompt_start: next_rep.prompt_start,
                prompt_end: next_rep.prompt_end,
                sample: is_final,
                is_mtp,
            });
            prev_end = next_rep.prompt_end;
            idx += 1;
            if is_final {
                break;
            }
        }
        tail
    }

    /// Execute one lockstep `narrow-prefill*` / `narrow-terminal_prefill*`
    /// step (single rung or chained multi-chunk + tail sequence on the same
    /// lane) across all `W` ranks and synchronize post-step outcomes via one
    /// `exchange_outcomes` barrier.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_narrow_prefill_step(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        world_step: u64,
        lane_id: u64,
        owner_rank: usize,
        narrow_slot: usize,
        rung: &NarrowPrefillRungInfo,
        chain: &[NarrowPrefillChainRung],
        next_after_chain: Option<&NarrowPrefillChainRung>,
        fingerprint: ember_cuda::BatchFingerprint,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        let mut steps = Vec::with_capacity(1 + chain.len());
        steps.push(NarrowPrefillChainRung {
            graph: rung.graph.clone(),
            prompt_start: rung.prompt_start,
            prompt_end: rung.prompt_end,
            sample: rung.sample,
            is_mtp: rung.is_mtp,
        });
        steps.extend(chain.iter().cloned());

        let mut my_outcomes = Vec::new();
        let mut my_masks = Vec::new();

        if owner_rank == self.rank {
            if let Some(lane_idx) = lives
                .iter()
                .position(|l| !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == lane_id)
            {
                let consumed_delta: usize = steps
                    .iter()
                    .map(|s| s.prompt_end.saturating_sub(s.prompt_start))
                    .sum();
                if self.s.session.is_some() {
                    self.run_owner_narrow_prefill_chain(
                        &mut lives[lane_idx],
                        world_step,
                        narrow_slot,
                        &steps,
                        next_after_chain,
                        fingerprint,
                    )?;
                } else {
                    let is_mtp = steps[0].is_mtp;
                    self.materialize_owner_narrow_cp4_terminal_split(
                        &mut lives[lane_idx],
                        is_mtp,
                        &steps,
                    )?;
                    let graph_index = self.dp_ep_graph_index();
                    let step_spans = if is_mtp {
                        let st = lives[lane_idx]
                            .mtp_prefill
                            .as_ref()
                            .context("owner narrow prefill chain: missing mtp_prefill state")?;
                        resolve_owner_chain_spans(
                            &st.reports,
                            st.next,
                            Some(st.last_prefill),
                            &steps,
                            &graph_index,
                        )?
                        .0
                    } else {
                        let st = lives[lane_idx]
                            .prefill
                            .as_ref()
                            .context("owner narrow prefill chain: missing dense prefill state")?;
                        resolve_owner_chain_spans(&st.reports, st.next, None, &steps, &graph_index)?
                            .0
                    };
                    drop(graph_index);
                    for (chain_idx, step) in steps.iter().enumerate() {
                        let (consumed_reports, _) = step_spans[chain_idx];
                        let tokens = step.prompt_end.saturating_sub(step.prompt_start).max(1);
                        self.launch_gate_graph = None;
                        self.launch_fingerprint = Some(narrow_prefill_chain_fingerprint(
                            world_step,
                            chain_idx,
                            &step.graph,
                            narrow_slot,
                            tokens,
                            fingerprint,
                        ));
                        if step.sample && consumed_reports > 1 {
                            position_terminal_report(&mut lives[lane_idx], step, consumed_reports);
                        }
                        if let Some(st) = lives[lane_idx].mtp_prefill.as_mut() {
                            if let Some(rep) = st.reports.get_mut(st.next) {
                                rep.graph = step.graph.clone();
                                rep.prompt_end = step.prompt_end;
                            }
                        } else if let Some(st) = lives[lane_idx].prefill.as_mut() {
                            if let Some(rep) = st.reports.get_mut(st.next) {
                                rep.graph = step.graph.clone();
                                rep.prompt_end = step.prompt_end;
                            }
                        }
                        let mut tmp = lives.remove(lane_idx);
                        let res = self.prefill_step(&mut tmp);
                        if res.is_ok() && !step.sample && consumed_reports > 1 {
                            let extra = consumed_reports - 1;
                            if is_mtp {
                                if let Some(st) = tmp.mtp_prefill.as_mut() {
                                    st.next = st.next.saturating_add(extra).min(st.reports.len());
                                }
                            } else if let Some(st) = tmp.prefill.as_mut() {
                                st.next = st.next.saturating_add(extra).min(st.reports.len());
                            }
                        }
                        lives.insert(lane_idx, tmp);
                        res?;
                        if crate::prefill_policy::cp_prefill_spec(&step.graph)
                            .is_some_and(|(g, _)| g == 4)
                        {
                            if let Some(world) = self.rank_world_ref() {
                                world.note_dp_ep_narrow_cp4_prefill_step(tokens);
                            }
                        }
                    }
                }
                let lane = &lives[lane_idx];
                let pending = lane
                    .mtp
                    .as_ref()
                    .and_then(|s| s.lane.pending)
                    .or_else(|| u32::try_from(lane.pending).ok());
                my_outcomes.push(NarrowStepOutcome {
                    lane_id,
                    accepted_tokens: consumed_delta,
                    new_pending_token: pending,
                    finished: lane.done,
                    newly_completed_blocks: Vec::new(),
                    spec_offered: 0,
                    spec_accepted: 0,
                });
                let mask = lane
                    .grammar
                    .as_ref()
                    .map(|g| Arc::from(g.launch_mask().to_vec().into_boxed_slice()));
                my_masks.push((lane_id, mask));
            }
            self.sweep_done_lanes(lives, first_error);
        } else {
            self.run_mirror_narrow_prefill_chain(
                epoch,
                world_step,
                lane_id,
                narrow_slot,
                &steps,
                next_after_chain,
                fingerprint,
            )?;
            self.sweep_done_lanes(lives, first_error);
        }

        super::narrow_split::append_deferred_retired_outcomes(
            &mut epoch.deferred_retired_lanes,
            &mut my_outcomes,
        );
        let batch = epoch.dual_mode.exchange_outcomes(
            self.rank,
            DualModeOutcomeReport {
                rank: self.rank,
                outcomes: my_outcomes,
                grammar_masks: my_masks,
                max_submission: self.submission,
            },
        )?;
        self.submission = self.submission.max(batch.max_submission);
        self.apply_mirror_outcomes(epoch, &batch);
        Ok(())
    }

    /// Pre-build every graph and resolve Engram row extents for `steps` before
    /// launching rung `0` so mid-chain runs never pause on graph instantiation
    /// or hit pre-launch metadata failures while rung `i - 1` is in flight.
    fn prepare_narrow_chain_execs(
        &mut self,
        steps: &[NarrowPrefillChainRung],
    ) -> Result<Vec<(u64, usize, usize)>> {
        let mut prepared = Vec::with_capacity(steps.len());
        for step in steps {
            let tokens = step.prompt_end.saturating_sub(step.prompt_start);
            let exec = self.ensure_built(&step.graph, false, None, None)?;
            let (engram_tokens, engram_live) =
                if self.engram_full() && self.engram_consumes(&step.graph) {
                    let rows = self.engram_rows_for(&step.graph)?;
                    (rows, tokens.min(rows))
                } else {
                    (0, 0)
                };
            prepared.push((exec, engram_tokens, engram_live));
        }
        Ok(prepared)
    }

    /// Arm a launch-bracket event pair around one narrow prefill launch and
    /// unconditionally clear `self.timeline_launch` before returning (both on
    /// `Ok` and when `launch` fails before reaching `Serving::launch`, e.g.
    /// inside `begin_engram_delivery` or `complete_prefetch`), so a retired or
    /// dropped `DenseEvent` handle can never dangle into a later un-armed
    /// launch (such as `narrow-packed-proposal*`).
    fn launch_observed_narrow_rung<F>(
        &mut self,
        launch: F,
    ) -> (
        Option<(DenseEvent, DenseEvent)>,
        Result<Option<EngramTicketGuard>>,
    )
    where
        F: FnOnce(&mut Self) -> Result<Option<EngramTicketGuard>>,
    {
        let pref_events = self.arm_spec_launch_events();
        let launch_res = launch(self);
        self.timeline_launch.set(None);
        (pref_events, launch_res)
    }

    /// Stage, launch, pipeline, and finalize an owner-rank `cp4_prefill*` /
    /// `narrow-prefill*` / `narrow-terminal_prefill*` chain of `>= 1` rungs on
    /// real CUDA boots.
    fn run_owner_narrow_prefill_chain(
        &mut self,
        lane: &mut Live,
        world_step: u64,
        narrow_slot: usize,
        steps: &[NarrowPrefillChainRung],
        next_after_chain: Option<&NarrowPrefillChainRung>,
        base_fingerprint: ember_cuda::BatchFingerprint,
    ) -> Result<()> {
        anyhow::ensure!(!steps.is_empty(), "owner narrow prefill chain is empty");
        let is_mtp = steps[0].is_mtp;
        self.materialize_owner_narrow_cp4_terminal_split(lane, is_mtp, steps)?;
        let graph_index = self.dp_ep_graph_index();
        let (execution_rows, step_spans, owner_next_after_chain) = if is_mtp {
            let st = lane
                .mtp_prefill
                .as_ref()
                .context("owner narrow prefill chain: missing mtp_prefill state")?;
            let (spans, after_cursor) = resolve_owner_chain_spans(
                &st.reports,
                st.next,
                Some(st.last_prefill),
                steps,
                &graph_index,
            )?;
            let after = if let Some(next_rung) = next_after_chain {
                let seq = st.reports.get(after_cursor).map_or(0, |r| r.sequence);
                Some(upcast_engram::NextUpcastRung {
                    graph: next_rung.graph.clone(),
                    sequence: seq,
                    start: next_rung.prompt_start,
                    end: next_rung.prompt_end,
                })
            } else {
                st.reports
                    .get(after_cursor)
                    .map(|r| upcast_engram::NextUpcastRung {
                        graph: r.graph.clone(),
                        sequence: r.sequence,
                        start: r.prompt_start,
                        end: r.prompt_end,
                    })
            };
            (st.execution_rows, spans, after)
        } else {
            let st = lane
                .prefill
                .as_ref()
                .context("owner narrow prefill chain: missing dense prefill state")?;
            let (spans, after_cursor) =
                resolve_owner_chain_spans(&st.reports, st.next, None, steps, &graph_index)?;
            let after = if let Some(next_rung) = next_after_chain {
                let seq = st.reports.get(after_cursor).map_or(0, |r| r.sequence);
                Some(upcast_engram::NextUpcastRung {
                    graph: next_rung.graph.clone(),
                    sequence: seq,
                    start: next_rung.prompt_start,
                    end: next_rung.prompt_end,
                })
            } else {
                st.reports
                    .get(after_cursor)
                    .map(|r| upcast_engram::NextUpcastRung {
                        graph: r.graph.clone(),
                        sequence: r.sequence,
                        start: r.prompt_start,
                        end: r.prompt_end,
                    })
            };
            (1, spans, after)
        };
        drop(graph_index);

        let prepared = self.prepare_narrow_chain_execs(steps)?;
        if lane.per_request.prefill_started.is_none() {
            lane.per_request.prefill_started = Some(Instant::now());
        }
        let profile_prefill = crate::serve::profile_prefill_enabled();
        let lane_id = dual_mode_lane_id(self.rank, lane.lane_uid);
        let mut entry_prearmed = upcast_engram::take_lane_prearmed_for_upcast(lane);
        let mut chain_prearmed: Option<PrearmedEngram> = None;
        let mut pending: Option<PendingNarrowOwnerRung> = None;
        let completion_frames = self.completion_frame_count();
        let eos_count = lane_device_eos_count(lane, self.eos.len());

        for (chain_idx, step) in steps.iter().enumerate() {
            let tokens = step.prompt_end.saturating_sub(step.prompt_start);
            if tokens == 0 || step.prompt_end > lane.ids.len() {
                drop(entry_prearmed.take());
                drop(chain_prearmed.take());
                if let Some(prev) = pending.take() {
                    self.abort_pending_owner_narrow_rung(prev);
                }
                bail!(
                    "owner narrow prefill {}: invalid token span {}..{}",
                    step.graph,
                    step.prompt_start,
                    step.prompt_end
                );
            }
            let (exec, engram_tokens, engram_live) = prepared[chain_idx];
            let perf_started = Instant::now();
            let pref_stage = profile_prefill.then(Instant::now);
            self.launch_gate_graph = None;
            self.launch_fingerprint = Some(narrow_prefill_chain_fingerprint(
                world_step,
                chain_idx,
                &step.graph,
                narrow_slot,
                tokens,
                base_fingerprint,
            ));
            self.submission = self.submission.saturating_add(1);
            let cohort_seq = self.submission;
            let lane_ref = crate::contract_stage::PrefillBatchLaneRef {
                slot: lane.slot,
                state_slot: lane.state_slot,
                generation: lane.resume.generation,
                consumed: step.prompt_start as i64,
                tokens: &lane.ids[step.prompt_start..step.prompt_end],
                pages: &lane.pages,
                sample: step.sample,
                sampling: &lane.sampling,
                budget: lane_remaining_budget(lane),
                eos_count,
            };
            let grammar_words = step
                .sample
                .then(|| {
                    self.grammar
                        .as_ref()
                        .map(|b| b.mask_words)
                        .filter(|&w| w > 0)
                })
                .flatten();
            let mut gram_row = [(
                0usize,
                ember_core::stage_contract::DirectGrammarRow::Disabled,
            )];
            let grammar_override = grammar_words.map(|words| {
                let slot_usize = usize::try_from(lane.slot).unwrap_or(0);
                let entry = match lane.grammar.as_ref() {
                    Some(grammar) => {
                        ember_core::stage_contract::DirectGrammarRow::Mask(grammar.launch_mask())
                    }
                    None => ember_core::stage_contract::DirectGrammarRow::Disabled,
                };
                gram_row[0] = (slot_usize, entry);
                ember_core::stage_contract::DirectGrammarOverride {
                    words,
                    rows: &gram_row[..],
                    report_bytes:
                        ember_core::stage_contract::DirectGrammarReportBytes::IncludeIfContractBound,
                }
            });
            let staged_frame = self.stage_single_prefill_into_upload_with_grammar(
                &step.graph,
                &lane_ref,
                &lane.ids,
                cohort_seq,
                execution_rows,
                grammar_override,
                true,
            );
            let (maybe_frame, rung_report) = match staged_frame {
                Ok(pair) => pair,
                Err(error) => {
                    drop(entry_prearmed.take());
                    drop(chain_prearmed.take());
                    if let Some(prev) = pending.take() {
                        self.abort_pending_owner_narrow_rung(prev);
                    }
                    return Err(error);
                }
            };
            let stage_us = pref_stage.map_or(0, |t| t.elapsed().as_micros() as u64);
            let pref_copy = profile_prefill.then(Instant::now);
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            let (enqueued_any, enqueue_res) = self.enqueue_staged_prefill_or_direct(
                maybe_frame.as_ref(),
                "owner narrow prefill staging",
            );
            let mut staged_owner = match enqueue_res {
                Ok(owner) => owner,
                Err((mut owner, error)) => {
                    drop(entry_prearmed.take());
                    self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                    if let Some(prev) = pending.take() {
                        self.abort_pending_owner_narrow_rung(prev);
                    }
                    drop(chain_prearmed.take());
                    return Err(error);
                }
            };
            let copy_us = pref_copy.map_or(0, |t| t.elapsed().as_micros() as u64);

            // Resolve this rung's Engram arm before launch so peer-copy graphs
            // (`#1236`) can overlap the next rung's CPU-only Deferred gather
            // with `LaunchGate::launch`'s synchronous `drain_graph()`, and any
            // wider non-CP prearm can slice its exact prefix zero-re-gather.
            let expected_cp_shard =
                self.expected_cp_engram_shard(&step.graph, engram_tokens, engram_live);
            let (launch_staged, launch_plan) = if chain_idx == 0 {
                let plan = upcast_engram::take_upcast_prearmed_plan(
                    &mut entry_prearmed,
                    engram_tokens > 0,
                    &lane.ids,
                    step.prompt_start,
                    step.prompt_end,
                    engram_tokens,
                    expected_cp_shard,
                );
                drop(entry_prearmed.take());
                (None, plan)
            } else if matches!(chain_prearmed, Some(PrearmedEngram::Staged { .. })) {
                (
                    Self::take_prearmed_engram(
                        &mut chain_prearmed,
                        engram_tokens > 0,
                        &step.graph,
                        cohort_seq,
                    ),
                    None,
                )
            } else {
                (
                    None,
                    upcast_engram::take_upcast_prearmed_plan(
                        &mut chain_prearmed,
                        engram_tokens > 0,
                        &lane.ids,
                        step.prompt_start,
                        step.prompt_end,
                        engram_tokens,
                        expected_cp_shard,
                    ),
                )
            };
            let prearmed_tag = if engram_tokens == 0 {
                "none"
            } else if launch_staged.is_some() {
                "staged"
            } else if matches!(
                launch_plan,
                Some(upcast_engram::UpcastPrearmedPlan::Exact(_))
            ) {
                "deferred"
            } else if matches!(
                launch_plan,
                Some(upcast_engram::UpcastPrearmedPlan::PrefixSlice { .. })
            ) {
                "prefix-slice"
            } else {
                "mailbox"
            };
            let peer_exec = self.s.cuda.is_peer_copy_graph(exec);
            let prelaunched_lookahead = if peer_exec
                && pending.is_none()
                && matches!(
                    launch_plan,
                    Some(upcast_engram::UpcastPrearmedPlan::Exact(_))
                ) {
                let (pre_res, armed_now) = if let Some(next_step) = steps.get(chain_idx + 1) {
                    let next_seq = self.submission.saturating_add(1);
                    let res = self.prefetch_prefill_lookahead(
                        &lane.ids,
                        &next_step.graph,
                        next_seq,
                        next_step.prompt_start,
                        next_step.prompt_end,
                        false,
                        &mut chain_prearmed,
                    );
                    (res, chain_prearmed.is_some())
                } else if !lane.restore_refused() {
                    let res = upcast_engram::arm_next_rung_lookahead(
                        self,
                        lane,
                        step.is_mtp,
                        cohort_seq,
                        owner_next_after_chain.as_ref(),
                    );
                    let lane_armed = if step.is_mtp {
                        lane.mtp_prefill
                            .as_ref()
                            .is_some_and(|s| s.prearmed.is_some())
                    } else {
                        lane.prefill.as_ref().is_some_and(|s| s.prearmed.is_some())
                    };
                    (res, lane_armed)
                } else {
                    (Ok(()), false)
                };
                if let Err(error) = pre_res {
                    drop(launch_plan);
                    drop(chain_prearmed.take());
                    upcast_engram::clear_lane_prearmed(lane, step.is_mtp);
                    self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                    return Err(error);
                }
                armed_now
            } else {
                false
            };

            // Declared BEFORE `ticket` so even on unwind Rust drops `ticket`
            // (running `delivery.abort()`, syncing transfer streams) before
            // `retained_slice`.
            let mut retained_slice: Option<crate::engram_delivery::PendingPrefetch> = None;
            let launch_began = Instant::now();
            let (pref_events, launch_res) = self.launch_observed_narrow_rung(|this| {
                if let Some(prearmed) = launch_staged {
                    this.launch_with_engram_prearmed(exec, &step.graph, prearmed)
                } else if let Some(plan) = launch_plan {
                    match plan {
                        upcast_engram::UpcastPrearmedPlan::Exact(pending_prefetch) => this
                            .launch_with_engram_packed_prearmed(
                                exec,
                                &step.graph,
                                cohort_seq,
                                engram_tokens,
                                pending_prefetch,
                            ),
                        upcast_engram::UpcastPrearmedPlan::PrefixSlice {
                            mut pending,
                            slice_tokens,
                        } => {
                            let res = this.launch_with_engram_prefix_prearmed(
                                exec,
                                &step.graph,
                                cohort_seq,
                                engram_tokens,
                                &mut pending,
                                slice_tokens,
                            );
                            if res.is_ok() {
                                retained_slice = Some(pending);
                            } else if this.engram_staging_unproven() {
                                std::mem::forget(pending);
                            }
                            res
                        }
                    }
                } else {
                    this.launch_with_engram(
                        exec,
                        &step.graph,
                        cohort_seq,
                        engram_tokens,
                        engram_live,
                    )
                }
            });
            let launch_us = if profile_prefill {
                launch_began.elapsed().as_micros() as u64
            } else {
                0
            };
            let ticket = match launch_res {
                Ok(ticket) => ticket,
                Err(error) => {
                    if prelaunched_lookahead {
                        drop(chain_prearmed.take());
                        upcast_engram::clear_lane_prearmed(lane, step.is_mtp);
                    }
                    self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                    if let Some(prev) = pending.take() {
                        self.abort_pending_owner_narrow_rung(prev);
                    }
                    drop(chain_prearmed.take());
                    return Err(error);
                }
            };
            let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());
            let host_return_shadow = self.enqueue_host_return_shadow_uncredited();

            // Depth-2 retirement of rung `chain_idx - 1` while rung `chain_idx`
            // executes on GPU: prove `prev` complete and pop its Engram ticket
            // BEFORE arming `chain_idx + 1` into the freed staging frame, while
            // deferring CPU-side `finish_packed_lane_post_launch` until AFTER
            // arming `chain_idx + 1` so owner and followers arrive symmetrically
            // at `SharedEngramGather::stage_window`.
            let retired_post = if let Some(prev) = pending.take() {
                match self.retire_pending_owner_narrow_rung_wait(
                    lane.slot,
                    lane_id,
                    steps.len(),
                    profile_prefill,
                    prev,
                ) {
                    Ok(post) => Some(post),
                    Err(error) => {
                        drop(chain_prearmed.take());
                        self.settle_inflight_narrow_rung(
                            Some((rung_report.frame, lane.slot)),
                            pref_events,
                            host_return_shadow,
                            &mut staged_owner,
                            enqueued_any,
                            ticket,
                        );
                        if let Some(pending) = retained_slice.take() {
                            if self.engram_staging_unproven() {
                                std::mem::forget(pending);
                            }
                        }
                        upcast_engram::clear_lane_prearmed(lane, step.is_mtp);
                        return Err(error);
                    }
                }
            } else {
                None
            };
            if pref_events.is_none() {
                self.retired_timeline_end = None;
            }

            // Overlap next-rung Engram prearming while rung `chain_idx` runs on GPU.
            // `PrefixSlice` already holds the suffix's gathered host bytes in
            // `retained_slice`, so skip redundant re-arming.
            let lookahead_res = if prelaunched_lookahead || retained_slice.is_some() {
                Ok(())
            } else if let Some(next_step) = steps.get(chain_idx + 1) {
                let next_seq = self.submission.saturating_add(1);
                self.prefetch_prefill_lookahead(
                    &lane.ids,
                    &next_step.graph,
                    next_seq,
                    next_step.prompt_start,
                    next_step.prompt_end,
                    !peer_exec,
                    &mut chain_prearmed,
                )
            } else if ticket.is_some() && !lane.restore_refused() {
                upcast_engram::arm_next_rung_lookahead(
                    self,
                    lane,
                    step.is_mtp,
                    cohort_seq,
                    owner_next_after_chain.as_ref(),
                )
            } else {
                Ok(())
            };
            if let Err(error) = lookahead_res {
                drop(chain_prearmed.take());
                self.settle_inflight_narrow_rung(
                    Some((rung_report.frame, lane.slot)),
                    pref_events,
                    host_return_shadow,
                    &mut staged_owner,
                    enqueued_any,
                    ticket,
                );
                if let Some(pending) = retained_slice.take() {
                    if self.engram_staging_unproven() {
                        std::mem::forget(pending);
                    }
                }
                upcast_engram::clear_lane_prearmed(lane, step.is_mtp);
                return Err(error);
            }
            if let Some(post) = retired_post {
                if let Some(boundary) = post.boundary {
                    lane.cache_boundary = lane.cache_boundary.max(boundary);
                }
                if let Err(error) = self.finish_packed_lane_post_launch(
                    lane,
                    &post.graph,
                    false,
                    post.is_mtp,
                    post.cohort_seq,
                    post.rung_frame,
                    completion_frames,
                ) {
                    drop(chain_prearmed.take());
                    self.settle_inflight_narrow_rung(
                        Some((rung_report.frame, lane.slot)),
                        pref_events,
                        host_return_shadow,
                        &mut staged_owner,
                        enqueued_any,
                        ticket,
                    );
                    if let Some(pending) = retained_slice.take() {
                        if self.engram_staging_unproven() {
                            std::mem::forget(pending);
                        }
                    }
                    upcast_engram::clear_lane_prearmed(lane, step.is_mtp);
                    return Err(error);
                }
                advance_coalesced_owner_reports(
                    lane,
                    post.is_mtp,
                    post.consumed_reports,
                    post.cohort_seq,
                    completion_frames,
                );
            }

            let next_engram_unarmed = steps.get(chain_idx + 1).is_some_and(|next_step| {
                self.engram_full()
                    && self.engram_consumes(&next_step.graph)
                    && !matches!(chain_prearmed, Some(PrearmedEngram::Staged { .. }))
            });
            let eligibility = PrefillPipelineEligibility {
                deterministic: self.deterministic,
                has_session: true,
                whole_ladder: true,
                state_write_enabled: crate::serve::state_write_enabled(),
                has_next_rung: chain_idx + 1 < steps.len(),
                is_sampling: step.sample,
                is_state_transfer: self.dp_ep_graph_index().is_state_transfer(&step.graph),
                has_events: pref_events.is_some(),
                alt_upload_unsynced: self.prefill_upload_alt.is_unsynced(),
                next_engram_unarmed,
                shutdown_requested: crate::serve::shutdown::requested(),
                next_blocks_overlap: lane.restore_refused()
                    || lane.logprobs.is_some()
                    || retained_slice.is_some(),
            };
            let (consumed_reports, boundary) = step_spans[chain_idx];
            if crate::prefill_policy::cp_prefill_spec(&step.graph).is_some_and(|(g, _)| g == 4) {
                if let Some(world) = self.rank_world_ref() {
                    world.note_dp_ep_narrow_cp4_prefill_step(tokens);
                }
            }
            if can_pipeline_prefill_rung(&eligibility) {
                let (begin_event, end_event) =
                    pref_events.expect("pipeline eligibility requires recorded events");
                std::mem::swap(&mut self.prefill_upload, &mut self.prefill_upload_alt);
                pending = Some(PendingNarrowOwnerRung {
                    graph: step.graph.clone(),
                    is_mtp: step.is_mtp,
                    chain_idx,
                    prompt_start: step.prompt_start,
                    prompt_end: step.prompt_end,
                    prearmed_tag,
                    stage_us,
                    copy_us,
                    launch_us,
                    cohort_seq,
                    rung_frame: rung_report.frame,
                    boundary,
                    consumed_reports,
                    launch_began,
                    perf_started,
                    host_return_shadow,
                    begin_event,
                    end_event,
                    engram_guard: ticket,
                    staged_owner,
                });
                continue;
            }

            // Synchronous drain (final rung of chain, or fail-closed fallback).
            let sync_res = self.sync_stream_watched(
                "owner narrow prefill drain",
                crate::serve::stall::RoundShape::prefill(Some((rung_report.frame, lane.slot))),
            );
            if host_return_shadow {
                self.finish_host_return_shadow();
            }
            let final_res = if ticket.is_some() {
                self.finish_engram_after(sync_res)
            } else {
                sync_res
            };
            drop(ticket);
            if let Err(error) = final_res {
                if let Some(pending) = retained_slice.take() {
                    if self.engram_staging_unproven() {
                        std::mem::forget(pending);
                    }
                }
                drop(chain_prearmed.take());
                upcast_engram::clear_lane_prearmed(lane, step.is_mtp);
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                return Err(error);
            }
            if let Some(pending) = retained_slice.take() {
                if let Some(next_step) = steps.get(chain_idx + 1) {
                    let next_seq = self.submission.saturating_add(1);
                    restore_narrow_chain_prefix_slice(
                        &mut chain_prearmed,
                        &next_step.graph,
                        next_seq,
                        next_step.prompt_start,
                        next_step.prompt_end,
                        pending,
                    );
                } else if !lane.restore_refused() {
                    upcast_engram::restore_retained_prefix_slice(
                        lane,
                        step.is_mtp,
                        cohort_seq,
                        owner_next_after_chain.as_ref(),
                        pending,
                    );
                }
            }
            staged_owner.mark_drained();
            self.prefill_upload_synced();
            drop(staged_owner);
            let now = Instant::now();
            self.note_gap_prefill(
                lane.slot,
                u64::try_from(now.duration_since(launch_began).as_micros()).unwrap_or(u64::MAX),
            );
            let wall_us =
                u64::try_from(now.duration_since(perf_started).as_micros()).unwrap_or(u64::MAX);
            self.metrics
                .phase
                .live_tokens()
                .record_prefill(step.prompt_end.saturating_sub(step.prompt_start) as u64);
            let mut prof_device_us = 0u64;
            let mut prof_wait_us = 0u64;
            if let Some((begin, end)) = pref_events {
                if let Some((device_us, wait_us)) = self.read_device_window(&begin, &end) {
                    prof_device_us = device_us;
                    prof_wait_us = wait_us;
                    self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
                }
                if let Some(old_end) = self.retired_timeline_end.replace(end) {
                    self.retire_event(old_end);
                }
                self.retire_event(begin);
            }
            if profile_prefill {
                serve_out!(
                    "[ prefill ] narrow rank={} role=owner lane={} chain={}/{} graph={} \
                     start={} end={} prearmed={} stage_us={} copy_us={} launch_us={} \
                     wall_us={} device_us={} wait_us={}",
                    self.rank,
                    lane_id,
                    chain_idx + 1,
                    steps.len(),
                    step.graph,
                    step.prompt_start,
                    step.prompt_end,
                    prearmed_tag,
                    stage_us,
                    copy_us,
                    launch_us,
                    wall_us,
                    prof_device_us,
                    prof_wait_us,
                );
            }
            if let Some(boundary) = boundary {
                lane.cache_boundary = lane.cache_boundary.max(boundary);
            }
            if step.sample && consumed_reports > 1 {
                position_terminal_report(lane, step, consumed_reports);
            }
            self.finish_packed_lane_post_launch(
                lane,
                &step.graph,
                step.sample,
                step.is_mtp,
                cohort_seq,
                rung_report.frame,
                completion_frames,
            )?;
            if !step.sample {
                advance_coalesced_owner_reports(
                    lane,
                    step.is_mtp,
                    consumed_reports,
                    cohort_seq,
                    completion_frames,
                );
            }
        }
        Ok(())
    }

    /// Wait on a deferred owner narrow prefill rung's completion event, release
    /// its alternate upload bank and Engram frame, and return the CPU-side
    /// ladder advancement to execute *after* `chain_idx + 1` is armed.
    fn retire_pending_owner_narrow_rung_wait(
        &mut self,
        lane_slot: i64,
        lane_id: u64,
        chain_len: usize,
        profile_prefill: bool,
        mut prev: PendingNarrowOwnerRung,
    ) -> Result<RetiredOwnerPostLaunch> {
        let waited = self.wait_event_watched(
            "owner narrow prefill pipeline drain",
            &prev.end_event,
            crate::serve::stall::RoundShape::prefill(Some((prev.rung_frame, lane_slot))),
        );
        if prev.host_return_shadow {
            self.finish_host_return_shadow();
        }
        if let Err(error) = waited {
            // Leave `prefill_upload_alt` unsynced and `prev.staged_owner`
            // enqueued (#563) so Drop leaks unproven host buffers.
            self.wave_resident.invalidate();
            self.retired_timeline_end = None;
            if prev.engram_guard.is_some() {
                let _ = self.finish_engram_delivery();
            }
            drop(prev.engram_guard);
            return Err(error);
        }
        self.prefill_upload_alt_synced_one();
        prev.staged_owner.mark_drained();
        let finished = if prev.engram_guard.is_some() {
            self.finish_engram_delivery()
        } else {
            Ok(())
        };
        drop(prev.engram_guard);
        if let Err(error) = finished {
            self.retired_timeline_end = None;
            return Err(error);
        }
        let now = Instant::now();
        self.note_gap_prefill(
            lane_slot,
            u64::try_from(now.duration_since(prev.launch_began).as_micros()).unwrap_or(u64::MAX),
        );
        let wall_us =
            u64::try_from(now.duration_since(prev.perf_started).as_micros()).unwrap_or(u64::MAX);
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(prev.prompt_end.saturating_sub(prev.prompt_start) as u64);
        let mut prof_device_us = 0u64;
        let mut prof_wait_us = 0u64;
        if let Some((device_us, wait_us)) =
            self.read_device_window(&prev.begin_event, &prev.end_event)
        {
            prof_device_us = device_us;
            prof_wait_us = wait_us;
            self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
        }
        if profile_prefill {
            serve_out!(
                "[ prefill ] narrow rank={} role=owner lane={} chain={}/{} graph={} \
                 start={} end={} prearmed={} stage_us={} copy_us={} launch_us={} \
                 wall_us={} device_us={} wait_us={}",
                self.rank,
                lane_id,
                prev.chain_idx + 1,
                chain_len,
                prev.graph,
                prev.prompt_start,
                prev.prompt_end,
                prev.prearmed_tag,
                prev.stage_us,
                prev.copy_us,
                prev.launch_us,
                wall_us,
                prof_device_us,
                prof_wait_us,
            );
        }
        if let Some(old_end) = self.retired_timeline_end.replace(prev.end_event) {
            self.retire_event(old_end);
        }
        self.retire_event(prev.begin_event);
        Ok(RetiredOwnerPostLaunch {
            graph: prev.graph,
            is_mtp: prev.is_mtp,
            cohort_seq: prev.cohort_seq,
            rung_frame: prev.rung_frame,
            boundary: prev.boundary,
            consumed_reports: prev.consumed_reports,
        })
    }

    /// Drain a deferred owner rung during an early mid-chain error before rung
    /// `i + 1` launched.
    fn abort_pending_owner_narrow_rung(&mut self, mut prev: PendingNarrowOwnerRung) {
        let synced = self.s.cuda.stream_sync(self.stream);
        if prev.host_return_shadow {
            self.finish_host_return_shadow();
        }
        if synced.is_ok() {
            self.prefill_upload_alt.synced();
            prev.staged_owner.mark_drained();
            self.retire_event(prev.begin_event);
            self.retire_event(prev.end_event);
        }
        self.wave_resident.invalidate();
        if prev.engram_guard.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(prev.engram_guard);
        self.retired_timeline_end = None;
    }

    /// Stage, launch, and pipeline a follower-rank `narrow-prefill*` /
    /// `narrow-terminal_prefill*` chain across all `steps` with depth-2 event
    /// retirement and `STAGING_FRAMES == 2` Engram prearming.
    #[allow(clippy::too_many_arguments)]
    fn run_mirror_narrow_prefill_chain(
        &mut self,
        epoch: &mut DualModeEpochState,
        world_step: u64,
        lane_id: u64,
        narrow_slot: usize,
        steps: &[NarrowPrefillChainRung],
        next_after_chain: Option<&NarrowPrefillChainRung>,
        base_fingerprint: ember_cuda::BatchFingerprint,
    ) -> Result<()> {
        #[cfg(test)]
        if self.s.session.is_none() {
            let _ = epoch.mirror_prearmed.remove(&lane_id);
            let _ = next_after_chain;
            for (chain_idx, step) in steps.iter().enumerate() {
                let tokens = step.prompt_end.saturating_sub(step.prompt_start).max(1);
                self.launch_gate_graph = None;
                self.launch_fingerprint = Some(narrow_prefill_chain_fingerprint(
                    world_step,
                    chain_idx,
                    &step.graph,
                    narrow_slot,
                    tokens,
                    base_fingerprint,
                ));
                self.launch(0, &step.graph)?;
            }
            return Ok(());
        }

        anyhow::ensure!(!steps.is_empty(), "mirror narrow prefill chain is empty");
        let mut entry_prearmed = epoch.mirror_prearmed.remove(&lane_id);
        let snapshot = {
            let mirror = epoch.mirrors.get(&lane_id).with_context(|| {
                format!(
                    "rank {} missing LiveMirror for lane {lane_id} on narrow prefill {}",
                    self.rank, steps[0].graph
                )
            })?;
            MirrorChainSnapshot {
                narrow_slot,
                state_slot: mirror.state_slot,
                generation: mirror.generation,
                ids: Arc::clone(&mirror.ids),
                pages: mirror.pages.clone(),
                sampling: mirror.sampling.clone(),
                budget: mirror.budget,
                eos_count: mirror.eos_count,
                grammar_mask: mirror.grammar_mask.clone(),
            }
        };
        for step in steps {
            self.wide_stage
                .graph_stage(&self.contracts, &self.s.plan, &step.graph)
                .with_context(|| {
                    format!(
                        "narrow prefill graph {:?} missing from contract",
                        step.graph
                    )
                })?;
        }
        let prepared = self.prepare_narrow_chain_execs(steps)?;
        let profile_prefill = crate::serve::profile_prefill_enabled();
        let mut chain_prearmed: Option<PrearmedEngram> = None;
        let mut next_mirror_prearmed: Option<PrearmedEngram> = None;
        let mut pending: Option<PendingNarrowMirrorRung> = None;

        for (chain_idx, step) in steps.iter().enumerate() {
            let start = step.prompt_start.min(snapshot.ids.len());
            let end = step.prompt_end.min(snapshot.ids.len());
            let tokens = &snapshot.ids[start..end];
            let token_count = tokens.len().max(1);
            let (exec, engram_tokens, engram_live) = prepared[chain_idx];
            let perf_started = Instant::now();
            let pref_stage = profile_prefill.then(Instant::now);
            self.launch_gate_graph = None;
            self.launch_fingerprint = Some(narrow_prefill_chain_fingerprint(
                world_step,
                chain_idx,
                &step.graph,
                snapshot.narrow_slot,
                token_count,
                base_fingerprint,
            ));
            self.submission = self.submission.saturating_add(1);
            let seq = self.submission;
            let grammar_words = step
                .sample
                .then(|| {
                    self.grammar
                        .as_ref()
                        .map(|b| b.mask_words)
                        .filter(|&w| w > 0)
                })
                .flatten();
            let mut gram_row = [(
                snapshot.narrow_slot,
                ember_core::stage_contract::DirectGrammarRow::Disabled,
            )];
            let grammar_override = grammar_words.map(|words| {
                let entry = match snapshot.grammar_mask.as_deref() {
                    Some(mask) => ember_core::stage_contract::DirectGrammarRow::Mask(mask),
                    None => ember_core::stage_contract::DirectGrammarRow::Disabled,
                };
                gram_row[0] = (snapshot.narrow_slot, entry);
                ember_core::stage_contract::DirectGrammarOverride {
                    words,
                    rows: &gram_row[..],
                    report_bytes:
                        ember_core::stage_contract::DirectGrammarReportBytes::IncludeIfContractBound,
                }
            });
            #[cfg(test)]
            let plan_overridden = self.plan_override.is_some();
            #[cfg(not(test))]
            let plan_overridden = false;
            let allow_direct = !plan_overridden;

            let mut stage_fn = || -> Result<Option<Vec<ember_core::frame::FrameWrite>>> {
                let (graph_idx, compiled) = self
                    .wide_stage
                    .graph_stage(&self.contracts, &self.s.plan, &step.graph)
                    .with_context(|| {
                        format!(
                            "narrow prefill graph {:?} missing from contract",
                            step.graph
                        )
                    })?;
                let contract = &self.contracts.model.graphs[graph_idx];
                let ctx = ember_core::stage_contract::StageCtx {
                    slot: snapshot.narrow_slot as i64,
                    generation: snapshot.generation,
                    seq,
                    tokens,
                    prompt: &snapshot.ids,
                    positions_start: start,
                    consumed: start as i64,
                    snapshot_consumed: end as i64,
                    pending: -1,
                    pages: &snapshot.pages,
                    state_slot: snapshot.state_slot,
                    execution_rows: contract
                        .state_rows_per_request
                        .max(u64::try_from(self.state_block_rows.max(1)).unwrap_or(1)),
                    snapshot_slot: snapshot.state_slot,
                    prefix_slot: -1,
                    concurrency: self.s.plan.concurrency.max(1),
                    lanes: &[],
                    compact_request_rows: false,
                    padded_submission_rows: false,
                    cache: Some(&self.contracts.model.cache),
                    image: None,
                    images: &[],
                    feature_slot: -1,
                    feature_offset: 0,
                    image_token: ember_core::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: -1,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &snapshot.sampling,
                    max_new_tokens: snapshot.budget.max(1),
                    eos_ids: &self.eos,
                    eos_count: snapshot.eos_count.min(self.eos.len()),
                    sample: step.sample,
                    grammar: snapshot.grammar_mask.as_deref().map(|m| (m, true)),
                };
                if allow_direct
                    && self
                        .prefill_upload
                        .pack_single_prefill_ctx_compiled_with_grammar(
                            compiled,
                            contract,
                            &ctx,
                            false,
                            grammar_override,
                            Some(&self.wave_resident),
                        )?
                        .is_some()
                {
                    return Ok(None);
                }
                let planned = compiled.plan_graph_skip_resident_masks(
                    contract,
                    &self.s.plan,
                    &ctx,
                    0,
                    ember_core::stage_contract::SlotMask::EMPTY,
                );
                if let Some(reason) = planned.capacity_refused() {
                    bail!("narrow mirror prefill {}: {reason}", step.graph);
                }
                let mut writes = planned.writes;
                if step.sample && !planned.grammar_mask {
                    if let Some(words) = self
                        .grammar
                        .as_ref()
                        .map(|b| b.mask_words)
                        .filter(|&w| w > 0)
                    {
                        if let Some(ref mask) = snapshot.grammar_mask {
                            writes.push(crate::grammar_serve::mask_write(
                                0,
                                snapshot.narrow_slot,
                                words,
                                mask,
                            ));
                        } else {
                            writes.push(crate::grammar_serve::disabled_mask_write(
                                0,
                                snapshot.narrow_slot,
                                words,
                            ));
                        }
                    }
                }
                Ok(Some(writes))
            };
            let stage_outcome = stage_fn();
            let fallback_writes = match stage_outcome {
                Ok(w) => w,
                Err(err) => {
                    drop(entry_prearmed.take());
                    drop(chain_prearmed.take());
                    drop(next_mirror_prearmed.take());
                    if let Some(prev) = pending.take() {
                        self.abort_pending_mirror_narrow_rung(prev);
                    }
                    return Err(err);
                }
            };
            let stage_us = pref_stage.map_or(0, |t| t.elapsed().as_micros() as u64);
            let pref_copy = profile_prefill.then(Instant::now);
            let (enqueued, enqueue_res) = if let Some(ref writes) = fallback_writes {
                let write_refs: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
                let enqueued = !write_refs.is_empty();
                let res = self.enqueue_prefill_writes(&write_refs, None, "narrow prefill");
                (enqueued, res)
            } else {
                self.enqueue_staged_prefill_or_direct(None, "narrow prefill")
            };
            let mut staged = match enqueue_res {
                Ok(owner) => owner,
                Err((mut owner, err)) => {
                    drop(entry_prearmed.take());
                    self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                    if let Some(prev) = pending.take() {
                        self.abort_pending_mirror_narrow_rung(prev);
                    }
                    drop(chain_prearmed.take());
                    drop(next_mirror_prearmed.take());
                    return Err(err);
                }
            };
            let copy_us = pref_copy.map_or(0, |t| t.elapsed().as_micros() as u64);

            // Consume `entry_prearmed` on chunk 0 / chain boundaries (4-rank
            // coalesced during `NarrowJoin` or the previous chain's final rung)
            // and `chain_prearmed` on interior chunks, reusing any wider non-CP
            // prearm via zero-re-gather `PrefixSlice`.
            let expected_cp_shard =
                self.expected_cp_engram_shard(&step.graph, engram_tokens, engram_live);
            let (launch_staged, launch_plan) = if chain_idx == 0 {
                let plan = upcast_engram::take_upcast_prearmed_plan(
                    &mut entry_prearmed,
                    engram_tokens > 0,
                    &snapshot.ids,
                    start,
                    end,
                    engram_tokens,
                    expected_cp_shard,
                );
                drop(entry_prearmed.take());
                (None, plan)
            } else if matches!(chain_prearmed, Some(PrearmedEngram::Staged { .. })) {
                (
                    Self::take_prearmed_engram(
                        &mut chain_prearmed,
                        engram_tokens > 0,
                        &step.graph,
                        seq,
                    ),
                    None,
                )
            } else {
                (
                    None,
                    upcast_engram::take_upcast_prearmed_plan(
                        &mut chain_prearmed,
                        engram_tokens > 0,
                        &snapshot.ids,
                        start,
                        end,
                        engram_tokens,
                        expected_cp_shard,
                    ),
                )
            };
            let prearmed_tag = if engram_tokens == 0 {
                "none"
            } else if launch_staged.is_some() {
                "staged"
            } else if matches!(
                launch_plan,
                Some(upcast_engram::UpcastPrearmedPlan::Exact(_))
            ) {
                "deferred"
            } else if matches!(
                launch_plan,
                Some(upcast_engram::UpcastPrearmedPlan::PrefixSlice { .. })
            ) {
                "prefix-slice"
            } else {
                "mailbox"
            };
            let peer_exec = self.s.cuda.is_peer_copy_graph(exec);
            let prelaunched_lookahead = if peer_exec
                && pending.is_none()
                && matches!(
                    launch_plan,
                    Some(upcast_engram::UpcastPrearmedPlan::Exact(_))
                ) {
                let (pre_res, armed_now) = if let Some(next_step) = steps.get(chain_idx + 1) {
                    let next_seq = self.submission.saturating_add(1);
                    let next_start = next_step.prompt_start.min(snapshot.ids.len());
                    let next_end = next_step.prompt_end.min(snapshot.ids.len());
                    let res = self.prefetch_prefill_lookahead(
                        &snapshot.ids,
                        &next_step.graph,
                        next_seq,
                        next_start,
                        next_end,
                        false,
                        &mut chain_prearmed,
                    );
                    (res, chain_prearmed.is_some())
                } else if let Some(after) = next_after_chain {
                    let after_start = after.prompt_start.min(snapshot.ids.len());
                    let after_end = after.prompt_end.min(snapshot.ids.len());
                    let res = self.prefetch_prefill_lookahead(
                        &snapshot.ids,
                        &after.graph,
                        0,
                        after_start,
                        after_end,
                        false,
                        &mut next_mirror_prearmed,
                    );
                    (res, next_mirror_prearmed.is_some())
                } else {
                    (Ok(()), false)
                };
                if let Err(error) = pre_res {
                    drop(launch_plan);
                    drop(chain_prearmed.take());
                    drop(next_mirror_prearmed.take());
                    self.settle_abandoned_prefill_upload(&mut staged, enqueued);
                    return Err(error);
                }
                armed_now
            } else {
                false
            };

            // Declared BEFORE `ticket` so even on unwind Rust drops `ticket`
            // (running `delivery.abort()`, syncing transfer streams) before
            // `retained_slice`.
            let mut retained_slice: Option<crate::engram_delivery::PendingPrefetch> = None;
            let launch_began = Instant::now();
            let (pref_events, launch_res) = self.launch_observed_narrow_rung(|this| {
                if let Some(prearmed) = launch_staged {
                    this.launch_with_engram_prearmed(exec, &step.graph, prearmed)
                } else if let Some(plan) = launch_plan {
                    match plan {
                        upcast_engram::UpcastPrearmedPlan::Exact(pending_prefetch) => this
                            .launch_with_engram_packed_prearmed(
                                exec,
                                &step.graph,
                                seq,
                                engram_tokens,
                                pending_prefetch,
                            ),
                        upcast_engram::UpcastPrearmedPlan::PrefixSlice {
                            mut pending,
                            slice_tokens,
                        } => {
                            let res = this.launch_with_engram_prefix_prearmed(
                                exec,
                                &step.graph,
                                seq,
                                engram_tokens,
                                &mut pending,
                                slice_tokens,
                            );
                            if res.is_ok() {
                                retained_slice = Some(pending);
                            } else if this.engram_staging_unproven() {
                                std::mem::forget(pending);
                            }
                            res
                        }
                    }
                } else {
                    this.launch_with_engram(exec, &step.graph, seq, engram_tokens, engram_live)
                }
            });
            let launch_us = if profile_prefill {
                launch_began.elapsed().as_micros() as u64
            } else {
                0
            };
            let ticket = match launch_res {
                Ok(ticket) => ticket,
                Err(error) => {
                    if prelaunched_lookahead {
                        drop(chain_prearmed.take());
                        drop(next_mirror_prearmed.take());
                    }
                    self.settle_abandoned_prefill_upload(&mut staged, enqueued);
                    if let Some(prev) = pending.take() {
                        self.abort_pending_mirror_narrow_rung(prev);
                    }
                    drop(chain_prearmed.take());
                    return Err(error);
                }
            };
            let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());

            // Retire follower rung `chain_idx - 1` while rung `chain_idx` runs
            // on GPU, freeing its Engram frame BEFORE prearming `chain_idx + 1`.
            if let Some(prev) = pending.take() {
                if let Err(error) = self.retire_pending_mirror_narrow_rung(
                    lane_id,
                    steps.len(),
                    profile_prefill,
                    prev,
                ) {
                    drop(chain_prearmed.take());
                    drop(next_mirror_prearmed.take());
                    self.settle_inflight_narrow_rung(
                        None,
                        pref_events,
                        false,
                        &mut staged,
                        enqueued,
                        ticket,
                    );
                    if let Some(pending) = retained_slice.take() {
                        if self.engram_staging_unproven() {
                            std::mem::forget(pending);
                        }
                    }
                    return Err(error);
                }
            }
            if pref_events.is_none() {
                self.retired_timeline_end = None;
            }

            // Prearm follower Engram into the freed alternate staging frame
            // (interior rungs) or Deferred slot (`next_after_chain` on final
            // rung, matching owner so all `W` ranks coalesce 4->1 across chain
            // boundaries) while rung `chain_idx` executes on GPU. `PrefixSlice`
            // already holds the suffix bytes in `retained_slice`.
            let lookahead_res = if prelaunched_lookahead || retained_slice.is_some() {
                Ok(())
            } else if let Some(next_step) = steps.get(chain_idx + 1) {
                let next_seq = self.submission.saturating_add(1);
                let next_start = next_step.prompt_start.min(snapshot.ids.len());
                let next_end = next_step.prompt_end.min(snapshot.ids.len());
                self.prefetch_prefill_lookahead(
                    &snapshot.ids,
                    &next_step.graph,
                    next_seq,
                    next_start,
                    next_end,
                    !peer_exec,
                    &mut chain_prearmed,
                )
            } else if ticket.is_some() {
                if let Some(after) = next_after_chain {
                    let after_start = after.prompt_start.min(snapshot.ids.len());
                    let after_end = after.prompt_end.min(snapshot.ids.len());
                    self.prefetch_prefill_lookahead(
                        &snapshot.ids,
                        &after.graph,
                        0,
                        after_start,
                        after_end,
                        false,
                        &mut next_mirror_prearmed,
                    )
                } else {
                    Ok(())
                }
            } else {
                Ok(())
            };
            if let Err(error) = lookahead_res {
                drop(chain_prearmed.take());
                drop(next_mirror_prearmed.take());
                self.settle_inflight_narrow_rung(
                    None,
                    pref_events,
                    false,
                    &mut staged,
                    enqueued,
                    ticket,
                );
                if let Some(pending) = retained_slice.take() {
                    if self.engram_staging_unproven() {
                        std::mem::forget(pending);
                    }
                }
                return Err(error);
            }

            let next_engram_unarmed = steps.get(chain_idx + 1).is_some_and(|next_step| {
                self.engram_full()
                    && self.engram_consumes(&next_step.graph)
                    && !matches!(chain_prearmed, Some(PrearmedEngram::Staged { .. }))
            });
            let eligibility = PrefillPipelineEligibility {
                deterministic: self.deterministic,
                has_session: true,
                whole_ladder: true,
                state_write_enabled: crate::serve::state_write_enabled(),
                has_next_rung: chain_idx + 1 < steps.len(),
                is_sampling: step.sample,
                is_state_transfer: self.dp_ep_graph_index().is_state_transfer(&step.graph),
                has_events: pref_events.is_some(),
                alt_upload_unsynced: self.prefill_upload_alt.is_unsynced(),
                next_engram_unarmed,
                shutdown_requested: crate::serve::shutdown::requested(),
                next_blocks_overlap: retained_slice.is_some(),
            };
            if can_pipeline_prefill_rung(&eligibility) {
                let (begin_event, end_event) =
                    pref_events.expect("pipeline eligibility requires recorded events");
                std::mem::swap(&mut self.prefill_upload, &mut self.prefill_upload_alt);
                pending = Some(PendingNarrowMirrorRung {
                    graph: step.graph.clone(),
                    chain_idx,
                    prompt_start: start,
                    prompt_end: end,
                    prearmed_tag,
                    stage_us,
                    copy_us,
                    launch_us,
                    perf_started,
                    begin_event,
                    end_event,
                    engram_guard: ticket,
                    staged_owner: staged,
                });
                continue;
            }

            let sync_res = self.s.cuda.stream_sync(self.stream);
            let final_res = if ticket.is_some() {
                self.finish_engram_after(sync_res)
            } else {
                sync_res
            };
            drop(ticket);
            if final_res.is_ok() {
                if let Some(pending) = retained_slice.take() {
                    if let Some(next_step) = steps.get(chain_idx + 1) {
                        let next_seq = self.submission.saturating_add(1);
                        let next_start = next_step.prompt_start.min(snapshot.ids.len());
                        let next_end = next_step.prompt_end.min(snapshot.ids.len());
                        restore_narrow_chain_prefix_slice(
                            &mut chain_prearmed,
                            &next_step.graph,
                            next_seq,
                            next_start,
                            next_end,
                            pending,
                        );
                    } else if let Some(after) = next_after_chain {
                        let after_start = after.prompt_start.min(snapshot.ids.len());
                        let after_end = after.prompt_end.min(snapshot.ids.len());
                        restore_narrow_chain_prefix_slice(
                            &mut next_mirror_prearmed,
                            &after.graph,
                            0,
                            after_start,
                            after_end,
                            pending,
                        );
                    }
                }
                staged.mark_drained();
                self.prefill_upload_synced();
                let wall_us = u64::try_from(perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                let mut prof_device_us = 0u64;
                let mut prof_wait_us = 0u64;
                if let Some((begin, end)) = pref_events {
                    if let Some((device_us, wait_us)) = self.read_device_window(&begin, &end) {
                        prof_device_us = device_us;
                        prof_wait_us = wait_us;
                        self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
                    }
                    if let Some(old_end) = self.retired_timeline_end.replace(end) {
                        self.retire_event(old_end);
                    }
                    self.retire_event(begin);
                }
                if profile_prefill {
                    serve_out!(
                        "[ prefill ] narrow rank={} role=mirror lane={} chain={}/{} graph={} \
                         start={} end={} prearmed={} stage_us={} copy_us={} launch_us={} \
                         wall_us={} device_us={} wait_us={}",
                        self.rank,
                        lane_id,
                        chain_idx + 1,
                        steps.len(),
                        step.graph,
                        start,
                        end,
                        prearmed_tag,
                        stage_us,
                        copy_us,
                        launch_us,
                        wall_us,
                        prof_device_us,
                        prof_wait_us,
                    );
                }
            } else {
                if let Some(pending) = retained_slice.take() {
                    if self.engram_staging_unproven() {
                        std::mem::forget(pending);
                    }
                }
                drop(chain_prearmed.take());
                drop(next_mirror_prearmed.take());
                self.settle_abandoned_prefill_upload(&mut staged, enqueued);
            }
            final_res?;
        }
        if let Some(armed) = next_mirror_prearmed {
            epoch.mirror_prearmed.insert(lane_id, armed);
        }
        Ok(())
    }

    fn retire_pending_mirror_narrow_rung(
        &mut self,
        lane_id: u64,
        chain_len: usize,
        profile_prefill: bool,
        mut prev: PendingNarrowMirrorRung,
    ) -> Result<()> {
        let waited = self.wait_event_watched(
            "mirror narrow prefill pipeline drain",
            &prev.end_event,
            crate::serve::stall::RoundShape::prefill(None),
        );
        if let Err(error) = waited {
            self.wave_resident.invalidate();
            self.retired_timeline_end = None;
            if prev.engram_guard.is_some() {
                let _ = self.finish_engram_delivery();
            }
            drop(prev.engram_guard);
            return Err(error);
        }
        self.prefill_upload_alt_synced_one();
        prev.staged_owner.mark_drained();
        let finished = if prev.engram_guard.is_some() {
            self.finish_engram_delivery()
        } else {
            Ok(())
        };
        drop(prev.engram_guard);
        if let Err(error) = finished {
            self.retired_timeline_end = None;
            return Err(error);
        }
        let wall_us = u64::try_from(prev.perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let mut prof_device_us = 0u64;
        let mut prof_wait_us = 0u64;
        if let Some((device_us, wait_us)) =
            self.read_device_window(&prev.begin_event, &prev.end_event)
        {
            prof_device_us = device_us;
            prof_wait_us = wait_us;
            self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
        }
        if profile_prefill {
            serve_out!(
                "[ prefill ] narrow rank={} role=mirror lane={} chain={}/{} graph={} \
                 start={} end={} prearmed={} stage_us={} copy_us={} launch_us={} \
                 wall_us={} device_us={} wait_us={}",
                self.rank,
                lane_id,
                prev.chain_idx + 1,
                chain_len,
                prev.graph,
                prev.prompt_start,
                prev.prompt_end,
                prev.prearmed_tag,
                prev.stage_us,
                prev.copy_us,
                prev.launch_us,
                wall_us,
                prof_device_us,
                prof_wait_us,
            );
        }
        if let Some(old_end) = self.retired_timeline_end.replace(prev.end_event) {
            self.retire_event(old_end);
        }
        self.retire_event(prev.begin_event);
        Ok(())
    }

    fn abort_pending_mirror_narrow_rung(&mut self, mut prev: PendingNarrowMirrorRung) {
        let synced = self.s.cuda.stream_sync(self.stream);
        if synced.is_ok() {
            self.prefill_upload_alt.synced();
            prev.staged_owner.mark_drained();
            self.retire_event(prev.begin_event);
            self.retire_event(prev.end_event);
        }
        self.wave_resident.invalidate();
        if prev.engram_guard.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(prev.engram_guard);
        self.retired_timeline_end = None;
    }

    /// Drain an already-launched narrow prefill rung on a post-launch error
    /// path (after `retire_pending_*` or `prefetch_prefill_lookahead` failed)
    /// so `#563` pageable/pinned upload and Engram ticket invariants hold.
    fn settle_inflight_narrow_rung(
        &mut self,
        record: Option<(usize, i64)>,
        pref_events: Option<(DenseEvent, DenseEvent)>,
        host_return_shadow: bool,
        staged_owner: &mut PageableUploadOwner,
        enqueued_any: bool,
        ticket: Option<EngramTicketGuard>,
    ) {
        let sync_res = self.sync_stream_watched(
            "narrow prefill error drain",
            crate::serve::stall::RoundShape::prefill(record),
        );
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        if ticket.is_some() {
            let _ = self.finish_engram_after(
                sync_res
                    .as_ref()
                    .map(|_| ())
                    .map_err(|e| anyhow::anyhow!("{e:#}")),
            );
        }
        drop(ticket);
        if sync_res.is_ok() {
            staged_owner.mark_drained();
            self.prefill_upload.synced();
            if let Some((begin, end)) = pref_events {
                self.retire_event(begin);
                self.retire_event(end);
            }
        } else {
            self.settle_abandoned_prefill_upload(staged_owner, enqueued_any);
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
    }
}

#[cfg(test)]
pub(super) use tests::{cp4_test_serving, cp4_test_world, make_cp4_test_live};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::live::{
        narrow_step_fingerprint, select_narrow_prefill_chain, MAX_NARROW_PREFILL_CHAIN_TAIL,
    };

    fn sample_chain_rung(
        graph: &str,
        start: usize,
        end: usize,
        sample: bool,
    ) -> NarrowPrefillChainRung {
        NarrowPrefillChainRung {
            graph: graph.to_owned(),
            prompt_start: start,
            prompt_end: end,
            sample,
            is_mtp: true,
        }
    }

    fn base_rung(sample: bool, chain_tail: Vec<NarrowPrefillChainRung>) -> NarrowPrefillRungInfo {
        NarrowPrefillRungInfo {
            graph: if sample {
                "narrow-terminal_prefill256".to_owned()
            } else {
                "narrow-prefill4096".to_owned()
            },
            prompt_start: 0,
            prompt_end: if sample { 256 } else { 4096 },
            complete: sample,
            sample,
            is_mtp: true,
            packable: true,
            chain_tail,
        }
    }

    #[test]
    fn select_narrow_prefill_chain_honors_decode_fairness_and_tail_cap() {
        let ten_rungs: Vec<NarrowPrefillChainRung> = (1..=10)
            .map(|i| {
                sample_chain_rung(
                    if i == 10 {
                        "narrow-terminal_prefill256"
                    } else {
                        "narrow-prefill4096"
                    },
                    i * 4096,
                    i * 4096 + if i == 10 { 256 } else { 4096 },
                    i == 10,
                )
            })
            .collect();
        let long_rung = base_rung(false, ten_rungs);

        // 1. Cold prefill (no mirrored decode lane waiting): chains up to
        //    MAX_NARROW_PREFILL_CHAIN_TAIL continuation rungs in one world step.
        let cold = select_narrow_prefill_chain(&long_rung, true, false, 2, 0);
        assert_eq!(cold.len(), MAX_NARROW_PREFILL_CHAIN_TAIL);

        // 2. Active mirrored decode lane waiting in continuous mode: long
        //    multi-chunk prefill MUST NOT chain so decode ITL stays bounded.
        assert!(select_narrow_prefill_chain(&long_rung, true, true, 2, 0).is_empty());

        // 3. Single `[non-sample, terminal_tail]` suffix when active decoders
        //    wait, `remaining_streak >= 2`, and no other prefill lane competes:
        //    chains the tail chunk cleanly (consuming 2 streak units).
        let tail_only = base_rung(
            false,
            vec![sample_chain_rung(
                "narrow-terminal_prefill256",
                4096,
                4352,
                true,
            )],
        );
        let chained_tail = select_narrow_prefill_chain(&tail_only, true, true, 2, 0);
        assert_eq!(chained_tail.len(), 1);
        assert!(chained_tail[0].sample);

        // 4. Exhausted streak budget (`remaining_streak == 1`) or competing
        //    prefill lane suppresses chaining while active decoders wait.
        assert!(select_narrow_prefill_chain(&tail_only, true, true, 1, 0).is_empty());
        assert!(select_narrow_prefill_chain(&tail_only, true, true, 2, 1).is_empty());

        // 5. Already-sampling rung 0 never chains.
        let already_sample = base_rung(
            true,
            vec![sample_chain_rung(
                "narrow-terminal_prefill128",
                256,
                384,
                true,
            )],
        );
        assert!(select_narrow_prefill_chain(&already_sample, true, false, 2, 0).is_empty());

        // 6. Chain fingerprints are deterministic per `(world_step, chain_idx)`
        //    and preserve `base` for `chain_idx == 0`.
        let base_fp = narrow_step_fingerprint(1, 7, "narrow-prefill4096", &[0], 4096);
        assert_eq!(
            narrow_prefill_chain_fingerprint(7, 0, "narrow-prefill4096", 0, 4096, base_fp),
            base_fp
        );
        let fp1 =
            narrow_prefill_chain_fingerprint(7, 1, "narrow-terminal_prefill256", 0, 256, base_fp);
        let fp2 =
            narrow_prefill_chain_fingerprint(7, 2, "narrow-terminal_prefill256", 0, 256, base_fp);
        assert_ne!(fp1, base_fp);
        assert_ne!(fp1, fp2);
    }

    #[test]
    fn launch_observed_narrow_rung_always_clears_timeline_launch_on_ok_and_prelaunch_err() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);

        // 1. Pre-launch error (e.g. `begin_engram_delivery` / `complete_prefetch`
        //    fails before `Serving::launch` runs): `timeline_launch` MUST still
        //    be cleared before the returned `pref_events` can drop.
        let (_, res) = serving.launch_observed_narrow_rung(|this| {
            this.timeline_launch.set(Some((1001, 1002)));
            anyhow::bail!("simulated pre-launch engram arm failure")
        });
        assert!(res.is_err());
        assert!(
            serving.timeline_launch.get().is_none(),
            "launch_observed_narrow_rung must clear timeline_launch even when launch errors before Serving::launch"
        );

        // 2. Normal launch path: `timeline_launch` MUST be cleared on return.
        let (_, res) = serving.launch_observed_narrow_rung(|this| {
            this.timeline_launch.set(Some((1003, 1004)));
            Ok(None)
        });
        assert!(res.is_ok());
        assert!(
            serving.timeline_launch.get().is_none(),
            "launch_observed_narrow_rung must clear timeline_launch on Ok return"
        );
    }

    #[test]
    fn narrow_prefill_broadcasts_next_after_chain_and_predicts_mirror_chunk0() {
        use crate::dual_mode::live::{
            DualModeLaneReport, DualModeRankReport, DualModeStepDecision, NarrowGraphMenu,
        };
        use crate::dual_mode::runtime::DualModeWorldState;
        use crate::dual_mode::DualModePolicy;
        use crate::rank_group::RankWorld;

        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let epoch_sync = RankWorld::new(vec![0, 1, 2, 3])
            .expect("test world")
            .dp_ep_epoch_sync();
        let menu = Arc::new(NarrowGraphMenu {
            has_narrow_prefill: true,
            ..Default::default()
        });

        // 1. Cold 10-rung prompt (chunks 0..9): `chain` takes 7 continuation
        //    rungs (chunks 1..=7) and `next_after_chain` broadcasts chunk 8 so
        //    all 4 ranks prearm the chain boundary symmetrically.
        let nine_tail: Vec<NarrowPrefillChainRung> = (1..=9)
            .map(|i| {
                sample_chain_rung(
                    if i == 9 {
                        "narrow-terminal_prefill256"
                    } else {
                        "narrow-prefill4096"
                    },
                    i * 4096,
                    i * 4096 + if i == 9 { 256 } else { 4096 },
                    i == 9,
                )
            })
            .collect();
        let lane_report = DualModeLaneReport {
            lane_id: dual_mode_lane_id(0, 77),
            owner_rank: 0,
            slot: 0,
            narrow_slot: Some(0),
            generation: 1,
            consumed_tokens: 0,
            pending_token: None,
            penalties_active: false,
            sampling: None,
            budget: 64,
            eos_count: 1,
            grammar_mask: None,
            is_prefill: true,
            next_narrow_prefill: Some(base_rung(false, nine_tail)),
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: true,
            is_spec_ready: false,
            is_dense_ready: false,
            spec_ceiling: 1,
            width_one: false,
            mask: None,
            block_digests: Arc::from([]),
            page_ids: Vec::new(),
        };
        let mk_rep = |rank: usize, lanes: Vec<DualModeLaneReport>| DualModeRankReport {
            rank,
            generation: 1,
            world_step: 1,
            continuous: true,
            free_pages: 10_000,
            pages_per_rank: 10_000,
            page_tokens: 64,
            lookahead_tokens: 1,
            slot_capacity: 64,
            phase1_ready: true,
            narrow_menu: Arc::clone(&menu),
            lanes,
            ..Default::default()
        };
        let dec = std::thread::scope(|scope| {
            let mut hs = Vec::new();
            for r in 0..4 {
                let dm = Arc::clone(&dm);
                let sync = Arc::clone(&epoch_sync);
                let rep = mk_rep(
                    r,
                    if r == 0 {
                        vec![lane_report.clone()]
                    } else {
                        vec![]
                    },
                );
                hs.push(scope.spawn(move || dm.agree_step(r, rep, sync).unwrap()));
            }
            hs.into_iter().next().unwrap().join().unwrap()
        });
        match dec.as_ref() {
            DualModeStepDecision::NarrowPrefill {
                chain,
                next_after_chain,
                ..
            } => {
                assert_eq!(chain.len(), MAX_NARROW_PREFILL_CHAIN_TAIL);
                let after = next_after_chain
                    .as_ref()
                    .expect("chunk 8 must be broadcast as next_after_chain");
                assert_eq!(after.graph, "narrow-prefill4096");
                assert_eq!(after.prompt_start, 8 * 4096);
                assert_eq!(after.prompt_end, 9 * 4096);
                assert!(!after.sample);
            }
            other => panic!("expected NarrowPrefill, got {other:?}"),
        }

        // 2. `predict_mirror_first_narrow_rung` matches owner's initial 4096
        //    boot chunk, mid-wave 2048 admission chunk, terminal suffix, and
        //    `#333` 129..=256 guard.
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.prefill_chunk = 4096;
        serving.admission_prefill_chunk = 2048;
        let mk_graph = |name: &str, kind: u64| ember_core::GraphContract {
            name: name.to_string(),
            kind,
            state_rows_per_request: 2,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        };
        serving.contracts.model.graphs = vec![
            mk_graph("narrow-prefill128", crate::contract_stage::kind::PREFILL),
            mk_graph("narrow-prefill256", crate::contract_stage::kind::PREFILL),
            mk_graph("narrow-prefill512", crate::contract_stage::kind::PREFILL),
            mk_graph("narrow-prefill2048", crate::contract_stage::kind::PREFILL),
            mk_graph("narrow-prefill4096", crate::contract_stage::kind::PREFILL),
            mk_graph(
                "narrow-terminal_prefill128",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            mk_graph(
                "narrow-terminal_prefill512",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            mk_graph(
                "narrow-terminal_prefill2048",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
        ];
        // Initial cold 32k prompt: 0..4096 on narrow-prefill4096.
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(32_768, 0, true, true),
            Some(("narrow-prefill4096".to_string(), 0, 4096))
        );
        // Mid-wave 5,504-tok suffix join: 17,792..19,840 on narrow-prefill2048.
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(17_792 + 5_504, 17_792, false, true),
            Some(("narrow-prefill2048".to_string(), 17_792, 17_792 + 2048))
        );
        // Short terminal suffix (512 tok): 17,792..18,304 on narrow-terminal_prefill512.
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(17_792 + 512, 17_792, false, true),
            Some((
                "narrow-terminal_prefill512".to_string(),
                17_792,
                17_792 + 512
            ))
        );
        // Full-prompt exact hit (0 remaining): None.
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(17_792, 17_792, false, true),
            None
        );
    }

    pub(in super::super) fn cp4_test_world(cp_enabled: bool) -> Arc<crate::rank_group::RankWorld> {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mut contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP-EP contract")
        .with_dp_ep_narrow_lanes(32)
        .expect("narrow lanes");
        if cp_enabled {
            contract = contract
                .with_cp_prefill(Some(ember_core::CpPrefillContract {
                    group_sizes_mask: ember_core::CP_GROUP_BIT_4 | ember_core::CP_GROUP_BIT_2,
                    max_tokens: 16_384,
                    zigzag: true,
                }))
                .expect("CP prefill contract");
        }
        world
            .install_parallelism(contract)
            .expect("install parallelism");
        world
    }

    pub(in super::super) fn cp4_test_serving(
        world: &Arc<crate::rank_group::RankWorld>,
        rank: usize,
    ) -> Serving {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 64,
                mtp: true,
                ..Default::default()
            },
            rank,
            world,
        );
        s.prefill_chunk = 4096;
        s.admission_prefill_chunk = 2048;
        let mk_graph = |name: &str, kind: u64| ember_core::GraphContract {
            name: name.to_string(),
            kind,
            state_rows_per_request: 2,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        };
        let graphs = [
            ("prefill2048", crate::contract_stage::kind::PREFILL),
            ("prefill4096", crate::contract_stage::kind::PREFILL),
            ("prefill4096-no-mtp", crate::contract_stage::kind::PREFILL),
            (
                "terminal_prefill2048",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "terminal_prefill4096",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "terminal_prefill4096-no-mtp",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            ("narrow-prefill128", crate::contract_stage::kind::PREFILL),
            ("narrow-prefill256", crate::contract_stage::kind::PREFILL),
            ("narrow-prefill512", crate::contract_stage::kind::PREFILL),
            ("narrow-prefill2048", crate::contract_stage::kind::PREFILL),
            ("narrow-prefill4096", crate::contract_stage::kind::PREFILL),
            (
                "narrow-prefill4096-no-mtp",
                crate::contract_stage::kind::PREFILL,
            ),
            (
                "narrow-terminal_prefill128",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "narrow-terminal_prefill512",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "narrow-terminal_prefill2048",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "narrow-terminal_prefill4096",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            (
                "narrow-terminal_prefill4096-no-mtp",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            ("cp4_prefill4096", crate::contract_stage::kind::PREFILL),
            ("cp4_prefill8192", crate::contract_stage::kind::PREFILL),
            ("cp4_prefill16384", crate::contract_stage::kind::PREFILL),
            (
                "cp4_prefill4096-no-mtp",
                crate::contract_stage::kind::PREFILL,
            ),
            (
                "cp4_prefill8192-no-mtp",
                crate::contract_stage::kind::PREFILL,
            ),
            (
                "cp4_prefill16384-no-mtp",
                crate::contract_stage::kind::PREFILL,
            ),
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
        ];
        s.contracts.model.graphs = graphs
            .into_iter()
            .map(|(name, kind)| mk_graph(name, kind))
            .collect();
        s
    }

    fn make_chunked_reports(
        total_tokens: usize,
        chunk: usize,
        no_mtp: bool,
    ) -> Vec<crate::contract_stage::Report> {
        let suffix = if no_mtp { "-no-mtp" } else { "" };
        let mut reports = Vec::new();
        let mut pos = 0usize;
        let mut seq = 1i64;
        while pos < total_tokens {
            let end = (pos + chunk).min(total_tokens);
            let is_final = end >= total_tokens;
            let graph = if is_final {
                format!("terminal_prefill{chunk}{suffix}")
            } else {
                format!("prefill{chunk}{suffix}")
            };
            reports.push(crate::contract_stage::Report {
                graph,
                bytes: 0,
                skipped: Vec::new(),
                sample: is_final,
                pending_input: false,
                prompt_start: pos,
                prompt_end: end,
                frame: 0,
                sequence: seq,
                boundary: None,
            });
            pos = end;
            seq += 1;
        }
        reports
    }

    fn make_cp4_test_live_with_peer(
        total_tokens: usize,
        chunk: usize,
        is_mtp: bool,
        no_mtp: bool,
    ) -> (Live, std::net::TcpStream) {
        let (conn, peer) = crate::serve::tests::pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.streaming = false;
        lane.budget = 64;
        lane.slot = 0;
        lane.state_slot = 1;
        lane.ids = Arc::new(vec![42u32; total_tokens]);
        let reports = make_chunked_reports(total_tokens, chunk, no_mtp);
        let last_prefill = reports.len().saturating_sub(1);
        let frame = ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: Vec::new(),
            launches: reports.len(),
            unresolved: Vec::new(),
        };
        if is_mtp {
            lane.mtp_prefill = Some(Box::new(crate::serve::MtpPrefillState {
                frame,
                engram_rows: vec![0; reports.len()],
                local_launches: Default::default(),
                reports,
                next: 0,
                last_prefill,
                resume: lane.resume,
                slot: lane.slot,
                state_slot: lane.state_slot,
                execution_rows: 8,
                prompt_len: total_tokens,
                budget: lane.budget,
                eos: lane.eos,
                host_stop: false,
                cache_boundary: 0,
                admission: None,
                first_token: -1,
                prearmed: None,
                whole_ladder: true,
                cohort: 1,
                hit_refused: false,
                refusal: None,
                media: false,
                published: None,
                page_table_window_len: 0,
                virtual_transfers: Default::default(),
            }));
        } else {
            lane.prefill = Some(Box::new(crate::serve::PrefillState {
                frame,
                local_launches: Default::default(),
                reports,
                next: 0,
                first_rung: None,
                sentinel_staged: true,
                cohort: 1,
                prearmed: None,
                whole_ladder: true,
                staging: Default::default(),
                page_table_window_len: 0,
                virtual_transfers: Default::default(),
            }));
        }
        (lane, peer)
    }

    pub(in super::super) fn make_cp4_test_live(
        total_tokens: usize,
        chunk: usize,
        is_mtp: bool,
        no_mtp: bool,
    ) -> Live {
        make_cp4_test_live_with_peer(total_tokens, chunk, is_mtp, no_mtp).0
    }

    #[test]
    fn narrow_cp4_coalesces_128k_cold_prompt_and_matches_mirror_chunk0() {
        let world = cp4_test_world(true);
        let serving = cp4_test_serving(&world, 0);
        let graph_index = serving.dp_ep_graph_index();

        // 1. Cold 128k prompt (32 x 4096 = 131,072): coalesces into 7 x cp4_prefill16384
        //    + partial cp4_prefill16384(114,688..130,942) + next_after_chain
        //    narrow-prefill256(130,942..131,072), eliminating the 4,096-tok TP4 terminal.
        let lane_128k = make_cp4_test_live(131_072, 4096, true, false);
        let first_rep = &lane_128k.mtp_prefill.as_ref().unwrap().reports[0];
        let (rung_opt, resume_opt, wide_opt) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_128k, true, first_rep);
        assert!(resume_opt.is_none());
        assert!(wide_opt.is_none());
        let rung = rung_opt.expect("CP4 leading rung");
        assert_eq!(rung.graph, "cp4_prefill16384");
        assert_eq!((rung.prompt_start, rung.prompt_end), (0, 16_384));
        assert!(!rung.sample);
        assert!(!rung.packable);
        assert_eq!(rung.chain_tail.len(), MAX_NARROW_PREFILL_CHAIN_TAIL + 1);
        for i in 0..6 {
            assert_eq!(rung.chain_tail[i].graph, "cp4_prefill16384");
            assert_eq!(rung.chain_tail[i].prompt_start, (i + 1) * 16_384);
            assert_eq!(rung.chain_tail[i].prompt_end, (i + 2) * 16_384);
            assert!(!rung.chain_tail[i].sample);
        }
        assert_eq!(rung.chain_tail[6].graph, "cp4_prefill16384");
        assert_eq!(
            (
                rung.chain_tail[6].prompt_start,
                rung.chain_tail[6].prompt_end
            ),
            (114_688, 130_942)
        );
        assert!(!rung.chain_tail[6].sample);
        assert_eq!(rung.chain_tail[7].graph, "narrow-prefill256");
        assert_eq!(
            (
                rung.chain_tail[7].prompt_start,
                rung.chain_tail[7].prompt_end
            ),
            (130_942, 131_072)
        );
        assert!(rung.chain_tail[7].sample);
        // Mirror chunk-0 prediction matches owner's leading CP4 rung identically.
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(131_072, 0, true, true),
            Some(("cp4_prefill16384".to_string(), 0, 16_384))
        );

        // 2. Mid-wave 32k join staged with 2048 admission chunks: caps at
        //    cp4_prefill8192 (4 x 2048 = 2048 local tok/GPU, ITL-safe) rather
        //    than 16384, and mirror chunk-0 matches identically.
        let lane_mid = make_cp4_test_live(32_768, 2048, true, false);
        let mid_rep = &lane_mid.mtp_prefill.as_ref().unwrap().reports[0];
        let (mid_rung, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_mid, true, mid_rep);
        let mid_rung = mid_rung.expect("mid-wave CP4 rung");
        assert_eq!(mid_rung.graph, "cp4_prefill8192");
        assert_eq!((mid_rung.prompt_start, mid_rung.prompt_end), (0, 8192));
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(32_768, 0, false, true),
            Some(("cp4_prefill8192".to_string(), 0, 8192))
        );

        // 3. Exact 16,384 remaining (4 x 4096): coalesces into partial
        //    cp4_prefill16384(0..16,254) -> narrow-prefill256(16,254..16,384).
        let lane_16k = make_cp4_test_live(16_384, 4096, true, false);
        let rep_16k = &lane_16k.mtp_prefill.as_ref().unwrap().reports[0];
        let (r16, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_16k, true, rep_16k);
        let r16 = r16.expect("16k CP4 rung");
        assert_eq!(r16.graph, "cp4_prefill16384");
        assert_eq!((r16.prompt_start, r16.prompt_end), (0, 16_254));
        assert_eq!(r16.chain_tail.len(), 1);
        assert_eq!(r16.chain_tail[0].graph, "narrow-prefill256");
        assert_eq!(
            (r16.chain_tail[0].prompt_start, r16.chain_tail[0].prompt_end),
            (16_254, 16_384)
        );
        assert!(r16.chain_tail[0].sample);

        // 4. Dense -no-mtp lane selects cp4_prefill16384-no-mtp.
        let lane_dense = make_cp4_test_live(65_536, 4096, false, true);
        let rep_dense = &lane_dense.prefill.as_ref().unwrap().reports[0];
        let (rd, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_dense, false, rep_dense);
        let rd = rd.expect("dense no-mtp CP4 rung");
        assert_eq!(rd.graph, "cp4_prefill16384-no-mtp");
        assert_eq!((rd.prompt_start, rd.prompt_end), (0, 16_384));
    }

    #[test]
    fn narrow_cp4_fails_closed_on_deterministic_logprobs_media_boundary_and_legacy() {
        let world_cp = cp4_test_world(true);
        let mut serving = cp4_test_serving(&world_cp, 0);

        // 1. `--deterministic` stays strictly on narrow-prefill4096.
        serving.deterministic = true;
        let lane = make_cp4_test_live(32_768, 4096, true, false);
        let rep = &lane.mtp_prefill.as_ref().unwrap().reports[0];
        {
            let graph_index = serving.dp_ep_graph_index();
            let (r_det, _, _) =
                serving.build_next_narrow_prefill_rung(&graph_index, &lane, true, rep);
            assert_eq!(r_det.unwrap().graph, "narrow-prefill4096");
        }
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(32_768, 0, true, true),
            Some(("narrow-prefill4096".to_string(), 0, 4096))
        );
        serving.deterministic = false;
        let graph_index = serving.dp_ep_graph_index();

        // 2. Prompt logprobs stays on narrow-prefill4096.
        let mut lane_lp = make_cp4_test_live(32_768, 4096, true, false);
        lane_lp.logprobs = Some(crate::logprobs_serve::ChatLogprobRequest {
            plan: ember_core::logprobs::LogprobPlan {
                top: 1,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        });
        let rep_lp = &lane_lp.mtp_prefill.as_ref().unwrap().reports[0];
        let (r_lp, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_lp, true, rep_lp);
        assert_eq!(r_lp.unwrap().graph, "narrow-prefill4096");

        // 3. Vision/media lane stays on narrow-prefill4096.
        let mut lane_img = make_cp4_test_live(32_768, 4096, true, false);
        lane_img.had_images = true;
        let rep_img = &lane_img.mtp_prefill.as_ref().unwrap().reports[0];
        let (r_img, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_img, true, rep_img);
        assert_eq!(r_img.unwrap().graph, "narrow-prefill4096");

        // 4. Interior snapshot/boundary report at index 2 stops CP4 coalescing
        //    at reports 0..2 (cp4_prefill8192) so the snapshot is never skipped.
        let mut lane_snap = make_cp4_test_live(32_768, 4096, true, false);
        lane_snap.mtp_prefill.as_mut().unwrap().reports[2].graph = "snapshot1".to_string();
        lane_snap.mtp_prefill.as_mut().unwrap().reports[2].boundary = Some(8192);
        let rep_snap = &lane_snap.mtp_prefill.as_ref().unwrap().reports[0];
        let (r_snap, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane_snap, true, rep_snap);
        let r_snap = r_snap.expect("pre-snapshot CP4 rung");
        assert_eq!(r_snap.graph, "cp4_prefill8192");
        assert_eq!((r_snap.prompt_start, r_snap.prompt_end), (0, 8192));
        assert!(
            r_snap.chain_tail.is_empty(),
            "chain tail must stop before interior state-transfer snapshot report"
        );

        // 5. Legacy package without CP4 in ParallelismContract stays on narrow-prefill4096.
        let world_legacy = cp4_test_world(false);
        let serving_legacy = cp4_test_serving(&world_legacy, 0);
        let legacy_idx = serving_legacy.dp_ep_graph_index();
        let (r_leg, _, _) =
            serving_legacy.build_next_narrow_prefill_rung(&legacy_idx, &lane, true, rep);
        assert_eq!(r_leg.unwrap().graph, "narrow-prefill4096");
        assert_eq!(
            serving_legacy.predict_mirror_first_narrow_rung(32_768, 0, true, true),
            Some(("narrow-prefill4096".to_string(), 0, 4096))
        );
    }

    #[test]
    fn resolve_owner_chain_spans_and_advance_coalesced_reports_exact_cursor_and_fail_closed() {
        let world = cp4_test_world(true);
        let serving = cp4_test_serving(&world, 0);
        let graph_index = serving.dp_ep_graph_index();

        let mut lane = make_cp4_test_live(32_768, 4096, true, false);
        let steps = vec![
            sample_chain_rung("cp4_prefill16384", 0, 16_384, false),
            sample_chain_rung("cp4_prefill8192", 16_384, 24_576, false),
            sample_chain_rung("cp4_prefill4096", 24_576, 28_672, false),
            sample_chain_rung("narrow-terminal_prefill4096", 28_672, 32_768, true),
        ];
        let (spans, after_cursor) = {
            let st = lane.mtp_prefill.as_ref().unwrap();
            resolve_owner_chain_spans(
                &st.reports,
                st.next,
                Some(st.last_prefill),
                &steps,
                &graph_index,
            )
            .expect("valid mixed CP4 + narrow chain spans")
        };
        assert_eq!(spans, vec![(4, None), (2, None), (1, None), (1, None)]);
        assert_eq!(after_cursor, 8);

        // Simulate `finish_packed_lane_post_launch` incrementing `state.next`
        // from 0 -> 1, then `advance_coalesced_owner_reports` advancing the
        // remaining 3 reports -> `state.next == 4` with monotonic trailing seqs.
        lane.mtp_prefill.as_mut().unwrap().next = 1;
        advance_coalesced_owner_reports(&mut lane, true, 4, 100, 16);
        let st = lane.mtp_prefill.as_ref().unwrap();
        assert_eq!(st.next, 4);
        assert_eq!(st.reports[4].prompt_start, 16_384);
        assert_eq!(st.reports[4].sequence, 101);
        assert_eq!(st.reports[5].sequence, 102);

        // Fail closed: coalesced rung spanning `last_prefill` (index 7) is rejected.
        let bad_terminal_coalesce =
            vec![sample_chain_rung("cp4_prefill16384", 16_384, 32_768, false)];
        let err = resolve_owner_chain_spans(
            &st.reports,
            4,
            Some(st.last_prefill),
            &bad_terminal_coalesce,
            &graph_index,
        )
        .expect_err("coalesced CP4 rung spanning last_prefill must fail closed");
        assert!(err
            .to_string()
            .contains("terminal, boundary, or state-transfer"));
    }

    fn add_cp4_terminals(serving: &mut Serving) {
        for name in [
            "cp4_terminal_prefill4096",
            "cp4_terminal_prefill2048",
            "cp4_terminal_prefill4096-no-mtp",
            "cp4_terminal_prefill2048-no-mtp",
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.into(),
                    kind: crate::contract_stage::kind::TERMINAL_PREFILL,
                    state_rows_per_request: 2,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }
    }

    #[test]
    fn narrow_cp4_terminal_matches_mirror_preserves_last_prefill_and_fences() {
        let world = cp4_test_world(true);
        let mut serving = cp4_test_serving(&world, 0);
        let legacy = serving.predict_mirror_first_narrow_rung(4096, 0, true, true);
        assert_eq!(legacy, Some(("cp4_prefill4096".into(), 0, 3966)));
        add_cp4_terminals(&mut serving);
        let index = serving.dp_ep_graph_index();
        for (tokens, mtp, graph) in [
            (2048, true, "cp4_terminal_prefill2048"),
            (2049, true, "cp4_terminal_prefill4096"),
            (4096, true, "cp4_terminal_prefill4096"),
            (3967, false, "cp4_terminal_prefill4096-no-mtp"),
        ] {
            let lane = make_cp4_test_live(tokens, if mtp { 2048 } else { 4096 }, mtp, !mtp);
            let rep = if mtp {
                &lane.mtp_prefill.as_ref().unwrap().reports[0]
            } else {
                &lane.prefill.as_ref().unwrap().reports[0]
            };
            let rung = serving
                .build_next_narrow_prefill_rung(&index, &lane, mtp, rep)
                .0
                .unwrap();
            assert_eq!(rung.graph, graph);
            assert!(rung.complete && rung.sample && !rung.packable && rung.chain_tail.is_empty());
            assert_eq!(
                serving.predict_mirror_first_narrow_rung(tokens, 0, false, mtp),
                Some((graph.to_owned(), 0, tokens))
            );
            let meta = index.resolve(graph);
            assert!(meta.is_complete_prefill && meta.is_sampling_launch);
        }
        assert_eq!(index.cp4_terminal_for(1024, 4096, false), None);
        assert_eq!(index.cp4_terminal_for(4096, 2048, false), None);
        assert_eq!(index.cp4_terminal_for(4097, 4096, false), None);
        assert_eq!(
            index.widest_non_terminal_cp_prefill_for(4, 4097, false, 4096, &BTreeSet::new()),
            Some(("cp4_prefill4096", 4096))
        );

        let mut lane = make_cp4_test_live(4096, 2048, true, false);
        let st = lane.mtp_prefill.as_mut().unwrap();
        let step = sample_chain_rung("cp4_terminal_prefill4096", 0, 4096, true);
        st.reports[1].boundary = Some(4096);
        let resolve = |reports: &[crate::contract_stage::Report]| {
            resolve_owner_chain_spans(reports, 0, Some(1), std::slice::from_ref(&step), &index)
        };
        assert_eq!(resolve(&st.reports).unwrap(), (vec![(2, Some(4096))], 2));
        st.reports[0].boundary = Some(2048);
        assert!(resolve(&st.reports).is_err());
        assert!(Serving::narrow_cp4_coalesce_span(
            &world.parallelism(),
            &index,
            &st.reports,
            0,
            4096,
            true,
            false,
            false,
            None
        )
        .is_none());
        st.reports[0].boundary = None;
        position_terminal_report(&mut lane, &step, 2);
        let st = lane.mtp_prefill.as_ref().unwrap();
        assert_eq!(st.next, st.last_prefill);
        assert_eq!(st.reports[st.next].prompt_start, 0);
        assert!(st.reports[st.next].sample);

        let lane = make_cp4_test_live(16_384, 4096, true, false);
        let rep = &lane.mtp_prefill.as_ref().unwrap().reports[0];
        let rung = serving
            .build_next_narrow_prefill_rung_with_cp4_cap(&index, &lane, true, rep, Some(4096))
            .0
            .unwrap();
        assert_eq!(rung.chain_tail.len(), 3);
        assert_eq!(rung.chain_tail[2].graph, "cp4_terminal_prefill4096");
        assert!(rung.chain_tail[2].sample);
    }

    #[test]
    fn narrow_cp4_live_step_executes_coalesced_chain_advances_cursor_and_records_telemetry() {
        check_cp4_chain(
            32_768,
            4096,
            false,
            &["cp4_prefill16384", "cp4_prefill16384", "narrow-prefill256"],
            32_638,
        );
    }

    #[test]
    fn narrow_cp4_terminal_sim4_samples_once_and_advances_all_mirrors() {
        check_cp4_chain(4096, 2048, true, &["cp4_terminal_prefill4096"], 4096);
        check_cp4_chain(
            20_480,
            4096,
            true,
            &["cp4_prefill16384", "cp4_terminal_prefill4096"],
            20_480,
        );
    }

    fn check_cp4_chain(
        total: usize,
        chunk: usize,
        terminal: bool,
        expected: &[&str],
        cp_tokens: u64,
    ) {
        use crate::dual_mode::live::narrow_step_fingerprint;
        use crate::dual_mode::runtime::DualModeWorldState;
        use crate::dual_mode::DualModePolicy;

        let world = cp4_test_world(true);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));

        let (decision_rung, chain, lane_uid) = {
            let lane = make_cp4_test_live(total, chunk, false, false);
            let uid = lane.lane_uid;
            let mut s0 = cp4_test_serving(&world, 0);
            if terminal {
                add_cp4_terminals(&mut s0);
            }
            let gidx = s0.dp_ep_graph_index();
            let rep0 = &lane.prefill.as_ref().unwrap().reports[0];
            let (rung_opt, _, _) = s0.build_next_narrow_prefill_rung(&gidx, &lane, false, rep0);
            let rung = rung_opt.expect("CP4 leading rung");
            assert_eq!(rung.graph, expected[0]);
            assert_eq!(rung.chain_tail.len(), expected.len() - 1);
            assert_eq!(rung.sample, expected.len() == 1);
            assert!(rung
                .chain_tail
                .iter()
                .enumerate()
                .all(|(i, r)| r.sample == (i + 2 == expected.len())));
            let chain = rung.chain_tail.clone();
            let mut decision_rung = rung;
            decision_rung.chain_tail.clear();
            (decision_rung, chain, uid)
        };
        let lane_id = dual_mode_lane_id(0, lane_uid);
        let fp =
            narrow_step_fingerprint(1, 1, &decision_rung.graph, &[0], decision_rung.prompt_end);

        let (owner_prefill_remaining, mirror_consumed, rank_launch_graphs): (
            bool,
            Vec<usize>,
            Vec<Vec<String>>,
        ) = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4usize {
                let world = Arc::clone(&world);
                let dm = Arc::clone(&dm);
                let decision_rung = decision_rung.clone();
                let chain = chain.clone();
                handles.push(scope.spawn(move || {
                    let launches = Arc::new(std::sync::Mutex::new(Vec::new()));
                    let hooks = crate::serve::sim4::Hooks {
                        world: Arc::clone(&world),
                        rank: r,
                        ordinal: 0,
                        launches: Arc::clone(&launches),
                        prefill_delay: std::time::Duration::ZERO,
                        decode_delay: Arc::new(|_| std::time::Duration::ZERO),
                        refuse_next_state: std::cell::Cell::new(false),
                        perturbation: None,
                        perturb_calls: std::cell::Cell::new(0),
                        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    };
                    let (owner_has_prefill, mirror_toks) =
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut serving = cp4_test_serving(&world, r);
                            if terminal {
                                add_cp4_terminals(&mut serving);
                            }
                            serving.begin_wave(1);
                            let mut epoch = DualModeEpochState::new(
                                dm,
                                crate::dual_mode::live::NarrowGraphMenu {
                                    has_narrow_prefill: true,
                                    ..Default::default()
                                },
                            );
                            epoch.narrow_slots_by_lane.insert(lane_id, 0);
                            epoch.enrolled_lanes.insert(lane_id);
                            let mut lives = Vec::new();
                            let _peer_guard = if r == 0 {
                                let (mut lane, peer) =
                                    make_cp4_test_live_with_peer(total, chunk, false, false);
                                lane.lane_uid = lane_uid;
                                lives.push(lane);
                                Some(peer)
                            } else {
                                epoch.mirrors.insert(
                                    lane_id,
                                    super::super::LiveMirror {
                                        state_slot: 1,
                                        generation: 1,
                                        ids: Arc::new(vec![42u32; total]),
                                        sampling: ember_core::stage::Sampling::default(),
                                        budget: 64,
                                        eos_count: 1,
                                        consumed_tokens: 0,
                                        pending_token: -1,
                                        pages: vec![0; 512],
                                        page_leases: Vec::new(),
                                        pinned_blocks: Vec::new(),
                                        prompt_blocks: Arc::from([]),
                                        block_digests: Vec::new(),
                                        grammar_mask: None,
                                    },
                                );
                                None
                            };
                            let mut first_error = None;
                            serving
                                .run_narrow_prefill_step(
                                    &mut epoch,
                                    &mut lives,
                                    1,
                                    lane_id,
                                    0,
                                    0,
                                    &decision_rung,
                                    &chain,
                                    None,
                                    fp,
                                    &mut first_error,
                                )
                                .expect("run_narrow_prefill_step CP4 chain");
                            assert!(first_error.is_none());
                            let owner_has_prefill =
                                lives.first().is_some_and(|l| l.prefill.is_some());
                            let mirror_toks =
                                epoch.mirrors.get(&lane_id).map_or(0, |m| m.consumed_tokens);
                            (owner_has_prefill, mirror_toks)
                        });
                    let graphs: Vec<String> = launches
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|(_, _, g)| g.clone())
                        .collect();
                    (owner_has_prefill, mirror_toks, graphs)
                }));
            }
            let results: Vec<(bool, usize, Vec<String>)> =
                handles.into_iter().map(|h| h.join().unwrap()).collect();
            (
                results[0].0,
                results[1..].iter().map(|(_, t, _)| *t).collect(),
                results.into_iter().map(|(_, _, g)| g).collect(),
            )
        });

        for (r, graphs) in rank_launch_graphs.iter().enumerate() {
            assert_eq!(graphs.as_slice(), expected, "rank {r} lockstep launches");
        }
        assert!(!owner_prefill_remaining);
        assert_eq!(mirror_consumed, vec![total; 3]);
        let tel = world.dp_ep_step_telemetry();
        assert_eq!(
            tel.cp4_prefill_steps,
            expected.iter().filter(|g| g.starts_with("cp4_")).count() as u64
        );
        assert_eq!(tel.cp_prefill_tokens, cp_tokens);
    }

    #[test]
    fn narrow_cp4_caps_chunk_to_4096_when_active_decoders_exist_and_preserves_16384_when_cold() {
        let world = cp4_test_world(true);
        let serving = cp4_test_serving(&world, 0);
        let gidx = serving.dp_ep_graph_index();
        let lane = make_cp4_test_live(32_768, 4096, false, false);
        let rep0 = &lane.prefill.as_ref().unwrap().reports[0];

        // Pure-cold (no active decoders): retains full 16,384-token CP4 coalescing.
        let (cold_rung, _, _) =
            serving.build_next_narrow_prefill_rung_with_cp4_cap(&gidx, &lane, false, rep0, None);
        let cold_rung = cold_rung.expect("cold CP4 leading rung");
        assert_eq!(cold_rung.graph, "cp4_prefill16384");
        assert_eq!(cold_rung.prompt_start, 0);
        assert_eq!(cold_rung.prompt_end, 16_384);

        // With active Narrow decoders: caps CP4 coalescing to `cp4_prefill4096`
        // (`1,024` local tok/GPU, ~95 ms instead of ~358 ms) on both leading
        // rung and chain tail.
        let (mixed_rung, _, _) = serving.build_next_narrow_prefill_rung_with_cp4_cap(
            &gidx,
            &lane,
            false,
            rep0,
            Some(NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS),
        );
        let mixed_rung = mixed_rung.expect("active-decode CP4 leading rung");
        assert_eq!(mixed_rung.graph, "cp4_prefill4096");
        assert_eq!(mixed_rung.prompt_start, 0);
        assert_eq!(mixed_rung.prompt_end, 4_096);
        assert!(
            mixed_rung
                .chain_tail
                .iter()
                .all(|c| c.prompt_end - c.prompt_start <= NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS),
            "chain_tail must also honor active-decoder 4096 cap: {:?}",
            mixed_rung.chain_tail
        );
    }

    #[test]
    fn narrow_join_prearm_honors_active_decode_cp4_cap_symmetrically_across_owner_and_mirrors() {
        let world = cp4_test_world(true);
        let s0 = cp4_test_serving(&world, 0);
        let s1 = cp4_test_serving(&world, 1);
        let cap = Some(NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS);

        // 1. 32k cold prompt (boot 4096 chunks): cold selects `cp4_prefill16384`,
        //    active-decode caps BOTH owner and mirror prearm to `cp4_prefill4096`.
        let lane_32k = make_cp4_test_live(32_768, 4096, true, false);
        assert_eq!(
            s0.plan_owner_first_narrow_cp4_span(&lane_32k, None),
            Some(("cp4_prefill16384".to_string(), 0, 16_384))
        );
        assert_eq!(
            s1.predict_mirror_first_narrow_rung_with_cp4_cap(32_768, 0, true, true, None),
            Some(("cp4_prefill16384".to_string(), 0, 16_384))
        );
        assert_eq!(
            s0.plan_owner_first_narrow_cp4_span(&lane_32k, cap),
            Some(("cp4_prefill4096".to_string(), 0, 4_096))
        );
        assert_eq!(
            s1.predict_mirror_first_narrow_rung_with_cp4_cap(32_768, 0, true, true, cap),
            Some(("cp4_prefill4096".to_string(), 0, 4_096))
        );

        // 2. 13k partial-CP4 closing tail (13,000 tok -> enc = 12,870 >= 75% of 16,384):
        //    cold selects partial `cp4_prefill16384` (`0..12,870`), while active-decode
        //    caps BOTH owner and mirror to exact-fit `cp4_prefill4096` (`0..4096`)
        //    instead of overshooting via `select_partial_cp4_tail`.
        let lane_13k = make_cp4_test_live(13_000, 4096, true, false);
        assert_eq!(
            s0.plan_owner_first_narrow_cp4_span(&lane_13k, None),
            Some(("cp4_prefill16384".to_string(), 0, 12_870))
        );
        assert_eq!(
            s1.predict_mirror_first_narrow_rung_with_cp4_cap(13_000, 0, true, true, None),
            Some(("cp4_prefill16384".to_string(), 0, 12_870))
        );
        assert_eq!(
            s0.plan_owner_first_narrow_cp4_span(&lane_13k, cap),
            Some(("cp4_prefill4096".to_string(), 0, 4_096))
        );
        assert_eq!(
            s1.predict_mirror_first_narrow_rung_with_cp4_cap(13_000, 0, true, true, cap),
            Some(("cp4_prefill4096".to_string(), 0, 4_096))
        );

        // 3. Mid-wave 32k join (2048 admission chunks): cold selects `cp4_prefill8192`,
        //    active-decode caps BOTH owner and mirror to `cp4_prefill4096`.
        let lane_mid = make_cp4_test_live(32_768, 2048, true, false);
        assert_eq!(
            s0.plan_owner_first_narrow_cp4_span(&lane_mid, None),
            Some(("cp4_prefill8192".to_string(), 0, 8_192))
        );
        assert_eq!(
            s1.predict_mirror_first_narrow_rung_with_cp4_cap(32_768, 0, false, true, None),
            Some(("cp4_prefill8192".to_string(), 0, 8_192))
        );
        assert_eq!(
            s0.plan_owner_first_narrow_cp4_span(&lane_mid, cap),
            Some(("cp4_prefill4096".to_string(), 0, 4_096))
        );
        assert_eq!(
            s1.predict_mirror_first_narrow_rung_with_cp4_cap(32_768, 0, false, true, cap),
            Some(("cp4_prefill4096".to_string(), 0, 4_096))
        );

        // 4. World-invariance of `narrow_join_active_decode_cp4_cap`:
        //    Empty / prefilling-only / unenrolled / unresumed mirrors return `None`,
        //    while an enrolled active decoder on rank 0 returns `Some(4096)` identically
        //    on owner rank 0 and follower mirror rank 1.
        use crate::dual_mode::live::NarrowGraphMenu;
        use crate::dual_mode::runtime::DualModeWorldState;
        use crate::dual_mode::DualModePolicy;
        use crate::serve::dp_ep_wave::dual_mode_step::LiveMirror;

        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
        let mut e1 = DualModeEpochState::new(dm, NarrowGraphMenu::default());

        // Prefilling-only lane on rank 0 -> None on both ranks.
        let lives0_prefill = vec![make_cp4_test_live(8_192, 4096, true, false)];
        assert_eq!(
            s0.narrow_join_active_decode_cp4_cap(&e0, &lives0_prefill),
            None
        );
        assert_eq!(s1.narrow_join_active_decode_cp4_cap(&e1, &[]), None);

        // Active decoder on rank 0 BEFORE enrollment -> None (unenrolled lanes are ignored).
        let mut dec0 = make_cp4_test_live(256, 256, true, false);
        dec0.lane_uid = 42;
        dec0.mtp_prefill = None;
        dec0.prefill = None;
        dec0.pending = 7;
        dec0.budget = 16;
        let lid = dual_mode_lane_id(0, dec0.lane_uid);
        assert!(lane_is_spec_ready(&dec0) || lane_is_dense_ready(&dec0));
        assert_eq!(
            s0.narrow_join_active_decode_cp4_cap(&e0, std::slice::from_ref(&dec0)),
            None
        );

        // Unresumed `use_narrow_resume` mirror (`pending_token == -1`) -> None.
        e1.mirrors.insert(
            lid,
            LiveMirror {
                state_slot: 1,
                generation: 1,
                ids: Arc::new(vec![1; 256]),
                sampling: ember_core::stage::Sampling::default(),
                budget: 16,
                eos_count: 1,
                consumed_tokens: 256,
                pending_token: -1,
                pages: Vec::new(),
                page_leases: Vec::new(),
                pinned_blocks: Vec::new(),
                prompt_blocks: Arc::from([]),
                block_digests: Vec::new(),
                grammar_mask: None,
            },
        );
        assert_eq!(s1.narrow_join_active_decode_cp4_cap(&e1, &[]), None);

        // Once enrolled & decoding (`enrolled_lanes` on owner, `pending_token >= 0` on mirror):
        // BOTH ranks agree on `Some(NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS)`.
        e0.enrolled_lanes.insert(lid);
        e1.enrolled_lanes.insert(lid);
        e1.mirrors.get_mut(&lid).unwrap().pending_token = 7;
        assert_eq!(
            s0.narrow_join_active_decode_cp4_cap(&e0, std::slice::from_ref(&dec0)),
            cap
        );
        assert_eq!(s1.narrow_join_active_decode_cp4_cap(&e1, &[]), cap);

        // Finished lane (`done = true` on owner, `budget = 0` on mirror) -> back to `None`.
        dec0.done = true;
        e1.mirrors.get_mut(&lid).unwrap().budget = 0;
        assert_eq!(
            s0.narrow_join_active_decode_cp4_cap(&e0, std::slice::from_ref(&dec0)),
            None
        );
        assert_eq!(s1.narrow_join_active_decode_cp4_cap(&e1, &[]), None);
    }

    #[test]
    fn restore_narrow_chain_prefix_slice_chains_sub_slices_and_rejects_mismatches() {
        let ids: Vec<u32> = (100..4196).collect();
        // Start with a 4096-token non-CP gathered prearm `[0..4096)`.
        let mut chain_slot = Some(PrearmedEngram::Gathered {
            graph: "narrow-prefill4096".to_string(),
            sequence: 1,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            ),
        });

        // Step 0 (`[0..1024)`): takes `PrefixSlice(1024)`, advances consumed cursor,
        // and restores `[1024..4096)` for Step 1 (`[1024..2048)`).
        let plan0 = upcast_engram::take_upcast_prearmed_plan(
            &mut chain_slot,
            true,
            &ids,
            0,
            1024,
            1024,
            None,
        );
        let pending_after_0 = match plan0 {
            Some(upcast_engram::UpcastPrearmedPlan::PrefixSlice {
                pending,
                slice_tokens,
            }) => {
                assert_eq!(slice_tokens, 1024);
                pending.with_consumed_tokens_for_test(1024)
            }
            _ => panic!("step 0 must take PrefixSlice(1024)"),
        };
        restore_narrow_chain_prefix_slice(
            &mut chain_slot,
            "narrow-prefill1024",
            2,
            1024,
            2048,
            pending_after_0,
        );
        assert!(chain_slot.is_some());

        // Step 1 (`[1024..2048)`): chains a second `PrefixSlice(1024)` zero-re-gather,
        // and restores `[2048..4096)` for Step 2 (`[2048..4096)`).
        let plan1 = upcast_engram::take_upcast_prearmed_plan(
            &mut chain_slot,
            true,
            &ids,
            1024,
            2048,
            1024,
            None,
        );
        let pending_after_1 = match plan1 {
            Some(upcast_engram::UpcastPrearmedPlan::PrefixSlice {
                pending,
                slice_tokens,
            }) => {
                assert_eq!(slice_tokens, 1024);
                pending.with_consumed_tokens_for_test(2048)
            }
            _ => panic!("step 1 must chain PrefixSlice(1024)"),
        };
        restore_narrow_chain_prefix_slice(
            &mut chain_slot,
            "narrow-prefill2048",
            3,
            2048,
            4096,
            pending_after_1,
        );

        // Step 2 (`[2048..4096)`): consumes exact remaining tail via `Exact`.
        let plan2 = upcast_engram::take_upcast_prearmed_plan(
            &mut chain_slot,
            true,
            &ids,
            2048,
            4096,
            2048,
            None,
        );
        assert!(
            matches!(plan2, Some(upcast_engram::UpcastPrearmedPlan::Exact(_))),
            "final tail [2048..4096) must complete via Exact"
        );
        assert!(chain_slot.is_none());

        // Fail-closed rejections: gap start, overshoot end, or empty span drop cleanly.
        for (bad_start, bad_end) in [(1025, 2048), (1024, 4097), (1024, 1024)] {
            let sliced =
                crate::engram_delivery::PendingPrefetch::for_window_test(4096, 4096, &ids, 0, 4096)
                    .with_consumed_tokens_for_test(1024);
            let mut dest = None;
            restore_narrow_chain_prefix_slice(
                &mut dest,
                "narrow-prefill1024",
                4,
                bad_start,
                bad_end,
                sliced,
            );
            assert!(
                dest.is_none(),
                "mismatched span ({bad_start}..{bad_end}) must drop fail-closed"
            );
        }
    }
}
