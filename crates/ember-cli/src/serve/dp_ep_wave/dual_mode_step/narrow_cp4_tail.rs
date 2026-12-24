//! Partial-live Narrow `CP4-EP4` tail coalescing and minimal single-strip
//! closing terminal split (`Refs #2516, #2479`).
//!
//! In Export #1 (`deepseek41/decoder.py`, `attention.py`, `bootstrap.py`):
//! - Every `cp4_prefill{4096,8192,16384}` graph executes 4× parallel W4A4-MX
//!   MoE + MXFP4 EP4 dispatch (`~52k tok/s` fleet, `~19 µs/tok`) and already
//!   gates `compress_half`, `window_writer`, `router`, `shared`, and `ep_a2a`
//!   cleanly on partial `live_counts < capacity`.
//! - By contrast, `narrow-terminal_prefill4096` executes replicated TP4 W4A8
//!   attention/FFN + 40-layer PCIe AllReduce (`~45–50 µs/tok`, `~145–200 ms`
//!   for 3k–4k token tails), while `narrow-prefill256` (`129..=130` tokens)
//!   rebuilds the full 128-token YOCO sliding window and samples directly over
//!   low-latency P2P collectives in `~15 ms`.
//!
//! Previously, `narrow_cp4_coalesce_span` required exact report-aligned full
//! `span == cap`, leaving 32k (`31,669` tok) at 4 launches with a 2,997-tok
//! `narrow-terminal_prefill4096`, 64k (`63,295` tok) at 6 launches with a
//! 1,855-tok terminal, 128k (`126,495` tok) with a 3,615-tok terminal, and 4k
//! prompts entirely on `narrow-terminal_prefill4096`.
//!
//! This module:
//! 1. Detects eligible closing tails with zero interior snapshot/boundary
//!    barriers and picks a high-utilization partial-live `cp4_prefill{T}`
//!    (`>= 50%` on the smallest CP4 bucket `4096`, replacing only `> 2048`-tok
//!    `narrow-terminal_prefill4096`; `>= 75%` on wider `8192`/`16384` buckets)
//!    with an even-aligned encoder length (zero `ratio=2` compressor carry
//!    when `start` is even), leaving `129..=130` tokens (`>= TERMINAL_PREFILL_MIN_TOKENS`)
//!    for a tiny `<= 512`-cap closing narrow terminal (`narrow-prefill256`).
//! 2. Atomically materializes the mid-report split onto the owner's
//!    `state.reports` + `state.frame` (reusing `coexec_subchunk::splice_subchunk_frame`)
//!    before launching any GPU work, keeping `resolve_owner_chain_spans`,
//!    `finish_packed_lane_post_launch`, `advance_coalesced_owner_reports`,
//!    trailing `snapshot1` checkpoints, and Narrow -> Wide (`WidenImmediate`)
//!    transitions 100% report-aligned and fail-closed.

use std::collections::BTreeSet;

use anyhow::{Context, Result};

use super::*;
use crate::contract_stage::TERMINAL_PREFILL_MIN_TOKENS;
use crate::dual_mode::live::NarrowPrefillChainRung;
use crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex;
use crate::serve::dp_ep_wave::parse_prefill_capacity;
use crate::serve::dp_ep_wave::prefill_select::splice_subchunk_frame;

/// Maximum narrow closing terminal capacity (`256` on Export #1 via
/// `narrow-prefill256`, or `512` via `narrow-terminal_prefill512`) allowed
/// when splitting a large closing tail off a partial-live `cp4_prefill{T}`.
const PARTIAL_CP4_MAX_CLOSING_TERMINAL_CAP: usize = 512;

/// Resolved Narrow `CP4-EP4` coalescing span starting at `reports[start_idx]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NarrowCp4Span<'a> {
    pub(super) graph: &'a str,
    pub(super) prompt_start: usize,
    pub(super) prompt_end: usize,
    /// Full reports consumed, including the sampling report for a signed
    /// terminal (`prompt_end == ids_len`), excluding a partially split report.
    pub(super) consumed_reports: usize,
    /// When `Some((term_graph, term_start, term_end))`, `prompt_end` lands
    /// strictly inside the closing sampling report and the immediate next rung
    /// is the minimal closing narrow terminal covering `term_start..term_end`.
    pub(super) closing_terminal: Option<(&'a str, usize, usize)>,
}

/// Choose a high-utilization partial-live `cp4_prefill{T}` + minimal closing
/// narrow terminal `(cp4_graph, enc_tokens, closing_narrow_term_graph)` for a
/// contiguous closing tail of `remaining` uncached tokens (`effective_max`
/// caps `T`).
///
/// Fails closed (`None`) unless:
/// - `parallelism` supports `CP4` and declares `cp4_prefill*` graphs;
/// - `remaining > TERMINAL_PREFILL_MIN_TOKENS` (`129`) with even-aligned
///   encoder span `enc = (remaining - 129) & !1`;
/// - a tiny closing narrow terminal covering `remaining - enc` (`129..=130`)
///   exists with capacity `<= PARTIAL_CP4_MAX_CLOSING_TERMINAL_CAP` (`512`)
///   and strictly smaller than the single-step baseline terminal when
///   `remaining` fits in one narrow terminal;
/// - the tightest covering `cp4_prefill{C}` (`enc <= C <= effective_max`)
///   meets utilization `>= 50%` on the smallest CP4 bucket (`enc >= 2048` for
///   `4096`, strictly replacing `narrow-terminal_prefill4096`) or `>= 75%` on
///   wider buckets (`enc >= 6144` for `8192`, `enc >= 12288` for `16384`).
pub(super) fn select_partial_cp4_tail<'a>(
    parallelism: &ember_core::ParallelismContract,
    graph_index: &'a DpEpGraphIndex,
    remaining: usize,
    effective_max: usize,
    no_mtp: bool,
) -> Option<(&'a str, usize, &'a str)> {
    if !parallelism.supports_cp_group(4) || !graph_index.has_wide_cp4_prefills() {
        return None;
    }
    let max_cap = parallelism.ep_cp_prefill_max_tokens().min(effective_max);
    if max_cap == 0 || remaining <= TERMINAL_PREFILL_MIN_TOKENS {
        return None;
    }
    // Keep `enc` even so `ratio=2` compressed-KV leaves zero carry when
    // `start` is even; `term` is 129 or 130 (>= TERMINAL_PREFILL_MIN_TOKENS).
    let raw_enc = remaining - TERMINAL_PREFILL_MIN_TOKENS;
    let enc = raw_enc & !1;
    if enc == 0 {
        return None;
    }
    let term = remaining - enc;
    let term_graph = graph_index.narrow_prefill_graph_for(term, true, no_mtp)?;
    let term_cap = parse_prefill_capacity(term_graph);
    if term_cap == 0 || term_cap > PARTIAL_CP4_MAX_CLOSING_TERMINAL_CAP {
        return None;
    }
    if let Some(baseline_term) = graph_index.narrow_prefill_graph_for(remaining, true, no_mtp) {
        let baseline_cap = parse_prefill_capacity(baseline_term);
        if baseline_cap <= term_cap {
            return None;
        }
    }
    let empty_refused = BTreeSet::new();
    let (cp4_graph, cp4_cap, smallest_cp4_cap) =
        graph_index.smallest_cp_prefill_covering(4, enc, max_cap, no_mtp, &empty_refused)?;
    let min_live = if cp4_cap == smallest_cp4_cap {
        // Smallest CP4 bucket (4096): >= 50% (2048+), strictly replacing
        // >2048-token `narrow-terminal_prefill4096` without touching <=2048.
        cp4_cap / 2
    } else {
        // Wider CP4 buckets (8192 / 16384): >= 75% (6144+ / 12288+),
        // collapsing multi-launch tails while avoiding under-utilized padding.
        (cp4_cap.saturating_mul(3)) / 4
    };
    if enc < min_live {
        return None;
    }
    Some((cp4_graph, enc, term_graph))
}

/// Plan the widest eligible Narrow `CP4-EP4` span starting at
/// `reports[start_idx]` — choosing either a high-utilization partial-live CP4
/// closing tail (plus its minimal `129..=130`-token closing narrow terminal)
/// or the widest exact-fit report-aligned full CP4 rung.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_narrow_cp4_coalesce_span<'a>(
    parallelism: &ember_core::ParallelismContract,
    graph_index: &'a DpEpGraphIndex,
    reports: &[crate::contract_stage::Report],
    start_idx: usize,
    ids_len: usize,
    is_mtp: bool,
    is_media: bool,
    prompt_logprobs: bool,
    cp4_max_tokens_cap: Option<usize>,
) -> Option<NarrowCp4Span<'a>> {
    if is_media || prompt_logprobs || !parallelism.supports_cp_group(4) {
        return None;
    }
    let first = reports.get(start_idx)?;
    if graph_index.is_state_transfer(&first.graph)
        || first.pending_input
        || first.prompt_end <= first.prompt_start
        || first.prompt_end > ids_len
    {
        return None;
    }
    let remaining_tokens = ids_len.saturating_sub(first.prompt_start);
    let max_cp_tokens = parallelism.ep_cp_prefill_max_tokens();
    if max_cp_tokens == 0 || remaining_tokens <= 1 {
        return None;
    }
    let no_mtp = !is_mtp && first.graph.ends_with("-no-mtp");
    let base_chunk = first.prompt_end - first.prompt_start;
    let mut effective_max = max_cp_tokens.min(base_chunk.saturating_mul(4));
    if let Some(cap) = cp4_max_tokens_cap {
        effective_max = effective_max.min(cap);
    }

    let terminal = graph_index.cp4_terminal_for(remaining_tokens, effective_max, no_mtp);
    if terminal.is_none() && !graph_index.has_wide_cp4_prefills() {
        return None;
    }

    // Check whether contiguous reports from `start_idx` reach `ids_len` cleanly
    // with zero interior snapshot/boundary barriers or non-final sampling rungs.
    let mut tail_reaches_end = false;
    let mut closing_offset = 0usize;
    let mut scan_prev_end = first.prompt_start;
    for (offset, rep) in reports[start_idx..].iter().enumerate() {
        if graph_index.is_state_transfer(&rep.graph)
            || rep.pending_input
            || (offset > 0 && rep.prompt_start != scan_prev_end)
            || rep.prompt_end <= rep.prompt_start
            || rep.prompt_end > ids_len
            || (!is_mtp && rep.graph.ends_with("-no-mtp")) != no_mtp
        {
            break;
        }
        let is_closing = rep.prompt_end == ids_len;
        if is_closing {
            if rep.sample {
                tail_reaches_end = true;
                closing_offset = offset;
            }
            break;
        }
        if rep.sample
            || rep.boundary.is_some()
            || graph_index.requires_complete_non_sampling_prefill(&rep.graph, rep.sample)
        {
            break;
        }
        scan_prev_end = rep.prompt_end;
    }

    if tail_reaches_end {
        // A signed terminal consumes the closing report itself, including
        // its sample and any final cache boundary. No synthetic split.
        if let Some(graph) = terminal {
            return Some(NarrowCp4Span {
                graph,
                prompt_start: first.prompt_start,
                prompt_end: ids_len,
                consumed_reports: closing_offset + 1,
                closing_terminal: None,
            });
        }
        if let Some((cp4_graph, enc_tokens, term_graph)) = select_partial_cp4_tail(
            parallelism,
            graph_index,
            remaining_tokens,
            effective_max,
            no_mtp,
        ) {
            let prompt_end = first.prompt_start.saturating_add(enc_tokens);
            // If `prompt_end` lands on an exact intermediate report boundary
            // (e.g. a mid-wave 2048-chunk join with a 129-tok final report),
            // consume those full reports directly with no report split.
            let closing_rep = &reports[start_idx + closing_offset];
            if prompt_end == closing_rep.prompt_start {
                return Some(NarrowCp4Span {
                    graph: cp4_graph,
                    prompt_start: first.prompt_start,
                    prompt_end,
                    consumed_reports: closing_offset,
                    closing_terminal: None,
                });
            }
            if prompt_end > closing_rep.prompt_start && prompt_end < closing_rep.prompt_end {
                return Some(NarrowCp4Span {
                    graph: cp4_graph,
                    prompt_start: first.prompt_start,
                    prompt_end,
                    consumed_reports: closing_offset,
                    closing_terminal: Some((term_graph, prompt_end, ids_len)),
                });
            }
            // Also check if `prompt_end` falls inside a non-closing report
            // (only possible if the closing report had < 129 tokens, which
            // terminal deferral never creates, so fail closed to exact-fit).
        }
    }

    // Fallback: exact-fit report-aligned full `cp4_prefill{T}` coalescing
    // strictly before any sampling, boundary, pre-snapshot complete prefill,
    // or state-transfer report.
    if first.sample
        || first.boundary.is_some()
        || first.prompt_end >= ids_len
        || graph_index.requires_complete_non_sampling_prefill(&first.graph, first.sample)
    {
        return None;
    }
    let empty_refused = BTreeSet::new();
    let (_, widest_cap) = crate::serve::dp_ep_wave::prefill_select::select_narrow_cp4_upgrade(
        parallelism,
        graph_index,
        remaining_tokens,
        no_mtp,
        is_media,
        prompt_logprobs,
        &empty_refused,
    )?;
    let mut exact_max = widest_cap.min(base_chunk.saturating_mul(4));
    if let Some(cap) = cp4_max_tokens_cap {
        exact_max = exact_max.min(cap);
    }
    let mut prev_end = first.prompt_start;
    let mut best: Option<NarrowCp4Span<'a>> = None;
    for (offset, rep) in reports[start_idx..].iter().enumerate() {
        if rep.sample
            || rep.pending_input
            || rep.boundary.is_some()
            || graph_index.is_state_transfer(&rep.graph)
            || graph_index.requires_complete_non_sampling_prefill(&rep.graph, rep.sample)
            || (offset > 0 && rep.prompt_start != prev_end)
            || rep.prompt_end <= rep.prompt_start
            || rep.prompt_end >= ids_len
        {
            break;
        }
        if (!is_mtp && rep.graph.ends_with("-no-mtp")) != no_mtp {
            break;
        }
        let span = rep.prompt_end - first.prompt_start;
        if span > exact_max {
            break;
        }
        if let Some((graph, cap)) = graph_index.widest_non_terminal_cp_prefill_for(
            4,
            remaining_tokens,
            no_mtp,
            span,
            &empty_refused,
        ) {
            if cap == span {
                best = Some(NarrowCp4Span {
                    graph,
                    prompt_start: first.prompt_start,
                    prompt_end: rep.prompt_end,
                    consumed_reports: offset + 1,
                    closing_terminal: None,
                });
            }
        }
        prev_end = rep.prompt_end;
    }
    best
}

struct PendingTerminalSplit {
    split_idx: usize,
    split_end: usize,
    orig_start: usize,
    orig_end: usize,
    orig_graph: String,
    orig_seq: i64,
    orig_boundary: Option<usize>,
    cp4_graph: String,
    execution_rows: u64,
    no_mtp: bool,
}

impl Serving {
    /// Atomically materialize a mid-report closing terminal split on `lane`
    /// when `steps` includes a partial-live `cp4_prefill*` step whose
    /// `prompt_end` lands strictly inside the closing sampling report.
    ///
    /// Runs *before* `resolve_owner_chain_spans` and *before* any GPU launch so
    /// every downstream step — `resolve_owner_chain_spans`,
    /// `finish_packed_lane_post_launch`, `advance_coalesced_owner_reports`,
    /// trailing `snapshot1` checkpoints, and Narrow -> Wide (`WidenImmediate`)
    /// handoffs — sees a 100% report-aligned, pre-staged ladder.
    pub(super) fn materialize_owner_narrow_cp4_terminal_split(
        &mut self,
        lane: &mut Live,
        is_mtp: bool,
        steps: &[NarrowPrefillChainRung],
    ) -> Result<()> {
        let pending = {
            let (reports, start_next, last_prefill, execution_rows) = if is_mtp {
                let Some(st) = lane.mtp_prefill.as_ref() else {
                    return Ok(());
                };
                (
                    st.reports.as_slice(),
                    st.next,
                    Some(st.last_prefill),
                    st.execution_rows,
                )
            } else {
                let Some(st) = lane.prefill.as_ref() else {
                    return Ok(());
                };
                (st.reports.as_slice(), st.next, None, 1)
            };
            let mut found: Option<PendingTerminalSplit> = None;
            for step in steps {
                if step.sample
                    || crate::prefill_policy::cp_prefill_spec(&step.graph)
                        .is_none_or(|(g, _)| g != 4)
                {
                    continue;
                }
                if let Some(rel) = reports[start_next..].iter().position(|r| {
                    r.prompt_start < step.prompt_end && step.prompt_end < r.prompt_end
                }) {
                    let split_idx = start_next + rel;
                    let rep = &reports[split_idx];
                    anyhow::ensure!(
                        rep.sample
                            && !rep.pending_input
                            && rep.prompt_end == lane.ids.len()
                            && last_prefill.is_none_or(|lp| lp == split_idx),
                        "partial-live CP4 step {} ({}..{}) may only split the closing sampling \
                         report (got index {split_idx} {} {}..{}, sample={})",
                        step.graph,
                        step.prompt_start,
                        step.prompt_end,
                        rep.graph,
                        rep.prompt_start,
                        rep.prompt_end,
                        rep.sample,
                    );
                    let rem_tokens = rep.prompt_end.saturating_sub(step.prompt_end);
                    anyhow::ensure!(
                        rem_tokens >= TERMINAL_PREFILL_MIN_TOKENS,
                        "partial-live CP4 step {} leaves {rem_tokens} terminal tokens (< {})",
                        step.graph,
                        TERMINAL_PREFILL_MIN_TOKENS,
                    );
                    found = Some(PendingTerminalSplit {
                        split_idx,
                        split_end: step.prompt_end,
                        orig_start: rep.prompt_start,
                        orig_end: rep.prompt_end,
                        orig_graph: rep.graph.clone(),
                        orig_seq: rep.sequence,
                        orig_boundary: rep.boundary,
                        cp4_graph: step.graph.clone(),
                        execution_rows,
                        no_mtp: !is_mtp && rep.graph.ends_with("-no-mtp"),
                    });
                    break;
                }
            }
            found
        };

        let Some(split) = pending else {
            return Ok(());
        };
        let rem_tokens = split.orig_end - split.split_end;
        let empty_refused = BTreeSet::new();
        let rem_graph = self
            .dp_ep_graph_index()
            .smallest_wide_complete_prefill_for(rem_tokens, split.no_mtp, &empty_refused)
            .map(str::to_owned)
            .unwrap_or_else(|| split.orig_graph.clone());
        let completion_frames = self.completion_frame_count();
        let rem_seq = self
            .submission
            .max(split.orig_seq)
            .saturating_add(steps.len() as i64 + 1)
            .max(1);

        let (prefix_engram_rows, rem_engram_rows, rem_frame, mut rem_report) =
            if self.s.session.is_some() {
                let prefix_engram_rows =
                    if is_mtp && self.engram_full() && self.engram_consumes(&split.cp4_graph) {
                        self.engram_rows_for(&split.cp4_graph)?
                    } else {
                        0
                    };
                let rem_engram_rows =
                    if is_mtp && self.engram_full() && self.engram_consumes(&rem_graph) {
                        self.engram_rows_for(&rem_graph)?
                    } else {
                        0
                    };
                let eos_count = lane_device_eos_count(lane, self.eos.len());
                let rem_lane_ref = crate::contract_stage::PrefillBatchLaneRef {
                    slot: lane.slot,
                    state_slot: lane.state_slot,
                    generation: lane.resume.generation,
                    consumed: split.split_end as i64,
                    tokens: &lane.ids[split.split_end..split.orig_end],
                    pages: &lane.pages,
                    sample: true,
                    sampling: &lane.sampling,
                    budget: lane.budget,
                    eos_count,
                };
                let (contracts, plan, eos, cache) = self.contract_stage_parts();
                let (frame, report, _) =
                    crate::contract_stage::stage_single_prefill_rung_compiled_deferred(
                        cache,
                        contracts,
                        plan,
                        &rem_graph,
                        &rem_lane_ref,
                        &lane.ids,
                        eos,
                        rem_seq,
                        split.execution_rows,
                    )
                    .with_context(|| {
                        format!(
                            "staging closing wide terminal remainder {rem_graph} ({}..{}) for \
                             partial-live CP4 split",
                            split.split_end, split.orig_end
                        )
                    })?;
                (prefix_engram_rows, rem_engram_rows, frame, report)
            } else {
                let frames = completion_frames.max(1);
                let report = crate::contract_stage::Report {
                    graph: rem_graph,
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: true,
                    pending_input: false,
                    prompt_start: split.split_end,
                    prompt_end: split.orig_end,
                    frame: rem_seq.rem_euclid(frames) as usize,
                    sequence: rem_seq,
                    boundary: None,
                };
                (0, 0, ember_core::Frame::default(), report)
            };

        rem_report.boundary = split.orig_boundary;
        let prefix_report = crate::contract_stage::Report {
            graph: split.cp4_graph,
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: split.orig_start,
            prompt_end: split.split_end,
            frame: 0,
            sequence: split.orig_seq,
            boundary: None,
        };

        let k = split.split_idx;
        if is_mtp {
            let state = lane
                .mtp_prefill
                .as_mut()
                .context("partial-live CP4 split: missing mtp_prefill state")?;
            splice_subchunk_frame(&mut state.frame, k, rem_frame);
            state.local_launches.shift_after(k);
            state.whole_ladder = false;
            state.page_table_window_len = 0;
            state.reports[k] = rem_report;
            state.reports.insert(k, prefix_report);
            state.last_prefill = state.last_prefill.saturating_add(1);
            if k < state.engram_rows.len() {
                state.engram_rows[k] = rem_engram_rows;
                state.engram_rows.insert(k, prefix_engram_rows);
            }
            state.bump_trailing_sequences(
                k.saturating_add(2),
                rem_seq.saturating_add(1),
                completion_frames,
            );
        } else {
            let state = lane
                .prefill
                .as_mut()
                .context("partial-live CP4 split: missing dense prefill state")?;
            splice_subchunk_frame(&mut state.frame, k, rem_frame);
            state.local_launches.shift_after(k);
            state.staging.launch_index = None;
            state.first_rung = None;
            state.page_table_window_len = 0;
            state.whole_ladder = false;
            state.reports[k] = rem_report;
            state.reports.insert(k, prefix_report);
            state.bump_trailing_sequences(
                k.saturating_add(2),
                rem_seq.saturating_add(1),
                completion_frames,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::narrow_prefill_chain::{
        cp4_test_serving, cp4_test_world, make_cp4_test_live,
    };
    use super::*;

    fn collect_full_plan(
        serving: &Serving,
        total_tokens: usize,
        chunk: usize,
        is_mtp: bool,
    ) -> Vec<(String, usize, usize, bool)> {
        let graph_index = serving.dp_ep_graph_index();
        let lane = make_cp4_test_live(total_tokens, chunk, is_mtp, false);
        let first_rep = if is_mtp {
            &lane.mtp_prefill.as_ref().unwrap().reports[0]
        } else {
            &lane.prefill.as_ref().unwrap().reports[0]
        };
        let (rung_opt, _, _) =
            serving.build_next_narrow_prefill_rung(&graph_index, &lane, is_mtp, first_rep);
        let rung = rung_opt.expect("leading narrow rung");
        let mut out = vec![(rung.graph, rung.prompt_start, rung.prompt_end, rung.sample)];
        for step in rung.chain_tail {
            out.push((step.graph, step.prompt_start, step.prompt_end, step.sample));
        }
        out
    }

    #[test]
    fn run2_32k_64k_128k_and_4k_to_16k_coalesce_partial_cp4_onto_minimal_256_terminal() {
        let world = cp4_test_world(true);
        let serving = cp4_test_serving(&world, 0);

        // 1. Run 2 32k (31,669 tok): 4 launches -> 3 launches, 2,997-tok TP4
        //    terminal replaced by partial cp4_prefill16384(15,156) + narrow-prefill256(129).
        assert_eq!(
            collect_full_plan(&serving, 31_669, 4096, true),
            vec![
                ("cp4_prefill16384".to_string(), 0, 16_384, false),
                ("cp4_prefill16384".to_string(), 16_384, 31_540, false),
                ("narrow-prefill256".to_string(), 31_540, 31_669, true),
            ]
        );
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(31_669, 0, true, true),
            Some(("cp4_prefill16384".to_string(), 0, 16_384))
        );

        // 2. Run 2 64k (63,295 tok): 6 launches -> 5 launches, 1,855-tok TP4
        //    terminal replaced by partial cp4_prefill16384(14,014) + narrow-prefill256(129).
        assert_eq!(
            collect_full_plan(&serving, 63_295, 4096, true),
            vec![
                ("cp4_prefill16384".to_string(), 0, 16_384, false),
                ("cp4_prefill16384".to_string(), 16_384, 32_768, false),
                ("cp4_prefill16384".to_string(), 32_768, 49_152, false),
                ("cp4_prefill16384".to_string(), 49_152, 63_166, false),
                ("narrow-prefill256".to_string(), 63_166, 63_295, true),
            ]
        );

        // 3. Run 2 128k (126,495 tok): Chain 1 = 7 x cp4_prefill16384 + cp4_prefill8192
        //    + next_after_chain = partial cp4_prefill4096(122,880..126,366);
        //    then Chain 2 finishes with narrow-prefill256(126,366..126,495) (129 tok vs 3,615!).
        let plan_128k = collect_full_plan(&serving, 126_495, 4096, true);
        assert_eq!(plan_128k.len(), 9); // 1 leading + 7 tail + 1 next_after_chain
        for (i, item) in plan_128k.iter().enumerate().take(7) {
            assert_eq!(
                *item,
                (
                    "cp4_prefill16384".to_string(),
                    i * 16_384,
                    (i + 1) * 16_384,
                    false
                )
            );
        }
        assert_eq!(
            plan_128k[7],
            ("cp4_prefill8192".to_string(), 114_688, 122_880, false)
        );
        assert_eq!(
            plan_128k[8],
            ("cp4_prefill4096".to_string(), 122_880, 126_366, false)
        );
        // Simulate Chain 2 starting at report 30 (`122,880..126,495`).
        let mut lane_128k_c2 = make_cp4_test_live(126_495, 4096, true, false);
        lane_128k_c2.mtp_prefill.as_mut().unwrap().next = 30;
        let gidx = serving.dp_ep_graph_index();
        let rep30 = &lane_128k_c2.mtp_prefill.as_ref().unwrap().reports[30];
        let (c2_rung, _, _) =
            serving.build_next_narrow_prefill_rung(&gidx, &lane_128k_c2, true, rep30);
        let c2_rung = c2_rung.expect("128k chain 2 partial CP4 rung");
        assert_eq!(c2_rung.graph, "cp4_prefill4096");
        assert_eq!(
            (c2_rung.prompt_start, c2_rung.prompt_end),
            (122_880, 126_366)
        );
        assert!(!c2_rung.sample);
        assert_eq!(c2_rung.chain_tail.len(), 1);
        assert_eq!(c2_rung.chain_tail[0].graph, "narrow-prefill256");
        assert_eq!(
            (
                c2_rung.chain_tail[0].prompt_start,
                c2_rung.chain_tail[0].prompt_end
            ),
            (126_366, 126_495)
        );
        assert!(c2_rung.chain_tail[0].sample);

        // 4. Cold 4k / 8k / 16k prompts + exact mirror chunk-0 parity!
        for (len, exp_graph, exp_enc) in [
            (4_096usize, "cp4_prefill4096", 3_966usize),
            (8_192, "cp4_prefill8192", 8_062),
            (16_384, "cp4_prefill16384", 16_254),
            (2_177, "cp4_prefill4096", 2_048), // exact crossover above narrow-terminal_prefill2048
        ] {
            assert_eq!(
                collect_full_plan(&serving, len, 4096, true),
                vec![
                    (exp_graph.to_string(), 0, exp_enc, false),
                    ("narrow-prefill256".to_string(), exp_enc, len, true),
                ],
                "len={len}"
            );
            assert_eq!(
                serving.predict_mirror_first_narrow_rung(len, 0, true, true),
                Some((exp_graph.to_string(), 0, exp_enc)),
                "mirror chunk-0 parity len={len}"
            );
        }

        // 5. Small prompts <= 2,048 stay untouched on single narrow terminal.
        assert_eq!(
            collect_full_plan(&serving, 2_048, 4096, true),
            vec![("narrow-terminal_prefill2048".to_string(), 0, 2_048, true)]
        );
        assert_eq!(
            serving.predict_mirror_first_narrow_rung(2_048, 0, true, true),
            Some(("narrow-terminal_prefill2048".to_string(), 0, 2_048))
        );
    }

    #[test]
    fn materialize_terminal_split_preserves_boundary_trailing_snapshot_and_widen_safety() {
        let world = cp4_test_world(true);
        let mut serving = cp4_test_serving(&world, 0);
        let mut lane = make_cp4_test_live(31_669, 4096, true, false);
        // Attach a boundary on the closing sampling report + a trailing snapshot1 report.
        {
            let st = lane.mtp_prefill.as_mut().unwrap();
            let last_idx = st.last_prefill;
            st.reports[last_idx].boundary = Some(31_616);
            st.frame.writes.push(ember_core::frame::FrameWrite {
                launch: last_idx,
                buffer: "dummy_term".to_string(),
                offset: 0,
                alloc: None,
                data: Some(vec![1, 2, 3, 4]),
                len: 4,
                addr: 0,
                synchronous: false,
                stream: None,
            });
            let snap_idx = st.reports.len();
            st.reports.push(crate::contract_stage::Report {
                graph: "snapshot1".to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: st.reports[last_idx].sequence + 1,
                boundary: None,
            });
            st.frame.writes.push(ember_core::frame::FrameWrite {
                launch: snap_idx,
                buffer: "dummy_snap".to_string(),
                offset: 0,
                alloc: None,
                data: Some(vec![9, 9, 9, 9]),
                len: 4,
                addr: 0,
                synchronous: false,
                stream: None,
            });
            st.frame.launches = st.reports.len();
            st.engram_rows.push(0);
        }
        let orig_len = lane.mtp_prefill.as_ref().unwrap().reports.len();
        let orig_last_prefill = lane.mtp_prefill.as_ref().unwrap().last_prefill;

        // Simulate executing ONLY the partial-CP4 rung (as if chain stopped before
        // closing terminal or widened Narrow -> Wide right after partial CP4!).
        let steps = vec![
            NarrowPrefillChainRung {
                graph: "cp4_prefill16384".to_string(),
                prompt_start: 0,
                prompt_end: 16_384,
                sample: false,
                is_mtp: true,
            },
            NarrowPrefillChainRung {
                graph: "cp4_prefill16384".to_string(),
                prompt_start: 16_384,
                prompt_end: 31_540,
                sample: false,
                is_mtp: true,
            },
        ];
        serving
            .materialize_owner_narrow_cp4_terminal_split(&mut lane, true, &steps)
            .expect("atomic terminal split must succeed");

        let st = lane.mtp_prefill.as_ref().unwrap();
        assert_eq!(st.reports.len(), orig_len + 1);
        assert_eq!(st.last_prefill, orig_last_prefill + 1);
        assert_eq!(st.reports[orig_last_prefill].prompt_start, 28_672);
        assert_eq!(st.reports[orig_last_prefill].prompt_end, 31_540);
        assert!(!st.reports[orig_last_prefill].sample);
        assert_eq!(st.reports[orig_last_prefill].boundary, None);
        // Closing terminal report preserves boundary and is valid for Wide fallback.
        let rem = &st.reports[st.last_prefill];
        assert_eq!((rem.prompt_start, rem.prompt_end), (31_540, 31_669));
        assert!(rem.sample);
        assert_eq!(rem.boundary, Some(31_616));
        // Trailing snapshot1 shifted up by +1 in both `reports` and `frame.writes`.
        let snap_idx = st.last_prefill + 1;
        assert_eq!(st.reports[snap_idx].graph, "snapshot1");
        assert!(st.reports[snap_idx].sequence > rem.sequence);
        assert!(st
            .frame
            .writes
            .iter()
            .any(|w| w.launch == snap_idx && w.buffer == "dummy_snap"));
        assert!(!st.frame.writes.iter().any(|w| w.buffer == "dummy_term"));
    }

    #[test]
    fn partial_live_cp4_tail_composes_with_zigzag_engram_shard_plan_with_zero_dead_uploads() {
        let contract = ember_core::CpPrefillContract {
            group_sizes_mask: ember_core::CP_GROUP_BIT_4,
            max_tokens: 16_384,
            zigzag: true,
        };
        for &(graph, cap, live) in &[
            ("cp4_prefill16384", 16_384usize, 15_156usize),
            ("cp4_prefill16384", 16_384, 14_014),
            ("cp4_prefill4096", 4_096, 3_486),
            ("cp4_prefill4096", 4_096, 3_966),
        ] {
            let mut covered = vec![0u8; cap];
            let mut total_uploaded = 0usize;
            for rank in 0..4 {
                let ctx = crate::engram_delivery::CpEngramContext {
                    rank,
                    world_size: 4,
                    contract,
                };
                let plan = crate::engram_delivery::CpShardPlan::resolve(ctx, graph, cap, live)
                    .expect("partial-live CP4 tail must resolve a valid Zig-Zag Engram shard plan");
                assert_eq!(plan.capacity, cap);
                assert_eq!(plan.live_tokens, live);
                total_uploaded += plan.total_tokens();
                for span in plan.spans() {
                    assert!(
                        span.token_start + span.token_len <= live,
                        "rank {rank} {graph}({live}) must upload zero dead tail tokens"
                    );
                    for slot in covered
                        .iter_mut()
                        .skip(span.token_start)
                        .take(span.token_len)
                    {
                        *slot += 1;
                    }
                }
            }
            assert_eq!(
                total_uploaded, live,
                "{graph}({live}) fleet Engram upload must equal live tokens exactly"
            );
            assert!(
                covered[..live].iter().all(|&c| c == 1),
                "{graph}({live}) must cover every live token disjointly once across 4 ranks"
            );
            assert!(
                covered[live..].iter().all(|&c| c == 0),
                "{graph}({live}) must skip every padded tail token across all 4 ranks"
            );
        }
    }

    #[test]
    fn exact_fit_cp4_coalesce_stops_before_interior_pending_input_report() {
        let world = cp4_test_world(true);
        let serving = cp4_test_serving(&world, 0);
        let graph_index = serving.dp_ep_graph_index();
        let mk_rep =
            |start: usize, end: usize, pending_input: bool| crate::contract_stage::Report {
                graph: "prefill4096".to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: false,
                pending_input,
                prompt_start: start,
                prompt_end: end,
                frame: 0,
                sequence: 1,
                boundary: None,
            };
        let reports = vec![
            mk_rep(0, 4_096, false),
            mk_rep(4_096, 8_192, true),
            mk_rep(8_192, 12_288, false),
            mk_rep(12_288, 16_384, false),
        ];
        let span = plan_narrow_cp4_coalesce_span(
            &world.parallelism(),
            &graph_index,
            &reports,
            0,
            16_384,
            true,
            false,
            false,
            None,
        )
        .expect("exact-fit CP4 span before the pending-input report");
        assert_eq!(span.graph, "cp4_prefill4096");
        assert_eq!(
            (span.prompt_start, span.prompt_end, span.consumed_reports),
            (0, 4_096, 1),
            "coalescing must stop before a report consuming a pending token"
        );
    }

    #[test]
    fn active_decoder_4096_cap_bounds_partial_live_cp4_tail_coalescing() {
        let world = cp4_test_world(true);
        let serving = cp4_test_serving(&world, 0);
        let graph_index = serving.dp_ep_graph_index();
        // 15,285 tokens: when cold (`None`), collapses to `cp4_prefill16384(0..15156) + narrow-prefill256(15156..15285)`.
        // When active Narrow decoders exist (`Some(4096)`), must honor the 4096 cap across both
        // exact chunks and the closing partial-live tail:
        // `3 x cp4_prefill4096` + `cp4_prefill4096(12288..15156)` + `narrow-prefill256(15156..15285)`.
        let lane = make_cp4_test_live(15_285, 4_096, true, false);
        let rep0 = &lane.mtp_prefill.as_ref().unwrap().reports[0];

        let (cold_rung, _, _) = serving.build_next_narrow_prefill_rung_with_cp4_cap(
            &graph_index,
            &lane,
            true,
            rep0,
            None,
        );
        let cold = cold_rung.expect("cold partial tail");
        assert_eq!(cold.graph, "cp4_prefill16384");
        assert_eq!((cold.prompt_start, cold.prompt_end), (0, 15_156));
        assert_eq!(cold.chain_tail.len(), 1);
        assert_eq!(cold.chain_tail[0].graph, "narrow-prefill256");

        let cap = super::super::narrow_prefill_chain::NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS;
        let (capped_rung, _, _) = serving.build_next_narrow_prefill_rung_with_cp4_cap(
            &graph_index,
            &lane,
            true,
            rep0,
            Some(cap),
        );
        let capped = capped_rung.expect("capped CP4 rung");
        let mut plan = vec![(
            capped.graph.clone(),
            capped.prompt_start,
            capped.prompt_end,
            capped.sample,
        )];
        for step in &capped.chain_tail {
            plan.push((
                step.graph.clone(),
                step.prompt_start,
                step.prompt_end,
                step.sample,
            ));
        }
        assert_eq!(
            plan,
            vec![
                ("cp4_prefill4096".to_owned(), 0, 4_096, false),
                ("cp4_prefill4096".to_owned(), 4_096, 8_192, false),
                ("cp4_prefill4096".to_owned(), 8_192, 12_288, false),
                ("cp4_prefill4096".to_owned(), 12_288, 15_156, false),
                ("narrow-prefill256".to_owned(), 15_156, 15_285, true),
            ]
        );
    }

    #[test]
    fn presnapshot_terminal_prefill_is_preserved_across_narrow_single_chain_packed_and_cp4() {
        let world = cp4_test_world(true);
        let mut serving = cp4_test_serving(&world, 0);
        // Also declare packed terminal + encoder twin so Wide packed prefill can be checked
        // against the exact same YOCO terminal-split catalog.
        let mk_graph = |name: &str, kind: u64| ember_core::GraphContract {
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        };
        serving.contracts.model.graphs.push(mk_graph(
            "prefill2048",
            crate::contract_stage::kind::PREFILL,
        ));
        serving.contracts.model.graphs.push(mk_graph(
            "packed-terminal-prefill-b4-w2048-p4096",
            crate::contract_stage::kind::TERMINAL_PREFILL,
        ));
        serving.contracts.model.graphs.push(mk_graph(
            "packed-prefill-b4-w2048-p4096",
            crate::contract_stage::kind::PREFILL,
        ));
        serving.prefill_batches = vec![crate::prefill_batch::BatchGraph {
            name: "packed-terminal-prefill-b4-w2048-p4096".to_string(),
            batch: 4,
            tokens: 4_096,
            max_query_tokens: 2_048,
            encoder_twin: Some("packed-prefill-b4-w2048-p4096".to_string()),
            speculation_enabled: Some(true),
        }];
        serving.prefill_batch = crate::prefill_batch::PrefillBatch::Auto;

        let mk_rep = |graph: &str,
                      start: usize,
                      end: usize,
                      sample: bool,
                      seq: i64,
                      boundary: Option<usize>| crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence: seq,
            boundary,
        };

        // Dual-checkpoint ladder with interior snapshot at 12,288:
        // [0..4096) prefill4096 -> [4096..8192) prefill4096 ->
        // [8192..12288) terminal_prefill4096 (sample=false, pre-snapshot!) ->
        // snapshot1 @ 12288 -> [12288..16384) terminal_prefill4096 (sample=true).
        let mut lane = make_cp4_test_live(16_384, 4_096, true, false);
        {
            let st = lane.mtp_prefill.as_mut().unwrap();
            st.reports = vec![
                mk_rep("prefill4096", 0, 4_096, false, 1, None),
                mk_rep("prefill4096", 4_096, 8_192, false, 2, None),
                mk_rep("terminal_prefill4096", 8_192, 12_288, false, 3, None),
                mk_rep("snapshot1", 0, 0, false, 4, Some(12_288)),
                mk_rep("terminal_prefill4096", 12_288, 16_384, true, 5, None),
            ];
            st.engram_rows = vec![0; st.reports.len()];
            st.last_prefill = 4;
            st.next = 0;
        }
        let graph_index = serving.dp_ep_graph_index();
        assert!(graph_index.requires_complete_non_sampling_prefill("terminal_prefill4096", false));
        assert!(!graph_index.requires_complete_non_sampling_prefill("terminal_prefill4096", true));
        assert!(!graph_index.requires_complete_non_sampling_prefill("prefill4096", false));

        // 1. From rung 0: CP4 coalesces ONLY the two encoder-only rungs [0..8192) into
        //    `cp4_prefill8192` (never swallowing pre-snapshot `terminal_prefill4096` into
        //    `cp4_prefill16384`), and chains `narrow-terminal_prefill4096` (sample=false)
        //    before stopping at `snapshot1`.
        let rep0 = &lane.mtp_prefill.as_ref().unwrap().reports[0];
        let (rung0, _, _) = serving.build_next_narrow_prefill_rung(&graph_index, &lane, true, rep0);
        let rung0 = rung0.expect("rung 0 CP4 offer");
        assert_eq!(rung0.graph, "cp4_prefill8192");
        assert_eq!((rung0.prompt_start, rung0.prompt_end), (0, 8_192));
        assert_eq!(rung0.chain_tail.len(), 1);
        assert_eq!(rung0.chain_tail[0].graph, "narrow-terminal_prefill4096");
        assert_eq!(
            (
                rung0.chain_tail[0].prompt_start,
                rung0.chain_tail[0].prompt_end
            ),
            (8_192, 12_288)
        );
        assert!(
            !rung0.chain_tail[0].sample,
            "pre-snapshot terminal rung must not sample"
        );

        // 2. Starting directly at rung 2 (pre-snapshot `terminal_prefill4096`):
        //    must select `narrow-terminal_prefill4096` (`complete == true`, `sample == false`,
        //    `packable == false`) — never downgrading to `narrow-prefill4096` or encoder-only
        //    `narrow-packed-prefill*`.
        lane.mtp_prefill.as_mut().unwrap().next = 2;
        let rep2 = &lane.mtp_prefill.as_ref().unwrap().reports[2];
        let (rung2, _, _) = serving.build_next_narrow_prefill_rung(&graph_index, &lane, true, rep2);
        let rung2 = rung2.expect("pre-snapshot terminal rung");
        assert_eq!(rung2.graph, "narrow-terminal_prefill4096");
        assert!(rung2.complete);
        assert!(!rung2.sample);
        assert!(
            !rung2.packable,
            "pre-snapshot terminal rung must not pack onto encoder-only narrow-packed-prefill*"
        );
        assert!(rung2.chain_tail.is_empty());
        drop(graph_index);

        // 3. Wide packed-prefill: two lanes on pre-snapshot `terminal_prefill2048`
        //    (`sample == false`) must NOT pack onto encoder-only `packed-prefill-*`,
        //    while interior `prefill2048` (`sample == false`) and final `terminal_prefill2048`
        //    (`sample == true`) both pack normally.
        let mk_wide_lane = |slot: i64, graph: &str, start: usize, end: usize, sample: bool| {
            let mut l = make_cp4_test_live(4_096, 2_048, true, false);
            l.slot = slot;
            l.state_slot = slot + 1;
            let st = l.mtp_prefill.as_mut().unwrap();
            st.slot = slot;
            st.state_slot = slot + 1;
            st.reports = vec![mk_rep(graph, start, end, sample, 1, None)];
            st.engram_rows = vec![0];
            st.last_prefill = 0;
            st.next = 0;
            l
        };
        let refused = BTreeSet::new();

        let pre_snap_lanes = vec![
            mk_wide_lane(0, "terminal_prefill2048", 0, 2_048, false),
            mk_wide_lane(1, "terminal_prefill2048", 0, 2_048, false),
        ];
        assert!(!serving.lane_report_packable(
            &pre_snap_lanes[0],
            &pre_snap_lanes[0].mtp_prefill.as_ref().unwrap().reports[0],
        ));
        let pre_snap_offers = serving.dp_ep_packed_prefill_report(&pre_snap_lanes, &refused, true);
        assert!(
            pre_snap_offers.trigger.is_none() && pre_snap_offers.piggybacks.is_empty(),
            "pre-snapshot terminal_prefill2048 (sample=false) must never enter encoder-only packed offers"
        );

        let enc_lanes = vec![
            mk_wide_lane(0, "prefill2048", 0, 2_048, false),
            mk_wide_lane(1, "prefill2048", 0, 2_048, false),
        ];
        assert!(serving.lane_report_packable(
            &enc_lanes[0],
            &enc_lanes[0].mtp_prefill.as_ref().unwrap().reports[0],
        ));
        let enc_offers = serving.dp_ep_packed_prefill_report(&enc_lanes, &refused, true);
        assert_eq!(
            enc_offers.trigger.as_ref().map(|c| c.shape.graph.as_str()),
            Some("packed-prefill-b4-w2048-p4096")
        );

        let final_lanes = vec![
            mk_wide_lane(0, "terminal_prefill2048", 2_048, 4_096, true),
            mk_wide_lane(1, "terminal_prefill2048", 2_048, 4_096, true),
        ];
        assert!(serving.lane_report_packable(
            &final_lanes[0],
            &final_lanes[0].mtp_prefill.as_ref().unwrap().reports[0],
        ));
        let final_offers = serving.dp_ep_packed_prefill_report(&final_lanes, &refused, true);
        assert_eq!(
            final_offers
                .trigger
                .as_ref()
                .map(|c| c.shape.graph.as_str()),
            Some("packed-terminal-prefill-b4-w2048-p4096")
        );
    }
}
