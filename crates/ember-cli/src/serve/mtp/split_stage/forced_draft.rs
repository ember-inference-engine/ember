//! Live Wide split-speculative wiring for zero-cost `llguidance` grammar-forced
//! drafting (`#2755` -> `#2760` High-C waterfill -> `sa_extension_drafts`).
//!
//! Keeps `split_stage.rs` compact and zero-allocation on every non-structured
//! wave (`Vec::new()` stays empty whenever no submitted lane carries an active
//! structured `MaskLane`).

use super::*;
use crate::mtp_serve::sa_tail::{SaMidpointPreview, SaTailRuntime};
use crate::mtp_serve::{RoundPlan, ServingLane};
use crate::serve::mtp::packed_mask::{ForcedDraftExtension, MaskLane};

/// True if any submitted lane in this wave carries an active structured
/// `MaskLane` eligible for zero-cost `llguidance` grammar-forced drafting.
#[inline]
pub(super) fn has_forced_draft_candidate(submitted: &[usize], group: &[Live]) -> bool {
    submitted.iter().any(|&idx| {
        group
            .get(idx)
            .and_then(Live::packed_mask)
            .is_some_and(MaskLane::may_allow_forced_draft)
    })
}

/// Populate per-compact-submission-row forced-draft extension budgets
/// (`0..=sa_ext_d`) into `out_max_ext[..proposal_plan.submitted.len()]`,
/// bounded by `prop_width`, `verify_width`, and each lane's hard
/// `legal_phase2_ceiling` (remaining `max_tokens`, context window, leased KV
/// pages, and `width_one` pin).
///
/// Writes every entry in `out_max_ext` directly in one pass so callers can pass
/// an unzeroed stack slice without an extra memset. Returns `true` iff at least
/// one submitted structured lane has `max_ext > 0`.
#[allow(clippy::too_many_arguments)]
fn fill_forced_max_ext_by_row(
    proposal_plan: &RoundPlan,
    lanes: &[ServingLane],
    group: &[Live],
    prop_width: usize,
    verify_width: usize,
    sa_ext_d: usize,
    page_tokens: usize,
    max_width: usize,
    out_max_ext: &mut [usize],
) -> bool {
    let pt = page_tokens.max(1);
    let cap_width = max_width.max(1);
    let mut any = false;
    for (dst, &lane_idx) in out_max_ext.iter_mut().zip(proposal_plan.submitted.iter()) {
        let mut max_ext = 0usize;
        let base_lim = proposal_plan
            .lengths
            .get(lane_idx)
            .copied()
            .flatten()
            .unwrap_or(1)
            .min(cap_width);
        if base_lim == prop_width {
            if let (Some(live), Some(lane)) = (group.get(lane_idx), lanes.get(lane_idx)) {
                if live
                    .packed_mask()
                    .is_some_and(MaskLane::may_allow_forced_draft)
                {
                    let legal = SaTailRuntime::legal_phase2_ceiling(
                        lane,
                        live.pages.len(),
                        pt,
                        verify_width,
                    );
                    max_ext = legal.saturating_sub(prop_width).min(sa_ext_d);
                    if max_ext > 0 {
                        any = true;
                    }
                }
            }
        }
        *dst = max_ext;
    }
    any
}

/// Compute per-compact-submission-row forced-draft extension budgets using a
/// stack `[usize; INLINE_SPLIT_LANES]` buffer for waves up to
/// [`INLINE_SPLIT_LANES`] (zero heap allocation), invoking `f(Some(slice))`
/// when at least one submitted structured lane has `max_ext > 0` and
/// `f(None)` otherwise (skipping buffer initialization completely on
/// non-structured waves).
#[allow(clippy::too_many_arguments)]
pub(super) fn with_forced_max_ext_by_row<R>(
    proposal_plan: &RoundPlan,
    lanes: &[ServingLane],
    group: &mut [Live],
    prop_width: usize,
    verify_width: usize,
    sa_ext_d: usize,
    page_tokens: usize,
    max_width: usize,
    f: impl FnOnce(&mut [Live], Option<&[usize]>) -> R,
) -> R {
    let submitted_len = proposal_plan.submitted.len();
    if sa_ext_d == 0
        || verify_width <= prop_width
        || max_width < prop_width
        || submitted_len == 0
        || !has_forced_draft_candidate(&proposal_plan.submitted, group)
    {
        return f(group, None);
    }
    if submitted_len <= INLINE_SPLIT_LANES {
        let mut stack_buf = [0usize; INLINE_SPLIT_LANES];
        let slice = &mut stack_buf[..submitted_len];
        if fill_forced_max_ext_by_row(
            proposal_plan,
            lanes,
            group,
            prop_width,
            verify_width,
            sa_ext_d,
            page_tokens,
            max_width,
            slice,
        ) {
            f(group, Some(slice))
        } else {
            f(group, None)
        }
    } else {
        let mut heap_buf = vec![0usize; submitted_len];
        if fill_forced_max_ext_by_row(
            proposal_plan,
            lanes,
            group,
            prop_width,
            verify_width,
            sa_ext_d,
            page_tokens,
            max_width,
            &mut heap_buf,
        ) {
            f(group, Some(&heap_buf))
        } else {
            f(group, None)
        }
    }
}

/// Inject extracted per-row `ForcedDraftExtension` tokens into `preview`
/// bounded by each row's hard `legal_phase2_ceiling` (passed via
/// `legal_ceilings`) without heap allocation for waves up to
/// [`INLINE_SPLIT_LANES`].
pub(super) fn inject_forced_drafts_into_preview(
    preview: &mut SaMidpointPreview,
    forced_by_row: &[ForcedDraftExtension],
    submitted: &[usize],
    lanes: &[ServingLane],
    group: &[Live],
    page_tokens: usize,
    verify_width: usize,
) -> usize {
    if forced_by_row.is_empty() || !forced_by_row.iter().any(|ext| !ext.is_empty()) {
        return 0;
    }
    let row_count = forced_by_row.len().min(submitted.len());
    let pt = page_tokens.max(1);
    if row_count <= INLINE_SPLIT_LANES {
        let mut stack_refs: [&[u32]; INLINE_SPLIT_LANES] = [&[]; INLINE_SPLIT_LANES];
        let mut stack_ceilings = [1usize; INLINE_SPLIT_LANES];
        for row in 0..row_count {
            stack_refs[row] = forced_by_row[row].tokens.as_slice();
            let idx = submitted[row];
            if let (Some(lane), Some(live)) = (lanes.get(idx), group.get(idx)) {
                stack_ceilings[row] =
                    SaTailRuntime::legal_phase2_ceiling(lane, live.pages.len(), pt, verify_width);
            }
        }
        preview.inject_grammar_forced_extensions(
            &stack_refs[..row_count],
            &stack_ceilings[..row_count],
        )
    } else {
        let mut heap_refs = Vec::with_capacity(row_count);
        let mut heap_ceilings = Vec::with_capacity(row_count);
        for row in 0..row_count {
            heap_refs.push(forced_by_row[row].tokens.as_slice());
            let idx = submitted[row];
            let ceil = match (lanes.get(idx), group.get(idx)) {
                (Some(lane), Some(live)) => {
                    SaTailRuntime::legal_phase2_ceiling(lane, live.pages.len(), pt, verify_width)
                }
                _ => 1,
            };
            heap_ceilings.push(ceil);
        }
        preview.inject_grammar_forced_extensions(&heap_refs, &heap_ceilings)
    }
}

impl Serving {
    /// Resolve active Prompt+Self SA / grammar-forced tail extension context
    /// for this split wave: returns `Some((buffers, verify_width, sa_ext_d))`
    /// iff the target verify family declares `sa_extension_depth_for(proposal)
    /// > 0`, the session maps all four SA buffers, the wave's maximum verify
    /// rung has packed-budget headroom, and at least one submitted lane can
    /// legally extend via Prompt+Self SA or `llguidance` grammar-forced drafts.
    pub(super) fn sa_tail_context(
        &self,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        fallback: &NamedSpecGraph,
        proposal_plan: &RoundPlan,
        lanes: &[ServingLane],
        group: &[Live],
    ) -> Option<(
        crate::session::sa_extension::SaExtensionBuffers,
        usize,
        usize,
    )> {
        self.sa_tail_context_with_buffers(
            self.s.staging.sa_extension,
            proposal,
            confidence_verifiers,
            fallback,
            proposal_plan,
            lanes,
            group,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve::mtp) fn sa_tail_context_with_buffers(
        &self,
        buffers: Option<crate::session::sa_extension::SaExtensionBuffers>,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        fallback: &NamedSpecGraph,
        proposal_plan: &RoundPlan,
        lanes: &[ServingLane],
        group: &[Live],
    ) -> Option<(
        crate::session::sa_extension::SaExtensionBuffers,
        usize,
        usize,
    )> {
        let rep = confidence_verifiers
            .and_then(|v| v.last())
            .unwrap_or(fallback);
        let sa_ext_d = rep.sa_extension_depth_for(proposal);
        if sa_ext_d == 0 {
            return None;
        }
        let buffers = buffers?;
        if !self
            .mtp_split_depth
            .sa_tail
            .is_active_for(sa_ext_d, Some(buffers))
        {
            return None;
        }
        let prop_width = proposal.graph.width;
        let verify_width = rep.graph.width;
        let page_tokens = self.page_tokens.max(1);
        let mut proposal_base_tokens = 0usize;
        let mut any_eligible = false;
        let mut any_forced_eligible = false;
        for &lane_idx in &proposal_plan.submitted {
            let base_lim = proposal_plan
                .lengths
                .get(lane_idx)
                .copied()
                .flatten()
                .unwrap_or(1)
                .max(1);
            proposal_base_tokens = proposal_base_tokens.saturating_add(base_lim);
            if (!any_eligible || !any_forced_eligible) && base_lim == prop_width {
                let live = &group[lane_idx];
                let allows_sa = lane_mask_may_allow_sa(live, lanes[lane_idx].lane.text.len());
                let allows_forced = live
                    .packed_mask()
                    .is_some_and(MaskLane::may_allow_forced_draft);
                if allows_sa || allows_forced {
                    let legal = SaTailRuntime::legal_phase2_ceiling(
                        &lanes[lane_idx],
                        live.pages.len(),
                        page_tokens,
                        verify_width,
                    );
                    if legal > prop_width {
                        any_eligible = true;
                        if allows_forced {
                            any_forced_eligible = true;
                        }
                    }
                }
            }
        }
        let has_headroom = if (self.mtp_confidence || any_forced_eligible) && !self.deterministic {
            proposal_plan.submitted.len().saturating_add(prop_width) <= rep.graph.packed
                || proposal_base_tokens < rep.graph.packed
        } else {
            proposal_base_tokens < rep.graph.packed
        };
        if !any_eligible || !has_headroom {
            return None;
        }
        Some((buffers, verify_width, sa_ext_d))
    }

    /// Pre-seed / catch up each SA-eligible Wide lane's
    /// `PromptSelfSuffixAutomaton` inside Phase-1 `packed-proposal`'s GPU
    /// compute shadow so midpoint `build_midpoint_preview` hits O(1)
    /// already-synced automatons instead of stalling all 4 GPUs on
    /// `seed_prompt` after `stream_sync`. Pure CPU and infallible.
    pub(in crate::serve::mtp) fn pre_sync_wide_sa_lanes(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[ServingLane],
        group: &[Live],
        prop_width: usize,
        max_batch: usize,
        verify_width: usize,
    ) {
        let submitted_len = proposal_plan.submitted.len();
        if submitted_len == 0 || submitted_len > max_batch {
            return;
        }
        let page_tokens = self.page_tokens;
        for &lane_idx in &proposal_plan.submitted {
            let base_ceiling = proposal_plan
                .lengths
                .get(lane_idx)
                .copied()
                .flatten()
                .unwrap_or(1)
                .max(1);
            if base_ceiling != prop_width {
                continue;
            }
            let live = &group[lane_idx];
            let lane = &lanes[lane_idx];
            if !lane_mask_sa_policy(live, lane.lane.text.len()).allows_sa() {
                continue;
            }
            let legal_ceil = SaTailRuntime::legal_phase2_ceiling(
                lane,
                live.pages.len(),
                page_tokens,
                verify_width,
            )
            .min(verify_width);
            if legal_ceil <= prop_width {
                continue;
            }
            let fleet_scope = self.lane_sa_fleet_scope(live);
            self.mtp_split_depth.sa_tail.sync_lane_scoped(
                usize::try_from(live.slot).unwrap_or(0),
                u64::try_from(lane.lane.generation).unwrap_or(0),
                live.ids.as_ref(),
                live.out.as_slice(),
                fleet_scope,
            );
        }
        self.sync_sa_tail_memory_metrics();
    }

    /// Publish all split packed-mask rows and, when `sa_ctx` provides positive
    /// `sa_ext_d` headroom for active structured lanes, extract deterministic
    /// grammar-forced speculative draft extensions into `out_forced`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn publish_split_masks_with_forced_ext(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[ServingLane],
        group: &mut [Live],
        max_width: usize,
        prop_width: usize,
        sa_ctx: Option<(
            crate::session::sa_extension::SaExtensionBuffers,
            usize,
            usize,
        )>,
        out_forced: &mut Vec<ForcedDraftExtension>,
    ) -> Result<()> {
        out_forced.clear();
        let Some((_sa_buffers, sa_verify_width, sa_ext_d)) = sa_ctx else {
            return self.publish_split_masks(proposal_plan, lanes, group, max_width);
        };
        let page_tokens = self.page_tokens;
        with_forced_max_ext_by_row(
            proposal_plan,
            lanes,
            group,
            prop_width,
            sa_verify_width,
            sa_ext_d,
            page_tokens,
            max_width,
            |group, max_ext_opt| {
                let Some(max_ext_by_row) = max_ext_opt else {
                    return self.publish_split_masks(proposal_plan, lanes, group, max_width);
                };
                let Some(masks) = &mut self.packed_masks else {
                    return Ok(());
                };
                out_forced
                    .resize_with(proposal_plan.submitted.len(), ForcedDraftExtension::default);
                let res = Self::with_split_mask_rows(
                    &proposal_plan.submitted,
                    &proposal_plan.lengths,
                    lanes,
                    group,
                    max_width,
                    |rows| {
                        let _ = masks.publish_batch_with_forced_extensions(
                            &self.s,
                            self.stream,
                            rows,
                            max_ext_by_row,
                            out_forced,
                        )?;
                        Ok(())
                    },
                );
                if res.is_err() {
                    out_forced.clear();
                }
                res
            },
        )
    }

    /// Selected-row counterpart to [`Self::publish_split_masks_with_forced_ext`]
    /// for late draft-dependent rows after Phase-1 sync.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn publish_split_masks_selected_with_forced_ext(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[ServingLane],
        group: &mut [Live],
        max_width: usize,
        selected: &[bool],
        prop_width: usize,
        sa_ctx: Option<(
            crate::session::sa_extension::SaExtensionBuffers,
            usize,
            usize,
        )>,
        out_forced: &mut Vec<ForcedDraftExtension>,
    ) -> Result<bool> {
        out_forced.clear();
        let Some((_sa_buffers, sa_verify_width, sa_ext_d)) = sa_ctx else {
            return self.publish_split_masks_selected(
                proposal_plan,
                lanes,
                group,
                max_width,
                selected,
            );
        };
        let page_tokens = self.page_tokens;
        with_forced_max_ext_by_row(
            proposal_plan,
            lanes,
            group,
            prop_width,
            sa_verify_width,
            sa_ext_d,
            page_tokens,
            max_width,
            |group, max_ext_opt| {
                let Some(max_ext_by_row) = max_ext_opt else {
                    return self.publish_split_masks_selected(
                        proposal_plan,
                        lanes,
                        group,
                        max_width,
                        selected,
                    );
                };
                let Some(masks) = &mut self.packed_masks else {
                    return Ok(false);
                };
                out_forced
                    .resize_with(proposal_plan.submitted.len(), ForcedDraftExtension::default);
                let mut uploaded = false;
                let res = Self::with_split_mask_rows_selected(
                    &proposal_plan.submitted,
                    &proposal_plan.lengths,
                    lanes,
                    group,
                    max_width,
                    selected,
                    |rows| {
                        uploaded = masks.publish_batch_with_forced_extensions(
                            &self.s,
                            self.stream,
                            rows,
                            max_ext_by_row,
                            out_forced,
                        )?;
                        Ok(())
                    },
                );
                if res.is_err() {
                    out_forced.clear();
                }
                res.map(|()| uploaded)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_structured_lane(
        engine: &ember_core::grammar::GrammarEngine,
        tokenizer: &ember_core::Tokenizer,
    ) -> Box<MaskLane> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "k": { "type": "string" } },
            "required": ["k"],
            "additionalProperties": false
        });
        let req = engine.request(schema).expect("grammar req");
        MaskLane::new_structured(req, false, tokenizer, &[1], &[]).expect("structured mask lane")
    }

    #[test]
    fn with_forced_max_ext_by_row_matches_across_inline_and_heap_overflow() {
        let zst_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
        let raw = zstd::stream::decode_all(std::fs::read(&zst_path).unwrap().as_slice()).unwrap();
        let tok = ember_core::Tokenizer::from_json(&raw).unwrap();
        let words = tok.id_bound().div_ceil(32);
        let engine = ember_core::grammar::GrammarEngine::from_tokenizer(&tok, &[1], words)
            .expect("grammar engine");

        for count in [6usize, INLINE_SPLIT_LANES + 3] {
            let mut group = Vec::with_capacity(count);
            let mut lanes = Vec::with_capacity(count);
            let mut lengths = Vec::with_capacity(count);
            let submitted: Vec<usize> = (0..count).collect();
            for i in 0..count {
                // Give row 0..count varying remaining budgets to exercise capping & 0-headroom skip.
                // Note `mtp_advanced_live` starts with 1 generated token already consumed/pending,
                // so `remaining = budget - generated`.
                let budget = if i % 6 == 0 { 65 } else { 9 };
                let (mut live, _, _) = crate::serve::tests::mtp_advanced_live(16, 7, budget, &[]);
                live.slot = i as i64;
                live.pages = vec![0; 4];
                if i % 3 == 0 {
                    live.packed_mask = Some(make_structured_lane(&engine, &tok));
                }
                let lane = live.mtp.clone().expect("mtp sidecar");
                lanes.push(lane);
                group.push(live);
                lengths.push(Some(if i == 1 { 4 } else { 6 }));
            }
            let plan = RoundPlan {
                named: NamedSpecGraph {
                    name: "packed-proposal64x6-drafts5".to_string(),
                    graph: ember_core::mtp::SpecGraph {
                        batch: count,
                        width: 6,
                        drafts: 5,
                        packed: count * 6,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 6,
                    draft_cursor_lag: None,
                },
                lengths,
                submitted,
                total_rows: count * 6,
                width_reason: None,
                probe: false,
                ledger_decision: None,
            };

            let got = with_forced_max_ext_by_row(
                &plan,
                &lanes,
                &mut group,
                6,
                16,
                10,
                128,
                16,
                |_, opt| opt.map(|s| s.to_vec()),
            )
            .expect("structured lanes with headroom produce Some");
            assert_eq!(got.len(), count);
            for (i, &ext) in got.iter().enumerate() {
                let expected = if i % 3 == 0 {
                    if i % 6 == 0 {
                        10
                    } else {
                        2
                    }
                } else {
                    0
                };
                assert_eq!(ext, expected, "row {i} (count={count})");
            }

            // When sa_ext_d == 0, fast-path returns None without touching rows.
            let none = with_forced_max_ext_by_row(
                &plan,
                &lanes,
                &mut group,
                6,
                16,
                0,
                128,
                16,
                |_, opt| opt.is_some(),
            );
            assert!(!none);
        }
    }
}
