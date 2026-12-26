//! Live runtime bridge connecting [`SaMidpointPreview`] to the High-C
//! heterogeneous SA-16 + grammar-forced + interactive QoS waterfill planner
//! (`waterfill::high_c_burst::plan_high_c_hetero_waterfill_into`).
//!
//! Zero `unsafe` blocks, zero steady-state heap allocations (reuses
//! `SaTailRuntime`'s scratch buffers and stack lane arrays up to
//! `INLINE_HYBRID_LANES`).

use ember_core::SUFFIX_AGREE_SINGLE;

use crate::dp_ep_spec_policy::hybrid::{INLINE_HYBRID_LANES, SA_HAZARD_MAX, SA_HAZARD_MIN};
use crate::mtp_serve::sa_tail::waterfill::high_c_burst::{
    plan_high_c_hetero_waterfill_into, HighCBurstConfig, HighCBurstLane, HighCBurstPlan,
    HighCBurstScratch, DEFAULT_FORCED_TOKEN_SURVIVAL,
};
use crate::mtp_serve::sa_tail::SaMidpointPreview;
use crate::mtp_serve::split_depth::SplitDepthController;

impl SaMidpointPreview {
    /// Tag submitted rows with interactive QoS priority (`RequestPriority::Interactive`)
    /// so saturated Wide Phase-2 waterfill preserves interactive burst depth.
    pub(crate) fn set_interactive_rows(&mut self, flags: impl IntoIterator<Item = bool>) {
        self.is_interactive.clear();
        self.any_interactive = false;
        let row_count = self.slots.len();
        self.is_interactive.reserve(row_count);
        for flag in flags.into_iter().take(row_count) {
            if flag {
                self.any_interactive = true;
            }
            self.is_interactive.push(flag);
        }
        if self.is_interactive.len() < row_count {
            self.is_interactive.resize(row_count, false);
        }
    }

    /// Inject deterministic grammar-forced speculative draft extensions
    /// (from `PackedMasks` / `llguidance`) into this midpoint preview for rows
    /// that have no heuristic SA match and have legal Phase-2 headroom beyond
    /// `prop_width`.
    ///
    /// Populates `sa_tokens_flat` / `sa_token_spans`, `phase2_ceilings`,
    /// `grammar_forced_lens`, `preview_ceilings`, and `preview_conf_flat` (with
    /// near-certain [`DEFAULT_FORCED_TOKEN_SURVIVAL`] = `0.995` per forced token
    /// regardless of `have_confidence`, keeping `split_lane_override` slices
    /// aligned with `preview_ceilings`) so both midpoint verifier rung selection
    /// and High-C heterogeneous waterfill allocate burst width to deterministic
    /// JSON/tool syntax runs without altering the GPU `sa_extension_drafts` wire
    /// contract.
    pub(crate) fn inject_grammar_forced_extensions(
        &mut self,
        forced_by_row: &[&[u32]],
        legal_phase2_ceilings: &[usize],
    ) -> usize {
        let row_count = self.slots.len();
        let prop_depth = self.prop_depth;
        if row_count == 0 || prop_depth == 0 || self.effective_ext == 0 || self.sa_ext_depth == 0 {
            return 0;
        }
        if self.grammar_forced_lens.len() < row_count {
            self.grammar_forced_lens.resize(row_count, 0);
        }
        let prop_width = prop_depth + 1;
        let max_ext_cap = self.effective_ext.min(self.sa_ext_depth);
        let mut injected_total = 0usize;

        for (row, &tokens) in forced_by_row.iter().enumerate().take(row_count) {
            if tokens.is_empty() {
                continue;
            }
            let base_lim = self.base_ceilings.get(row).copied().unwrap_or(1).max(1);
            if base_lim != prop_width || self.dspark_drafts(row).len() < prop_depth {
                continue;
            }
            // Never overwrite a row that already holds heuristic SA candidates.
            if !self.sa_tokens(row).is_empty() {
                continue;
            }
            let legal_ceil = legal_phase2_ceilings
                .get(row)
                .copied()
                .unwrap_or_else(|| self.phase2_ceilings.get(row).copied().unwrap_or(base_lim));
            let room = legal_ceil
                .saturating_sub(prop_width)
                .min(max_ext_cap)
                .min(usize::from(u8::MAX));
            let take = tokens.len().min(room);
            if take == 0 {
                continue;
            }

            let tok_start = self.sa_tokens_flat.len();
            self.sa_tokens_flat.extend_from_slice(&tokens[..take]);
            if row < self.sa_token_spans.len() {
                self.sa_token_spans[row] = (tok_start, take);
            }
            if row < self.sa_eligible.len() {
                self.sa_eligible[row] = true;
            }
            if row < self.phase2_ceilings.len() {
                self.phase2_ceilings[row] = prop_width + take;
            }
            self.grammar_forced_lens[row] = take as u8;
            if row < self.preview_ceilings.len() {
                self.preview_ceilings[row] = prop_width + take;
            }
            if row < self.preview_conf_spans.len() {
                let (old_start, old_len) = self.preview_conf_spans[row];
                let dspark_len = old_len.min(prop_depth);
                let h_d = self.dspark_hazards.get(row).copied().unwrap_or(0.70) as f32;
                let new_start = self.preview_conf_flat.len();
                self.preview_conf_flat.reserve(prop_depth + take);
                for offset in 0..dspark_len {
                    let v = self.preview_conf_flat[old_start + offset];
                    self.preview_conf_flat.push(v);
                }
                for _ in dspark_len..prop_depth {
                    self.preview_conf_flat.push(h_d);
                }
                for _ in 0..take {
                    self.preview_conf_flat
                        .push(DEFAULT_FORCED_TOKEN_SURVIVAL as f32);
                }
                self.preview_conf_spans[row] = (new_start, prop_depth + take);
            }
            self.any_sa_candidate = true;
            self.any_grammar_forced = true;
            injected_total = injected_total.saturating_add(take);
        }
        injected_total
    }
}

/// Run [`plan_high_c_hetero_waterfill_into`] directly over `preview` and write
/// strictly-causal `(sa_lens_out, updated_limits_out)` summing to `<= packed_cap`.
///
/// Returns `true` when the heterogeneous waterfill succeeded and populated both
/// output slices (guaranteed when `packed_cap >= row_count` and `row_count > 0`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_wide_high_c_burst_into(
    preview: &SaMidpointPreview,
    max_extras: &[u8],
    prop_depth: usize,
    verify_width: usize,
    packed_cap: usize,
    calibration: Option<&SplitDepthController>,
    high_c_scratch: &mut HighCBurstScratch,
    high_c_plan: &mut HighCBurstPlan,
    sa_lens_out: &mut [i32],
    updated_limits_out: &mut [i32],
) -> bool {
    let row_count = preview.slots.len();
    if row_count == 0 || prop_depth == 0 || packed_cap < row_count {
        return false;
    }
    let prop_width = prop_depth + 1;
    let config = HighCBurstConfig {
        max_burst_width: verify_width.clamp(2, 64),
        // Never proactively drop valid DSpark drafts into idle packed_cap slots;
        // `select_nth_unstable_by(extra_budget)` naturally compacts low-survival
        // background drafts only when slots are actually contested.
        compact_survival_floor: 0.0,
        ..HighCBurstConfig::default()
    };

    let build_lane = |row: usize| -> HighCBurstLane<'_> {
        let base_ceiling = preview.base_ceilings[row].max(1);
        let legal_phase2_ceiling = preview
            .phase2_ceilings
            .get(row)
            .copied()
            .unwrap_or(base_ceiling)
            .min(verify_width)
            .max(1);
        let is_interactive = preview.is_interactive.get(row).copied().unwrap_or(false);
        let dspark_conf: &[f32] = if preview.have_confidence {
            preview
                .preview_conf_spans
                .get(row)
                .and_then(|&(start, len)| {
                    let d_len = len.min(prop_depth);
                    preview.preview_conf_flat.get(start..start + d_len)
                })
                .unwrap_or(&[])
        } else {
            &[]
        };
        let dspark_hazard_fallback = preview
            .dspark_hazards
            .get(row)
            .copied()
            .unwrap_or(0.70)
            .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX);
        let max_extra = usize::from(max_extras[row]);
        let forced_raw = usize::from(preview.grammar_forced_lens.get(row).copied().unwrap_or(0));
        let (sa_extra_len, grammar_forced_tokens) = if forced_raw > 0 {
            (0, forced_raw.min(max_extra))
        } else {
            (max_extra, 0)
        };
        let sa_match_len = preview.sa_match_lens.get(row).copied().unwrap_or(0);
        let sa_agree_len = usize::from(
            preview
                .sa_agree_lens
                .get(row)
                .copied()
                .unwrap_or(SUFFIX_AGREE_SINGLE),
        );
        let sa_hazard_cons = preview
            .sa_hazards
            .get(row)
            .copied()
            .unwrap_or(SA_HAZARD_MIN)
            .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX);
        let sa_hazard_div = preview
            .sa_diverged_hazards
            .get(row)
            .copied()
            .unwrap_or(sa_hazard_cons)
            .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX)
            .min(sa_hazard_cons);

        HighCBurstLane {
            slot: preview.slots[row],
            generation: i64::try_from(preview.generations[row]).unwrap_or(0),
            base_ceiling,
            legal_phase2_ceiling,
            is_interactive,
            dspark_conf,
            dspark_hazard_fallback,
            sa_extra_len,
            sa_match_len,
            sa_agree_len,
            sa_hazard_cons,
            sa_hazard_div,
            grammar_forced_tokens,
        }
    };

    let res = if row_count <= INLINE_HYBRID_LANES {
        let mut stack_lanes = [HighCBurstLane {
            slot: 0,
            generation: 0,
            base_ceiling: 1,
            legal_phase2_ceiling: 1,
            is_interactive: false,
            dspark_conf: &[],
            dspark_hazard_fallback: 0.70,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: SA_HAZARD_MIN,
            sa_hazard_div: SA_HAZARD_MIN,
            grammar_forced_tokens: 0,
        }; INLINE_HYBRID_LANES];
        for (row, dst) in stack_lanes.iter_mut().enumerate().take(row_count) {
            *dst = build_lane(row);
        }
        plan_high_c_hetero_waterfill_into(
            &stack_lanes[..row_count],
            prop_depth,
            packed_cap,
            config,
            calibration,
            high_c_scratch,
            high_c_plan,
        )
    } else {
        let mut heap_lanes = Vec::with_capacity(row_count);
        for row in 0..row_count {
            heap_lanes.push(build_lane(row));
        }
        plan_high_c_hetero_waterfill_into(
            &heap_lanes,
            prop_depth,
            packed_cap,
            config,
            calibration,
            high_c_scratch,
            high_c_plan,
        )
    };

    if res.is_err() {
        return false;
    }

    for row in 0..row_count {
        let len = high_c_plan.alloc_lens[row].max(1);
        updated_limits_out[row] = len as i32;
        let ext = high_c_plan.sa_lens[row]
            .saturating_add(high_c_plan.forced_lens[row])
            .min(len.saturating_sub(prop_width))
            .min(usize::from(max_extras[row]));
        sa_lens_out[row] = ext as i32;
    }
    true
}
