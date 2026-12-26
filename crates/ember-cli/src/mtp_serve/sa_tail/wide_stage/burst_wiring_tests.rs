//! Unit tests for Wide High-C heterogeneous SA-16, interactive QoS, and
//! grammar-forced waterfill live wiring (`wide_stage/burst_wiring.rs`).

use crate::mtp_serve::sa_tail::{
    SaCommitLane, SaLaneView, SaMaskPolicy, SaMidpointPreview, SaTailConfig, SaTailRuntime,
    SaTokenClass,
};
use crate::mtp_serve::split_depth::SplitDepthController;
use crate::mtp_serve::{NamedSpecGraph, RoundPlan};
use crate::session::sa_extension::SaExtensionBuffers;
use crate::session::FeedbackMatrix;
use ember_core::mtp::SpecGraph;

fn sa_verify_graph(
    batch: usize,
    prop_drafts: usize,
    sa_ext: usize,
    packed: usize,
) -> NamedSpecGraph {
    let width = prop_drafts + 1 + sa_ext;
    NamedSpecGraph {
        name: format!("packed-verify{batch}x{width}-drafts{prop_drafts}-tokens{packed}"),
        graph: SpecGraph {
            batch,
            drafts: prop_drafts,
            width,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 8,
        draft_cursor_lag: Some(0),
    }
}

fn test_sa_buffers(max_batch: usize, prop_depth: usize, ext_depth: usize) -> SaExtensionBuffers {
    SaExtensionBuffers {
        packed_drafts_va: 0x1000_0000,
        drafts_va: 0x2000_0000,
        lengths_va: 0x3000_0000,
        prefix_limits_va: 0x4000_0000,
        max_batch,
        prop_depth,
        ext_depth,
    }
}

fn matching_prompt_and_drafts() -> (Vec<u32>, [i32; 5]) {
    // Prompt ends with [10, 11, 12, 13, 14] followed by [20..30], and ends
    // cleanly so feeding Phase-1 drafts [10, 11, 12, 13, 14] matches length >= 5
    // and predicts 10 deterministic SA continuation tokens [20..30].
    let mut prompt: Vec<u32> = (100..140).collect();
    prompt.extend_from_slice(&[10, 11, 12, 13, 14]);
    prompt.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]);
    prompt.extend_from_slice(&[200, 201, 202, 203]);
    (prompt, [10, 11, 12, 13, 14])
}

#[test]
fn interactive_qos_lane_wins_sa16_burst_over_saturated_swarm_under_packed_cap() {
    let batch = 32usize;
    let prop_depth = 5usize;
    let prop_width = 6usize;
    let sa_ext = 10usize;
    // Saturated packed cap (`32 * 6 = 192` -> spare == 0).
    let packed_cap = 192usize;
    let (match_prompt, match_drafts) = matching_prompt_and_drafts();
    let unmatched_prompt: Vec<u32> = (500..560).collect();

    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut raw_drafts = Vec::with_capacity(batch * prop_depth);
    let mut views = Vec::with_capacity(batch);
    let strong_conf = [0.85f32; 5];
    let swarm_conf = [0.65f32; 5];
    let mut conf_rows: Vec<&[f32]> = Vec::with_capacity(batch);

    for row in 0..batch {
        // Row 0 is interactive with SA match; Row 1 is background with identical SA match
        // and identical DSpark confidence; Rows 2..32 are unmatched background swarm lanes.
        let is_match = row <= 1;
        if is_match {
            raw_drafts.extend_from_slice(&match_drafts);
        } else {
            raw_drafts.extend_from_slice(&[901, 902, 903, 904, 905]);
        }
        views.push(SaLaneView {
            slot: row,
            generation: 1,
            prompt_ids: if is_match {
                &match_prompt
            } else {
                &unmatched_prompt
            },
            out_ids: &[],
            base_ceiling: prop_width,
            legal_phase2_ceiling: prop_width + sa_ext,
            mask_policy: SaMaskPolicy::Unmasked,
        });
        conf_rows.push(if is_match {
            &strong_conf[..]
        } else {
            &swarm_conf[..]
        });
    }

    let conf = FeedbackMatrix::from_rows(&conf_rows);
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        prop_depth,
        prop_width,
        prop_depth,
        prop_width + sa_ext,
        sa_ext,
        &views,
        Some(&conf),
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );

    // Tag row 0 as Interactive QoS.
    preview.set_interactive_rows((0..batch).map(|row| row == 0));
    assert!(preview.any_interactive);

    let verify = sa_verify_graph(batch, prop_depth, sa_ext, packed_cap);
    let staged = rt.build_phase2_plan(&preview, &verify, sa_ext, None);

    let total_limits: usize = staged
        .updated_prefix_limits
        .iter()
        .map(|&v| usize::try_from(v).unwrap_or(0))
        .sum();
    assert!(
        total_limits <= packed_cap,
        "sum(limits)={total_limits} must fit packed_cap={packed_cap}"
    );
    let sa0 = staged.plan.sa_extension_lengths[0];
    let sa1 = staged.plan.sa_extension_lengths[1];
    assert!(
        sa0 > 0,
        "interactive QoS lane 0 must burst into SA-16 under saturated contention"
    );
    assert!(
        sa0 >= sa1,
        "interactive lane 0 (sa={sa0}) must receive >= SA burst than identical background lane 1 (sa={sa1})"
    );
    assert!(
        staged.updated_prefix_limits[0] > prop_width as i32,
        "interactive lane prefix limit ({}) must exceed prop_width ({prop_width})",
        staged.updated_prefix_limits[0]
    );
}

#[test]
fn interactive_lane_compacts_unmatched_lanes_even_without_confidence_matrix() {
    let batch = 16usize;
    let prop_depth = 5usize;
    let prop_width = 6usize;
    let sa_ext = 10usize;
    let packed_cap = batch * prop_width; // 96 (spare == 0)
    let (match_prompt, match_drafts) = matching_prompt_and_drafts();
    let unmatched_prompt: Vec<u32> = (500..560).collect();

    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut raw_drafts = Vec::with_capacity(batch * prop_depth);
    let mut views = Vec::with_capacity(batch);
    for row in 0..batch {
        if row == 0 {
            raw_drafts.extend_from_slice(&match_drafts);
        } else {
            raw_drafts.extend_from_slice(&[901, 902, 903, 904, 905]);
        }
        views.push(SaLaneView {
            slot: row,
            generation: 1,
            prompt_ids: if row == 0 {
                &match_prompt
            } else {
                &unmatched_prompt
            },
            out_ids: &[],
            base_ceiling: prop_width,
            legal_phase2_ceiling: prop_width + sa_ext,
            mask_policy: SaMaskPolicy::Unmasked,
        });
    }

    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        prop_depth,
        prop_width,
        prop_depth,
        prop_width + sa_ext,
        sa_ext,
        &views,
        None, // no live DSpark confidence matrix
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(!preview.have_confidence);
    // Simulate a warmed SA lane (`h_sa = 0.88`, so `0.88 * 1.25 = 1.10 > 1.0`,
    // making Interactive SA step 0 beat uniform `0.70^5` background DSpark tails).
    preview.sa_hazards[0] = 0.88;
    preview.sa_diverged_hazards[0] = 0.88;

    // Without interactive/forced flag, legacy !have_confidence && spare == 0 stays at 0 SA.
    let verify = sa_verify_graph(batch, prop_depth, sa_ext, packed_cap);
    let baseline = rt.build_phase2_plan(&preview, &verify, sa_ext, None);
    assert_eq!(baseline.total_sa_tokens, 0);

    // Tagging row 0 as Interactive unlocks High-C compaction even without confidence matrix!
    preview.set_interactive_rows((0..batch).map(|row| row == 0));
    let boosted = rt.build_phase2_plan(&preview, &verify, sa_ext, None);
    assert!(
        boosted.plan.sa_extension_lengths[0] > 0,
        "interactive SA lane must unlock High-C compaction when !have_confidence"
    );
    let sum_limits: usize = boosted
        .updated_prefix_limits
        .iter()
        .map(|&v| usize::try_from(v).unwrap_or(0))
        .sum();
    assert!(sum_limits <= packed_cap);
}

#[test]
fn grammar_forced_extensions_stage_exact_tokens_and_isolate_sa_hazard_estimator() {
    let batch = 8usize;
    let prop_depth = 5usize;
    let prop_width = 6usize;
    let sa_ext = 10usize;
    let packed_cap = batch * prop_width; // 48 (saturated: spare == 0)
    let prompt: Vec<u32> = (500..560).collect();

    let mut ctrl = SplitDepthController::new();
    let mut raw_drafts = Vec::with_capacity(batch * prop_depth);
    let mut views = Vec::with_capacity(batch);
    let conf_high = [0.92f32; 5];
    let conf_low = [0.65f32; 5];
    let mut conf_rows: Vec<&[f32]> = Vec::with_capacity(batch);

    for row in 0..batch {
        raw_drafts.extend_from_slice(&[700, 701, 702, 703, 704]);
        views.push(SaLaneView {
            slot: row,
            generation: 1,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: prop_width,
            legal_phase2_ceiling: prop_width + sa_ext,
            // Structured JSON lane has SaMaskPolicy::Forbidden for heuristic SA.
            mask_policy: if row == 0 {
                SaMaskPolicy::Forbidden
            } else {
                SaMaskPolicy::Unmasked
            },
        });
        conf_rows.push(if row == 0 { &conf_high } else { &conf_low });
    }

    let conf = FeedbackMatrix::from_rows(&conf_rows);
    let mut preview = SaMidpointPreview::default();
    ctrl.sa_tail.build_midpoint_preview(
        &raw_drafts,
        prop_depth,
        prop_width,
        prop_depth,
        prop_width + sa_ext,
        sa_ext,
        &views,
        Some(&conf),
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(!preview.any_sa_candidate);

    // Inject 6 deterministic grammar-forced JSON syntax tokens on structured row 0.
    let forced_tokens: [u32; 6] = [42_001, 42_002, 42_003, 42_004, 42_005, 42_006];
    let empty: &[u32] = &[];
    let mut forced_rows: Vec<&[u32]> = vec![empty; batch];
    forced_rows[0] = &forced_tokens;
    let legal_ceilings = vec![prop_width + sa_ext; batch];
    let injected = preview.inject_grammar_forced_extensions(&forced_rows, &legal_ceilings);
    assert_eq!(injected, 6);
    assert!(preview.any_grammar_forced);
    assert!(preview.any_sa_candidate);
    assert_eq!(preview.phase2_ceilings[0], prop_width + 6);
    assert_eq!(preview.sa_tokens(0), &forced_tokens);
    let (ov_ceil, ov_conf) = preview
        .split_lane_override(0)
        .expect("override must stay aligned with injected forced tokens");
    assert_eq!(ov_ceil, prop_width + 6);
    assert_eq!(ov_conf.len(), prop_depth + 6);

    let verify = sa_verify_graph(batch, prop_depth, sa_ext, packed_cap);
    let buffers = test_sa_buffers(batch, prop_depth, sa_ext);
    let mut verify_plan = RoundPlan {
        named: verify.clone(),
        lengths: vec![Some(prop_width); batch],
        submitted: (0..batch).collect(),
        total_rows: batch * prop_width,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };

    let mut uploaded_drafts: Vec<i32> = Vec::new();
    let mut uploaded_lens: Vec<i32> = Vec::new();
    let dirty = ctrl
        .stage_and_upload_wide_sa_phase2_with(
            buffers,
            &verify,
            sa_ext,
            &preview,
            &mut verify_plan,
            |buf, copies| {
                for &(va, off, len) in copies.iter() {
                    let words: Vec<i32> = buf[off..off + len]
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    if va == buffers.drafts_va {
                        uploaded_drafts = words;
                    } else if va == buffers.lengths_va {
                        uploaded_lens = words;
                    }
                }
                Ok(())
            },
        )
        .expect("stage wide forced extensions");
    assert!(dirty.is_some());
    let forced_staged = usize::try_from(uploaded_lens[0]).unwrap_or(0);
    assert_eq!(
        forced_staged, 6,
        "all 6 deterministic grammar-forced tokens should be staged under High-C waterfill"
    );
    for (i, &tok) in forced_tokens.iter().enumerate() {
        assert_eq!(uploaded_drafts[i], tok as i32);
    }
    assert!(verify_plan.total_rows <= packed_cap);

    // Record heuristic SA hazard before commit; deterministic forced acceptance must NOT mutate it!
    let hazard_before = ctrl.sa_tail.match_len_hazard(5);
    let commit_out: Vec<u32> = vec![
        700, 701, 702, 703, 704, 42_001, 42_002, 42_003, 42_004, 42_005, 42_006,
    ];
    let commit_lanes = [SaCommitLane {
        slot: 0,
        generation: 1,
        submission_row: Some(0),
        prompt_ids: &prompt,
        out_ids: &commit_out,
        verified_drafts: prop_depth + 6,
        accepted: prop_depth + 6,
        committed: true,
        finished_or_refused: false,
    }];
    let stats = ctrl
        .sa_tail
        .observe_commit(&commit_lanes)
        .expect("pending round active");
    assert_eq!(
        stats.accepted_tokens, 6,
        "SaCommitStats must accurately count accepted grammar-forced extension tokens"
    );
    let hazard_after = ctrl.sa_tail.match_len_hazard(5);
    assert_eq!(
        hazard_before, hazard_after,
        "deterministic grammar-forced tokens must not contaminate heuristic SA hazard estimator"
    );
}

#[test]
fn unmatched_interactive_lane_never_pruned_and_fills_packed_cap_headroom() {
    let batch = 8usize;
    let prop_depth = 5usize;
    let prop_width = 6usize;
    let sa_ext = 10usize;
    // Ample headroom above base_total (48): 54 slots -> 6 spare slots, while
    // background row 1 has 10 SA tokens (`total_feasible = 10 > spare = 6`).
    let packed_cap = 54usize;
    let (match_prompt, match_drafts) = matching_prompt_and_drafts();
    let unmatched_prompt: Vec<u32> = (500..560).collect();

    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut raw_drafts = Vec::with_capacity(batch * prop_depth);
    let mut views = Vec::with_capacity(batch);
    // Unmatched Interactive lane has moderate/decaying DSpark confidences whose
    // cumulative survival drops below 0.25 (`0.60*0.55*0.50 = 0.165`). Under
    // `compact_survival_floor: 0.0` + `!lane.is_interactive` protection, it
    // must NOT be pruned below its deserved priority AND all 54 packed_cap
    // slots must be filled without leaving idle headroom!
    let interactive_conf = [0.60f32, 0.55, 0.50, 0.45, 0.40];
    let bg_match_conf = [0.85f32; 5];
    let bg_weak_conf = [0.30f32; 5];
    let mut conf_rows: Vec<&[f32]> = Vec::with_capacity(batch);

    for row in 0..batch {
        if row == 1 {
            raw_drafts.extend_from_slice(&match_drafts);
        } else {
            raw_drafts.extend_from_slice(&[901, 902, 903, 904, 905]);
        }
        views.push(SaLaneView {
            slot: row,
            generation: 1,
            prompt_ids: if row == 1 {
                &match_prompt
            } else {
                &unmatched_prompt
            },
            out_ids: &[],
            base_ceiling: prop_width,
            legal_phase2_ceiling: prop_width + sa_ext,
            mask_policy: SaMaskPolicy::Unmasked,
        });
        conf_rows.push(match row {
            0 => &interactive_conf[..],
            1 => &bg_match_conf[..],
            _ => &bg_weak_conf[..],
        });
    }

    let conf = FeedbackMatrix::from_rows(&conf_rows);
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        prop_depth,
        prop_width,
        prop_depth,
        prop_width + sa_ext,
        sa_ext,
        &views,
        Some(&conf),
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    preview.set_interactive_rows((0..batch).map(|row| row == 0));

    let verify = sa_verify_graph(batch, prop_depth, sa_ext, packed_cap);
    let staged = rt.build_phase2_plan(&preview, &verify, sa_ext, None);

    let total_limits: usize = staged
        .updated_prefix_limits
        .iter()
        .map(|&v| usize::try_from(v).unwrap_or(0))
        .sum();
    assert_eq!(
        total_limits, packed_cap,
        "compact_survival_floor=0.0 must fill packed_cap ({packed_cap}) without wasting idle slots"
    );
    assert_eq!(
        staged.updated_prefix_limits[0], prop_width as i32,
        "unmatched Interactive lane 0 must retain full DSpark width ({prop_width}) instead of being pruned"
    );
    assert!(
        staged.plan.sa_extension_lengths[1] > 0,
        "background SA lane 1 should still harvest SA burst slots from weaker background lanes"
    );
}

#[test]
fn grammar_forced_injection_aligns_conf_slice_without_confidence_matrix() {
    let prop_depth = 5usize;
    let prop_width = 6usize;
    let sa_ext = 10usize;
    let prompt: Vec<u32> = (700..740).collect();
    let raw_drafts = [700i32, 701, 702, 703, 704];
    let views = [SaLaneView {
        slot: 0,
        generation: 1,
        prompt_ids: &prompt,
        out_ids: &[],
        base_ceiling: prop_width,
        legal_phase2_ceiling: prop_width + sa_ext,
        mask_policy: SaMaskPolicy::Forbidden,
    }];
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        prop_depth,
        prop_width,
        prop_depth,
        prop_width + sa_ext,
        sa_ext,
        &views,
        None, // !have_confidence
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    // Also simulate a short/empty pre-existing conf span to prove padding invariant.
    preview.preview_conf_spans[0] = (0, 0);
    let forced = [55_001u32, 55_002, 55_003, 55_004];
    let injected = preview.inject_grammar_forced_extensions(&[&forced], &[prop_width + sa_ext]);
    assert_eq!(injected, 4);
    let (ceil, conf) = preview
        .split_lane_override(0)
        .expect("override present for row 0");
    assert_eq!(ceil, prop_width + 4);
    assert_eq!(
        conf.len(),
        prop_depth + 4,
        "conf slice must span prop_depth + forced_len so forced steps align at offsets prop_depth.."
    );
    let h_d = preview.dspark_hazards[0] as f32;
    for (idx, &v) in conf[..prop_depth].iter().enumerate() {
        assert!(
            (v - h_d).abs() < 1e-6,
            "DSpark prefix step {idx} must preserve dspark_hazards ({h_d}), got {v}"
        );
    }
    for (idx, &v) in conf[prop_depth..].iter().enumerate() {
        assert!(
            v >= 0.99,
            "forced extension step {idx} must carry near-certain survival (~0.995), got {v}"
        );
    }
}
