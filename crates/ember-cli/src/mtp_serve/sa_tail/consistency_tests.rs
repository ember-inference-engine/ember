//! Unit & integration tests for two-stage continuation-consistency SA hazard
//! pricing (`agree_len`), repeated consistent-bigram unlock (`match_len == 2`,
//! `agree_len >= 1`), and bit-for-bit `SplitDepthController` / waterfill parity.

use super::*;
use crate::mtp_serve::split_depth::{SplitDepthController, SplitLaneInput};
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

fn feedback_matrix(rows: &[&[f32]]) -> FeedbackMatrix {
    FeedbackMatrix::from_rows(rows)
}

#[test]
fn wide_preview_and_waterfill_price_pre_and_post_divergence_steps_separately() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    // Lane 0: suffix [100..105] repeated twice, agrees on 2 continuation tokens [200, 201],
    //         then diverges (210 vs 220).
    let prompt_partial: Vec<u32> = vec![
        100, 101, 102, 103, 104, 200, 201, 210, 211, 212, 213, 999, 100, 101, 102, 103, 104, 200,
        201, 220, 221, 222, 223, 998,
    ];
    // Lane 1: suffix [100..105] repeated twice, diverges immediately at step 0 (310 vs 320).
    let prompt_diverged: Vec<u32> = vec![
        100, 101, 102, 103, 104, 310, 311, 312, 313, 314, 315, 999, 100, 101, 102, 103, 104, 320,
        321, 322, 323, 324, 325, 998,
    ];
    // Lane 2: suffix [100..105] repeated twice, unanimously agrees across all 6 tokens [400..406].
    let prompt_unanimous: Vec<u32> = vec![
        100, 101, 102, 103, 104, 400, 401, 402, 403, 404, 405, 999, 100, 101, 102, 103, 104, 400,
        401, 402, 403, 404, 405, 998,
    ];
    let out = vec![1u32];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt_partial,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt_diverged,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 2,
            generation: 3,
            prompt_ids: &prompt_unanimous,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    let raw_drafts = [
        100i32, 101, 102, 103, 104, // lane 0
        100, 101, 102, 103, 104, // lane 1
        100, 101, 102, 103, 104, // lane 2
    ];
    let hi = [0.95f32; 5];
    let conf = feedback_matrix(&[&hi, &hi, &hi]);
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&conf),
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );

    assert_eq!(preview.sa_match_lens, vec![5, 5, 5]);
    assert_eq!(preview.sa_agree_lens, vec![2, 0, 6]);

    // Verify per-position preview_conf_flat matches h_cons before agree_len and h_div after.
    let (_, c0) = preview.split_lane_override(0).unwrap();
    let (_, c1) = preview.split_lane_override(1).unwrap();
    let (_, c2) = preview.split_lane_override(2).unwrap();
    let h_cons = preview.sa_hazards[0] as f32;
    let h_div_post = preview.sa_diverged_hazards[0] as f32;
    let h_div_imm = preview.sa_diverged_hazards[1] as f32;
    assert!(
        h_cons > h_div_post + 0.25 && h_div_post > h_div_imm + 0.05,
        "4-class ordering must hold: repeated consistent ({h_cons}) > post-diverged ({h_div_post}) > immediate-diverged ({h_div_imm})"
    );
    assert!((c0[5] - h_cons).abs() < 1e-6);
    assert!((c0[6] - h_cons).abs() < 1e-6);
    assert!((c0[7] - h_div_post).abs() < 1e-6);
    assert!((c1[5] - h_div_imm).abs() < 1e-6);
    for &v in &c2[5..11] {
        assert!((v - h_cons).abs() < 1e-6);
    }

    // Tight packed budgets with Prose match_len=5 repeated-unanimous (`h_cons = 0.82`),
    // post-diverged (`h_div_post = 0.35`), and immediate-diverged (`h_div_imm = 0.24`):
    // - `packed = 22` (4 spare SA slots): Lane 0 and Lane 2 each take their 2 consistent
    //   steps (`0.82`, `0.6724`), while immediately-diverged Lane 1 (`0.24`) gets 0 -> `[2, 0, 2]`.
    // - `packed = 24` (6 spare SA slots): Lane 2's consistent steps 2 & 3 (`0.82^3 = 0.5514`,
    //   `0.82^4 = 0.4521`) beat both Lane 1 (`0.24`) and Lane 0's post-divergence step 2
    //   (`0.6724 * 0.35 = 0.2353`) -> `[2, 0, 4]` (zero slots wasted on diverged lanes!).
    let verify22 = sa_verify_graph(4, 5, 10, 22);
    let staged22 = rt.build_phase2_plan(&preview, &verify22, 10, None);
    assert_eq!(staged22.plan.sa_extension_lengths, vec![2, 0, 2]);
    assert_eq!(staged22.updated_prefix_limits, vec![8, 6, 8]);

    let verify24 = sa_verify_graph(4, 5, 10, 24);
    let staged24 = rt.build_phase2_plan(&preview, &verify24, 10, None);
    assert_eq!(staged24.plan.sa_extension_lengths, vec![2, 0, 4]);
    assert_eq!(staged24.updated_prefix_limits, vec![8, 6, 10]);

    // Bit-for-bit parity check with SplitDepthController::causal_rung_matrix_with_sa_tail.
    let ctrl = SplitDepthController::new();
    let mut inputs: Vec<SplitLaneInput<'_>> = (0..3)
        .map(|r| SplitLaneInput {
            slot: r,
            generation: (r + 1) as i64,
            ceiling: 6,
            confidence: &hi,
        })
        .collect();
    SaTailRuntime::apply_preview_to_split_inputs(&preview, &mut inputs);
    let (expected_at, _) = ctrl.causal_rung_matrix_with_sa_tail(&inputs, &[22, 24], Some(0), 5);
    let dspark_chain = f64::from(0.95f32);
    let mut p_d = 1.0;
    let mut base_emitted = 3.0;
    for _ in 0..5 {
        p_d *= dspark_chain;
        base_emitted += 3.0 * p_d;
    }
    let h_c = f64::from(h_cons);
    let manual22 = base_emitted + 2.0 * (p_d * h_c + p_d * h_c * h_c);
    let manual24 = manual22 + p_d * h_c.powi(3) + p_d * h_c.powi(4);
    assert!(
        (expected_at[0] - manual22).abs() < 1e-6,
        "SplitDepthController P=22 ({}) must match unified waterfill ({manual22})",
        expected_at[0]
    );
    assert!(
        (expected_at[1] - manual24).abs() < 1e-6,
        "SplitDepthController P=24 ({}) must match unified waterfill ({manual24})",
        expected_at[1]
    );
}

#[test]
fn wide_consistent_bigram_unlocks_and_calibrates_without_contaminating_diverged() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    // Consistent bigram [70, 71] -> [80, 81] agreed across 2 occurrences, diverging at step 2.
    let prompt_bg: Vec<u32> = vec![
        70, 71, 80, 81, 85, 86, 999, 70, 71, 80, 81, 95, 96, 998, 1, 2, 3,
    ];
    // Diverged bigram [70, 71] -> 80 vs 90: must NOT trigger (match_len < 3 and agree_len == 0).
    let prompt_bad_bg: Vec<u32> = vec![70, 71, 80, 81, 999, 70, 71, 90, 91, 998, 1, 2, 3];
    let out = vec![4u32];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt_bg,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt_bad_bg,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    let raw_drafts = [
        500i32, 501, 502, 70, 71, // lane 0 -> consistent bigram
        500, 501, 502, 70, 71, // lane 1 -> diverged bigram (rejected)
    ];
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    assert_eq!(preview.sa_match_lens, vec![2, 0]);
    assert_eq!(preview.sa_agree_lens, vec![2, SUFFIX_AGREE_SINGLE]);
    assert_eq!(preview.sa_tokens(0), &[80, 81, 95, 96, 998, 1, 2, 3, 4]);
    assert!(preview.sa_tokens(1).is_empty());

    // Arm and commit 12 rounds where consistent bigram accepts 2 agreed tokens and rejects at
    // step 2 (the branch point): bigram_consistent must rise while diverged falls.
    let init_bg = rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 2);
    let init_div = rt.diverged_hazard_in_regime(SaHazardRegime::Prose);
    let verify = sa_verify_graph(2, 5, 10, 32);
    let buffers = SaExtensionBuffers {
        drafts_va: 0x3000_0000,
        lengths_va: 0x2000_0000,
        prefix_limits_va: 0x1000_0000,
        packed_drafts_va: 0x4000_0000,
        max_batch: 4,
        prop_depth: 5,
        ext_depth: 10,
    };
    for _ in 0..12 {
        let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
        let mut plan = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6), Some(6)],
            submitted: vec![0, 1],
            total_rows: 12,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        rt.upload_and_arm_phase2_with(
            buffers,
            &verify,
            10,
            &staged,
            &preview,
            &mut plan,
            |_, _| Ok(()),
        )
        .unwrap();
        let stats = rt
            .observe_commit(&[
                SaCommitLane {
                    slot: 0,
                    generation: 1,
                    submission_row: Some(0),
                    prompt_ids: &prompt_bg,
                    out_ids: &out,
                    verified_drafts: 13,
                    accepted: 7, // 5 DSpark + 2 agreed SA, rejected at diverged step 2
                    committed: true,
                    finished_or_refused: false,
                },
                SaCommitLane {
                    slot: 1,
                    generation: 2,
                    submission_row: Some(1),
                    prompt_ids: &prompt_bad_bg,
                    out_ids: &out,
                    verified_drafts: 5,
                    accepted: 3,
                    committed: true,
                    finished_or_refused: false,
                },
            ])
            .unwrap();
        assert_eq!(stats.accepted_tokens, 2);
    }
    assert!(
        rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 2) > init_bg + 0.20,
        "bigram_consistent must adapt up after 2/2 agreed acceptances"
    );
    assert!(
        rt.diverged_hazard_in_regime(SaHazardRegime::Prose) < init_div - 0.10,
        "diverged hazard must adapt down after repeated branch-point rejections"
    );
}

#[test]
fn narrow_two_stage_consistency_preview_waterfill_and_fallback_heap() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    // Row 0: repeated [10..15] agreeing on 2 tokens [200, 201], diverging at step 2.
    let p0: Vec<u32> = vec![
        10, 11, 12, 13, 14, 200, 201, 210, 211, 212, 999, 10, 11, 12, 13, 14, 200, 201, 220, 221,
        222, 998,
    ];
    // Row 1: repeated [10..15] agreeing on all 5 tokens [300..305].
    let p1: Vec<u32> = vec![
        10, 11, 12, 13, 14, 300, 301, 302, 303, 304, 999, 10, 11, 12, 13, 14, 300, 301, 302, 303,
        304, 998,
    ];
    let out = vec![1u32];
    let raw_drafts = [10i32, 11, 12, 13, 14, 10, 11, 12, 13, 14];
    let owned_views = [
        (
            0usize,
            SaLaneView {
                slot: 0,
                generation: 1,
                prompt_ids: &p0,
                out_ids: &out,
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                mask_policy: SaMaskPolicy::Unmasked,
            },
        ),
        (
            1usize,
            SaLaneView {
                slot: 1,
                generation: 2,
                prompt_ids: &p1,
                out_ids: &out,
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                mask_policy: SaMaskPolicy::Unmasked,
            },
        ),
    ];
    let owned =
        rt.extract_narrow_owned_sa_rows(&raw_drafts, 5, 6, 5, 16, 10, &owned_views, 1000, |_| {
            SaTokenClass::PlainUtf8(1)
        });
    assert_eq!(owned.len(), 2);
    assert_eq!(owned[0].sa_agree_len, 2);
    assert_eq!(owned[1].sa_agree_len, 5);
    assert!(owned[0].sa_hazard > owned[0].sa_diverged_hazard + 0.20);

    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 10,
        rows: owned.into_iter().map(Some).collect(),
    };
    let hi = [0.95f32; 5];
    let conf = feedback_matrix(&[&hi, &hi]);
    let mut preview = SaMidpointPreview::default();
    rt.build_narrow_preview_for_leader(&merged, &[6, 6], 6, 16, Some(&conf), &mut preview);
    let (_, c0) = preview.split_lane_override(0).unwrap();
    let (_, c1) = preview.split_lane_override(1).unwrap();
    assert!(
        c0[6] > c0[7] + 0.20,
        "Narrow preview must step down from consistent to diverged at step == agree_len (2)"
    );
    assert!((c1[5] - c1[9]).abs() < 1e-6);

    // Budget = 12 DSpark + 5 spare SA = 17: Row 0 gets 2 (stops at divergence), Row 1 gets 3.
    let verify = sa_verify_graph(2, 5, 10, 17);
    let (sa_conf, lims_conf) =
        rt.allocate_narrow_sa_plan(&merged, &[6, 6], None, &verify, 10, Some(&conf), None);
    assert_eq!(sa_conf, vec![2, 3]);
    assert_eq!(lims_conf, vec![8, 9]);

    // Fallback heap (conf_matrix == None) must also stop Row 0 at divergence and grant Row 1 3.
    let (sa_fallback, lims_fallback) =
        rt.allocate_narrow_sa_plan(&merged, &[6, 6], None, &verify, 10, None, None);
    assert_eq!(sa_fallback, vec![2, 3]);
    assert!(lims_fallback.is_empty());
}

#[test]
fn narrow_sa_depth_above_hybrid_ceiling_clamps_preview_and_allocation() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let tail: Vec<u32> = (300..311).collect();
    let mut prompt = vec![10u32, 11, 12, 13, 14];
    prompt.extend_from_slice(&tail);
    prompt.push(999);
    prompt.extend_from_slice(&[10, 11, 12, 13, 14]);
    prompt.extend_from_slice(&tail);
    prompt.push(998);
    let out = vec![1u32];
    let raw_drafts = [10i32, 11, 12, 13, 14];
    let views = [(
        0usize,
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 17,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    )];
    let owned = rt.extract_narrow_owned_sa_rows(&raw_drafts, 5, 6, 5, 17, 11, &views, 1000, |_| {
        SaTokenClass::PlainUtf8(1)
    });
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].sa_tokens.len(), 10);
    assert_eq!(owned[0].legal_phase2_ceiling, 16);

    // Feed an 11-token candidate directly so the preview and allocator clamps
    // are exercised even independently of the automaton query cap.
    let mut row = owned[0].clone();
    row.sa_tokens = (300..311).collect();
    row.legal_phase2_ceiling = 17;
    assert_eq!(row.sa_tokens.len(), 11);
    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 11,
        rows: vec![Some(row)],
    };
    let mut preview = SaMidpointPreview::default();
    rt.build_narrow_preview_for_leader(&merged, &[6], 6, 17, None, &mut preview);
    assert_eq!(preview.preview_ceilings, vec![16]);
    assert_eq!(preview.preview_conf_spans, vec![(0, 15)]);

    let verify = sa_verify_graph(1, 5, 11, 17);
    let (sa_lens, prefix_limits) =
        rt.allocate_narrow_sa_plan(&merged, &[6], None, &verify, 11, None, None);
    assert_eq!(sa_lens, vec![10]);
    assert!(prefix_limits.is_empty());
}

#[test]
fn four_class_consistency_ranks_repeated_unanimous_above_singleton_in_waterfill() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    // Lane 0: single-occurrence trigram [100, 101, 102] -> [200..206] (Singleton, agree = SINGLE).
    let prompt_singleton: Vec<u32> = vec![1, 2, 100, 101, 102, 200, 201, 202, 203, 204, 205, 999];
    // Lane 1: repeated trigram [100, 101, 102] -> [300..306] twice (RepeatedUnanimous).
    let prompt_repeated: Vec<u32> = vec![
        100, 101, 102, 300, 301, 302, 303, 304, 305, 998, 100, 101, 102, 300, 301, 302, 303, 304,
        305, 997,
    ];
    let out = vec![50u32];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt_singleton,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt_repeated,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    let raw_drafts = [500i32, 501, 100, 101, 102, 500, 501, 100, 101, 102];
    let hi = [0.95f32; 5];
    let conf = feedback_matrix(&[&hi, &hi]);
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&conf),
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert_eq!(preview.sa_match_lens, vec![3, 3]);
    assert_eq!(preview.sa_agree_lens[0], SUFFIX_AGREE_SINGLE);
    assert!(preview.sa_agree_lens[1] >= 6 && preview.sa_agree_lens[1] != SUFFIX_AGREE_SINGLE);
    assert!(
        preview.sa_hazards[1] > preview.sa_hazards[0] + 0.20,
        "repeated unanimous trigram ({}) must price well above singleton trigram ({})",
        preview.sa_hazards[1],
        preview.sa_hazards[0]
    );

    // Budget = 12 base + 3 spare SA = 15:
    // Repeated-unanimous Lane 1 (0.72, 0.5184, 0.3732) vs Singleton Lane 0 (0.46):
    // Lane 1 takes steps 0 and 1 (0.72, 0.5184), then Singleton takes step 0 (0.46) -> [1, 2].
    let verify15 = sa_verify_graph(2, 5, 10, 15);
    let staged = rt.build_phase2_plan(&preview, &verify15, 10, None);
    assert_eq!(staged.plan.sa_extension_lengths, vec![1, 2]);
}

#[test]
fn immediate_recency_residual_adapts_near_vs_distant_without_cross_talk() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    // Lane 0: distant match (> 400 tokens back from tail).
    let mut prompt_far: Vec<u32> = vec![100, 101, 102, 200, 201, 202, 203, 204];
    for t in 0..400u32 {
        prompt_far.push(500 + (t % 200));
    }
    // Lane 1: immediate-recency match (within 20 tokens of tail).
    let mut prompt_near: Vec<u32> = (0..400u32).map(|t| 500 + (t % 200)).collect();
    prompt_near.extend_from_slice(&[100, 101, 102, 300, 301, 302, 303, 304, 900, 901]);
    let out = vec![902u32];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt_far,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt_near,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    let raw_drafts = [10i32, 11, 100, 101, 102, 10, 11, 100, 101, 102];
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        2000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert_eq!(preview.sa_near_recency, vec![false, true]);
    assert!(
        (rt.recency_multiplier_in_regime(SaHazardRegime::Prose, true) - 1.0).abs() < 1e-12
            && (rt.recency_multiplier_in_regime(SaHazardRegime::Prose, false) - 1.0).abs() < 1e-12,
        "cold-start recency multipliers must be exact 1.0 identity"
    );

    // Commit 15 rounds where near match (slot 1) accepts 5/5 SA tokens while distant match
    // (slot 0) rejects at step 0: near recency multiplier rises > 1.0 and distant falls < 1.0,
    // separating near vs distant hazards even on a brand-new fresh slot 2 with identical match_len!
    let verify = sa_verify_graph(2, 5, 10, 32);
    let buffers = SaExtensionBuffers {
        drafts_va: 0x3000_0000,
        lengths_va: 0x2000_0000,
        prefix_limits_va: 0x1000_0000,
        packed_drafts_va: 0x4000_0000,
        max_batch: 4,
        prop_depth: 5,
        ext_depth: 10,
    };
    for _ in 0..15 {
        let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
        let mut plan = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6), Some(6)],
            submitted: vec![0, 1],
            total_rows: 12,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        rt.upload_and_arm_phase2_with(
            buffers,
            &verify,
            10,
            &staged,
            &preview,
            &mut plan,
            |_, _| Ok(()),
        )
        .unwrap();
        let _ = rt.observe_commit(&[
            SaCommitLane {
                slot: 0,
                generation: 1,
                submission_row: Some(0),
                prompt_ids: &prompt_far,
                out_ids: &out,
                verified_drafts: 10,
                accepted: 5, // 0 SA accepted
                committed: true,
                finished_or_refused: false,
            },
            SaCommitLane {
                slot: 1,
                generation: 2,
                submission_row: Some(1),
                prompt_ids: &prompt_near,
                out_ids: &out,
                verified_drafts: 10,
                accepted: 10, // 5/5 SA accepted
                committed: true,
                finished_or_refused: false,
            },
        ]);
    }
    let m_near = rt.recency_multiplier_in_regime(SaHazardRegime::Prose, true);
    let m_far = rt.recency_multiplier_in_regime(SaHazardRegime::Prose, false);
    assert!(
        m_near > 1.05 && m_far < 0.95,
        "recency multipliers must diverge cleanly: near={m_near}, far={m_far}"
    );
    assert!(
        rt.consistent_hazard_in_regime(SaHazardRegime::Prose, 3, 2)
            > rt.immediate_diverged_hazard_in_regime(SaHazardRegime::Prose),
        "4-class ordering preserved after online updates"
    );
}

#[test]
fn wide_phase2_zero_alloc_stage_matches_legacy_plan_bit_for_bit() {
    let mut ctrl_fast = SplitDepthController::new();
    let mut ctrl_ref = SplitDepthController::new();
    ctrl_fast.sa_tail = SaTailRuntime::new(SaTailConfig::for_test(true));
    ctrl_ref.sa_tail = SaTailRuntime::new(SaTailConfig::for_test(true));

    let prompt_partial: Vec<u32> = vec![
        100, 101, 102, 103, 104, 200, 201, 210, 211, 212, 213, 999, 100, 101, 102, 103, 104, 200,
        201, 220, 221, 222, 223, 998,
    ];
    let prompt_diverged: Vec<u32> = vec![
        100, 101, 102, 103, 104, 310, 311, 312, 313, 314, 315, 999, 100, 101, 102, 103, 104, 320,
        321, 322, 323, 324, 325, 998,
    ];
    let prompt_unanimous: Vec<u32> = vec![
        100, 101, 102, 103, 104, 400, 401, 402, 403, 404, 405, 999, 100, 101, 102, 103, 104, 400,
        401, 402, 403, 404, 405, 998,
    ];
    let out = vec![1u32];
    let views3 = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt_partial,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt_diverged,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 2,
            generation: 3,
            prompt_ids: &prompt_unanimous,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    let raw_match = [
        100i32, 101, 102, 103, 104, 100, 101, 102, 103, 104, 100, 101, 102, 103, 104,
    ];
    let raw_miss = [
        700i32, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714,
    ];
    let hi = [0.95f32; 5];
    let conf3 = feedback_matrix(&[&hi, &hi, &hi]);
    let buffers = SaExtensionBuffers {
        drafts_va: 0x3000_0000,
        lengths_va: 0x2000_0000,
        prefix_limits_va: 0x1000_0000,
        packed_drafts_va: 0x4000_0000,
        max_batch: 8,
        prop_depth: 5,
        ext_depth: 10,
    };

    let assert_step_parity = |ctrl_fast: &mut SplitDepthController,
                              ctrl_ref: &mut SplitDepthController,
                              preview: &SaMidpointPreview,
                              verify: &NamedSpecGraph,
                              submitted: &[usize]| {
        let mut plan_fast = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6); submitted.iter().copied().max().unwrap_or(0) + 1],
            submitted: submitted.to_vec(),
            total_rows: submitted.len() * 6,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let mut plan_ref = plan_fast.clone();

        let mut fast_bytes = Vec::new();
        let mut fast_copies: Vec<(u64, usize, usize)> = Vec::new();
        let fast_res = ctrl_fast
            .stage_and_upload_wide_sa_phase2_with(
                buffers,
                verify,
                10,
                preview,
                &mut plan_fast,
                |src, copies| {
                    fast_bytes = src.to_vec();
                    fast_copies = copies.to_vec();
                    Ok(())
                },
            )
            .unwrap();

        let staged_ref = ctrl_ref
            .sa_tail
            .build_phase2_plan(preview, verify, 10, Some(ctrl_ref));
        let mut ref_bytes = Vec::new();
        let mut ref_copies: Vec<(u64, usize, usize)> = Vec::new();
        let ref_res = ctrl_ref
            .sa_tail
            .upload_and_arm_phase2_with(
                buffers,
                verify,
                10,
                &staged_ref,
                preview,
                &mut plan_ref,
                |src, copies| {
                    ref_bytes = src.to_vec();
                    ref_copies = copies.to_vec();
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(fast_res, ref_res, "dirty prefix_limits return must match");
        assert_eq!(fast_copies, ref_copies, "H2D copy descriptors must match");
        assert_eq!(
            fast_bytes, ref_bytes,
            "H2D staging bytes must be bit-identical"
        );
        assert_eq!(plan_fast.lengths, plan_ref.lengths, "verify_plan.lengths");
        assert_eq!(
            plan_fast.total_rows, plan_ref.total_rows,
            "verify_plan.total_rows"
        );
        assert_eq!(
            plan_fast.named.graph, plan_ref.named.graph,
            "verify_plan.named.graph"
        );
    };

    // 1. 0-match fast path on clean device (dirty_sa_rows == 0 -> 0 bytes uploaded).
    let mut preview_miss = SaMidpointPreview::default();
    ctrl_fast.sa_tail.build_midpoint_preview(
        &raw_miss,
        5,
        6,
        5,
        16,
        10,
        &views3,
        Some(&conf3),
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview_miss,
    );
    assert!(!preview_miss.any_sa_candidate);
    let verify24 = sa_verify_graph(4, 5, 10, 24);
    assert_step_parity(
        &mut ctrl_fast,
        &mut ctrl_ref,
        &preview_miss,
        &verify24,
        &[0, 1, 2],
    );

    // 2. Active tight unified causal waterfill (P=24 -> [2, 0, 4]).
    let mut preview_conf = SaMidpointPreview::default();
    ctrl_fast.sa_tail.build_midpoint_preview(
        &raw_match,
        5,
        6,
        5,
        16,
        10,
        &views3,
        Some(&conf3),
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview_conf,
    );
    assert!(preview_conf.any_sa_candidate);
    assert_step_parity(
        &mut ctrl_fast,
        &mut ctrl_ref,
        &preview_conf,
        &verify24,
        &[0, 1, 2],
    );

    // 3. Batch shrinks (3 -> 2 active lanes) on unconstrained rung (P=64) while prev_dirty == 3:
    //    verifies sparse draft writes AND tail-zeroing of stale row 2 in sa_extension_lengths.
    let mut preview_two = SaMidpointPreview::default();
    let conf2 = feedback_matrix(&[&hi, &hi]);
    ctrl_fast.sa_tail.build_midpoint_preview(
        &raw_match[..10],
        5,
        6,
        5,
        16,
        10,
        &views3[..2],
        Some(&conf2),
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview_two,
    );
    let verify64 = sa_verify_graph(4, 5, 10, 64);
    assert_step_parity(
        &mut ctrl_fast,
        &mut ctrl_ref,
        &preview_two,
        &verify64,
        &[0, 1],
    );

    // 4. 0-match fast path while prev_dirty == 2 -> must zero exact 8 bytes on lengths_va.
    assert_step_parity(
        &mut ctrl_fast,
        &mut ctrl_ref,
        &preview_miss,
        &verify24,
        &[0, 1, 2],
    );

    // 5. Fallback heap path (conf_matrix == None) on tight budget (P=22).
    let mut preview_noconf = SaMidpointPreview::default();
    ctrl_fast.sa_tail.build_midpoint_preview(
        &raw_match,
        5,
        6,
        5,
        16,
        10,
        &views3,
        None,
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview_noconf,
    );
    let verify22 = sa_verify_graph(4, 5, 10, 22);
    assert_step_parity(
        &mut ctrl_fast,
        &mut ctrl_ref,
        &preview_noconf,
        &verify22,
        &[0, 1, 2],
    );

    // Commit parity: identical stats and identical post-commit hazard evolution.
    let commits = [
        SaCommitLane {
            slot: 0,
            generation: 1,
            submission_row: Some(0),
            prompt_ids: &prompt_partial,
            out_ids: &out,
            verified_drafts: 7,
            accepted: 7,
            committed: true,
            finished_or_refused: false,
        },
        SaCommitLane {
            slot: 1,
            generation: 2,
            submission_row: Some(1),
            prompt_ids: &prompt_diverged,
            out_ids: &out,
            verified_drafts: 5,
            accepted: 4,
            committed: true,
            finished_or_refused: false,
        },
        SaCommitLane {
            slot: 2,
            generation: 3,
            submission_row: Some(2),
            prompt_ids: &prompt_unanimous,
            out_ids: &out,
            verified_drafts: 7,
            accepted: 6,
            committed: true,
            finished_or_refused: false,
        },
    ];
    assert_eq!(
        ctrl_fast.sa_tail.observe_commit(&commits),
        ctrl_ref.sa_tail.observe_commit(&commits)
    );
}

#[test]
#[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
fn bench_wide_phase2_zero_alloc_vs_legacy_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    let prompt_unanimous: Vec<u32> = vec![
        100, 101, 102, 103, 104, 400, 401, 402, 403, 404, 405, 999, 100, 101, 102, 103, 104, 400,
        401, 402, 403, 404, 405, 998,
    ];
    let out = vec![1u32];
    let hi = [0.95f32; 5];
    let mid = [0.72f32; 5];

    for &(batch, packed, iters) in &[
        (16usize, 96usize, 40_000usize),
        (64, 384, 20_000),
        (256, 1536, 8_000),
    ] {
        let mut ctrl_fast = SplitDepthController::new();
        let mut ctrl_ref = SplitDepthController::new();
        ctrl_fast.sa_tail = SaTailRuntime::new(SaTailConfig::for_test(true));
        ctrl_ref.sa_tail = SaTailRuntime::new(SaTailConfig::for_test(true));

        let views: Vec<SaLaneView<'_>> = (0..batch)
            .map(|r| SaLaneView {
                slot: r,
                generation: (r + 1) as u64,
                prompt_ids: &prompt_unanimous,
                out_ids: &out,
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                mask_policy: SaMaskPolicy::Unmasked,
            })
            .collect();
        let mut raw_active = Vec::with_capacity(batch * 5);
        let mut raw_miss = Vec::with_capacity(batch * 5);
        let mut conf_rows: Vec<&[f32]> = Vec::with_capacity(batch);
        for r in 0..batch {
            if r % 4 == 0 {
                raw_active.extend_from_slice(&[100, 101, 102, 103, 104]);
                conf_rows.push(&hi);
            } else {
                raw_active.extend_from_slice(&[700, 701, 702, 703, 704]);
                conf_rows.push(&mid);
            }
            raw_miss.extend_from_slice(&[700, 701, 702, 703, 704]);
        }
        let conf = feedback_matrix(&conf_rows);
        let mut prev_active = SaMidpointPreview::default();
        let mut prev_miss = SaMidpointPreview::default();
        ctrl_fast.sa_tail.build_midpoint_preview(
            &raw_active,
            5,
            6,
            5,
            16,
            10,
            &views,
            Some(&conf),
            1000,
            |_| SaTokenClass::PlainUtf8(1),
            &mut prev_active,
        );
        ctrl_fast.sa_tail.build_midpoint_preview(
            &raw_miss,
            5,
            6,
            5,
            16,
            10,
            &views,
            Some(&conf),
            1000,
            |_| SaTokenClass::PlainUtf8(1),
            &mut prev_miss,
        );
        let verify = sa_verify_graph(batch, 5, 10, packed);
        let buffers = SaExtensionBuffers {
            drafts_va: 0x3000_0000,
            lengths_va: 0x2000_0000,
            prefix_limits_va: 0x1000_0000,
            packed_drafts_va: 0x4000_0000,
            max_batch: batch,
            prop_depth: 5,
            ext_depth: 10,
        };
        let base_plan = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6); batch],
            submitted: (0..batch).collect(),
            total_rows: batch * 6,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };

        for (label, preview) in [("0-match", &prev_miss), ("25%-active", &prev_active)] {
            let mut plan_ref = base_plan.clone();
            let mut plan_fast = base_plan.clone();
            // Warm up scratch buffers once before timing.
            for _ in 0..64 {
                let staged =
                    ctrl_ref
                        .sa_tail
                        .build_phase2_plan(preview, &verify, 10, Some(&ctrl_ref));
                let _ = ctrl_ref.sa_tail.upload_and_arm_phase2_with(
                    buffers,
                    &verify,
                    10,
                    &staged,
                    preview,
                    &mut plan_ref,
                    |src, copies| {
                        black_box((src.len(), copies.len()));
                        Ok(())
                    },
                );
                let _ = ctrl_fast.stage_and_upload_wide_sa_phase2_with(
                    buffers,
                    &verify,
                    10,
                    preview,
                    &mut plan_fast,
                    |src, copies| {
                        black_box((src.len(), copies.len()));
                        Ok(())
                    },
                );
            }

            let t_ref = Instant::now();
            for _ in 0..iters {
                let staged = ctrl_ref.sa_tail.build_phase2_plan(
                    black_box(preview),
                    &verify,
                    10,
                    Some(&ctrl_ref),
                );
                let res = ctrl_ref
                    .sa_tail
                    .upload_and_arm_phase2_with(
                        buffers,
                        &verify,
                        10,
                        &staged,
                        preview,
                        &mut plan_ref,
                        |src, copies| {
                            black_box((src.as_ptr(), src.len(), copies[0].2));
                            Ok(())
                        },
                    )
                    .unwrap();
                black_box(res);
            }
            let ns_ref = t_ref.elapsed().as_nanos() as f64 / iters as f64;

            let t_fast = Instant::now();
            for _ in 0..iters {
                let res = ctrl_fast
                    .stage_and_upload_wide_sa_phase2_with(
                        buffers,
                        &verify,
                        10,
                        black_box(preview),
                        &mut plan_fast,
                        |src, copies| {
                            black_box((src.as_ptr(), src.len(), copies[0].2));
                            Ok(())
                        },
                    )
                    .unwrap();
                black_box(res);
            }
            let ns_fast = t_fast.elapsed().as_nanos() as f64 / iters as f64;
            let speedup = ns_ref / ns_fast.max(1e-9);
            eprintln!(
                "wide_phase2_ab B={batch:>3} P={packed:>4} {label:>10}: legacy={ns_ref:>8.1} ns/round  zero_alloc={ns_fast:>8.1} ns/round  speedup={speedup:>5.2}x"
            );
        }
    }
}

#[test]
fn narrow_zero_sa_unified_waterfill_publishes_trimmed_prefix_limits() {
    let batch = 64usize;
    let sa_ext_d = 10usize;
    let high = [0.98f32; 5];
    let conf_rows: Vec<&[f32]> = (0..batch).map(|_| &high[..]).collect();
    let conf = feedback_matrix(&conf_rows);
    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: sa_ext_d,
        rows: vec![None; batch],
    };
    let base_ceilings = vec![6usize; batch];
    let verify = sa_verify_graph(batch, 5, sa_ext_d, 256);
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let (sa_lens, prefix_limits) = rt.allocate_narrow_sa_plan(
        &merged,
        &base_ceilings,
        None,
        &verify,
        sa_ext_d,
        Some(&conf),
        None,
    );
    assert_eq!(sa_lens, vec![0u8; batch]);
    assert_eq!(prefix_limits, vec![4u8; batch]);
    assert!(prefix_limits.iter().map(|&v| usize::from(v)).sum::<usize>() <= verify.graph.packed);

    let buffers = SaExtensionBuffers {
        packed_drafts_va: 0x1000,
        drafts_va: 0x2000,
        lengths_va: 0x3000,
        prefix_limits_va: 0x4000,
        max_batch: batch,
        prop_depth: 5,
        ext_depth: sa_ext_d,
    };
    let owned_slot_gens: Vec<Option<(usize, u64)>> = (0..batch).map(|row| Some((row, 1))).collect();
    let mut updated = vec![1usize; batch];
    let mut uploaded = Vec::new();
    let mut captured_copies = Vec::new();
    let (total_rows, dirty_prefix) = rt
        .stage_and_upload_narrow_phase2_into(
            buffers,
            &merged,
            &base_ceilings,
            &sa_lens,
            &prefix_limits,
            &verify,
            sa_ext_d,
            &owned_slot_gens,
            &mut updated,
            |bytes, copies| {
                uploaded.extend_from_slice(bytes);
                captured_copies.extend_from_slice(copies);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(updated, vec![4usize; batch]);
    assert_eq!(total_rows, 256);
    assert_eq!(dirty_prefix, Some(batch * 4));
    assert_eq!(
        captured_copies,
        vec![(buffers.prefix_limits_va, 0, batch * 4)]
    );
    for chunk in uploaded.chunks_exact(4) {
        assert_eq!(i32::from_le_bytes(chunk.try_into().unwrap()), 4);
    }

    // A tight verifier whose packed capacity is below
    // `row_count + prop_width` (but still above `row_count`) must also run
    // unified waterfill and publish trimmed prefix limits: the earlier
    // `min_unified_cap` gate must not skip the zero-SA trim path.
    let tight_cap = batch + 5;
    assert!(tight_cap < batch + 6 && tight_cap > batch);
    let tight_verify = sa_verify_graph(batch, 5, sa_ext_d, tight_cap);
    let (tight_lens, tight_limits) = rt.allocate_narrow_sa_plan(
        &merged,
        &base_ceilings,
        None,
        &tight_verify,
        sa_ext_d,
        Some(&conf),
        None,
    );
    assert_eq!(tight_lens, vec![0u8; batch]);
    assert_eq!(tight_limits.len(), batch);
    assert!(tight_limits.iter().all(|&v| usize::from(v) <= 6));
    assert_eq!(
        tight_limits.iter().map(|&v| usize::from(v)).sum::<usize>(),
        tight_cap
    );
}

#[test]
fn wide_and_narrow_batched_mlp_match_single_lane_queries_bit_for_bit() {
    let n_lanes = 36usize;
    let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(n_lanes);
    let mut outs: Vec<Vec<u32>> = Vec::with_capacity(n_lanes);
    let mut raw_drafts: Vec<i32> = Vec::with_capacity(n_lanes * 5);

    let shared_base: Vec<u32> = (0..1_024u32).map(|i| 100 + (i % 80)).collect();
    for lane in 0..n_lanes {
        let mut p = match lane % 3 {
            0 => {
                let mut v = shared_base.clone();
                for k in 0..14u32 {
                    v.push(2_000 + (lane as u32 * 20) + k);
                }
                v
            }
            1 => {
                // Repeated motif with 2-token agreement then divergence.
                vec![
                    300,
                    301,
                    302,
                    303,
                    304,
                    400 + lane as u32,
                    401 + lane as u32,
                    500,
                    501,
                    999,
                    300,
                    301,
                    302,
                    303,
                    304,
                    400 + lane as u32,
                    401 + lane as u32,
                    600,
                    601,
                    998,
                ]
            }
            _ => (0..64u32).map(|k| 10 + ((k + lane as u32) % 30)).collect(),
        };
        if lane % 4 == 0 {
            // Add a unique hit sequence inside local tail.
            for k in 0..12u32 {
                p.push(3_000 + (lane as u32 * 16) + k);
            }
        }
        prompts.push(p);
        outs.push(vec![7u32, 8, 9]);
        let d: [i32; 5] = match lane % 5 {
            0 => [
                (2_000 + lane * 20) as i32,
                (2_001 + lane * 20) as i32,
                (2_002 + lane * 20) as i32,
                (2_003 + lane * 20) as i32,
                (2_004 + lane * 20) as i32,
            ],
            1 => [300, 301, 302, 303, 304],
            2 => [100, 101, 102, 103, 104],
            3 => [
                (3_000 + lane * 16) as i32,
                (3_001 + lane * 16) as i32,
                (3_002 + lane * 16) as i32,
                (3_003 + lane * 16) as i32,
                (3_004 + lane * 16) as i32,
            ],
            _ => [9_991, 9_992, 9_993, 9_994, 9_995],
        };
        raw_drafts.extend_from_slice(&d);
    }

    let views: Vec<SaLaneView<'_>> = (0..n_lanes)
        .map(|lane| SaLaneView {
            slot: lane,
            generation: (lane + 1) as u64,
            prompt_ids: &prompts[lane],
            out_ids: &outs[lane],
            base_ceiling: if lane % 9 == 0 { 4 } else { 6 }, // mix ineligible lanes
            legal_phase2_ceiling: if lane % 11 == 0 { 6 } else { 16 },
            mask_policy: match lane % 4 {
                0 => SaMaskPolicy::Unmasked,
                1 => SaMaskPolicy::AllOnesPlain,
                2 => SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 18,
                    stop_ids: &[],
                },
                _ => SaMaskPolicy::Forbidden,
            },
        })
        .collect();
    let conf_rows: Vec<[f32; 5]> = (0..n_lanes)
        .map(|l| [0.70 + (l % 5) as f32 * 0.05; 5])
        .collect();
    let conf_refs: Vec<&[f32]> = conf_rows.iter().map(|r| r.as_slice()).collect();
    let conf = feedback_matrix(&conf_refs);

    // 1. Wide: 36-lane batched MLP vs 36 independent single-lane calls.
    let mut rt_batch = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut preview_batch = SaMidpointPreview::default();
    rt_batch.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&conf),
        10_000,
        |_| SaTokenClass::PlainUtf8(2),
        &mut preview_batch,
    );
    assert!(preview_batch.any_sa_candidate);

    let mut rt_single = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut preview_one = SaMidpointPreview::default();
    for lane in 0..n_lanes {
        let one_conf = feedback_matrix(&[&conf_rows[lane]]);
        rt_single.build_midpoint_preview(
            &raw_drafts[lane * 5..(lane + 1) * 5],
            5,
            6,
            5,
            16,
            10,
            &views[lane..lane + 1],
            Some(&one_conf),
            10_000,
            |_| SaTokenClass::PlainUtf8(2),
            &mut preview_one,
        );
        assert_eq!(preview_batch.sa_tokens(lane), preview_one.sa_tokens(0));
        assert_eq!(preview_batch.sa_hazards[lane], preview_one.sa_hazards[0]);
        assert_eq!(
            preview_batch.sa_diverged_hazards[lane],
            preview_one.sa_diverged_hazards[0]
        );
        assert_eq!(
            preview_batch.sa_agree_lens[lane],
            preview_one.sa_agree_lens[0]
        );
        assert_eq!(
            preview_batch.sa_match_lens[lane],
            preview_one.sa_match_lens[0]
        );
        assert_eq!(
            preview_batch.sa_near_recency[lane],
            preview_one.sa_near_recency[0]
        );
        assert_eq!(
            preview_batch.preview_ceilings[lane],
            preview_one.preview_ceilings[0]
        );
        assert_eq!(
            preview_batch.split_lane_override(lane),
            preview_one.split_lane_override(0)
        );
    }

    // 2. Narrow: 20-lane owned batch MLP vs 20 independent single-lane calls.
    let owned_views: Vec<(usize, SaLaneView<'_>)> =
        views.iter().take(20).cloned().enumerate().collect();
    let mut nrt_batch = SaTailRuntime::new(SaTailConfig::for_test(true));
    let batch_rows = nrt_batch.extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &owned_views,
        10_000,
        |_| SaTokenClass::PlainUtf8(2),
    );
    let mut nrt_single = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut single_rows = Vec::new();
    for item in &owned_views {
        single_rows.extend(nrt_single.extract_narrow_owned_sa_rows(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            std::slice::from_ref(item),
            10_000,
            |_| SaTokenClass::PlainUtf8(2),
        ));
    }
    assert!(!batch_rows.is_empty());
    assert_eq!(batch_rows, single_rows);
}

#[test]
fn wide_unified_zero_sa_trimmed_prefix_limits_stay_within_packed_budget() {
    let batch = 64usize;
    let prompt: Vec<u32> = vec![
        100, 101, 102, 103, 104, 400, 401, 402, 403, 404, 405, 999, 100, 101, 102, 103, 104, 400,
        401, 402, 403, 404, 405, 998,
    ];
    let out = vec![1u32];
    let mut views = Vec::with_capacity(batch);
    let mut raw_drafts = Vec::with_capacity(batch * 5);
    for row in 0..batch {
        views.push(SaLaneView {
            slot: row,
            generation: (row + 1) as u64,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        });
        raw_drafts.extend_from_slice(&[100, 101, 102, 103, 104]);
    }
    let high = [0.98f32; 5];
    let conf_rows: Vec<&[f32]> = (0..batch).map(|_| &high[..]).collect();
    let conf = feedback_matrix(&conf_rows);
    let verify = sa_verify_graph(batch, 5, 10, 256);

    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&conf),
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    assert!(preview.have_confidence);

    let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
    assert_eq!(staged.triggered_lanes, 0);
    assert_eq!(staged.total_sa_tokens, 0);
    assert_eq!(staged.updated_prefix_limits, vec![4; batch]);
    assert_eq!(staged.plan.prefix_limits, staged.updated_prefix_limits);
    assert!(staged.plan.sa_extension_lengths.iter().all(|&len| len == 0));
    assert!(staged.updated_prefix_limits.iter().sum::<i32>() as usize <= verify.graph.packed);

    let mut ctrl = SplitDepthController::new();
    ctrl.sa_tail = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut staged_preview = SaMidpointPreview::default();
    ctrl.sa_tail.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&conf),
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut staged_preview,
    );
    let buffers = SaExtensionBuffers {
        drafts_va: 0x3000_0000,
        lengths_va: 0x2000_0000,
        prefix_limits_va: 0x1000_0000,
        packed_drafts_va: 0x4000_0000,
        max_batch: batch,
        prop_depth: 5,
        ext_depth: 10,
    };
    let mut plan = RoundPlan {
        named: verify.clone(),
        lengths: vec![Some(6); batch],
        submitted: (0..batch).collect(),
        total_rows: batch * 6,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    let mut uploaded = Vec::new();
    let mut copies = Vec::new();
    let dirty = ctrl
        .stage_and_upload_wide_sa_phase2_with(
            buffers,
            &verify,
            10,
            &staged_preview,
            &mut plan,
            |src, descs| {
                uploaded = src.to_vec();
                copies = descs.to_vec();
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(dirty, Some(batch * 4));
    assert_eq!(plan.lengths, vec![Some(4); batch]);
    assert_eq!(plan.total_rows, batch * 4);
    assert_eq!(plan.named.graph.drafts, 5);
    assert_eq!(copies, vec![(buffers.prefix_limits_va, 0, batch * 4)]);
    assert_eq!(uploaded.len(), batch * 4);
    for chunk in uploaded.chunks_exact(4) {
        assert_eq!(i32::from_le_bytes(chunk.try_into().unwrap()), 4);
    }
}

#[test]
fn preview_base_ceiling_clamps_to_legal_phase2_ceiling() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt: Vec<u32> = (100..116).collect();
    let out = vec![100u32];
    let views = [
        // Opaque row: base ceiling 6 exceeds its 4-token legal KV headroom.
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 4,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        // SA-eligible row keeps the full Phase-1 ceiling and extends.
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    let raw_drafts = [
        101i32, 102, 103, 104, 105, // row 0
        101, 102, 103, 104, 105, // row 1
    ];
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    assert_eq!(preview.base_ceilings, vec![4, 6]);
    assert_eq!(preview.phase2_ceilings, vec![4, 16]);
    assert_eq!(preview.preview_ceilings, vec![4, 16]);

    let verify = sa_verify_graph(2, 5, 10, 64);
    let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
    assert_eq!(staged.updated_prefix_limits[0], 4);
    assert_eq!(staged.plan.prefix_limits[0], 4);
    assert_eq!(staged.updated_prefix_limits[1], 16);
}
