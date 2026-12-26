use super::*;
use crate::mtp_serve::split_depth::fast_min_cal;
use crate::mtp_serve::ServingLane;
use crate::mtp_width::WidthReason;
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

fn make_serving_lane(
    generation: i64,
    consumed: usize,
    max_new_tokens: usize,
    context_tokens: usize,
) -> ServingLane {
    let record = ember_core::mtp::Record {
        generation,
        sequence: 1,
        consumed: consumed as i64,
        generated: 1,
        sampled: 10,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: consumed as i64,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(8, &[10]),
    };
    ServingLane::from_admission_record(
        &record,
        generation,
        consumed,
        10,
        max_new_tokens,
        context_tokens,
        vec![999],
        ember_core::mtp::EosPolicy::default(),
        1000,
        false,
        false,
    )
    .expect("valid admission record")
}

fn test_buffers() -> SaExtensionBuffers {
    SaExtensionBuffers {
        drafts_va: 0x3000_0000,
        lengths_va: 0x2000_0000,
        prefix_limits_va: 0x1000_0000,
        packed_drafts_va: 0x4000_0000,
        max_batch: 8,
        prop_depth: 5,
        ext_depth: 10,
    }
}

#[test]
fn geometric_dspark_hazard_matches_exact_chain_product() {
    let conf = [0.95f32, 0.90, 0.85, 0.80, 0.92];
    let h = SaTailRuntime::geometric_dspark_hazard(Some(&conf), 5);
    let prod: f64 = conf.iter().map(|&c| f64::from(c)).product();
    assert!(
        (h.powi(5) - prod).abs() < 1e-6,
        "h^5={} vs prod={prod}",
        h.powi(5)
    );
    assert_eq!(
        SaTailRuntime::geometric_dspark_hazard(Some(&[0.0; 5]), 5),
        SA_HAZARD_MIN
    );
}

#[test]
fn preview_phase2_h2d_layout_kv_clamping_and_commit_accounting() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt: Vec<u32> = (100..116).collect();
    let out = vec![100u32];

    // Lane 0: 2 KV pages * 24 tokens = 48 capacity, 17 consumed -> 31 headroom -> full 16.
    // Lane 1: 1 KV page * 24 tokens = 24 capacity, 17 consumed -> 7 headroom -> prop(6)+1 SA max!
    // Lane 2: Active constrained DSML mask -> must be excluded fail-closed (0 SA tokens).
    let lane0 = make_serving_lane(7, 17, 100, 4096);
    let lane1 = make_serving_lane(8, 17, 100, 4096);
    let lane2 = make_serving_lane(9, 17, 100, 4096);
    let c0 = SaTailRuntime::legal_phase2_ceiling(&lane0, 2, 24, 16);
    let c1 = SaTailRuntime::legal_phase2_ceiling(&lane1, 1, 24, 16);
    let c2 = SaTailRuntime::legal_phase2_ceiling(&lane2, 2, 24, 16);
    assert_eq!((c0, c1, c2), (16, 7, 16));

    let views = [
        SaLaneView {
            slot: 0,
            generation: 7,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: c0,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 8,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: c1,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 2,
            generation: 9,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: c2,
            mask_policy: SaMaskPolicy::Forbidden,
        },
    ];

    // Phase-1 DSpark drafts predict [101..106] for all 3 lanes.
    let raw_drafts = [
        101i32, 102, 103, 104, 105, // row 0
        101, 102, 103, 104, 105, // row 1
        101, 102, 103, 104, 105, // row 2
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
    assert_eq!(preview.phase2_ceilings, vec![16, 7, 6]);
    assert_eq!(preview.preview_ceilings, vec![16, 7, 6]);

    let verify = sa_verify_graph(4, 5, 10, 64);
    let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
    assert_eq!(staged.triggered_lanes, 2);
    assert_eq!(staged.total_sa_tokens, 11);
    assert_eq!(staged.plan.sa_extension_lengths, vec![10, 1, 0]);
    assert_eq!(staged.updated_prefix_limits, vec![16, 7, 6]);
    assert_eq!(
        &staged.plan.sa_extension_drafts[0..10],
        &[106, 107, 108, 109, 110, 111, 112, 113, 114, 115]
    );
    assert_eq!(staged.plan.sa_extension_drafts[10], 106);
    assert_eq!(staged.plan.sa_extension_drafts[11], -1);
    assert_eq!(&staged.plan.sa_extension_drafts[20..30], &[-1; 10]);

    // Verify H2D upload packing, ascending VA order, and verify_plan length update.
    let buffers = test_buffers();
    let mut verify_plan = RoundPlan {
        named: verify.clone(),
        lengths: vec![Some(6), Some(6), Some(6)],
        submitted: vec![0, 1, 2],
        total_rows: 18,
        width_reason: Some(WidthReason::StartWide),
        probe: false,
        ledger_decision: None,
    };
    let mut captured: Vec<(u64, Vec<i32>)> = Vec::new();
    let dirty_prefix_bytes = rt
        .upload_and_arm_phase2_with(
            buffers,
            &verify,
            10,
            &staged,
            &preview,
            &mut verify_plan,
            |src, copies| {
                assert!(
                    copies.windows(2).all(|w| w[0].0 < w[1].0),
                    "copies must be sorted ascending by VA: {copies:?}"
                );
                for &(va, off, len) in copies.iter() {
                    let words: Vec<i32> = src[off..off + len]
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    captured.push((va, words));
                }
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(dirty_prefix_bytes, Some(12));
    assert_eq!(verify_plan.lengths, vec![Some(16), Some(7), Some(6)]);
    assert_eq!(verify_plan.total_rows, 29);
    assert_eq!(verify_plan.named.graph.drafts, 15);
    assert_eq!(verify_plan.named.graph.lane_limit(), 16);
    assert_eq!(rt.dirty_sa_rows(), 3);
    assert_eq!(captured[0], (buffers.prefix_limits_va, vec![16, 7, 6]));
    assert_eq!(captured[1], (buffers.lengths_va, vec![10, 1, 0]));
    assert_eq!(captured[2].0, buffers.drafts_va);
    assert_eq!(captured[2].1.len(), 30);

    // Observe commit: lane 0 accepted 12 drafts (5 DSpark + 7 SA!), lane 1 accepted 6 (5 + 1 SA),
    // lane 2 accepted 3 (DSpark only, 0 SA).
    let out0_after: Vec<u32> = (100..113).collect();
    let out1_after: Vec<u32> = (100..107).collect();
    let out2_after: Vec<u32> = (100..104).collect();
    let stats = rt
        .observe_commit(&[
            SaCommitLane {
                slot: 0,
                generation: 7,
                submission_row: Some(0),
                prompt_ids: &prompt,
                out_ids: &out0_after,
                verified_drafts: 15,
                accepted: 12,
                committed: true,
                finished_or_refused: false,
            },
            SaCommitLane {
                slot: 1,
                generation: 8,
                submission_row: Some(1),
                prompt_ids: &prompt,
                out_ids: &out1_after,
                verified_drafts: 6,
                accepted: 6,
                committed: true,
                finished_or_refused: true,
            },
            SaCommitLane {
                slot: 2,
                generation: 9,
                submission_row: Some(2),
                prompt_ids: &prompt,
                out_ids: &out2_after,
                verified_drafts: 5,
                accepted: 3,
                committed: true,
                finished_or_refused: false,
            },
        ])
        .expect("armed SA round must return commit stats");
    assert_eq!(stats.rounds, 1);
    assert_eq!(stats.triggered_lanes, 2);
    assert_eq!(stats.draft_tokens, 11);
    assert_eq!(stats.accepted_tokens, 8); // 7 + 1 + 0
    assert_eq!(stats.h2d_bytes, (30 + 3 + 3) * 4);

    // Zeroing dirty SA lengths after an active round zeroes exactly 3 rows,
    // and a second call uploads 0 bytes.
    let mut zero_calls = 0usize;
    let z1 = rt
        .zero_dirty_sa_lengths_with(buffers, |src, copies| {
            zero_calls += 1;
            assert_eq!(copies, &[(buffers.lengths_va, 0, 12)]);
            assert_eq!(src, &[0u8; 12]);
            Ok(())
        })
        .unwrap();
    assert_eq!(z1, 12);
    assert_eq!(rt.dirty_sa_rows(), 0);
    let z2 = rt
        .zero_dirty_sa_lengths_with(buffers, |_, _| {
            zero_calls += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(z2, 0);
    assert_eq!(zero_calls, 1);

    // Slot reuse with a new generation must NOT leak prior request's prompt.
    let fresh_prompt = vec![500u32, 501, 502];
    let fresh_out = vec![503u32];
    let fresh_views = [SaLaneView {
        slot: 0,
        generation: 99,
        prompt_ids: &fresh_prompt,
        out_ids: &fresh_out,
        base_ceiling: 6,
        legal_phase2_ceiling: 16,
        mask_policy: SaMaskPolicy::Unmasked,
    }];
    let mut fresh_preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts[..5],
        5,
        6,
        5,
        16,
        10,
        &fresh_views,
        None,
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut fresh_preview,
    );
    assert!(!fresh_preview.any_sa_candidate);
}

#[test]
fn disabled_config_suppresses_all_sa_extensions_and_respects_max_ext_override() {
    let off = SaTailConfig::for_test(false);
    assert_eq!(off.effective_ext_depth(10), 0);

    let capped = SaTailConfig {
        enabled: true,
        min_match_len: 3,
        max_ext_override: 4,
    };
    assert_eq!(capped.effective_ext_depth(10), 4);
    assert_eq!(capped.effective_ext_depth(2), 2);
}

#[test]
fn sa_extended_verify_commits_more_than_dspark_drafts_via_run_wave_with_split_reuse() {
    // End-to-end proof that `packed-verify2x16-drafts5-tokens32` commits
    // 12 emitted tokens (1 pending + 5 DSpark + 6 SA tail drafts = 11
    // offered drafts) once `upload_and_arm_phase2_with` widens `exec_plan`
    // without tripping `RoundFault::Offered` or `validate_plan` refusals.
    let proposal = NamedSpecGraph {
        name: "packed-proposal2x6-drafts5".into(),
        graph: SpecGraph {
            batch: 2,
            drafts: 5,
            width: 6,
            packed: 2,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 6,
        draft_cursor_lag: Some(0),
    };
    let verify = sa_verify_graph(2, 5, 10, 32);
    assert_eq!(verify.sa_extension_depth_for(&proposal), 10);
    assert_eq!(verify.graph.drafts, 5);
    let armed_graph = verify.graph.with_sa_extension_depth(10);
    assert_eq!(armed_graph.drafts, 15);
    assert_eq!(armed_graph.lane_limit(), 16);

    let mut lanes = [
        make_serving_lane(7, 17, 100, 4096),
        make_serving_lane(8, 17, 100, 4096),
    ];
    let initial_plan = RoundPlan {
        named: verify.clone(),
        lengths: vec![Some(6), Some(6)],
        submitted: vec![0, 1],
        total_rows: 12,
        width_reason: Some(WidthReason::StartWide),
        probe: false,
        ledger_decision: None,
    };
    let layout = ember_core::completion::RecordLayout::from_shape(&[2, 4, 32])
        .expect("16+16 ABI-6 completion layout");
    let mut table = vec![0u8; layout.table_bytes()];
    let mut pending = Vec::new();
    let (commits, _, executed) = crate::mtp_batch::run_wave_with_split_reuse(
        &mut lanes,
        &[0, 1],
        &initial_plan,
        &mut table,
        &mut pending,
        |seed, _wave_lanes, table_buf, pending_buf| {
            // Simulate Phase-2 SA staging (`upload_and_arm_phase2_with`)
            // raising lane 0 ceiling 6 -> 12 and arming SA commit depth.
            let mut exec_plan = seed.clone();
            exec_plan.lengths = vec![Some(12), Some(6)];
            exec_plan.total_rows = 18;
            exec_plan.named.graph = exec_plan.named.graph.with_sa_extension_depth(10);

            // Write completion row for slot 0: 12 emitted (11 offered, 11 accepted, width 16).
            let tok0: Vec<i64> = (101..113).collect();
            let mut row0 = vec![0i64; 32];
            row0[0] = 7; // generation
            row0[1] = 2; // sequence
            row0[2] = 17 + 12; // consumed
            row0[3] = 1 + 12; // generated
            row0[4] = 112; // sampled
            row0[5] = 1; // running
            row0[6] = 0; // error
            row0[8] = 12; // emitted
            row0[9] = 11; // offered (5 DSpark + 6 SA!)
            row0[10] = 11; // accepted
            row0[11] = 0; // copy_mask
            row0[12] = -1; // reserved
            row0[13] = 17 + 12; // draft_cursor (lag 0)
            row0[15] = 16; // width
            let padded0 = ember_core::mtp::padded_tokens(16, &tok0);
            row0[16..32].copy_from_slice(&padded0);

            // Write completion row for slot 1: 4 emitted (5 offered, 3 accepted, width 16).
            let tok1: Vec<i64> = vec![201, 202, 203, 204];
            let mut row1 = vec![0i64; 32];
            row1[0] = 8;
            row1[1] = 2;
            row1[2] = 17 + 4;
            row1[3] = 1 + 4;
            row1[4] = 204;
            row1[5] = 1;
            row1[8] = 4;
            row1[9] = 5;
            row1[10] = 3;
            row1[12] = -1;
            row1[13] = 17 + 4;
            row1[15] = 16;
            let padded1 = ember_core::mtp::padded_tokens(16, &tok1);
            row1[16..32].copy_from_slice(&padded1);

            let write_row = |dst: &mut [u8], slot: usize, words: &[i64]| {
                let base = slot * layout.row_bytes();
                for (i, w) in words.iter().enumerate() {
                    dst[base + i * 8..base + (i + 1) * 8].copy_from_slice(&w.to_le_bytes());
                }
            };
            write_row(table_buf, 0, &row0);
            write_row(table_buf, 1, &row1);
            pending_buf.clear();
            pending_buf.extend_from_slice(&[112, 204]);
            Ok((layout, 0, exec_plan))
        },
    )
    .expect("SA-extended wave must validate and commit cleanly");

    assert_eq!(executed.lengths, vec![Some(12), Some(6)]);
    match &commits[0] {
        crate::mtp_batch::LaneCommit::Committed(out) => {
            assert_eq!(out.publish.offered, 11);
            assert_eq!(out.publish.accepted, 11);
            assert_eq!(out.publish.published.len(), 12);
        }
        other => panic!("expected lane 0 committed, got {other:?}"),
    }
    match &commits[1] {
        crate::mtp_batch::LaneCommit::Committed(out) => {
            assert_eq!(out.publish.offered, 5);
            assert_eq!(out.publish.accepted, 3);
            assert_eq!(out.publish.published.len(), 4);
        }
        other => panic!("expected lane 1 committed, got {other:?}"),
    }
}

#[test]
fn signed_sa_depth_above_hybrid_ceiling_restrides_and_uploads_without_panic() {
    // Signed D=5, E=11 (`W=17`) exceeds `MAX_HYBRID_TOTAL_DRAFTS` (15 ->
    // `HybridSpecConfig::effective_tail_ext() == 10`). `build_phase2_plan`
    // must re-stride `[row_count, 10]` to physical `[row_count, 11]`
    // padded with `-1`, and `upload_and_arm_phase2_with` must upload
    // `row_count * 11` words without panicking.
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt: Vec<u32> = (100..120).collect();
    let out = vec![100u32];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 11,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 17,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 12,
            prompt_ids: &prompt,
            out_ids: &out,
            base_ceiling: 6,
            legal_phase2_ceiling: 17,
            mask_policy: SaMaskPolicy::Forbidden,
        },
    ];
    let raw_drafts = [101i32, 102, 103, 104, 105, 101, 102, 103, 104, 105];
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        17,
        11,
        &views,
        None,
        1000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    // Preview is clamped to `prop_width (6) + effective_tail_ext (10) = 16`.
    assert_eq!(preview.preview_ceilings, vec![16, 6]);

    let verify = sa_verify_graph(2, 5, 11, 34);
    let staged = rt.build_phase2_plan(&preview, &verify, 11, None);
    assert_eq!(staged.triggered_lanes, 1);
    assert_eq!(staged.total_sa_tokens, 10);
    assert_eq!(staged.plan.sa_extension_lengths, vec![10, 0]);
    assert_eq!(staged.plan.sa_extension_drafts.len(), 22);
    assert_eq!(
        &staged.plan.sa_extension_drafts[0..11],
        &[106, 107, 108, 109, 110, 111, 112, 113, 114, 115, -1]
    );
    assert_eq!(&staged.plan.sa_extension_drafts[11..22], &[-1; 11]);

    let mut buffers = test_buffers();
    buffers.ext_depth = 11;
    let mut verify_plan = RoundPlan {
        named: verify.clone(),
        lengths: vec![Some(6), Some(6)],
        submitted: vec![0, 1],
        total_rows: 12,
        width_reason: Some(WidthReason::StartWide),
        probe: false,
        ledger_decision: None,
    };
    let mut uploaded_draft_words = Vec::new();
    let dirty_prefix_bytes = rt
        .upload_and_arm_phase2_with(
            buffers,
            &verify,
            11,
            &staged,
            &preview,
            &mut verify_plan,
            |src, copies| {
                for &(va, off, len) in copies.iter() {
                    if va == buffers.drafts_va {
                        uploaded_draft_words = src[off..off + len]
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                    }
                }
                Ok(())
            },
        )
        .expect("E=11 upload must re-stride and succeed without panic");
    assert_eq!(dirty_prefix_bytes, Some(8));
    assert_eq!(uploaded_draft_words.len(), 22);
    assert_eq!(uploaded_draft_words[10], -1);
    assert_eq!(verify_plan.lengths, vec![Some(16), Some(6)]);
    assert_eq!(verify_plan.named.graph.drafts, 16);
}

#[test]
fn non_sa_split_verify_with_width_above_drafts_plus_one_keeps_strict_commit_bound() {
    // Synthetic standard split pair (`packed-proposal4x7-drafts5` /
    // `packed-verify4x7-drafts5-tokens8`): both have W=7, D=5, so
    // `sa_extension_depth_for == 0` and commit/validation bounds remain
    // `drafts = 5, lane_limit = 6` (not widened to 7).
    let proposal = NamedSpecGraph {
        name: "packed-proposal4x7-drafts5".into(),
        graph: SpecGraph {
            batch: 4,
            drafts: 5,
            width: 7,
            packed: 4,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 7,
        draft_cursor_lag: Some(0),
    };
    let verify = NamedSpecGraph {
        name: "packed-verify4x7-drafts5-tokens8".into(),
        graph: SpecGraph {
            batch: 4,
            drafts: 5,
            width: 7,
            packed: 8,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 7,
        draft_cursor_lag: Some(0),
    };
    assert_eq!(verify.sa_extension_depth_for(&proposal), 0);

    let mut lanes = [make_serving_lane(7, 17, 100, 4096)];
    let bogus_plan = RoundPlan {
        named: verify,
        lengths: vec![Some(7)],
        submitted: vec![0],
        total_rows: 7,
        width_reason: Some(WidthReason::StartWide),
        probe: false,
        ledger_decision: None,
    };
    let mut table = Vec::new();
    let mut pending = Vec::new();
    let err = crate::mtp_batch::run_wave_with_split_reuse(
        &mut lanes,
        &[0],
        &bogus_plan,
        &mut table,
        &mut pending,
        |_, _, _, _| unreachable!("validate_plan must refuse length=7 before launch"),
    )
    .expect_err("non-SA 4x7-drafts5 must refuse planned length 7 past lane_limit 6");
    assert!(
        err.to_string().contains("lane limit"),
        "expected lane limit refusal, got: {err}"
    );
}

#[test]
fn narrow_multi_rank_sa_extract_merge_allocate_and_upload_are_bit_identical_across_ranks() {
    // 4 independent TP4 ranks: Rank 0 owns row 0 (matches 8 SA tokens),
    // Rank 2 owns row 1 (matches 6 SA tokens), Ranks 1 & 3 are followers.
    let mut rts: Vec<SaTailRuntime> = (0..4)
        .map(|_| SaTailRuntime::new(SaTailConfig::for_test(true)))
        .collect();
    let prompt0: Vec<u32> = (100..130).collect();
    let prompt2: Vec<u32> = (300..325).collect();
    // Phase-1 DSpark drafts (5 tokens/row) matching into prompt0[10..15] -> 115..123 (8+ toks)
    // and prompt2[5..10] -> 310..316 (6+ toks).
    let raw_drafts: Vec<i32> = vec![
        110, 111, 112, 113, 114, // row 0 (owned by rank 0)
        305, 306, 307, 308, 309, // row 1 (owned by rank 2)
    ];

    let view0 = SaLaneView {
        slot: 0,
        generation: 1,
        prompt_ids: &prompt0,
        out_ids: &[],
        base_ceiling: 6,
        legal_phase2_ceiling: 14, // allows 8 SA tokens
        mask_policy: SaMaskPolicy::Unmasked,
    };
    let view2 = SaLaneView {
        slot: 1,
        generation: 2,
        prompt_ids: &prompt2,
        out_ids: &[],
        base_ceiling: 6,
        legal_phase2_ceiling: 12, // allows 6 SA tokens
        mask_policy: SaMaskPolicy::Unmasked,
    };

    let owned0 = rts[0].extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &[(0, view0)],
        4096,
        |_| SaTokenClass::PlainUtf8(1),
    );
    let owned1 =
        rts[1].extract_narrow_owned_sa_rows(&raw_drafts, 5, 6, 5, 16, 10, &[], 4096, |_| {
            SaTokenClass::PlainUtf8(1)
        });
    let owned2 = rts[2].extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &[(1, view2)],
        4096,
        |_| SaTokenClass::PlainUtf8(1),
    );
    let owned3 =
        rts[3].extract_narrow_owned_sa_rows(&raw_drafts, 5, 6, 5, 16, 10, &[], 4096, |_| {
            SaTokenClass::PlainUtf8(1)
        });

    assert_eq!(owned0.len(), 1);
    assert_eq!(owned0[0].row_idx, 0);
    assert_eq!(
        owned0[0].sa_tokens,
        vec![115, 116, 117, 118, 119, 120, 121, 122]
    );
    assert!(owned1.is_empty() && owned3.is_empty());
    assert_eq!(owned2.len(), 1);
    assert_eq!(owned2[0].row_idx, 1);
    assert_eq!(owned2[0].sa_tokens, vec![310, 311, 312, 313, 314, 315]);

    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 10,
        rows: vec![Some(owned0[0].clone()), Some(owned2[0].clone())],
    };
    let base_ceilings = [6usize, 6usize];

    // Leader preview raises SplitLaneInput ceilings from 6 to 14 & 12.
    let mut preview = SaMidpointPreview::default();
    rts[0].build_narrow_preview_for_leader(&merged, &base_ceilings, 6, 16, None, &mut preview);
    assert!(preview.any_sa_candidate);
    assert_eq!(preview.preview_ceilings, vec![14, 12]);
    let mut split_inputs = [
        SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 6,
            confidence: &[0.9; 5],
        },
        SplitLaneInput {
            slot: 1,
            generation: 2,
            ceiling: 6,
            confidence: &[0.9; 5],
        },
    ];
    SaTailRuntime::apply_preview_to_split_inputs(&preview, &mut split_inputs);
    assert_eq!(split_inputs[0].ceiling, 14);
    assert_eq!(split_inputs[1].ceiling, 12);

    // Tight budget P=20 allocates 8 spare tokens across the 2 rows; full P=32 grants all 14.
    let tight_verify = sa_verify_graph(2, 5, 10, 20);
    let tight_lens =
        rts[0].allocate_narrow_sa_lengths(&merged, &base_ceilings, &tight_verify, 10, None);
    assert_eq!(tight_lens.iter().map(|&v| usize::from(v)).sum::<usize>(), 8);

    let full_verify = sa_verify_graph(2, 5, 10, 32);
    let full_lens =
        rts[0].allocate_narrow_sa_lengths(&merged, &base_ceilings, &full_verify, 10, None);
    assert_eq!(full_lens, vec![8, 6]);

    let buffers = SaExtensionBuffers {
        packed_drafts_va: 0x1000,
        drafts_va: 0x2000,
        lengths_va: 0x3000,
        prefix_limits_va: 0x4000,
        max_batch: 32,
        prop_depth: 5,
        ext_depth: 10,
    };

    // Every rank uploads the exact same H2D byte buffer and copy descriptors.
    let mut rank_payloads: Vec<(Vec<u8>, Vec<(u64, usize, usize)>, NarrowSaUploadOutcome)> =
        Vec::new();
    for (rank, rt) in rts.iter_mut().enumerate() {
        let owned_slot_gens = [
            (rank == 0).then_some((0usize, 1u64)),
            (rank == 2).then_some((1usize, 2u64)),
        ];
        let mut captured_bytes = Vec::new();
        let mut captured_copies = Vec::new();
        let outcome = rt
            .stage_and_upload_narrow_phase2_with(
                buffers,
                &merged,
                &base_ceilings,
                &full_lens,
                &full_verify,
                10,
                &owned_slot_gens,
                |src, copies| {
                    captured_bytes.extend_from_slice(src);
                    captured_copies.extend_from_slice(copies);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(outcome.updated_prefix_limits, vec![14, 12]);
        assert_eq!(outcome.total_rows, 26);
        assert_eq!(outcome.dirty_prefix_bytes, Some(8));
        assert_eq!(rt.dirty_sa_rows(), 2);
        rank_payloads.push((captured_bytes, captured_copies, outcome));
    }
    for rank in 1..4 {
        assert_eq!(
            rank_payloads[rank].0, rank_payloads[0].0,
            "rank {rank} H2D SA payload diverged from rank 0"
        );
        assert_eq!(
            rank_payloads[rank].1, rank_payloads[0].1,
            "rank {rank} H2D SA copy descriptors diverged from rank 0"
        );
    }

    // Owned post-commit accounting records SA accepted tokens cleanly on Rank 0.
    let stats0 = rts[0]
        .observe_commit(&[SaCommitLane {
            submission_row: Some(0),
            slot: 0,
            generation: 1,
            prompt_ids: &prompt0,
            out_ids: &[110, 111, 112, 113, 114, 115, 116, 117, 118],
            verified_drafts: 13,
            committed: true,
            accepted: 9,
            finished_or_refused: false,
        }])
        .expect("armed Narrow SA round must report commit stats");
    assert_eq!(stats0.rounds, 1);
    assert_eq!(stats0.triggered_lanes, 2);
    assert_eq!(stats0.draft_tokens, 14);
    assert_eq!(stats0.accepted_tokens, 4);
}

#[test]
fn cached_phase2_plan_matches_plan_phase2_sa_extensions_bit_for_bit() {
    use crate::dp_ep_spec_policy::hybrid::{
        plan_phase2_sa_extensions, HybridLaneInput, HybridSpecConfig,
    };

    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt0: Vec<u32> = (100..140).collect();
    let prompt1: Vec<u32> = (200..240).collect();
    let prompt2: Vec<u32> = (300..320).collect();
    let out0: Vec<u32> = vec![101, 102, 103, 104, 105, 106, 107, 108, 109];
    let out1: Vec<u32> = vec![201, 202, 203, 204, 205];
    let out2: Vec<u32> = vec![301, 302];

    // Lane 0: 10-token match; Lane 1: 6-token match; Lane 2: mask_allows_sa=false.
    let raw_drafts: Vec<i32> = vec![
        110, 111, 112, 113, 114, // lane 0 -> matches 115..125 (10 tokens)
        229, 230, 231, 232, 233, // lane 1 -> matches 234..240 (6 tokens)
        305, 306, 307, 308, 309, // lane 2 -> masked out
    ];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 11,
            prompt_ids: &prompt0,
            out_ids: &out0,
            base_ceiling: 6,
            legal_phase2_ceiling: 17,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 22,
            prompt_ids: &prompt1,
            out_ids: &out1,
            base_ceiling: 6,
            legal_phase2_ceiling: 14,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 2,
            generation: 33,
            prompt_ids: &prompt2,
            out_ids: &out2,
            base_ceiling: 6,
            legal_phase2_ceiling: 17,
            mask_policy: SaMaskPolicy::Forbidden,
        },
    ];

    // Test tight budget (P=22), partial budget (P=28), full budget (P=48),
    // and over-depth signed E=11 (`W=17`) re-striding against reference
    // `plan_phase2_sa_extensions`.
    for (sa_ext_depth, verify_width, packed_budget) in [
        (10usize, 16usize, 22usize),
        (10, 16, 28),
        (10, 16, 48),
        (11, 17, 48),
    ] {
        let mut preview = SaMidpointPreview::default();
        rt.build_midpoint_preview(
            &raw_drafts,
            5,
            6,
            5,
            verify_width,
            sa_ext_depth,
            &views,
            None,
            1000,
            |_| SaTokenClass::PlainUtf8(1),
            &mut preview,
        );
        let verify = sa_verify_graph(3, 5, sa_ext_depth, packed_budget);
        let cached_staged = rt.build_phase2_plan(&preview, &verify, sa_ext_depth, None);

        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: sa_ext_depth,
            min_match_len: rt.config.min_match_len,
            ..HybridSpecConfig::default()
        };
        let ref_inputs = [
            HybridLaneInput {
                slot: 0,
                generation: 11,
                dspark_drafts: &[110, 111, 112, 113, 114],
                dspark_hazard: preview.dspark_hazards[0],
                token_ceiling: 17usize.min(verify_width),
            },
            HybridLaneInput {
                slot: 1,
                generation: 22,
                dspark_drafts: &[229, 230, 231, 232, 233],
                dspark_hazard: preview.dspark_hazards[1],
                token_ceiling: 14usize.min(verify_width),
            },
            HybridLaneInput {
                slot: 2,
                generation: 33,
                dspark_drafts: &[305, 306, 307, 308, 309],
                dspark_hazard: preview.dspark_hazards[2],
                token_ceiling: 17usize.min(verify_width),
            },
        ];
        let ref_plan = plan_phase2_sa_extensions(
            &rt.table,
            &ref_inputs,
            packed_budget,
            cfg,
            |row, _pos, _tok| row != 2,
        );

        assert_eq!(
            cached_staged.plan.sa_extension_lengths,
            ref_plan.sa_extension_lengths
        );
        assert_eq!(cached_staged.plan.prefix_limits, ref_plan.prefix_limits);
        assert_eq!(cached_staged.total_sa_tokens, ref_plan.total_sa_tokens);
        assert_eq!(cached_staged.triggered_lanes, ref_plan.triggered_lanes);
        assert_eq!(
            cached_staged.plan.sa_extension_drafts.len(),
            3 * sa_ext_depth
        );
        let eff = cfg.effective_tail_ext();
        for row in 0..3 {
            for j in 0..sa_ext_depth {
                let expected = if j < eff {
                    ref_plan.sa_extension_drafts[row * eff + j]
                } else {
                    -1
                };
                assert_eq!(
                    cached_staged.plan.sa_extension_drafts[row * sa_ext_depth + j],
                    expected,
                    "mismatch at sa_ext_depth={sa_ext_depth} budget={packed_budget} row={row} j={j}"
                );
            }
        }
    }
}

#[test]
fn narrow_phase2_early_return_zeroes_stale_dirty_sa_lengths() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt: Vec<u32> = (100..130).collect();
    let out: Vec<u32> = vec![101, 102, 103, 104, 105];
    let raw_drafts = [110i32, 111, 112, 113, 114];
    let view = SaLaneView {
        slot: 0,
        generation: 1,
        prompt_ids: &prompt,
        out_ids: &out,
        base_ceiling: 6,
        legal_phase2_ceiling: 16,
        mask_policy: SaMaskPolicy::Unmasked,
    };
    let owned =
        rt.extract_narrow_owned_sa_rows(&raw_drafts, 5, 6, 5, 16, 10, &[(0, view)], 4096, |_| {
            SaTokenClass::PlainUtf8(1)
        });
    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 10,
        rows: vec![Some(owned[0].clone())],
    };
    let verify = sa_verify_graph(1, 5, 10, 16);
    let buffers = SaExtensionBuffers {
        packed_drafts_va: 0x1000,
        drafts_va: 0x2000,
        lengths_va: 0x3000,
        prefix_limits_va: 0x4000,
        max_batch: 32,
        prop_depth: 5,
        ext_depth: 10,
    };

    // Round 1 arms SA and dirties 1 row of `sa_extension_lengths`.
    let out1 = rt
        .stage_and_upload_narrow_phase2_with(
            buffers,
            &merged,
            &[6],
            &[8],
            &verify,
            10,
            &[Some((0, 1))],
            |_, _| Ok(()),
        )
        .unwrap();
    assert_eq!(out1.updated_prefix_limits, vec![14]);
    assert_eq!(out1.total_rows, 14);
    assert_eq!(rt.dirty_sa_rows(), 1);

    // Round 2 has `sa_tokens_added == 0` (early return) while `dirty_sa_rows`
    // is still non-zero; it must zero the stale device lengths before returning.
    let mut zero_copies = Vec::new();
    let out2 = rt
        .stage_and_upload_narrow_phase2_with(
            buffers,
            &merged,
            &[6],
            &[0],
            &verify,
            10,
            &[Some((0, 1))],
            |src, copies| {
                assert_eq!(src, &[0u8; 4]);
                zero_copies.extend_from_slice(copies);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(out2.updated_prefix_limits, vec![6]);
    assert_eq!(out2.total_rows, 6);
    assert_eq!(out2.dirty_prefix_bytes, None);
    assert_eq!(zero_copies, vec![(buffers.lengths_va, 0, 4)]);
    assert_eq!(rt.dirty_sa_rows(), 0);
}

#[test]
fn masked_and_finished_lanes_skip_unnecessary_automaton_seeding() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt: Vec<u32> = (100..160).collect();
    let out: Vec<u32> = vec![101, 102, 103];
    let raw_drafts = [110i32, 111, 112, 113, 114];
    let masked_view = SaLaneView {
        slot: 0,
        generation: 5,
        prompt_ids: &prompt,
        out_ids: &out,
        base_ceiling: 6,
        legal_phase2_ceiling: 16,
        mask_policy: SaMaskPolicy::Forbidden,
    };

    // Neither Wide preview nor Narrow extraction should build a suffix automaton
    // for a masked-out lane.
    let mut preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &[masked_view],
        None,
        4096,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(!preview.any_sa_candidate);
    assert!(rt.table.get(0, 5).is_none());

    let owned = rt.extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &[(0, masked_view)],
        4096,
        |_| SaTokenClass::PlainUtf8(1),
    );
    assert!(owned.is_empty());
    assert!(rt.table.get(0, 5).is_none());

    // Similarly, `observe_commit` on a finished unsynced lane without an
    // armed SA offer must not wastefully construct an automaton just to
    // discard it.
    rt.observe_commit(&[SaCommitLane {
        slot: 0,
        generation: 5,
        submission_row: Some(0),
        prompt_ids: &prompt,
        out_ids: &out,
        verified_drafts: 5,
        accepted: 2,
        committed: true,
        finished_or_refused: true,
    }]);
    assert!(rt.table.get(0, 5).is_none());
}

#[test]
fn sa_tail_runtime_shares_prefix_cache_across_wide_and_narrow_siblings_and_turn2() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut repo_prompt: Vec<u32> = (0..2048u32).map(|i| 10_000 + i).collect();
    for k in 0..16u32 {
        repo_prompt[900 + k as usize] = 40_000 + k;
    }
    let mut turn2_prompt = repo_prompt.clone();
    for k in 0..128u32 {
        turn2_prompt.push(60_000 + k);
    }
    let raw_drafts: Vec<i32> = vec![
        40_000, 40_001, 40_002, 40_003, 40_004, // row 0 -> shared repo match
        40_000, 40_001, 40_002, 40_003, 40_004, // row 1 -> sibling Turn-1 hit
        60_020, 60_021, 60_022, 60_023, 60_024, // row 2 -> Turn-2 delta match
    ];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &repo_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &repo_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 2,
            generation: 3,
            prompt_ids: &turn2_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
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
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    let want_shared: Vec<u32> = (40_005..40_015).collect();
    let want_delta: Vec<u32> = (60_025..60_035).collect();
    assert_eq!(preview.sa_tokens(0), want_shared.as_slice());
    assert_eq!(preview.sa_tokens(1), want_shared.as_slice());
    assert_eq!(preview.sa_tokens(2), want_delta.as_slice());
    let (_entries, hits, misses, _evictions) = rt.table.prefix_cache_stats();
    assert_eq!(misses, 1, "only first prompt should build shared prefix SA");
    assert_eq!(
        hits, 2,
        "sibling Turn-1 and Turn-2+ must both hit SharedPrefixSaCache"
    );

    // Verify Narrow owned extraction also hits the shared prefix cache and
    // `allocate_narrow_sa_lengths` matches on both non-binding & binding caps.
    let owned = rt.extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &[(0, views[0]), (2, views[2])],
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
    );
    assert_eq!(owned.len(), 2);
    assert_eq!(owned[0].sa_tokens, want_shared);
    assert_eq!(owned[1].sa_tokens, want_delta);

    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 10,
        rows: vec![Some(owned[0].clone()), None, Some(owned[1].clone())],
    };
    let non_binding = rt.allocate_narrow_sa_lengths(
        &merged,
        &[6, 6, 6],
        &sa_verify_graph(3, 5, 10, 48),
        10,
        None,
    );
    assert_eq!(non_binding, vec![10, 0, 10]);
    let binding = rt.allocate_narrow_sa_lengths(
        &merged,
        &[6, 6, 6],
        &sa_verify_graph(3, 5, 10, 24),
        10,
        None,
    );
    assert_eq!(binding.iter().map(|&v| usize::from(v)).sum::<usize>(), 6);
    assert_eq!(binding[1], 0);
}

#[test]
fn stage_and_upload_narrow_phase2_into_matches_reference_across_sparse_spill_and_dirty_tails() {
    let sa_ext_d = 10usize;
    let buffers = SaExtensionBuffers {
        packed_drafts_va: 0x1000,
        drafts_va: 0x2000,
        lengths_va: 0x3000,
        prefix_limits_va: 0x4000,
        max_batch: 64,
        prop_depth: 5,
        ext_depth: sa_ext_d,
    };
    let mut rt = SaTailRuntime::default();
    // Exercise inline (C=1, C=16, C=32) and heap-spill (C=40) cohorts, plus
    // shrinking from dirty_sa_rows=40 -> 8 so stale tail length zeroing is verified.
    for &row_count in &[1usize, 16, 32, 40, 8] {
        let rows: Vec<Option<NarrowSaOwnedRow>> = (0..row_count)
            .map(|r| {
                if r % 3 == 1 {
                    None
                } else {
                    let len = (r % sa_ext_d) + 1;
                    Some(NarrowSaOwnedRow {
                        row_idx: r,
                        slot: r,
                        generation: 10 + r as u64,
                        legal_phase2_ceiling: 16,
                        sa_hazard: 0.9 - (r as f32) * 0.005,
                        sa_diverged_hazard: 0.31,
                        sa_agree_len: SUFFIX_AGREE_SINGLE,
                        sa_tokens: (0..len).map(|k| (r * 100 + k + 1) as u32).collect(),
                    })
                }
            })
            .collect();
        let merged = NarrowSaMergedBatch {
            prop_depth: 5,
            sa_ext_depth: sa_ext_d,
            rows,
        };
        let base_ceilings: Vec<usize> = (0..row_count)
            .map(|r| if r % 5 == 2 { 3 } else { 6 })
            .collect();
        let verify = sa_verify_graph(row_count, 5, sa_ext_d, row_count * 12);
        let agreed =
            rt.allocate_narrow_sa_lengths(&merged, &base_ceilings, &verify, sa_ext_d, None);
        let owned_slot_gens: Vec<Option<(usize, u64)>> =
            (0..row_count).map(|r| Some((r, 10 + r as u64))).collect();

        // Reference naive packing of drafts, lengths, and prefix limits.
        let prev_dirty = rt.dirty_sa_rows();
        let mut ref_drafts = vec![-1i32; row_count * sa_ext_d];
        let mut ref_lengths = vec![0i32; row_count];
        let mut ref_limits: Vec<usize> = base_ceilings.clone();
        for r in 0..row_count {
            if base_ceilings[r] != 6 {
                continue;
            }
            let req = usize::from(agreed[r]).min(sa_ext_d);
            if let Some(ext) = merged.rows[r].as_ref() {
                let act = req.min(ext.sa_tokens.len());
                for c in 0..act {
                    ref_drafts[r * sa_ext_d + c] = ext.sa_tokens[c] as i32;
                }
                ref_lengths[r] = act as i32;
                ref_limits[r] = 6 + act;
            }
        }
        let len_rows = row_count.max(prev_dirty).min(buffers.max_batch);
        let mut ref_bytes = Vec::new();
        for &v in &ref_drafts {
            ref_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for r in 0..len_rows {
            let v = ref_lengths.get(r).copied().unwrap_or(0);
            ref_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &ref_limits {
            ref_bytes.extend_from_slice(&(v as i32).to_le_bytes());
        }

        let mut captured_bytes = Vec::new();
        let mut captured_copies = Vec::new();
        let mut updated = vec![0usize; row_count];
        let (total_rows, dirty_prefix) = rt
            .stage_and_upload_narrow_phase2_into(
                buffers,
                &merged,
                &base_ceilings,
                &agreed,
                &[],
                &verify,
                sa_ext_d,
                &owned_slot_gens,
                &mut updated,
                |bytes, copies| {
                    captured_bytes.extend_from_slice(bytes);
                    captured_copies.extend_from_slice(copies);
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(updated, ref_limits);
        assert_eq!(total_rows, ref_limits.iter().sum::<usize>());
        assert_eq!(dirty_prefix, Some(row_count * 4));
        assert_eq!(captured_bytes, ref_bytes);
        assert_eq!(captured_copies.len(), 3);
        assert!(captured_copies.windows(2).all(|w| w[0].0 < w[1].0));
        // Also verify K-way frontier heap in `allocate_narrow_sa_lengths`
        // matches naive global-sort oracle bit-for-bit on a binding budget.
        let binding_verify = sa_verify_graph(row_count, 5, sa_ext_d, row_count * 8);
        let got_binding =
            rt.allocate_narrow_sa_lengths(&merged, &base_ceilings, &binding_verify, sa_ext_d, None);
        let base_sum: usize = base_ceilings.iter().map(|&b| b.max(1)).sum();
        let mut spare = binding_verify.graph.packed.saturating_sub(base_sum);
        let mut oracle_steps: Vec<(f64, usize, usize)> = Vec::new();
        for (r, &base_lim) in base_ceilings.iter().enumerate().take(row_count) {
            if base_lim.max(1) != 6 {
                continue;
            }
            if let Some(ext) = merged.rows[r].as_ref() {
                let max_extra = ext.sa_tokens.len().min(sa_ext_d);
                let h_sa = f64::from(ext.sa_hazard).clamp(0.05, 0.999);
                let mut m = 0.7f64.powi(5);
                for s in 0..max_extra {
                    m *= h_sa;
                    oracle_steps.push((m, r, s));
                }
            }
        }
        oracle_steps.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut want_binding = vec![0u8; row_count];
        for &(_, r, _) in &oracle_steps {
            if spare == 0 {
                break;
            }
            if usize::from(want_binding[r]) < sa_ext_d {
                want_binding[r] += 1;
                spare -= 1;
            }
        }
        assert_eq!(got_binding, want_binding);
    }
}

#[test]
#[ignore = "microbenchmark: run explicitly with taskset -c 0 cargo test --release -- --ignored --nocapture"]
fn bench_narrow_sa_midpoint_pack_and_preview_ab() {
    use std::hint::black_box;
    use std::time::Instant;
    println!();

    let sa_ext_d = 10usize;
    let buffers = SaExtensionBuffers {
        packed_drafts_va: 0x1000,
        drafts_va: 0x2000,
        lengths_va: 0x3000,
        prefix_limits_va: 0x4000,
        max_batch: 64,
        prop_depth: 5,
        ext_depth: sa_ext_d,
    };

    for &c in &[1usize, 4, 16, 32] {
        let rows: Vec<Option<NarrowSaOwnedRow>> = (0..c)
            .map(|r| {
                Some(NarrowSaOwnedRow {
                    row_idx: r,
                    slot: r,
                    generation: 1 + r as u64,
                    legal_phase2_ceiling: 16,
                    sa_hazard: 0.92 - (r as f32) * 0.005,
                    sa_diverged_hazard: 0.31,
                    sa_agree_len: SUFFIX_AGREE_SINGLE,
                    sa_tokens: (0..sa_ext_d).map(|k| (1000 + r * 32 + k) as u32).collect(),
                })
            })
            .collect();
        let merged = NarrowSaMergedBatch {
            prop_depth: 5,
            sa_ext_depth: sa_ext_d,
            rows,
        };
        let base_ceilings = vec![6usize; c];
        let verify_full = sa_verify_graph(c, 5, sa_ext_d, c * 16);
        let verify_bind = sa_verify_graph(c, 5, sa_ext_d, c * 10);
        let agreed = vec![sa_ext_d as u8; c];
        let owned_slot_gens: Vec<Option<(usize, u64)>> =
            (0..c).map(|r| Some((r, 1 + r as u64))).collect();
        let iters = 100_000usize;

        // 1. Reusable `SaMidpointPreview` scratch vs per-round fresh `SaMidpointPreview::default()`.
        let mut rt = SaTailRuntime::default();
        let t0 = Instant::now();
        let mut acc0 = 0usize;
        for _ in 0..iters {
            let mut fresh = SaMidpointPreview::default();
            rt.build_narrow_preview_for_leader(&merged, &base_ceilings, 6, 16, None, &mut fresh);
            acc0 = acc0.wrapping_add(black_box(fresh.preview_conf_flat.len()));
        }
        let ns_fresh = t0.elapsed().as_nanos() as f64 / iters as f64;

        let mut scratch = SaMidpointPreview::default();
        rt.build_narrow_preview_for_leader(&merged, &base_ceilings, 6, 16, None, &mut scratch);
        let t1 = Instant::now();
        let mut acc1 = 0usize;
        for _ in 0..iters {
            rt.build_narrow_preview_for_leader(&merged, &base_ceilings, 6, 16, None, &mut scratch);
            acc1 = acc1.wrapping_add(black_box(scratch.preview_conf_flat.len()));
        }
        let ns_reuse = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(acc0, acc1);
        println!(
            "AB narrow_sa_preview C={c:2}: old_13vec_fresh={ns_fresh:.1} ns/op new_reuse_scratch={ns_reuse:.1} ns/op speedup={:.2}x",
            ns_fresh / ns_reuse.max(0.01)
        );

        // 2. Direct H2D packing (`stage_and_upload_narrow_phase2_into`) vs baseline 3-Vec packer.
        let t2 = Instant::now();
        let mut b0 = 0usize;
        let mut scratch_old = Vec::new();
        for _ in 0..iters {
            let mut updated: Vec<usize> = base_ceilings.iter().map(|&b| b.max(1)).collect();
            let mut sa_drafts = vec![-1i32; c * sa_ext_d];
            let mut sa_lengths = vec![0i32; c];
            for r in 0..c {
                let ext = merged.rows[r].as_ref().unwrap();
                let act = usize::from(agreed[r]).min(ext.sa_tokens.len());
                for col in 0..act {
                    sa_drafts[r * sa_ext_d + col] = ext.sa_tokens[col] as i32;
                }
                sa_lengths[r] = act as i32;
                updated[r] = 6 + act;
            }
            scratch_old.clear();
            scratch_old.reserve((c * sa_ext_d + c + c) * 4);
            for &v in &sa_drafts {
                scratch_old.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &sa_lengths {
                scratch_old.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &updated {
                scratch_old.extend_from_slice(&(v as i32).to_le_bytes());
            }
            b0 = b0.wrapping_add(black_box(scratch_old.len()));
        }
        let ns_pack_old = t2.elapsed().as_nanos() as f64 / iters as f64;

        let mut updated_stack = [1usize; 32];
        let t3 = Instant::now();
        let mut b1 = 0usize;
        for _ in 0..iters {
            let _ = rt
                .stage_and_upload_narrow_phase2_into(
                    buffers,
                    &merged,
                    &base_ceilings,
                    &agreed,
                    &[],
                    &verify_full,
                    sa_ext_d,
                    &owned_slot_gens,
                    &mut updated_stack[..c],
                    |bytes, _copies| {
                        b1 = b1.wrapping_add(black_box(bytes.len()));
                        Ok(())
                    },
                )
                .unwrap();
        }
        let ns_pack_new = t3.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(b0, b1);
        println!(
            "AB narrow_sa_phase2_pack C={c:2}: old_3vec_pack={ns_pack_old:.1} ns/op new_direct_pack={ns_pack_new:.1} ns/op speedup={:.2}x",
            ns_pack_old / ns_pack_new.max(0.01)
        );

        // 3. Binding `allocate_narrow_sa_lengths`: stack + sort_unstable_by vs Vec + sort_by.
        if c >= 4 {
            let t4 = Instant::now();
            let mut l0 = 0usize;
            for _ in 0..iters {
                let spare = verify_bind.graph.packed.saturating_sub(c * 6);
                let mut steps: Vec<(f64, usize, usize)> = Vec::with_capacity(c * sa_ext_d);
                for r in 0..c {
                    let ext = merged.rows[r].as_ref().unwrap();
                    let h_sa = f64::from(ext.sa_hazard).clamp(0.05, 0.999);
                    let mut m = 0.7f64.powi(5);
                    for s in 0..sa_ext_d {
                        m *= h_sa;
                        steps.push((m, r, s));
                    }
                }
                steps.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                let mut lens = vec![0u8; c];
                let mut rem = spare;
                for &(_, r, _) in &steps {
                    if rem == 0 {
                        break;
                    }
                    lens[r] += 1;
                    rem -= 1;
                }
                l0 = l0.wrapping_add(black_box(usize::from(lens[0])));
            }
            let ns_alloc_old = t4.elapsed().as_nanos() as f64 / iters as f64;

            let t5 = Instant::now();
            let mut l1 = 0usize;
            for _ in 0..iters {
                let lens = rt.allocate_narrow_sa_lengths(
                    &merged,
                    &base_ceilings,
                    &verify_bind,
                    sa_ext_d,
                    None,
                );
                l1 = l1.wrapping_add(black_box(usize::from(lens[0])));
            }
            let ns_alloc_new = t5.elapsed().as_nanos() as f64 / iters as f64;
            assert_eq!(l0, l1);
            println!(
                "AB narrow_sa_alloc_binding C={c:2}: old_vec_sort={ns_alloc_old:.1} ns/op new_frontier_heap={ns_alloc_new:.1} ns/op speedup={:.2}x",
                ns_alloc_old / ns_alloc_new.max(0.01)
            );
        }
    }
}

/// Exact CPU simulation of Export #1 GPU Triton kernels
/// (`packed_speculation.py:288-348` + `causal_prefix.py:73-77`):
/// 1. `_split_verify_cohort_prologue_kernel`: `alloc_lim[r] = min(raw_lim[r], prop_w)`.
/// 2. `PreparedCausalPrefixAllocation`: asserts O(1) fast path `sum(alloc_lim) <= packed_cap`,
///    setting `query_lengths[r] = alloc_lim[r]`.
/// 3. `_split_verify_sa_grant_kernel`: `rem_cap = max(packed_cap - sum(query_lengths), 0)`;
///    for every row with `query_lengths[r] == prop_w`, grants `min(raw_lim[r] - prop_w, sa_len[r])`
///    via row-order `cumsum` bounded by `rem_cap`.
///
/// Returns `(final_query_lengths, total_truncated_sa_tokens)`.
fn simulate_export1_gpu_sa_kernels(
    raw_limits: &[i32],
    sa_lengths: &[i32],
    prop_w: usize,
    packed_cap: usize,
) -> (Vec<usize>, usize) {
    let mut query_lengths: Vec<usize> = raw_limits
        .iter()
        .map(|&lim| usize::try_from(lim).unwrap_or(1).clamp(1, prop_w))
        .collect();
    let used_cap: usize = query_lengths.iter().sum();
    assert!(
        used_cap <= packed_cap,
        "GPU fast path violated: sum(alloc_lim)={used_cap} > TARGET_CAP={packed_cap}"
    );
    let rem_cap = packed_cap - used_cap;
    let mut cum_sa = 0usize;
    let mut truncated = 0usize;
    for r in 0..raw_limits.len() {
        let raw_lim = usize::try_from(raw_limits[r]).unwrap_or(1).max(1);
        let sa_req = usize::try_from(sa_lengths[r]).unwrap_or(0);
        let eligible = query_lengths[r] == prop_w;
        let want = if eligible {
            raw_lim.saturating_sub(prop_w).min(sa_req)
        } else {
            0
        };
        if sa_req > 0 && !eligible {
            truncated += sa_req;
        }
        let prev = cum_sa;
        cum_sa += want;
        let grant = rem_cap.saturating_sub(prev).min(want);
        truncated += want.saturating_sub(grant);
        query_lengths[r] += grant;
    }
    (query_lengths, truncated)
}

#[test]
fn wide_build_phase2_plan_unified_waterfill_unlocks_p_le_6l_and_matches_export1_gpu_kernels() {
    // Reproduces Wide DP-EP `aider` C256 (`B=64`) with heterogeneous DSpark
    // confidences:
    // - Rows 0..32: low-confidence DSpark (`0.25`), no SA match.
    // - Rows 32..64: high-confidence DSpark (`0.98`), full 10-token SA match.
    //
    // Under unified strictly-causal waterfill (`have_confidence == true`),
    // high-survival SA tails (`0.98^5 * 0.72^k`) reallocate slots from
    // low-survival DSpark tails (`0.25^d`) ALREADY inside `P = 256` and
    // `P = 384` (where legacy `rem_cap == 0` staged 0 SA tokens!), and
    // Export #1 GPU kernels execute `updated_prefix_limits` bit-for-bit
    // with ZERO `tl.cumsum` truncation on every rung (`P = 256, 384, 512, 1024`).
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt_hit: Vec<u32> = (990..1_040).collect();
    let prompt_miss: Vec<u32> = (2_000..2_040).collect();
    let out_hit: Vec<u32> = (994..1_001).collect();
    let out_miss: Vec<u32> = vec![2_999];

    let batch = 64usize;
    let mut views = Vec::with_capacity(batch);
    let mut raw_drafts = Vec::with_capacity(batch * 5);
    for row in 0..batch {
        let is_hit = row >= 32;
        views.push(SaLaneView {
            slot: row,
            generation: (row + 1) as u64,
            prompt_ids: if is_hit { &prompt_hit } else { &prompt_miss },
            out_ids: if is_hit { &out_hit } else { &out_miss },
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        });
        if is_hit {
            raw_drafts.extend_from_slice(&[1_001, 1_002, 1_003, 1_004, 1_005]);
        } else {
            raw_drafts.extend_from_slice(&[3_001, 3_002, 3_003, 3_004, 3_005]);
        }
    }
    let low_row = [0.25f32; 5];
    let high_row = [0.98f32; 5];
    let conf_rows: Vec<&[f32]> = (0..batch)
        .map(|row| {
            if row >= 32 {
                &high_row[..]
            } else {
                &low_row[..]
            }
        })
        .collect();
    let conf = crate::session::FeedbackMatrix::from_rows(&conf_rows);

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

    // 1. Unified waterfill at `P = 256` (`< 6*64 = 384`):
    //    32 high rows get 6 DSpark (192) + 32 low rows get 1 pending (32) = 224 ->
    //    remaining 32 slots go to SA pos 0 (`0.98^5 * 0.72 = 0.651 > 0.25`)!
    let verify256 = sa_verify_graph(batch, 5, 10, 256);
    let staged256 = rt.build_phase2_plan(&preview, &verify256, 10, None);
    assert_eq!(staged256.triggered_lanes, 32);
    assert_eq!(staged256.total_sa_tokens, 32);
    let (gpu_ql256, trunc256) = simulate_export1_gpu_sa_kernels(
        &staged256.updated_prefix_limits,
        &staged256.plan.sa_extension_lengths,
        6,
        256,
    );
    assert_eq!(trunc256, 0, "P=256 GPU must suffer 0 SA truncation");
    assert_eq!(
        gpu_ql256,
        staged256
            .updated_prefix_limits
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<_>>()
    );
    for row in 0..32 {
        assert_eq!(staged256.updated_prefix_limits[row], 1);
        assert_eq!(staged256.plan.sa_extension_lengths[row], 0);
    }
    for row in 32..64 {
        assert_eq!(staged256.updated_prefix_limits[row], 7);
        assert_eq!(staged256.plan.sa_extension_lengths[row], 1);
        assert_eq!(staged256.plan.sa_extension_drafts[row * 10], 1_006);
        assert_eq!(staged256.plan.sa_extension_drafts[row * 10 + 1], -1);
    }

    // 2. Unified waterfill at `P = 384` (`== 6*64`), `P = 512`, `P = 1024`:
    for &(p, min_sa) in &[(384usize, 128usize), (512, 224), (1024, 320)] {
        let verify = sa_verify_graph(batch, 5, 10, p);
        let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
        assert!(
            staged.total_sa_tokens >= min_sa,
            "P={p}: expected >={min_sa} unified SA tokens, got {}",
            staged.total_sa_tokens
        );
        let total_limits: usize = staged
            .updated_prefix_limits
            .iter()
            .map(|&l| l as usize)
            .sum();
        assert!(total_limits <= p);
        let (gpu_ql, trunc) = simulate_export1_gpu_sa_kernels(
            &staged.updated_prefix_limits,
            &staged.plan.sa_extension_lengths,
            6,
            p,
        );
        assert_eq!(trunc, 0, "P={p}: GPU must grant 100% of staged SA tokens");
        assert_eq!(
            gpu_ql,
            staged
                .updated_prefix_limits
                .iter()
                .map(|&v| v as usize)
                .collect::<Vec<_>>()
        );
    }

    // 3. Fallback when `conf_matrix == None` (`have_confidence == false`):
    //    preserves strict `rem_cap = max(0, P - sum(base_lim))` (0 SA at P<=384,
    //    128 SA at P=512).
    let mut preview_noconf = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview_noconf,
    );
    assert!(!preview_noconf.have_confidence);
    let staged384_nc = rt.build_phase2_plan(
        &preview_noconf,
        &sa_verify_graph(batch, 5, 10, 384),
        10,
        None,
    );
    assert_eq!(staged384_nc.total_sa_tokens, 0);
    let staged512_nc = rt.build_phase2_plan(
        &preview_noconf,
        &sa_verify_graph(batch, 5, 10, 512),
        10,
        None,
    );
    assert_eq!(staged512_nc.total_sa_tokens, 128);

    // 4. Zero-SA-winner round: when SA lanes have very low DSpark confidence (`0.25`)
    //    and non-SA lanes have `0.98`, unified waterfill grants 0 SA tokens at P=256
    //    and publishes trimmed causal `updated_prefix_limits` summing to `<= 256`
    //    so GPU `PreparedCausalPrefixAllocation` stays on its O(1) fast path.
    let inv_conf_rows: Vec<&[f32]> = (0..batch)
        .map(|row| {
            if row >= 32 {
                &low_row[..]
            } else {
                &high_row[..]
            }
        })
        .collect();
    let inv_conf = crate::session::FeedbackMatrix::from_rows(&inv_conf_rows);
    let mut inv_preview = SaMidpointPreview::default();
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&inv_conf),
        100_000,
        |_| SaTokenClass::PlainUtf8(1),
        &mut inv_preview,
    );
    let staged_zero = rt.build_phase2_plan(&inv_preview, &verify256, 10, None);
    assert_eq!(staged_zero.total_sa_tokens, 0);
    assert_eq!(staged_zero.triggered_lanes, 0);
    assert_eq!(staged_zero.updated_prefix_limits[..32], vec![6; 32]);
    assert_eq!(staged_zero.updated_prefix_limits[32..], vec![2; 32]);
    let (gpu_ql_zero, trunc_zero) = simulate_export1_gpu_sa_kernels(
        &staged_zero.updated_prefix_limits,
        &staged_zero.plan.sa_extension_lengths,
        6,
        256,
    );
    assert_eq!(trunc_zero, 0);
    assert_eq!(
        gpu_ql_zero,
        staged_zero
            .updated_prefix_limits
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<_>>()
    );
}

#[test]
fn wide_c1024_saturated_and_calibrated_controller_unlock_sa_with_zero_gpu_truncation() {
    // Saturated `C=1024` (`B=256, L=256, P=1536`, `256 * 6 == 1536`) with 64
    // high-confidence SA lanes + 192 moderate DSpark-only lanes, AND a warmed
    // `SplitDepthController` where `factor(4) > 2.0`:
    // 1. Calibration anchors SA survival onto `cal(4)`, unlocking strictly more
    //    SA tokens on `0.74`-conf code lanes than uncalibrated `raw(4) = 0.222`.
    // 2. Across ALL `B=256` Export #1 rungs (`P = 512, 768, 1024, 1536`), GPU
    //    executes `updated_prefix_limits` bit-for-bit with 0 truncation!
    let mut ctrl = SplitDepthController::new();
    let train_conf = [0.74f32; 5];
    for _ in 0..48 {
        let outcomes: Vec<crate::mtp_serve::split_depth::SplitLaneOutcome<'_>> = (0..64)
            .map(|slot| crate::mtp_serve::split_depth::SplitLaneOutcome {
                slot,
                generation: (slot + 1) as i64,
                offered: 5,
                accepted: 5,
                confidence: &train_conf,
                survival: None,
            })
            .collect();
        ctrl.observe_round(64, 384, 2_000, 100, 20_000, true, 384, &outcomes);
    }

    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt_hit: Vec<u32> = (990..1_040).collect();
    let prompt_miss: Vec<u32> = (2_000..2_040).collect();
    let out_hit: Vec<u32> = (994..1_001).collect();
    let out_miss: Vec<u32> = vec![2_999];

    let batch = 256usize;
    let mut views = Vec::with_capacity(batch);
    let mut raw_drafts = Vec::with_capacity(batch * 5);
    for row in 0..batch {
        let is_hit = row < 64;
        views.push(SaLaneView {
            slot: row,
            generation: (row + 1) as u64,
            prompt_ids: if is_hit { &prompt_hit } else { &prompt_miss },
            out_ids: if is_hit { &out_hit } else { &out_miss },
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        });
        if is_hit {
            raw_drafts.extend_from_slice(&[1_001, 1_002, 1_003, 1_004, 1_005]);
        } else {
            raw_drafts.extend_from_slice(&[3_001, 3_002, 3_003, 3_004, 3_005]);
        }
    }
    let sa_dspark_row = [0.74f32; 5];
    let other_row = [0.50f32; 5];
    let conf_rows: Vec<&[f32]> = (0..batch)
        .map(|r| {
            if r < 64 {
                &sa_dspark_row[..]
            } else {
                &other_row[..]
            }
        })
        .collect();
    let conf = crate::session::FeedbackMatrix::from_rows(&conf_rows);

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

    let verify1536 = sa_verify_graph(batch, 5, 10, 1536);
    let uncal = rt.build_phase2_plan(&preview, &verify1536, 10, None);
    let cal = rt.build_phase2_plan(&preview, &verify1536, 10, Some(&ctrl));
    assert!(
        cal.total_sa_tokens > uncal.total_sa_tokens && cal.total_sa_tokens >= 256,
        "calibrated cal(4) must unlock strictly more SA tokens at C=1024 P=1536 (cal={}, uncal={})",
        cal.total_sa_tokens,
        uncal.total_sa_tokens
    );

    // Cross-check bit-for-bit parity between `build_phase2_plan`'s unified waterfill
    // and `SplitDepthController::causal_rung_matrix_with_sa_tail`: summing calibrated
    // survivals across `updated_prefix_limits` must match `expected_at[u]` identically!
    let split_inputs: Vec<SplitLaneInput<'_>> = (0..batch)
        .map(|r| {
            let (ceil, conf_slice) = preview.split_lane_override(r).unwrap();
            SplitLaneInput {
                slot: r,
                generation: (r + 1) as i64,
                ceiling: ceil,
                confidence: conf_slice,
            }
        })
        .collect();
    let packeds = [512usize, 768, 1024, 1536];
    let (expected_at, _) =
        ctrl.causal_rung_matrix_with_sa_tail(&split_inputs, &packeds, Some(0), 5);
    for (u, &p) in packeds.iter().enumerate() {
        let verify = sa_verify_graph(batch, 5, 10, p);
        let staged = rt.build_phase2_plan(&preview, &verify, 10, Some(&ctrl));
        if staged.total_sa_tokens > 0 {
            let (gpu_ql, trunc) = simulate_export1_gpu_sa_kernels(
                &staged.updated_prefix_limits,
                &staged.plan.sa_extension_lengths,
                6,
                p,
            );
            assert_eq!(trunc, 0, "C=1024 P={p}: GPU must suffer 0 SA truncation");
            assert_eq!(
                gpu_ql,
                staged
                    .updated_prefix_limits
                    .iter()
                    .map(|&v| v as usize)
                    .collect::<Vec<_>>()
            );
            let mut host_expected = 0.0f64;
            for (r, &ql) in gpu_ql.iter().enumerate() {
                host_expected += 1.0;
                let conf_slice = split_inputs[r].confidence;
                let mut raw = 1.0f64;
                let mut prev_cal = 1.0f64;
                for (d, &raw_c) in conf_slice.iter().enumerate().take(ql.saturating_sub(1)) {
                    let sc = sanitized_conf(raw_c);
                    raw *= sc;
                    let cal = if d < 5 {
                        fast_min_cal(
                            prev_cal,
                            raw * ctrl.lane_calibration_factor(r, (r + 1) as i64, d),
                        )
                    } else {
                        fast_min_cal(prev_cal, prev_cal * sc)
                    };
                    prev_cal = cal;
                    host_expected += cal;
                }
            }
            assert!(
                (host_expected - expected_at[u]).abs() < 1e-9,
                "C=1024 P={p}: GPU-realized unified waterfill expected tokens ({host_expected:.6}) must match SplitDepthController expected_at ({:.6})",
                expected_at[u]
            );
        }
    }
}

#[test]
fn narrow_unified_sa_plan_and_upload_unlock_p_le_6l_and_match_gpu_bit_for_bit() {
    // Narrow TP4 `B=8, P=32` (`< 8 * 6 = 48`):
    // Rows 0..4 have high DSpark (`0.96`) + 8-token SA match (`h_sa = 0.90`);
    // Rows 4..8 have low DSpark (`0.20`), no SA match.
    // Unified waterfill allocates `4 * 6 + 4 * 1 = 28` pending+DSpark + `4` SA tokens
    // (1 per SA row, `prefix_limits = [7, 7, 7, 7, 1, 1, 1, 1]`, sum = 32), and all
    // 4 TP ranks upload bit-identical bytes that GPU executes with 0 truncation!
    let mut rts: Vec<SaTailRuntime> = (0..4)
        .map(|_| SaTailRuntime::new(SaTailConfig::for_test(true)))
        .collect();
    let rows: Vec<Option<NarrowSaOwnedRow>> = (0..8usize)
        .map(|r| {
            if r < 4 {
                Some(NarrowSaOwnedRow {
                    row_idx: r,
                    slot: r,
                    generation: 10 + r as u64,
                    legal_phase2_ceiling: 14,
                    sa_hazard: 0.90,
                    sa_diverged_hazard: 0.31,
                    sa_agree_len: SUFFIX_AGREE_SINGLE,
                    sa_tokens: (0..8).map(|k| (500 + r * 20 + k) as u32).collect(),
                })
            } else {
                None
            }
        })
        .collect();
    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 10,
        rows,
    };
    let base_ceilings = [6usize; 8];
    let slot_gens: Vec<(usize, i64)> = (0..8).map(|r| (r, 10 + r as i64)).collect();
    let hi = [0.96f32; 5];
    let lo = [0.20f32; 5];
    let conf_rows: Vec<&[f32]> = (0..8)
        .map(|r| if r < 4 { &hi[..] } else { &lo[..] })
        .collect();
    let conf = crate::session::FeedbackMatrix::from_rows(&conf_rows);

    let verify32 = sa_verify_graph(8, 5, 10, 32);
    let (sa_lens, prefix_limits) = rts[0].allocate_narrow_sa_plan(
        &merged,
        &base_ceilings,
        Some(&slot_gens),
        &verify32,
        10,
        Some(&conf),
        None,
    );
    assert_eq!(sa_lens, vec![1, 1, 1, 1, 0, 0, 0, 0]);
    assert_eq!(prefix_limits, vec![7, 7, 7, 7, 1, 1, 1, 1]);

    let raw_lims_i32: Vec<i32> = prefix_limits.iter().map(|&v| i32::from(v)).collect();
    let sa_lens_i32: Vec<i32> = sa_lens.iter().map(|&v| i32::from(v)).collect();
    let (gpu_ql, trunc) = simulate_export1_gpu_sa_kernels(&raw_lims_i32, &sa_lens_i32, 6, 32);
    assert_eq!(trunc, 0);
    assert_eq!(gpu_ql, vec![7, 7, 7, 7, 1, 1, 1, 1]);

    let buffers = SaExtensionBuffers {
        packed_drafts_va: 0x1000,
        drafts_va: 0x2000,
        lengths_va: 0x3000,
        prefix_limits_va: 0x4000,
        max_batch: 32,
        prop_depth: 5,
        ext_depth: 10,
    };
    let owned_slot_gens: Vec<Option<(usize, u64)>> =
        (0..8).map(|r| Some((r, 10 + r as u64))).collect();
    let mut uploads = Vec::new();
    for rt in &mut rts {
        let mut updated = vec![0usize; 8];
        let mut captured = Vec::new();
        let (total_rows, dirty_prefix) = rt
            .stage_and_upload_narrow_phase2_into(
                buffers,
                &merged,
                &base_ceilings,
                &sa_lens,
                &prefix_limits,
                &verify32,
                10,
                &owned_slot_gens,
                &mut updated,
                |bytes, _| {
                    captured.extend_from_slice(bytes);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(updated, vec![7, 7, 7, 7, 1, 1, 1, 1]);
        assert_eq!(total_rows, 32);
        assert_eq!(dirty_prefix, Some(32));
        uploads.push(captured);
    }
    for rank in 1..4 {
        assert_eq!(
            uploads[rank], uploads[0],
            "rank {rank} H2D payload diverged"
        );
    }
}

#[test]
fn observe_commit_uses_verified_drafts_to_prevent_phantom_sa_hazard_poisoning() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let prompt: Vec<u32> = (100..130).collect();
    let out0: Vec<u32> = vec![100];
    let raw_drafts = [101i32, 102, 103, 104, 105];
    let view = SaLaneView {
        slot: 0,
        generation: 7,
        prompt_ids: &prompt,
        out_ids: &out0,
        base_ceiling: 6,
        legal_phase2_ceiling: 16,
        mask_policy: SaMaskPolicy::Unmasked,
    };
    let buffers = test_buffers();
    let verify = sa_verify_graph(1, 5, 10, 16);

    let arm_round = |rt: &mut SaTailRuntime, cur_out: &[u32]| {
        let mut v = view;
        v.out_ids = cur_out;
        let mut preview = SaMidpointPreview::default();
        rt.build_midpoint_preview(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            &[v],
            None,
            1000,
            |_| SaTokenClass::PlainUtf8(1),
            &mut preview,
        );
        let staged = rt.build_phase2_plan(&preview, &verify, 10, None);
        assert_eq!(staged.total_sa_tokens, 10);
        let mut verify_plan = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6)],
            submitted: vec![0],
            total_rows: 6,
            width_reason: Some(WidthReason::StartWide),
            probe: false,
            ledger_decision: None,
        };
        rt.upload_and_arm_phase2_with(
            buffers,
            &verify,
            10,
            &staged,
            &preview,
            &mut verify_plan,
            |_, _| Ok(()),
        )
        .unwrap();
    };

    // 1. Round where host staged 10 SA tokens, but GPU verified only 5 DSpark
    //    drafts (`verified_drafts = 5`, e.g. clean EOS at position 5 or device
    //    clamp) and accepted all 5 DSpark drafts (`accepted = 5`).
    //    Hazard MUST remain untouched at its initial prior (0.72), never
    //    poisoned downward by a phantom `0/1` SA failure.
    arm_round(&mut rt, &out0);
    let h_before = rt.table.get(0, 7).expect("seeded slot").1;
    let out_after_r1: Vec<u32> = (100..106).collect();
    let s1 = rt
        .observe_commit(&[SaCommitLane {
            slot: 0,
            generation: 7,
            submission_row: Some(0),
            prompt_ids: &prompt,
            out_ids: &out_after_r1,
            verified_drafts: 5,
            accepted: 5,
            committed: true,
            finished_or_refused: false,
        }])
        .expect("stats");
    assert_eq!(s1.accepted_tokens, 0);
    let h_after_clamped = rt.table.get(0, 7).expect("slot").1;
    assert!(
        (h_after_clamped - h_before).abs() < 1e-9,
        "verified_drafts=5 (0 SA verified) must not poison h_sa: before={h_before} after={h_after_clamped}"
    );

    // 2. Partial GPU grant (`verified_drafts = 9` -> 5 DSpark + 4 SA verified)
    //    where all 9 drafts accepted (`accepted = 9`, `4/4` SA accepted):
    //    must credit `4/4` (zero phantom 5th-position rejection), raising `h_sa`
    //    strictly above prior (`0.72 -> (4 + 2.88)/(4 + 4) = 0.86`).
    arm_round(&mut rt, &out0);
    let out_after_r2: Vec<u32> = (100..110).collect();
    let s2 = rt
        .observe_commit(&[SaCommitLane {
            slot: 0,
            generation: 7,
            submission_row: Some(0),
            prompt_ids: &prompt,
            out_ids: &out_after_r2,
            verified_drafts: 9,
            accepted: 9,
            committed: true,
            finished_or_refused: false,
        }])
        .expect("stats");
    assert_eq!(s2.accepted_tokens, 4);
    let h_after_partial_ok = rt.table.get(0, 7).expect("slot").1;
    assert!(
        (h_after_partial_ok - 0.86).abs() < 1e-4,
        "4/4 partial SA grant must yield exact censored MLE h_sa=0.86 (no phantom 5th rejection), got {h_after_partial_ok}"
    );

    // 3. True SA position-0 rejection (`verified_drafts = 15`, `accepted = 5`):
    //    must record exact `0/1` SA failure and lower `h_sa` below 0.86.
    arm_round(&mut rt, &out0);
    let s3 = rt
        .observe_commit(&[SaCommitLane {
            slot: 0,
            generation: 7,
            submission_row: Some(0),
            prompt_ids: &prompt,
            out_ids: &out_after_r2,
            verified_drafts: 15,
            accepted: 5,
            committed: true,
            finished_or_refused: false,
        }])
        .expect("stats");
    assert_eq!(s3.accepted_tokens, 0);
    let h_after_real_rej = rt.table.get(0, 7).expect("slot").1;
    assert!(
        h_after_real_rej < h_after_partial_ok - 0.05,
        "true SA rejection (verified_drafts=15, accepted=5) must lower h_sa: {h_after_real_rej} vs {h_after_partial_ok}"
    );
}

#[test]
fn visible_added_filter_gates_phase1_drafts_and_truncates_sa_candidates_in_wide_and_narrow() {
    const ADDED_MARKER: u32 = 999;
    let is_added = |tok: u32| {
        if tok == ADDED_MARKER {
            SaTokenClass::VisibleAdded
        } else {
            SaTokenClass::PlainUtf8(1)
        }
    };

    // Prompt contains 3 distinct sequences:
    // - plain run `[100..120]` (no added tokens)
    // - draft-added run `[200, 201, ADDED_MARKER, 203, 204, 205..215]`
    // - SA-mid-added run `[300..305, 305, 306, 307, 308, ADDED_MARKER, 310..316]`
    // - SA-head-added run `[400..405, ADDED_MARKER, 406..415]`
    let mut prompt: Vec<u32> = (100..120).collect();
    prompt.extend_from_slice(&[200, 201, ADDED_MARKER, 203, 204]);
    prompt.extend(205..216);
    prompt.extend_from_slice(&[300, 301, 302, 303, 304, 305, 306, 307, 308, ADDED_MARKER]);
    prompt.extend(310..316);
    prompt.extend_from_slice(&[400, 401, 402, 403, 404, ADDED_MARKER]);
    prompt.extend(406..416);

    let raw_drafts: Vec<i32> = vec![
        101,
        102,
        103,
        104,
        105, // row 0: plain drafts + plain SA (10 tokens)
        200,
        201,
        ADDED_MARKER as i32,
        203,
        204, // row 1: visible-added in Phase-1 drafts -> 0
        300,
        301,
        302,
        303,
        304, // row 2: plain drafts, added at SA idx 4 -> 4 tokens
        400,
        401,
        402,
        403,
        404, // row 3: plain drafts, added at SA idx 0 -> 0 tokens
        200,
        201,
        ADDED_MARKER as i32,
        203,
        204, // row 4: unmasked (`mask_forbids_visible_added=false`) -> 10 tokens
    ];
    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::AllOnesPlain,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::AllOnesPlain,
        },
        SaLaneView {
            slot: 2,
            generation: 3,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::AllOnesPlain,
        },
        SaLaneView {
            slot: 3,
            generation: 4,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::AllOnesPlain,
        },
        SaLaneView {
            slot: 4,
            generation: 5,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];

    // Wide midpoint preview
    let mut wide_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let mut preview = SaMidpointPreview::default();
    wide_rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        4096,
        is_added,
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    assert_eq!(
        preview.sa_tokens(0),
        &[106, 107, 108, 109, 110, 111, 112, 113, 114, 115]
    );
    assert!(preview.sa_tokens(1).is_empty());
    assert!(!preview.sa_eligible[1]);
    assert!(
        wide_rt.table.get(1, 2).is_none(),
        "row blocked by visible-added Phase-1 draft should skip lazy automaton sync"
    );
    assert_eq!(preview.sa_tokens(2), &[305, 306, 307, 308]);
    assert_eq!(preview.preview_ceilings[2], 10);
    assert!(preview.sa_tokens(3).is_empty());
    assert_eq!(preview.preview_ceilings[3], 6);
    assert_eq!(preview.sa_tokens(4).len(), 10);

    // Narrow owned extraction must match Wide identically on every row.
    let mut narrow_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let owned_views: Vec<(usize, SaLaneView<'_>)> = views.into_iter().enumerate().collect();
    let owned = narrow_rt.extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &owned_views,
        4096,
        is_added,
    );
    assert_eq!(
        owned.len(),
        3,
        "only rows 0, 2, 4 should emit SA candidates"
    );
    assert_eq!(owned[0].row_idx, 0);
    assert_eq!(
        owned[0].sa_tokens,
        vec![106, 107, 108, 109, 110, 111, 112, 113, 114, 115]
    );
    assert_eq!(owned[1].row_idx, 2);
    assert_eq!(owned[1].sa_tokens, vec![305, 306, 307, 308]);
    assert_eq!(owned[2].row_idx, 4);
    assert_eq!(owned[2].sa_tokens.len(), 10);
    assert!(narrow_rt.table.get(1, 2).is_none());
}

#[test]
fn wide_and_narrow_match_len_attribution_prioritizes_verbatim_and_learns_online() {
    let mut short_prompt = vec![
        1, 2, 3, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
    ];
    short_prompt.extend(500..520u32);
    // Row 0 ends with `[500..519]`, drafts `[900, 901, 100, 101, 102]` -> match_len == 3!
    let mut long_prompt: Vec<u32> = (200..230u32).collect();
    // Committed tail ends with `200..207` (7 tokens) + drafts `207..212` (5 tokens) -> match_len == 12!
    long_prompt.extend(200..207u32);

    let verify = sa_verify_graph(2, 5, 10, 18); // base=12, 6 spare SA tokens (tight!)
    let buffers = SaExtensionBuffers {
        drafts_va: 0x10_0000,
        lengths_va: 0x20_0000,
        prefix_limits_va: 0x30_0000,
        packed_drafts_va: 0x40_0000,
        max_batch: 4,
        prop_depth: 5,
        ext_depth: 10,
    };
    let raw_drafts = vec![
        900i32, 901, 100, 101, 102, // row 0: k=3 match
        207, 208, 209, 210, 211, // row 1: k=12 verbatim match
    ];
    let conf = crate::session::FeedbackMatrix::from_rows(&[&[0.95f32; 5], &[0.95f32; 5]]);

    let views = [
        SaLaneView {
            slot: 0,
            generation: 1,
            prompt_ids: &short_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &long_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];

    // 1. Wide: pre-sync -> preview -> waterfill prioritizes k=12 row over k=3 row,
    //    and `observe_commit` updates the exact match_len buckets online.
    let mut wide_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    wide_rt.sync_lane(0, 1, &short_prompt, &[]);
    wide_rt.sync_lane(1, 2, &long_prompt, &[]);
    assert!(wide_rt.is_lane_synced(0, 1, 0));
    assert!(wide_rt.is_lane_synced(1, 2, 0));

    let mut preview = SaMidpointPreview::default();
    wide_rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        Some(&conf),
        4096,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert_eq!(preview.sa_match_lens, vec![3, 12]);
    assert!(
        preview.sa_hazards[1] > preview.sa_hazards[0] + 0.30,
        "k=12 hazard ({:.3}) must exceed k=3 ({:.3})",
        preview.sa_hazards[1],
        preview.sa_hazards[0]
    );
    let staged = wide_rt.build_phase2_plan(&preview, &verify, 10, None);
    assert!(
        staged.plan.sa_extension_lengths[1] > staged.plan.sa_extension_lengths[0],
        "tight unified waterfill must allocate more SA tokens to k=12 ({}) than k=3 ({})",
        staged.plan.sa_extension_lengths[1],
        staged.plan.sa_extension_lengths[0]
    );

    let before_k3 = wide_rt.match_len_hazard(3);
    let before_k12 = wide_rt.match_len_hazard(12);
    let mut plan = RoundPlan {
        named: verify.clone(),
        lengths: vec![Some(6), Some(6)],
        submitted: vec![0, 1],
        total_rows: 12,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    // Use a wider verify so both rows receive SA tokens and update their buckets.
    let wide_verify = sa_verify_graph(2, 5, 10, 32);
    let full_staged = wide_rt.build_phase2_plan(&preview, &wide_verify, 10, None);
    wide_rt
        .upload_and_arm_phase2_with(
            buffers,
            &wide_verify,
            10,
            &full_staged,
            &preview,
            &mut plan,
            |_, _| Ok(()),
        )
        .expect("arm wide SA");
    wide_rt.observe_commit(&[
        SaCommitLane {
            slot: 0,
            generation: 1,
            submission_row: Some(0),
            prompt_ids: &short_prompt,
            out_ids: &[],
            verified_drafts: 15,
            accepted: 5, // 0 SA accepted on k=3 -> lowers k=3 bucket
            committed: true,
            finished_or_refused: false,
        },
        SaCommitLane {
            slot: 1,
            generation: 2,
            submission_row: Some(1),
            prompt_ids: &long_prompt,
            out_ids: &[],
            verified_drafts: 15,
            accepted: 15, // 10/10 SA accepted on k=12 -> raises k=12 bucket
            committed: true,
            finished_or_refused: false,
        },
    ]);
    assert!(wide_rt.match_len_hazard(3) < before_k3);
    assert!(wide_rt.match_len_hazard(12) > before_k12);

    // 2. Narrow: `extract_narrow_owned_sa_rows` -> `stage_and_upload_narrow_phase2_into`
    //    -> `observe_commit` attributes exact match_len without widening NarrowSaOwnedRow.
    let mut narrow_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let owned_views = vec![(0usize, views[0]), (1usize, views[1])];
    let owned = narrow_rt.extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &owned_views,
        4096,
        |_| SaTokenClass::PlainUtf8(1),
    );
    assert_eq!(owned.len(), 2);
    assert!(owned[1].sa_hazard > owned[0].sa_hazard + 0.30);
    let merged = NarrowSaMergedBatch {
        prop_depth: 5,
        sa_ext_depth: 10,
        rows: vec![Some(owned[0].clone()), Some(owned[1].clone())],
    };
    let n_before_k3 = narrow_rt.match_len_hazard(3);
    let n_before_k12 = narrow_rt.match_len_hazard(12);
    let mut updated = [6usize, 6];
    narrow_rt
        .stage_and_upload_narrow_phase2_into(
            buffers,
            &merged,
            &[6, 6],
            &[6, 10],
            &[],
            &wide_verify,
            10,
            &[Some((0, 1)), Some((1, 2))],
            &mut updated,
            |_, _| Ok(()),
        )
        .expect("arm narrow SA");
    narrow_rt.observe_commit(&[
        SaCommitLane {
            slot: 0,
            generation: 1,
            submission_row: Some(0),
            prompt_ids: &short_prompt,
            out_ids: &[],
            verified_drafts: 11,
            accepted: 5,
            committed: true,
            finished_or_refused: false,
        },
        SaCommitLane {
            slot: 1,
            generation: 2,
            submission_row: Some(1),
            prompt_ids: &long_prompt,
            out_ids: &[],
            verified_drafts: 15,
            accepted: 15,
            committed: true,
            finished_or_refused: false,
        },
    ]);
    assert!(narrow_rt.match_len_hazard(3) < n_before_k3);
    assert!(narrow_rt.match_len_hazard(12) > n_before_k12);
}
