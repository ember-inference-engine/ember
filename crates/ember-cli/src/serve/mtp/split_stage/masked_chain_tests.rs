//! Unit tests and off-card CPU A/B benchmarks for masked settled midpoint
//! deferral (`DP-EP` + `HeteroSplit`) and draft-independent stream chaining.
use super::*;
use crate::mtp_serve::dp_ep_split_depth::DpEpSplitMidpointBid;
use crate::mtp_serve::split_depth::SplitDepthController;

fn make_verifier(batch: usize, packed: usize) -> NamedSpecGraph {
    NamedSpecGraph {
        name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
        graph: ember_core::mtp::SpecGraph {
            batch,
            width: 8,
            drafts: 7,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
    }
}

#[test]
fn masked_settled_hetero_split_offcard_midpoint_deferral_ab_c64_to_c2048() {
    // Compare legacy masked HeteroSplit (100% of waves compute the full causal
    // rung matrix & wait on `proposal_confidence` at midpoint before launching
    // Phase 2) vs settled masked HeteroSplit midpoint deferral (once settled,
    // Phase 2 launches immediately after DSML mask staging and audits
    // `proposal_confidence` post-verify) across C64..C2048 with a wave-60
    // confidence regime shift.
    for &(label, batch, packeds) in &[
        ("C64-b16", 16usize, [32usize, 64, 96, 128]),
        ("C256-b64", 64, [128, 256, 384, 512]),
        ("C512-b128", 128, [256, 512, 768, 1024]),
        ("C1024-b256", 256, [512, 768, 1024, 1536]),
        ("C2048-b512", 512, [768, 1024, 1536, 2048]),
    ] {
        let verifiers: Vec<NamedSpecGraph> =
            packeds.iter().map(|&p| make_verifier(batch, p)).collect();
        let v_refs: Vec<&NamedSpecGraph> = verifiers.iter().collect();
        let verify_budget = packeds[3];
        let prefill_floor_us = Some(140_000u64);
        let draft_us = 35_000u64;
        let fallback_wave_us = |cand: &NamedSpecGraph| {
            let frac = cand.graph.packed as f64 / batch as f64;
            Some(draft_us as f64 + 60_000.0 * frac)
        };
        let high_conf = [0.92f32, 0.88, 0.84, 0.78, 0.72, 0.65, 0.58];
        let low_conf = [0.18f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];

        let mut ctrl = SplitDepthController::default();
        let mut deferred_waves = 0usize;
        let mut midpoint_conf_waves = 0usize;
        let mut regime_fallbacks = 0usize;
        let mut recovered_wave = None;
        let mut expected_low_packed = None;
        let mut midpoint_causal_ns = 0u128;
        let mut baseline_causal_ns = 0u128;

        for wave in 0..120usize {
            let conf = if wave < 60 { &high_conf } else { &low_conf };
            let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
                .map(|s| SplitLaneInput {
                    slot: s,
                    generation: 1,
                    ceiling: 8,
                    confidence: conf,
                })
                .collect();

            // Measure baseline midpoint causal-matrix compute on every wave.
            let t_base = std::time::Instant::now();
            let prefill_wave_us =
                ctrl.hetero_prefill_wave_us(batch, prefill_floor_us, Some(draft_us));
            let base_choice = ctrl.choose_hetero_verify_graph_causal(
                batch,
                &lanes,
                &v_refs,
                prefill_wave_us,
                fallback_wave_us,
            );
            baseline_causal_ns += t_base.elapsed().as_nanos();
            if wave == 60 {
                expected_low_packed = Some(base_choice.packed);
            }

            // Simulate settled masked HeteroSplit path.
            if let Some((idx, _reason)) = ctrl.predict_hetero_chained_index(
                batch,
                verify_budget,
                prefill_floor_us,
                &verifiers,
                batch * 8,
            ) {
                // Zero causal-matrix compute and zero `proposal_confidence` D2H
                // wait on the midpoint critical path; audit runs post-verify.
                deferred_waves += 1;
                let agreed = ctrl.observe_hetero_chained_retrospective_with_draft(
                    batch,
                    verify_budget,
                    prefill_floor_us,
                    Some(draft_us),
                    &v_refs,
                    &lanes,
                    verifiers[idx].graph.packed,
                    true,
                    fallback_wave_us,
                );
                if !agreed {
                    regime_fallbacks += 1;
                }
            } else {
                midpoint_conf_waves += 1;
                let t_mid = std::time::Instant::now();
                let prefill_wave_us =
                    ctrl.hetero_prefill_wave_us(batch, prefill_floor_us, Some(draft_us));
                let choice = ctrl.choose_hetero_verify_graph_causal(
                    batch,
                    &lanes,
                    &v_refs,
                    prefill_wave_us,
                    fallback_wave_us,
                );
                midpoint_causal_ns += t_mid.elapsed().as_nanos();
                if wave >= 60
                    && recovered_wave.is_none()
                    && Some(choice.packed) == expected_low_packed
                {
                    recovered_wave = Some(wave);
                }
                ctrl.observe_hetero_midpoint_with_draft(
                    batch,
                    verify_budget,
                    prefill_floor_us,
                    draft_us,
                    &verifiers,
                    choice,
                );
            }
        }
        let elision_pct = 100.0 * deferred_waves as f64 / 120.0;
        let base_us_per_wave = baseline_causal_ns as f64 / (120.0 * 1_000.0);
        let mid_us_per_wave = midpoint_causal_ns as f64 / (120.0 * 1_000.0);
        eprintln!(
            "Ember Masked HeteroSplit Midpoint Deferral A/B [{label}]: deferred={deferred_waves}/120 ({elision_pct:.1}%), midpoint_conf_waits=120->{midpoint_conf_waves}, midpoint_causal_cpu={base_us_per_wave:.1}->{mid_us_per_wave:.1} us/wave, regime_fallbacks={regime_fallbacks}, recovered_wave={recovered_wave:?}"
        );
        assert!(
            deferred_waves >= 100,
            "[{label}] expected >=100/120 midpoint-deferred masked HeteroSplit waves, got {deferred_waves}"
        );
        assert!(
            regime_fallbacks <= 1,
            "[{label}] expected <=1 regime fallback on wave-60 shift, got {regime_fallbacks}"
        );
        assert!(
            recovered_wave.is_some_and(|w| w <= 61),
            "[{label}] expected 1-wave recovery at wave 60 or 61, got {recovered_wave:?}"
        );
    }
}

#[test]
fn with_split_lane_inputs_omits_confidence_rows_for_ceiling_one_lanes() {
    use crate::session::FeedbackMatrix;

    let high_conf = [0.99f32, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70];
    let make_group = |n: usize| -> (Vec<Live>, Vec<crate::mtp_serve::ServingLane>) {
        let lives: Vec<Live> = (0..n)
            .map(|slot| {
                let (mut l, _, _) =
                    crate::serve::tests::mtp_advanced_live(41 + (slot % 17), 7, 512, &[]);
                l.slot = slot as i64;
                l
            })
            .collect();
        let lanes = lives.iter().map(|l| l.mtp.clone().unwrap()).collect();
        (lives, lanes)
    };

    // Exercise both the inline stack path (`16 <= INLINE_SPLIT_LANES`) and the
    // heap fallback (`INLINE_SPLIT_LANES + 2`).
    for n in [16usize, INLINE_SPLIT_LANES + 2] {
        let (group, lanes) = make_group(n);
        let submitted: Vec<usize> = (0..n).collect();
        let lengths: Vec<Option<usize>> = (0..n)
            .map(|i| if i % 2 == 0 { Some(1) } else { Some(8) })
            .collect();
        let plan = RoundPlan {
            named: make_verifier(n, n * 4),
            lengths,
            submitted,
            total_rows: n * 4,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let conf_rows: Vec<&[f32]> = vec![&high_conf[..]; n];
        let conf_matrix = FeedbackMatrix::from_rows(&conf_rows);

        Serving::with_split_lane_inputs(&plan, &lanes, &group, &conf_matrix, true, |inputs| {
            assert_eq!(inputs.len(), n);
            for (row, input) in inputs.iter().enumerate() {
                assert_eq!(input.slot, row);
                if row % 2 == 0 {
                    assert_eq!(input.ceiling, 1);
                    assert!(
                        input.confidence.is_empty(),
                        "row {row} with ceiling == 1 must omit confidence slice"
                    );
                } else {
                    assert_eq!(input.ceiling, 8);
                    assert_eq!(input.confidence, &high_conf[..]);
                }
            }
        });

        Serving::with_split_lane_inputs(&plan, &lanes, &group, &conf_matrix, false, |inputs| {
            assert!(inputs.iter().all(|input| input.confidence.is_empty()));
        });
    }
}

#[test]
fn masked_midpoint_confidence_plan_enforces_every_deferral_and_fallback_gate() {
    let mut non_device_prefix = make_verifier(64, 256);
    non_device_prefix.device_prefix = false;
    let v128 = make_verifier(64, 128);
    let v256 = make_verifier(64, 256);
    let one = [v256.clone()];
    let two = [v128.clone(), v256.clone()];

    // 1. Settled DP-EP masked wave (`confidence_verifiers == None`, `dp_ep_retro_rungs_present == true`):
    //    defers midpoint confidence D2H to post-verify readback.
    let dp_ep_settled = MaskedMidpointConfidencePlan::resolve(
        false, true, false, false, None, &v256, None, true, false, true, true, false,
    );
    assert_eq!(
        dp_ep_settled.settled_verify,
        Some((None, SplitVerifyReason::WorldElected))
    );
    assert!(!dp_ep_settled.masked_hetero_retro);
    assert!(dp_ep_settled.defer_conf_to_verify);
    assert!(!dp_ep_settled.read_conf_midpoint);
    assert!(dp_ep_settled.read_conf_post_verify);

    // 2. Settled multi-rung HeteroSplit masked wave: defers midpoint D2H and arms
    //    post-verify retrospective audit.
    let hetero_settled = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        true,
        true,
        Some((1, SplitVerifyReason::Dinkelbach)),
        &v256,
        Some(&two),
        false,
        false,
        true,
        true,
        false,
    );
    assert_eq!(
        hetero_settled.settled_verify,
        Some((Some(1), SplitVerifyReason::Dinkelbach))
    );
    assert!(hetero_settled.masked_hetero_retro);
    assert!(hetero_settled.defer_conf_to_verify);
    assert!(!hetero_settled.read_conf_midpoint);
    assert!(hetero_settled.read_conf_post_verify);

    // 3. Settled single-rung HeteroSplit without feedback: defers without reading
    //    unneeded post-verify confidence (`masked_hetero_retro == false`).
    let hetero_single = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        true,
        true,
        Some((0, SplitVerifyReason::SingleCandidate)),
        &v256,
        Some(&one),
        false,
        false,
        true,
        true,
        false,
    );
    assert!(!hetero_single.masked_hetero_retro);
    assert!(hetero_single.defer_conf_to_verify);
    assert!(!hetero_single.read_conf_midpoint);
    assert!(!hetero_single.read_conf_post_verify);

    // 4. Un-settled multi-rung HeteroSplit (`hetero_predicted == None`): keeps
    //    midpoint readback and does not defer.
    let hetero_unsettled = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        true,
        true,
        None,
        &v256,
        Some(&two),
        false,
        false,
        true,
        true,
        false,
    );
    assert_eq!(hetero_unsettled.settled_verify, None);
    assert!(!hetero_unsettled.defer_conf_to_verify);
    assert!(hetero_unsettled.read_conf_midpoint);
    assert!(!hetero_unsettled.read_conf_post_verify);

    // 5. Fail-closed gates: capture active, `!device_prefix`, or `!mtp_confidence`
    //    all disable deferral and fall back cleanly to midpoint readback.
    let capture_on = MaskedMidpointConfidencePlan::resolve(
        true, true, false, false, None, &v256, None, true, false, true, true, false,
    );
    assert_eq!(capture_on.settled_verify, None);
    assert!(!capture_on.defer_conf_to_verify);
    assert!(capture_on.read_conf_midpoint);
    assert!(!capture_on.read_conf_post_verify);

    let no_dev_prefix = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        false,
        false,
        None,
        &non_device_prefix,
        None,
        true,
        false,
        true,
        true,
        false,
    );
    assert!(!no_dev_prefix.defer_conf_to_verify);
    assert!(no_dev_prefix.read_conf_midpoint);
    assert!(!no_dev_prefix.read_conf_post_verify);

    let no_conf = MaskedMidpointConfidencePlan::resolve(
        false, true, false, false, None, &v256, None, true, false, false, true, false,
    );
    assert!(!no_conf.defer_conf_to_verify);
    assert!(no_conf.read_conf_midpoint);
    assert!(!no_conf.read_conf_post_verify);

    // 6. Active SA tail (`sa_active == true`): multi-rung HeteroSplit must NOT
    //    settle/bypass `choose_hetero_split_verifier_with_sa`, and single-rung /
    //    WorldElected SA waves keep midpoint `proposal_confidence` readback so
    //    `build_midpoint_preview` gets live per-lane hazards.
    let sa_hetero = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        true,
        true,
        Some((1, SplitVerifyReason::Dinkelbach)),
        &v256,
        Some(&two),
        false,
        false,
        true,
        true,
        true,
    );
    assert_eq!(sa_hetero.settled_verify, None);
    assert!(!sa_hetero.defer_conf_to_verify);
    assert!(sa_hetero.read_conf_midpoint);
    assert!(!sa_hetero.read_conf_post_verify);

    let sa_single = MaskedMidpointConfidencePlan::resolve(
        false,
        false,
        false,
        false,
        None,
        &v256,
        Some(&one),
        false,
        false,
        true,
        true,
        true,
    );
    assert_eq!(
        sa_single.settled_verify,
        Some((Some(0), SplitVerifyReason::SingleCandidate))
    );
    assert!(!sa_single.defer_conf_to_verify);
    assert!(sa_single.read_conf_midpoint);
    assert!(!sa_single.read_conf_post_verify);

    let sa_world_elected = MaskedMidpointConfidencePlan::resolve(
        false, true, false, false, None, &v256, None, false, false, true, true, true,
    );
    assert_eq!(
        sa_world_elected.settled_verify,
        Some((None, SplitVerifyReason::WorldElected))
    );
    assert!(!sa_world_elected.defer_conf_to_verify);
    assert!(sa_world_elected.read_conf_midpoint);
    assert!(!sa_world_elected.read_conf_post_verify);
}

#[test]
fn sa_tail_context_gates_on_packed_headroom_and_lane_eligibility() {
    use crate::mtp_width::WidthReason;
    use crate::serve::tests::{mtp_advanced_live, replay_serving};
    use crate::session::sa_extension::SaExtensionBuffers;

    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    let sa_buffers = Some(SaExtensionBuffers {
        drafts_va: 0x1000,
        lengths_va: 0x2000,
        prefix_limits_va: 0x3000,
        packed_drafts_va: 0x4000,
        max_batch: 256,
        prop_depth: 5,
        ext_depth: 10,
    });

    let mk_graph =
        |name: &str, batch: usize, width: usize, drafts: usize, packed: usize| NamedSpecGraph {
            name: name.into(),
            graph: ember_core::mtp::SpecGraph {
                batch,
                width,
                drafts,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: width as u64,
            draft_cursor_lag: None,
        };

    // Build 256 normal lanes each with ample KV pages & output budget.
    let mut group = Vec::with_capacity(256);
    let mut lanes = Vec::with_capacity(256);
    for i in 0..256usize {
        let (mut live, _, _) = mtp_advanced_live(10 + i, 6, 128, &[]);
        live.pages = vec![0, 1];
        let sidecar = live.mtp.clone().expect("mtp sidecar");
        lanes.push(sidecar);
        group.push(live);
    }

    // 1. Saturated C=1024 (`B=256, W_prop=6, P_max=1536`, `256 * 6 == 1536`):
    //    - With `mtp_confidence = true` (production serving), unified host waterfill
    //      can reallocate low-confidence DSpark tails into high-survival SA tails
    //      whenever `submitted + prop_width <= P_max` (`262 <= 1536`), unlocking SA at C=1024.
    //    - Without `mtp_confidence` (or under `deterministic`), falls back to strict
    //      `proposal_base_tokens < P_max` -> returns `None` to preserve Chain.
    let prop256 = mk_graph("packed-proposal256x6-drafts5", 256, 6, 5, 256);
    let ver256 = [
        mk_graph("packed-verify256x16-drafts5-tokens768", 256, 16, 5, 768),
        mk_graph("packed-verify256x16-drafts5-tokens1536", 256, 16, 5, 1536),
    ];
    let plan256 = RoundPlan {
        named: prop256.clone(),
        lengths: vec![Some(6); 256],
        submitted: (0..256).collect(),
        total_rows: 256 * 6,
        width_reason: Some(WidthReason::Incumbent),
        probe: false,
        ledger_decision: None,
    };
    serving.mtp_confidence = false;
    assert!(
        serving
            .sa_tail_context_with_buffers(
                sa_buffers,
                &prop256,
                Some(&ver256),
                &ver256[1],
                &plan256,
                &lanes,
                &group,
            )
            .is_none(),
        "without mtp_confidence, saturated B=256 P=1536 preserves Chain"
    );
    serving.mtp_confidence = true;
    let c1024_active = serving
        .sa_tail_context_with_buffers(
            sa_buffers,
            &prop256,
            Some(&ver256),
            &ver256[1],
            &plan256,
            &lanes,
            &group,
        )
        .expect("with mtp_confidence, saturated C=1024 (256+6<=1536) unlocks unified SA");
    assert_eq!(c1024_active.1, 16);
    assert_eq!(c1024_active.2, 10);

    // Even with `mtp_confidence = true`, a width-1 rung (`P_max = 256 < 256 + 6`)
    // cannot fit even one SA token and preserves Chain.
    let ver256_w1 = [mk_graph(
        "packed-verify256x16-drafts5-tokens256",
        256,
        16,
        5,
        256,
    )];
    assert!(
        serving
            .sa_tail_context_with_buffers(
                sa_buffers,
                &prop256,
                Some(&ver256_w1),
                &ver256_w1[0],
                &plan256,
                &lanes,
                &group,
            )
            .is_none(),
        "B=256 P=256 (< 256+6) cannot fit any SA token and must preserve Chain"
    );

    // 2. Non-saturated wave (`B=256, L=200, P_max=1536`, `200 * 6 = 1200 < 1536`):
    //    headroom exists -> SA tail activates (`Some((_, 16, 10))`).
    let plan200 = RoundPlan {
        named: prop256.clone(),
        lengths: (0..256).map(|i| (i < 200).then_some(6)).collect(),
        submitted: (0..200).collect(),
        total_rows: 200 * 6,
        width_reason: Some(WidthReason::Incumbent),
        probe: false,
        ledger_decision: None,
    };
    let active = serving
        .sa_tail_context_with_buffers(
            sa_buffers,
            &prop256,
            Some(&ver256),
            &ver256[1],
            &plan200,
            &lanes,
            &group,
        )
        .expect("B=256 L=200 P=1536 has 336 tokens of SA headroom");
    assert_eq!(active.1, 16);
    assert_eq!(active.2, 10);

    // 3. Headroom exists, but every submitted lane has `base_lim == 1` (width-1):
    //    no lane can legally extend -> returns `None` to preserve Chain.
    let plan_w1 = RoundPlan {
        named: prop256.clone(),
        lengths: (0..256).map(|i| (i < 64).then_some(1)).collect(),
        submitted: (0..64).collect(),
        total_rows: 64,
        width_reason: Some(WidthReason::Incumbent),
        probe: false,
        ledger_decision: None,
    };
    assert!(
        serving
            .sa_tail_context_with_buffers(
                sa_buffers,
                &prop256,
                Some(&ver256),
                &ver256[1],
                &plan_w1,
                &lanes,
                &group,
            )
            .is_none(),
        "all width-1 lanes cannot extend via SA and must preserve Chain"
    );
}

#[test]
fn serving_deferred_post_verify_confidence_audit_drives_dp_ep_and_hetero_controllers() {
    use crate::mtp_serve::dp_ep_split_depth::{DpEpSplitRankOutcome, MAX_DP_EP_SPLIT_RUNGS};
    use crate::mtp_serve::split_depth::SPLIT_COST_PROBE_SAMPLES;
    use crate::serve::tests::replay_serving;
    use crate::session::FeedbackMatrix;
    use std::sync::Arc;

    let batch = 16usize;
    let rungs = [32usize, 64, 96, 128];
    let walls = [10_000u64, 12_500, 16_000, 22_000];
    let verifiers: Vec<NamedSpecGraph> = rungs.iter().map(|&p| make_verifier(batch, p)).collect();
    let proposal = NamedSpecGraph {
        name: format!("packed-proposal{batch}x8-drafts7"),
        graph: ember_core::mtp::SpecGraph {
            batch,
            width: 8,
            drafts: 7,
            packed: batch * 8,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
    };

    let mut serving = replay_serving(false, &[], false);
    serving.mtp_confidence = true;
    let dp_ep_world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        std::time::Duration::from_secs(5),
    )
    .expect("DP4-EP4 RankWorld");
    dp_ep_world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP4-EP4 contract"),
        )
        .expect("install DP4-EP4");
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&dp_ep_world));

    let group: Vec<Live> = (0..batch)
        .map(|slot| {
            let (mut l, _, _) = crate::serve::tests::mtp_advanced_live(41 + slot, 7, 512, &[]);
            l.slot = slot as i64;
            l
        })
        .collect();
    let lanes: Vec<crate::mtp_serve::ServingLane> =
        group.iter().map(|l| l.mtp.clone().unwrap()).collect();
    let verify_plan = RoundPlan {
        named: verifiers[2].clone(),
        lengths: vec![Some(8); batch],
        submitted: (0..batch).collect(),
        total_rows: batch * 8,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };

    // 1. Calibrate & settle `dp_ep_world.dp_ep_split` via real `RankWorld` outcomes & bids.
    let mut step = 1u64;
    for (ri, (&p, &w)) in rungs.iter().zip(walls.iter()).enumerate() {
        let emitted = match ri {
            0 => batch + batch / 2,
            1 => batch * 2,
            2 => batch * 3,
            _ => batch * 3 + batch / 16,
        };
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            for r in 0..4 {
                dp_ep_world.dp_ep_split.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch,
                        packed: p,
                        submitted_lanes: batch,
                        emitted_tokens: emitted,
                        wall_us: w,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
    }
    let high_conf = [0.92f32, 0.88, 0.84, 0.78, 0.72, 0.65, 0.58];
    let low_conf = [0.10f32, 0.06, 0.04, 0.02, 0.01, 0.01, 0.01];
    let high_rows: Vec<&[f32]> = vec![&high_conf[..]; batch];
    let low_rows: Vec<&[f32]> = vec![&low_conf[..]; batch];
    serving
        .wave_ahead
        .restore_matrices(Some(FeedbackMatrix::from_rows(&high_rows)), None);
    let mut packeds_arr = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    packeds_arr[..4].copy_from_slice(&rungs);
    let dp_ep_retro = Some((4usize, 128usize, packeds_arr));

    // Settle DP-EP world via midpoint agreement waves.
    let mut settled_packed = None;
    for _ in 0..8 {
        if let Some(p) = dp_ep_world.dp_ep_split.predict_chained_packed(
            batch,
            batch * 4,
            0b1111,
            &rungs,
            batch,
            rungs[0],
            128,
            128,
        ) {
            settled_packed = Some(p);
            break;
        }
        let bid = serving.build_dp_ep_split_bid_for_packeds(
            batch,
            128,
            &rungs,
            &verify_plan,
            &lanes,
            &group,
            true,
        );
        std::thread::scope(|scope| {
            for r in 0..4 {
                let world_ref = Arc::clone(&dp_ep_world);
                let rank_bid = bid.clone();
                scope.spawn(move || {
                    world_ref
                        .dp_ep_split
                        .agree(r, rank_bid)
                        .expect("DP-EP midpoint agree")
                });
            }
        });
    }
    let settled_p = settled_packed.expect("DP-EP world must settle");

    // Non-deferred plan must NOT read confidence or bump readback counter.
    let no_defer = MaskedMidpointConfidencePlan::resolve(
        true,
        true,
        false,
        false,
        None,
        &verifiers[2],
        None,
        true,
        false,
        true,
        true,
        false,
    );
    let readbacks_before = serving.spec_boundary_waits.readbacks;
    assert_eq!(
        serving.finish_deferred_split_confidence_audit(
            no_defer,
            dp_ep_retro,
            &proposal,
            None,
            settled_p,
            &verify_plan,
            &lanes,
            &group,
            25_000,
            None,
            |_| panic!("non-deferred plan must not invoke post-verify confidence read"),
        ),
        None
    );
    assert_eq!(serving.spec_boundary_waits.readbacks, readbacks_before);

    // Settled masked DP-EP plan defers confidence read to post-verify and records
    // bids for every rank; a confidence regime shift to `low_conf` must force
    // fallback on the very next `predict_chained_packed`.
    let dp_ep_plan = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        false,
        false,
        None,
        &verifiers[2],
        None,
        true,
        false,
        true,
        true,
        false,
    );
    assert!(dp_ep_plan.read_conf_post_verify);
    for r in 0..4 {
        serving.rank = r;
        let present = serving.finish_deferred_split_confidence_audit(
            dp_ep_plan,
            dp_ep_retro,
            &proposal,
            None,
            settled_p,
            &verify_plan,
            &lanes,
            &group,
            25_000,
            None,
            |s| {
                s.wave_ahead
                    .restore_matrices(Some(FeedbackMatrix::from_rows(&low_rows)), None);
                Ok(true)
            },
        );
        assert_eq!(present, Some(true));
    }
    assert_eq!(serving.spec_boundary_waits.readbacks, readbacks_before + 4);
    assert_eq!(
        dp_ep_world.dp_ep_split.predict_chained_packed(
            batch,
            batch * 4,
            0b1111,
            &rungs,
            batch,
            rungs[0],
            128,
            128,
        ),
        None,
        "post-verify DP-EP low-confidence bids recorded through Serving must force fallback"
    );

    // 2. Settled multi-rung HeteroSplit masked deferral driven directly through Serving.
    serving.rank = 0;
    for (&p, &w) in rungs.iter().zip(walls.iter()) {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            serving
                .mtp_split_depth
                .observe_round(batch, p, 3_000, 500, w, true, p / 2, &[]);
        }
    }
    let hetero_ctx = HeteroSplitPhase2Context {
        gate_label: "hetero-test".into(),
        fingerprint: ember_cuda::BatchFingerprint::unshaped(),
        verify_budget: 128,
        prefill_floor_us: Some(15_000),
    };
    serving
        .wave_ahead
        .restore_matrices(Some(FeedbackMatrix::from_rows(&high_rows)), None);
    let (live_idx, live_choice) = serving
        .choose_hetero_split_verifier(
            &proposal,
            &verifiers,
            &verify_plan,
            &lanes,
            &group,
            true,
            3_000,
            &hetero_ctx,
        )
        .unwrap();
    for _ in 0..crate::mtp_serve::dp_ep_split_depth::SPLIT_CHAIN_WARMUP_STREAK {
        serving.mtp_split_depth.observe_hetero_midpoint_with_draft(
            batch,
            hetero_ctx.verify_budget,
            hetero_ctx.prefill_floor_us,
            3_000,
            &verifiers,
            live_choice,
        );
    }
    let pred = serving
        .mtp_split_depth
        .predict_hetero_chained_index(
            batch,
            hetero_ctx.verify_budget,
            hetero_ctx.prefill_floor_us,
            &verifiers,
            batch * 8,
        )
        .expect("HeteroSplit must settle");
    assert_eq!(pred.0, live_idx);

    let hetero_plan = MaskedMidpointConfidencePlan::resolve(
        false,
        true,
        true,
        true,
        Some(pred),
        &verifiers[live_idx],
        Some(&verifiers),
        false,
        false,
        true,
        true,
        false,
    );
    assert!(hetero_plan.read_conf_post_verify);
    // Steady post-verify confidence keeps HeteroSplit settled.
    let present = serving.finish_deferred_split_confidence_audit(
        hetero_plan,
        None,
        &proposal,
        Some(&verifiers),
        verifiers[live_idx].graph.packed,
        &verify_plan,
        &lanes,
        &group,
        3_000,
        Some(&hetero_ctx),
        |s| {
            s.wave_ahead
                .restore_matrices(Some(FeedbackMatrix::from_rows(&high_rows)), None);
            Ok(true)
        },
    );
    assert_eq!(present, Some(true));
    assert!(serving
        .mtp_split_depth
        .predict_hetero_chained_index(
            batch,
            hetero_ctx.verify_budget,
            hetero_ctx.prefill_floor_us,
            &verifiers,
            batch * 8,
        )
        .is_some());

    // Confidence read error fails closed (`Some(false)`) and resets stability immediately.
    let err_present = serving.finish_deferred_split_confidence_audit(
        hetero_plan,
        None,
        &proposal,
        Some(&verifiers),
        verifiers[live_idx].graph.packed,
        &verify_plan,
        &lanes,
        &group,
        3_000,
        Some(&hetero_ctx),
        |_| anyhow::bail!("injected post-verify read failure"),
    );
    assert_eq!(err_present, Some(false));
    assert_eq!(
        serving.mtp_split_depth.predict_hetero_chained_index(
            batch,
            hetero_ctx.verify_budget,
            hetero_ctx.prefill_floor_us,
            &verifiers,
            batch * 8,
        ),
        None,
        "post-verify confidence error must reset HeteroSplit stability immediately"
    );
}

#[test]
fn classify_pre_launch_split_masks_early_exits_and_avoids_redundant_shadow_work() {
    use crate::packed_mask_contract::Layout;
    use crate::serve::mtp::packed_mask::{MaskLane, PackedMasks};
    use crate::serve::native::NativeStream;
    use crate::serve::tests::replay_serving;
    use ember_core::tool_parser::{NativeToolFormat, ParserConfig};
    use std::sync::Arc;

    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5,"hello":7}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false},{"id":8,"content":"</think>","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    );
    let mut auto_cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    auto_cfg.declared_tools = Some(vec!["run".into()]);
    let mut open_cfg = auto_cfg.clone();
    open_cfg.starts_in_tool_calls = true;

    let n = 32usize;
    let mut serving = replay_serving(false, &[], false);
    serving.packed_masks = Some(
        PackedMasks::new(
            Layout {
                batch: n,
                depth: 7,
                width: 8,
                words: 1,
                drafts_va: 4096,
                mask_va: 8192,
            },
            Arc::clone(&tokenizer),
        )
        .unwrap(),
    );

    let build_wave = |first_open: bool, limit_all: usize| {
        let mut group = Vec::with_capacity(n);
        let mut lanes = Vec::with_capacity(n);
        for slot in 0..n {
            let (mut l, _, _) = crate::serve::tests::mtp_advanced_live(7, 7, 512, &[]);
            l.slot = slot as i64;
            let cfg = if first_open && slot == 0 {
                &open_cfg
            } else {
                &auto_cfg
            };
            let reasoning = !(first_open && slot == 0);
            let mut native = NativeStream::new(cfg.clone(), "call_");
            native.mask = MaskLane::new(cfg, reasoning, &[5], &[]);
            l.native = Some(native);
            let mut sl = l.mtp.clone().unwrap();
            sl.lane.text = if first_open && slot == 0 {
                vec![0, 6, 1]
            } else {
                vec![7, 7, 7, 7]
            };
            lanes.push(sl);
            group.push(l);
        }
        let plan = RoundPlan {
            named: make_verifier(n, n * limit_all),
            lengths: vec![Some(limit_all); n],
            submitted: (0..n).collect(),
            total_rows: n * limit_all,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        (group, lanes, plan)
    };

    // 1. All lanes unconstrained (`limit = 2` in prompt-opened reasoning): catches up
    //    all 32 lanes once and returns `(false, AllCaughtUp)`.
    let (mut group_ok, lanes_ok, plan_ok) = build_wave(false, 2);
    let (draft_dep, prep) =
        serving.classify_pre_launch_split_masks(&plan_ok, &lanes_ok, &mut group_ok, 2);
    assert!(!draft_dep);
    assert!(matches!(prep, PreLaunchMaskPrepare::AllCaughtUp));

    // 2. Lane 0 is an open DSML frame: must stop IMMEDIATELY at lane 0 (`Partial`),
    //    without parsing lanes `1..32` on the pre-launch critical path.
    let (mut group_mixed, mut lanes_mixed, plan_mixed) = build_wave(true, 8);
    // Give lane 15 a generation mismatch: if pre-launch did NOT early-exit at lane 0,
    // it would touch lane 15 and return `Failed` instead of `Partial`.
    lanes_mixed[15].lane.generation = 999;
    let _ = serving.packed_masks.as_ref().unwrap().catch_up_lane(
        (15, 1),
        &[7],
        group_mixed[15]
            .native
            .as_mut()
            .unwrap()
            .mask
            .as_deref_mut()
            .unwrap(),
    );
    let (draft_dep, prep) =
        serving.classify_pre_launch_split_masks(&plan_mixed, &lanes_mixed, &mut group_mixed, 8);
    assert!(draft_dep);
    assert!(
        matches!(prep, PreLaunchMaskPrepare::Partial),
        "must early-exit at lane 0 without touching lane 15 before Phase-1 launch"
    );
    // Phase-1 shadow then finishes catching up remaining lanes and surfaces lane 15's error.
    assert!(serving
        .prepare_split_masks_in_shadow(&plan_mixed, &lanes_mixed, &mut group_mixed)
        .is_err());

    // 3. Generation error on lane 0 surfaces directly as `(true, Failed(err))`
    //    (not swallowed) so the caller defers it without rescanning.
    let (mut group_err, mut lanes_err, plan_err) = build_wave(false, 2);
    let _ = serving.packed_masks.as_ref().unwrap().catch_up_lane(
        (0, 1),
        &[7],
        group_err[0]
            .native
            .as_mut()
            .unwrap()
            .mask
            .as_deref_mut()
            .unwrap(),
    );
    lanes_err[0].lane.generation = 777;
    let (draft_dep, prep) =
        serving.classify_pre_launch_split_masks(&plan_err, &lanes_err, &mut group_err, 2);
    assert!(draft_dep);
    assert!(matches!(prep, PreLaunchMaskPrepare::Failed(_)));
}

#[test]
#[ignore]
fn pre_launch_mask_classify_early_exit_offcard_ab_c64_to_c2048() {
    use crate::packed_mask_contract::Layout;
    use crate::serve::mtp::packed_mask::{MaskLane, PackedMasks};
    use crate::serve::native::NativeStream;
    use crate::serve::tests::replay_serving;
    use ember_core::tool_parser::{NativeToolFormat, ParserConfig};
    use std::sync::Arc;

    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5,"hello":7}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false},{"id":8,"content":"</think>","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    );
    let mut auto_cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    auto_cfg.declared_tools = Some(vec!["run".into()]);
    let mut open_cfg = auto_cfg.clone();
    open_cfg.starts_in_tool_calls = true;

    let iters = 400usize;
    for &(label, batch) in &[
        ("C64-b16", 16usize),
        ("C256-b64", 64),
        ("C512-b128", 128),
        ("C1024-b256", 256),
        ("C2048-b512", 512),
    ] {
        let mut serving = replay_serving(false, &[], false);
        serving.packed_masks = Some(
            PackedMasks::new(
                Layout {
                    batch,
                    depth: 7,
                    width: 8,
                    words: 1,
                    drafts_va: 4096,
                    mask_va: 8192,
                },
                Arc::clone(&tokenizer),
            )
            .unwrap(),
        );
        let plan = RoundPlan {
            named: make_verifier(batch, batch * 4),
            lengths: vec![Some(8); batch],
            submitted: (0..batch).collect(),
            total_rows: batch * 4,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let mut group = Vec::with_capacity(batch);
        let mut lanes = Vec::with_capacity(batch);
        for slot in 0..batch {
            let (mut l, _, _) = crate::serve::tests::mtp_advanced_live(7, 7, 512, &[]);
            l.slot = slot as i64;
            let cfg = if slot == 0 { &open_cfg } else { &auto_cfg };
            let mut native = NativeStream::new(cfg.clone(), "call_");
            native.mask = MaskLane::new(cfg, slot != 0, &[5], &[]);
            l.native = Some(native);
            let mut sl = l.mtp.clone().unwrap();
            sl.lane.text = if slot == 0 { vec![0, 6, 1] } else { vec![7; 6] };
            lanes.push(sl);
            group.push(l);
        }
        let reset_masks = |group: &mut [Live]| {
            for (slot, live) in group.iter_mut().enumerate() {
                let cfg = if slot == 0 { &open_cfg } else { &auto_cfg };
                live.native.as_mut().unwrap().mask = MaskLane::new(cfg, slot != 0, &[5], &[]);
            }
        };

        // Pre-launch critical-path cost when every wave commits 6 new tokens per lane
        // and lane 0 has an open DSML frame: legacy caught up all `batch` lanes pre-launch,
        // whereas `classify_pre_launch_split_masks` early-exits at lane 0 (`Partial`).
        let mut base_pre_ns = 0u128;
        let mut new_pre_ns = 0u128;
        for _ in 0..iters {
            reset_masks(&mut group);
            let t0 = std::time::Instant::now();
            serving
                .prepare_split_masks_in_shadow(&plan, &lanes, &mut group)
                .unwrap();
            base_pre_ns += t0.elapsed().as_nanos();

            reset_masks(&mut group);
            let t1 = std::time::Instant::now();
            let (dep, prep) = serving.classify_pre_launch_split_masks(&plan, &lanes, &mut group, 8);
            new_pre_ns += t1.elapsed().as_nanos();
            assert!(dep && matches!(prep, PreLaunchMaskPrepare::Partial));
        }
        let base_us = base_pre_ns as f64 / (iters as f64 * 1_000.0);
        let new_us = new_pre_ns as f64 / (iters as f64 * 1_000.0);
        eprintln!(
            "Ember Pre-Launch Mask Classify Early-Exit A/B [{label}]: full_prelaunch={base_us:.2} us -> early_exit={new_us:.2} us ({:.1}x)",
            base_us / new_us.max(0.001)
        );
    }
}

#[test]
fn masked_settled_dp_ep_offcard_midpoint_deferral_ab_c64_to_c2048() {
    use crate::mtp_serve::dp_ep_split_depth::{DpEpSplitRankOutcome, DpEpSplitWorldController};
    use crate::mtp_serve::split_depth::SPLIT_COST_PROBE_SAMPLES;

    // Compare pre-change DP-EP masked waves (even after `#2181` settles the
    // verifier, active DSML ranks still waited on `proposal_confidence` D2H and
    // computed the full 16..512-lane causal rung matrix synchronously at
    // midpoint before launching Phase 2) vs post-change deferred post-verify
    // auditing (zero `proposal_confidence` midpoint wait and zero midpoint
    // causal-matrix CPU compute on every settled masked DP-EP wave).
    for &(label, batch, rungs, walls) in &[
        (
            "C64-b16",
            16usize,
            [32usize, 64, 96, 128],
            [10_000u64, 12_500, 16_000, 22_000],
        ),
        (
            "C256-b64",
            64,
            [128, 256, 384, 512],
            [12_000, 15_000, 19_000, 26_000],
        ),
        (
            "C512-b128",
            128,
            [256, 512, 768, 1024],
            [15_000, 19_000, 25_000, 34_000],
        ),
        (
            "C1024-b256",
            256,
            [512, 768, 1024, 1536],
            [20_000, 24_000, 30_000, 42_000],
        ),
        (
            "C2048-b512",
            512,
            [768, 1024, 1536, 2048],
            [26_000, 31_000, 40_000, 54_000],
        ),
    ] {
        let max_p = rungs[3];
        let high_conf = [0.92f32, 0.88, 0.84, 0.78, 0.72, 0.65, 0.58];
        let low_conf = [0.18f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];
        let ctrl = SplitDepthController::default();
        let mut world = DpEpSplitWorldController::new(4);

        let mut step = 1u64;
        for (ri, (&p, &w)) in rungs.iter().zip(walls.iter()).enumerate() {
            let emitted = match ri {
                0 => batch + batch / 2,
                1 => batch * 2,
                2 => batch * 3,
                _ => batch * 3 + batch / 16,
            };
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch,
                            packed: p,
                            submitted_lanes: batch,
                            emitted_tokens: emitted,
                            wall_us: w,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        world.clear_refresh_counters();
        let mut deferred_waves = 0usize;
        let mut midpoint_conf_waves = 0usize;
        let mut baseline_mid_cpu_ns = 0u128;
        let mut deferred_mid_cpu_ns = 0u128;

        for wave in 0..120usize {
            let conf = if wave < 60 { &high_conf } else { &low_conf };
            let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
                .map(|s| SplitLaneInput {
                    slot: s,
                    generation: 1,
                    ceiling: 8,
                    confidence: conf,
                })
                .collect();

            // Baseline: every wave computes causal rung matrix synchronously at midpoint.
            let t_base = std::time::Instant::now();
            let (exp, de) = ctrl.causal_rung_matrix(&lanes, &rungs);
            let bid = DpEpSplitMidpointBid::active(batch, max_p, &lanes, &rungs, exp, de);
            baseline_mid_cpu_ns += t_base.elapsed().as_nanos();

            if world
                .predict_chained_packed(
                    batch,
                    batch * 4,
                    0b1111,
                    &rungs,
                    batch,
                    rungs[0],
                    max_p,
                    max_p,
                )
                .is_some()
            {
                // Deferred masked path: 0 ns causal-matrix compute and 0
                // `proposal_confidence` readback wait at midpoint; bid runs post-verify.
                deferred_waves += 1;
                for r in 0..4 {
                    world.record_chained_bid(r, bid.clone());
                }
            } else {
                midpoint_conf_waves += 1;
                let t_mid = std::time::Instant::now();
                let (exp2, de2) = ctrl.causal_rung_matrix(&lanes, &rungs);
                let live_bid =
                    DpEpSplitMidpointBid::active(batch, max_p, &lanes, &rungs, exp2, de2);
                deferred_mid_cpu_ns += t_mid.elapsed().as_nanos();
                let bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| live_bid.clone());
                let _ = world.elect(&bids, step);
                step += 1;
            }
        }
        let elision_pct = 100.0 * deferred_waves as f64 / 120.0;
        let base_us = baseline_mid_cpu_ns as f64 / (120.0 * 1_000.0);
        let new_us = deferred_mid_cpu_ns as f64 / (120.0 * 1_000.0);
        let (_, fallbacks) = world.chain_stats();
        eprintln!(
            "Ember Masked DP-EP Midpoint Deferral A/B [{label}]: deferred={deferred_waves}/120 ({elision_pct:.1}%), midpoint_conf_waits=120->{midpoint_conf_waves}, midpoint_causal_cpu={base_us:.1}->{new_us:.1} us/wave, regime_fallbacks={fallbacks}"
        );
        assert!(
            elision_pct >= 80.0,
            "[{label}] expected >=80% midpoint deferral on settled masked DP-EP waves, got {elision_pct:.1}%"
        );
        assert!(
            fallbacks >= 1,
            "[{label}] expected retrospective audit to catch wave-60 regime shift"
        );
    }
}

#[test]
fn wide_split_sa_mask_policy_unlocks_unconstrained_dsml_and_fails_closed_on_open_or_stale() {
    use crate::packed_mask_contract::Layout;
    use crate::serve::native::NativeStream;
    use std::sync::Arc;

    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            &zstd::stream::decode_all(
                std::fs::read(
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
                )
                .expect("read frozen DSV41 tokenizer")
                .as_slice(),
            )
            .expect("decompress tokenizer"),
        )
        .expect("load tokenizer"),
    );
    let eos = tokenizer
        .special_id("<｜end▁of▁sentence｜>")
        .expect("EOS token");
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        },
    );
    config.declared_tools = Some(vec!["bash".to_string()]);
    config.reject_duplicate_parameters = true;
    let layout = Layout {
        batch: 2,
        width: 16,
        depth: 5,
        words: tokenizer.id_bound().div_ceil(32),
        mask_va: 0x10_0000,
        drafts_va: 0x20_0000,
    };
    let masks = crate::serve::mtp::packed_mask::PackedMasks::new(layout, Arc::clone(&tokenizer))
        .expect("packed masks");

    use crate::mtp_serve::sa_tail::SaMaskPolicy;
    let (mut live, _, _) = crate::serve::tests::mtp_advanced_live(0, 6, 128, &[]);
    // 1. Unmasked lane: full SA with no token filter.
    assert!(super::lane_mask_may_allow_sa(&live, 0));
    assert_eq!(super::lane_mask_sa_policy(&live, 0), SaMaskPolicy::Unmasked);

    // 2. Active DSML lane in reasoning: pre-launch allowed, midpoint returns
    //    `AllOnesPlain` when caught up, and fails closed if stale/uncaught-up.
    let mut reasoning_mask =
        crate::serve::MaskLane::new(&config, true, &[eos], &[]).expect("reasoning mask lane");
    let reasoning_ids = tokenizer.encode("Thinking step").unwrap();
    masks
        .catch_up_lane((live.slot, 1), &reasoning_ids, &mut reasoning_mask)
        .unwrap();
    let mut native = NativeStream::new(config.clone(), "call_");
    native.mask = Some(reasoning_mask);
    live.native = Some(native);
    assert!(super::lane_mask_may_allow_sa(&live, reasoning_ids.len()));
    assert_eq!(
        super::lane_mask_sa_policy(&live, reasoning_ids.len()),
        SaMaskPolicy::AllOnesPlain
    );
    assert_eq!(
        super::lane_mask_sa_policy(&live, reasoning_ids.len() + 1),
        SaMaskPolicy::Forbidden
    );

    // 3. Active open-frame DSML invoke header: caught-up blocks both pre-launch
    //    and midpoint, while uncommitted tokens keep pre-launch optimistic so
    //    shadow catch-up can discover entry into `Mode::DsmlValue` or frame close.
    let mut open_mask =
        crate::serve::MaskLane::new(&config, true, &[eos], &[]).expect("open mask lane");
    let open_ids = tokenizer
        .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">")
        .unwrap();
    masks
        .catch_up_lane((live.slot, 1), &open_ids, &mut open_mask)
        .unwrap();
    live.native.as_mut().unwrap().mask = Some(open_mask);
    assert!(!super::lane_mask_may_allow_sa(&live, open_ids.len()));
    assert!(super::lane_mask_may_allow_sa(&live, open_ids.len() + 1));
    assert_eq!(
        super::lane_mask_sa_policy(&live, open_ids.len()),
        SaMaskPolicy::Forbidden
    );

    // 4. Active `Mode::DsmlValue` body: both pre-launch and midpoint allow
    //    16-wide `DsmlValueStopsOnly` SA with exact byte headroom + stop_ids,
    //    and fail closed if uncaught-up.
    let mut value_mask =
        crate::serve::MaskLane::new(&config, true, &[eos], &[]).expect("value mask lane");
    let value_ids = tokenizer
        .encode(
            "Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
             <｜DSML｜ parameter name=\"cmd\" string=\"true\">cargo test",
        )
        .unwrap();
    masks
        .catch_up_lane((live.slot, 1), &value_ids, &mut value_mask)
        .unwrap();
    live.native.as_mut().unwrap().mask = Some(value_mask);
    assert!(super::lane_mask_may_allow_sa(&live, value_ids.len()));
    match super::lane_mask_sa_policy(&live, value_ids.len()) {
        SaMaskPolicy::DsmlValueStopsOnly {
            max_extra_bytes,
            stop_ids,
        } => {
            assert!(max_extra_bytes > 0);
            assert_eq!(stop_ids, &[eos]);
        }
        other => panic!("expected DsmlValueStopsOnly inside parameter value, got {other:?}"),
    }
    assert_eq!(
        super::lane_mask_sa_policy(&live, value_ids.len() + 1),
        SaMaskPolicy::Forbidden
    );
}

#[test]
fn early_split_mask_rows_matches_the_no_draft_read_predicate() {
    use crate::packed_mask_contract::Layout;
    use crate::serve::mtp::packed_mask::{MaskLane, PackedMasks};
    use crate::serve::native::NativeStream;
    use crate::serve::tests::replay_serving;
    use ember_core::tool_parser::{NativeToolFormat, ParserConfig};
    use std::sync::Arc;

    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5,"hello":7}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false},{"id":8,"content":"</think>","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    );
    let mut auto_cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    auto_cfg.declared_tools = Some(vec!["run".into()]);
    let mut open_cfg = auto_cfg.clone();
    open_cfg.starts_in_tool_calls = true;

    let mut serving = replay_serving(false, &[], false);
    serving.packed_masks = Some(
        PackedMasks::new(
            Layout {
                batch: 5,
                depth: 7,
                width: 8,
                words: 1,
                drafts_va: 4096,
                mask_va: 8192,
            },
            Arc::clone(&tokenizer),
        )
        .unwrap(),
    );

    let mut group = Vec::new();
    let mut lanes = Vec::new();
    let specs: [(bool, bool, Option<Vec<u32>>); 5] = [
        (true, true, Some(vec![0, 6, 1])), // open DSML frame, limit 8
        (false, true, Some(vec![7, 7])),   // reasoning preamble, limit 2
        (false, true, None),               // no mask lane, limit 8
        (true, true, Some(vec![0, 6, 1])), // open DSML frame, clamped limit 1
        (false, true, None),               // invalid zero limit
    ];
    for (slot, (open, reasoning, text)) in specs.into_iter().enumerate() {
        let (mut live, _, _) = crate::serve::tests::mtp_advanced_live(7, 7, 512, &[]);
        live.slot = slot as i64;
        let cfg = if open { &open_cfg } else { &auto_cfg };
        let mut native = NativeStream::new(cfg.clone(), "call_");
        if text.is_some() {
            native.mask = MaskLane::new(cfg, reasoning, &[5], &[]);
        }
        live.native = Some(native);
        let mut lane = live.mtp.clone().unwrap();
        lane.lane.text = text.unwrap_or_else(|| vec![7, 7]);
        lanes.push(lane);
        group.push(live);
    }
    let plan = RoundPlan {
        named: make_verifier(5, 40),
        lengths: vec![Some(8), Some(2), Some(8), Some(1), Some(0)],
        submitted: (0..5).collect(),
        total_rows: 19,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    serving
        .prepare_split_masks_in_shadow(&plan, &lanes, &mut group)
        .unwrap();
    let early8 = super::shadow_masks::early_split_mask_rows(&plan, &group, 8);
    assert_eq!(
        early8.as_slice(),
        &[false, true, true, true, false],
        "only rows that never read packed_drafts publish in the Phase-1 shadow"
    );
    assert_eq!(
        early8.invert().as_slice(),
        &[true, false, false, false, true],
        "late selection must be exact complement of early selection"
    );
    assert_eq!(
        super::shadow_masks::early_split_mask_rows(&plan, &group, 1).as_slice(),
        &[true, true, true, true, false],
        "limit 1 never reads drafts even inside an open DSML frame"
    );

    // Calling publish_split_masks_selected when packed_masks is None returns Ok(false).
    let mut no_mask_serving = replay_serving(false, &[], false);
    assert!(!no_mask_serving
        .publish_split_masks_selected(&plan, &lanes, &mut group, 8, early8.as_slice())
        .unwrap());
}
