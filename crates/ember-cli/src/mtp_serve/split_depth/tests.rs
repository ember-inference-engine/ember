use super::*;
use ember_core::mtp::SpecGraph;

fn verify_graph(batch: usize, packed: usize) -> NamedSpecGraph {
    NamedSpecGraph {
        name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
        graph: SpecGraph {
            batch,
            drafts: 7,
            width: 8,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 8,
        draft_cursor_lag: Some(0),
    }
}

fn seeded_c1_controller() -> (SplitDepthController, Vec<NamedSpecGraph>) {
    // Real p3-1088 C1 slope: ~510 us/draft, draft ~1200 us, mid ~50 us.
    let mut ctrl = SplitDepthController::new();
    let rungs = [2usize, 3, 4, 5, 6, 7, 8];
    let verify_times = [4_450u64, 4_960, 5_470, 5_980, 6_490, 7_000, 7_510];
    let graphs: Vec<NamedSpecGraph> = rungs.iter().map(|&p| verify_graph(1, p)).collect();
    for (&p, &v_us) in rungs.iter().zip(&verify_times) {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            ctrl.observe_round(1, p, 1_200, 50, v_us, true, 4, &[]);
        }
    }
    (ctrl, graphs)
}

#[test]
fn masked_rung_matrix_forecasts_from_local_floor_without_peeking_past_frontier() {
    use super::super::dp_ep_split_depth::pair_index;

    let ctrl = SplitDepthController::new();
    let matrix = |tail| {
        let confidence = [0.75, 0.5, tail];
        let lanes = [
            SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 4,
                confidence: &confidence,
            },
            SplitLaneInput {
                slot: 1,
                generation: 1,
                ceiling: 1,
                confidence: &[1.0; 3],
            },
        ];
        ctrl.causal_rung_matrix(&lanes, &[2, 3, 5])
    };

    // At P=3 the only draftable lane has admitted d=0; d=1 is its
    // frontier. Changing d=2 affects the real prefix at P=5, not the
    // two-step forecast from P=3.
    let (low_expected, low_delta) = matrix(0.0);
    let (high_expected, high_delta) = matrix(1.0);
    assert_eq!(low_delta[pair_index(0, 1)], 0.0);
    assert!(low_expected[1] > low_expected[0]);
    assert_eq!(low_expected[1], high_expected[1]);
    assert!(low_delta[pair_index(1, 2)] > 0.0);
    assert_eq!(low_delta[pair_index(1, 2)], high_delta[pair_index(1, 2)]);
    assert!(low_expected[2] < high_expected[2]);
}

#[test]
fn rung_matrix_keeps_double_lane_floor_when_all_lanes_may_draft() {
    use super::super::dp_ep_split_depth::pair_index;

    let ctrl = SplitDepthController::new();
    let lane = SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 4,
        confidence: &[1.0; 3],
    };
    // A missing confidence slice limits allocator replay, not the host
    // floor: P=3 must remain pruned in either case.
    for confidence in [&[1.0; 3][..], &[][..]] {
        let lanes = [
            lane,
            SplitLaneInput {
                slot: 1,
                confidence,
                ..lane
            },
        ];
        let (expected, delta) = ctrl.causal_rung_matrix(&lanes, &[3, 4, 5]);
        assert!(expected[0] > 2.0);
        assert_eq!(delta[pair_index(0, 1)], 0.0);
        assert!(delta[pair_index(1, 2)] > 0.0);
    }
}

#[test]
fn cost_calibration_probes_each_unmeasured_rung_before_dinkelbach() {
    let mut ctrl = SplitDepthController::new();
    let graphs: Vec<NamedSpecGraph> = [2, 3, 4, 6, 8]
        .into_iter()
        .map(|p| verify_graph(1, p))
        .collect();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let conf = [0.9f32; 7];
    let lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &conf,
    }];

    let mut seen = Vec::new();
    for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
        let choice = ctrl.choose_verify_graph(1, &lane, &refs);
        assert_eq!(choice.reason, SplitVerifyReason::CostCalibration);
        seen.push(choice.packed);
        ctrl.observe_round(
            1,
            choice.packed,
            1_200,
            50,
            3_500 + 500 * choice.packed as u64,
            true,
            4,
            &[],
        );
    }
    assert_eq!(seen, vec![8, 8, 6, 6, 4, 4, 3, 3, 2, 2]);
    let post = ctrl.choose_verify_graph(1, &lane, &refs);
    assert_eq!(post.reason, SplitVerifyReason::Dinkelbach);
}

#[test]
fn c1_selects_narrow_on_low_confidence_and_wide_on_high_confidence() {
    let (ctrl, graphs) = seeded_c1_controller();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

    let low = [0.15f32, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10];
    let low_choice = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &low,
        }],
        &refs,
    );
    assert_eq!(low_choice.packed, 2);
    assert_eq!(low_choice.reason, SplitVerifyReason::Dinkelbach);

    let mid = [0.95f32, 0.90, 0.80, 0.10, 0.10, 0.10, 0.10];
    let mid_choice = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &mid,
        }],
        &refs,
    );
    assert_eq!(mid_choice.packed, 4);

    let high = [0.98f32, 0.97, 0.96, 0.95, 0.95, 0.94, 0.93];
    let high_choice = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &high,
        }],
        &refs,
    );
    assert_eq!(high_choice.packed, 8);
}

#[test]
fn ceiling_cap_never_picks_wider_rung_past_lane_limit() {
    let (ctrl, graphs) = seeded_c1_controller();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let high = [0.99f32; 7];
    let choice = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 3,
            confidence: &high,
        }],
        &refs,
    );
    assert_eq!(choice.packed, 3);
    assert_eq!(choice.reason, SplitVerifyReason::CeilingCap);
}

#[test]
fn allocator_tie_break_matches_gpu_causal_prefix_shortest_then_lowest_slot() {
    let ctrl = SplitDepthController::new();
    // Two lanes with identical confidence 0.5 at every depth; lane 0 has
    // higher slot (5) than lane 1 (slot 2). At P = 3 (1 extra draft), GPU
    // `_allocate` ties on survival=0.5, ties on length=1, and picks lower
    // slot (slot 2). If slot 2 has a different calibration factor we can
    // verify it received the draft token.
    let mut cal_ctrl = SplitDepthController::new();
    let conf = [0.5f32; 7];
    // Give slot 2 high realized survival (1.0) and slot 5 low realized survival (0.0).
    for _ in 0..40 {
        cal_ctrl.observe_round(
            4,
            8,
            1_000,
            50,
            5_000,
            true,
            2,
            &[
                SplitLaneOutcome {
                    slot: 2,
                    generation: 1,
                    offered: 1,
                    accepted: 1,
                    confidence: &conf,
                    survival: Some(&[1.0]),
                },
                SplitLaneOutcome {
                    slot: 5,
                    generation: 1,
                    offered: 1,
                    accepted: 0,
                    confidence: &conf,
                    survival: Some(&[0.0]),
                },
            ],
        );
    }
    let lanes = [
        SplitLaneInput {
            slot: 5,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        },
        SplitLaneInput {
            slot: 2,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        },
    ];
    // At P = 3, slot 2 wins the tie break, so expected_emitted > 2.5 (slot 2
    // calibrated factor > 1.0) rather than < 2.2 (slot 5 factor < 0.4).
    let e3 = cal_ctrl.expected_emitted_single_budget(&lanes, 3);
    let e3_uncal = ctrl.expected_emitted_single_budget(&lanes, 3);
    assert!((e3_uncal - 2.5).abs() < 1e-9);
    assert!(
        e3 > 2.6,
        "expected slot 2 (lowest slot tie-break) to win draft at P=3, got e3={e3}"
    );
}

#[test]
fn online_calibration_corrects_overconfident_d6_d7_tail() {
    let (mut ctrl, graphs) = seeded_c1_controller();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    // Simulate p3-1088 tail overconfidence: raw confidence predicts 0.90^d,
    // actual survival matches D1..D5 then drops to 0.0 at D6..D7.
    let conf = [0.90f32; 7];
    let actual_surv = [0.90f32, 0.81, 0.729, 0.656, 0.590, 0.05, 0.02];
    for _ in 0..80 {
        ctrl.observe_round(
            1,
            8,
            1_200,
            50,
            7_510,
            true,
            5,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 7,
                accepted: 5,
                confidence: &conf,
                survival: Some(&actual_surv),
            }],
        );
    }
    let choice = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }],
        &refs,
    );
    // After calibration learns D6/D7 yield almost nothing, it stops at P=6
    // (5 drafts) rather than wasting 1 ms on D6..D7.
    assert_eq!(choice.packed, 6);
}

#[test]
fn bimodal_c1_split_dinkelbach_beats_fixed_p8_and_static_rungs() {
    // Synthetic bimodal workload (50% low-conf thinking, 50% high-conf
    // tool_call) on real p3-1088 C1 timings + 50 us midpoint overhead.
    let (mut ctrl, graphs) = seeded_c1_controller();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let low_c = [0.25f32, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25];
    let high_c = [0.96f32, 0.96, 0.96, 0.96, 0.96, 0.96, 0.96];
    let verify_times = [4_450u64, 4_960, 5_470, 5_980, 6_490, 7_000, 7_510];

    let mut split_tok = 0.0f64;
    let mut split_us = 0.0f64;
    let mut p8_tok = 0.0f64;
    let mut p8_us = 0.0f64;

    for round in 0..200 {
        let conf = if round % 2 == 0 { &low_c } else { &high_c };
        let mut true_surv = [0.0f32; 7];
        let mut prod = 1.0f32;
        for d in 0..7 {
            prod *= conf[d];
            true_surv[d] = prod;
        }
        let choice = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: conf,
            }],
            &refs,
        );
        let k = choice.packed - 1;
        let e_split = 1.0 + true_surv[..k].iter().map(|&s| f64::from(s)).sum::<f64>();
        let v_us = verify_times[choice.index];
        split_tok += e_split;
        split_us += (1_200 + 50 + v_us) as f64;
        ctrl.observe_round(
            1,
            choice.packed,
            1_200,
            50,
            v_us,
            true,
            e_split.round() as usize,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: k,
                accepted: (e_split - 1.0).round() as usize,
                confidence: conf,
                survival: Some(&true_surv[..k]),
            }],
        );

        let e_p8 = 1.0 + true_surv.iter().map(|&s| f64::from(s)).sum::<f64>();
        p8_tok += e_p8;
        p8_us += (1_200 + verify_times[6]) as f64;
    }

    let split_rate = split_tok / (split_us / 1_000.0);
    let p8_rate = p8_tok / (p8_us / 1_000.0);
    assert!(
        split_rate > p8_rate * 1.08,
        "expected split Dinkelbach ({split_rate:.4}) to beat fixed P8 ({p8_rate:.4}) by >8%"
    );
}

#[test]
fn causal_stopping_invariant_to_unadmitted_future_confidence() {
    // Test on sparse Export-5 rungs {2, 3, 4, 6, 8}: if the causal rule
    // stops at P=4 (lengths=[4], frontier confidence index=3), mutating
    // confidence[4..7] from 0.0 to 1.0 MUST NOT alter the chosen rung.
    let mut ctrl = SplitDepthController::new();
    let rungs = [2usize, 3, 4, 6, 8];
    let verify_times = [4_450u64, 4_960, 5_470, 6_490, 7_510];
    let graphs: Vec<NamedSpecGraph> = rungs.iter().map(|&p| verify_graph(1, p)).collect();
    for (&p, &v_us) in rungs.iter().zip(&verify_times) {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            ctrl.observe_round(1, p, 1_200, 50, v_us, true, 4, &[]);
        }
    }
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

    // Strong d=0,1,2 -> reaches P=4 (length=4). At P=4, frontier is d=3.
    // Choose c[3]=0.20 (low enough to stop at P=4 under historical prior).
    let base_zero_tail = [0.95f32, 0.90, 0.85, 0.20, 0.0, 0.0, 0.0];
    let base_one_tail = [0.95f32, 0.90, 0.85, 0.20, 1.0, 1.0, 1.0];
    let c_zero = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &base_zero_tail,
        }],
        &refs,
    );
    let c_one = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &base_one_tail,
        }],
        &refs,
    );
    assert_eq!(c_zero.packed, 4);
    assert_eq!(c_one.packed, c_zero.packed);
    assert_eq!(c_one.expected_emitted, c_zero.expected_emitted);

    // Also test at the upgrade boundary (high c[3]=0.95 triggers P=4 -> P=6
    // using only c[0..=3]; once at P=6, frontier is d=5; low c[5]=0.10 stops
    // at P=6 regardless of c[6]=0.0 vs 1.0!).
    let p6_zero_tail = [0.95f32, 0.92, 0.90, 0.95, 0.90, 0.10, 0.0];
    let p6_one_tail = [0.95f32, 0.92, 0.90, 0.95, 0.90, 0.10, 1.0];
    let p6_zero = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &p6_zero_tail,
        }],
        &refs,
    );
    let p6_one = ctrl.choose_verify_graph(
        1,
        &[SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &p6_one_tail,
        }],
        &refs,
    );
    assert_eq!(p6_zero.packed, 6);
    assert_eq!(p6_one.packed, p6_zero.packed);
    assert_eq!(p6_one.expected_emitted, p6_zero.expected_emitted);
}

#[test]
fn negative_survival_padding_is_ignored_and_conf_prior_updates_across_all_drafts() {
    let mut ctrl = SplitDepthController::new();
    let conf = [0.88f32, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52];
    // Depth 0 and 1 carry empty-slot sentinel `-1.0`; only depth 2 is in [0, 1].
    let padded_survival = [-1.0f32, -1.0, 0.72];
    let before_prior_d5 = ctrl.mean_confidence(5);
    for _ in 0..20 {
        ctrl.observe_round(
            1,
            2,
            525,
            4,
            4_731,
            true,
            2,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 1,
                accepted: 1,
                confidence: &conf,
                survival: Some(&padded_survival),
            }],
        );
    }
    // Depth 0's `-1.0` sentinel must never be clamped to 0.0 and drag down
    // depth-0 calibration. Falling back to binary accepted=1 keeps the
    // calibration factor high (>= 0.90), never dragged toward 0.0.
    let factor0 = ctrl.calibration_factor(0, 1, 0);
    assert!(
        factor0 > 0.90,
        "negative -1.0 survival sentinel must not pull calibration toward 0.0: got {factor0}"
    );
    // Even though only `offered = 1` draft was verified (P=2), `conf_prior`
    // must update across all 7 drafted depths (including d=5) to stay free
    // of narrow-rung selection bias.
    assert!(
        (ctrl.mean_confidence(5) - before_prior_d5).abs() > 1e-3,
        "conf_prior[5] must update from all phase-1 drafts, not only verified prefix"
    );
}

#[test]
fn observe_round_with_host_accounts_for_exposed_host_gap_in_lambda_and_cost() {
    let mut pipelined = SplitDepthController::new();
    let mut serial = SplitDepthController::new();
    for _ in 0..30 {
        pipelined.observe_round_with_host(1, 6, 525, 4, 6_304, 0, true, 4, &[]);
        serial.observe_round_with_host(1, 6, 525, 4, 6_304, 800, true, 4, &[]);
    }
    let est_pipe = pipelined.estimated_total_us(1, 6);
    let est_serial = serial.estimated_total_us(1, 6);
    assert!(
        est_serial > est_pipe + 700.0,
        "serial estimated_total_us ({est_serial:.1}) must include host_us gap over pipelined ({est_pipe:.1})"
    );
    let lam_pipe = pipelined.lambda_for(1, 1);
    let lam_serial = serial.lambda_for(1, 1);
    assert!(
        lam_serial < lam_pipe,
        "exposed host overhead must lower lambda ({lam_serial:.5} < {lam_pipe:.5})"
    );
}

/// Reference O(K * P * N) linear causal-stopping implementation for exact
/// bit-for-bit verification of the O(K * P * log N) binary max-heap.
fn linear_choose_causal_stopping_rung(
    ctrl: &SplitDepthController,
    batch: usize,
    lanes: &[SplitLaneInput<'_>],
    candidates: &[&NamedSpecGraph],
    total_ceiling: usize,
    lambda: f64,
) -> (usize, f64) {
    let n = lanes.len();
    let ceilings: Vec<usize> = lanes
        .iter()
        .map(|l| {
            l.ceiling
                .clamp(1, l.confidence.len().min(MAX_SPECULATIVE_DRAFTS) + 1)
        })
        .collect();
    let mut lengths = vec![1usize; n];
    let mut surv_raw = vec![1.0f64; n];
    let mut prev_cal = vec![1.0f64; n];
    let mut p_real = n;
    let mut expected_real = n as f64;
    let mut chosen_u = 0usize;

    for u in 0..candidates.len() {
        let p_u = candidates[u].graph.packed;
        while p_real < p_u {
            let mut best: Option<(usize, f64)> = None;
            let mut best_bits = i64::MIN;
            let mut best_len = usize::MAX;
            let mut best_slot = usize::MAX;
            for i in 0..n {
                let cur_len = lengths[i];
                if cur_len >= ceilings[i] {
                    continue;
                }
                let d = cur_len - 1;
                let prob = surv_raw[i] * sanitized_conf(lanes[i].confidence[d]);
                let bits = ordered_f64_bits(prob);
                let slot = lanes[i].slot;
                let better = best.is_none()
                    || bits > best_bits
                    || (bits == best_bits
                        && (cur_len < best_len || (cur_len == best_len && slot < best_slot)));
                if better {
                    best = Some((i, prob));
                    best_bits = bits;
                    best_len = cur_len;
                    best_slot = slot;
                }
            }
            let Some((winner, prob)) = best else {
                break;
            };
            let d = lengths[winner] - 1;
            surv_raw[winner] = prob;
            lengths[winner] += 1;
            let factor = ctrl.calibration_factor(lanes[winner].slot, lanes[winner].generation, d);
            let cal = prev_cal[winner].min((prob * factor).clamp(0.0, 1.0));
            prev_cal[winner] = cal;
            expected_real += cal;
            p_real += 1;
        }
        chosen_u = u;
        if u + 1 >= candidates.len() || p_u >= total_ceiling {
            break;
        }
        let t_u = ctrl.estimated_total_us(batch, p_u);
        let mut v_lens = lengths.clone();
        let mut v_surv = surv_raw.clone();
        let mut v_cal = prev_cal.clone();
        let mut v_prev_step = vec![0.0f64; n];
        let max_p_tail = candidates
            .last()
            .map_or(p_u, |c| c.graph.packed)
            .min(total_ceiling);
        let mut p_cur = p_u;
        let mut delta_e = 0.0f64;
        let mut next_idx = u + 1;
        let mut upgrade = false;
        while p_cur < max_p_tail {
            let mut best: Option<(usize, f64, f64)> = None;
            let mut best_bits = i64::MIN;
            let mut best_len = usize::MAX;
            let mut best_slot = usize::MAX;
            for i in 0..n {
                let cur_len = v_lens[i];
                if cur_len >= ceilings[i] {
                    continue;
                }
                let d = cur_len - 1;
                let c = if cur_len == lengths[i] {
                    sanitized_conf(lanes[i].confidence[d])
                } else {
                    ctrl.conditional_confidence(d, v_prev_step[i])
                };
                let prob = v_surv[i] * c;
                let bits = ordered_f64_bits(prob);
                let slot = lanes[i].slot;
                let better = best.is_none()
                    || bits > best_bits
                    || (bits == best_bits
                        && (cur_len < best_len || (cur_len == best_len && slot < best_slot)));
                if better {
                    best = Some((i, prob, c));
                    best_bits = bits;
                    best_len = cur_len;
                    best_slot = slot;
                }
            }
            let Some((winner, prob, step_c)) = best else {
                break;
            };
            let d = v_lens[winner] - 1;
            v_surv[winner] = prob;
            v_prev_step[winner] = step_c;
            v_lens[winner] += 1;
            let factor = ctrl.calibration_factor(lanes[winner].slot, lanes[winner].generation, d);
            let cal = v_cal[winner].min((prob * factor).clamp(0.0, 1.0));
            v_cal[winner] = cal;
            delta_e += cal;
            p_cur += 1;
            while next_idx < candidates.len()
                && (p_cur == candidates[next_idx].graph.packed || p_cur == max_p_tail)
            {
                let t_v = ctrl.estimated_total_us(batch, candidates[next_idx].graph.packed);
                if delta_e - lambda * (t_v - t_u) > 0.0 {
                    upgrade = true;
                    break;
                }
                if candidates[next_idx].graph.packed <= p_cur {
                    next_idx += 1;
                } else {
                    break;
                }
            }
            if upgrade {
                break;
            }
        }
        if !upgrade {
            break;
        }
    }
    (chosen_u, expected_real)
}

#[test]
fn frontier_heap_matches_linear_reference_bit_for_bit_across_c1_to_c512() {
    let mut ctrl = SplitDepthController::new();
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for batch in [1usize, 4, 16, 64, 128, 256, 512] {
        for rung in 1..=6usize {
            let p = (batch * (rung + 1)).min(batch * 8);
            ctrl.observe_round(
                batch,
                p,
                2_000,
                100,
                (10_000 + p * 20) as u64,
                true,
                p / 2,
                &[],
            );
        }
    }

    for &n in &[1usize, 2, 4, 8, 16, 64, 128, 256, 512] {
        let rungs: Vec<NamedSpecGraph> = [2usize, 3, 4, 5, 6, 8]
            .into_iter()
            .map(|mult| verify_graph(n, n * mult))
            .collect();
        let cand_refs: Vec<&NamedSpecGraph> = rungs.iter().collect();

        let confs: Vec<[f32; 7]> = (0..n)
            .map(|i| {
                if i % 19 == 0 {
                    [0.75, 0.75, 0.5, 0.5, 0.25, 0.25, 0.1]
                } else if i % 23 == 0 {
                    [f32::NAN, -0.5, 1.5, 0.0, 0.8, 0.6, 0.4]
                } else {
                    std::array::from_fn(|d| {
                        let r = (next_u64() % 1000) as f32 / 1000.0;
                        (r * (0.95f32).powi(d as i32)).clamp(0.0, 1.0)
                    })
                }
            })
            .collect();
        let lanes: Vec<SplitLaneInput<'_>> = (0..n)
            .map(|i| SplitLaneInput {
                slot: if i % 29 == 0 { i / 2 } else { n - 1 - i },
                generation: 100 + i as i64,
                ceiling: match i % 11 {
                    0 => 1,
                    1 => 3,
                    _ => 8,
                },
                confidence: &confs[i],
            })
            .collect();
        let total_ceiling: usize = lanes.iter().map(|l| l.ceiling).sum();

        for &lambda in &[0.000_01f64, 0.000_2, 0.002, 0.02] {
            let (got_u, got_e) =
                ctrl.choose_causal_stopping_rung(n, &lanes, &cand_refs, total_ceiling, lambda);
            let (ref_u, ref_e) = linear_choose_causal_stopping_rung(
                &ctrl,
                n,
                &lanes,
                &cand_refs,
                total_ceiling,
                lambda,
            );
            assert_eq!(got_u, ref_u, "n={n} lambda={lambda} rung mismatch");
            assert_eq!(
                got_e.to_bits(),
                ref_e.to_bits(),
                "n={n} lambda={lambda} expected_real bit mismatch: got={got_e} ref={ref_e}"
            );
        }

        let budgets: Vec<usize> = (0..70)
            .map(|k| n + (k * n / 12).min(total_ceiling.saturating_sub(n)))
            .collect();
        let max_p = *budgets.iter().max().unwrap();
        let mut got_out = vec![0.0f64; budgets.len()];
        ctrl.simulate_allocator_into(&lanes, &budgets, max_p, &mut got_out);
        for (idx, &budget) in budgets.iter().enumerate() {
            let single = ctrl.expected_emitted_single_budget(&lanes, budget);
            assert_eq!(
                got_out[idx].to_bits(),
                single.to_bits(),
                "n={n} budget={budget} multi-budget vs single-budget mismatch"
            );
        }
    }
}

#[test]
fn conditional_confidence_is_filtration_invariant_and_tracks_correlated_regimes() {
    let mut ctrl = SplitDepthController::new();
    let high = [0.95f32; 7];
    let low = [0.18f32; 7];
    // Train strictly on completed prior rounds containing a 50/50 mixture of
    // correlated high-confidence (tool/code) and low-confidence (prose) regimes.
    for round in 0..64 {
        let (conf, accepted) = if round % 2 == 0 {
            (&high[..], 7usize)
        } else {
            (&low[..], 1usize)
        };
        ctrl.observe_round(
            1,
            8,
            1_200,
            60,
            10_000,
            true,
            accepted + 1,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 7,
                accepted,
                confidence: conf,
                survival: None,
            }],
        );
    }
    // Conditional transition separates high vs low streaks cleanly while
    // the unconditional mean stays near the 0.56 midpoint.
    assert!(
        ctrl.conditional_confidence(1, 0.95) > 0.85,
        "high bin must track high continuation: {}",
        ctrl.conditional_confidence(1, 0.95)
    );
    assert!(
        ctrl.conditional_confidence(1, 0.18) < 0.30,
        "low bin must track low continuation: {}",
        ctrl.conditional_confidence(1, 0.18)
    );

    // Strict `\mathcal{F}_{P_u}` filtration invariance at P_0 = 2 (admits
    // depth 0, inspects immediate frontier depth 1, NEVER peeks at depth 2..6):
    // mutating `confidence[2..]` must yield BIT-IDENTICAL `expected_at[0]`
    // and `delta_e(P2 -> P4, P2 -> P8)`!
    let packeds = [2usize, 4, 8];
    let conf_a = [0.95f32, 0.94, 0.99, 0.99, 0.99, 0.99, 0.99];
    let conf_b = [0.95f32, 0.94, 0.01, 0.01, 0.01, 0.01, 0.01];
    let lane_a = [SplitLaneInput {
        slot: 0,
        generation: 2,
        ceiling: 8,
        confidence: &conf_a,
    }];
    let lane_b = [SplitLaneInput {
        slot: 0,
        generation: 2,
        ceiling: 8,
        confidence: &conf_b,
    }];
    let (exp_a, mat_a) = ctrl.causal_rung_matrix(&lane_a, &packeds);
    let (exp_b, mat_b) = ctrl.causal_rung_matrix(&lane_b, &packeds);
    assert_eq!(exp_a[0].to_bits(), exp_b[0].to_bits());
    assert_eq!(
        mat_a[super::super::dp_ep_split_depth::pair_index(0, 1)].to_bits(),
        mat_b[super::super::dp_ep_split_depth::pair_index(0, 1)].to_bits(),
        "delta_e(P2 -> P4) must not depend on un-admitted confidence[2..]"
    );
    assert_eq!(
        mat_a[super::super::dp_ep_split_depth::pair_index(0, 2)].to_bits(),
        mat_b[super::super::dp_ep_split_depth::pair_index(0, 2)].to_bits(),
        "delta_e(P2 -> P8) must not depend on un-admitted confidence[2..]"
    );

    // Conditional lookahead distinguishes a high frontier (`c1 = 0.94`) from a
    // low frontier (`c1 = 0.18`) across the `P2 -> P8` gap.
    let conf_low_frontier = [0.95f32, 0.18, 0.99, 0.99, 0.99, 0.99, 0.99];
    let lane_low = [SplitLaneInput {
        slot: 0,
        generation: 2,
        ceiling: 8,
        confidence: &conf_low_frontier,
    }];
    let (_, mat_low) = ctrl.causal_rung_matrix(&lane_low, &packeds);
    let de_high = mat_a[super::super::dp_ep_split_depth::pair_index(0, 2)];
    let de_low = mat_low[super::super::dp_ep_split_depth::pair_index(0, 2)];
    assert!(
        de_high > 3.5 && de_low < 1.0,
        "conditional causal forecast must separate high ({de_high:.3}) vs low ({de_low:.3}) streaks"
    );
}

#[test]
fn ordered_f64_key_conf_bin_and_sanitized_conf_match_reference_bit_for_bit() {
    let f64_cases = [
        f64::NEG_INFINITY,
        -1e100,
        -1.0,
        -0.5,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.25_f64.next_down(),
        0.25,
        0.50_f64.next_down(),
        0.50,
        0.68_f64.next_down(),
        0.68,
        0.80_f64.next_down(),
        0.80,
        0.88_f64.next_down(),
        0.88,
        0.94_f64.next_down(),
        0.94,
        0.98_f64.next_down(),
        0.98,
        1.0,
        1.5,
        f64::MAX,
        f64::INFINITY,
    ];
    for (i, &x) in f64_cases.iter().enumerate() {
        let key = ordered_f64_key(x);
        assert_eq!(
            key,
            (ordered_f64_bits(x) as u64) ^ (1u64 << 63),
            "ordered_f64_key mismatch for {x:?}"
        );
        assert_eq!(
            f64_from_ordered_key(key).to_bits(),
            x.to_bits(),
            "round-trip bit mismatch for {x:?}"
        );
        if i > 0 {
            assert!(
                ordered_f64_key(f64_cases[i - 1]) < key,
                "order violation between {:?} and {x:?}",
                f64_cases[i - 1]
            );
        }
        let ref_bin = if x < 0.25 {
            0
        } else if x < 0.50 {
            1
        } else if x < 0.68 {
            2
        } else if x < 0.80 {
            3
        } else if x < 0.88 {
            4
        } else if x < 0.94 {
            5
        } else if x < 0.98 {
            6
        } else {
            7
        };
        assert_eq!(conf_bin(x), ref_bin, "conf_bin mismatch for {x:?}");
    }
    assert_eq!(conf_bin(f64::NAN), 0);
    assert_eq!(conf_bin(CONF_PRIOR_INIT), usize::from(CONF_PRIOR_INIT_BIN));

    let f32_cases = [
        f32::NEG_INFINITY,
        -1.5,
        -0.0,
        0.0,
        0.25,
        0.75,
        1.0,
        1.5,
        f32::INFINITY,
        f32::NAN,
    ];
    for raw in f32_cases {
        let c = f64::from(raw);
        let expected = if c.is_finite() {
            c.clamp(0.0, 1.0)
        } else {
            0.0
        };
        assert_eq!(
            sanitized_conf(raw).to_bits(),
            expected.to_bits(),
            "sanitized_conf mismatch for {raw:?}"
        );
    }
}

#[test]
fn warm_cached_tables_and_winner_tree_tiers_match_general_reference_bit_for_bit() {
    let mut ctrl = SplitDepthController::new();
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Warm population, conditional confidence, and per-slot calibrations
    // across multiple rounds, generations, and depths (including depth > 7
    // and sparse high slot indices).
    for round in 0..24usize {
        let mut confs: Vec<[f32; 9]> = Vec::new();
        let mut survs: Vec<[f32; 9]> = Vec::new();
        for s in 0..20usize {
            let base = if (round + s) % 2 == 0 {
                0.88f32
            } else {
                0.24f32
            };
            confs.push(std::array::from_fn(|d| {
                let jitter = ((next_u64() % 100) as f32 - 50.0) * 0.002;
                (base * (0.94f32).powi(d as i32) + jitter).clamp(0.05, 0.99)
            }));
            survs.push(std::array::from_fn(|d| {
                if d == 8 && s % 3 == 0 {
                    -1.0
                } else {
                    ((next_u64() % 1000) as f32 / 1000.0).clamp(0.0, 1.0)
                }
            }));
        }
        let outcomes: Vec<SplitLaneOutcome<'_>> = (0..20usize)
            .map(|s| {
                let slot = if s == 19 { 200 } else { s };
                let generation = if s % 4 == 0 && round >= 12 { 2 } else { 1 };
                let offered = if s % 5 == 0 { 9 } else { 7 };
                SplitLaneOutcome {
                    slot,
                    generation,
                    offered,
                    accepted: offered / 2,
                    confidence: &confs[s][..offered],
                    survival: Some(&survs[s][..offered]),
                }
            })
            .collect();
        for &(batch, packed, v_us) in &[
            (1usize, 2usize, 4_500u64),
            (1, 4, 5_500),
            (1, 8, 7_500),
            (16, 47, 21_000),
            (16, 78, 28_000),
            (16, 128, 39_000),
        ] {
            ctrl.observe_round_with_host(
                batch,
                packed,
                1_200,
                60,
                v_us,
                150,
                true,
                packed / 2,
                &outcomes,
            );
        }
    }

    // Verify cached calibration_factor and conditional_confidence match direct
    // uncached formulas bit-for-bit across all slots, generations, and depths.
    for slot in [0usize, 3, 4, 18, 19, 200, 999] {
        for generation in [1i64, 2, 99] {
            for d in 0..11usize {
                let pop_factor = ctrl.population.get(d).copied().unwrap_or_default().factor();
                let expected_factor = match ctrl
                    .slots
                    .get(slot)
                    .and_then(Option::as_ref)
                    .filter(|e| e.generation == generation)
                    .and_then(|e| e.depth_at(d))
                    .filter(|e| e.weight > 0.0)
                {
                    Some(est) => {
                        let ba = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
                        let bp = est.predicted + SLOT_PRIOR_WEIGHT;
                        if bp > 1e-6 {
                            (ba / bp).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
                        } else {
                            pop_factor
                        }
                    }
                    None => pop_factor,
                };
                assert_eq!(
                    ctrl.calibration_factor(slot, generation, d).to_bits(),
                    expected_factor.to_bits(),
                    "slot={slot} gen={generation} d={d} factor mismatch"
                );
            }
        }
    }
    for d in 0..11usize {
        let prior = ctrl.mean_confidence(d);
        for prev in [0.10, 0.35, 0.60, 0.74, 0.84, 0.91, 0.96, 0.99] {
            let expected = match ctrl.cond_conf.get(d) {
                Some(bins) => smooth_cond_row(bins, prior)[conf_bin(prev)],
                None => prior,
            };
            assert_eq!(
                ctrl.conditional_confidence(d, prev).to_bits(),
                expected.to_bits(),
                "d={d} prev={prev} conditional_confidence mismatch"
            );
        }
    }

    // Verify every winner-tree / single-lane / fallback tier (`1, 2, 8, 9,
    // 16, 17, 32, 33, 64, 65, 96, 128, 129, 192, 256, 257, 384, 512, 513`)
    // matches `causal_rung_matrix_general` and `linear_choose_causal_stopping_rung`
    // bit-for-bit on warm slot state.
    for &n in &[
        1usize, 2, 8, 9, 16, 17, 32, 33, 64, 65, 96, 128, 129, 192, 256, 257, 384, 512, 513,
    ] {
        let confs: Vec<[f32; 7]> = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    [0.85, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10]
                } else if i % 13 == 0 {
                    [-0.0, f32::NAN, 1.5, -0.2, 0.6, 0.4, 0.2]
                } else {
                    std::array::from_fn(|d| {
                        let r = (next_u64() % 1000) as f32 / 1000.0;
                        (r * (0.93f32).powi(d as i32)).clamp(0.0, 1.0)
                    })
                }
            })
            .collect();
        let lanes: Vec<SplitLaneInput<'_>> = (0..n)
            .map(|i| SplitLaneInput {
                slot: if i == n - 1 && n == 9 { 200 } else { i % 24 },
                generation: if i % 4 == 0 { 2 } else { 1 },
                ceiling: match i % 9 {
                    0 => 1,
                    1 => 4,
                    _ => 8,
                },
                confidence: &confs[i],
            })
            .collect();
        let packeds: Vec<usize> = [1usize, 2, 3, 5, 8]
            .into_iter()
            .map(|m| (n * m).max(n + 1))
            .collect();

        let (got_exp, got_mat) = ctrl.causal_rung_matrix(&lanes, &packeds);
        let (ref_exp, ref_mat) =
            ctrl.causal_rung_matrix_general(&lanes, &packeds, None, usize::MAX);
        for u in 0..packeds.len() {
            assert_eq!(
                got_exp[u].to_bits(),
                ref_exp[u].to_bits(),
                "n={n} u={u} expected_at mismatch"
            );
        }
        for idx in 0..got_mat.len() {
            assert_eq!(
                got_mat[idx].to_bits(),
                ref_mat[idx].to_bits(),
                "n={n} pair={idx} delta_e mismatch"
            );
        }

        let rungs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(n, p)).collect();
        let cand_refs: Vec<&NamedSpecGraph> = rungs.iter().collect();
        let total_ceiling: usize = lanes.iter().map(|l| l.ceiling.max(1)).sum();
        for &lambda in &[0.000_05f64, 0.000_5, 0.005] {
            let (got_u, got_e) =
                ctrl.choose_causal_stopping_rung(n, &lanes, &cand_refs, total_ceiling, lambda);
            let (ref_u, ref_e) = linear_choose_causal_stopping_rung(
                &ctrl,
                n,
                &lanes,
                &cand_refs,
                total_ceiling,
                lambda,
            );
            assert_eq!(got_u, ref_u, "warm n={n} lambda={lambda} rung mismatch");
            assert_eq!(
                got_e.to_bits(),
                ref_e.to_bits(),
                "warm n={n} lambda={lambda} expected_real mismatch"
            );
        }
    }

    // Fallback cases for `slot > u32::MAX` and `depth > INLINE_DEPTHS` must
    // transparently spill to `*_general` with bit-identical results.
    let deep_conf = [0.91f32, 0.87, 0.82, 0.76, 0.70, 0.65, 0.60, 0.55, 0.50];
    let fallback_lanes = [
        SplitLaneInput {
            slot: usize::MAX - 3,
            generation: 1,
            ceiling: 10,
            confidence: &deep_conf,
        },
        SplitLaneInput {
            slot: 4,
            generation: 2,
            ceiling: 10,
            confidence: &deep_conf,
        },
    ];
    let fallback_packeds = [3usize, 6, 12, 20];
    let (got_exp, got_mat) = ctrl.causal_rung_matrix(&fallback_lanes, &fallback_packeds);
    let (ref_exp, ref_mat) =
        ctrl.causal_rung_matrix_general(&fallback_lanes, &fallback_packeds, None, usize::MAX);
    for u in 0..fallback_packeds.len() {
        assert_eq!(got_exp[u].to_bits(), ref_exp[u].to_bits());
    }
    for idx in 0..got_mat.len() {
        assert_eq!(got_mat[idx].to_bits(), ref_mat[idx].to_bits());
    }
}

#[test]
fn slot_calibration_does_not_double_count_unit_prior() {
    let mut ctrl = SplitDepthController::new();
    let conf = [0.50f32; 7];
    let surv = [0.50f32, 0.50, 0.50, 0.25, 0.25, 0.20, 0.20];
    // Warm population at d = 4 (`raw = 0.5^5 = 0.03125`, `actual = 0.25` -> clamped 4.0).
    for round in 0..80 {
        ctrl.observe_round(
            1,
            8,
            1_200,
            50,
            4_500,
            true,
            5,
            &[SplitLaneOutcome {
                slot: 1 + (round % 4),
                generation: 1,
                offered: 7,
                accepted: 5,
                confidence: &conf,
                survival: Some(&surv),
            }],
        );
    }
    let pop_before = ctrl.calibration_factor(99, 1, 4);
    assert!(
        pop_before > 3.5,
        "expected warmed pop_factor > 3.5, got {pop_before}"
    );
    // One matching observation on a brand-new slot must stay anchored near `pop_before`
    // rather than getting dragged toward 1.0 by a hidden `(1.0, 1.0)` slot prior.
    ctrl.observe_round(
        1,
        8,
        1_200,
        50,
        4_500,
        true,
        5,
        &[SplitLaneOutcome {
            slot: 42,
            generation: 7,
            offered: 7,
            accepted: 5,
            confidence: &conf,
            survival: Some(&surv),
        }],
    );
    let slot_after = ctrl.calibration_factor(42, 7, 4);
    assert!(
        slot_after >= pop_before - 0.05,
        "fresh slot with matching observation dropped from {pop_before} to {slot_after}"
    );
}

#[test]
fn scheduled_selector_refreshes_stale_rung_and_backs_off_dominated_rung() {
    let mut ctrl = SplitDepthController::new();
    let graphs = [verify_graph(1, 2), verify_graph(1, 8)];
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let high_conf = [0.95f32; 7];
    let lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &high_conf,
    }];
    for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        assert_eq!(c.reason, SplitVerifyReason::CostCalibration);
        let emitted = if c.packed == 8 { 6 } else { 2 };
        ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
    }
    let mut saw_refresh_at = None;
    for step in 1..=SPLIT_REFRESH_INTERVAL_STEPS {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        if c.reason == SplitVerifyReason::CostCalibration {
            assert_eq!(c.packed, 2);
            saw_refresh_at = Some(step);
        }
        let emitted = if c.packed == 8 { 6 } else { 2 };
        ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
    }
    assert_eq!(saw_refresh_at, Some(SPLIT_REFRESH_INTERVAL_STEPS));
    // Dominated `packed = 2` (2 tok vs 6 tok at identical latency) backs off to 128 steps.
    for _ in 0..SPLIT_REFRESH_INTERVAL_STEPS {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        assert_ne!(c.reason, SplitVerifyReason::CostCalibration);
        ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, 6, &[]);
    }
    let mut second_refresh = false;
    for _ in 0..SPLIT_REFRESH_INTERVAL_STEPS {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        if c.reason == SplitVerifyReason::CostCalibration && c.packed == 2 {
            second_refresh = true;
        }
        let emitted = if c.packed == 8 { 6 } else { 2 };
        ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
    }
    assert!(
        second_refresh,
        "expected dominated rung refresh after 2x interval"
    );
}

#[test]
fn lambda_for_scales_proportionally_for_partial_batch_cohorts() {
    let mut ctrl = SplitDepthController::new();
    let conf = [0.8f32; 7];
    let outcomes: Vec<SplitLaneOutcome<'_>> = (0..16)
        .map(|slot| SplitLaneOutcome {
            slot,
            generation: 1,
            offered: 4,
            accepted: 3,
            confidence: &conf,
            survival: None,
        })
        .collect();
    for _ in 0..16 {
        ctrl.observe_round(16, 128, 2_000, 100, 18_000, true, 64, &outcomes);
    }
    let full = ctrl.lambda_for(16, 16);
    let half = ctrl.lambda_for(16, 8);
    assert!(
        ((half / full) - 0.5).abs() < 1e-6,
        "expected half-cohort lambda ratio 0.5, got {}",
        half / full
    );
}

#[test]
fn non_steady_refresh_clears_pending_refresh_without_poisoning_next_steady_round() {
    let mut ctrl = SplitDepthController::new();
    let graphs = [verify_graph(1, 2), verify_graph(1, 8)];
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let high_conf = [0.95f32; 7];
    let lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &high_conf,
    }];
    for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        let emitted = if c.packed == 8 { 6 } else { 2 };
        ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
    }
    for step in 1..SPLIT_REFRESH_INTERVAL_STEPS {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        assert_ne!(c.reason, SplitVerifyReason::CostCalibration, "step {step}");
        ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, 6, &[]);
    }
    let refresh = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
    assert_eq!(refresh.reason, SplitVerifyReason::CostCalibration);
    assert_eq!(refresh.packed, 2);
    // Non-steady completion (e.g. lazy capture) clears `pending_refresh` without backing off.
    ctrl.observe_round(1, 2, 1_200, 50, 40_000, false, 1, &[]);
    assert_eq!(ctrl.batch_stats(1).and_then(|b| b.pending_refresh), None);
    assert_eq!(
        ctrl.batch_stats(1)
            .and_then(|b| b.rung(2))
            .map_or(0, |r| r.backoff),
        0
    );
    // A later ordinary steady round at `packed = 2` must not be treated as that refresh probe.
    ctrl.observe_round(1, 2, 1_200, 50, 4_000, true, 1, &[]);
    assert_eq!(
        ctrl.batch_stats(1)
            .and_then(|b| b.rung(2))
            .map_or(0, |r| r.backoff),
        0
    );
}

#[test]
fn steady_refresh_decays_stale_verify_weight_and_resets_rung_rate() {
    let mut ctrl = SplitDepthController::new();
    let graphs = [verify_graph(1, 2), verify_graph(1, 8)];
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let high_conf = [0.95f32; 7];
    let lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 8,
        confidence: &high_conf,
    }];
    for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
        let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        let verify_us = if c.packed == 8 { 20_000 } else { 40_000 };
        let emitted = if c.packed == 8 { 6 } else { 2 };
        ctrl.observe_round(1, c.packed, 1_000, 50, verify_us, true, emitted, &[]);
    }
    for _ in 0..32 {
        ctrl.observe_round(1, 2, 1_000, 50, 40_000, true, 2, &[]);
    }
    {
        let b = ctrl.batch_stats_or_insert_mut(1);
        b.rung_or_insert_mut(2).backoff = 2;
        b.pending_refresh = Some(2);
    }
    // After regime recovery, `packed = 2` completes much faster (4 ms vs 40 ms).
    ctrl.observe_round(1, 2, 1_000, 50, 4_000, true, 2, &[]);
    let mean_verify = ctrl
        .batch_stats(1)
        .unwrap()
        .rung(2)
        .unwrap()
        .verify_us
        .mean_us;
    assert!(
        mean_verify < 12_000.0,
        "refresh must weight fresh verify latency 80/20, got {mean_verify}"
    );
    assert_eq!(
        ctrl.batch_stats(1)
            .and_then(|b| b.rung(2))
            .map_or(0, |r| r.backoff),
        0
    );
}

#[test]
fn high_tail_confidence_bins_separate_deterministic_from_prose_in_top_quartile() {
    let mut ctrl = SplitDepthController::new();
    let code = [0.985f32; 7];
    let prose = [0.78f32; 7];
    for round in 0..64 {
        let (conf, accepted) = if round % 2 == 0 {
            (&code[..], 7usize)
        } else {
            (&prose[..], 3usize)
        };
        ctrl.observe_round(
            1,
            8,
            1_200,
            50,
            10_000,
            true,
            accepted + 1,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 7,
                accepted,
                confidence: conf,
                survival: None,
            }],
        );
    }
    let c_code = ctrl.conditional_confidence(1, 0.985);
    let c_prose = ctrl.conditional_confidence(1, 0.78);
    assert!(
        c_code > 0.94 && c_prose < 0.82 && (c_code - c_prose) > 0.14,
        "8-bin tail must separate 0.985 ({c_code:.3}) from 0.78 ({c_prose:.3})"
    );
}

#[test]
fn choose_hetero_verify_graph_causal_makespan_probing_filtration_and_below_local_floor() {
    let ctrl = SplitDepthController::new();
    let graphs: Vec<NamedSpecGraph> = [64, 109, 182, 395, 512]
        .into_iter()
        .map(|p| verify_graph(64, p))
        .collect();
    let cands: Vec<&NamedSpecGraph> = graphs.iter().collect();

    let confs = vec![[0.92f32, 0.85, 0.55, 0.35, 0.28, 0.10, 0.05]; 64];
    let lanes: Vec<SplitLaneInput<'_>> = (0..64)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &confs[slot],
        })
        .collect();

    // 1. Long prefill (185 ms) harvests free drafts up to `P=512` (180 ms <= 185 ms).
    //    Short prefill (62 ms) caps at `P=182` (90 ms) instead of stretching to `P=395` (145 ms).
    let full_times = |g: &NamedSpecGraph| match g.graph.packed {
        64 => Some(55_000.0),
        109 => Some(70_000.0),
        182 => Some(90_000.0),
        395 => Some(145_000.0),
        512 => Some(180_000.0),
        _ => None,
    };
    assert_eq!(
        ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(185_000.0), full_times)
            .packed,
        512
    );
    assert_eq!(
        ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(62_000.0), full_times)
            .packed,
        182
    );

    // 2. Unmeasured rung `P=395` behind a long prefill (160 ms) is probed once
    //    because `verify_u (90 ms) < prefill (160 ms)` and `delta_e(182 -> 395) > 0`.
    let missing_395 = |g: &NamedSpecGraph| match g.graph.packed {
        109 => Some(70_000.0),
        182 => Some(90_000.0),
        _ => None,
    };
    assert_eq!(
        ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(160_000.0), missing_395)
            .packed,
        395
    );

    // 3. Strict `\mathcal{F}_{P_u}` filtration invariance: at `P=182`, mutating
    //    unadmitted depths `d=3..7` (`0.999` vs `0.001`) must produce bit-identical choices.
    let mut hi_confs = confs.clone();
    let mut lo_confs = confs.clone();
    for row in &mut hi_confs {
        row[3] = 0.999;
        row[4] = 0.999;
        row[5] = 0.999;
        row[6] = 0.999;
    }
    for row in &mut lo_confs {
        row[3] = 0.001;
        row[4] = 0.001;
        row[5] = 0.001;
        row[6] = 0.001;
    }
    let hi_lanes: Vec<SplitLaneInput<'_>> = (0..64)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &hi_confs[slot],
        })
        .collect();
    let lo_lanes: Vec<SplitLaneInput<'_>> = (0..64)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &lo_confs[slot],
        })
        .collect();
    let c_hi =
        ctrl.choose_hetero_verify_graph_causal(64, &hi_lanes, &cands, Some(62_000.0), full_times);
    let c_lo =
        ctrl.choose_hetero_verify_graph_causal(64, &lo_lanes, &cands, Some(62_000.0), full_times);
    assert_eq!(c_hi.packed, 182);
    assert_eq!(c_lo.packed, 182);
    assert_eq!(
        c_hi.expected_emitted.to_bits(),
        c_lo.expected_emitted.to_bits()
    );

    // 4. Below-`local_floor` rung (`P=384 < 512` on `b256`) still computes exact
    //    `delta_e(384 -> 512) > 0` so C1024 upgrades cleanly from 384 to 512.
    let b256_graphs: Vec<NamedSpecGraph> = [384, 512, 768, 1024, 1536, 2048]
        .into_iter()
        .map(|p| verify_graph(256, p))
        .collect();
    let b256_cands: Vec<&NamedSpecGraph> = b256_graphs.iter().collect();
    let b256_confs = vec![[0.92f32, 0.86, 0.78, 0.65, 0.50, 0.35, 0.20]; 256];
    let b256_lanes: Vec<SplitLaneInput<'_>> = (0..256)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &b256_confs[slot],
        })
        .collect();
    let b256_times = |g: &NamedSpecGraph| match g.graph.packed {
        384 => Some(138_000.0),
        512 => Some(158_000.0),
        768 => Some(200_000.0),
        1024 => Some(244_000.0),
        1536 => Some(330_000.0),
        2048 => Some(418_000.0),
        _ => None,
    };
    let chosen_b256 = ctrl.choose_hetero_verify_graph_causal(
        256,
        &b256_lanes,
        &b256_cands,
        Some(120_000.0),
        b256_times,
    );
    assert!(
        chosen_b256.packed >= 512,
        "must upgrade past below-local_floor rung P=384 when P=512 improves rate, got {}",
        chosen_b256.packed
    );
}

#[test]
fn choose_hetero_verify_graph_causal_adapts_without_polluting_steady_timing() {
    let mut ctrl = SplitDepthController::new();
    // Seed pure-decode steady timing for `b64` rungs first.
    for &(p, v_us) in &[
        (96, 62_000),
        (128, 70_000),
        (192, 90_000),
        (256, 112_000),
        (384, 159_000),
        (512, 209_000),
    ] {
        ctrl.observe_round(64, p, 6_000, 100, v_us, true, 128, &[]);
    }
    let steady_before = ctrl.measured_total_us(64, 128).unwrap();

    let graphs: Vec<NamedSpecGraph> = [96, 128, 192, 256, 384, 512]
        .into_iter()
        .map(|p| verify_graph(64, p))
        .collect();
    let cands: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let raw_conf = [0.91f32, 0.89, 0.86, 0.82, 0.78, 0.74, 0.70];
    let outcomes: Vec<SplitLaneOutcome<'_>> = (0..64)
        .map(|slot| SplitLaneOutcome {
            slot,
            generation: 1,
            offered: 7,
            accepted: 1,
            confidence: &raw_conf,
            survival: None,
        })
        .collect();
    // Train via non-steady `HeteroSplit` observations (with huge 450ms sibling prefill).
    for _ in 0..16 {
        ctrl.observe_round(64, 128, 6_000, 100, 450_000, false, 128, &outcomes);
    }
    // Pure-decode `verify_us` must be completely untouched by `steady = false`.
    let steady_after = ctrl.measured_total_us(64, 128).unwrap();
    assert_eq!(steady_before.to_bits(), steady_after.to_bits());

    // Adapted selector shrinks to tight rung `<= 128` behind a short prefill.
    let lanes: Vec<SplitLaneInput<'_>> = (0..64)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 1,
            ceiling: 8,
            confidence: &raw_conf,
        })
        .collect();
    let choice = ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(50_000.0), |g| {
        ctrl.measured_total_us(64, g.graph.packed)
    });
    assert!(
        choice.packed <= 128,
        "calibrated HeteroSplit selector must shrink under over-confident drafts, got {}",
        choice.packed
    );
}
