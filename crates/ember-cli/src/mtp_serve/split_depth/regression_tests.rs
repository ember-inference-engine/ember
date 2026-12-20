//! Regression and A/B tests for [`SplitDepthController`] ceiling clamping,
//! KV-drift rung-rate rescaling, incremental table refresh, and `HeteroSplit`
//! ramp throughput.

use ember_core::mtp::SpecGraph;

use super::{
    NamedSpecGraph, SplitDepthController, SplitLaneInput, SplitLaneOutcome, SplitVerifyReason,
    INLINE_DEPTHS, SPLIT_COST_PROBE_SAMPLES,
};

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

#[test]
fn host_ceiling_beyond_confidence_horizon_is_clamped_before_rung_choice() {
    let mut graphs = vec![verify_graph(2, 4), verify_graph(2, 8)];
    graphs.sort_by_key(|g| g.graph.packed);
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let conf = [0.5f32];
    let lanes = [
        SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        },
        SplitLaneInput {
            slot: 1,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        },
    ];
    // Each lane's confidence slice admits one draft beyond the pending
    // token, so the combined reachable ceiling is 4, not the host's 16.
    let measured = || {
        let mut ctrl = SplitDepthController::new();
        for g in &graphs {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                ctrl.observe_round(2, g.graph.packed, 1_200, 50, 4_000, true, 4, &[]);
            }
        }
        ctrl
    };

    let ctrl = measured();
    let choice = ctrl.choose_verify_graph(2, &lanes, &refs);
    assert_eq!(choice.packed, 4);
    assert_eq!(choice.reason, SplitVerifyReason::CeilingCap);

    let ctrl = measured();
    let choice =
        ctrl.choose_hetero_verify_graph_causal(2, &lanes, &refs, Some(20_000.0), |_| Some(4_000.0));
    assert_eq!(choice.packed, 4);
    assert_eq!(choice.reason, SplitVerifyReason::CeilingCap);

    let mut ctrl = measured();
    let steps_before = ctrl
        .batch_stats(2)
        .map_or(0, |bstats| bstats.steps_since_refresh);
    let choice = ctrl.choose_verify_graph_scheduled(2, &lanes, &refs);
    assert_eq!(choice.packed, 4);
    assert_eq!(choice.reason, SplitVerifyReason::CeilingCap);
    assert_eq!(
        ctrl.batch_stats(2)
            .map_or(0, |bstats| bstats.steps_since_refresh),
        steps_before,
        "a fully covered ceiling must not advance refresh scheduling"
    );
}

#[test]
fn partial_cached_table_refresh_and_slot_calibration_reset_are_bit_exact() {
    let mut ctrl = SplitDepthController::new();
    let wide_conf: Vec<f32> = (0..24)
        .map(|d| (0.96 - 0.025 * d as f32).max(0.1))
        .collect();
    let narrow_conf = [0.88f32, 0.76, 0.64, 0.52, 0.40];

    // 1. Wide 24-depth rounds populate both inline and tail calibration/cond tables.
    for _ in 0..4 {
        ctrl.observe_round(
            1,
            25,
            1_200,
            50,
            12_000,
            true,
            18,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 24,
                accepted: 17,
                confidence: &wide_conf,
                survival: None,
            }],
        );
    }
    let (depths_tail_ptr, factors_tail_ptr) = {
        let slot = ctrl.slots[0].as_ref().unwrap();
        assert_eq!(slot.depths_tail.len(), 24 - INLINE_DEPTHS);
        assert_eq!(slot.factors_tail.len(), 24 - INLINE_DEPTHS);
        (slot.depths_tail.as_ptr(), slot.factors_tail.as_ptr())
    };

    // 2. Narrow 5-depth rounds refresh only `0..5` while remaining bit-exact
    //    with a full table refresh across all 24 populated depths.
    for _ in 0..4 {
        ctrl.observe_round(
            1,
            6,
            1_200,
            50,
            5_000,
            true,
            4,
            &[SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 5,
                accepted: 3,
                confidence: &narrow_conf,
                survival: None,
            }],
        );
    }
    let mut full_rebuilt = ctrl.clone();
    full_rebuilt.refresh_cached_tables_upto(usize::MAX);
    assert_eq!(
        ctrl.cached_pop_factors.map(f64::to_bits),
        full_rebuilt.cached_pop_factors.map(f64::to_bits)
    );
    assert_eq!(
        ctrl.cached_pop_factors_tail
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        full_rebuilt
            .cached_pop_factors_tail
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    for d in 0..INLINE_DEPTHS {
        assert_eq!(
            ctrl.cached_cond_table[d].map(f64::to_bits),
            full_rebuilt.cached_cond_table[d].map(f64::to_bits)
        );
        assert_eq!(ctrl.cached_cond_bins[d], full_rebuilt.cached_cond_bins[d]);
    }
    for (a, b) in ctrl
        .cached_cond_table_tail
        .iter()
        .zip(&full_rebuilt.cached_cond_table_tail)
    {
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    }
    assert_eq!(
        ctrl.cached_cond_bins_tail,
        full_rebuilt.cached_cond_bins_tail
    );

    // 3. Slot generation turnover reuses tail Vec storage in place without
    //    leaking prior generation accumulators into unobserved depths.
    ctrl.observe_round(
        1,
        21,
        1_200,
        50,
        10_000,
        true,
        10,
        &[SplitLaneOutcome {
            slot: 0,
            generation: 2,
            offered: 20,
            accepted: 9,
            confidence: &wide_conf[..20],
            survival: None,
        }],
    );
    let slot = ctrl.slots[0].as_ref().unwrap();
    assert_eq!(slot.generation, 2);
    assert_eq!(slot.depth_len, 20);
    assert_eq!(slot.depths_tail.len(), 20 - INLINE_DEPTHS);
    assert_eq!(slot.factors_tail.len(), 20 - INLINE_DEPTHS);
    assert_eq!(slot.depths_tail.as_ptr(), depths_tail_ptr);
    assert_eq!(slot.factors_tail.as_ptr(), factors_tail_ptr);
}

#[test]
fn kv_drift_rescales_rung_rates_and_prevents_false_refresh_backoff() {
    let mut ctrl = SplitDepthController::new();
    for _ in 0..SPLIT_COST_PROBE_SAMPLES {
        ctrl.observe_round(1, 4, 1_000, 50, 5_000, true, 3, &[]);
        ctrl.observe_round(1, 8, 1_000, 50, 8_000, true, 5, &[]);
    }
    let r4_short = ctrl
        .batch_stats(1)
        .unwrap()
        .rung(4)
        .unwrap()
        .rate
        .unwrap()
        .rate();
    assert!(r4_short > 4.5e-4, "short-context P=4 rate ~0.496 tok/ms");

    // Context doubles (2x verify latency on active rung P=8); unvisited P=4's
    // stored rate must rescale into the new drift frame so it cannot look
    // artificially 2x faster than freshly measured long-context rungs.
    for _ in 0..3 {
        ctrl.observe_round(1, 8, 1_000, 50, 16_000, true, 5, &[]);
    }
    let scale_long = ctrl.batch_stats(1).unwrap().drift.effective_scale();
    assert!((scale_long - 2.0).abs() < 1e-3, "got scale={scale_long}");
    let r4_scaled = ctrl
        .batch_stats(1)
        .unwrap()
        .rung(4)
        .unwrap()
        .rate
        .unwrap()
        .rate();
    assert!(
        r4_scaled < 3.0e-4,
        "unvisited P=4 rate must scale down with 2x drift, got {r4_scaled}"
    );

    // Refreshing P=8 at long context must stay competitive (`backoff == 0`),
    // not get falsely backed off against stale short-context P=4.
    ctrl.batch_stats_or_insert_mut(1).pending_refresh = Some(8);
    ctrl.observe_round(1, 8, 1_000, 50, 16_000, true, 5, &[]);
    assert_eq!(ctrl.batch_stats(1).unwrap().rung(8).unwrap().backoff, 0);

    // Refreshing competitive P=4 at long context also stays at `backoff == 0`.
    ctrl.batch_stats_or_insert_mut(1).pending_refresh = Some(4);
    ctrl.observe_round(1, 4, 1_000, 50, 10_000, true, 3, &[]);
    assert_eq!(ctrl.batch_stats(1).unwrap().rung(4).unwrap().backoff, 0);

    // Context shrinks back to 1x: unvisited P=4's rate rescales back up.
    for _ in 0..3 {
        ctrl.observe_round(1, 8, 1_000, 50, 8_000, true, 5, &[]);
    }
    let scale_back = ctrl.batch_stats(1).unwrap().drift.effective_scale();
    assert!((scale_back - 1.0).abs() < 1e-3, "got scale={scale_back}");
    let r4_rescaled = ctrl
        .batch_stats(1)
        .unwrap()
        .rung(4)
        .unwrap()
        .rate
        .unwrap()
        .rate();
    assert!(
        r4_rescaled > 4.5e-4,
        "unvisited P=4 rate must scale back up on 1x drift recovery, got {r4_rescaled}"
    );

    // A genuinely dominated rung still backs off on refresh.
    ctrl.batch_stats_or_insert_mut(1).pending_refresh = Some(2);
    ctrl.observe_round(1, 2, 1_000, 50, 30_000, true, 1, &[]);
    assert_eq!(ctrl.batch_stats(1).unwrap().rung(2).unwrap().backoff, 1);
}

#[test]
fn ember_hetero_split_vs_spec_width_one_cold_ramp_and_churn_ab_c256_to_c2048() {
    // Deterministic A/B benchmark across C256..C2048 comparing Ember's current
    // `SpecWidthOne` (`1` tok/lane) against causal `HeteroSplit` during cold
    // ramp + 15% continuous cold-arrival churn.
    let mut seed = 0x2008_cafe_beef_u64;
    let mut next_f64 = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let configs: &[(&str, usize, &[usize], &[u64], u64)] = &[
        (
            "C256-b64",
            64,
            &[96, 128, 192, 256, 384, 512],
            &[68_000, 76_000, 96_000, 118_000, 165_000, 215_000],
            52_000,
        ),
        (
            "C512-b128",
            128,
            &[192, 256, 384, 512, 768, 1024],
            &[95_000, 108_000, 138_000, 170_000, 235_000, 300_000],
            75_000,
        ),
        (
            "C1024-b256",
            256,
            &[384, 512, 768, 1024, 1536, 2048],
            &[138_000, 158_000, 200_000, 244_000, 330_000, 418_000],
            110_000,
        ),
        (
            "C2048-b512",
            512,
            &[768, 1024, 1536, 2048, 3072, 4096],
            &[208_000, 238_000, 298_000, 358_000, 480_000, 602_000],
            170_000,
        ),
    ];

    for &(label, batch, packeds, verify_us, w1_us) in configs {
        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(batch, p)).collect();
        let cands: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let timing_for = |g: &NamedSpecGraph| -> Option<f64> {
            packeds
                .iter()
                .position(|&p| p == g.graph.packed)
                .map(|i| verify_us[i] as f64)
        };
        let mut ctrl = SplitDepthController::new();
        let mut gens = vec![1i64; batch];
        let mut slot_hard: Vec<bool> = (0..batch).map(|s| s % 10 < 3).collect();

        let mut w1_toks = 0usize;
        let mut w1_total_us = 0u128;
        let mut hs_toks = 0usize;
        let mut hs_total_us = 0u128;
        let mut total_lanes = 0usize;

        for wave in 0..120usize {
            let active_lanes = if wave < 20 {
                (batch / 4).max(16)
            } else if wave < 40 {
                batch / 2
            } else {
                batch
            };
            if wave > 0 && wave % 8 == 0 {
                for s in 0..active_lanes {
                    if next_f64() < 0.15 {
                        gens[s] += 1;
                        slot_hard[s] = next_f64() < 0.45;
                    }
                }
            }
            // Mix of suffix prefills (60%) and cold prompt prefills (40%).
            let prefill_us = if next_f64() < 0.60 {
                verify_us[1]
            } else {
                verify_us[3].saturating_add(25_000)
            };
            let prop_us = 6_000u64;

            let mut conf_arr = Vec::with_capacity(active_lanes);
            let mut true_accept = Vec::with_capacity(active_lanes);
            for &hard in slot_hard.iter().take(active_lanes) {
                let base_raw = if hard { 0.84f32 } else { 0.90f32 };
                let row = [
                    base_raw,
                    base_raw * 0.98,
                    base_raw * 0.96,
                    base_raw * 0.94,
                    base_raw * 0.92,
                    base_raw * 0.90,
                    base_raw * 0.88,
                ];
                let step_true = if hard {
                    [0.58, 0.42, 0.30, 0.22, 0.16, 0.12, 0.08]
                } else {
                    [0.86, 0.72, 0.58, 0.46, 0.36, 0.28, 0.20]
                };
                let mut acc = 0usize;
                for &p_step in &step_true {
                    if next_f64() < p_step {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                conf_arr.push(row);
                true_accept.push(acc);
            }
            let lane_inputs: Vec<SplitLaneInput<'_>> = (0..active_lanes)
                .map(|s| SplitLaneInput {
                    slot: s,
                    generation: gens[s],
                    ceiling: 8,
                    confidence: &conf_arr[s],
                })
                .collect();

            let choice = ctrl.choose_hetero_verify_graph_causal(
                batch,
                &lane_inputs,
                &cands,
                Some((prefill_us + prop_us) as f64),
                timing_for,
            );
            let mut draft_order: Vec<(f64, usize)> = Vec::with_capacity(active_lanes * 7);
            for (s, row) in conf_arr.iter().enumerate() {
                let mut prod = 1.0f64;
                for &c in row {
                    prod *= f64::from(c);
                    draft_order.push((prod, s));
                }
            }
            draft_order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut offered = vec![0usize; active_lanes];
            let extra = choice
                .packed
                .saturating_sub(active_lanes)
                .min(draft_order.len());
            for &(_, s) in &draft_order[..extra] {
                offered[s] += 1;
            }
            let hs_emit: usize = (0..active_lanes)
                .map(|s| 1 + true_accept[s].min(offered[s]))
                .sum();
            let v_us = verify_us[choice.index];
            let hs_wave_us = v_us.max(prefill_us + prop_us);
            let w1_wave_us = w1_us.max(prefill_us);

            let outcomes: Vec<SplitLaneOutcome<'_>> = (0..active_lanes)
                .map(|s| SplitLaneOutcome {
                    slot: s,
                    generation: gens[s],
                    offered: offered[s],
                    accepted: true_accept[s].min(offered[s]),
                    confidence: &conf_arr[s],
                    survival: None,
                })
                .collect();
            ctrl.observe_round(
                batch,
                choice.packed,
                prop_us,
                100,
                hs_wave_us.saturating_sub(prop_us),
                false,
                hs_emit,
                &outcomes,
            );

            if wave >= 20 {
                w1_toks += active_lanes;
                w1_total_us += u128::from(w1_wave_us);
                hs_toks += hs_emit;
                hs_total_us += u128::from(hs_wave_us);
                total_lanes += active_lanes;
            }
        }

        let w1_rate = (w1_toks as f64) / ((w1_total_us as f64) * 1e-6);
        let hs_rate = (hs_toks as f64) / ((hs_total_us as f64) * 1e-6);
        let hs_tok_per_lane = (hs_toks as f64) / (total_lanes as f64);
        eprintln!(
            "Ember HeteroSplit vs SpecWidthOne [{label}]: SpecWidthOne={w1_rate:.1} tok/s (1.00 tok/lane) -> HeteroSplit={hs_rate:.1} tok/s ({hs_tok_per_lane:.2} tok/lane) | speedup={:.2}x",
            hs_rate / w1_rate,
        );
        assert!(
            hs_rate > w1_rate * 1.85,
            "[{label}] HeteroSplit must deliver >1.85x decode throughput over SpecWidthOne during mixed hetero waves (w1={w1_rate:.1}, hs={hs_rate:.1})"
        );
        assert!(
            hs_tok_per_lane > 2.0,
            "[{label}] HeteroSplit must sustain >2.0 tok/lane vs SpecWidthOne's 1.0 (got {hs_tok_per_lane:.2})"
        );
    }
}
