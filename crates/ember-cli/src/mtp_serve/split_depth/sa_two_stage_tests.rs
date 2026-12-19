//! Tests verifying unified calibrated two-regime SA frontier ordering and
//! continuous `d = sa_tail_start - 1 -> sa_tail_start` survival calibration in
//! [`SplitDepthController`] and [`winner_tree`].
//!
//! On SA-extended waves (`sa_tail_start < usize::MAX`), host unified waterfill
//! (`sa_tail.rs`) uploads exact per-lane `speculative_prefix_limits` summing
//! `<= TARGET_CAP`, so GPU `_split_verify_cohort_prologue_kernel` +
//! `PreparedCausalPrefixAllocation` fast path + `_split_verify_sa_grant_kernel`
//! execute the exact unified calibrated survival frontier on EVERY rung
//! (`P <= 6*L` and `P > 6*L`, Wide, Narrow, and saturated `C=1024`).

use ember_core::mtp::SpecGraph;

use super::super::dp_ep_split_depth::pair_index;
use super::{
    winner_tree, NamedSpecGraph, SplitDepthController, SplitLaneInput, SplitLaneOutcome,
    SPLIT_COST_PROBE_SAMPLES,
};

fn mk_sa_graph(batch: usize, packed: usize) -> NamedSpecGraph {
    NamedSpecGraph {
        name: format!("packed-verify{batch}x16-drafts5-tokens{packed}"),
        graph: SpecGraph {
            batch,
            width: 16,
            drafts: 5,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 16,
        draft_cursor_lag: Some(0),
    }
}

/// Exact unified calibrated survival oracle matching `SplitDepthController`
/// and `sa_tail` host waterfill when `sa_tail_start < usize::MAX`.
fn exact_unified_sa_emitted(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    packed: usize,
    sa_tail_start: usize,
) -> f64 {
    let mut items = Vec::new();
    for lane in lanes {
        let max_d = lane.ceiling.saturating_sub(1).min(lane.confidence.len());
        let mut raw = 1.0f64;
        let mut prev_cal = 1.0f64;
        for d in 0..max_d {
            let sc = f64::from(lane.confidence[d]);
            let sc = if sc > 0.0 {
                if sc <= 1.0 {
                    sc
                } else if sc.is_finite() {
                    1.0
                } else {
                    0.0
                }
            } else {
                0.0
            };
            raw *= sc;
            let cal = if d < sa_tail_start {
                let factor = ctrl.lane_calibration_factor(lane.slot, lane.generation, d);
                prev_cal.min(raw * factor)
            } else {
                prev_cal.min(prev_cal * sc)
            };
            prev_cal = cal;
            items.push(cal);
        }
    }
    items.sort_by(|a, b| b.total_cmp(a));
    let extra = packed.saturating_sub(lanes.len()).min(items.len());
    lanes.len() as f64 + items[..extra].iter().sum::<f64>()
}

#[test]
fn b64_sa16_unified_frontier_unlocks_sa_inside_p384_and_upgrades_cleanly() {
    // Aider C256 (`B=64/rank`, `PROP_W=6`, `sum(base) = 384`):
    // 32 lanes have high DSpark confidence + 10-token SA match (`h_sa = 0.90`);
    // 32 lanes have moderate DSpark-only confidence (`0.60`, no SA match).
    // Under unified calibrated waterfill, high-survival SA tails (`0.95^5 * 0.90^k`)
    // beat low-survival DSpark tails (`0.60^2 = 0.36`, `0.60^3 = 0.216`) ALREADY
    // inside `P <= 384` (such as `P = 192, 256, 314, 384`), while `P = 1024`
    // unlocks the remaining full SA + DSpark budget.
    let mut ctrl = SplitDepthController::new();
    let rungs = [96usize, 128, 157, 192, 256, 314, 384, 1024];
    let graphs: Vec<NamedSpecGraph> = rungs.iter().map(|&p| mk_sa_graph(64, p)).collect();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let verify_us = [
        42_000u64, 46_000, 49_000, 53_000, 60_000, 66_000, 72_000, 115_000,
    ];
    for (&p, &vus) in rungs.iter().zip(&verify_us) {
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            ctrl.observe_round(64, p, 4_000, 300, vus, true, 160, &[]);
        }
    }

    let sa_conf: [f32; 15] = [
        0.95, 0.95, 0.95, 0.95, 0.95, // DSpark d=0..4 (`0.95^5 = 0.7738`)
        0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, // SA d=5..14
    ];
    let dspark_only_conf: [f32; 5] = [0.60, 0.60, 0.60, 0.60, 0.60];

    let mut lanes = Vec::with_capacity(64);
    for i in 0..64usize {
        if i < 32 {
            lanes.push(SplitLaneInput {
                slot: i,
                generation: 1,
                ceiling: 16,
                confidence: &sa_conf,
            });
        } else {
            lanes.push(SplitLaneInput {
                slot: i,
                generation: 1,
                ceiling: 6,
                confidence: &dspark_only_conf,
            });
        }
    }

    let (fast_exp, fast_mat) =
        winner_tree::causal_rung_matrix_fast(&ctrl, &lanes, &rungs, Some(0), 5)
            .expect("B=64 depth-15 SA wave must stay on the inline winner-tree fast path");
    let (gen_exp, gen_mat) = ctrl.causal_rung_matrix_general(&lanes, &rungs, Some(0), 5);
    for u in 0..rungs.len() {
        assert_eq!(fast_exp[u].to_bits(), gen_exp[u].to_bits(), "u={u}");
        let exact = exact_unified_sa_emitted(&ctrl, &lanes, rungs[u], 5);
        assert!(
            (fast_exp[u] - exact).abs() < 1e-9,
            "P={} unified mismatch: got {:.4}, exact {:.4}",
            rungs[u],
            fast_exp[u],
            exact
        );
        let single = ctrl.expected_emitted_single_budget_with_sa_tail(&lanes, rungs[u], 5);
        assert!(
            (single - fast_exp[u]).abs() < 1e-11,
            "single-budget unified mismatch at P={}: {single} vs {}",
            rungs[u],
            fast_exp[u]
        );
        for v in (u + 1)..rungs.len() {
            let idx = pair_index(u, v);
            assert_eq!(
                fast_mat[idx].to_bits(),
                gen_mat[idx].to_bits(),
                "u={u} v={v}"
            );
        }
    }

    // At `P = 384 == 64 * 6`, unified waterfill STRICTLY beats pure DSpark because
    // 128 low-survival DSpark slots (`0.36..0.078`) are reallocated into high-survival
    // SA tail tokens (`0.696..0.415`).
    let dspark_only_lanes: Vec<SplitLaneInput<'_>> = lanes
        .iter()
        .map(|l| SplitLaneInput {
            slot: l.slot,
            generation: l.generation,
            ceiling: 6,
            confidence: &l.confidence[..5],
        })
        .collect();
    let (base_exp, _) =
        ctrl.causal_rung_matrix_with_sa_tail(&dspark_only_lanes, &rungs, Some(0), 5);
    assert!(
        fast_exp[6] > base_exp[6] + 40.0,
        "P=384 unified SA must gain >40 expected tokens over DSpark-only (got {:.2} vs {:.2})",
        fast_exp[6],
        base_exp[6]
    );

    // Under realistic latency, Dinkelbach upgrades past P=192/256/384 when SA value justifies it.
    let choice = ctrl.choose_verify_graph(64, &lanes, &refs);
    assert!(
        choice.packed >= 384,
        "B=64 mixed SA wave must upgrade to at least P=384 (got {choice:?})"
    );
}

#[test]
fn b256_aider_and_c1024_saturated_unlock_sa_inside_p_le_6l() {
    // Live `aider 4x225` (`lanes = 228/rank`) AND saturated `C=1024` (`lanes = 256/rank`)
    // on `B = 256, rungs = [384, 512, 768, 1024, 1536]`:
    // Even at `P = 512, 768, 1024, 1536` (where `P <= 6*L`), 64 high-confidence SA lanes
    // (`0.94^5 * 0.92^k = 0.675..0.319`) strictly outrank the remaining lanes' low-conf
    // DSpark tails (`0.55^2 = 0.3025`, `0.55^3 = 0.166`).
    let ctrl = SplitDepthController::new();
    let rungs = [384usize, 512, 768, 1024, 1536];
    let sa_conf: [f32; 15] = [
        0.94, 0.94, 0.94, 0.94, 0.94, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92,
    ];
    let dspark_conf: [f32; 5] = [0.55, 0.55, 0.55, 0.55, 0.55];

    for lane_count in [228usize, 256] {
        let mut lanes = Vec::with_capacity(lane_count);
        for i in 0..lane_count {
            if i < 64 {
                lanes.push(SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling: 16,
                    confidence: &sa_conf,
                });
            } else {
                lanes.push(SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling: 6,
                    confidence: &dspark_conf,
                });
            }
        }

        let (fast_exp, fast_mat) =
            winner_tree::causal_rung_matrix_fast(&ctrl, &lanes, &rungs, Some(0), 5)
                .expect("B=256 depth-15 SA wave must stay on inline winner-tree");
        let (gen_exp, gen_mat) = ctrl.causal_rung_matrix_general(&lanes, &rungs, Some(0), 5);
        for u in 0..rungs.len() {
            assert_eq!(fast_exp[u].to_bits(), gen_exp[u].to_bits());
            let exact = exact_unified_sa_emitted(&ctrl, &lanes, rungs[u], 5);
            assert!(
                (fast_exp[u] - exact).abs() < 1e-8,
                "lanes={lane_count} P={} mismatch: got {:.4}, exact {:.4}",
                rungs[u],
                fast_exp[u],
                exact
            );
            for v in (u + 1)..rungs.len() {
                let idx = pair_index(u, v);
                assert_eq!(fast_mat[idx].to_bits(), gen_mat[idx].to_bits());
            }
        }

        let dspark_only_lanes: Vec<SplitLaneInput<'_>> = lanes
            .iter()
            .map(|l| SplitLaneInput {
                slot: l.slot,
                generation: l.generation,
                ceiling: 6,
                confidence: &l.confidence[..5],
            })
            .collect();
        let (base_exp, _) =
            ctrl.causal_rung_matrix_with_sa_tail(&dspark_only_lanes, &rungs, Some(0), 5);
        // At `P = 768, 1024, 1536`, unified SA delivers large positive expected-token gains
        // over DSpark-only even though `P <= 6 * lane_count` (including saturated `256 * 6 == 1536`).
        assert!(
            fast_exp[2] > base_exp[2] + 12.0,
            "lanes={lane_count} P=768 must unlock high-value SA tails ({:.2} vs {:.2})",
            fast_exp[2],
            base_exp[2]
        );
        assert!(
            fast_exp[3] > base_exp[3] + 80.0,
            "lanes={lane_count} P=1024 must unlock high-value SA tails ({:.2} vs {:.2})",
            fast_exp[3],
            base_exp[3]
        );
        assert!(
            fast_exp[4] > base_exp[4] + 150.0,
            "lanes={lane_count} P=1536 must unlock full SA advantage ({:.2} vs {:.2})",
            fast_exp[4],
            base_exp[4]
        );
    }
}

#[test]
fn sa_tail_calibration_anchors_to_calibrated_dspark_depth_without_d4_to_d5_cliff() {
    // Train `SplitDepthController` so `factor(4) > 2.0` (realistic under-predicted
    // independent confidence product on code/tool tokens: `raw_conf = 0.72` at each
    // depth gives `raw(4) = 0.72^5 = 0.1935`, while all 5 drafts are accepted -> `cal(4)`
    // calibrates upward to `> 0.55`).
    //
    // Previously, `d >= 5` used uncalibrated `factor(5) == 1.0`, causing a ~2.5x-3.5x
    // fake cliff drop from `cal(4)` down to `raw(4) * h_sa * 1.0` at `d = 5`, starving
    // C1 `tokens6 -> tokens16` and multi-lane SA upgrades.
    let mut ctrl = SplitDepthController::new();
    let train_conf = [0.72f32; 5];
    for _ in 0..48 {
        let outcome = SplitLaneOutcome {
            slot: 0,
            generation: 1,
            offered: 5,
            accepted: 5,
            confidence: &train_conf,
            survival: None,
        };
        ctrl.observe_round(1, 6, 1_200, 50, 5_000, true, 6, &[outcome]);
    }
    let f4 = ctrl.lane_calibration_factor(0, 1, 4);
    assert!(
        f4 > 2.0,
        "test precondition: factor(4) must calibrate > 2.0x (got {f4:.3})"
    );

    let sa_conf: [f32; 15] = [
        0.72, 0.72, 0.72, 0.72, 0.72, // DSpark d=0..4
        0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, // SA d=5..14
    ];
    let single_lane = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 16,
        confidence: &sa_conf,
    }];

    // Compute exact calibrated `cal(4)` via `d = 0..4`:
    let mut raw = 1.0f64;
    let mut cal4 = 1.0f64;
    for (d, &c) in sa_conf[..5].iter().enumerate() {
        raw *= f64::from(c);
        cal4 = cal4.min(raw * ctrl.lane_calibration_factor(0, 1, d));
    }
    assert!(
        cal4 > 2.0 * raw,
        "cal(4)={cal4:.4} must exceed 2*raw={:.4}",
        2.0 * raw
    );
    let expected_sa_gain: f64 = (1..=10).map(|k| cal4 * 0.85f64.powi(k)).sum();
    let old_cliff_sa_gain: f64 = (1..=10).map(|k| raw * 0.85f64.powi(k)).sum();

    // 1. C1 single-lane `causal_rung_matrix_with_sa_tail` (`tokens6 -> tokens16`):
    let c1_packeds = [2usize, 4, 6, 16];
    let (c1_exp, c1_mat) =
        ctrl.causal_rung_matrix_with_sa_tail(&single_lane, &c1_packeds, Some(0), 5);
    let c1_delta_6_16 = c1_mat[pair_index(2, 3)];
    assert!(
        (c1_delta_6_16 - expected_sa_gain).abs() < 1e-6,
        "C1 DeltaE(6->16) must anchor onto cal(4)*h_sa^k ({c1_delta_6_16:.4} vs {expected_sa_gain:.4}; old cliff={old_cliff_sa_gain:.4})"
    );
    assert!(
        ((c1_exp[3] - c1_exp[2]) - expected_sa_gain).abs() < 1e-6,
        "C1 expected_at[16]-expected_at[6] must match anchored SA gain"
    );
    let single_16 = ctrl.expected_emitted_single_budget_with_sa_tail(&single_lane, 16, 5);
    assert!((single_16 - c1_exp[3]).abs() < 1e-9);

    // C1 `walk_rungs_single_lane`: set `dt(6->16) = 3_000 us` and `lambda` between
    // `old_cliff_sa_gain / 3000` and `expected_sa_gain / 3000`, so the old cliff
    // refused `tokens16` while anchored calibration upgrades to `tokens16`!
    let c1_graphs: Vec<NamedSpecGraph> = c1_packeds.iter().map(|&p| mk_sa_graph(1, p)).collect();
    let c1_refs: Vec<&NamedSpecGraph> = c1_graphs.iter().collect();
    let c1_us = [4_000.0, 4_500.0, 5_000.0, 8_000.0];
    let mid_lambda = 0.5 * (expected_sa_gain + old_cliff_sa_gain) / 3_000.0;
    let (chosen_u, _) =
        ctrl.walk_rungs_single_lane(&single_lane[0], &c1_refs, &c1_us, 16, mid_lambda, 5);
    assert_eq!(
        c1_packeds[chosen_u], 16,
        "anchored cal(4)*h_sa^k must upgrade C1 tokens6->tokens16 at lambda={mid_lambda:.6}"
    );

    // 2. Multi-lane (`n=4`) parity across `winner_tree`, `general`, and `exact`:
    let multi_lanes = [
        single_lane[0],
        SplitLaneInput {
            slot: 1,
            generation: 1,
            ceiling: 6,
            confidence: &[0.40; 5],
        },
        SplitLaneInput {
            slot: 2,
            generation: 1,
            ceiling: 6,
            confidence: &[0.40; 5],
        },
        SplitLaneInput {
            slot: 3,
            generation: 1,
            ceiling: 6,
            confidence: &[0.40; 5],
        },
    ];
    let multi_packeds = [8usize, 12, 16, 24, 64];
    let (fast_e, fast_m) =
        winner_tree::causal_rung_matrix_fast(&ctrl, &multi_lanes, &multi_packeds, Some(0), 5)
            .expect("n=4 inline winner-tree");
    let (gen_e, gen_m) = ctrl.causal_rung_matrix_general(&multi_lanes, &multi_packeds, Some(0), 5);
    for u in 0..multi_packeds.len() {
        assert_eq!(fast_e[u].to_bits(), gen_e[u].to_bits());
        let exact = exact_unified_sa_emitted(&ctrl, &multi_lanes, multi_packeds[u], 5);
        assert!((fast_e[u] - exact).abs() < 1e-9);
        for v in (u + 1)..multi_packeds.len() {
            assert_eq!(
                fast_m[pair_index(u, v)].to_bits(),
                gen_m[pair_index(u, v)].to_bits()
            );
        }
    }
}

#[test]
fn narrow_b8_walk_rungs_unified_matches_general_bit_for_bit_across_unsorted_slots() {
    let ctrl = SplitDepthController::new();
    let rungs = [16usize, 24, 32, 48, 128];
    let graphs: Vec<NamedSpecGraph> = rungs.iter().map(|&p| mk_sa_graph(8, p)).collect();
    let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
    let cand_us = [10_000.0f64, 11_000.0, 12_000.0, 13_500.0, 22_000.0];

    let sa_conf: [f32; 15] = [
        0.96, 0.96, 0.96, 0.96, 0.96, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95,
    ];
    let low_conf: [f32; 5] = [0.40, 0.08, 0.08, 0.08, 0.08];
    let lanes: Vec<SplitLaneInput<'_>> = (0..8usize)
        .map(|i| SplitLaneInput {
            slot: 7 - i, // unsorted slots to exercise `SORTED = false`
            generation: 1,
            ceiling: if i < 4 { 16 } else { 6 },
            confidence: if i < 4 { &sa_conf[..] } else { &low_conf[..] },
        })
        .collect();
    let total_ceiling: usize = lanes.iter().map(|l| l.ceiling).sum();

    for &lambda in &[0.0005f64, 0.001, 0.0015, 0.002, 0.004] {
        let ref_res = ctrl.walk_rungs_general(&lanes, &refs, &cand_us, total_ceiling, lambda, 5);
        let fast_res =
            winner_tree::walk_rungs_fast(&ctrl, &lanes, &refs, &cand_us, total_ceiling, lambda, 5)
                .expect("B=8 depth-15 SA wave must stay on winner-tree");
        assert_eq!(fast_res.0, ref_res.0, "rung mismatch lambda={lambda}");
        assert_eq!(
            fast_res.1.to_bits(),
            ref_res.1.to_bits(),
            "expected mismatch lambda={lambda}"
        );
    }
}

#[test]
fn unified_sa_zero_and_neg_zero_dspark_lanes_never_starve_high_survival_sa_tails() {
    // Under unified host waterfill, a non-SA lane with `0.0` / `-0.0` DSpark confidence
    // receives 0 DSpark draft slots at `P=12`, freeing all 5 of its slots for Lane 0's
    // high-survival SA tail (`0.95^5 * 0.92^k`), and `winner_tree` matches `general` bit-for-bit.
    let ctrl = SplitDepthController::new();
    let sa_conf: [f32; 15] = [
        0.95, 0.95, 0.95, 0.95, 0.95, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92,
    ];
    for zero in [0.0f32, -0.0f32] {
        let zero_conf: [f32; 5] = [zero, zero, zero, zero, zero];
        let lanes = [
            SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 16,
                confidence: &sa_conf,
            },
            SplitLaneInput {
                slot: 1,
                generation: 1,
                ceiling: 6,
                confidence: &zero_conf,
            },
        ];
        let packeds = [12usize, 22];
        let (e_mat, d_mat) =
            winner_tree::causal_rung_matrix_fast(&ctrl, &lanes, &packeds, Some(0), 5)
                .expect("inline winner-tree must handle +/-0.0 DSpark confidence");
        let (e_gen, d_gen) = ctrl.causal_rung_matrix_general(&lanes, &packeds, Some(0), 5);
        assert_eq!(e_mat[0].to_bits(), e_gen[0].to_bits());
        assert_eq!(e_mat[1].to_bits(), e_gen[1].to_bits());
        assert_eq!(
            d_mat[pair_index(0, 1)].to_bits(),
            d_gen[pair_index(0, 1)].to_bits()
        );
        let expected_p12 = exact_unified_sa_emitted(&ctrl, &lanes, 12, 5);
        let expected_p22 = exact_unified_sa_emitted(&ctrl, &lanes, 22, 5);
        assert!(
            (e_mat[0] - expected_p12).abs() < 1e-11,
            "zero={zero:?}: P=12 must grant 5 SA tokens to lane 0 (got {}, expected {expected_p12})",
            e_mat[0]
        );
        assert!(
            (e_mat[1] - expected_p22).abs() < 1e-11,
            "zero={zero:?}: P=22 must grant all 10 SA tokens to lane 0 (got {}, expected {expected_p22})",
            e_mat[1]
        );
    }
}

#[test]
fn sa_tail_causal_lookahead_uses_historical_sa_hazard_and_stays_inline_at_depth15() {
    let mut ctrl = SplitDepthController::new();
    // Warm only DSpark depths `0..5` (matching live `observe_round`, which only
    // receives 5-wide `proposal_confidence`); depths `5..15` stay cold at 0.65.
    let dspark_obs = [0.95f32; 5];
    for _ in 0..8 {
        ctrl.observe_round(
            2,
            12,
            1_200,
            60,
            4_000,
            true,
            12,
            &[
                SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 5,
                    accepted: 5,
                    confidence: &dspark_obs,
                    survival: None,
                },
                SplitLaneOutcome {
                    slot: 1,
                    generation: 2,
                    offered: 5,
                    accepted: 5,
                    confidence: &dspark_obs,
                    survival: None,
                },
            ],
        );
        ctrl.observe_round(2, 32, 1_200, 60, 6_500, true, 24, &[]);
    }

    // Combined-1216 SA-extended verifier pair (`D=5, E=10, W=16`):
    // DSpark drafts `0..5` at 0.96, SA tail `5..15` at historical `h_sa = 0.94`.
    let mut conf15 = [0.94f32; 15];
    for c in &mut conf15[..5] {
        *c = 0.96;
    }
    let lanes = [
        SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 16,
            confidence: &conf15,
        },
        SplitLaneInput {
            slot: 1,
            generation: 2,
            ceiling: 16,
            confidence: &conf15,
        },
    ];
    let packeds = [12usize, 32];

    // Inline fast path MUST handle `drafts = 15` (`Some(...)`, zero heap fallback)
    // and match `causal_rung_matrix_general` bit-for-bit!
    let (inline_exp, inline_mat) =
        winner_tree::causal_rung_matrix_fast(&ctrl, &lanes, &packeds, None, 5)
            .expect("depth-15 SA wave must stay on the zero-alloc inline fast path");
    let (gen_exp, gen_mat) = ctrl.causal_rung_matrix_general(&lanes, &packeds, None, 5);
    for u in 0..2 {
        assert_eq!(inline_exp[u].to_bits(), gen_exp[u].to_bits());
    }
    assert_eq!(
        inline_mat[pair_index(0, 1)].to_bits(),
        gen_mat[pair_index(0, 1)].to_bits()
    );

    // Compare SA-aware lookahead (`sa_tail_start = 5`) vs cold 0.65 prior (`usize::MAX`):
    // SA-aware lookahead recovers >2.4x higher causal DeltaE across the 12 -> 32 rung gap.
    let (_, cold_mat) = ctrl.causal_rung_matrix_with_sa_tail(&lanes, &packeds, None, usize::MAX);
    let de_sa = inline_mat[pair_index(0, 1)];
    let de_cold = cold_mat[pair_index(0, 1)];
    assert!(
        de_sa > de_cold * 2.2 && de_sa > 10.0,
        "SA-aware causal lookahead must preserve full h_sa tail gain (de_sa={de_sa:.3}, de_cold={de_cold:.3})"
    );

    // Single-lane (`C=1`) and multi-lane (`C=2`) `choose_verify_graph` with SA
    // candidates (`width=16, drafts=5`) must upgrade to the wider SA verifier rung.
    let c12 = mk_sa_graph(2, 12);
    let c32 = mk_sa_graph(2, 32);
    let choice2 = ctrl.choose_verify_graph(2, &lanes, &[&c12, &c32]);
    assert_eq!(
        choice2.packed, 32,
        "C=2 SA wave with h_sa=0.94 must upgrade from P=12 to P=32 (got {choice2:?})"
    );

    // Single-lane parity (`walk_rungs_single_lane` + `causal_rung_matrix_single_lane`).
    let (exp1, mat1) = ctrl.causal_rung_matrix_with_sa_tail(&lanes[..1], &[6, 16], None, 5);
    let (exp1_g, mat1_g) = ctrl.causal_rung_matrix_general(&lanes[..1], &[6, 16], None, 5);
    assert_eq!(exp1[0].to_bits(), exp1_g[0].to_bits());
    assert_eq!(exp1[1].to_bits(), exp1_g[1].to_bits());
    assert_eq!(
        mat1[pair_index(0, 1)].to_bits(),
        mat1_g[pair_index(0, 1)].to_bits()
    );
    assert!(mat1[pair_index(0, 1)] > 5.0);
}
