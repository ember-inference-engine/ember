use super::*;

#[test]
fn c1024_mixed_cohort_compacts_unmatched_lanes_and_bursts_sa_lanes_to_16() {
    // Realistic C=1024 cohort on 1 DP-EP rank: B = 256 active lanes inside P = 1,024.
    // 64 lanes are code-editing agents with strong SA-16 matches; 192 lanes are
    // high-entropy prose/reasoning lanes with low DSpark confidence.
    let prop_depth = 5usize;
    let strong_conf = [0.97f32, 0.96, 0.95, 0.95, 0.94];
    let prose_conf = [0.55f32, 0.45, 0.35, 0.30, 0.25];

    let mut lanes = Vec::with_capacity(256);
    for row in 0..256usize {
        if row < 64 {
            lanes.push(HighCBurstLane {
                slot: row,
                generation: 1,
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                is_interactive: false,
                dspark_conf: &strong_conf,
                dspark_hazard_fallback: 0.95,
                sa_extra_len: 10,
                sa_match_len: 12,
                sa_agree_len: 10,
                sa_hazard_cons: 0.95,
                sa_hazard_div: 0.80,
                grammar_forced_tokens: 0,
            });
        } else {
            lanes.push(HighCBurstLane {
                slot: row,
                generation: 1,
                base_ceiling: 6,
                legal_phase2_ceiling: 6,
                is_interactive: false,
                dspark_conf: &prose_conf,
                dspark_hazard_fallback: 0.45,
                sa_extra_len: 0,
                sa_match_len: 0,
                sa_agree_len: 0,
                sa_hazard_cons: 0.0,
                sa_hazard_div: 0.0,
                grammar_forced_tokens: 0,
            });
        }
    }

    let mut scratch = HighCBurstScratch::default();
    let plan = plan_high_c_hetero_waterfill(
        &lanes,
        prop_depth,
        1_024,
        HighCBurstConfig::default(),
        None,
        &mut scratch,
    )
    .expect("C1024 hetero burst waterfill");

    assert_eq!(plan.stats.total_allocated_tokens, 1_024);
    assert_eq!(plan.alloc_lens.iter().sum::<usize>(), 1_024);
    assert_eq!(plan.stats.burst_lanes, 64);
    assert_eq!(plan.stats.compacted_unmatched_lanes, 192);
    // Strong SA lanes burst deep (>= 10 tokens/lane, up to 16), while prose lanes compact to 1–2!
    let min_sa_lane_len = plan.alloc_lens[..64].iter().copied().min().unwrap();
    let max_prose_lane_len = plan.alloc_lens[64..].iter().copied().max().unwrap();
    assert!(
        min_sa_lane_len >= 10,
        "expected strong SA lanes to burst >= 10 tokens, got min {min_sa_lane_len}"
    );
    assert!(
        max_prose_lane_len <= 2,
        "expected low-confidence prose lanes to compact to <= 2 tokens, got max {max_prose_lane_len}"
    );
    assert!(
        plan.stats.uplift_bps_vs_uniform >= 2_500,
        "expected >= +25% uplift vs uniform L=4 at C=1024, got {} bps ({:.1} vs {:.1})",
        plan.stats.uplift_bps_vs_uniform,
        plan.stats.expected_accepted_tokens,
        plan.stats.uniform_baseline_expected_tokens
    );
}

#[test]
fn no_confidence_fallback_still_compacts_unmatched_lanes_and_feeds_sa_bursts() {
    // Even with empty `dspark_conf`, geometric `dspark_hazard_fallback` unlocks
    // High-C compaction when `packed_cap < sum(base_ceilings)`!
    let lanes = [
        HighCBurstLane {
            slot: 0,
            generation: 1,
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            is_interactive: false,
            dspark_conf: &[],
            dspark_hazard_fallback: 0.96,
            sa_extra_len: 10,
            sa_match_len: 10,
            sa_agree_len: 10,
            sa_hazard_cons: 0.94,
            sa_hazard_div: 0.70,
            grammar_forced_tokens: 0,
        },
        HighCBurstLane {
            slot: 1,
            generation: 1,
            base_ceiling: 6,
            legal_phase2_ceiling: 6,
            is_interactive: false,
            dspark_conf: &[],
            dspark_hazard_fallback: 0.35,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
        HighCBurstLane {
            slot: 2,
            generation: 1,
            base_ceiling: 6,
            legal_phase2_ceiling: 6,
            is_interactive: false,
            dspark_conf: &[],
            dspark_hazard_fallback: 0.35,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
    ];

    let mut scratch = HighCBurstScratch::default();
    // Base ceilings sum to 18 > packed_cap = 14: old no-confidence path emitted 0 SA!
    let plan = plan_high_c_hetero_waterfill(
        &lanes,
        5,
        14,
        HighCBurstConfig::default(),
        None,
        &mut scratch,
    )
    .unwrap();

    assert_eq!(plan.stats.total_allocated_tokens, 14);
    assert!(
        plan.sa_lens[0] >= 6,
        "lane 0 should burst >= 6 SA tokens via compaction, got {}",
        plan.sa_lens[0]
    );
    assert!(plan.alloc_lens[1] <= 2 && plan.alloc_lens[2] <= 2);
}

#[test]
fn strict_causal_prefix_monotonicity_holds_under_interactive_and_forced_boosts() {
    let conf_interactive = [0.85f32, 0.80, 0.75];
    let conf_bg = [0.88f32, 0.82, 0.76];
    let lanes = [
        HighCBurstLane {
            slot: 10,
            generation: 1,
            base_ceiling: 4,
            legal_phase2_ceiling: 10,
            is_interactive: true,
            dspark_conf: &conf_interactive,
            dspark_hazard_fallback: 0.80,
            sa_extra_len: 2,
            sa_match_len: 5,
            sa_agree_len: 2,
            sa_hazard_cons: 0.90,
            sa_hazard_div: 0.70,
            grammar_forced_tokens: 4,
        },
        HighCBurstLane {
            slot: 11,
            generation: 1,
            base_ceiling: 4,
            legal_phase2_ceiling: 10,
            is_interactive: false,
            dspark_conf: &conf_bg,
            dspark_hazard_fallback: 0.80,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
    ];

    let mut scratch = HighCBurstScratch::default();
    let cfg = HighCBurstConfig {
        interactive_priority_boost: 1.5,
        ..HighCBurstConfig::default()
    };
    let plan = plan_high_c_hetero_waterfill(&lanes, 3, 10, cfg, None, &mut scratch).unwrap();

    // Interactive lane wins packed budget and receives grammar-forced tail tokens,
    // while `expected_accepted_tokens` stays strictly bounded by true unweighted survival!
    assert!(plan.alloc_lens[0] > plan.alloc_lens[1]);
    assert!(plan.forced_lens[0] > 0);
    assert!(plan.stats.expected_accepted_tokens <= plan.stats.total_allocated_tokens as f64);

    // Verify per-row priority monotonicity across every candidate generated.
    for row in 0..2u32 {
        let row_cands: Vec<&BurstCand> = scratch.cands.iter().filter(|c| c.row == row).collect();
        let mut by_depth = row_cands.clone();
        by_depth.sort_by_key(|c| c.depth);
        for w in by_depth.windows(2) {
            assert_eq!(w[1].depth, w[0].depth + 1);
            assert!(
                w[1].priority_bits <= w[0].priority_bits,
                "causal monotonicity violated on row {row} at depth {}",
                w[1].depth
            );
        }
    }
}

#[test]
fn single_pass_rung_selector_picks_throughput_optimal_packed_cap_for_c512_c1024() {
    let strong_conf = [0.96f32, 0.95, 0.94, 0.93, 0.92];
    let prose_conf = [0.60f32, 0.45, 0.35, 0.25, 0.20];
    let mut lanes = Vec::with_capacity(128);
    for row in 0..128usize {
        if row < 48 {
            lanes.push(HighCBurstLane {
                slot: row,
                generation: 1,
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                is_interactive: false,
                dspark_conf: &strong_conf,
                dspark_hazard_fallback: 0.94,
                sa_extra_len: 10,
                sa_match_len: 10,
                sa_agree_len: 10,
                sa_hazard_cons: 0.94,
                sa_hazard_div: 0.75,
                grammar_forced_tokens: 0,
            });
        } else {
            lanes.push(HighCBurstLane {
                slot: row,
                generation: 1,
                base_ceiling: 6,
                legal_phase2_ceiling: 6,
                is_interactive: false,
                dspark_conf: &prose_conf,
                dspark_hazard_fallback: 0.45,
                sa_extra_len: 0,
                sa_match_len: 0,
                sa_agree_len: 0,
                sa_hazard_cons: 0.0,
                sa_hazard_div: 0.0,
                grammar_forced_tokens: 0,
            });
        }
    }

    // Memory-bandwidth-bound Blackwell step curve: P=256..768 share nearly the
    // same ~45-52 ms MoE weight-read floor, while P=1536 climbs steeply into
    // compute/PCIe overhead. P=768 hits the sweet spot!
    let rungs = [
        HighCBurstRungCandidate {
            packed_cap: 256,
            est_step_us: 45_000.0,
        },
        HighCBurstRungCandidate {
            packed_cap: 512,
            est_step_us: 48_000.0,
        },
        HighCBurstRungCandidate {
            packed_cap: 768,
            est_step_us: 53_000.0,
        },
        HighCBurstRungCandidate {
            packed_cap: 1_536,
            est_step_us: 130_000.0,
        },
    ];

    let mut scratch = HighCBurstScratch::default();
    let choice = choose_high_c_burst_rung(
        &lanes,
        5,
        &rungs,
        HighCBurstConfig::default(),
        None,
        &mut scratch,
    )
    .unwrap()
    .expect("chose optimal rung");

    assert_eq!(choice.packed_cap, 768);
    assert_eq!(choice.rung_index, 2);
    assert!(choice.expected_tok_per_sec > 8_000.0);
    assert!(choice.plan.stats.total_sa_tokens > 200);
    assert!(choice.plan.stats.uplift_bps_vs_uniform > 1_500);
}

#[test]
fn grammar_forced_tokens_beat_uncertain_dspark_tails_under_tight_budget() {
    let forced_lane_conf = [0.98f32, 0.98];
    let noisy_lane_conf = [0.55f32, 0.40];
    let lanes = [
        HighCBurstLane {
            slot: 0,
            generation: 1,
            base_ceiling: 3,
            legal_phase2_ceiling: 8,
            is_interactive: false,
            dspark_conf: &forced_lane_conf,
            dspark_hazard_fallback: 0.98,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 5,
        },
        HighCBurstLane {
            slot: 1,
            generation: 1,
            base_ceiling: 3,
            legal_phase2_ceiling: 3,
            is_interactive: false,
            dspark_conf: &noisy_lane_conf,
            dspark_hazard_fallback: 0.40,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
    ];

    let mut scratch = HighCBurstScratch::default();
    let plan = plan_high_c_hetero_waterfill(
        &lanes,
        2,
        9,
        HighCBurstConfig::default(),
        None,
        &mut scratch,
    )
    .unwrap();

    // All 5 deterministic grammar-forced tokens (~0.94-0.96 survival) win ahead of lane 1's 0.55 draft!
    assert_eq!(plan.forced_lens[0], 5);
    assert_eq!(plan.alloc_lens[0], 8);
    assert_eq!(plan.alloc_lens[1], 1);
}

#[test]
fn edge_cases_and_config_validation_fail_closed() {
    let bad = HighCBurstConfig {
        interactive_priority_boost: 0.5,
        ..HighCBurstConfig::default()
    };
    let mut scratch = HighCBurstScratch::default();
    assert!(plan_high_c_hetero_waterfill(&[], 5, 16, bad, None, &mut scratch).is_err());

    let empty =
        plan_high_c_hetero_waterfill(&[], 5, 16, HighCBurstConfig::default(), None, &mut scratch)
            .unwrap();
    assert!(empty.alloc_lens.is_empty());

    let no_rungs =
        choose_high_c_burst_rung(&[], 5, &[], HighCBurstConfig::default(), None, &mut scratch)
            .unwrap();
    assert!(no_rungs.is_none());
}

#[test]
fn truncated_base_ceiling_gates_grammar_forced_tokens_and_rejects_undersized_packed_cap() {
    let conf = [0.95f32, 0.95, 0.95];
    let lanes = [
        // Lane near `max_tokens`: `base_ceiling = 2 < prop_width = 4` -> `can_extend == false`.
        // Neither SA nor grammar_forced_tokens may exceed `base_ceiling = 2`!
        HighCBurstLane {
            slot: 0,
            generation: 1,
            base_ceiling: 2,
            legal_phase2_ceiling: 10,
            is_interactive: false,
            dspark_conf: &conf,
            dspark_hazard_fallback: 0.95,
            sa_extra_len: 4,
            sa_match_len: 8,
            sa_agree_len: 4,
            sa_hazard_cons: 0.95,
            sa_hazard_div: 0.85,
            grammar_forced_tokens: 4,
        },
        HighCBurstLane {
            slot: 1,
            generation: 1,
            base_ceiling: 4,
            legal_phase2_ceiling: 8,
            is_interactive: false,
            dspark_conf: &conf,
            dspark_hazard_fallback: 0.90,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
    ];

    let mut scratch = HighCBurstScratch::default();
    // 1. packed_cap < lanes.len() MUST fail closed with an error.
    assert!(plan_high_c_hetero_waterfill(
        &lanes,
        3,
        1,
        HighCBurstConfig::default(),
        None,
        &mut scratch
    )
    .is_err());

    // 2. With ample packed_cap, lane 0 MUST stay <= base_ceiling (2) with 0 forced tokens!
    let mut plan = HighCBurstPlan::default();
    plan_high_c_hetero_waterfill_into(
        &lanes,
        3,
        12,
        HighCBurstConfig::default(),
        None,
        &mut scratch,
        &mut plan,
    )
    .unwrap();
    assert_eq!(plan.alloc_lens[0], 2);
    assert_eq!(plan.sa_lens[0], 0);
    assert_eq!(plan.forced_lens[0], 0);
    assert_eq!(
        plan.alloc_lens.iter().sum::<usize>(),
        plan.stats.total_allocated_tokens
    );
}

#[test]
fn uniform_baseline_includes_pruned_survival_floor_candidates_accurately() {
    // Two identical unmatched lanes with DSpark survival [0.30, 0.30] -> cal = [0.30, 0.09].
    // With `compact_survival_floor = 0.50`, all draft steps are pruned from `scratch.cands`,
    // yet uniform baseline at `packed_cap = 6` (2 extra/lane) MUST still include `2 * (0.30 + 0.09) = 0.78`
    // so `uniform_baseline_expected_tokens == 2.78` (not falsely deflated to 2.0)!
    let conf = [0.30f32, 0.30];
    let lanes = [
        HighCBurstLane {
            slot: 0,
            generation: 1,
            base_ceiling: 3,
            legal_phase2_ceiling: 3,
            is_interactive: false,
            dspark_conf: &conf,
            dspark_hazard_fallback: 0.30,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
        HighCBurstLane {
            slot: 1,
            generation: 1,
            base_ceiling: 3,
            legal_phase2_ceiling: 3,
            is_interactive: false,
            dspark_conf: &conf,
            dspark_hazard_fallback: 0.30,
            sa_extra_len: 0,
            sa_match_len: 0,
            sa_agree_len: 0,
            sa_hazard_cons: 0.0,
            sa_hazard_div: 0.0,
            grammar_forced_tokens: 0,
        },
    ];
    let cfg = HighCBurstConfig {
        compact_survival_floor: 0.50,
        ..HighCBurstConfig::default()
    };
    let mut scratch = HighCBurstScratch::default();
    let plan = plan_high_c_hetero_waterfill(&lanes, 2, 6, cfg, None, &mut scratch).unwrap();
    assert!(
        (plan.stats.uniform_baseline_expected_tokens - 2.78).abs() < 1e-4,
        "uniform baseline must include pruned candidates (~2.78), got {}",
        plan.stats.uniform_baseline_expected_tokens
    );
    assert!(
        plan.stats.uplift_bps_vs_uniform <= 0,
        "pruning must never artificially inflate uplift_bps_vs_uniform: got {}",
        plan.stats.uplift_bps_vs_uniform
    );
}
