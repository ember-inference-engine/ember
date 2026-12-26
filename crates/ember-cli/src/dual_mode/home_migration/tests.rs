use super::*;

fn small_config(num_layers: usize, world_size: usize, local_experts: usize) -> HomeMigrationConfig {
    HomeMigrationConfig {
        num_layers,
        world_size,
        local_experts,
        layout: EpExpertLayout::Contiguous,
        ewma_alpha: 0.5,
        min_net_tokens_saved: 50.0,
        min_relative_gain_bps: 500,
        cooldown_epochs: 3,
        max_pairs_per_refresh: 4,
        bytes_per_expert: DSV41_EXPERT_MXFP4_BYTES,
        p2p_bandwidth_bps: DEFAULT_PCIE_P2P_BANDWIDTH_BPS,
    }
}

#[test]
fn home_mapping_preserves_exact_bijection_across_swaps_and_layouts() {
    for layout in [EpExpertLayout::Contiguous, EpExpertLayout::Interleaved] {
        let mut map = HomeExpertMapping::from_layout(4, 4, 8, layout).expect("init mapping");
        map.validate_bijection().expect("initial bijection valid");

        let e0 = map.expert_at(1, 0, 2).unwrap();
        let e1 = map.expert_at(1, 3, 5).unwrap();
        let swap = HomeExpertSwap {
            layer: 1,
            rank_a: 0,
            slot_a: 2,
            expert_a: e0,
            rank_b: 3,
            slot_b: 5,
            expert_b: e1,
            net_tokens_saved: 500.0,
            relative_gain_bps: 8000,
            p2p_bytes: DSV41_EXPERT_MXFP4_BYTES * 2,
        };
        map.apply_swap(&swap).expect("apply swap");
        map.validate_bijection().expect("post-swap bijection valid");
        assert_eq!(map.owner_and_slot(1, e0), Some((3, 5)));
        assert_eq!(map.owner_and_slot(1, e1), Some((0, 2)));
        assert_eq!(map.expert_at(1, 0, 2), Some(e1));
        assert_eq!(map.expert_at(1, 3, 5), Some(e0));

        let owners = map.build_home_owner_table_i32(1).unwrap();
        let slots = map.build_home_slot_table_i32(1).unwrap();
        assert_eq!(owners[e0], 3);
        assert_eq!(slots[e0], 5);
        assert_eq!(owners[e1], 0);
        assert_eq!(slots[e1], 2);

        // Stale swap re-application must fail closed.
        assert!(map.apply_swap(&swap).is_err());
    }
}

#[test]
fn planner_discovers_exact_cross_rank_swap_respects_shadow_slots_and_cooldowns() {
    let mut planner = HomeMigrationPlanner::new(small_config(2, 4, 4)).expect("planner");
    let te = planner.mapping().total_experts(); // 16 experts: R0=[0..4), R1=[4..8), R2=[8..12), R3=[12..16)

    // Layer 0: Rank 0 heavily hits Expert 5 (owned by R1: 1000 vs R1's 50),
    // and Rank 1 heavily hits Expert 1 (owned by R0: 900 vs R0's 40).
    let mut h_r0 = vec![10u64; te];
    let mut h_r1 = vec![10u64; te];
    let h_flat = vec![10u64; te];
    h_r0[1] = 40;
    h_r0[5] = 1_000;
    h_r1[5] = 50;
    h_r1[1] = 900;

    planner.observe_rank_layer_window(0, 0, &h_r0).unwrap();
    planner.observe_rank_layer_window(0, 1, &h_r1).unwrap();
    planner.observe_rank_layer_window(0, 2, &h_flat).unwrap();
    planner.observe_rank_layer_window(0, 3, &h_flat).unwrap();
    for r in 0..4 {
        planner.observe_rank_layer_window(1, r, &h_flat).unwrap();
    }
    planner.finish_observation_epoch();

    // Without shadow slots, swapping (E1 on R0, E5 on R1) saves:
    // (900 - 40) + (1000 - 50) = 1,810 remote tokens!
    let plan = planner.plan_swaps(None);
    assert_eq!(plan.swaps.len(), 1);
    let sw = plan.swaps[0];
    assert_eq!(sw.layer, 0);
    assert_eq!((sw.rank_a, sw.expert_a), (0, 1));
    assert_eq!((sw.rank_b, sw.expert_b), (1, 5));
    assert!((sw.net_tokens_saved - 1_810.0).abs() < 1e-6);
    assert_eq!(plan.total_p2p_bytes, DSV41_EXPERT_MXFP4_BYTES * 2);
    assert!(plan.estimated_p2p_us > 0);

    // Shadow-awareness: if R0 ALREADY shadows E5 and R1 ALREADY shadows E1,
    // both are already locally deflected -> net swap gain must be 0 (no wasted P2P!).
    let shadows = vec![
        vec![vec![5u16], vec![1u16], vec![], vec![]],
        vec![vec![], vec![], vec![], vec![]],
    ];
    let shadow_plan = planner.plan_swaps(Some(&shadows));
    assert!(
        shadow_plan.swaps.is_empty(),
        "experts already locally shadowed on destination ranks must not trigger redundant home swaps"
    );

    // Commit the unshadowed swap and verify bijection + anti-thrash cooldown.
    planner.commit_plan(&plan).expect("commit plan");
    planner.mapping().validate_bijection().unwrap();
    assert_eq!(planner.mapping().owner_and_slot(0, 1), Some((1, 1)));
    assert_eq!(planner.mapping().owner_and_slot(0, 5), Some((0, 1)));

    // Immediate reverse traffic spike during cooldown must be blocked!
    let mut rev_r0 = vec![10u64; te];
    let mut rev_r1 = vec![10u64; te];
    rev_r0[1] = 5_000;
    rev_r1[5] = 5_000;
    planner.observe_rank_layer_window(0, 0, &rev_r0).unwrap();
    planner.observe_rank_layer_window(0, 1, &rev_r1).unwrap();
    planner.finish_observation_epoch();
    assert!(
        planner.plan_swaps(None).swaps.is_empty(),
        "cooldown must prevent ping-ponging moved experts"
    );

    // Advance past cooldown_epochs (=3) -> reverse swap becomes eligible again.
    for _ in 0..3 {
        planner.observe_rank_layer_window(0, 0, &rev_r0).unwrap();
        planner.observe_rank_layer_window(0, 1, &rev_r1).unwrap();
        planner.finish_observation_epoch();
    }
    let after_cd = planner.plan_swaps(None);
    assert_eq!(after_cd.swaps.len(), 1);
    assert_eq!(after_cd.swaps[0].expert_a, 5);
    assert_eq!(after_cd.swaps[0].expert_b, 1);
}

#[test]
fn planner_enforces_global_budget_and_disjoint_experts_and_computes_oracle() {
    let mut cfg = small_config(3, 4, 4);
    cfg.max_pairs_per_refresh = 2;
    let mut planner = HomeMigrationPlanner::new(cfg).expect("planner");
    let te = planner.mapping().total_experts();

    // Seed strong cross-rank skew on all 3 layers (layer 2 > layer 1 > layer 0).
    for layer in 0..3 {
        let boost = ((layer + 1) as u64) * 1_000;
        let mut h0 = vec![0u64; te];
        let mut h1 = vec![0u64; te];
        h0[4] = boost; // R0 wants R1's expert 4
        h1[0] = boost; // R1 wants R0's expert 0
        planner.observe_rank_layer_window(layer, 0, &h0).unwrap();
        planner.observe_rank_layer_window(layer, 1, &h1).unwrap();
        planner
            .observe_rank_layer_window(layer, 2, &vec![0u64; te])
            .unwrap();
        planner
            .observe_rank_layer_window(layer, 3, &vec![0u64; te])
            .unwrap();
    }
    planner.finish_observation_epoch();

    // Oracle should see 100% (10,000 bps) of remote traffic eliminable by zero-VRAM swaps!
    let summary = planner.summary();
    assert_eq!(summary.oracle_swap_deflection_bps, 10_000);

    // Budget cap `max_pairs_per_refresh = 2` picks strictly top-2 layers (2 then 1).
    let plan = planner.plan_swaps(None);
    assert_eq!(plan.swaps.len(), 2);
    assert_eq!(plan.swaps[0].layer, 2);
    assert_eq!(plan.swaps[1].layer, 1);
}

#[test]
fn expert_affinity_router_steers_cold_requests_while_preserving_prefix_and_kv_guards() {
    let mapping = HomeExpertMapping::from_layout(2, 4, 4, EpExpertLayout::Contiguous).unwrap();
    // Rank 0 owns [0..4), Rank 1 owns [4..8), Rank 2 owns [8..12), Rank 3 owns [12..16).
    // Domain profile concentrates on experts 8, 9, 10 (all homed on Rank 2!) plus
    // expert 0 (homed on Rank 0, shadowed on Rank 2).
    let mut l0 = vec![0u64; 16];
    l0[8] = 400;
    l0[9] = 300;
    l0[10] = 200;
    l0[0] = 100;
    let profile = DomainExpertProfile::from_histograms(&[l0.clone(), l0], 8);
    let shadows = vec![
        vec![vec![], vec![], vec![0u16], vec![]],
        vec![vec![], vec![], vec![0u16], vec![]],
    ];
    let router = ExpertAffinityRouter::default();

    let scores = router.score_ranks(&profile, &mapping, Some(&shadows));
    assert_eq!(
        scores[2].local_hit_bps, 10_000,
        "Rank 2 covers 100% via home+shadow"
    );
    assert_eq!(
        scores[0].local_hit_bps, 1_000,
        "Rank 0 covers only expert 0 (10%)"
    );
    assert_eq!(scores[1].local_hit_bps, 0);
    assert_eq!(scores[3].local_hit_bps, 0);

    // 1. Cold arrival: steers to Rank 2 even if Rank 0 has slightly fewer lanes (within skew cap).
    let cold = router
        .select_rank(
            &profile,
            &mapping,
            Some(&shadows),
            &[0, 0, 0, 0],
            &[1, 1, 3, 2],
            &[false, false, false, false],
        )
        .expect("cold decision");
    assert_eq!(cold.chosen_rank, 2);
    assert!(!cold.preserved_prefix_hit);
    assert_eq!(cold.chosen_local_hit_bps, 10_000);
    assert!(cold.affinity_gain_bps > 5_000);

    // 2. Warm prefix hit on Rank 1 strictly overrides expert affinity!
    let warm = router
        .select_rank(
            &profile,
            &mapping,
            Some(&shadows),
            &[0, 2_048, 0, 0],
            &[1, 4, 1, 1],
            &[false, false, false, false],
        )
        .expect("warm decision");
    assert_eq!(warm.chosen_rank, 1);
    assert!(warm.preserved_prefix_hit);

    // 3. KV-tight Rank 2 is avoided on cold arrival -> falls back to next best Rank 0!
    let tight = router
        .select_rank(
            &profile,
            &mapping,
            Some(&shadows),
            &[0, 0, 0, 0],
            &[2, 1, 1, 1],
            &[false, false, true, false],
        )
        .expect("kv-tight fallback");
    assert_eq!(tight.chosen_rank, 0);
    assert!(!tight.preserved_prefix_hit);

    // 4. Overloaded Rank 2 (skew > max_active_skew=4) falls back to Rank 0 within skew window!
    let overloaded = router
        .select_rank(
            &profile,
            &mapping,
            Some(&shadows),
            &[0, 0, 0, 0],
            &[2, 1, 10, 1],
            &[false, false, false, false],
        )
        .expect("skew guard fallback");
    assert_eq!(overloaded.chosen_rank, 0);

    // 5. Warm session on a kv_tight rank is NEVER cold-spilled to another rank!
    let warm_tight = router
        .select_rank(
            &profile,
            &mapping,
            Some(&shadows),
            &[0, 50_000, 0, 0],
            &[1, 4, 1, 1],
            &[false, true, false, false],
        )
        .expect("warm kv_tight preservation");
    assert_eq!(warm_tight.chosen_rank, 1);
    assert!(warm_tight.preserved_prefix_hit);

    // 6. Non-finite NaN / Inf weights in DomainExpertProfile never poison score_ranks.
    let poisoned = DomainExpertProfile {
        per_layer: vec![vec![(8, f64::NAN), (9, f64::INFINITY), (0, 100.0)]],
    };
    let safe_scores = router.score_ranks(&poisoned, &mapping, None);
    assert_eq!(safe_scores[0].local_hit_bps, 10_000);
    assert_eq!(safe_scores[2].local_hit_bps, 0);
}

#[test]
fn unobserved_idle_ranks_decay_ewma_on_partial_epochs() {
    let mut cfg = small_config(1, 4, 4);
    cfg.ewma_alpha = 0.5;
    cfg.min_net_tokens_saved = 50.0;
    let mut planner = HomeMigrationPlanner::new(cfg).expect("planner");
    let te = planner.mapping().total_experts();

    // Epoch 0: strong cross-rank spike between R0 and R1.
    let mut h0 = vec![0u64; te];
    let mut h1 = vec![0u64; te];
    h0[4] = 400;
    h1[0] = 400;
    planner.observe_rank_layer_window(0, 0, &h0).unwrap();
    planner.observe_rank_layer_window(0, 1, &h1).unwrap();
    planner.finish_observation_epoch();
    assert_eq!(planner.plan_swaps(None).swaps.len(), 1);

    // Run 6 quiet epochs observing only R2 (R0 and R1 unobserved -> decay by 0.5^6 = 1/64 -> ~12.5 < 50).
    let quiet = vec![0u64; te];
    for _ in 0..6 {
        planner.observe_rank_layer_window(0, 2, &quiet).unwrap();
        planner.finish_observation_epoch();
    }
    assert!(
        planner.plan_swaps(None).swaps.is_empty(),
        "idle unobserved ranks must decay and stop triggering phantom swaps"
    );
}

#[test]
fn cross_pair_conflict_repairs_runner_up_instead_of_orphaning_profitable_swap() {
    let mut cfg = small_config(1, 4, 4);
    cfg.max_pairs_per_refresh = 4;
    let mut planner = HomeMigrationPlanner::new(cfg).expect("planner");
    let te = planner.mapping().total_experts(); // R0=[0..4), R1=[4..8), R2=[8..12), R3=[12..16)

    // R0's expert 0 is wanted by BOTH R2 (+1100) and R1 (+1000).
    // R0's runner-up expert 1 is ALSO wanted by R1 (+600).
    // R0 wants R2's expert 8 (+1100) AND R1's expert 4 (+1000).
    let mut h0 = vec![0u64; te];
    let mut h1 = vec![0u64; te];
    let mut h2 = vec![0u64; te];
    h0[8] = 1_100;
    h0[4] = 1_000;
    h2[0] = 1_100;
    h1[0] = 1_000;
    h1[1] = 600;
    planner.observe_rank_layer_window(0, 0, &h0).unwrap();
    planner.observe_rank_layer_window(0, 1, &h1).unwrap();
    planner.observe_rank_layer_window(0, 2, &h2).unwrap();
    planner.finish_observation_epoch();

    let plan = planner.plan_swaps(None);
    // Swap 1: (E0 on R0 <-> E8 on R2) saves 2,200.
    // Swap 2: instead of orphaning E4 on R1, cursor_a advances to runner-up E1 -> (E1 on R0 <-> E4 on R1) saves 1,600!
    assert_eq!(plan.swaps.len(), 2);
    assert_eq!((plan.swaps[0].expert_a, plan.swaps[0].expert_b), (0, 8));
    assert_eq!((plan.swaps[1].expert_a, plan.swaps[1].expert_b), (1, 4));
}

#[test]
fn commit_plan_is_atomic_on_error_and_reports_colliding_shadow_evictions() {
    let mut planner = HomeMigrationPlanner::new(small_config(1, 4, 4)).expect("planner");
    let before = planner.mapping().clone();

    let valid_swap = HomeExpertSwap {
        layer: 0,
        rank_a: 0,
        slot_a: 0,
        expert_a: 0,
        rank_b: 1,
        slot_b: 0,
        expert_b: 4,
        net_tokens_saved: 500.0,
        relative_gain_bps: 5_000,
        p2p_bytes: DSV41_EXPERT_MXFP4_BYTES * 2,
    };
    let bad_second_swap = HomeExpertSwap {
        layer: 0,
        rank_a: 0,
        slot_a: 0,
        expert_a: 0, // duplicate expert 0 in same batch -> must fail atomically!
        rank_b: 2,
        slot_b: 0,
        expert_b: 8,
        net_tokens_saved: 300.0,
        relative_gain_bps: 5_000,
        p2p_bytes: DSV41_EXPERT_MXFP4_BYTES * 2,
    };
    let bad_plan = HomeSwapPlan {
        epoch: 1,
        swaps: vec![valid_swap, bad_second_swap],
        total_estimated_tokens_saved: 800.0,
        total_p2p_bytes: DSV41_EXPERT_MXFP4_BYTES * 4,
        estimated_p2p_us: 100,
    };
    assert!(planner.commit_plan(&bad_plan).is_err());
    // Mapping & counters must be 100% unchanged after atomic failure!
    assert_eq!(planner.mapping(), &before);
    assert_eq!(planner.summary().swaps_applied_total, 0);

    // Shadow collision helper identifies duplicate home+shadow replicas on destination ranks.
    let ok_plan = HomeSwapPlan {
        epoch: 1,
        swaps: vec![valid_swap],
        total_estimated_tokens_saved: 500.0,
        total_p2p_bytes: DSV41_EXPERT_MXFP4_BYTES * 2,
        estimated_p2p_us: 50,
    };
    let shadows = vec![vec![vec![4u16], vec![0u16], vec![], vec![]]];
    let evictions = planner.colliding_shadow_evictions(&ok_plan, &shadows);
    assert_eq!(evictions, vec![(0, 1, 0), (0, 0, 4)]);
}
