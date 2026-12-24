use super::*;

fn small_cfg(shadow_slots: usize) -> ShadowEplbConfig {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(shadow_slots);
    cfg.num_layers = 1;
    cfg.world_size = 2;
    cfg.local_experts = 4;
    cfg.expert_layout = EpExpertLayout::Interleaved;
    cfg.ewma_alpha = 1.0;
    cfg.expert_bytes = 1024;
    cfg
}

#[test]
fn empty_shadow_slot_fills_despite_cooldown_and_min_remote_share() {
    let mut cfg = small_cfg(2);
    cfg.min_relative_gain = 0.20;
    cfg.min_remote_share = 0.75;
    cfg.cooldown_windows = 5;
    cfg.max_swaps_per_refresh = 1;
    let mut ctrl = ShadowEplbController::new(cfg, None).unwrap();
    let mut backend = MockShadowP2pBackend::new(ctrl.config());

    // Rank 0 owns even experts; remote experts 1, 3, 5 and 7 each draw 25% of
    // remote traffic, well below `min_remote_share = 0.75`. An empty slot must
    // still fill with the deterministic top candidate because it evicts nothing.
    let mut counts = vec![100u64; 8];
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let first = ctrl.plan_refresh().unwrap();
    assert_eq!(first.swaps.len(), 1);
    assert_eq!(first.swaps[0].dst_shadow_slot, 0);
    assert_eq!(first.swaps[0].global_expert_id, 1);
    assert_eq!(first.swaps[0].evicted_global_expert_id, None);
    ctrl.apply_refresh_plan(&first, &mut backend).unwrap();
    assert_eq!(backend.copies_attempted, 1);
    assert_eq!(backend.table_uploads, 1);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), None]);

    // Next window is inside the 5-window cooldown after the first fill and the
    // top remaining remote expert (3) is only 40% of remote traffic. The bank
    // still has an empty slot, so the cooldown must not block filling it.
    counts[1] = 100;
    counts[3] = 200;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let second = ctrl.plan_refresh().unwrap();
    assert_eq!(second.swaps.len(), 1);
    assert_eq!(second.swaps[0].dst_shadow_slot, 1);
    assert_eq!(second.swaps[0].global_expert_id, 3);
    assert_eq!(second.swaps[0].evicted_global_expert_id, None);
    ctrl.apply_refresh_plan(&second, &mut backend).unwrap();
    assert_eq!(backend.copies_attempted, 2);
    assert_eq!(backend.table_uploads, 2);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);

    // Once every slot is resident, cooldown still blocks replacement swaps.
    counts[5] = 10_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    assert!(ctrl.plan_refresh().unwrap().is_empty());
}

#[test]
fn higher_vacancy_beats_cold_resident_even_when_equal_gains_exceed_budget() {
    for (cooldown, share) in [(5, 0.0), (0, 0.75), (0, 0.0)] {
        let mut cfg = small_cfg(2);
        cfg.cooldown_windows = cooldown;
        cfg.min_remote_share = share;
        cfg.max_swaps_per_refresh = 1;
        let mut ctrl = ShadowEplbController::new(cfg, None).unwrap();
        let mut counts = [0u64; 8];
        counts[1] = 100;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let first = ctrl.plan_refresh().unwrap();
        let mut backend = MockShadowP2pBackend::new(ctrl.config());
        ctrl.apply_refresh_plan(&first, &mut backend).unwrap();
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), None]);

        // Alpha one makes resident 1 exactly cold. Both candidates gain
        // 100, but only filling slot 1 avoids an unnecessary eviction.
        counts[1] = 0;
        counts[3] = 100;
        counts[5] = 100;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let second = ctrl.plan_refresh().unwrap();
        assert_eq!(second.swaps.len(), 1);
        assert_eq!(second.swaps[0].evicted_global_expert_id, None);
        ctrl.apply_refresh_plan(&second, &mut backend).unwrap();
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);
    }
}

#[test]
fn full_shadow_bank_keeps_cooldown_and_min_remote_share_hysteresis() {
    let mut cfg = small_cfg(1);
    cfg.min_relative_gain = 0.10;
    cfg.min_remote_share = 0.50;
    cfg.cooldown_windows = 2;
    cfg.max_swaps_per_refresh = 4;
    let mut ctrl = ShadowEplbController::new(cfg, None).unwrap();
    let mut backend = MockShadowP2pBackend::new(ctrl.config());

    // Window 1: expert 1 is the dominant remote expert and fills the slot.
    let mut counts = vec![10u64; 8];
    counts[1] = 1_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let first = ctrl.plan_refresh().unwrap();
    assert_eq!(first.swaps.len(), 1);
    assert_eq!(first.swaps[0].global_expert_id, 1);
    assert_eq!(first.swaps[0].evicted_global_expert_id, None);
    ctrl.apply_refresh_plan(&first, &mut backend).unwrap();
    assert_eq!(backend.copies_attempted, 1);
    assert_eq!(backend.table_uploads, 1);

    // Window 2: a hotter expert appears, but the full bank is still in cooldown.
    counts[1] = 10;
    counts[3] = 1_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    assert!(ctrl.plan_refresh().unwrap().is_empty());

    // Window 3: cooldown has cleared, but every candidate is below the 50%
    // noise floor fraction of remote traffic; full-bank hysteresis still holds.
    counts[1] = 100;
    counts[3] = 200;
    counts[5] = 1_000;
    counts[7] = 1_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    assert!(ctrl.plan_refresh().unwrap().is_empty());

    // Window 4: a dominant candidate clears both cooldown and the noise floor,
    // so the resident shadow is replaced exactly once.
    counts[1] = 100;
    counts[3] = 5_000;
    counts[5] = 10;
    counts[7] = 10;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let fourth = ctrl.plan_refresh().unwrap();
    assert_eq!(fourth.swaps.len(), 1);
    assert_eq!(fourth.swaps[0].global_expert_id, 3);
    assert_eq!(fourth.swaps[0].evicted_global_expert_id, Some(1));
    ctrl.apply_refresh_plan(&fourth, &mut backend).unwrap();
    assert_eq!(backend.copies_attempted, 2);
    // Initial fill, quiesce the occupied destination, then publish.
    assert_eq!(backend.table_uploads, 3);
    backend.assert_tables_match_resident_weights();
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(3)]);
}

#[test]
fn sparse_vacancy_charges_only_the_selected_active_layer() {
    let par = super::super::elastic_tests::elastic_csf_contract();
    let mut cfg = ShadowEplbConfig::from_parallelism(&par, 3, 96)
        .unwrap()
        .unwrap();
    cfg.set_layer_expert_bytes(Box::new([1_000, 2_000, 3_000]))
        .unwrap();
    cfg.pcie_p2p_bandwidth_bps = 1_000_000_000;
    cfg.max_swaps_per_refresh = 1;
    cfg.ewma_alpha = 1.0;
    cfg.cooldown_windows = 0;
    cfg.min_remote_share = 0.0;
    let mut ctrl = ShadowEplbController::new(cfg, None).unwrap();
    let mut backend = MockShadowP2pBackend::new(ctrl.config());
    // Dense index 1 is model layer 2, not the zero-slot model layer 1.
    let mut counts = [0u64; 384];
    counts[1] = 100;
    ctrl.observe_routing_window(1, 0, &counts).unwrap();
    let first = ctrl.plan_refresh().unwrap();
    ctrl.apply_refresh_plan(&first, &mut backend).unwrap();
    counts[1] = 0;
    counts[3] = 100;
    counts[5] = 100;
    ctrl.observe_routing_window(1, 0, &counts).unwrap();
    counts[3] = 99;
    counts[5] = 0;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let plan = ctrl.plan_refresh().unwrap();
    assert_eq!(plan.swaps.len(), 1);
    let swap = &plan.swaps[0];
    assert_eq!(
        (swap.layer, swap.dst_shadow_slot, swap.global_expert_id),
        (1, 1, 3)
    );
    assert_eq!(swap.evicted_global_expert_id, None);
    let receipt = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
    assert_eq!(receipt.total_transfer_bytes, 2_000);
    assert_eq!(receipt.total_estimated_transfer_us, 2);
    assert_eq!(
        ctrl.health_snapshot(4, 1_000, None).total_swap_p2p_bytes,
        4_000
    );
    assert_eq!(backend.table_uploads, 2);
    backend.assert_tables_match_resident_weights();
}
