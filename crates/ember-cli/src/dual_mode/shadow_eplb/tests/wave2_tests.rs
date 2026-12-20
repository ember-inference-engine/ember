use super::*;

#[test]
fn phase3_upload_failure_after_write_rolls_back_failing_table() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(1);
    cfg.num_layers = 1;
    cfg.max_swaps_per_refresh = 2;
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);

    let mut c0 = vec![1u64; 384];
    c0[1] = 1_000;
    let mut c1 = vec![1u64; 384];
    c1[2] = 1_000;
    ctrl.observe_routing_window(0, 0, &c0).unwrap();
    ctrl.observe_routing_window(0, 1, &c1).unwrap();

    let plan = ctrl.plan_refresh().unwrap();
    assert_eq!(plan.table_patches.len(), 2);
    // The second Phase-3 upload writes its device table, then fails its fence.
    backend.fail_after_write_upload_index = Some(1);
    let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
    assert!(err
        .to_string()
        .contains("injected shadow table post-write upload failure"));
    assert_eq!(ctrl.refresh_epoch(), 0);
    assert!(
        backend.tables[0][0].iter().all(|&v| v == -1),
        "rank 0 table must roll back after later rank post-write failure"
    );
    assert!(
        backend.tables[0][1].iter().all(|&v| v == -1),
        "failing rank 1 table must also roll back after post-write failure"
    );
    backend.assert_tables_match_resident_weights();
}

#[test]
fn phase0_quiesce_upload_failure_after_write_restores_failing_bank_table() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.world_size = 2;
    cfg.local_experts = 4;
    cfg.ewma_alpha = 1.0;
    cfg.min_relative_gain = 1.05;
    cfg.min_remote_share = 0.01;
    cfg.cooldown_windows = 0;
    cfg.max_swaps_per_refresh = 4;
    let init = vec![vec![vec![Some(1), Some(3)], vec![Some(0), Some(2)]]];
    let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);
    for (rank, slots) in init[0].iter().enumerate() {
        backend.tables[0][rank] =
            build_shadow_expert_table(slots, rank, 2, 4, EpExpertLayout::Interleaved).unwrap();
    }
    let mut c0 = vec![0u64; 8];
    c0[5] = 1_000;
    c0[1] = 10;
    c0[3] = 10;
    let mut c1 = vec![0u64; 8];
    c1[4] = 1_000;
    c1[0] = 10;
    c1[2] = 10;
    ctrl.observe_routing_window(0, 0, &c0).unwrap();
    ctrl.observe_routing_window(0, 1, &c1).unwrap();
    let plan = ctrl.plan_refresh().unwrap();
    assert_eq!(plan.swaps.len(), 2);
    let expected_r0 = backend.tables[0][0].clone();
    let expected_r1 = backend.tables[0][1].clone();

    // First Phase-0b quiesce upload writes rank 0's cleared table, then fails.
    backend.fail_after_write_upload_index = Some(0);
    let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
    assert!(err
        .to_string()
        .contains("injected shadow table post-write upload failure"));
    assert_eq!(ctrl.refresh_epoch(), 0);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);
    assert_eq!(ctrl.resident_slots(0, 1).unwrap(), &[Some(0), Some(2)]);
    assert_eq!(
        backend.tables[0][0], expected_r0,
        "failing rank 0 device table must be restored to its pre-quiesce table"
    );
    assert_eq!(backend.tables[0][1], expected_r1);
}
