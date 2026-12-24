use super::*;

struct TableOnlyBackend {
    fail_upload: Option<usize>,
    uploads: usize,
}

impl TableOnlyBackend {
    const fn new(fail_upload: Option<usize>) -> Self {
        Self {
            fail_upload,
            uploads: 0,
        }
    }
}

impl ShadowP2pBackend for TableOnlyBackend {
    fn copy_expert_peer_async(&mut self, _swap: &ShadowExpertSwap) -> Result<()> {
        Ok(())
    }

    fn sync_all_ranks(&mut self) -> Result<()> {
        Ok(())
    }

    fn upload_shadow_table(
        &mut self,
        _layer: usize,
        _rank: usize,
        _shadow_local_expert_id: &[i32],
    ) -> Result<()> {
        self.uploads += 1;
        if self.fail_upload == Some(self.uploads) {
            bail!("injected upload failure");
        }
        Ok(())
    }
}

fn occupied_single_layer_controller() -> (ShadowEplbConfig, ShadowEplbController) {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    let mut init = vec![vec![vec![None; 2]; 4]; 1];
    init[0][0] = vec![Some(13), Some(14)];
    let ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
    (cfg, ctrl)
}

fn plan_hot_swap(ctrl: &mut ShadowEplbController) -> ShadowRefreshPlan {
    let mut counts = vec![0u64; 384];
    counts[1] = 1_000;
    counts[13] = 1;
    counts[14] = 1;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    ctrl.plan_refresh().unwrap()
}

fn assert_cached_tables_match_builder(ctrl: &ShadowEplbController) {
    let cfg = ctrl.config();
    for (idx, bank) in ctrl.banks.iter().enumerate() {
        let rank = idx % cfg.world_size;
        let expected = build_shadow_expert_table(
            &bank.slots,
            rank,
            cfg.world_size,
            cfg.local_experts,
            cfg.expert_layout,
        )
        .unwrap();
        assert_eq!(
            bank.table, expected,
            "cached redirect table diverged for bank {idx}"
        );
    }
}

#[test]
fn allocation_free_table_validator_matches_builder_acceptance_rules() {
    let world_size = 4;
    let local_experts = 96;
    let layout = EpExpertLayout::Interleaved;
    let slots = vec![None, Some(5), Some(14), None];
    let table = build_shadow_expert_table(&slots, 0, world_size, local_experts, layout).unwrap();
    assert!(validate_shadow_expert_table_matches_slots(
        &table,
        &slots,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_ok());

    let mut missing = table.clone();
    missing[5] = -1;
    assert!(validate_shadow_expert_table_matches_slots(
        &missing,
        &slots,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let mut wrong_slot = table.clone();
    wrong_slot[5] = 99;
    assert!(validate_shadow_expert_table_matches_slots(
        &wrong_slot,
        &slots,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let mut stray = table.clone();
    stray[3] = 97;
    assert!(validate_shadow_expert_table_matches_slots(
        &stray,
        &slots,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let mut bad_negative = table.clone();
    bad_negative[0] = -2;
    assert!(validate_shadow_expert_table_matches_slots(
        &bad_negative,
        &slots,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    assert!(validate_shadow_expert_table_matches_slots(
        &table[..table.len() - 1],
        &slots,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let duplicate = vec![Some(5), Some(5), None, None];
    assert!(validate_shadow_expert_table_matches_slots(
        &table,
        &duplicate,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let native = vec![Some(4), None, None, None];
    assert!(validate_shadow_expert_table_matches_slots(
        &table,
        &native,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let out_of_range = vec![Some(9_999), None, None, None];
    assert!(validate_shadow_expert_table_matches_slots(
        &table,
        &out_of_range,
        0,
        world_size,
        local_experts,
        layout
    )
    .is_err());

    let contiguous_slots = vec![Some(98), None];
    let contiguous_table = build_shadow_expert_table(
        &contiguous_slots,
        0,
        world_size,
        local_experts,
        EpExpertLayout::Contiguous,
    )
    .unwrap();
    assert!(validate_shadow_expert_table_matches_slots(
        &contiguous_table,
        &contiguous_slots,
        0,
        world_size,
        local_experts,
        EpExpertLayout::Contiguous
    )
    .is_ok());
    assert!(validate_shadow_expert_table_matches_slots(
        &contiguous_table,
        &[Some(3), None],
        0,
        world_size,
        local_experts,
        EpExpertLayout::Contiguous
    )
    .is_err());
}

#[test]
fn cached_tables_track_plan_quiesce_pre_phase3_and_commit_exactly() {
    let (_cfg, mut ctrl) = occupied_single_layer_controller();
    assert_cached_tables_match_builder(&ctrl);
    let plan = plan_hot_swap(&mut ctrl);
    assert!(!plan.is_empty());
    for patch in &plan.table_patches {
        let expected = build_shadow_expert_table(
            &patch.slots,
            patch.rank,
            ctrl.config().world_size,
            ctrl.config().local_experts,
            ctrl.config().expert_layout,
        )
        .unwrap();
        assert_eq!(patch.shadow_local_expert_id, expected);
    }

    let quiesced = ctrl.quiesce_patches_for_plan(&plan).unwrap();
    assert!(
        !quiesced.is_empty(),
        "occupied slot must produce a quiesce patch"
    );
    for patch in &quiesced {
        let idx = patch.layer * ctrl.config().world_size + patch.rank;
        assert_eq!(patch.prev_table, ctrl.banks[idx].table);
        let expected_prev = build_shadow_expert_table(
            &patch.prev_slots,
            patch.rank,
            ctrl.config().world_size,
            ctrl.config().local_experts,
            ctrl.config().expert_layout,
        )
        .unwrap();
        let expected_quiesced = build_shadow_expert_table(
            &patch.quiesced_slots,
            patch.rank,
            ctrl.config().world_size,
            ctrl.config().local_experts,
            ctrl.config().expert_layout,
        )
        .unwrap();
        assert_eq!(patch.prev_table, expected_prev);
        assert_eq!(patch.quiesced_table.as_ref(), expected_quiesced.as_slice());
    }

    ctrl.apply_quiesced_patches(&quiesced).unwrap();
    assert_cached_tables_match_builder(&ctrl);
    let pre_phase3 = ctrl.pre_phase3_tables_for_plan(&plan, &quiesced).unwrap();
    for (layer, rank, table) in &pre_phase3 {
        let idx = layer * ctrl.config().world_size + rank;
        assert_eq!(table.as_ref(), ctrl.banks[idx].table.as_slice());
    }

    let receipt = ctrl.commit_refresh_plan(&plan).unwrap();
    assert_eq!(receipt.epoch, 1);
    assert_cached_tables_match_builder(&ctrl);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap()[0], Some(1));
}

#[test]
fn bad_second_quiesce_preserves_all_banks_and_shared_rollback_bytes() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    let mut init = vec![vec![vec![None; 2]; 4]; 1];
    for rank in [0, 3] {
        init[0][rank] = vec![Some(13), Some(14)];
    }
    let mut ctrl = ShadowEplbController::new(cfg, Some(&init)).unwrap();
    let mut counts = vec![0; 384];
    counts[1] = 1_000;
    for rank in [0, 2, 3] {
        ctrl.observe_routing_window(0, rank, &counts).unwrap();
    }
    let mut plan = ctrl.plan_refresh().unwrap();
    plan.table_patches.reverse();
    let mut patches = ctrl.quiesce_patches_for_plan(&plan).unwrap();
    let rollback = ctrl.pre_phase3_tables_for_plan(&plan, &patches).unwrap();
    assert_eq!(patches.len(), 2);
    assert_eq!(rollback.len(), 3);
    assert!(Arc::ptr_eq(&rollback[0].2, &patches[1].quiesced_table));
    assert!(Arc::ptr_eq(&rollback[2].2, &patches[0].quiesced_table));
    assert!(rollback[1].2.iter().all(|&v| v == -1));
    Arc::make_mut(&mut patches[1].quiesced_table)[13] = 96;
    assert!(ctrl.apply_quiesced_patches(&patches).is_err());
    for rank in [0, 3] {
        assert_eq!(ctrl.resident_slots(0, rank).unwrap(), &[Some(13), Some(14)]);
    }
    assert_cached_tables_match_builder(&ctrl);
    assert_eq!(rollback[0].2[13], -1);
    assert_eq!(rollback[0].2[14], 97);
}

#[test]
fn apply_refresh_plan_rolls_back_and_commits_cached_tables_exactly() {
    let (cfg, mut ctrl) = occupied_single_layer_controller();
    let plan = plan_hot_swap(&mut ctrl);
    assert!(!plan.is_empty());

    let mut failing = TableOnlyBackend::new(Some(2));
    let err = ctrl.apply_refresh_plan(&plan, &mut failing).unwrap_err();
    assert!(err.to_string().contains("injected upload failure"));
    assert_eq!(ctrl.refresh_epoch(), 0);
    // Phase-3 rollback restores the pre-Phase-3 quiesced table/slots (slot 0
    // was cleared in Phase 0b), never the overwritten pre-quiesce weights.
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[None, Some(14)]);
    assert_cached_tables_match_builder(&ctrl);

    let mut backend = TableOnlyBackend::new(None);
    let receipt = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
    assert_eq!(receipt.epoch, 1);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(14)]);
    assert_cached_tables_match_builder(&ctrl);
    assert_eq!(backend.uploads, 1);

    // Fresh controller: a clean apply pays one Phase-0b quiesce upload plus
    // one Phase-3 table upload and commits the exact cached table.
    let (_, mut fresh) = occupied_single_layer_controller();
    let fresh_plan = plan_hot_swap(&mut fresh);
    let mut clean = TableOnlyBackend::new(None);
    let fresh_receipt = fresh.apply_refresh_plan(&fresh_plan, &mut clean).unwrap();
    assert_eq!(fresh_receipt.epoch, 1);
    assert_eq!(clean.uploads, 2);
    assert_eq!(fresh.resident_slots(0, 0).unwrap(), &[Some(1), Some(14)]);
    assert_cached_tables_match_builder(&fresh);

    // Committed tables differ from the initial all-empty builder and match the
    // exact slot assignment on both success and rollback above.
    let expected = build_shadow_expert_table(
        fresh.resident_slots(0, 0).unwrap(),
        0,
        cfg.world_size,
        cfg.local_experts,
        cfg.expert_layout,
    )
    .unwrap();
    assert_eq!(fresh.banks[0].table, expected);
}
