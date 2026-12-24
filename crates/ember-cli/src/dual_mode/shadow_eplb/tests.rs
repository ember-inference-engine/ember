use super::*;

/// In-memory mock P2P backend storing synthetic per-expert payloads across
/// `[layer][rank][local_slot]` and `int32[total_experts]` shadow tables,
/// enforcing strict phase ordering (no table upload before sync).
struct MockShadowP2pBackend {
    world_size: usize,
    local_experts: usize,
    layout: EpExpertLayout,
    /// `weights[layer][rank][local_slot]` holds the unique global expert ID
    /// tag copied into that weight slot (representing its 18.8 MB payload).
    weights: Vec<Vec<Vec<i32>>>,
    /// Staged copies awaiting `sync_all_ranks`.
    pending_copies: Vec<ShadowExpertSwap>,
    /// Active device `shadow_local_expert_id[layer][rank]`.
    tables: Vec<Vec<Vec<i32>>>,
    fail_on_copy_index: Option<usize>,
    fail_on_upload_index: Option<usize>,
    fail_after_write_upload_index: Option<usize>,
    immediate_copy_write: bool,
    copies_attempted: usize,
    sync_calls: usize,
    table_uploads: usize,
}

impl MockShadowP2pBackend {
    fn new(cfg: &ShadowEplbConfig) -> Self {
        let total_experts = cfg.total_experts().unwrap();
        let mut weights = Vec::with_capacity(cfg.num_layers);
        let mut tables = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let total_local = cfg.local_experts + cfg.slots_for_layer(layer);
            let mut layer_w = Vec::with_capacity(cfg.world_size);
            let mut layer_t = Vec::with_capacity(cfg.world_size);
            for rank in 0..cfg.world_size {
                let mut rank_w = vec![-1i32; total_local];
                for (slot, entry) in rank_w.iter_mut().enumerate().take(cfg.local_experts) {
                    let ge = match cfg.expert_layout {
                        EpExpertLayout::Interleaved => slot * cfg.world_size + rank,
                        EpExpertLayout::Contiguous => rank * cfg.local_experts + slot,
                    };
                    *entry = ge as i32;
                }
                layer_w.push(rank_w);
                layer_t.push(vec![-1i32; total_experts]);
            }
            weights.push(layer_w);
            tables.push(layer_t);
        }
        Self {
            world_size: cfg.world_size,
            local_experts: cfg.local_experts,
            layout: cfg.expert_layout,
            weights,
            pending_copies: Vec::new(),
            tables,
            fail_on_copy_index: None,
            fail_on_upload_index: None,
            fail_after_write_upload_index: None,
            immediate_copy_write: false,
            copies_attempted: 0,
            sync_calls: 0,
            table_uploads: 0,
        }
    }

    /// Assert every active redirect entry in every `(layer, rank)` table
    /// points to a local weight slot carrying that exact expert's payload.
    fn assert_tables_match_resident_weights(&self) {
        for (layer, layer_tables) in self.tables.iter().enumerate() {
            for (rank, table) in layer_tables.iter().enumerate() {
                for (ge, &mapped) in table.iter().enumerate() {
                    if mapped == -1 {
                        continue;
                    }
                    let slot = mapped as usize;
                    assert!(
                        slot >= self.local_experts,
                        "mapped slot {slot} must be in shadow region"
                    );
                    let (owner, _) = native_expert_owner_and_slot(
                        ge as u32,
                        self.world_size,
                        self.local_experts,
                        self.layout,
                    )
                    .unwrap();
                    assert_ne!(owner, rank, "shadow table must not map native expert {ge}");
                    assert_eq!(
                        self.weights[layer][rank][slot], ge as i32,
                        "layer={layer} rank={rank} slot={slot} weight tag mismatch for expert {ge}"
                    );
                }
            }
        }
    }
}

impl ShadowP2pBackend for MockShadowP2pBackend {
    fn copy_expert_peer_async(&mut self, swap: &ShadowExpertSwap) -> Result<()> {
        let idx = self.copies_attempted;
        self.copies_attempted += 1;
        if self.fail_on_copy_index == Some(idx) {
            bail!("injected PCIe P2P copy failure at swap #{idx}");
        }
        let src_payload = self.weights[swap.layer][swap.src_rank][swap.src_native_slot];
        ensure!(
            src_payload == swap.global_expert_id as i32,
            "source slot payload mismatch: expected {}, got {src_payload}",
            swap.global_expert_id
        );
        if self.immediate_copy_write {
            // Simulate real GPU async DMA mutating destination HBM before
            // a subsequent copy fails (`rev 9336` NOTE 1).
            self.weights[swap.layer][swap.dst_rank][swap.dst_local_moe_slot] = src_payload;
        }
        self.pending_copies.push(swap.clone());
        Ok(())
    }

    fn sync_all_ranks(&mut self) -> Result<()> {
        self.sync_calls += 1;
        for swap in self.pending_copies.drain(..) {
            let payload = self.weights[swap.layer][swap.src_rank][swap.src_native_slot];
            self.weights[swap.layer][swap.dst_rank][swap.dst_local_moe_slot] = payload;
        }
        Ok(())
    }

    fn upload_shadow_table(
        &mut self,
        layer: usize,
        rank: usize,
        shadow_local_expert_id: &[i32],
    ) -> Result<()> {
        ensure!(
            self.pending_copies.is_empty(),
            "upload_shadow_table called before sync_all_ranks drained pending P2P copies"
        );
        let idx = self.table_uploads;
        self.table_uploads += 1;
        if self.fail_on_upload_index == Some(idx) {
            bail!("injected shadow table upload failure at upload #{idx}");
        }
        self.tables[layer][rank].copy_from_slice(shadow_local_expert_id);
        if self.fail_after_write_upload_index == Some(idx) {
            bail!("injected shadow table post-write upload failure at upload #{idx}");
        }
        Ok(())
    }
}

#[test]
fn ownership_and_shadow_table_match_b12x_interleaved_and_contiguous_layouts() {
    // Interleaved: owner = ge % W, native_slot = ge / W
    assert_eq!(
        native_expert_owner_and_slot(0, 4, 96, EpExpertLayout::Interleaved).unwrap(),
        (0, 0)
    );
    assert_eq!(
        native_expert_owner_and_slot(7, 4, 96, EpExpertLayout::Interleaved).unwrap(),
        (3, 1)
    );
    // Contiguous: owner = ge / L, native_slot = ge % L
    assert_eq!(
        native_expert_owner_and_slot(96, 4, 96, EpExpertLayout::Contiguous).unwrap(),
        (1, 0)
    );
    assert_eq!(
        native_expert_owner_and_slot(383, 4, 96, EpExpertLayout::Contiguous).unwrap(),
        (3, 95)
    );

    let table = build_shadow_expert_table(
        &[Some(1), Some(6), None, Some(11)],
        0,
        4,
        96,
        EpExpertLayout::Interleaved,
    )
    .unwrap();
    assert_eq!(table.len(), 384);
    assert_eq!(table[1], 96);
    assert_eq!(table[6], 97);
    assert_eq!(table[11], 99);
    assert_eq!(table[0], -1);

    // Rejects native expert in shadow bank.
    let err =
        build_shadow_expert_table(&[Some(4)], 0, 4, 96, EpExpertLayout::Interleaved).unwrap_err();
    assert!(err.to_string().contains("native expert 4"), "{err}");
}

#[test]
fn p2p_copy_failure_leaves_redirect_tables_and_controller_unchanged() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.max_swaps_per_refresh = 2;
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);
    backend.fail_on_copy_index = Some(1);

    let mut counts = vec![1u64; 384];
    counts[1] = 1_000;
    counts[2] = 900;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();

    let plan = ctrl.plan_refresh().unwrap();
    assert_eq!(plan.swaps.len(), 2);
    let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
    assert!(err.to_string().contains("injected PCIe P2P copy failure"));
    // Copy #0 was enqueued before copy #1 failed, so apply_refresh_plan
    // drains the async DMA stream before returning, without publishing any table.
    assert_eq!(backend.sync_calls, 1);
    assert_eq!(backend.table_uploads, 0);
    assert_eq!(ctrl.refresh_epoch(), 0);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[None, None]);
    assert!(backend.tables[0][0].iter().all(|&v| v == -1));
    backend.assert_tables_match_resident_weights();

    // Retry after clearing fault commits cleanly.
    backend.fail_on_copy_index = None;
    let receipt = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
    assert_eq!(receipt.swaps_applied, 2);
    assert_eq!(receipt.tables_uploaded, 1);
    assert_eq!(ctrl.refresh_epoch(), 1);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(2)]);
    backend.assert_tables_match_resident_weights();
}

#[test]
fn hysteresis_and_cooldown_prevent_swap_thrashing_under_noise() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(1);
    cfg.num_layers = 1;
    cfg.ewma_alpha = 1.0;
    cfg.min_relative_gain = 0.20;
    cfg.cooldown_windows = 2;
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);

    // Window 1: expert 1 wins shadow slot 0 on rank 0.
    let mut counts = vec![1u64; 384];
    counts[1] = 1_000;
    counts[2] = 950;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let plan1 = ctrl.plan_refresh().unwrap();
    assert_eq!(plan1.swaps.len(), 1);
    assert_eq!(plan1.swaps[0].global_expert_id, 1);
    ctrl.apply_refresh_plan(&plan1, &mut backend).unwrap();

    // Window 2: expert 2 jumps to 1_500 (+50%), still blocked by cooldown (1 < 2).
    counts[1] = 1_000;
    counts[2] = 1_500;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    assert!(ctrl.plan_refresh().unwrap().is_empty());

    // Window 3: cooldown cleared, but expert 2 only +10% above expert 1 -> blocked by 20% hysteresis.
    counts[1] = 1_000;
    counts[2] = 1_100;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    assert!(ctrl.plan_refresh().unwrap().is_empty());

    // Window 4: expert 2 surges to +30% -> clean swap from expert 1 to expert 2.
    counts[1] = 1_000;
    counts[2] = 1_300;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let plan4 = ctrl.plan_refresh().unwrap();
    assert_eq!(plan4.swaps.len(), 1);
    assert_eq!(plan4.swaps[0].evicted_global_expert_id, Some(1));
    assert_eq!(plan4.swaps[0].global_expert_id, 2);
    ctrl.apply_refresh_plan(&plan4, &mut backend).unwrap();
    backend.assert_tables_match_resident_weights();
}

#[test]
fn dsv41_40_layer_regime_shift_adapts_within_pcie_budget_and_cuts_remote_wire_traffic() {
    // Full DeepSeek-V4.1 40-layer x 4-rank x 384-expert geometry with K=4 shadow slots.
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(4);
    cfg.ewma_alpha = 0.50;
    cfg.cooldown_windows = 1;
    cfg.max_swaps_per_refresh = 16; // <= 11.2 ms max wave-boundary budget
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);

    // Regime A (Coding): each rank's hottest 4 remote experts are deterministic
    // per layer; seed initial static shadow slots on Regime A.
    let regime_counts = |layer: usize, rank: usize, hot_base: usize| -> Vec<u64> {
        let mut c = vec![10u64; 384];
        let mut assigned = 0usize;
        let mut probe = (hot_base + layer * 7) % 384;
        while assigned < 4 {
            if probe % 4 != rank {
                c[probe] = 600 - (assigned as u64) * 40;
                assigned += 1;
            }
            probe = (probe + 1) % 384;
        }
        c
    };

    // Converge on Regime A (40 layers * 4 ranks * 4 slots = 640 total shadow slots).
    for _step in 0..45 {
        for layer in 0..40 {
            for rank in 0..4 {
                let c = regime_counts(layer, rank, 0);
                ctrl.observe_routing_window(layer, rank, &c).unwrap();
            }
        }
        let plan = ctrl.plan_refresh().unwrap();
        assert!(plan.swaps.len() <= cfg.max_swaps_per_refresh);
        assert!(
            plan.total_estimated_transfer_us
                <= (cfg.max_swaps_per_refresh as u64) * cfg.estimated_swap_us()
        );
        if !plan.is_empty() {
            ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
        }
    }
    backend.assert_tables_match_resident_weights();

    // Measure static Regime-A shadow table immediately after workload shifts
    // to Regime B (Math, disjoint hot experts starting at offset +160).
    let mut static_remote: u64 = 0;
    let mut static_deflected: u64 = 0;
    for layer in 0..40 {
        for rank in 0..4 {
            let c = regime_counts(layer, rank, 160);
            let m = ctrl.observe_routing_window(layer, rank, &c).unwrap();
            static_remote += m.remote_routed_tokens;
            static_deflected += m.shadow_hit_tokens;
        }
    }
    let static_bps = (u128::from(static_deflected) * 10_000 / u128::from(static_remote)) as u32;

    // Adapt online across Regime B windows within strict swap budget.
    for _step in 0..45 {
        for layer in 0..40 {
            for rank in 0..4 {
                let c = regime_counts(layer, rank, 160);
                ctrl.observe_routing_window(layer, rank, &c).unwrap();
            }
        }
        let plan = ctrl.plan_refresh().unwrap();
        assert!(plan.swaps.len() <= cfg.max_swaps_per_refresh);
        if !plan.is_empty() {
            ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
        }
    }
    backend.assert_tables_match_resident_weights();

    let mut adapted_remote: u64 = 0;
    let mut adapted_deflected: u64 = 0;
    for layer in 0..40 {
        for rank in 0..4 {
            let c = regime_counts(layer, rank, 160);
            let m = ctrl.observe_routing_window(layer, rank, &c).unwrap();
            adapted_remote += m.remote_routed_tokens;
            adapted_deflected += m.shadow_hit_tokens;
        }
    }
    let adapted_bps = (u128::from(adapted_deflected) * 10_000 / u128::from(adapted_remote)) as u32;

    // Static Regime-A table drops to background noise (< 3% deflected) on
    // Regime B; online EPLB recovers to > 40% remote PCIe traffic deflected
    // with zero CUDA-graph recapture.
    assert!(
        static_bps < 300,
        "expected static Regime-A table to miss on Regime B, got {static_bps} bps"
    );
    assert!(
        adapted_bps > 4_000,
        "expected online EPLB to deflect > 40% remote PCIe traffic on Regime B, got {adapted_bps} bps"
    );
    // Steady-state after full convergence: zero spurious swaps.
    assert!(ctrl.plan_refresh().unwrap().is_empty());
}

#[test]
fn b12x_ep_shadow_python_oracle_fixture_parity() {
    // Independent oracle vectors generated directly by running
    // `flashinfer/experimental/b12x/comm/pcie/_ep_shadow.py`
    // (`up-flashinfer-lil@4b44cb2d7`) for W=4, L=4 (`total=16`).
    let interleaved_owners: [(usize, usize); 16] = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
        (0, 2),
        (1, 2),
        (2, 2),
        (3, 2),
        (0, 3),
        (1, 3),
        (2, 3),
        (3, 3),
    ];
    let contiguous_owners: [(usize, usize); 16] = [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 3),
    ];
    for ge in 0..16u32 {
        assert_eq!(
            native_expert_owner_and_slot(ge, 4, 4, EpExpertLayout::Interleaved).unwrap(),
            interleaved_owners[ge as usize]
        );
        assert_eq!(
            native_expert_owner_and_slot(ge, 4, 4, EpExpertLayout::Contiguous).unwrap(),
            contiguous_owners[ge as usize]
        );
    }

    // Exact `_ep_shadow.build_shadow_expert_map` outputs for both layouts.
    assert_eq!(
        build_shadow_expert_table(&[Some(12), Some(7)], 1, 4, 4, EpExpertLayout::Interleaved)
            .unwrap(),
        vec![-1, -1, -1, -1, -1, -1, -1, 5, -1, -1, -1, -1, 4, -1, -1, -1]
    );
    assert_eq!(
        build_shadow_expert_table(
            &[Some(0), Some(1), Some(3)],
            2,
            4,
            4,
            EpExpertLayout::Interleaved
        )
        .unwrap(),
        vec![4, 5, -1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
    );
    assert_eq!(
        build_shadow_expert_table(&[Some(13), Some(9)], 1, 4, 4, EpExpertLayout::Contiguous)
            .unwrap(),
        vec![-1, -1, -1, -1, -1, -1, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1]
    );
    assert_eq!(
        build_shadow_expert_table(
            &[Some(0), Some(1), Some(2)],
            2,
            4,
            4,
            EpExpertLayout::Contiguous
        )
        .unwrap(),
        vec![4, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
    );
}

#[test]
fn occupied_slot_phase1_failure_pre_quiesces_and_prevents_live_weight_corruption() {
    // Reproduces `#2375 rev 9336` NOTE 1: occupied slots [Some(1), Some(2)]
    // are overwritten by [Some(5), Some(6)] while immediate async DMA writes
    // slot 0 and fails on slot 1. Pre-quiesce must clear both occupied target
    // slots to `-1` before Phase 1 so device tables never point at overwritten HBM.
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.ewma_alpha = 1.0;
    cfg.cooldown_windows = 0;
    cfg.max_swaps_per_refresh = 2;
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);
    backend.immediate_copy_write = true;

    // First populate slots [Some(1), Some(2)].
    let mut counts = vec![1u64; 384];
    counts[1] = 1_000;
    counts[2] = 900;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let p1 = ctrl.plan_refresh().unwrap();
    ctrl.apply_refresh_plan(&p1, &mut backend).unwrap();
    backend.assert_tables_match_resident_weights();
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(2)]);

    // Now shift demand to experts 5 and 6, and inject a Phase-1 failure on the 2nd swap.
    counts[1] = 10;
    counts[2] = 10;
    counts[5] = 2_000;
    counts[6] = 1_800;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let p2 = ctrl.plan_refresh().unwrap();
    assert_eq!(p2.swaps.len(), 2);
    backend.fail_on_copy_index = Some(backend.copies_attempted + 1);

    let err = ctrl.apply_refresh_plan(&p2, &mut backend).unwrap_err();
    assert!(err.to_string().contains("injected PCIe P2P copy failure"));
    // Even though copy #0 immediately overwrote slot 0's weight tag in HBM,
    // Phase-0 quiesce disabled both occupied target slots before Phase 1!
    backend.assert_tables_match_resident_weights();
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[None, None]);
    assert!(backend.tables[0][0].iter().all(|&v| v == -1));
}

#[test]
fn phase3_partial_upload_failure_rolls_back_earlier_device_tables() {
    // Reproduces `#2375 rev 9336` NOTE 2: two ranks get table patches in Phase 3;
    // the 2nd upload fails -> 1st upload must roll back cleanly to pre-Phase-3 state.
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
    // Fail the 2nd Phase-3 upload (index 1).
    backend.fail_on_upload_index = Some(1);
    let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
    assert!(err
        .to_string()
        .contains("injected shadow table upload failure"));
    assert_eq!(ctrl.refresh_epoch(), 0);
    // Both ranks' device tables must be rolled back to all `-1`, matching host.
    assert!(backend.tables[0][0].iter().all(|&v| v == -1));
    assert!(backend.tables[0][1].iter().all(|&v| v == -1));
    backend.assert_tables_match_resident_weights();
}

#[test]
fn malformed_plan_rejected_before_any_device_transfer_and_memory_table_validates() {
    // Reproduces `#2375 rev 9336` NOTE 3: malformed table_patch slots or
    // mismatched table bytes fail closed before any copy or upload.
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);

    let mut counts = vec![1u64; 384];
    counts[1] = 1_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let mut bad_plan = ctrl.plan_refresh().unwrap();
    // Corrupt patch.slots to contain out-of-range expert ID 9999.
    bad_plan.table_patches[0].slots[0] = Some(9_999);
    assert!(ctrl.apply_refresh_plan(&bad_plan, &mut backend).is_err());
    assert_eq!(backend.copies_attempted, 0);
    assert_eq!(backend.table_uploads, 0);

    // Corrupt shadow_local_expert_id to disagree with valid slots.
    let mut bad_table = ctrl.plan_refresh().unwrap();
    bad_table.table_patches[0].shadow_local_expert_id[1] = -1;
    assert!(ctrl.apply_refresh_plan(&bad_table, &mut backend).is_err());
    assert_eq!(backend.copies_attempted, 0);
    assert_eq!(backend.table_uploads, 0);

    // A self-consistent table is still wrong if the copy carries another expert.
    let plan = ctrl.plan_refresh().unwrap();
    let mut wrong = plan.clone();
    let copy = &plan.swaps[0];
    let patch = &mut wrong.table_patches[0];
    let replacement = (1..384)
        .step_by(4)
        .find(|ge| !patch.slots.contains(&Some(*ge)))
        .unwrap();
    patch.slots[copy.dst_shadow_slot] = Some(replacement);
    patch.shadow_local_expert_id = build_shadow_expert_table(
        &patch.slots,
        patch.rank,
        cfg.world_size,
        cfg.local_experts,
        cfg.expert_layout,
    )
    .unwrap();
    let mut missing = plan.clone();
    missing.table_patches.clear();
    let mut duplicate = plan.clone();
    duplicate.swaps.push(copy.clone());
    for bad in [wrong, missing, duplicate] {
        assert!(ctrl.quiesce_patches_for_plan(&bad).is_err());
        assert!(ctrl.apply_refresh_plan(&bad, &mut backend).is_err());
        assert!(ctrl.commit_refresh_plan(&bad).is_err());
    }
    assert_eq!(backend.copies_attempted, 0);
    assert_eq!(backend.table_uploads, 0);

    // Verify `ShadowEplbConfig::from_parallelism` and `ShadowRankMemoryTable`
    // multi-plane VA resolution & bounds validation (`rev 9336` NOTE 5).
    let shadow = ember_core::EpShadowContract::new(
        4,
        ember_core::EpShadowSelection::RouterCorrectionBias,
        None,
    )
    .unwrap();
    let par = ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Bf16,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_ep_shadow(Some(shadow))
    .unwrap();
    let derived = ShadowEplbConfig::from_parallelism(&par, 1, 96)
        .unwrap()
        .expect("shadow config derived");
    assert_eq!(derived.shadow_slots_per_rank, 4);
    assert_eq!(derived.world_size, 4);

    let mut bindings = Vec::new();
    for rank in 0..4 {
        bindings.push(ShadowLayerRankBinding {
            layer: 0,
            rank,
            ctx: 0x100 + rank as u64,
            stream: 0x200 + rank as u64,
            planes: vec![
                ShadowExpertPlaneSpan {
                    base_va: 0x1000_0000 + (rank as u64) * 0x100_0000,
                    expert_stride_bytes: 16_384,
                    num_slots: 100,
                },
                ShadowExpertPlaneSpan {
                    base_va: 0x2000_0000 + (rank as u64) * 0x100_0000,
                    expert_stride_bytes: 2_048,
                    num_slots: 100,
                },
            ],
            csf_planes: Vec::new(),
            shadow_table_va: 0x3000_0000 + (rank as u64) * 0x10_0000,
            shadow_table_bytes: 384 * 4,
        });
    }
    let table = ShadowRankMemoryTable::new(&derived, bindings).unwrap();
    assert_eq!(table.total_experts(), 384);

    let swap = ShadowExpertSwap {
        layer: 0,
        dst_rank: 0,
        src_rank: 1,
        src_native_slot: 3,
        dst_shadow_slot: 2,
        dst_local_moe_slot: 98,
        global_expert_id: 13,
        evicted_global_expert_id: None,
        candidate_ewma: 100.0,
        evicted_ewma: 0.0,
        marginal_ewma_gain: 100.0,
        transfer_bytes: 18_432,
        estimated_transfer_us: 1,
    };
    let ops = table.resolve_swap_planes(&swap).unwrap();
    assert_eq!(ops.len(), 2);
    assert_eq!(
        ops[0],
        (
            0x1000_0000 + 98 * 16_384,
            0x100,
            0x1100_0000 + 3 * 16_384,
            0x101,
            16_384
        )
    );
    assert_eq!(
        ops[1],
        (
            0x2000_0000 + 98 * 2_048,
            0x100,
            0x2100_0000 + 3 * 2_048,
            0x101,
            2_048
        )
    );
}

fn sparse_shadow_parallelism() -> ParallelismContract {
    let mut layers = [0; 40];
    layers[3] = 1;
    layers[32] = 2;
    let shadow = EpShadowContract::new(4, EpShadowSelection::Profile, Some([7; 32]))
        .unwrap()
        .with_layer_experts(layers)
        .unwrap();
    ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Bf16,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_ep_shadow(Some(shadow))
    .unwrap()
}

#[test]
fn sparse_layer_budgets_bound_residency_swaps_and_oracle() {
    let par = sparse_shadow_parallelism();
    assert!(ShadowEplbConfig::from_parallelism(&par, 40, 96).is_err());
    let cfg = ShadowEplbConfig::from_parallelism(&par, 2, 96)
        .unwrap()
        .unwrap();
    let mut init = vec![vec![vec![None]; 4], vec![vec![None; 2]; 4]];
    init[0][0].push(None);
    assert!(ShadowEplbController::new(cfg.clone(), Some(&init)).is_err());
    init[0][0].pop();
    let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
    let mut backend = MockShadowP2pBackend::new(&cfg);
    let mut counts = [0u64; 384];
    counts[1..=3].copy_from_slice(&[50, 30, 20]);
    for layer in 0..2 {
        ctrl.observe_routing_window(layer, 0, &counts).unwrap();
    }
    let plan = ctrl.plan_refresh().unwrap();
    let mut bad_swap = plan.clone();
    let swap = bad_swap.swaps.iter_mut().find(|s| s.layer == 0).unwrap();
    swap.dst_shadow_slot = 1;
    swap.dst_local_moe_slot = 97;
    assert!(ctrl.apply_refresh_plan(&bad_swap, &mut backend).is_err());
    let mut bad_patch = plan.clone();
    bad_patch.table_patches[0].slots.push(None);
    assert!(ctrl.quiesce_patches_for_plan(&bad_patch).is_err());
    assert!(ctrl.commit_refresh_plan(&bad_patch).is_err());
    assert_eq!(backend.copies_attempted, 0);

    let mut reordered = plan.clone();
    reordered.table_patches.reverse();
    ctrl.apply_refresh_plan(&reordered, &mut backend).unwrap();
    backend.assert_tables_match_resident_weights();
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1)]);
    assert_eq!(ctrl.resident_slots(1, 0).unwrap(), &[Some(1), Some(2)]);
    let snap = ctrl.health_snapshot(1, 4096, None);
    assert_eq!((snap.populated_slots, snap.total_slots), (3, 12));
    assert_eq!(snap.shadow_vram_bytes_per_rank, 3 * 4096 + 2 * 384 * 4);
    // 50 hits on K_3=1, 80 on K_32=2, out of 200 remote tokens.
    assert_eq!(snap.routing.oracle_topk_remote_deflected_bps, 6500);
    assert_eq!(snap.elastic_active_k_layer_alloc.iter().sum::<u8>(), 3);
}

#[test]
fn sparse_shadow_memory_uses_exact_layer_rows_and_per_rank_strides() {
    let cfg = ShadowEplbConfig::from_parallelism(&sparse_shadow_parallelism(), 2, 96)
        .unwrap()
        .unwrap();
    let mut bindings = Vec::new();
    for (layer, num_slots) in [97, 98].into_iter().enumerate() {
        for rank in 0..4 {
            let base = 0x1000_0000 + (layer * 4 + rank) as u64 * 0x10_0000;
            bindings.push(ShadowLayerRankBinding {
                layer,
                rank,
                ctx: 0x100 + rank as u64,
                stream: 0x200 + rank as u64,
                planes: vec![ShadowExpertPlaneSpan {
                    base_va: base,
                    expert_stride_bytes: 4096,
                    num_slots,
                }],
                csf_planes: Vec::new(),
                shadow_table_va: base + 0x8_0000,
                shadow_table_bytes: 384 * SHADOW_TABLE_ENTRY_BYTES,
            });
        }
    }
    let table = ShadowRankMemoryTable::new(&cfg, bindings.clone()).unwrap();
    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let mut counts = [0u64; 384];
    counts[1] = 100;
    counts[2] = 50;
    ctrl.observe_routing_window(1, 0, &counts).unwrap();
    let mut swap = ctrl.plan_refresh().unwrap().swaps.pop().unwrap();
    let ops = table.resolve_swap_planes(&swap).unwrap();
    assert_eq!(ops[0].0, 0x1040_0000 + 97 * 4096);
    swap.layer = 0;
    assert!(table.resolve_swap_planes(&swap).is_err());

    bindings[4].planes[0].num_slots = 97;
    assert!(ShadowRankMemoryTable::new(&cfg, bindings.clone()).is_err());
    bindings[4].planes[0].num_slots = 98;
    bindings[0].planes[0].num_slots = 98;
    assert!(ShadowRankMemoryTable::new(&cfg, bindings.clone()).is_err());
    bindings[0].planes[0].num_slots = 97;
    bindings[7].planes[0].expert_stride_bytes = 2048;
    assert!(ShadowRankMemoryTable::new(&cfg, bindings).is_err());
}

#[test]
fn decode_shadow_expert_slots_roundtrips_and_rejects_malformed_tables() {
    for layout in [EpExpertLayout::Interleaved, EpExpertLayout::Contiguous] {
        let expected = match layout {
            EpExpertLayout::Interleaved => vec![Some(1), None, Some(7), Some(10)],
            EpExpertLayout::Contiguous => vec![Some(96), None, Some(192), Some(288)],
        };
        let table = build_shadow_expert_table(&expected, 0, 4, 96, layout).unwrap();
        let decoded = decode_shadow_expert_slots(&table, 0, 4, 96, 4, layout).unwrap();
        assert_eq!(decoded, expected);

        // Reject native expert entry on rank 0.
        let mut bad_native = table.clone();
        bad_native[0] = 96;
        assert!(decode_shadow_expert_slots(&bad_native, 0, 4, 96, 4, layout).is_err());

        // Reject out-of-range local slot (>= local_experts + shadow_slots).
        let mut bad_oob = table.clone();
        let remote_idx = if layout == EpExpertLayout::Interleaved {
            2
        } else {
            97
        };
        bad_oob[remote_idx] = 100;
        assert!(decode_shadow_expert_slots(&bad_oob, 0, 4, 96, 4, layout).is_err());

        // Reject duplicate shadow slot mapping.
        let mut bad_dup = table.clone();
        bad_dup[remote_idx] = 96;
        assert!(decode_shadow_expert_slots(&bad_dup, 0, 4, 96, 4, layout).is_err());
    }
}

#[test]
fn phase0_quiesce_failure_rolls_back_already_quiesced_banks_cleanly() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.world_size = 2;
    cfg.local_experts = 4;
    cfg.ewma_alpha = 1.0;
    cfg.min_relative_gain = 1.05;
    cfg.min_remote_share = 0.01;
    cfg.cooldown_windows = 0;
    cfg.max_swaps_per_refresh = 4;

    // Seed both ranks with occupied shadow slots so Phase 0b must quiesce
    // two banks: (layer=0, rank=0) and (layer=0, rank=1).
    let init = vec![vec![vec![Some(1), Some(3)], vec![Some(0), Some(2)]]];
    let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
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

    struct QuiesceFailBackend {
        uploads: Vec<(usize, usize, Vec<i32>)>,
        calls: usize,
        fail_calls: Vec<usize>,
        sync_calls: usize,
    }
    impl ShadowP2pBackend for QuiesceFailBackend {
        fn copy_expert_peer_async(&mut self, _swap: &ShadowExpertSwap) -> Result<()> {
            bail!("Phase 1 must never execute when Phase 0b quiesce fails");
        }
        fn sync_all_ranks(&mut self) -> Result<()> {
            self.sync_calls += 1;
            Ok(())
        }
        fn upload_shadow_table(&mut self, layer: usize, rank: usize, table: &[i32]) -> Result<()> {
            let call = self.calls;
            self.calls += 1;
            if self.fail_calls.contains(&call) {
                bail!("injected Phase-0b upload failure at call #{call}");
            }
            self.uploads.push((layer, rank, table.to_vec()));
            Ok(())
        }
    }

    // Case 1: Fail on the second Phase-0b upload (call #1); rollback (call #2)
    // succeeds, re-uploading rank 0's intact pre-quiesce table and restoring host slots.
    let mut backend = QuiesceFailBackend {
        uploads: Vec::new(),
        calls: 0,
        fail_calls: vec![1],
        sync_calls: 0,
    };
    let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
    assert!(err.to_string().contains("injected Phase-0b upload failure"));
    assert_eq!(ctrl.refresh_epoch(), 0);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);
    assert_eq!(ctrl.resident_slots(0, 1).unwrap(), &[Some(0), Some(2)]);
    assert_eq!(backend.uploads.len(), 3);
    let expected_r0 =
        build_shadow_expert_table(&[Some(1), Some(3)], 0, 2, 4, EpExpertLayout::Interleaved)
            .unwrap();
    let expected_r1 =
        build_shadow_expert_table(&[Some(0), Some(2)], 1, 2, 4, EpExpertLayout::Interleaved)
            .unwrap();
    assert_eq!(backend.uploads[1], (0, 1, expected_r1));
    assert_eq!(backend.uploads[2], (0, 0, expected_r0));
    assert!(backend.sync_calls >= 1);

    // Case 2: Both second Phase-0b upload (call #1) and rollback (call #2) fail;
    // rollback #2 targets rank 1 while rank 0's rollback (#3) succeeds.
    let mut backend2 = QuiesceFailBackend {
        uploads: Vec::new(),
        calls: 0,
        fail_calls: vec![1, 2],
        sync_calls: 0,
    };
    let err2 = ctrl.apply_refresh_plan(&plan, &mut backend2).unwrap_err();
    assert!(
        err2.to_string()
            .contains("1 quiesce rollback upload(s) failed"),
        "err2={err2}"
    );
    assert_eq!(ctrl.refresh_epoch(), 0);
    assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);
    assert_eq!(ctrl.resident_slots(0, 1).unwrap(), &[Some(0), Some(2)]);
}

#[test]
fn discover_shadow_rank_bindings_handles_fixed_stride_and_fails_closed_on_csf() {
    fn mk_alloc(name: &str, va: u64, size: u64) -> ember_core::plan::Allocation {
        ember_core::plan::Allocation {
            name: name.to_string(),
            va,
            size,
            declared: size,
            storage: String::new(),
            extents: 1,
            stored: size,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }
    }

    let ep_shadow =
        EpShadowContract::new(4, ember_core::EpShadowSelection::RouterCorrectionBias, None)
            .unwrap();
    let slots = 96 + 4; // local_experts=96, shadow_k=4

    // Fixed-stride NVFP4/MXFP4 plan starting at MoE layer 3 (skipping dense layers 0..3).
    let mut plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![
            mk_alloc(
                "weights.layers[3].experts.shadow_local_expert_id",
                0x1000_0000,
                384 * 4,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w1_fp4",
                0x2000_0000,
                slots * 4096,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w1_blockscale",
                0x2800_0000,
                slots * 256,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w2_fp4",
                0x3000_0000,
                slots * 2048,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w2_blockscale",
                0x3800_0000,
                slots * 128,
            ),
            mk_alloc(
                "weights.layers[4].experts.shadow_local_expert_id",
                0x1100_0000,
                384 * 4,
            ),
            mk_alloc(
                "weights.layers[4].experts.experts.w1_fp4",
                0x2100_0000,
                slots * 4096,
            ),
            mk_alloc(
                "weights.layers[4].experts.experts.w1_blockscale",
                0x2900_0000,
                slots * 256,
            ),
            mk_alloc(
                "weights.layers[4].experts.experts.w2_fp4",
                0x3100_0000,
                slots * 2048,
            ),
            mk_alloc(
                "weights.layers[4].experts.experts.w2_blockscale",
                0x3900_0000,
                slots * 128,
            ),
        ],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 0,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };

    let disc =
        discover_shadow_rank_bindings_from_plan(&plan, 1, 4, 0xCA01, 0x5101, ep_shadow).unwrap();
    match disc {
        ShadowRankDiscovery::AdaptiveReady(reg) => {
            assert_eq!(reg.rank, 1);
            assert_eq!(reg.total_experts, 384);
            assert_eq!(reg.local_experts, 96);
            assert_eq!(reg.shadow_slots_per_rank, 4);
            assert_eq!(reg.model_layer_ids, vec![3, 4]);
            assert_eq!(reg.planes_per_layer, 4);
            assert_eq!(reg.bytes_per_expert_layer, 4096 + 256 + 2048 + 128);
            assert_eq!(reg.bindings.len(), 2);
            assert_eq!(reg.bindings[0].layer, 0);
            assert_eq!(reg.bindings[1].layer, 1);
        }
        ShadowRankDiscovery::StaticOnly(reason) => {
            panic!("expected AdaptiveReady, got StaticOnly({reason})");
        }
    }

    // Variable-stride CSF payload fails closed to StaticOnly.
    plan.allocations.push(mk_alloc(
        "weights.layers[3].experts.experts.w13_csf_payload",
        0x4000_0000,
        123_456,
    ));
    let disc_csf =
        discover_shadow_rank_bindings_from_plan(&plan, 1, 4, 0xCA01, 0x5101, ep_shadow).unwrap();
    assert!(matches!(
        disc_csf,
        ShadowRankDiscovery::StaticOnly(ref r) if r.contains("csf_payload")
    ));

    // Legacy plan with no named shadow allocations also returns StaticOnly.
    plan.allocations.clear();
    let disc_empty =
        discover_shadow_rank_bindings_from_plan(&plan, 0, 4, 0xCA00, 0x5100, ep_shadow).unwrap();
    assert!(matches!(disc_empty, ShadowRankDiscovery::StaticOnly(_)));
}

#[test]
fn discover_shadow_rank_bindings_fails_closed_on_zero_va_or_zero_size_plane() {
    fn mk_alloc(name: &str, va: u64, size: u64) -> ember_core::plan::Allocation {
        ember_core::plan::Allocation {
            name: name.to_string(),
            va,
            size,
            declared: size,
            storage: String::new(),
            extents: 1,
            stored: size,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }
    }

    let ep_shadow =
        EpShadowContract::new(4, ember_core::EpShadowSelection::RouterCorrectionBias, None)
            .unwrap();
    let slots = 96 + 4;
    let base_allocs = vec![
        mk_alloc(
            "weights.layers[3].experts.shadow_local_expert_id",
            0x1000_0000,
            384 * 4,
        ),
        mk_alloc(
            "weights.layers[3].experts.experts.w1_fp4",
            0x2000_0000,
            slots * 4096,
        ),
        mk_alloc(
            "weights.layers[3].experts.experts.w1_blockscale",
            0x2800_0000,
            slots * 256,
        ),
        mk_alloc(
            "weights.layers[3].experts.experts.w2_fp4",
            0x3000_0000,
            slots * 2048,
        ),
        mk_alloc(
            "weights.layers[3].experts.experts.w2_blockscale",
            0x3800_0000,
            slots * 128,
        ),
        // `_stream` and `_dummy` suffixes stay ignored even with zero VA/size.
        mk_alloc("weights.layers[3].experts.experts.aux_stream", 0, 0),
        mk_alloc("weights.layers[3].experts.experts.aux_dummy", 0, 0),
    ];

    let mk_plan = |allocations: Vec<ember_core::plan::Allocation>| LoadPlan {
        reservations: Vec::new(),
        allocations,
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 0,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };

    let ok = discover_shadow_rank_bindings_from_plan(
        &mk_plan(base_allocs.clone()),
        0,
        4,
        0xCA00,
        0x5100,
        ep_shadow,
    )
    .unwrap();
    assert!(matches!(ok, ShadowRankDiscovery::AdaptiveReady(_)));

    // Zero VA on a real expert plane must fail closed to StaticOnly (never drop the plane).
    let mut zero_va = base_allocs.clone();
    zero_va.push(mk_alloc(
        "weights.layers[3].experts.experts.w2_alphas",
        0,
        slots * 4,
    ));
    let disc_zero_va =
        discover_shadow_rank_bindings_from_plan(&mk_plan(zero_va), 0, 4, 0xCA00, 0x5100, ep_shadow)
            .unwrap();
    assert!(matches!(
        disc_zero_va,
        ShadowRankDiscovery::StaticOnly(ref r) if r.contains("w2_alphas") && r.contains("unmapped or empty")
    ));

    // Zero size on a real expert plane must likewise fail closed to StaticOnly.
    let mut zero_size = base_allocs;
    zero_size.push(mk_alloc(
        "weights.layers[3].experts.experts.w2_scale",
        0x3000_0000,
        0,
    ));
    let disc_zero_size = discover_shadow_rank_bindings_from_plan(
        &mk_plan(zero_size),
        0,
        4,
        0xCA00,
        0x5100,
        ep_shadow,
    )
    .unwrap();
    assert!(matches!(
        disc_zero_size,
        ShadowRankDiscovery::StaticOnly(ref r) if r.contains("w2_scale") && r.contains("unmapped or empty")
    ));
}

#[test]
fn cuda_shadow_p2p_backend_validates_rank_contexts_and_table_bounds() {
    let mut bindings = Vec::new();
    for rank in 0..2 {
        bindings.push(ShadowLayerRankBinding {
            layer: 0,
            rank,
            ctx: 0x100 + rank as u64,
            stream: 0x200 + rank as u64,
            planes: vec![ShadowExpertPlaneSpan {
                base_va: 0x1000_0000 + (rank as u64) * 0x1000_0000,
                expert_stride_bytes: 4096,
                num_slots: 6,
            }],
            csf_planes: Vec::new(),
            shadow_table_va: 0x4000_0000 + (rank as u64) * 0x1000,
            shadow_table_bytes: 8 * SHADOW_TABLE_ENTRY_BYTES,
        });
    }
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.world_size = 2;
    cfg.local_experts = 4;
    let table = ShadowRankMemoryTable::new(&cfg, bindings).unwrap();

    // Rank count mismatch and context handle mismatch must fail closed.
    assert!(validate_cuda_rank_contexts(&table, &[0x100]).is_err());
    assert!(validate_cuda_rank_contexts(&table, &[0x100, 0x999]).is_err());
    assert!(validate_cuda_rank_contexts(&table, &[0x100, 0x101]).is_ok());
    assert!(validate_cuda_rank_contexts(&table, &[0, 0]).is_ok());

    // Table length mismatch fails closed; valid table encodes little-endian i32s.
    let bad_len = encode_shadow_table_upload(&table, 0, 0, &[0i32; 4]);
    assert!(bad_len
        .unwrap_err()
        .to_string()
        .contains("!= total_experts 8"));
    let (stream, va, bytes) =
        encode_shadow_table_upload(&table, 0, 1, &[-1, 0, 1, 2, 3, 4, 5, -1]).unwrap();
    assert_eq!(stream, 0x201);
    assert_eq!(va, 0x4000_1000);
    assert_eq!(bytes.len(), 8 * SHADOW_TABLE_ENTRY_BYTES);
    assert_eq!(i32::from_le_bytes(bytes[0..4].try_into().unwrap()), -1);
    assert_eq!(i32::from_le_bytes(bytes[20..24].try_into().unwrap()), 4);
}

#[test]
#[ignore = "CPU release microbenchmark suite for ShadowEplbController"]
fn bench_shadow_eplb_suite() {
    fn mix(h: u64, v: u64) -> u64 {
        let z = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z ^ (z >> 32)
    }

    fn make_initial_slots(cfg: &ShadowEplbConfig) -> Vec<Vec<Vec<Option<u32>>>> {
        let total = cfg.total_experts().unwrap();
        let mut out = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let k = cfg.slots_for_layer(layer);
            let mut rank_vec = Vec::with_capacity(cfg.world_size);
            for rank in 0..cfg.world_size {
                let mut slots = Vec::with_capacity(k);
                let mut ge = ((layer * 17 + rank * 31) % total) as u32;
                while slots.len() < k {
                    let (owner, _) = native_expert_owner_and_slot(
                        ge,
                        cfg.world_size,
                        cfg.local_experts,
                        cfg.expert_layout,
                    )
                    .unwrap();
                    if owner != rank && !slots.contains(&Some(ge)) {
                        slots.push(Some(ge));
                    }
                    ge = ((ge as usize + 1) % total) as u32;
                }
                rank_vec.push(slots);
            }
            out.push(rank_vec);
        }
        out
    }

    fn make_histograms(cfg: &ShadowEplbConfig, seed: u64) -> Vec<Vec<u64>> {
        let total = cfg.total_experts().unwrap();
        let banks = cfg.num_layers * cfg.world_size;
        let mut out = Vec::with_capacity(banks);
        for b in 0..banks {
            let mut h = vec![0u64; total];
            let mut st = seed ^ ((b as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            for (ge, cell) in h.iter_mut().enumerate() {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = st >> 33;
                // Realistic skewed MoE routing: ~15% zero, ~5% very hot, rest moderate
                *cell = if r.is_multiple_of(7) {
                    0
                } else if (ge + b * 13).is_multiple_of(23) {
                    200 + (r % 800)
                } else {
                    1 + (r % 45)
                };
            }
            out.push(h);
        }
        out
    }

    fn hash_plan(mut ck: u64, plan: &ShadowRefreshPlan) -> u64 {
        ck = mix(ck, plan.swaps.len() as u64);
        ck = mix(ck, plan.table_patches.len() as u64);
        ck = mix(ck, plan.total_transfer_bytes);
        for s in &plan.swaps {
            ck = mix(ck, s.layer as u64);
            ck = mix(ck, s.dst_rank as u64);
            ck = mix(ck, s.dst_shadow_slot as u64);
            ck = mix(ck, u64::from(s.global_expert_id));
            ck = mix(ck, s.marginal_ewma_gain.to_bits());
        }
        ck
    }

    // 1. eplb_observe_dsv41_58L_4R_384E_K16_interleaved (20 fleet windows = 4,640 bank observes)
    {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(16);
        cfg.expert_layout = EpExpertLayout::Interleaved;
        let init = make_initial_slots(&cfg);
        let hists = make_histograms(&cfg, 0x1111);
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for slot in &mut times {
            let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _w in 0..20 {
                for layer in 0..cfg.num_layers {
                    for rank in 0..cfg.world_size {
                        let m = ctrl
                            .observe_routing_window(
                                layer,
                                rank,
                                &hists[layer * cfg.world_size + rank],
                            )
                            .unwrap();
                        ck = mix(ck, m.shadow_hit_tokens);
                        ck = mix(ck, m.wire_remote_tokens);
                        ck = mix(ck, u64::from(m.remote_deflected_bps));
                    }
                }
            }
            *slot = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH eplb_observe_dsv41_58L_4R_384E_K16_interleaved: median={:.3} us/window runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }

    // 2. eplb_observe_dsv41_58L_4R_384E_K32_contiguous (20 fleet windows)
    {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(32);
        cfg.expert_layout = EpExpertLayout::Contiguous;
        let init = make_initial_slots(&cfg);
        let hists = make_histograms(&cfg, 0x2222);
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for slot in &mut times {
            let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _w in 0..20 {
                for layer in 0..cfg.num_layers {
                    for rank in 0..cfg.world_size {
                        let m = ctrl
                            .observe_routing_window(
                                layer,
                                rank,
                                &hists[layer * cfg.world_size + rank],
                            )
                            .unwrap();
                        ck = mix(ck, m.shadow_hit_tokens);
                        ck = mix(ck, m.wire_remote_tokens);
                        ck = mix(ck, u64::from(m.remote_deflected_bps));
                    }
                }
            }
            *slot = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH eplb_observe_dsv41_58L_4R_384E_K32_contiguous: median={:.3} us/window runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }

    // 3. eplb_plan_refresh_dsv41_58L_4R_384E_K16_steady (200 refreshes)
    {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(16);
        cfg.max_swaps_per_refresh = 8;
        let init = make_initial_slots(&cfg);
        let hists = make_histograms(&cfg, 0x3333);
        let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
        for layer in 0..cfg.num_layers {
            for rank in 0..cfg.world_size {
                let _ = ctrl
                    .observe_routing_window(layer, rank, &hists[layer * cfg.world_size + rank])
                    .unwrap();
            }
        }
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for slot in &mut times {
            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _ in 0..200 {
                let plan = ctrl.plan_refresh().unwrap();
                ck = hash_plan(ck, &plan);
            }
            *slot = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH eplb_plan_refresh_dsv41_58L_4R_384E_K16_steady: median={:.3} us/plan runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }

    // 4. eplb_plan_refresh_dsv41_58L_4R_384E_K32_burst (100 refreshes)
    {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(32);
        cfg.expert_layout = EpExpertLayout::Contiguous;
        cfg.max_swaps_per_refresh = 16;
        let init = make_initial_slots(&cfg);
        let hists = make_histograms(&cfg, 0x4444);
        let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
        for layer in 0..cfg.num_layers {
            for rank in 0..cfg.world_size {
                let _ = ctrl
                    .observe_routing_window(layer, rank, &hists[layer * cfg.world_size + rank])
                    .unwrap();
            }
        }
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for slot in &mut times {
            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _ in 0..100 {
                let plan = ctrl.plan_refresh().unwrap();
                ck = hash_plan(ck, &plan);
            }
            *slot = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH eplb_plan_refresh_dsv41_58L_4R_384E_K32_burst: median={:.3} us/plan runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }

    // 5. eplb_plan_refresh_64L_8R_512E_K32_wide (50 refreshes)
    {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(32);
        cfg.num_layers = 64;
        cfg.world_size = 8;
        cfg.local_experts = 64;
        cfg.max_swaps_per_refresh = 16;
        let init = make_initial_slots(&cfg);
        let hists = make_histograms(&cfg, 0x5555);
        let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
        for layer in 0..cfg.num_layers {
            for rank in 0..cfg.world_size {
                let _ = ctrl
                    .observe_routing_window(layer, rank, &hists[layer * cfg.world_size + rank])
                    .unwrap();
            }
        }
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for slot in &mut times {
            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                let plan = ctrl.plan_refresh().unwrap();
                ck = hash_plan(ck, &plan);
            }
            *slot = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH eplb_plan_refresh_64L_8R_512E_K32_wide: median={:.3} us/plan runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }
}

/// Assert exact bijection between `bank.slots` and `bank.shadow_mask` on every bank.
fn assert_shadow_mask_invariants(ctrl: &ShadowEplbController) {
    let total = ctrl.total_experts;
    for (bank_idx, bank) in ctrl.banks.iter().enumerate() {
        for ge in 0..total {
            let in_slots = bank.slots.contains(&Some(ge as u32));
            assert_eq!(
                bank.contains_expert(ge as u32),
                in_slots,
                "shadow_mask mismatch at bank={bank_idx} ge={ge}"
            );
        }
        let popcnt: u32 = bank.shadow_mask.iter().map(|w| w.count_ones()).sum();
        let occupied = bank.slots.iter().filter(|s| s.is_some()).count() as u32;
        assert_eq!(
            popcnt, occupied,
            "shadow_mask popcount mismatch at bank={bank_idx}"
        );
    }
}

#[test]
fn shadow_eplb_differential_oracle_and_bitset_invariants() {
    /// Brute-force reference implementation matching the original unoptimized
    /// `observe_routing_window` and full-sort `plan_refresh` semantics.
    struct RefController {
        cfg: ShadowEplbConfig,
        total: usize,
        slots: Vec<Vec<Option<u32>>>,
        ewma: Vec<Vec<f64>>,
        windows: Vec<u64>,
        last_swap: Vec<Option<u64>>,
        epoch: u64,
    }
    impl RefController {
        fn new(cfg: ShadowEplbConfig, init: &[Vec<Vec<Option<u32>>>]) -> Self {
            let total = cfg.total_experts().unwrap();
            let mut slots = Vec::new();
            for layer in init {
                for rank_slots in layer {
                    slots.push(rank_slots.clone());
                }
            }
            let n = slots.len();
            Self {
                cfg,
                total,
                slots,
                ewma: vec![vec![0.0; total]; n],
                windows: vec![0; n],
                last_swap: vec![None; n],
                epoch: 0,
            }
        }
        fn observe(&mut self, layer: usize, rank: usize, counts: &[u64]) -> ShadowWindowMetrics {
            let idx = layer * self.cfg.world_size + rank;
            let first = self.windows[idx] == 0;
            let mut total_routed = 0u64;
            let mut native_local = 0u64;
            let mut remote_routed = 0u64;
            let mut shadow_hit = 0u64;
            for (ge, &c) in counts.iter().enumerate() {
                let cf = c as f64;
                if first {
                    self.ewma[idx][ge] = cf;
                } else {
                    self.ewma[idx][ge] =
                        self.cfg.ewma_alpha * cf + (1.0 - self.cfg.ewma_alpha) * self.ewma[idx][ge];
                }
                if c == 0 {
                    continue;
                }
                total_routed = total_routed.saturating_add(c);
                let owner = match self.cfg.expert_layout {
                    EpExpertLayout::Interleaved => ge % self.cfg.world_size,
                    EpExpertLayout::Contiguous => ge / self.cfg.local_experts,
                };
                if owner == rank {
                    native_local = native_local.saturating_add(c);
                } else {
                    remote_routed = remote_routed.saturating_add(c);
                    if self.slots[idx].contains(&Some(ge as u32)) {
                        shadow_hit = shadow_hit.saturating_add(c);
                    }
                }
            }
            let wire_remote = remote_routed.saturating_sub(shadow_hit);
            let bps = if remote_routed == 0 {
                0
            } else {
                u32::try_from(u128::from(shadow_hit) * 10_000 / u128::from(remote_routed))
                    .unwrap_or(10_000)
            };
            self.windows[idx] += 1;
            ShadowWindowMetrics {
                total_routed_tokens: total_routed,
                native_local_tokens: native_local,
                remote_routed_tokens: remote_routed,
                shadow_hit_tokens: shadow_hit,
                wire_remote_tokens: wire_remote,
                remote_deflected_bps: bps,
            }
        }
        fn plan(&self) -> ShadowRefreshPlan {
            let next_epoch = self.epoch + 1;
            let swap_us = self.cfg.estimated_swap_us();
            let mut proposals = Vec::new();
            for layer in 0..self.cfg.num_layers {
                for rank in 0..self.cfg.world_size {
                    let idx = layer * self.cfg.world_size + rank;
                    let has_empty = self.slots[idx].iter().any(Option::is_none);
                    let cooldown_active = self.last_swap[idx]
                        .is_some_and(|l| self.windows[idx] - l < self.cfg.cooldown_windows);
                    if self.windows[idx] == 0 || (cooldown_active && !has_empty) {
                        continue;
                    }
                    let mut total_remote = 0.0f64;
                    let mut unshadowed = Vec::new();
                    for ge in 0..self.total {
                        let owner = match self.cfg.expert_layout {
                            EpExpertLayout::Interleaved => ge % self.cfg.world_size,
                            EpExpertLayout::Contiguous => ge / self.cfg.local_experts,
                        };
                        if owner == rank {
                            continue;
                        }
                        let s = self.ewma[idx][ge];
                        total_remote += s;
                        if s > 0.0 && !self.slots[idx].contains(&Some(ge as u32)) {
                            unshadowed.push((s, ge as u32));
                        }
                    }
                    if total_remote <= 0.0 || unshadowed.is_empty() {
                        continue;
                    }
                    unshadowed.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let mut res: Vec<(f64, usize, Option<u32>)> = self.slots[idx]
                        .iter()
                        .enumerate()
                        .map(|(si, &ge)| (ge.map_or(0.0, |id| self.ewma[idx][id as usize]), si, ge))
                        .collect();
                    res.sort_by(|a, b| {
                        a.2.is_some()
                            .cmp(&b.2.is_some())
                            .then_with(|| a.0.total_cmp(&b.0))
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    let min_abs = total_remote * self.cfg.min_remote_share;
                    for i in 0..unshadowed.len().min(res.len()) {
                        let (ce, cge) = unshadowed[i];
                        let (ee, si, ege) = res[i];
                        if cooldown_active && ege.is_some() {
                            break;
                        }
                        if ege.is_some() && ce < min_abs {
                            break;
                        }
                        let ok = match ege {
                            None => ce > 0.0,
                            Some(_) => ce >= ee * (1.0 + self.cfg.min_relative_gain),
                        };
                        if !ok || ce - ee <= 0.0 {
                            continue;
                        }
                        let (sr, sn) = native_expert_owner_and_slot(
                            cge,
                            self.cfg.world_size,
                            self.cfg.local_experts,
                            self.cfg.expert_layout,
                        )
                        .unwrap();
                        proposals.push(ShadowExpertSwap {
                            layer,
                            dst_rank: rank,
                            src_rank: sr,
                            src_native_slot: sn,
                            dst_shadow_slot: si,
                            dst_local_moe_slot: self.cfg.local_experts + si,
                            global_expert_id: cge,
                            evicted_global_expert_id: ege,
                            candidate_ewma: ce,
                            evicted_ewma: ee,
                            marginal_ewma_gain: ce - ee,
                            transfer_bytes: self.cfg.expert_bytes,
                            estimated_transfer_us: swap_us,
                        });
                    }
                }
            }
            proposals.sort_by(|a, b| {
                b.marginal_ewma_gain
                    .total_cmp(&a.marginal_ewma_gain)
                    .then_with(|| a.layer.cmp(&b.layer))
                    .then_with(|| a.dst_rank.cmp(&b.dst_rank))
                    .then_with(|| {
                        a.evicted_global_expert_id
                            .is_some()
                            .cmp(&b.evicted_global_expert_id.is_some())
                    })
                    .then_with(|| a.dst_shadow_slot.cmp(&b.dst_shadow_slot))
                    .then_with(|| a.global_expert_id.cmp(&b.global_expert_id))
            });
            proposals.truncate(self.cfg.max_swaps_per_refresh);
            if proposals.is_empty() {
                return ShadowRefreshPlan {
                    epoch: next_epoch,
                    ..ShadowRefreshPlan::default()
                };
            }
            let mut touched: Vec<(usize, usize)> =
                proposals.iter().map(|s| (s.layer, s.dst_rank)).collect();
            touched.sort_unstable();
            touched.dedup();
            let mut patches = Vec::new();
            for (l, r) in touched {
                let mut ns = self.slots[l * self.cfg.world_size + r].clone();
                for s in proposals.iter().filter(|s| s.layer == l && s.dst_rank == r) {
                    ns[s.dst_shadow_slot] = Some(s.global_expert_id);
                }
                let table = build_shadow_expert_table(
                    &ns,
                    r,
                    self.cfg.world_size,
                    self.cfg.local_experts,
                    self.cfg.expert_layout,
                )
                .unwrap();
                patches.push(ShadowTablePatch {
                    layer: l,
                    rank: r,
                    slots: ns,
                    shadow_local_expert_id: table,
                });
            }
            let tb = proposals.iter().fold(0u64, |a, s| a + s.transfer_bytes);
            let tu = proposals
                .iter()
                .fold(0u64, |a, s| a + s.estimated_transfer_us);
            ShadowRefreshPlan {
                epoch: next_epoch,
                swaps: proposals,
                table_patches: patches,
                total_transfer_bytes: tb,
                total_estimated_transfer_us: tu,
            }
        }
        fn commit(&mut self, plan: &ShadowRefreshPlan) {
            for p in &plan.table_patches {
                let idx = p.layer * self.cfg.world_size + p.rank;
                self.slots[idx] = p.slots.clone();
                self.last_swap[idx] = Some(self.windows[idx]);
            }
            self.epoch = plan.epoch;
        }
    }

    let mut rng = 0xfeed_face_cafe_babe_u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };

    for &layout in &[EpExpertLayout::Interleaved, EpExpertLayout::Contiguous] {
        for &(world_size, local_experts, k, max_swaps) in &[
            (4usize, 18usize, 4usize, 3usize),
            (3, 25, 6, 8),
            (2, 33, 8, 1),
        ] {
            let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(k);
            cfg.num_layers = 4;
            cfg.world_size = world_size;
            cfg.local_experts = local_experts;
            cfg.expert_layout = layout;
            cfg.max_swaps_per_refresh = max_swaps;
            cfg.cooldown_windows = 2;
            cfg.min_remote_share = 0.02;
            cfg.min_relative_gain = 0.15;

            // Mix empty, partially occupied, and fully occupied initial shadow banks
            let total = cfg.total_experts().unwrap();
            let mut init = Vec::with_capacity(cfg.num_layers);
            for layer in 0..cfg.num_layers {
                let mut rv = Vec::with_capacity(world_size);
                for rank in 0..world_size {
                    let mut sl = vec![None; k];
                    let fill = if world_size == 1 {
                        0
                    } else {
                        (layer + rank) % (k + 1)
                    };
                    let mut ge = 0u32;
                    let mut pos = 0usize;
                    while pos < fill && (ge as usize) < total {
                        let (ow, _) =
                            native_expert_owner_and_slot(ge, world_size, local_experts, layout)
                                .unwrap();
                        if ow != rank {
                            sl[pos] = Some(ge);
                            pos += 1;
                        }
                        ge += 1;
                    }
                    rv.push(sl);
                }
                init.push(rv);
            }

            let mut fast = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
            let mut oracle = RefController::new(cfg.clone(), &init);
            let mut backend = MockShadowP2pBackend::new(&cfg);
            assert_shadow_mask_invariants(&fast);

            for round in 0..12usize {
                for layer in 0..cfg.num_layers {
                    for rank in 0..world_size {
                        // Deliberately include exact EWMA ties (`r % 12`) and zeros
                        let hist: Vec<u64> = (0..total)
                            .map(|_| {
                                let r = next_u64() >> 40;
                                if r.is_multiple_of(5) {
                                    0
                                } else if r.is_multiple_of(19) {
                                    50 + (r % 8) * 25
                                } else {
                                    (r % 12) * 5
                                }
                            })
                            .collect();
                        let mf = fast.observe_routing_window(layer, rank, &hist).unwrap();
                        let mo = oracle.observe(layer, rank, &hist);
                        assert_eq!(mf, mo, "metrics mismatch layout={layout:?} round={round}");
                        let bidx = layer * world_size + rank;
                        for ge in 0..total {
                            assert_eq!(
                                fast.banks[bidx].ewma[ge].to_bits(),
                                oracle.ewma[bidx][ge].to_bits(),
                                "EWMA bit mismatch layout={layout:?} round={round} ge={ge}"
                            );
                        }
                    }
                }

                let pf = fast.plan_refresh().unwrap();
                let po = oracle.plan();
                assert_eq!(
                    pf, po,
                    "plan mismatch layout={layout:?} ws={world_size} round={round}"
                );

                if !pf.is_empty() {
                    // Exercise Phase-0 quiesce rollback on round 3 to verify shadow_mask restoration!
                    if round == 3
                        && pf
                            .swaps
                            .iter()
                            .any(|s| s.evicted_global_expert_id.is_some())
                    {
                        backend.fail_on_upload_index = Some(backend.table_uploads);
                        assert!(fast.apply_refresh_plan(&pf, &mut backend).is_err());
                        backend.fail_on_upload_index = None;
                        assert_shadow_mask_invariants(&fast);
                    } else {
                        fast.apply_refresh_plan(&pf, &mut backend).unwrap();
                        oracle.commit(&po);
                        assert_shadow_mask_invariants(&fast);
                    }
                }
            }
        }
    }
}

#[test]
fn payload2_prepared_weight_views_discover_b12x_impl_and_dedup_aliased_gscale() {
    // Real Payload-2 packages expose opaque VMM slab names (`device-0001`, ...)
    // in `LoadPlan::allocations` and carry semantic tensor paths in
    // `RankTensorView` (`PreparedWeightCatalog`), including `b12x`'s aliased
    // `a2_gscale = a1_gscale` and `_impl.*` fields.
    let total_slots = 98usize; // 96 native + 2 shadow
    let table_bytes = 384u64 * 4; // 1,536 B
    let slab_va = 0x7f00_0000_0000u64;
    let slab_size = 1u64 << 34; // 16 GiB slab
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![
            ember_core::plan::Allocation {
                name: "device-0001".into(),
                va: slab_va,
                size: slab_size,
                declared: slab_size,
                storage: String::new(),
                extents: 1,
                stored: slab_size,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            },
            ember_core::plan::Allocation {
                name: "peer-0000".into(),
                va: 0x7f80_0000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 1,
                stored: 1 << 20,
                arena: 0,
                memory: ember_core::manifest::Memory::Peer,
            },
        ],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 0,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };

    // Construct 2 layers matching `B12XFP4ExpertWeights` exact per-expert byte geometry.
    let mut views = Vec::new();
    let mut off = 0u64;
    for layer in [0usize, 1usize] {
        let mut push_view = |name: String, bytes: u64, custom_off: Option<u64>| -> u64 {
            let use_off = custom_off.unwrap_or_else(|| {
                let cur = off;
                off += (bytes + 255) & !255;
                cur
            });
            views.push(RankTensorView {
                name,
                group: format!("layers.{layer}"),
                dtype: "uint8".into(),
                bytes,
                storage: TensorStorage::Allocation {
                    allocation: "device-0001".into(),
                    offset: use_off,
                },
                va: Some(ember_core::rank::plan::VaRange::new(
                    slab_va + use_off,
                    bytes,
                )),
            });
            use_off
        };
        push_view(
            format!("weights.layers[{layer}].experts.shadow_local_expert_id"),
            table_bytes,
            None,
        );
        let a1_off = push_view(
            format!("weights.layers[{layer}].experts.experts._impl.a1_gscale"),
            (total_slots * 4) as u64,
            None,
        );
        // Exact alias: `a2_gscale = a1_gscale` in `b12x` planning.py!
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.a2_gscale"),
            (total_slots * 4) as u64,
            Some(a1_off),
        );
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.w1_fp4"),
            (total_slots * 11_796_480) as u64,
            None,
        );
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.w1_blockscale"),
            (total_slots * 737_280) as u64,
            None,
        );
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.w1_alphas"),
            (total_slots * 4) as u64,
            None,
        );
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.w2_fp4"),
            (total_slots * 5_898_240) as u64,
            None,
        );
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.w2_blockscale"),
            (total_slots * 368_640) as u64,
            None,
        );
        push_view(
            format!("weights.layers[{layer}].experts.experts._impl.w2_alphas"),
            (total_slots * 4) as u64,
            None,
        );
    }

    let contract = EpShadowContract::new(2, EpShadowSelection::RouterCorrectionBias, None)
        .expect("valid shadow contract");

    // Legacy plan-only scan still reports StaticOnly on opaque slab names.
    assert!(matches!(
        discover_shadow_rank_bindings_from_plan(&plan, 0, 4, 0x10, 0x20, contract).unwrap(),
        ShadowRankDiscovery::StaticOnly(_)
    ));

    // Payload-2 view-aware discovery succeeds, deduplicates aliased a1/a2_gscale
    // (7 distinct planes instead of 8), and computes exact DSV4.1 MXFP4 bytes/expert.
    let ShadowRankDiscovery::AdaptiveReady(reg) =
        discover_shadow_rank_bindings(&plan, Some(&views), 0, 4, 0x10, 0x20, contract).unwrap()
    else {
        panic!("expected AdaptiveReady for Payload-2 B12XFP4ExpertWeights views");
    };
    assert_eq!(reg.bindings.len(), 2);
    assert_eq!(reg.total_experts, 384);
    assert_eq!(reg.local_experts, 96);
    assert_eq!(reg.shadow_slots_per_rank, 2);
    assert_eq!(reg.planes_per_layer, 7);
    assert_eq!(reg.bytes_per_expert_layer, 18_800_652);

    // Verify shared 4-byte scalar `a1_gscale` is also skipped cleanly without breaking discovery.
    let mut scalar_views = views.clone();
    for v in &mut scalar_views {
        if v.name.ends_with("gscale") {
            v.bytes = 4;
        }
    }
    let ShadowRankDiscovery::AdaptiveReady(reg_scalar) =
        discover_shadow_rank_bindings(&plan, Some(&scalar_views), 0, 4, 0x10, 0x20, contract)
            .unwrap()
    else {
        panic!("expected AdaptiveReady with shared 4B scalar gscale");
    };
    assert_eq!(reg_scalar.planes_per_layer, 6);
    assert_eq!(reg_scalar.bytes_per_expert_layer, 18_800_648);

    // Check exact VRAM accounting helper for 40 layers, and verify unknown
    // weight-plane sizes (`bytes_per_expert_layer == 0`) return 0 rather than
    // misreporting only the ~60 KiB lookup tables.
    let vram = compute_shadow_vram_bytes_per_rank(40, 4, 96, 40 * 2, 18_800_652);
    assert_eq!(vram, 40 * (2 * 18_800_652 + 384 * 4));
    assert_eq!(compute_shadow_vram_bytes_per_rank(40, 4, 96, 40 * 2, 0), 0);
}

#[test]
fn oracle_topk_remote_deflected_bps_distinguishes_skew_from_selection() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.world_size = 4;
    cfg.local_experts = 4; // 16 total experts
    cfg.expert_layout = EpExpertLayout::Interleaved;

    // Rank 0 owns native {0, 4, 8, 12}. Static shadow slots hold {1, 2} (cold!).
    let mut init = vec![vec![vec![None; 2]; 4]; 1];
    init[0][0] = vec![Some(1), Some(2)];
    let mut ctrl = ShadowEplbController::new(cfg, Some(&init)).unwrap();
    assert_eq!(ctrl.populated_slot_counts(), (2, 8));

    // Actual traffic sends 400 each to remote experts {3, 5}, 100 to native {0},
    // and 100 each to cold {1, 2}. Total remote = 1000; static hits = 200 (2000 bps);
    // oracle top-2 hits = 400 + 400 = 800 (8000 bps)!
    let mut counts = vec![0u64; 16];
    counts[0] = 100; // native
    counts[1] = 100; // shadowed remote
    counts[2] = 100; // shadowed remote
    counts[3] = 400; // unshadowed hot remote
    counts[5] = 400; // unshadowed hot remote
    let m = ctrl.observe_routing_window(0, 0, &counts).unwrap();
    assert_eq!(m.remote_routed_tokens, 1000);
    assert_eq!(m.shadow_hit_tokens, 200);
    assert_eq!(m.remote_deflected_bps, 2000);
    assert_eq!(ctrl.oracle_topk_remote_deflected_bps(), 8000);
}

#[test]
fn health_snapshot_oracle_cache_invalidates_on_observe_and_reset() {
    let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
    cfg.num_layers = 1;
    cfg.world_size = 4;
    cfg.local_experts = 4;
    cfg.expert_layout = EpExpertLayout::Interleaved;
    let mut ctrl = ShadowEplbController::new(cfg, None).unwrap();
    let initial = ctrl.health_snapshot(1, 4096, None);
    assert_eq!(initial.routing.oracle_topk_remote_deflected_bps, 0);

    // All three experts are remote to rank 0. Top two cover 800/1000.
    let mut counts = [0u64; 16];
    counts[1] = 500;
    counts[3] = 300;
    counts[5] = 200;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let first = ctrl.health_snapshot(1, 4096, None);
    assert_eq!(first.routing.oracle_topk_remote_deflected_bps, 8_000);
    assert_eq!(first.routing.oracle_curve.uniform_bps[0], 5_000);
    assert_eq!(ctrl.health_snapshot(1, 4096, None), first);

    // A second observation changes the leader and cumulative denominator.
    counts.fill(0);
    counts[5] = 1_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let updated = ctrl.health_snapshot(1, 4096, None);
    assert_eq!(updated.routing.oracle_topk_remote_deflected_bps, 8_500);
    assert_eq!(updated.routing.oracle_curve.uniform_bps[0], 6_000);

    ctrl.reset_rank_observations(0);
    let reset = ctrl.health_snapshot(1, 4096, None);
    assert_eq!(reset.routing.oracle_topk_remote_deflected_bps, 0);
    assert_eq!(reset.routing.oracle_curve, initial.routing.oracle_curve);
    assert!(reset.elastic_active_k_layer_alloc.is_empty());
}

#[test]
fn discover_shadow_rank_bindings_supports_signed_csf_6plane_and_fails_closed_otherwise() {
    use ember_core::manifest::Memory;
    use ember_core::plan::Allocation;

    // Exact DSV4.1 c146354 reference geometry: hidden=5120, inter=2304,
    // local=96, K_l=8 -> 104 logical experts, C=256.
    let total_slots = 104usize;
    let w1_bytes = (total_slots * 2304 * 5120) as u64;
    let w2_bytes = (total_slots * 5120 * 1152) as u64;
    let csf_w13_bytes = 10_552_864u64;
    let csf_w2_bytes = 5_569_808u64;
    let slab_size = 0x1_0000_0000u64; // 4 GiB
    let slab_va = 0x10_0000_0000u64;

    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-0000".into(),
            va: slab_va,
            size: slab_size,
            declared: slab_size,
            storage: String::new(),
            extents: 1,
            stored: slab_size,
            arena: 0,
            memory: Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 0,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };

    let mk_view = |name: &str, offset: u64, bytes: u64| RankTensorView {
        name: name.into(),
        group: "layers.0".into(),
        dtype: "uint8".into(),
        bytes,
        storage: TensorStorage::Allocation {
            allocation: "device-0000".into(),
            offset,
        },
        va: Some(ember_core::rank::plan::VaRange::new(
            slab_va + offset,
            bytes,
        )),
    };
    let base_views = |w13_sz: u64, include_w2: bool| {
        let mut off = 0u64;
        let mut v = Vec::new();
        v.push(mk_view(
            "weights.layers[0].experts.shadow_local_expert_id",
            off,
            384 * 4,
        ));
        off += 0x1_0000;
        v.push(mk_view(
            "weights.layers[0].experts.experts._impl.w1_fp4",
            off,
            w1_bytes,
        ));
        off += w1_bytes + 0x1_0000;
        v.push(mk_view(
            "weights.layers[0].experts.experts._impl.w2_fp4",
            off,
            w2_bytes,
        ));
        off += w2_bytes + 0x1_0000;
        v.push(mk_view(
            "weights.layers[0].experts.experts._impl.nvfp4_csf.first.scales.storage",
            off,
            w13_sz,
        ));
        off += w13_sz + 0x1_0000;
        if include_w2 {
            v.push(mk_view(
                "weights.layers[0].experts.experts._impl.nvfp4_csf.second.scales.storage",
                off,
                csf_w2_bytes,
            ));
        }
        v
    };

    let mut layers = [0u8; 40];
    let mut cap_w13 = [0u32; 40];
    let mut cap_w2 = [0u32; 40];
    layers[0] = 8;
    cap_w13[0] = 256;
    cap_w2[0] = 256;
    let signed_csf = EpShadowContract::new(8, EpShadowSelection::Profile, Some([0xef; 32]))
        .unwrap()
        .with_layer_experts(layers)
        .unwrap()
        .with_csf_record_capacities(cap_w13, cap_w2)
        .unwrap();

    // 1. Complete signed CSF contract + matching DSV4.1 tensors -> AdaptiveReady
    //    with 2 fixed weight planes + 2 CSF storage planes (= 4 planes, 14 P2P ops + 2 rebases).
    let views = base_views(csf_w13_bytes, true);
    let mut regs = Vec::new();
    for rank in 0..4usize {
        let disc = discover_shadow_rank_bindings(
            &plan,
            Some(&views),
            rank,
            4,
            0x100 + rank as u64,
            0x200 + rank as u64,
            signed_csf,
        )
        .unwrap();
        let ShadowRankDiscovery::AdaptiveReady(reg) = disc else {
            panic!("expected AdaptiveReady for signed CSF package, got {disc:?}");
        };
        assert_eq!(reg.planes_per_layer, 4);
        assert_eq!(reg.bindings[0].planes.len(), 2);
        assert_eq!(reg.bindings[0].csf_planes.len(), 2);
        assert_eq!(
            reg.bindings[0].csf_planes[0].layout.values_offset,
            10_499_616
        );
        assert_eq!(
            reg.bindings[0].csf_planes[1].layout.values_offset,
            5_543_184
        );
        regs.push(reg);
    }
    let mut par = ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap();
    par.ep_shadow = Some(signed_csf);
    let cfg = ShadowEplbConfig::from_parallelism(&par, 1, 96)
        .unwrap()
        .unwrap();
    let all_bindings: Vec<ShadowLayerRankBinding> =
        regs.into_iter().flat_map(|r| r.bindings).collect();
    let table = ShadowRankMemoryTable::new(&cfg, all_bindings).unwrap();
    let swap = ShadowExpertSwap {
        layer: 0,
        dst_rank: 0,
        dst_shadow_slot: 0,
        dst_local_moe_slot: 96,
        global_expert_id: 13,
        src_rank: 1,
        src_native_slot: 3,
        evicted_global_expert_id: None,
        candidate_ewma: 100.0,
        evicted_ewma: 0.0,
        marginal_ewma_gain: 100.0,
        transfer_bytes: 18_800_656,
        estimated_transfer_us: 700,
    };
    let (ops, rebases) = table.resolve_swap_ops(&swap).unwrap();
    assert_eq!(ops.len(), 2 + 6 + 6);
    assert_eq!(rebases.len(), 2);
    assert_eq!(rebases[0].bytes, 184);
    assert_eq!(rebases[0].delta_records, (96 - 3) * 512);
    assert_eq!(rebases[1].bytes, 92);
    assert_eq!(rebases[1].delta_records, (96 - 3) * 256);

    // 2. Without signed CSF record capacities and without a device reader -> fail closed to StaticOnly.
    let unsigned_csf = EpShadowContract::new(8, EpShadowSelection::Profile, Some([0xef; 32]))
        .unwrap()
        .with_layer_experts(layers)
        .unwrap();
    assert!(matches!(
        discover_shadow_rank_bindings(&plan, Some(&views), 0, 4, 0x100, 0x200, unsigned_csf)
            .unwrap(),
        ShadowRankDiscovery::StaticOnly(_)
    ));

    // 2b. Without manifest CSF record capacities, a device reader over signed
    //     on-device CSF headers + fixed-stride page_bases recovers exact layouts
    //     and returns AdaptiveReady (unlocking v0.4.0 live P2P CSF swaps without re-export),
    //     while variable-stride/tampered page_bases still fails closed to StaticOnly.
    {
        use super::super::shadow_csf::CsfStorageLayout;
        let w13_layout = CsfStorageLayout::compute(total_slots, 2, 2304, 160, 256).unwrap();
        let w2_layout = CsfStorageLayout::compute(total_slots, 1, 5120, 72, 256).unwrap();
        let w13_va = views[3].va.unwrap().base;
        let w2_va = views[4].va.unwrap().base;

        let make_reader = |bad_w2_slot1: Option<u32>| {
            move |va: u64, dst: &mut [u8]| -> Result<()> {
                let mut serve = |base: u64, layout: &CsfStorageLayout, override_s1: Option<u32>| {
                    if va == base && dst.len() == 8 {
                        dst.copy_from_slice(&(layout.values_offset as u64).to_le_bytes());
                        return Some(());
                    }
                    let slot_bytes = layout.page_bases_expert_bytes / layout.sections;
                    if dst.len() == 4 {
                        for (idx, val) in [
                            (0usize, 0u32),
                            (1usize, override_s1.unwrap_or(layout.record_capacity as u32)),
                            (
                                layout.num_slots - 1,
                                ((layout.num_slots - 1) * layout.record_capacity) as u32,
                            ),
                        ] {
                            let target =
                                base + (layout.page_bases_offset + idx * slot_bytes) as u64;
                            if va == target {
                                dst.copy_from_slice(&val.to_le_bytes());
                                return Some(());
                            }
                        }
                    }
                    None
                };
                if serve(w13_va, &w13_layout, None).is_some()
                    || serve(w2_va, &w2_layout, bad_w2_slot1).is_some()
                {
                    Ok(())
                } else {
                    anyhow::bail!("unexpected device read at {va:#x} ({} B)", dst.len())
                }
            }
        };

        let mut good_reader = make_reader(None);
        let inferred = discover_shadow_rank_bindings_with_csf_reader(
            &plan,
            Some(&views),
            0,
            4,
            0x100,
            0x200,
            unsigned_csf,
            Some(&mut good_reader),
        )
        .unwrap();
        let ShadowRankDiscovery::AdaptiveReady(reg) = inferred else {
            panic!("expected AdaptiveReady via signed CSF header inference, got {inferred:?}");
        };
        assert_eq!(reg.planes_per_layer, 4);
        assert_eq!(reg.bindings[0].csf_planes.len(), 2);
        assert_eq!(reg.bindings[0].csf_planes[0].layout, w13_layout);
        assert_eq!(reg.bindings[0].csf_planes[1].layout, w2_layout);

        // Variable-stride / tampered page_bases[1, 0] MUST fail closed to StaticOnly.
        let mut bad_reader = make_reader(Some(173));
        let rejected = discover_shadow_rank_bindings_with_csf_reader(
            &plan,
            Some(&views),
            0,
            4,
            0x100,
            0x200,
            unsigned_csf,
            Some(&mut bad_reader),
        )
        .unwrap();
        assert!(
            matches!(rejected, ShadowRankDiscovery::StaticOnly(ref r) if r.contains("page_bases")),
            "variable-stride CSF page_bases must fail closed, got {rejected:?}"
        );
    }

    // 3. Truncated W13 CSF storage -> fail closed to StaticOnly.
    let trunc_views = base_views(csf_w13_bytes - 16, true);
    assert!(matches!(
        discover_shadow_rank_bindings(&plan, Some(&trunc_views), 0, 4, 0x100, 0x200, signed_csf)
            .unwrap(),
        ShadowRankDiscovery::StaticOnly(_)
    ));

    // 4. Missing W2 CSF storage -> fail closed to StaticOnly.
    let half_views = base_views(csf_w13_bytes, false);
    assert!(matches!(
        discover_shadow_rank_bindings(&plan, Some(&half_views), 0, 4, 0x100, 0x200, signed_csf)
            .unwrap(),
        ShadowRankDiscovery::StaticOnly(_)
    ));

    // 5. Scratch `nvfp4_csf.first.scales.active` present -> fail closed to StaticOnly.
    let mut scratch_views = base_views(csf_w13_bytes, true);
    scratch_views.push(mk_view(
        "weights.layers[0].experts.experts._impl.nvfp4_csf.first.scales.active",
        0xF000_0000,
        4096,
    ));
    assert!(matches!(
        discover_shadow_rank_bindings(&plan, Some(&scratch_views), 0, 4, 0x100, 0x200, signed_csf)
            .unwrap(),
        ShadowRankDiscovery::StaticOnly(_)
    ));
}

mod empty_slot_tests;
mod wave2_tests;
