use super::*;
use crate::dual_mode::shadow_csf::{CsfProjection, CsfStorageLayout, ShadowCsfPlaneSpan};
use ember_core::{
    EpCodec, EpExpertLayout, EpShadowContract, EpShadowSelection, ParallelismContract,
};

fn binding(
    layer: usize,
    local_experts: usize,
    shadow_slots: usize,
    cap: u32,
) -> ShadowLayerRankBinding {
    let logical = local_experts + shadow_slots;
    let w13 = CsfStorageLayout::compute(logical, 2, 64, 8, cap as usize).unwrap();
    let w2 = CsfStorageLayout::compute(logical, 1, 64, 8, cap as usize).unwrap();
    ShadowLayerRankBinding {
        layer,
        rank: 0,
        ctx: 1,
        stream: 2,
        planes: vec![ShadowExpertPlaneSpan {
            base_va: 0x1000_0000,
            expert_stride_bytes: 512,
            num_slots: logical,
        }],
        csf_planes: vec![
            ShadowCsfPlaneSpan {
                projection: CsfProjection::W13,
                base_va: 0x2000_0000,
                layout: w13,
                host_native_page_bases: None,
            },
            ShadowCsfPlaneSpan {
                projection: CsfProjection::W2,
                base_va: 0x3000_0000,
                layout: w2,
                host_native_page_bases: None,
            },
        ],
        shadow_table_va: 0x4000_0000,
        shadow_table_bytes: 384 * 4,
    }
}

pub(super) fn elastic_csf_contract() -> ParallelismContract {
    let mut layers = [0u8; 40];
    layers[0] = 4;
    layers[2] = 8;
    layers[39] = 1;
    let mut w13 = [0u32; 40];
    let mut w2 = [0u32; 40];
    w13[0] = 16;
    w2[0] = 16;
    w13[2] = 32;
    w2[2] = 32;
    w13[39] = 16;
    w2[39] = 16;
    let shadow = EpShadowContract::new(8, EpShadowSelection::Profile, Some([0x11; 32]))
        .unwrap()
        .with_layer_experts(layers)
        .unwrap()
        .with_csf_record_capacities(w13, w2)
        .unwrap();
    ParallelismContract::dp_ep(
        4,
        EpCodec::Mxfp8,
        EpCodec::Bf16,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_ep_shadow(Some(shadow))
    .unwrap()
}

#[test]
fn elastic_csf_binding_bytes_follow_each_layers_record_capacity() {
    let low = binding(0, 96, 4, 16);
    let high = binding(1, 96, 8, 32);
    let low_csf = low.csf_planes[0].layout.bytes_per_logical_expert()
        + low.csf_planes[1].layout.bytes_per_logical_expert();
    let high_csf = high.csf_planes[0].layout.bytes_per_logical_expert()
        + high.csf_planes[1].layout.bytes_per_logical_expert();
    assert_eq!(low.bytes_per_expert(), 512 + low_csf);
    assert_eq!(high.bytes_per_expert(), 512 + high_csf);
    assert!(high.bytes_per_expert() > low.bytes_per_expert());

    let reg = ShadowRankRegistration {
        rank: 0,
        world_size: 4,
        total_experts: 384,
        local_experts: 96,
        shadow_slots_per_rank: 8,
        model_layer_ids: vec![0, 2],
        planes_per_layer: 3,
        bytes_per_expert_layer: low.bytes_per_expert(),
        bindings: vec![low.clone(), high.clone()],
        initial_slots: None,
    };
    assert_eq!(
        reg.layer_bytes_per_expert().as_ref(),
        &[low.bytes_per_expert(), high.bytes_per_expert()]
    );
    let per_layer_vram = 4 * low.bytes_per_expert() + 8 * high.bytes_per_expert() + 2 * 384 * 4;
    assert_eq!(reg.shadow_vram_bytes_per_rank(), per_layer_vram);
    let first_layer_only = (4 + 8) * low.bytes_per_expert() + 2 * 384 * 4;
    assert_ne!(reg.shadow_vram_bytes_per_rank(), first_layer_only);
}

#[test]
fn elastic_csf_config_uses_per_layer_bytes_for_vram_and_swap_estimates() {
    let par = elastic_csf_contract();
    let mut cfg = ShadowEplbConfig::from_parallelism(&par, 3, 96)
        .unwrap()
        .unwrap();
    assert_eq!(cfg.slots_for_layer(0), 4);
    assert_eq!(cfg.slots_for_layer(1), 8);
    assert_eq!(cfg.slots_for_layer(2), 1);
    let bytes = [1_000u64, 2_000, 3_000];
    cfg.set_layer_expert_bytes(bytes.to_vec().into_boxed_slice())
        .unwrap();
    assert_eq!(cfg.expert_bytes_for_layer(0), 1_000);
    assert_eq!(cfg.expert_bytes_for_layer(1), 2_000);
    assert_eq!(cfg.expert_bytes_for_layer(2), 3_000);
    // At the default 27 GB/s, both small transfers round up to one microsecond.
    assert_eq!(cfg.estimated_swap_us_for_layer(0), 1);
    assert_eq!(cfg.estimated_swap_us_for_layer(1), 1);
    cfg.pcie_p2p_bandwidth_bps = 1_000_000_000;
    assert_eq!(cfg.estimated_swap_us_for_layer(0), 1);
    assert_eq!(cfg.estimated_swap_us_for_layer(1), 2);

    let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
    let snap = ctrl.health_snapshot(4, 1_000, None);
    let expected = 4 * 1_000 + 8 * 2_000 + 3_000 + 3 * 4 * 96 * 4;
    assert_eq!(snap.shadow_vram_bytes_per_rank, expected);

    let mut counts = vec![0u64; 384];
    counts[1] = 1_000;
    ctrl.observe_routing_window(0, 0, &counts).unwrap();
    let mut counts_l1 = vec![0u64; 384];
    counts_l1[1] = 2_000;
    ctrl.observe_routing_window(1, 0, &counts_l1).unwrap();
    let plan = ctrl.plan_refresh().unwrap();
    let swap0 = plan.swaps.iter().find(|s| s.layer == 0).unwrap();
    assert_eq!(swap0.transfer_bytes, 1_000);
    assert_eq!(
        swap0.estimated_transfer_us,
        cfg.estimated_swap_us_for_layer(0)
    );
    let swap1 = plan.swaps.iter().find(|s| s.layer == 1).unwrap();
    assert_eq!(swap1.transfer_bytes, 2_000);
    assert_eq!(
        swap1.estimated_transfer_us,
        cfg.estimated_swap_us_for_layer(1)
    );
    assert_eq!(plan.total_transfer_bytes, 3_000);
    assert_eq!(plan.total_estimated_transfer_us, 3);
}
