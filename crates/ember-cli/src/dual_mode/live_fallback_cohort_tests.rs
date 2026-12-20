use std::sync::Arc;

use super::*;
use crate::dual_mode::DualModePolicy;

fn mk_lane(
    lane_id: u64,
    owner_rank: usize,
    slot: usize,
    consumed_tokens: usize,
    is_prefill: bool,
) -> DualModeLaneReport {
    let page_tokens = crate::dual_mode::DEFAULT_PAGE_TOKENS;
    let whole_blocks = consumed_tokens / page_tokens;
    let needed_pages = consumed_tokens.div_ceil(page_tokens);
    let digests: Vec<BlockDigest> = (0..whole_blocks)
        .map(|b| {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&lane_id.to_le_bytes());
            d[8..].copy_from_slice(&(b as u64).to_le_bytes());
            d
        })
        .collect();
    DualModeLaneReport {
        lane_id,
        owner_rank,
        slot,
        narrow_slot: None,
        generation: (lane_id & 0xffff) as i64,
        consumed_tokens,
        pending_token: Some(42),
        penalties_active: false,
        sampling: Some(ember_core::stage::Sampling::default()),
        budget: 16,
        eos_count: 1,
        grammar_mask: None,
        is_prefill,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: false,
        is_spec_ready: !is_prefill,
        is_dense_ready: false,
        spec_ceiling: 8,
        width_one: false,
        mask: None,
        block_digests: Arc::from(digests.into_boxed_slice()),
        page_ids: (0..needed_pages as u32)
            .map(|p| (owner_rank as u32) * 100 + p)
            .collect(),
    }
}

fn reports(
    dm: &Arc<DualModeWorldState>,
    lanes_by_rank: [Vec<DualModeLaneReport>; 4],
    menu: Arc<NarrowGraphMenu>,
) -> Vec<DualModeRankReport> {
    lanes_by_rank
        .into_iter()
        .enumerate()
        .map(|(rank, lanes)| DualModeRankReport {
            generation: 1,
            world_step: 1,
            rank,
            active_pages: lanes.iter().map(|lane| lane.page_ids.len()).sum(),
            owned_lane_count: lanes.len(),
            lanes,
            free_pages: 4_096,
            pages_per_rank: 8_192,
            page_tokens: crate::dual_mode::DEFAULT_PAGE_TOKENS,
            lookahead_tokens: 1,
            slot_capacity: 64,
            continuous: true,
            narrow_menu: Arc::clone(&menu),
            dual_mode: Some(Arc::clone(dm)),
            ..Default::default()
        })
        .collect()
}

#[test]
fn narrow_width_one_and_dense_fallback_truncate_cohort_to_graph_batch_capacity() {
    let policy = DualModePolicy::for_narrow_lanes(4, 8);
    let dm = Arc::new(DualModeWorldState::new(policy));

    // Three width-one speculative lanes, but the widest declared width-one
    // graph covers only two lanes. The decision must launch the largest
    // serving subset instead of an oversized cohort on a smaller graph.
    let mut spec_lanes: [Vec<DualModeLaneReport>; 4] = Default::default();
    for slot in 0..3usize {
        let rank = slot % 4;
        let mut lane = mk_lane(
            dual_mode_lane_id(rank, (slot + 1) as u64),
            rank,
            slot,
            256,
            false,
        );
        lane.narrow_slot = Some(slot);
        lane.mirrored_on_peers = true;
        lane.is_spec_ready = true;
        lane.width_one = true;
        lane.spec_ceiling = 1;
        spec_lanes[rank].push(lane);
    }
    let width1_menu = Arc::new(NarrowGraphMenu {
        width1_graphs: vec![(2, "narrow-speculative2x1".to_string())],
        ..Default::default()
    });
    let spec_reports = reports(&dm, spec_lanes, width1_menu);
    match decide_dual_mode_step(&spec_reports) {
        DualModeStepDecision::NarrowSpeculative {
            proposal_graph: None,
            verify_graph,
            cohort,
            total_rows,
            ..
        } => {
            assert_eq!(verify_graph, "narrow-speculative2x1");
            assert_eq!(cohort.len(), 2);
            assert_eq!(total_rows, 2);
            assert_eq!(
                cohort
                    .iter()
                    .map(|slot| slot.narrow_slot)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
        }
        other => panic!(
            "expected truncated NarrowSpeculative cohort on width-one fallback, got {other:?}"
        ),
    }

    // Three dense-ready lanes, but the widest declared dense graph covers
    // only two lanes.
    let mut dense_lanes: [Vec<DualModeLaneReport>; 4] = Default::default();
    for slot in 0..3usize {
        let rank = slot % 4;
        let mut lane = mk_lane(
            dual_mode_lane_id(rank, (slot + 1) as u64),
            rank,
            slot,
            256,
            false,
        );
        lane.narrow_slot = Some(slot);
        lane.mirrored_on_peers = true;
        lane.is_spec_ready = false;
        lane.is_dense_ready = true;
        dense_lanes[rank].push(lane);
    }
    let dense_menu = Arc::new(NarrowGraphMenu {
        dense_graphs: vec![(2, "narrow-decode2".to_string())],
        ..Default::default()
    });
    let dense_reports = reports(&dm, dense_lanes, dense_menu);
    match decide_dual_mode_step(&dense_reports) {
        DualModeStepDecision::NarrowDecode { graph, cohort, .. } => {
            assert_eq!(graph, "narrow-decode2");
            assert_eq!(cohort.len(), 2);
            assert_eq!(
                cohort
                    .iter()
                    .map(|slot| slot.narrow_slot)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
        }
        other => panic!("expected truncated NarrowDecode cohort on dense fallback, got {other:?}"),
    }
}
