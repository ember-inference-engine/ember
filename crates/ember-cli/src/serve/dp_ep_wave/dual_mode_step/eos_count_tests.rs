//! Tests for `lane_device_eos_count` and `CommitWideToNarrow` `min_tokens`
//! alignment across owner and follower ranks.

use super::*;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::DualModePolicy;
use ember_core::mtp::{EosPolicy, Lane, Limits};

#[test]
fn lane_device_eos_count_respects_generated_tokens_for_mtp_and_dense_lanes() {
    let make_mtp_lane = |min_tokens: usize, ignore_eos: bool, generated: usize| {
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        let limits = Limits {
            max_new_tokens: 64,
            context_tokens: 4096,
            eos_ids: vec![1, 2],
            eos: EosPolicy::new(ignore_eos, min_tokens),
            lag_tokens: Some(0),
            vocab: 129_280,
        };
        let lane = Lane::from_planning_state(
            7,
            16,
            16 + generated,
            generated,
            generated,
            Some(5),
            None,
            false,
            Vec::new(),
            Some(16),
        );
        live.mtp = Some(crate::mtp_serve::ServingLane {
            lane,
            limits,
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            forecast: Default::default(),
            survival: Default::default(),
        });
        live
    };

    // MTP lane: suppressed strictly while `min_tokens > sidecar.lane.generated`,
    // invariant across `rebase_sidecar_after_restore`.
    for (min_tokens, ignore_eos, generated, expected) in [
        (0, false, 0, 2),
        (10, false, 9, 0),
        (10, false, 10, 2),
        (10, false, 15, 2),
        (10, true, 15, 0),
        (0, true, 15, 0),
    ] {
        let mut live = make_mtp_lane(min_tokens, ignore_eos, generated);
        assert_eq!(
            lane_device_eos_count(&live, 2),
            expected,
            "pre-rebase MTP (min_tokens={min_tokens}, ignore_eos={ignore_eos}, generated={generated})"
        );
        let sidecar = live.mtp.as_mut().expect("mtp sidecar");
        rebase_sidecar_after_restore(sidecar, 64usize.saturating_sub(generated), 8);
        assert_eq!(
            lane_device_eos_count(&live, 2),
            expected,
            "post-rebase MTP (min_tokens={min_tokens}, ignore_eos={ignore_eos}, generated={generated})"
        );
    }

    // Dense lane: cumulative `lane.eos.min_tokens > lane.generated`.
    for (min_tokens, ignore_eos, generated, expected) in [
        (0, false, 0, 2),
        (20, false, 12, 0),
        (20, false, 20, 2),
        (20, false, 25, 2),
        (20, true, 25, 0),
    ] {
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.eos = EosPolicy::new(ignore_eos, min_tokens);
        live.generated = generated;
        assert_eq!(lane_device_eos_count(&live, 2), expected);
    }
}

#[test]
fn commit_wide_to_narrow_keeps_mtp_and_dense_eos_count_aligned_across_ranks_with_min_tokens() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP2-EP2 contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("narrow lanes");
    world
        .install_parallelism(contract)
        .expect("install DP-EP parallelism");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mtp_uid = 901u64;
    let dense_uid = 902u64;
    let mtp_id = dual_mode_lane_id(0, mtp_uid);
    let dense_id = dual_mode_lane_id(0, dense_uid);
    let old_gen = 77i64;
    let restored_gen = dm.alloc_slot_epoch(0, old_gen);
    let restored_gen_dense = dm.alloc_slot_epoch(1, old_gen);

    let snaps = vec![
        crate::dual_mode::WideLaneSnapshot {
            lane_id: mtp_id,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 28,
            pending_token: Some(99),
            penalties_active: false,
            block_digests: vec![[0xaa; 16]],
            page_ids: vec![1, 2],
        },
        crate::dual_mode::WideLaneSnapshot {
            lane_id: dense_id,
            owner_rank: 0,
            owner_slot: 1,
            consumed_tokens: 28,
            pending_token: Some(44),
            penalties_active: false,
            block_digests: vec![[0xbb; 16]],
            page_ids: vec![3, 4],
        },
    ];
    let geom = crate::dual_mode::TransferGeometry {
        page_tokens: 16,
        ..Default::default()
    };
    let empty_cache = vec![BTreeSet::new(); 2];
    let plan = crate::dual_mode::plan_wide_to_narrow(&snaps, 2, &empty_cache, &[64; 2], 8, geom)
        .expect("plan");

    let live_commits = vec![
        LiveCommitLane {
            lane_id: mtp_id,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 28,
            pending_token: Some(99),
            penalties_active: false,
            block_digests: Arc::from([[0xaa; 16]]),
            page_ids: vec![1, 2],
        },
        LiveCommitLane {
            lane_id: dense_id,
            owner_rank: 0,
            owner_slot: 1,
            consumed_tokens: 28,
            pending_token: Some(44),
            penalties_active: false,
            block_digests: Arc::from([[0xbb; 16]]),
            page_ids: vec![3, 4],
        },
    ];

    let make_serving = |rank: usize, world: &Arc<crate::rank_group::RankWorld>| {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            rank,
            world,
        );
        s.generation = 1;
        s.max_batch = 8;
        s.state_block_rows = 1;
        s.slot_lo = 9;
        s.slot_hi = 16;
        s.snapshot_row_lo = 9;
        s.page_tokens = 16;
        s.eos = vec![1];
        for (name, kind) in [
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            ("restore1", crate::contract_stage::kind::RESTORE),
        ] {
            s.contracts.model.graphs.push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
        }
        s
    };

    let (meta_tx, meta_rx) = std::sync::mpsc::channel();
    let (
        (report_mtp_eos, report_dense_eos, owner_mtp_eos, owner_dense_eos, owner_dense_min_tokens),
        (mirror_mtp_eos, mirror_dense_eos),
    ) = std::thread::scope(|scope| {
        let (world0, dm0, plan0, commits0, make0) =
            (&world, &dm, &plan, &live_commits, &make_serving);
        let h0 = scope.spawn(move || {
            let mut s0 = make0(0, world0);
            let mut e0 = DualModeEpochState::new(Arc::clone(dm0), NarrowGraphMenu::default());

            // MTP lane: `min_tokens = 10 <= generated = 12` (window already satisfied).
            let (conn0, _c0) = crate::serve::tests::deferred_pair();
            let mut live_mtp = crate::serve::tests::test_live(conn0);
            live_mtp.lane_uid = mtp_uid;
            live_mtp.slot = 0;
            live_mtp.state_slot = s0.live_state_slot(0);
            live_mtp.resume.generation = old_gen;
            live_mtp.ids = Arc::new((0..16u32).collect());
            live_mtp.budget = 64;
            live_mtp.pages = vec![1, 2];
            live_mtp.generated = 12;
            live_mtp.pending = 99;
            live_mtp.eos = EosPolicy::new(false, 10);
            live_mtp.mtp = Some(crate::mtp_serve::ServingLane {
                lane: Lane::from_planning_state(
                    old_gen,
                    16,
                    28,
                    12,
                    12,
                    Some(99),
                    None,
                    false,
                    Vec::new(),
                    Some(16),
                ),
                limits: Limits {
                    max_new_tokens: 64,
                    context_tokens: 4096,
                    eos_ids: vec![1],
                    eos: EosPolicy::new(false, 10),
                    lag_tokens: Some(0),
                    vocab: 129_280,
                },
                host_stop: false,
                host_stopped: false,
                skipped: 0,
                force_width_one: false,
                ledger_committed: false,
                acceptance: Default::default(),
                forecast: Default::default(),
                survival: Default::default(),
            });

            // Dense lane: `generated = 12 < min_tokens = 20 <= 2 * generated = 24`.
            let (conn1, _c1) = crate::serve::tests::deferred_pair();
            let mut live_dense = crate::serve::tests::test_live(conn1);
            live_dense.lane_uid = dense_uid;
            live_dense.slot = 1;
            live_dense.state_slot = s0.live_state_slot(1);
            live_dense.resume.generation = old_gen;
            live_dense.ids = Arc::new((0..16u32).collect());
            live_dense.budget = 64;
            live_dense.pages = vec![3, 4];
            live_dense.generated = 12;
            live_dense.pending = 44;
            live_dense.eos = EosPolicy::new(false, 20);

            let report_mtp_eos = lane_device_eos_count(&live_mtp, s0.eos.len());
            let report_dense_eos = lane_device_eos_count(&live_dense, s0.eos.len());
            let metas = vec![
                NarrowSamplerMeta {
                    lane_id: mtp_id,
                    generation: restored_gen,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: lane_remaining_budget(&live_mtp),
                    eos_count: report_mtp_eos,
                    grammar_mask: None,
                },
                NarrowSamplerMeta {
                    lane_id: dense_id,
                    generation: restored_gen_dense,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: lane_remaining_budget(&live_dense),
                    eos_count: report_dense_eos,
                    grammar_mask: None,
                },
            ];
            meta_tx.send(metas.clone()).expect("send metas to rank 1");

            let mut lives0 = vec![live_mtp, live_dense];
            s0.commit_rank_phase2(&mut e0, None, plan0, commits0, &metas, &mut lives0)
                .expect("rank 0 phase2");
            let mtp_eos = lane_device_eos_count(&lives0[0], s0.eos.len());
            let dense_eos = lane_device_eos_count(&lives0[1], s0.eos.len());
            let dense_min = lives0[1].eos.min_tokens;
            assert_eq!(
                lives0[0]
                    .mtp
                    .as_ref()
                    .expect("mtp sidecar")
                    .limits
                    .eos
                    .min_tokens,
                0
            );
            (
                report_mtp_eos,
                report_dense_eos,
                mtp_eos,
                dense_eos,
                dense_min,
            )
        });
        let (world1, dm1, plan1, commits1, make1) =
            (&world, &dm, &plan, &live_commits, &make_serving);
        let h1 = scope.spawn(move || {
            let metas = meta_rx.recv().expect("recv metas from rank 0");
            let mut s1 = make1(1, world1);
            let mut e1 = DualModeEpochState::new(Arc::clone(dm1), NarrowGraphMenu::default());
            let mut lives1: Vec<Live> = Vec::new();
            s1.commit_rank_phase2(&mut e1, None, plan1, commits1, &metas, &mut lives1)
                .expect("rank 1 phase2");
            (
                e1.mirrors.get(&mtp_id).expect("mtp mirror").eos_count,
                e1.mirrors.get(&dense_id).expect("dense mirror").eos_count,
            )
        });
        (h0.join().expect("rank 0"), h1.join().expect("rank 1"))
    });

    assert_eq!(
        report_mtp_eos, 1,
        "MTP lane past min_tokens must report eos_count=1"
    );
    assert_eq!(
        report_dense_eos, 0,
        "dense lane inside min_tokens must report eos_count=0"
    );
    assert_eq!(owner_mtp_eos, 1);
    assert_eq!(
        mirror_mtp_eos, owner_mtp_eos,
        "owner and follower must restore identical eos_count for MTP lane past min_tokens"
    );
    assert_eq!(
        owner_dense_min_tokens, 20,
        "dense lane keeps cumulative generated and must not double-subtract min_tokens"
    );
    assert_eq!(owner_dense_eos, 0);
    assert_eq!(
        mirror_dense_eos, owner_dense_eos,
        "owner and follower must restore identical eos_count for dense lane inside min_tokens"
    );
}
