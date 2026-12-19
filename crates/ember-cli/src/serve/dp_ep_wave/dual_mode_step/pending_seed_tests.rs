use super::*;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::DualModePolicy;

fn make_two_rank_world() -> Arc<crate::rank_group::RankWorld> {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1],
        std::time::Duration::from_secs(5),
    )
    .expect("world");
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
    world
}

fn make_serving_with_pending_buf(
    rank: usize,
    world: &Arc<crate::rank_group::RankWorld>,
    slots: u64,
) -> Serving {
    let mut s = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig::default(),
        rank,
        world,
    );
    s.generation = 1;
    s.max_batch = slots as usize;
    s.state_block_rows = 1;
    s.slot_lo = (slots + 1) as i64;
    s.slot_hi = (slots * 2) as i64;
    s.snapshot_row_lo = (slots + 1) as i64;
    s.page_tokens = 16;
    s.plan_override = Some(ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: slots,
        state_pool_bytes: 0,
        scheduler_buffers: 1,
        buffers: vec![ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: slots * 8,
            dtype: "int64".to_string(),
            shape: vec![slots],
            device: Some("scratch".to_string()),
            offset: Some(0),
            arena_selector: None,
        }],
        violations: Vec::new(),
        notes: Vec::new(),
    });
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
}

#[test]
fn commit_wide_to_narrow_flushes_pending_seeds_and_widen_immediate_re_flushes_unconsumed() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));

    // Rank 0 has two decoding lanes: lane A stays in place at slot 0, while
    // lane B collides with Rank 1's slot 0 (on narrow assignment) or moves from
    // slot 3 -> a narrow slot via `local_slot_moves`.
    let lane_a_uid = 41u64;
    let lane_a_id = dual_mode_lane_id(0, lane_a_uid);
    let lane_b_uid = 42u64;
    let lane_b_id = dual_mode_lane_id(1, lane_b_uid);
    let gen_a = dm.alloc_slot_epoch(0, 10);
    let gen_b = dm.alloc_slot_epoch(1, 20);

    let snaps = vec![
        crate::dual_mode::WideLaneSnapshot {
            lane_id: lane_a_id,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 28,
            pending_token: Some(99),
            penalties_active: false,
            block_digests: vec![[0xaa; 16]],
            page_ids: vec![1, 2],
        },
        crate::dual_mode::WideLaneSnapshot {
            lane_id: lane_b_id,
            owner_rank: 1,
            owner_slot: 0,
            consumed_tokens: 28,
            pending_token: Some(123),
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
    let narrow_slot_a = plan
        .cursors
        .iter()
        .find(|c| c.lane_id == lane_a_id)
        .expect("cursor A")
        .narrow_slot as i64;
    let narrow_slot_b = plan
        .cursors
        .iter()
        .find(|c| c.lane_id == lane_b_id)
        .expect("cursor B")
        .narrow_slot as i64;
    assert_ne!(narrow_slot_a, narrow_slot_b);

    let commits = vec![
        LiveCommitLane {
            lane_id: lane_a_id,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 28,
            pending_token: Some(99),
            penalties_active: false,
            block_digests: Arc::from([[0xaa; 16]]),
            page_ids: vec![1, 2],
        },
        LiveCommitLane {
            lane_id: lane_b_id,
            owner_rank: 1,
            owner_slot: 0,
            consumed_tokens: 28,
            pending_token: Some(123),
            penalties_active: false,
            block_digests: Arc::from([[0xbb; 16]]),
            page_ids: vec![3, 4],
        },
    ];
    let metas = vec![
        NarrowSamplerMeta {
            lane_id: lane_a_id,
            generation: gen_a,
            sampling: ember_core::stage::Sampling::default(),
            budget: 52,
            eos_count: 0,
            grammar_mask: None,
        },
        NarrowSamplerMeta {
            lane_id: lane_b_id,
            generation: gen_b,
            sampling: ember_core::stage::Sampling::default(),
            budget: 52,
            eos_count: 0,
            grammar_mask: None,
        },
    ];

    let widen_decision = DualModeStepDecision::WidenImmediate {
        generation: 1,
        world_step: 2,
        plan: Arc::new(crate::dual_mode::NarrowToWidePlan {
            assignments: Vec::new(),
            releases: Vec::new(),
            per_rank_lanes: vec![1, 1],
            p2p_bytes: 0,
            pause_us: 0,
        }),
        reason: crate::dual_mode::TransitionReason::PeerHeadroomExhausted,
    };

    let (r0_phase2c, r0_widen, r1_phase2c, r1_widen, r1_moved_slot) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| {
            let mut s0 = make_serving_with_pending_buf(0, &world, 8);
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live_a = crate::serve::tests::test_live(conn);
            live_a.lane_uid = lane_a_uid;
            live_a.slot = 0;
            live_a.state_slot = s0.live_state_slot(0);
            live_a.resume.generation = 10;
            live_a.ids = Arc::new((0..16u32).collect());
            live_a.budget = 64;
            live_a.pages = vec![1, 2];
            live_a.generated = 12;
            live_a.pending = 99;
            let mut e0 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives0 = vec![live_a];
            s0.commit_rank_phase2(&mut e0, None, &plan, &commits, &metas, &mut lives0)
                .expect("rank 0 phase2");
            let phase2c = std::mem::take(&mut e0.flushed_pending_seeds);
            // Drive the actual `DualModeStepDecision::WidenImmediate` match arm
            // with zero intervening Narrow decode rounds so deleting or
            // reordering the hook in `WidenImmediate` fails this test.
            let (_tx, rx) = std::sync::mpsc::channel();
            let mut queue = crate::admission::Queue::new();
            let mut trace_step = 0i64;
            let mut first_error = None;
            let ctrl = s0
                .apply_dual_mode_step_decision(
                    &world,
                    &mut e0,
                    &widen_decision,
                    &mut lives0,
                    &mut trace_step,
                    &mut first_error,
                    &rx,
                    &mut queue,
                )
                .expect("rank 0 WidenImmediate arm");
            assert!(matches!(ctrl, DualModeLoopControl::RunWideStep));
            assert!(e0.narrow_slots_by_lane.is_empty());
            assert!(e0.pending_seed_by_lane.is_empty());
            (phase2c, e0.flushed_pending_seeds)
        });
        let h1 = scope.spawn(|| {
            let mut s1 = make_serving_with_pending_buf(1, &world, 8);
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live_b = crate::serve::tests::test_live(conn);
            live_b.lane_uid = lane_b_uid;
            live_b.slot = 0;
            live_b.state_slot = s1.live_state_slot(0);
            live_b.resume.generation = 20;
            live_b.ids = Arc::new((0..16u32).collect());
            live_b.budget = 64;
            live_b.pages = vec![3, 4];
            live_b.generated = 12;
            live_b.pending = 123;
            let mut e1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
            let mut lives1 = vec![live_b];
            s1.commit_rank_phase2(&mut e1, None, &plan, &commits, &metas, &mut lives1)
                .expect("rank 1 phase2");
            let phase2c = std::mem::take(&mut e1.flushed_pending_seeds);
            let (_tx, rx) = std::sync::mpsc::channel();
            let mut queue = crate::admission::Queue::new();
            let mut trace_step = 0i64;
            let mut first_error = None;
            let ctrl = s1
                .apply_dual_mode_step_decision(
                    &world,
                    &mut e1,
                    &widen_decision,
                    &mut lives1,
                    &mut trace_step,
                    &mut first_error,
                    &rx,
                    &mut queue,
                )
                .expect("rank 1 WidenImmediate arm");
            assert!(matches!(ctrl, DualModeLoopControl::RunWideStep));
            assert!(e1.narrow_slots_by_lane.is_empty());
            assert!(e1.pending_seed_by_lane.is_empty());
            (phase2c, e1.flushed_pending_seeds, lives1[0].slot)
        });
        let (r0_p, r0_w) = h0.join().expect("rank 0");
        let (r1_p, r1_w, r1_slot) = h1.join().expect("rank 1");
        (r0_p, r0_w, r1_p, r1_w, r1_slot)
    });

    // Phase-2c immediately flushed both owner and mirror slots right after `restore*`.
    let mut r0_p_sorted = r0_phase2c;
    r0_p_sorted.sort();
    let mut r1_p_sorted = r1_phase2c;
    r1_p_sorted.sort();
    let mut expected_both = vec![(narrow_slot_a, 99), (narrow_slot_b, 123)];
    expected_both.sort();
    assert_eq!(r0_p_sorted, expected_both);
    assert_eq!(r1_p_sorted, expected_both);

    // WidenImmediate defense-in-depth flushes ONLY each rank's own live slot
    // (including relocated `live_b.slot == narrow_slot_b`), never peer mirrors.
    assert_eq!(r1_moved_slot, narrow_slot_b);
    assert_eq!(r0_widen, vec![(narrow_slot_a, 99)]);
    assert_eq!(r1_widen, vec![(narrow_slot_b, 123)]);
}

#[test]
fn widen_flush_skips_done_lanes_consumed_seeds_and_rejects_out_of_range_slot() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut s0 = make_serving_with_pending_buf(0, &world, 4);
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    let (c1, _cl1) = crate::serve::tests::deferred_pair();
    let mut done_lane = crate::serve::tests::test_live(c1);
    done_lane.lane_uid = 1;
    done_lane.slot = 1;
    done_lane.done = true;

    let (c2, _cl2) = crate::serve::tests::deferred_pair();
    let mut active_lane = crate::serve::tests::test_live(c2);
    active_lane.lane_uid = 2;
    active_lane.slot = 2;

    // Seed both owned lanes plus a peer mirror lane on rank 1.
    epoch
        .narrow_slots_by_lane
        .insert(dual_mode_lane_id(0, 1), 1);
    epoch
        .narrow_slots_by_lane
        .insert(dual_mode_lane_id(0, 2), 2);
    epoch
        .pending_seed_by_lane
        .insert(dual_mode_lane_id(0, 1), 111);
    epoch
        .pending_seed_by_lane
        .insert(dual_mode_lane_id(0, 2), 222);
    epoch
        .pending_seed_by_lane
        .insert(dual_mode_lane_id(1, 9), 999);

    let lives = vec![done_lane, active_lane];
    s0.flush_unconsumed_pending_seeds_for_widen(&mut epoch, &lives)
        .expect("widen flush");
    assert_eq!(epoch.flushed_pending_seeds, vec![(2, 222)]);

    // Once Narrow decode consumes pending_seed_by_lane, WidenImmediate is a no-op.
    epoch.flushed_pending_seeds.clear();
    epoch.pending_seed_by_lane.clear();
    s0.flush_unconsumed_pending_seeds_for_widen(&mut epoch, &lives)
        .expect("empty widen flush");
    assert!(epoch.flushed_pending_seeds.is_empty());

    // Out-of-range slot fails closed instead of silently dropping the seed.
    let err = s0
        .write_pending_token_seeds(&mut epoch, &[(4, 777)])
        .expect_err("slot 4 >= shape 4 must fail closed");
    assert!(
        err.to_string().contains("out of range"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn resolve_pending_seed_va_enforces_shape_bounds_and_fails_closed_when_absent() {
    // Missing scheduler-backed pending_page fails closed rather than returning Ok(0).
    let absent = super::pending_seed::resolve_pending_seed_va(None, 0, 1)
        .expect_err("absent pending_page must fail closed");
    assert!(
        absent
            .to_string()
            .contains("no scheduler-backed request_pending_token"),
        "unexpected error: {absent:#}"
    );

    // Production shape-bounded VA arithmetic: base + slot * 8 within byte span.
    assert_eq!(
        super::pending_seed::resolve_pending_seed_va(Some((0x1000, 16)), 0, 0).unwrap(),
        0x1000
    );
    assert_eq!(
        super::pending_seed::resolve_pending_seed_va(Some((0x1000, 16)), 1, 0).unwrap(),
        0x1008
    );
    assert!(super::pending_seed::resolve_pending_seed_va(Some((0x1000, 16)), 2, 0).is_err());
    assert!(super::pending_seed::resolve_pending_seed_va(Some((0x1000, 16)), -1, 0).is_err());
    assert!(super::pending_seed::resolve_pending_seed_va(Some((u64::MAX - 4, 16)), 1, 0).is_err());

    // Test-mode `write_pending_token_seeds` uses the SAME shape-bounded helper:
    // shape=[2] with capacity=32 (4 slots capacity) MUST reject slot 2.
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut s0 = make_serving_with_pending_buf(0, &world, 2);
    s0.plan_override.as_mut().unwrap().buffers[0].capacity = 32;
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    s0.write_pending_token_seeds(&mut epoch, &[(1, 55)])
        .expect("slot 1 within shape [2]");
    let err = s0
        .write_pending_token_seeds(&mut epoch, &[(2, 66)])
        .expect_err("slot 2 exceeds shape [2] even though capacity is 32 bytes");
    assert!(
        err.to_string().contains("out of range"),
        "unexpected error: {err:#}"
    );

    // Zero-slot shape resolves to absent pending_page and fails closed.
    s0.plan_override.as_mut().unwrap().buffers[0].shape = vec![0];
    let err = s0
        .write_pending_token_seeds(&mut epoch, &[(0, 77)])
        .expect_err("zero-slot request_pending_token must fail closed");
    assert!(
        err.to_string()
            .contains("no scheduler-backed request_pending_token"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn widen_flush_derives_slot_from_narrow_slots_by_lane_and_rejects_divergence() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut s0 = make_serving_with_pending_buf(0, &world, 8);
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut lane = crate::serve::tests::test_live(conn);
    lane.lane_uid = 7;
    lane.slot = 2;
    let lid = dual_mode_lane_id(0, lane.lane_uid);
    epoch.pending_seed_by_lane.insert(lid, 321);

    // Missing narrow_slots_by_lane entry fails closed.
    let missing_err = s0
        .flush_unconsumed_pending_seeds_for_widen(&mut epoch, std::slice::from_ref(&lane))
        .expect_err("missing narrow_slots_by_lane entry must fail closed");
    assert!(
        missing_err
            .to_string()
            .contains("without a narrow_slots_by_lane entry"),
        "unexpected error: {missing_err:#}"
    );

    // Divergent narrow_slots_by_lane vs lane.slot fails closed rather than
    // overwriting another live lane's pending word.
    epoch.narrow_slots_by_lane.insert(lid, 5);
    let mismatch_err = s0
        .flush_unconsumed_pending_seeds_for_widen(&mut epoch, std::slice::from_ref(&lane))
        .expect_err("slot mismatch must fail closed");
    assert!(
        mismatch_err.to_string().contains("slot mismatch"),
        "unexpected error: {mismatch_err:#}"
    );

    // Matching narrow_slots_by_lane succeeds and flushes the exact narrow slot.
    epoch.narrow_slots_by_lane.insert(lid, 2);
    s0.flush_unconsumed_pending_seeds_for_widen(&mut epoch, std::slice::from_ref(&lane))
        .expect("matching narrow_slots_by_lane succeeds");
    assert_eq!(epoch.flushed_pending_seeds, vec![(2, 321)]);
}

#[test]
fn pipelined_burst_arena_coalesces_adjacent_pending_token_seed_writes() {
    let mut arena = super::super::local_rungs::LocalStateBurstArena::default();
    let base_va = 0x7f00_0000_0000u64;
    let staged_seeds = [
        (
            super::pending_seed::resolve_pending_seed_va(Some((base_va, 64)), 1, 0).unwrap(),
            i64::from(123u32).to_le_bytes(),
        ),
        (
            super::pending_seed::resolve_pending_seed_va(Some((base_va, 64)), 0, 0).unwrap(),
            i64::from(99u32).to_le_bytes(),
        ),
    ];
    let seed_entries: Vec<(u64, usize, usize)> = staged_seeds
        .iter()
        .enumerate()
        .map(|(idx, &(va, _))| (va, idx, 8))
        .collect();
    if arena
        .begin_upload_with_uniform(16, 0, 0, 1)
        .expect("begin_upload_with_uniform")
    {
        arena
            .pack_lane_payloads(
                None,
                &seed_entries,
                |idx| super::super::local_rungs::BurstPayload::Bytes(&staged_seeds[idx].1),
                None,
            )
            .expect("pack pending seeds");
        let copies = arena.lane_copies(0);
        // Adjacent slots 0 and 1 coalesce into ONE 16-byte pinned H2D descriptor!
        assert_eq!(copies.len(), 1, "adjacent seed slots must coalesce");
        assert_eq!(copies[0].0, base_va);
        assert_eq!(copies[0].2, 16);
        let bytes = &arena.upload_bytes()[copies[0].1..copies[0].1 + 16];
        assert_eq!(&bytes[0..8], &i64::from(99u32).to_le_bytes());
        assert_eq!(&bytes[8..16], &i64::from(123u32).to_le_bytes());
    }
}

#[test]
fn cross_rank_hydration_clears_stale_cold_shared_head_even_without_cold_reply_head() {
    use crate::contract_stage::kind;

    let world = make_two_rank_world();
    let mut s0 = make_serving_with_pending_buf(0, &world, 8);
    s0.contract = true;
    s0.prefix_cache = true;
    s0.session_cache = true;
    s0.exact_resume = true;
    s0.exact_continue = true;
    s0.page_tokens = 16;
    for (name, kind) in [
        ("init1", kind::INIT),
        ("prefill128", kind::PREFILL),
        ("decode1", kind::DECODE),
        ("resume1", kind::RESUME),
    ] {
        if !s0.contracts.model.graphs.iter().any(|g| g.name == name) {
            s0.contracts.model.graphs.push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
        }
    }

    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut lane = crate::serve::tests::test_live(conn);
    lane.ids = Arc::new((0..96u32).collect());
    lane.budget = 1;
    lane.pages = (0..8i32).collect();
    lane.session_boundary = 64;
    lane.cold_shared_head = true;
    lane.cold_reply_head = false;
    lane.exact_end_ok = false;
    lane.resume.snapshot_slot = s0.slot_lo;

    s0.restage_owner_lane_for_narrow(&mut lane, 0, 2, Some((64, 3)), None, 1, false)
        .expect("restage after cross-rank hydration");
    assert!(
        !lane.cold_shared_head,
        "cross-rank hydration >= session_boundary must clear stale cold_shared_head"
    );
    assert!(!lane.cold_reply_head);
    assert!(
        !lane.exact_end_ok,
        "must not spoof exact_end_ok when cold_reply_head was false"
    );
}

#[test]
fn widen_immediate_dispatch_fails_closed_when_pending_seed_lacks_narrow_slot() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut s0 = make_serving_with_pending_buf(0, &world, 8);
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut lane = crate::serve::tests::test_live(conn);
    lane.lane_uid = 88;
    lane.slot = 3;
    let lid = dual_mode_lane_id(0, lane.lane_uid);
    // Live local lane carries an unconsumed pending seed while no narrow slot
    // was ever announced in `narrow_slots_by_lane`.
    epoch.pending_seed_by_lane.insert(lid, 777);
    assert!(!epoch.narrow_slots_by_lane.contains_key(&lid));

    let widen_decision = DualModeStepDecision::WidenImmediate {
        generation: 1,
        world_step: 1,
        plan: Arc::new(crate::dual_mode::NarrowToWidePlan {
            assignments: Vec::new(),
            releases: Vec::new(),
            per_rank_lanes: vec![1, 0],
            p2p_bytes: 0,
            pause_us: 0,
        }),
        reason: crate::dual_mode::TransitionReason::PeerHeadroomExhausted,
    };
    let (_tx, rx) = std::sync::mpsc::channel();
    let mut queue = crate::admission::Queue::new();
    let mut trace_step = 0i64;
    let mut first_error = None;
    let mut lives = vec![lane];
    let err = match s0.apply_dual_mode_step_decision(
        &world,
        &mut epoch,
        &widen_decision,
        &mut lives,
        &mut trace_step,
        &mut first_error,
        &rx,
        &mut queue,
    ) {
        Err(err) => err,
        Ok(_) => panic!("WidenImmediate with unannounced narrow slot must fail closed"),
    };
    assert!(
        err.to_string()
            .contains("without a narrow_slots_by_lane entry"),
        "unexpected error: {err:#}"
    );
    assert_eq!(
        epoch.pending_seed_by_lane.get(&lid),
        Some(&777),
        "fail-closed WidenImmediate must not silently drop unconsumed pending_seed_by_lane"
    );
    assert!(epoch.flushed_pending_seeds.is_empty());
}

#[test]
fn single_op_with_pending_seeds_packs_lane_zero_and_seed_lane_one_end_to_end() {
    use ember_core::stage_contract::{LocalStageWrite, LocalWritePayload};

    // Exercise the exact `try_execute_pipelined_wave` packing helper for `m == 1`
    // (`ops.len() == 1`) with non-empty `staged_seeds` so `lane_copies(0)` holds
    // the single op's writes (bytes + uniform slab) and `lane_copies(1)`
    // (`lane_copies(m)`) holds the coalesced post-restore pending-token seeds.
    let op_va_bytes = 0x7e00_0000_0000u64;
    let op_va_uniform = 0x7e00_0001_0000u64;
    let op_writes = vec![
        LocalStageWrite {
            buffer: std::sync::Arc::from("request_slot"),
            offset: 0,
            alloc: None,
            addr: op_va_bytes,
            payload: LocalWritePayload::inline(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]),
        },
        LocalStageWrite {
            buffer: std::sync::Arc::from("grammar_mask"),
            offset: 0,
            alloc: None,
            addr: op_va_uniform,
            payload: LocalWritePayload::Uniform {
                byte: 0xff,
                len: 64,
            },
        },
    ];
    let op_va_entries = vec![(op_va_bytes, 0, 8), (op_va_uniform, 1, 64)];

    let seed_base_va = 0x7f00_0000_0000u64;
    let staged_seeds = [
        (
            super::pending_seed::resolve_pending_seed_va(Some((seed_base_va, 64)), 1, 0).unwrap(),
            i64::from(123u32).to_le_bytes(),
        ),
        (
            super::pending_seed::resolve_pending_seed_va(Some((seed_base_va, 64)), 0, 0).unwrap(),
            i64::from(99u32).to_le_bytes(),
        ),
    ];

    let mut arena = super::super::local_rungs::LocalStateBurstArena::default();
    assert!(
        super::narrow_pipeline::pack_pipelined_wave_into_burst_arena(
            &mut arena,
            1,
            std::iter::once((op_writes.as_slice(), op_va_entries.as_slice())),
            &staged_seeds,
            8,
            0,
            64,
        )
        .expect("pack m==1 wave + pending seeds"),
        "default burst arena must accept m==1 wave + pending seeds"
    );
    let op_copies = arena.lane_copies(0);
    assert_eq!(
        op_copies.len(),
        2,
        "op lane 0 must carry bytes + uniform writes"
    );
    assert_eq!(op_copies[0].0, op_va_bytes);
    assert_eq!(op_copies[0].2, 8);
    assert_eq!(
        &arena.upload_bytes()[op_copies[0].1..op_copies[0].1 + 8],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
    );
    assert_eq!(op_copies[1].0, op_va_uniform);
    assert_eq!(op_copies[1].2, 64);
    assert!(
        arena.upload_bytes()[op_copies[1].1..op_copies[1].1 + 64]
            .iter()
            .all(|&b| b == 0xff),
        "uniform 0xFF slab must stay intact for lane 0"
    );

    let seed_copies = arena.lane_copies(1);
    assert_eq!(
        seed_copies.len(),
        1,
        "lane_copies(m=1) must coalesce adjacent seed slots 0 and 1 into one 16-byte copy"
    );
    assert_eq!(seed_copies[0].0, seed_base_va);
    assert_eq!(seed_copies[0].2, 16);
    let seed_bytes = &arena.upload_bytes()[seed_copies[0].1..seed_copies[0].1 + 16];
    assert_eq!(&seed_bytes[0..8], &i64::from(99u32).to_le_bytes());
    assert_eq!(&seed_bytes[8..16], &i64::from(123u32).to_le_bytes());

    // Also drive `execute_rank_local_state_burst_with_pending_seeds` with
    // `ops.len() == 1` + non-empty `pending_seeds` on a sim `Serving` so the
    // single-op + seed fallback flush is verified end-to-end as well.
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut s0 = make_serving_with_pending_buf(0, &world, 8);
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());
    let single_op = vec![RankLocalStateOp::Restore {
        slot: 0,
        state_slot: s0.live_state_slot(0),
        prefix_slot: s0.slot_lo,
        generation: 10,
        consumed: 16,
        pages: vec![1],
        prompt: None,
        sampling: ember_core::stage::Sampling::default(),
        budget: 32,
        grammar_mask: None,
        eos_count: 0,
    }];
    s0.execute_rank_local_state_burst_with_pending_seeds(&mut epoch, &single_op, &[(0, 456)])
        .expect("single-op burst + pending seed flush");
    assert_eq!(epoch.flushed_pending_seeds, vec![(0, 456)]);
}

#[test]
fn cleanup_dual_mode_epoch_preserves_boot_p2p_stream_and_event() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut s0 = make_serving_with_pending_buf(0, &world, 8);
    s0.dual_mode_p2p_stream = Some(0x1111);
    s0.dual_mode_phase1_event = Some(0x2222);

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    epoch.p2p_stream = s0.dual_mode_p2p_stream;
    epoch.phase1_event = s0.dual_mode_phase1_event;

    s0.cleanup_dual_mode_epoch(&mut epoch);

    assert_eq!(
        epoch.p2p_stream, None,
        "epoch cleanup must detach borrowed p2p_stream from the closed epoch"
    );
    assert_eq!(
        epoch.phase1_event, None,
        "epoch cleanup must detach borrowed phase1_event from the closed epoch"
    );
    assert_eq!(
        s0.dual_mode_p2p_stream,
        Some(0x1111),
        "Serving must retain its boot-created p2p_stream across epochs"
    );
    assert_eq!(
        s0.dual_mode_phase1_event,
        Some(0x2222),
        "Serving must retain its boot-created phase1_event across epochs"
    );
}
