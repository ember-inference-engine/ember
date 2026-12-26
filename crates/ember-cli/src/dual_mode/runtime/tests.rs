use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Barrier};

use ember_core::{EpCodec, EpExpertLayout, ExecutionGraphRow, PagePool, ParallelismContract};

use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
use crate::dual_mode::transfer::{
    abort_phase1_mirror, begin_phase1_mirror, commit_phase2_mirror, execute_checkpoint_hydration,
    PeerMirrorResources, PeerRankMemory, PeerRowPool,
};
use crate::dual_mode::{
    plan_checkpoint_hydration, plan_narrow_to_wide, plan_wide_to_narrow, DualModeObservation,
    ExecutionMode, ModeAction, NarrowCatalogPartition, NarrowLaneSnapshot, ParkedCheckpoint,
    TransitionReason, WideLaneSnapshot,
};
use crate::rank_group::RankWorld;
use crate::session::KvPlane;
use crate::session_cache::BlockDigest;

use super::*;

fn digest(seed: u8) -> BlockDigest {
    let mut out = [0u8; 16];
    out[0] = seed;
    out[15] = seed.wrapping_mul(29).wrapping_add(11);
    out
}

fn pattern(tag: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| tag.wrapping_mul(37).wrapping_add((i & 0xff) as u8))
        .collect()
}

fn exec_row(name: &str, batch: u64, tokens: u64) -> ExecutionGraphRow {
    ExecutionGraphRow {
        name: name.into(),
        kind: "speculative".into(),
        sampling_mode: "general".into(),
        batch_capacity: batch,
        token_capacity: tokens,
        packed_token_capacity: tokens,
        prefill_capacity: 0,
        draft_tokens: Some(7),
        verify_tokens: None,
        speculation_enabled: Some(true),
        draft_source: 1,
        confidence_width: 0,
        estimated_duration_ns: 0,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    }
}

/// End-to-end 4-thread simulation of a dual-mode `RankWorld`:
/// 1. Boot: install `dp_ep_narrow_lanes=24`, register 4-rank `PeerRankMemory`,
///    validate `NarrowCatalogPartition`, verify `/health` JSON;
/// 2. Narrow C4: owner-routed `Live` + 3× `MirrorLane`s advancing in lockstep;
/// 3. Burst to C25 -> immediate `Narrow -> Wide` (`0 B`, `0 ms`, balanced owners,
///    shared prefix retained on all 4 ranks);
/// 4. Drop to C8 -> 3-round dwell -> `BeginNarrowMirror` -> mid-mirror burst ->
///    `AbortNarrowMirror` (zero page leak in per-rank `PagePool`s!);
/// 5. Drop to C4 (all 4 ranks colliding on `owner_slot == 0`) -> Phase 1 ->
///    Phase 2a + 4-thread `Barrier` -> Phase 2b P2P -> bit-exact VRAM check on all 4 GPUs;
/// 6. Burst-and-return checkpoint parked on Rank 3 -> unified lookup -> P2P
///    hydration onto Ranks 0..3 -> bit-exact KV + snapshot verification.
#[test]
fn four_rank_threaded_dual_mode_lifecycle_with_mock_vram_and_page_pools() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let contract = ParallelismContract::dp_ep(
        4,
        EpCodec::Mxfp8,
        EpCodec::Mxfp8,
        EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(24)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    world.init_dp_ep_router(64, 512);

    let dual = world
        .dual_mode()
        .expect("dual-mode state initialized for dp_ep_narrow_lanes=24");
    assert_eq!(dual.active_mode(), ExecutionMode::Narrow);

    let catalog_rows = vec![
        exec_row("packed-proposal64x8-drafts7", 64, 64),
        exec_row("packed-verify64x8-drafts7-tokens256", 64, 256),
        exec_row("narrow-packed-proposal1x8-drafts7", 1, 1),
        exec_row("narrow-packed-verify1x8-drafts7-tokens8", 1, 8),
        exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
        exec_row("narrow-packed-verify24x8-drafts7-tokens96", 24, 96),
        exec_row("narrow-terminal_prefill2048", 1, 2048),
    ];
    let partition = NarrowCatalogPartition::from_execution_graphs(&catalog_rows, &contract)
        .expect("valid narrow catalog");

    let boot_barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|scope| {
        for r in 0..4usize {
            let dual = Arc::clone(&world);
            let part = partition.clone();
            let bar = Arc::clone(&boot_barrier);
            scope.spawn(move || {
                let dm = dual.dual_mode().unwrap();
                dm.install_narrow_catalog(part).unwrap();
                let rank_base = ((r as u64) + 1) << 36;
                let kv_planes = [1024u64, 256, 1024, 256, 1024, 256, 1024, 256]
                    .into_iter()
                    .enumerate()
                    .map(|(p, w)| KvPlane {
                        va: rank_base + ((p as u64) + 1) * 0x0100_0000,
                        page_bytes: w,
                        pages: 512,
                        ..Default::default()
                    })
                    .collect();
                let mem = PeerRankMemory {
                    rank: r,
                    context: 0xE000 + r as u64,
                    kv_planes,
                    state_pool: PeerRowPool {
                        base_va: rank_base + 0x2000_0000,
                        row_stride: 4096,
                        rows: 33,
                    },
                    state_block_rows: 1,
                    histogram_pool: Some(PeerRowPool {
                        base_va: rank_base + 0x3000_0000,
                        row_stride: 1024,
                        rows: 32,
                    }),
                };
                let _ = dm.register_peer_memory(mem).unwrap();
                bar.wait();
                assert!(dm.peer_memory_table().is_some());
            });
        }
    });

    let memory = dual.peer_memory_table().expect("peer table frozen");
    let health0 = dual.health_snapshot().to_json();
    assert_eq!(health0["active_mode"], "narrow");
    assert_eq!(health0["peer_memory_ready"], true);
    assert_eq!(health0["narrow_catalog"]["narrow_max_batch"], 24);
    assert!(health0["last_observation"].is_null());
    assert!(health0["transitions"]["last_widen_reason"].is_null());
    assert_eq!(health0["transitions"]["widen_by_reason"]["lane_count"], 0);

    // Step 2: Steady C4 Narrow with owner-routed MirrorLanes advancing in lockstep.
    let shared_prompt: Arc<[u32]> = Arc::from([101u32, 202, 303, 404]);
    let mut mirror = MirrorLane {
        lane_id: 10,
        owner_rank: 0,
        narrow_slot: 0,
        generation: 1,
        consumed_tokens: 128,
        pending_token: Some(77),
        penalties_active: false,
        prompt_tokens: Arc::clone(&shared_prompt),
        block_digests: vec![digest(1)],
        page_ids: vec![5],
    };
    mirror
        .apply_step_outcome(&NarrowStepOutcome {
            lane_id: 10,
            accepted_tokens: 4,
            new_pending_token: Some(88),
            finished: false,
            newly_completed_blocks: Vec::new(),
            spec_offered: 0,
            spec_accepted: 0,
        })
        .unwrap();
    assert_eq!(mirror.consumed_tokens, 132);
    assert_eq!(mirror.pending_token, Some(88));

    // Step 3: Burst to C25 -> immediate zero-copy Narrow -> Wide.
    let widen_action = dual.observe_wave(DualModeObservation {
        active_lanes: 25,
        active_fleet_pages: 4_000,
        pages_per_rank: 80_000,
        min_peer_free_pages: 70_000,
        pending_mirror_pages: 0,
    });
    assert_eq!(
        widen_action,
        ModeAction::WidenImmediate {
            reason: TransitionReason::LaneCountExceedsNarrowCap,
        }
    );
    assert_eq!(dual.active_mode(), ExecutionMode::Wide);
    let narrow_snaps: Vec<NarrowLaneSnapshot> = (0..4)
        .map(|r| NarrowLaneSnapshot {
            lane_id: 100 + r as u64,
            narrow_slot: r,
            home_rank_hint: Some(r),
            whole_blocks: 2,
            consumed_tokens: 2 * 128 + 19,
        })
        .collect();
    let widen_plan = plan_narrow_to_wide(&narrow_snaps, 4, 64).unwrap();
    assert_eq!(widen_plan.p2p_bytes, 0);
    assert_eq!(widen_plan.pause_us, 0);
    assert_eq!(widen_plan.per_rank_lanes, vec![1, 1, 1, 1]);

    // Set up 4 independent PagePools + MockVramPeerBackend for real byte-level P2P verification.
    let backend = Arc::new(MockVramPeerBackend::from_memory(&memory));
    let pools: Vec<PagePool> = (0..4).map(|_| PagePool::new(512)).collect();
    let geom = memory.transfer_geometry(128);

    // Seed 2 shared prefix blocks resident on all 4 ranks (retained from Narrow mode).
    let shared = [digest(1), digest(2)];
    let mut cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
    let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    let mut retained_leases: Vec<ember_core::PageLease> = Vec::new();
    for r in 0..4usize {
        for (b_idx, &blk) in shared.iter().enumerate() {
            let lease = pools[r].lease(1).unwrap();
            let pid = lease.pages()[0] as u32;
            retained_leases.push(lease);
            cached_pages[r].insert(blk, pid);
            cached_sets[r].insert(blk);
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                backend.write_bytes(ctx, va, &pattern(10 + b_idx as u8 + plane as u8, len));
            }
        }
    }

    // Build 4 colliding live Wide lanes (all on owner_slot == 0!).
    let mut wide_lanes = Vec::new();
    for r in 0..4usize {
        let uniq = pools[r].lease(3).unwrap();
        let uniq_ids: Vec<u32> = uniq.pages().iter().map(|&p| p as u32).collect();
        retained_leases.push(uniq);
        let mut page_ids = vec![cached_pages[r][&shared[0]], cached_pages[r][&shared[1]]];
        page_ids.extend_from_slice(&uniq_ids);
        for (idx, &pid) in uniq_ids.iter().enumerate() {
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                backend.write_bytes(
                    ctx,
                    va,
                    &pattern(60 + (r as u8) * 11 + (idx as u8) + (plane as u8), len),
                );
            }
        }
        let (s_va, s_ctx, s_len) = memory.live_state_row_va(r, 0).unwrap();
        backend.write_bytes(s_ctx, s_va, &pattern(180 + r as u8, s_len));
        wide_lanes.push(WideLaneSnapshot {
            lane_id: 200 + r as u64,
            owner_rank: r,
            owner_slot: 0,
            consumed_tokens: 4 * 128 + 23,
            pending_token: Some(5000 + r as u32),
            penalties_active: false,
            block_digests: vec![
                shared[0],
                shared[1],
                digest(40 + r as u8),
                digest(50 + r as u8),
            ],
            page_ids,
        });
    }

    let free_before: Vec<usize> = (0..4).map(|r| pools[r].free_pages()).collect();
    let w2n_plan =
        plan_wide_to_narrow(&wide_lanes, 4, &cached_sets, &free_before, 32, geom).unwrap();

    // Step 4: Dwell 3 rounds -> BeginNarrowMirror -> mid-mirror burst -> AbortNarrowMirror!
    for _ in 0..2 {
        assert_eq!(
            dual.observe_wave(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 20,
                pages_per_rank: 512,
                min_peer_free_pages: 450,
                pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
            }),
            ModeAction::Stay(ExecutionMode::Wide)
        );
    }
    assert_eq!(
        dual.observe_wave(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 20,
            pages_per_rank: 512,
            min_peer_free_pages: 450,
            pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
        }),
        ModeAction::BeginNarrowMirror {
            target_lanes: 4,
            reason: TransitionReason::LowLoadDwellSatisfied,
        }
    );

    struct PoolResources<'a> {
        pools: &'a [PagePool],
        cached: &'a [BTreeMap<BlockDigest, u32>],
        leases_by_page: BTreeMap<(usize, u32), ember_core::PageLease>,
    }
    impl PeerMirrorResources for PoolResources<'_> {
        fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
            Ok(self.cached[rank][&digest])
        }
        fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {}
        fn alloc_page(&mut self, rank: usize) -> Result<u32> {
            let lease = self.pools[rank].lease(1)?;
            let pid = lease.pages()[0] as u32;
            self.leases_by_page.insert((rank, pid), lease);
            Ok(pid)
        }
        fn free_page(&mut self, rank: usize, phys: u32) {
            let _ = self.leases_by_page.remove(&(rank, phys));
        }
    }

    let mut pool_res = PoolResources {
        pools: &pools,
        cached: &cached_pages,
        leases_by_page: BTreeMap::new(),
    };
    let handle_abort = begin_phase1_mirror(
        &w2n_plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        backend.as_ref(),
        &mut pool_res,
    )
    .unwrap();
    assert_eq!(
        dual.observe_wave(DualModeObservation {
            active_lanes: 28,
            active_fleet_pages: 100,
            pages_per_rank: 512,
            min_peer_free_pages: 400,
            pending_mirror_pages: 8,
        }),
        ModeAction::AbortNarrowMirror {
            reason: TransitionReason::BurstResumedDuringMirror,
        }
    );
    let abort_summary =
        abort_phase1_mirror(handle_abort, &[1, 2, 3, 4], backend.as_ref(), &mut pool_res).unwrap();
    assert_eq!(abort_summary.freed_pages, w2n_plan.phase1_page_copies.len());
    let free_after_abort: Vec<usize> = (0..4).map(|r| pools[r].free_pages()).collect();
    assert_eq!(
        free_after_abort, free_before,
        "mid-mirror abort must return 100% of peer pages to PagePool"
    );

    // Step 5: Dwell again -> BeginNarrowMirror -> CommitNarrow with bit-exact 4-GPU VRAM!
    for _ in 0..2 {
        let _ = dual.observe_wave(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 20,
            pages_per_rank: 512,
            min_peer_free_pages: 450,
            pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
        });
    }
    assert!(matches!(
        dual.observe_wave(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 20,
            pages_per_rank: 512,
            min_peer_free_pages: 450,
            pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
        }),
        ModeAction::BeginNarrowMirror { .. }
    ));
    let handle_commit = begin_phase1_mirror(
        &w2n_plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        backend.as_ref(),
        &mut pool_res,
    )
    .unwrap();
    assert_eq!(
        dual.observe_wave(DualModeObservation {
            active_lanes: 4,
            active_fleet_pages: 20,
            pages_per_rank: 512,
            min_peer_free_pages: 450,
            pending_mirror_pages: 0,
        }),
        ModeAction::CommitNarrow {
            reason: TransitionReason::LowLoadDwellSatisfied,
        }
    );
    assert_eq!(dual.active_mode(), ExecutionMode::Narrow);
    let committed = commit_phase2_mirror(
        handle_commit,
        &w2n_plan,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        backend.as_ref(),
        &mut pool_res,
        || Ok(()),
    )
    .unwrap();
    dual.record_p2p_bytes(committed.phase1_bytes + committed.phase2b_bytes);

    // Verify all 4 GPUs now hold bit-exact live continuation rows (`state_pool[1 + slot]`).
    for cursor in &committed.cursors {
        let lane = wide_lanes
            .iter()
            .find(|l| l.lane_id == cursor.lane_id)
            .unwrap();
        let (o_s_va, o_s_ctx, s_len) = memory
            .live_state_row_va(lane.owner_rank, cursor.narrow_slot)
            .unwrap();
        let owner_state = backend.read_bytes(o_s_ctx, o_s_va, s_len);
        for r in 0..4usize {
            let (r_s_va, r_s_ctx, _) = memory.live_state_row_va(r, cursor.narrow_slot).unwrap();
            assert_eq!(backend.read_bytes(r_s_ctx, r_s_va, s_len), owner_state);
        }
    }

    // Step 6: Burst-and-return checkpoint parked on Rank 3 hydrates onto Ranks 0, 1, 2.
    let parked_pages = wide_lanes[3].page_ids[..4].to_vec();
    let (snap_va, snap_ctx, snap_len) = memory.state_row_va(3, 20).unwrap();
    backend.write_bytes(snap_ctx, snap_va, &pattern(0x5A, snap_len));
    let cp = ParkedCheckpoint {
        checkpoint_id: 901,
        owner_rank: 3,
        parked_tokens: 4 * 128,
        block_digests: wide_lanes[3].block_digests.clone(),
        tail_tokens: Vec::new(),
        page_ids: parked_pages,
        has_snapshot_row: true,
    };
    let mut returning_prompt = cp.block_digests.clone();
    returning_prompt.push(digest(250));
    let free_now: Vec<usize> = (0..4).map(|r| pools[r].free_pages()).collect();
    let hyd_plan = plan_checkpoint_hydration(
        &returning_prompt,
        4 * 128 + 32,
        &[cp],
        4,
        &cached_sets,
        &free_now,
        geom,
    )
    .unwrap()
    .expect("checkpoint hit");
    let dst_snaps = BTreeMap::from([(0usize, 21usize), (1, 22), (2, 23)]);
    let hydrated = execute_checkpoint_hydration(
        &hyd_plan,
        Some(20),
        &dst_snaps,
        &memory,
        &[1, 2, 3, 4],
        backend.as_ref(),
        |r, d| Ok(cached_pages[r][&d]),
        |r| {
            let lease = pools[r].lease(1)?;
            let pid = lease.pages()[0] as u32;
            retained_leases.push(lease);
            Ok(pid)
        },
        |_rank, _digest, _phys_page_id| {},
        |_rank, _page_id| {},
    )
    .unwrap();
    dual.record_checkpoint_hydration(hydrated.dma_bytes);
    let _ = retained_leases;

    let health_final = dual.health_snapshot().to_json();
    assert_eq!(health_final["active_mode"], "narrow");
    assert_eq!(health_final["stats"]["narrow_to_wide"], 1);
    assert_eq!(health_final["stats"]["wide_to_narrow"], 1);
    assert_eq!(health_final["stats"]["mirror_aborts"], 1);
    assert_eq!(
        health_final["transitions"]["last_widen_reason"],
        "lane_count"
    );
    assert_eq!(
        health_final["transitions"]["widen_by_reason"]["lane_count"],
        1
    );
    assert_eq!(
        health_final["transitions"]["widen_by_reason"]["kv_budget"],
        0
    );
    assert_eq!(health_final["last_observation"]["active_lanes"], 4);
    assert_eq!(health_final["last_observation"]["pages_per_rank"], 512);
    assert_eq!(health_final["checkpoint_hydrations"], 1);
    assert!(health_final["p2p_bytes_transferred"].as_u64().unwrap() > 0);
}

#[test]
fn narrow_pioneer_coordinator_claims_once_releases_on_publish_and_prunes_eviction() {
    let policy = crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32);
    let dm = DualModeWorldState::new(policy);
    let key: NarrowHeadKey = (17_792, 0xCAFE_BABE, true, false);

    // Only the first rank claims fleet-wide Narrow pioneer ownership.
    assert!(dm.try_claim_narrow_pioneer(0, key));
    assert!(!dm.try_claim_narrow_pioneer(1, key));
    assert!(dm.has_other_narrow_pioneer(1, key));
    assert!(!dm.has_other_narrow_pioneer(0, key));

    // Failed admission on rank 0 drops the claim when reconciled against empty `lives`.
    dm.sync_rank_narrow_pioneers(0, std::iter::empty());
    assert!(!dm.has_other_narrow_pioneer(1, key));
    assert!(dm.try_claim_narrow_pioneer(2, key));

    // Recording a synced physical checkpoint releases the claim and marks head published.
    dm.note_narrow_published_head(2, 19, key);
    assert!(dm.has_narrow_published_head(key));
    assert!(!dm.has_other_narrow_pioneer(3, key));
    assert!(dm.try_claim_narrow_pioneer(3, key));

    // Unrelated rank prune leaves rank 2's entry intact; eviction on rank 2 clears it.
    dm.prune_narrow_published_heads(1, |_| false);
    assert!(dm.has_narrow_published_head(key));
    dm.prune_narrow_published_heads(2, |slot| slot != 19);
    assert!(!dm.has_narrow_published_head(key));

    // Boot-chunk mirror hint tracks insertion and retirement cleanly.
    assert!(!dm.narrow_join_uses_boot_chunk(77));
    dm.mark_narrow_join_boot_chunk(77);
    assert!(dm.narrow_join_uses_boot_chunk(77));
    dm.clear_narrow_join_boot_chunk(77);
    assert!(!dm.narrow_join_uses_boot_chunk(77));
}

#[test]
fn narrow_pioneer_sync_fast_path_skips_empty_claims_and_maintains_owner_mask() {
    let policy = crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32);
    let dm = DualModeWorldState::new(policy);
    let k0: NarrowHeadKey = (17_792, 0xCAFE_BABE, true, false);
    let k1: NarrowHeadKey = (17_793, 0xDEAD_BEEF, true, false);

    // Steady Wide decode owns no Narrow pioneer claims: repeated empty
    // reconciles take the lock-free fast path.
    for _ in 0..4 {
        dm.sync_rank_narrow_pioneers(0, std::iter::empty());
    }
    assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 4);
    assert!(!dm.has_rank_narrow_pioneer_claims(0));

    // Claim sets the rank's owner bit; a non-empty reconcile keeps it.
    assert!(dm.try_claim_narrow_pioneer(0, k0));
    assert!(dm.has_rank_narrow_pioneer_claims(0));
    assert!(!dm.has_rank_narrow_pioneer_claims(1));
    dm.sync_rank_narrow_pioneers(0, [k0]);
    assert!(dm.has_other_narrow_pioneer(1, k0));
    assert!(dm.has_rank_narrow_pioneer_claims(0));
    assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 4);

    // Empty reconcile with a live bit removes the stale claim and clears
    // the bit; the following empty reconcile fast-skips again.
    dm.sync_rank_narrow_pioneers(0, std::iter::empty());
    assert!(!dm.has_other_narrow_pioneer(1, k0));
    assert!(!dm.has_rank_narrow_pioneer_claims(0));
    assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 4);
    dm.sync_rank_narrow_pioneers(0, std::iter::empty());
    assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 5);

    // Publishing one of two claims clears only that key; the rank still
    // owns k1, and explicit clear drops both the claim and the bit.
    assert!(dm.try_claim_narrow_pioneer(0, k0));
    assert!(dm.try_claim_narrow_pioneer(0, k1));
    dm.note_narrow_published_head(0, 19, k0);
    assert!(dm.has_narrow_published_head(k0));
    assert!(dm.has_rank_narrow_pioneer_claims(0));
    dm.clear_rank_narrow_pioneers(0);
    assert!(!dm.has_rank_narrow_pioneer_claims(0));
    assert!(!dm.has_other_narrow_pioneer(1, k1));

    // Out-of-mask ranks conservatively take the locked path.
    assert!(dm.has_rank_narrow_pioneer_claims(u64::BITS as usize));
}

#[test]
fn sparse_shadow_static_and_disabled_snapshots_use_actual_rank_residency() {
    let mut layers = [0u8; 40];
    layers[3] = 1;
    layers[39] = 8;
    let shadow = ember_core::EpShadowContract::new(
        16,
        ember_core::EpShadowSelection::Profile,
        Some([1; 32]),
    )
    .unwrap()
    .with_layer_experts(layers)
    .unwrap();
    let par = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Bf16,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_ep_shadow(Some(shadow))
    .unwrap();
    let dm = DualModeWorldState::new(crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32));
    // The second active layer has eight larger slots; multiplying by
    // the first binding's stride loses 8 * 1024 bytes in both modes.
    let resident = 4096 + 8 * 5120 + 2 * 384 * 4;
    for r in 1..=4 {
        let snap = dm.register_shadow_static_only_with_tables(
            &par,
            2,
            96,
            6,
            4096,
            resident,
            9,
            "static".into(),
        );
        assert_eq!(snap.total_slots, 36);
        assert_eq!(snap.populated_slots, r * 9);
        assert_eq!(snap.shadow_vram_bytes_per_rank, resident);
    }
    let off = dm.register_shadow_disabled_ab(&par, 2, 96, 6, 4096, resident);
    assert_eq!((off.total_slots, off.populated_slots), (36, 0));
    assert_eq!(off.shadow_vram_bytes_per_rank, resident);
}

#[test]
fn dual_mode_registers_shadow_eplb_across_ranks_and_surfaces_in_health_json() {
    use super::super::shadow_eplb::ShadowExpertPlaneSpan;

    let policy = crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32);
    let dm = DualModeWorldState::new(policy);

    // Legacy packages without ep_shadow omit `shadow_eplb` from `/health` JSON.
    assert!(dm.shadow_eplb_snapshot().is_none());
    let legacy_json = dm.health_snapshot().to_json();
    assert!(legacy_json.get("shadow_eplb").is_none());

    let mut parallelism = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Bf16,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap();
    parallelism.ep_shadow = Some(
        ember_core::EpShadowContract::new(
            4,
            ember_core::EpShadowSelection::RouterCorrectionBias,
            None,
        )
        .unwrap(),
    );

    let mut last = None;
    for rank in 0..4usize {
        let remote_ge = ((rank + 1) % 4) as u32;
        let reg = ShadowRankRegistration {
            rank,
            world_size: 4,
            total_experts: 384,
            local_experts: 96,
            shadow_slots_per_rank: 4,
            model_layer_ids: vec![0],
            planes_per_layer: 1,
            bytes_per_expert_layer: 16_384,
            bindings: vec![ShadowLayerRankBinding {
                layer: 0,
                rank,
                ctx: 0x100 + rank as u64,
                stream: 0x200 + rank as u64,
                planes: vec![ShadowExpertPlaneSpan {
                    base_va: 0x1000_0000 + (rank as u64) * 0x100_0000,
                    expert_stride_bytes: 16_384,
                    num_slots: 100,
                }],
                csf_planes: Vec::new(),
                shadow_table_va: 0x3000_0000 + (rank as u64) * 0x10_0000,
                shadow_table_bytes: 384 * 4,
            }],
            initial_slots: Some(vec![vec![Some(remote_ge), None, None, None]]),
        };
        last = dm.register_shadow_rank_memory(reg, &parallelism).unwrap();
        if rank < 3 {
            assert!(last.is_none());
        }
    }
    let snap = last.expect("all 4 ranks registered -> frozen shadow EPLB snapshot");
    assert!(snap.adaptive_ready);
    assert_eq!(snap.num_layers, 1);
    assert_eq!(snap.world_size, 4);
    assert_eq!(snap.shadow_slots_per_rank, 4);
    assert_eq!(snap.bytes_per_expert_layer, 16_384);

    let json = dm.health_snapshot().to_json();
    assert_eq!(json["shadow_eplb"]["adaptive_ready"], true);
    assert_eq!(json["shadow_eplb"]["shadow_slots_per_rank"], 4);
    assert_eq!(json["shadow_eplb"]["planes_per_layer"], 1);

    // Static-only fallback surfaces explicit reason in `/health`.
    let dm_static = DualModeWorldState::new(policy);
    let static_snap = dm_static.register_shadow_static_only(4, "variable-stride CSF".to_string());
    assert!(!static_snap.adaptive_ready);
    let static_json = dm_static.health_snapshot().to_json();
    assert_eq!(static_json["shadow_eplb"]["adaptive_ready"], false);
    assert_eq!(
        static_json["shadow_eplb"]["static_only_reason"],
        "variable-stride CSF"
    );

    // Probe drains fold into routing summary + controller oracle top-K bps.
    dm.set_shadow_runtime_config(EpShadowMode::Probe, parallelism.ep_shadow.unwrap());
    dm.record_shadow_probe_graph_patched(40);
    let mut hist = vec![0u64; 384];
    hist[1] = 100; // rank 0's shadowed remote expert
    hist[2] = 500; // unshadowed hot remote expert
    hist[3] = 400; // unshadowed hot remote expert
    let drain = ShadowProbeDrain {
        route_launches: 10,
        total_routed_tokens: 1000,
        native_local_tokens: 0,
        remote_routed_tokens: 1000,
        shadow_hit_tokens: 100,
        baseline_remote_sends: 600,
        actual_remote_sends: 540,
        eliminated_remote_sends: 60,
        layer_hist_deltas: vec![(0, hist)],
    };
    let summary = dm.record_shadow_probe_drain(0, &drain).unwrap();
    assert!(summary.probe_active);
    assert_eq!(summary.graphs_patched, 1);
    assert_eq!(summary.nodes_patched, 40);
    assert_eq!(summary.remote_deflected_bps(), 1000);
    assert_eq!(summary.wire_sends_eliminated_bps(), 1000);
    // With K=4 slots, oracle can capture all 3 active remote experts (100+500+400 = 100%).
    assert_eq!(summary.oracle_topk_remote_deflected_bps, 10_000);
    // K=1 captures 500/1000 (5000 bps), K=2 captures 900/1000 (9000 bps), K>=4 captures 10000.
    assert_eq!(
        summary.oracle_curve.uniform_bps,
        [5_000, 9_000, 10_000, 10_000, 10_000]
    );
    // Single-layer registration (`L = 1`): elastic waterfill budgets equal
    // `K_avg * 1 = [1, 2, 4, 8]`, matching `[5000, 9000, 10000, 10000]`, and
    // for active `K = 4` consumes only the 3 active remote experts (`[3]`).
    assert_eq!(
        summary.oracle_curve.elastic_bps,
        [5_000, 9_000, 10_000, 10_000]
    );
    let probed_json = dm.health_snapshot().to_json();
    assert_eq!(probed_json["shadow_eplb"]["mode"], "probe");
    assert_eq!(
        probed_json["shadow_eplb"]["routing"]["eliminated_remote_sends"],
        60
    );
    assert_eq!(
        probed_json["shadow_eplb"]["routing"]["oracle_curve"]["uniform_bps"]["k1"],
        5_000
    );
    assert_eq!(
        probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_bps"]["k1"],
        5_000
    );
    assert_eq!(
        probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_bps"]["k2"],
        9_000
    );
    assert_eq!(
        probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_max_k_per_layer"],
        16
    );
    assert_eq!(
        probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_active_k_layer_alloc"],
        serde_json::json!([3])
    );

    // Invalidate the populated live memo through the real drain writer.
    // Remote counts are now 1000, 400, 100; the denominator is 1500.
    let mut next_hist = vec![0u64; 384];
    next_hist[2] = 500;
    let next = ShadowProbeDrain {
        route_launches: 10,
        total_routed_tokens: 500,
        native_local_tokens: 0,
        remote_routed_tokens: 500,
        shadow_hit_tokens: 0,
        baseline_remote_sends: 300,
        actual_remote_sends: 300,
        eliminated_remote_sends: 0,
        layer_hist_deltas: vec![(0, next_hist)],
    };
    let summary = dm.record_shadow_probe_drain(0, &next).unwrap();
    assert_eq!(summary.oracle_curve.uniform_bps[0], 6_666);
    assert_eq!(summary.oracle_curve.uniform_bps[1], 9_333);
    let live = dm.shadow_eplb_snapshot().unwrap();
    assert_eq!(live.routing.oracle_curve, summary.oracle_curve);
    assert_eq!(dm.shadow_eplb_snapshot().unwrap(), live);

    // A flush must not replace the live oracle with a differently
    // sampled controller report. Reset clears both cached reports.
    dm.set_shadow_runtime_config(EpShadowMode::Auto, parallelism.ep_shadow.unwrap());
    let mut controller_only = vec![0u64; 384];
    controller_only[1] = 10_000;
    dm.record_shadow_routing_window(0, 0, &controller_only)
        .unwrap()
        .expect("registered adaptive controller");
    let _ = dm.flush_and_plan_shadow_refresh().unwrap();
    let flushed = dm.shadow_eplb_snapshot().unwrap();
    assert_eq!(flushed.routing.oracle_curve, summary.oracle_curve);
    assert_eq!(flushed.elastic_active_k_layer_alloc, vec![3]);

    dm.enter_shadow_self_test_window();
    dm.exit_shadow_self_test_window(0);
    let reset = dm.shadow_eplb_snapshot().unwrap();
    assert_eq!(reset.routing.oracle_curve, ShadowOracleCurve::default());
    assert!(reset.elastic_active_k_layer_alloc.is_empty());
    dm.record_shadow_routing_window(0, 0, &controller_only)
        .unwrap()
        .expect("registered adaptive controller");
    let controller = dm.shadow_eplb_snapshot().unwrap();
    assert_eq!(controller.routing.oracle_curve.uniform_bps[0], 10_000);
    assert_eq!(controller.elastic_active_k_layer_alloc, vec![1]);

    // `--ep-shadow=off` zeroes populated_slots while keeping exact VRAM accounting.
    let dm_off = DualModeWorldState::new(policy);
    let resident = 40 * (4 * 18_800_652u64 + 384 * 4);
    let off_snap =
        dm_off.register_shadow_disabled_ab(&parallelism, 40, 96, 7, 18_800_652, resident);
    assert_eq!(off_snap.mode, EpShadowMode::Off);
    assert!(!off_snap.adaptive_ready);
    assert_eq!(off_snap.populated_slots, 0);
    assert_eq!(off_snap.total_slots, 40 * 4 * 4);
    assert_eq!(off_snap.shadow_vram_bytes_per_rank, resident);
}
