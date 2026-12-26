//! Tests for `Wide -> Narrow` Phase-1 mirror source-page lifetime safety,
//! Wide rebalance mutual exclusion, clean abort block harvesting into
//! `DualModePeerBlockCache`, and unstarted-plan cancellation metrics.

use std::collections::BTreeSet;
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::dual_mode::live::{
    dual_mode_lane_id, DualModeLaneReport, DualModeRankReport, DualModeStepDecision,
};
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
use crate::dual_mode::{
    plan_wide_to_narrow, DualModeObservation, DualModePolicy, TransferGeometry, TransitionReason,
    WideLaneSnapshot,
};
use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
use crate::rank_group::RankWorld;
use crate::serve::sim4::sim::{sim_serving, SimConfig};
use crate::session::{KvClearDevice, KvPlane};
use ember_core::{KvHygiene, PageAllocPolicy, PagePool};

fn loopback_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = TcpStream::connect(addr).expect("connect loopback");
    let (server, _) = listener.accept().expect("accept loopback");
    (server, client)
}

fn make_two_rank_world() -> Arc<RankWorld> {
    let world =
        RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).expect("2-rank world");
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

fn register_two_rank_peer_memory(dm: &DualModeWorldState, pages: u64) {
    for r in 0..2usize {
        let base = ((r + 1) as u64) << 36;
        let kv_planes = (0..2u64)
            .map(|p| KvPlane::single_segment(base + (p + 1) * 0x0100_0000, 256, pages))
            .collect();
        let mem = PeerRankMemory {
            rank: r,
            context: (r + 1) as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 2048,
                rows: 32,
            },
            state_block_rows: 1,
            histogram_pool: None,
        };
        let _ = dm.register_peer_memory(mem).expect("register peer memory");
    }
    assert!(dm.peer_memory_table().is_some());
}

fn make_serving(rank: usize, world: &Arc<RankWorld>, pool: PagePool) -> Serving {
    let mut s = sim_serving(&SimConfig::default(), rank, world);
    s.generation = 1;
    s.max_batch = 8;
    s.state_block_rows = 1;
    s.slot_lo = 9;
    s.slot_hi = 16;
    s.snapshot_row_lo = 9;
    s.page_tokens = 16;
    s.kv_pool = Some(pool);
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

fn make_cached_entry(slot: i64, lease: ember_core::PageLease, seq: u64) -> CachedPrefix {
    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    let count = pages.len();
    CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: vec![(5000 + slot) as u32; count * 16].into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot,
        page_base: pages[0] as i64,
        pages,
        lease: Some(lease),
        stored_pages: count,
        page_count: count,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used: seq,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
    }
}

#[test]
fn failed_commit_barrier_does_not_release_a_finished_owners_source() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let mut epoch = DualModeEpochState::new(dm.clone(), NarrowGraphMenu::default());
    let pool = PagePool::new(8);
    let mut serving = make_serving(0, &world, pool.clone());
    let lease = pool.lease(1).unwrap();
    let pid = lease.pages()[0] as u32;
    let snap = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 9),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 16,
        pending_token: Some(1),
        penalties_active: false,
        page_ids: vec![pid],
        block_digests: vec![test_digest(9)],
    };
    let geom = TransferGeometry {
        page_tokens: 16,
        ..Default::default()
    };
    let empty = [BTreeSet::new(), BTreeSet::new()];
    let plan = Arc::new(plan_wide_to_narrow(&[snap], 2, &empty, &[8, 8], 8, geom).unwrap());
    let mirror = serving.begin_rank_phase1(&mut epoch, plan.clone()).unwrap();
    serving.release_leased_pages(lease);
    let held = pool.free_pages();
    dm.abort("peer failed before Phase-2a synchronization".into());
    assert!(serving
        .commit_rank_phase2(&mut epoch, Some(mirror), &plan, &[], &[], &mut [])
        .is_err());
    serving.cleanup_dual_mode_epoch(&mut epoch);
    assert!(serving.context_dead && serving.abandoned_launch);
    assert!(pool.frozen());
    assert_eq!(pool.free_pages(), held);
    assert!(serving.phase1_source_hold.active_pages.contains(&pid));
}

fn test_digest(seed: u8) -> BlockDigest {
    let mut d = [0u8; 16];
    d[0] = seed;
    d[15] = seed.wrapping_mul(37).wrapping_add(11);
    d
}

#[derive(Default)]
struct CountingClearDevice {
    clears: std::sync::Mutex<Vec<u64>>,
}

impl KvClearDevice for CountingClearDevice {
    fn clear_bytes(&self, va: u64, _len: usize) -> anyhow::Result<()> {
        self.clears.lock().unwrap().push(va);
        Ok(())
    }

    fn fence_stream(&self, _stream: u64) -> anyhow::Result<()> {
        Ok(())
    }
}

#[test]
fn wide_rebalance_skips_during_in_flight_phase1_mirror() {
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    register_two_rank_peer_memory(&dm, 32);

    let pool = PagePool::with_hygiene(32, KvHygiene::Off);
    let mut s0 = make_serving(0, &world, pool);
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // Enter Wide and trigger `BeginNarrowMirror` so `mirror_in_flight() == true`.
    dm.force_widen();
    for _ in 0..3 {
        let _ = dm.observe_wave(DualModeObservation {
            active_lanes: 1,
            active_fleet_pages: 2,
            pages_per_rank: 256,
            min_peer_free_pages: 128,
            pending_mirror_pages: 1,
        });
    }
    assert!(dm.mirror_in_flight());

    // Even on a rebalance check boundary (`wide_step = 8`) with only Rank 0
    // calling `try_wide_rebalance_step` (no peer thread!), the in-flight Phase-1
    // guard must early-return `Ok(0)` BEFORE touching the rebalance barrier.
    let mut lives = Vec::new();
    let moved = s0
        .try_wide_rebalance_step(&world, &mut epoch, &mut lives, 8, 0)
        .expect("mirror_in_flight guard skips rebalance cleanly");
    assert_eq!(moved, 0);
    assert_eq!(
        world.wide_rebalance().stats().checks_total,
        0,
        "rebalance Phase-0 barrier must not run while mirror_in_flight is true"
    );

    // Same guard must also trigger if `epoch.phase1.is_some()` even after
    // `mirror_in_flight` clears (defensive belt-and-suspenders).
    dm.abort_in_flight_mirror();
    assert!(!dm.mirror_in_flight());
    epoch.phase1 = Some(RankPhase1Mirror {
        pinned_blocks: Vec::new(),
        allocated_phase1: Vec::new(),
        phase1_bytes: 0,
        event_recorded: true,
    });
    let moved2 = s0
        .try_wide_rebalance_step(&world, &mut epoch, &mut lives, 16, 0)
        .expect("epoch.phase1 guard skips rebalance cleanly");
    assert_eq!(moved2, 0);
    assert_eq!(world.wide_rebalance().stats().checks_total, 0);
}

#[test]
fn phase1_source_hold_defers_lane_release_strict_clear_and_cache_eviction_until_release() {
    let world = make_two_rank_world();
    let pool = PagePool::with_hygiene(24, KvHygiene::Strict);
    let mut s0 = make_serving(0, &world, pool.clone());
    s0.hygiene = KvHygiene::Strict;
    s0.kv_planes = vec![KvPlane::single_segment(0x1000_0000, 256, 24)];
    let probe = Rc::new(CountingClearDevice::default());
    s0.clear_probe = Some(Rc::clone(&probe) as Rc<dyn KvClearDevice>);

    // 1. Existing cached prefix (slot 9) holds page A; active owner lane owns
    //    pages B & C; a second freshly-evicted entry (slot 10) holds page D.
    let lease_a = pool.lease(1).expect("lease A");
    let pid_a = lease_a.pages()[0] as u32;
    s0.cached.push_back(make_cached_entry(9, lease_a, 1));

    let lease_bc = pool.lease(2).expect("lease B+C");
    let pid_b = lease_bc.pages()[0] as u32;
    let pid_c = lease_bc.pages()[1] as u32;

    let lease_d = pool.lease(1).expect("lease D");
    let pid_d = lease_d.pages()[0] as u32;
    let fresh_entry_d = make_cached_entry(10, lease_d, 2);

    // Unrelated lane lease (page E) must NOT be delayed.
    let lease_e = pool.lease(1).expect("lease E");
    let free_after_all = pool.free_pages();

    let lid = dual_mode_lane_id(0, 77);
    let snap = WideLaneSnapshot {
        lane_id: lid,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 4 * 16,
        pending_token: Some(1),
        penalties_active: false,
        page_ids: vec![pid_a, pid_b, pid_c, pid_d],
        block_digests: vec![
            test_digest(1),
            test_digest(2),
            test_digest(3),
            test_digest(4),
        ],
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = plan_wide_to_narrow(&[snap], 2, &empty, &[16, 16], 8, geom).expect("plan");
    assert_eq!(plan.phase1_page_copy_digests.len(), 4);

    // Arm Phase-1 source hold on Rank 0.
    s0.arm_phase1_source_hold(&plan);
    assert!(s0.phase1_source_hold.is_active());
    assert!(
        s0.cached[0].in_use,
        "existing SessionCache entry backing pid_a must be reader-pinned during Phase 1"
    );

    // Unrelated lease E clears & returns immediately.
    s0.release_leased_pages(lease_e);
    assert_eq!(pool.free_pages(), free_after_all + 1);
    assert_eq!(probe.clears.lock().unwrap().len(), 1);

    // Finishing owner lane holding [pid_b, pid_c] must have its lease deferred
    // (NOT cleared by Strict hygiene, NOT returned to kv_pool).
    let (sock, _peer) = loopback_pair();
    let mut lane = crate::serve::tests::test_live(crate::serve::NetConn::new(sock));
    lane.pages = vec![pid_b as i32, pid_c as i32];
    lane.pool_lease = Some(lease_bc);
    s0.release_lane_pages(&mut lane);
    assert!(lane.pool_lease.is_none());
    assert_eq!(
        pool.free_pages(),
        free_after_all + 1,
        "active Phase-1 source pages B+C must stay leased while peers read over BAR1"
    );
    assert_eq!(
        probe.clears.lock().unwrap().len(),
        1,
        "Strict hygiene must NOT zero Phase-1 source pages B+C while DMA is in flight"
    );

    // Evicting freshly-created cached entry D (holding pid_d) must ALSO be
    // deferred without clearing or dropping its lease.
    s0.clear_released_entries(vec![fresh_entry_d]);
    assert_eq!(pool.free_pages(), free_after_all + 1);
    assert_eq!(probe.clears.lock().unwrap().len(), 1);
    assert_eq!(s0.phase1_source_hold.held_leases.len(), 1);
    assert_eq!(s0.phase1_source_hold.held_entries.len(), 1);

    // Once peers finish `p2p_stream` + world barrier, releasing the hold must
    // unpin slot 9, Strict-clear B+C+D, and return all 3 deferred pages to pool.
    s0.resident_chain_index.ensure_synced(&s0.cached, 16);
    let structure = s0.cached.structural_epoch();
    s0.release_phase1_source_hold();
    assert_eq!(s0.cached.structural_epoch(), structure);
    assert_eq!(
        s0.resident_chain_index
            .try_find_slot_deque_index(&s0.cached, 9),
        Some(Some(0)),
        "clean release must leave the next indexed lookup hot"
    );
    assert!(!s0.phase1_source_hold.is_active());
    assert!(
        !s0.cached[0].in_use,
        "slot 9 reader pin must be released after Phase-1 sync"
    );
    assert_eq!(
        pool.free_pages(),
        free_after_all + 4,
        "all 3 deferred pages (B, C, D) must return cleanly on release_phase1_source_hold"
    );
    // Strict clears may coalesce contiguous B+C into 1 range, so check >= 3
    // clears total (E + B/C + D) and zero clears while held.
    assert!(
        probe.clears.lock().unwrap().len() >= 3,
        "Strict hygiene must clear deferred pages B, C, D after release_phase1_source_hold"
    );
}

#[test]
fn abort_rank_phase1_world_syncs_releases_source_hold_and_harvests_vram_blocks_for_zero_byte_retry()
{
    let world = make_two_rank_world();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    // Two-tier pool on follower Rank 1: 8 VRAM pages (0..8) + 8 HostVmm pages (8..16).
    // Rank 0 has 16 VRAM pages. PeerMemoryTable maps 16 pages so VRAM blocks
    // (< 8) are BAR1-eligible while any HostVmm or snapshot-aliased page is skipped.
    register_two_rank_peer_memory(&dm, 16);

    let pool0 = PagePool::with_hygiene(16, KvHygiene::Off);
    let pool1 = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);

    let owner_lease = pool0.lease(3).expect("owner 3 pages");
    let src_pids: Vec<u32> = owner_lease.pages().iter().map(|&p| p as u32).collect();
    let digests = vec![test_digest(10), test_digest(11), test_digest(12)];
    let lid = dual_mode_lane_id(0, 99);
    let snap = WideLaneSnapshot {
        lane_id: lid,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 3 * 16,
        pending_token: Some(7),
        penalties_active: false,
        page_ids: src_pids.clone(),
        block_digests: digests.clone(),
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = Arc::new(
        plan_wide_to_narrow(std::slice::from_ref(&snap), 2, &empty, &[16, 16], 8, geom)
            .expect("initial plan"),
    );
    assert_eq!(plan.phase1_page_copies.len(), 3);
    assert_eq!(plan.phase1_page_copy_digests, digests);

    let mut owner_lease_opt = Some(owner_lease);
    let free0_while_leased = pool0.free_pages();

    let (harvested_blocks, r1_cached_set) = std::thread::scope(|scope| {
        let world0 = Arc::clone(&world);
        let world1 = Arc::clone(&world);
        let dm0 = Arc::clone(&dm);
        let dm1 = Arc::clone(&dm);
        let plan0 = Arc::clone(&plan);
        let plan1 = Arc::clone(&plan);
        let pool0_t = pool0.clone();
        let pool1_t = pool1.clone();
        let src_pids_t = src_pids.clone();
        let digests_t = digests.clone();

        let h0 = scope.spawn(move || {
            let mut s0 = make_serving(0, &world0, pool0_t.clone());
            let mut ep0 = DualModeEpochState::new(dm0, NarrowGraphMenu::default());
            let p1 = s0.begin_rank_phase1(&mut ep0, plan0).expect("r0 phase1");
            // Simulate owner lane finishing mid-Phase-1: lease must stay held
            // until `abort_rank_phase1_world` crosses the world barrier!
            let (sock, _peer) = loopback_pair();
            let mut lane = crate::serve::tests::test_live(crate::serve::NetConn::new(sock));
            lane.pages = src_pids_t.iter().map(|&p| p as i32).collect();
            lane.pool_lease = owner_lease_opt.take();
            s0.release_lane_pages(&mut lane);
            assert_eq!(
                pool0_t.free_pages(),
                free0_while_leased,
                "owner pages must remain held until world barrier in abort_rank_phase1_world"
            );

            s0.abort_rank_phase1_world(&ep0, p1, true)
                .expect("r0 abort world");
            assert!(
                !s0.phase1_source_hold.is_active(),
                "owner source hold must be released after world barrier"
            );
            assert_eq!(
                pool0_t.free_pages(),
                free0_while_leased + 3,
                "owner pages must return cleanly to pool0 after abort barrier"
            );
        });

        let h1 = scope.spawn(move || {
            let mut s1 = make_serving(1, &world1, pool1_t);
            // Mark page 0 on Rank 1 as snapshot-aliased so we also prove alias-safety
            // during abort harvesting (page 0 must NOT be inserted into peer_block_cache).
            s1.snapshot_pages.push(0..1);
            let mut ep1 = DualModeEpochState::new(dm1, NarrowGraphMenu::default());
            let p1 = s1.begin_rank_phase1(&mut ep1, plan1).expect("r1 phase1");
            assert_eq!(p1.allocated_phase1.len(), 3);
            let aliased_hit = p1
                .allocated_phase1
                .iter()
                .filter(|(c, _, _)| c.dst_page_id == 0)
                .count();

            s1.abort_rank_phase1_world(&ep1, p1, true)
                .expect("r1 abort world");

            let expected_harvested = 3 - aliased_hit;
            assert_eq!(
                s1.peer_block_cache.len(),
                expected_harvested,
                "clean AbortPhase1Mirror must harvest all non-aliased VRAM blocks into peer_block_cache"
            );
            for (i, d) in digests_t.iter().enumerate() {
                if let Some(pid) = s1.peer_block_cache.lookup_page(*d) {
                    assert_ne!(
                        pid, 0,
                        "snapshot-aliased page 0 must never be harvested into peer_block_cache"
                    );
                    assert!(
                        pid < 8,
                        "only physical VRAM blocks (< 8) may be harvested for block {i}"
                    );
                }
            }
            let cached_set: BTreeSet<BlockDigest> = s1.peer_block_cache.digests().collect();
            (s1.peer_block_cache.len(), cached_set)
        });

        h0.join().expect("rank 0");
        h1.join().expect("rank 1")
    });

    assert!(harvested_blocks >= 2);
    // Re-plan `Wide -> Narrow` immediately after the abort using Rank 1's
    // harvested `peer_block_cache`: every harvested block converts into a
    // zero-byte `PeerCachedPageBind` instead of re-copying over BAR1 P2P!
    let cached_sets = [BTreeSet::new(), r1_cached_set];
    let retry_plan =
        plan_wide_to_narrow(&[snap], 2, &cached_sets, &[16, 16], 8, geom).expect("retry plan");
    assert_eq!(retry_plan.prefix_reused_pages, harvested_blocks);
    assert_eq!(retry_plan.phase1_page_copies.len(), 3 - harvested_blocks);
}

#[test]
fn plan_wide_to_narrow_exhaustion_cancels_unstarted_mirror_without_fake_starts_or_aborts() {
    let mut policy = DualModePolicy::for_narrow_lanes(2, 8);
    policy.enter_max_lanes = 4;
    policy.leave_above_lanes = 4;
    policy.enter_dwell_rounds = 3;
    policy.min_free_pages_per_peer = 1;
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.force_widen();
    let menu = Arc::new(NarrowGraphMenu::default());

    let mk_lane = |uid: u64, owner: usize, blocks: usize| DualModeLaneReport {
        lane_id: dual_mode_lane_id(owner, uid),
        owner_rank: owner,
        slot: uid as usize,
        narrow_slot: None,
        generation: 1,
        consumed_tokens: blocks * 16,
        pending_token: Some(1),
        penalties_active: false,
        sampling: None,
        budget: 16,
        eos_count: 0,
        grammar_mask: None,
        is_prefill: false,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: false,
        is_spec_ready: true,
        is_dense_ready: false,
        spec_ceiling: 2,
        width_one: false,
        mask: None,
        block_digests: Arc::from(
            (0..blocks)
                .map(|b| test_digest((uid as u8).wrapping_add(b as u8)))
                .collect::<Vec<_>>(),
        ),
        page_ids: (0..blocks as u32).collect(),
    };
    let mk_report = |rank: usize,
                     world_step: u64,
                     lanes: Vec<DualModeLaneReport>,
                     free_pages: usize| DualModeRankReport {
        generation: 1,
        world_step,
        rank,
        owned_lane_count: lanes.len(),
        lanes,
        new_joins: Vec::new(),
        retired_lanes: Vec::new(),
        active_pages: 4,
        free_pages,
        reclaimable_pages: 0,
        pages_per_rank: 1024,
        page_tokens: 16,
        lookahead_tokens: 2,
        slot_capacity: 8,
        deferred_joins: 0,
        continuous: true,
        phase1_ready: false,
        submission: 0,
        cached_blocks: Arc::new(BTreeSet::new()),
        narrow_menu: Arc::clone(&menu),
        mask_requires_wide: false,
        mirror_kv_exhausted: false,
        sharded_kv_host_vmm_blocked: false,
        sharded_kv_exhausted_lanes: Vec::new(),
        sharded_logical_pages: Default::default(),
        exact_resume_enabled: false,
        pending_host_returns: 0,
        owned_prefill_work: Vec::new(),
        prefill_chunk_tokens: 0,
        epoch_sync: None,
        dual_mode: Some(Arc::clone(&dm)),
    };

    let world = make_two_rank_world();
    let epoch_sync = world.dp_ep_epoch_sync();
    let run_round = |step: u64,
                     r0_lanes: Vec<DualModeLaneReport>,
                     r1_lanes: Vec<DualModeLaneReport>,
                     r1_free: usize|
     -> Arc<DualModeStepDecision> {
        let rep0 = mk_report(0, step, r0_lanes, 100);
        let rep1 = mk_report(1, step, r1_lanes, r1_free);
        std::thread::scope(|scope| {
            let dm0 = Arc::clone(&dm);
            let dm1 = Arc::clone(&dm);
            let es0 = Arc::clone(&epoch_sync);
            let es1 = Arc::clone(&epoch_sync);
            let h0 = scope.spawn(move || dm0.agree_step(0, rep0, es0).expect("r0 agree"));
            let h1 = scope.spawn(move || dm1.agree_step(1, rep1, es1).expect("r1 agree"));
            let d0 = h0.join().expect("join r0");
            let _d1 = h1.join().expect("join r1");
            d0
        })
    };

    // Lane on Rank 0 needs 10 whole pages on Rank 1, but Rank 1 only has 4 free
    // pages (>= min_free_pages_per_peer + 1 = 2, so dwell reaches 3 and tries
    // `plan_wide_to_narrow`, which fails with `PeerKvExhausted`).
    let l0 = mk_lane(1, 0, 10);
    for step in 1..=6u64 {
        assert!(matches!(
            run_round(step, vec![l0.clone()], Vec::new(), 4).as_ref(),
            DualModeStepDecision::RunWideStep { .. }
        ));
    }
    let stats = dm.health_snapshot().stats;
    assert_eq!(
        stats.mirror_starts, 0,
        "failed plan_wide_to_narrow must undo optimistic mirror_starts"
    );
    assert_eq!(
        stats.mirror_aborts, 0,
        "failed plan_wide_to_narrow before DMA launch must not record fake mirror_aborts"
    );
    assert!(!dm.mirror_in_flight());

    // Once Rank 1 frees enough pages (20 >= 10), dwell 3 rounds launches a real
    // `BeginPhase1Mirror` (`mirror_starts == 1`), and a true post-start burst
    // (`5 > enter_max_lanes = 4`) still records `mirror_aborts == 1`.
    for i in 0..3u64 {
        let dec = run_round(10 + i, vec![l0.clone()], Vec::new(), 20);
        if i < 2 {
            assert!(matches!(
                dec.as_ref(),
                DualModeStepDecision::RunWideStep { .. }
            ));
        } else {
            assert!(matches!(
                dec.as_ref(),
                DualModeStepDecision::BeginPhase1Mirror { .. }
            ));
        }
    }
    assert_eq!(dm.health_snapshot().stats.mirror_starts, 1);
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 0);

    match run_round(
        20,
        vec![l0, mk_lane(2, 0, 2), mk_lane(3, 0, 2)],
        vec![mk_lane(4, 1, 2), mk_lane(5, 1, 2)],
        20,
    )
    .as_ref()
    {
        DualModeStepDecision::AbortPhase1Mirror { reason, .. } => {
            assert_eq!(*reason, TransitionReason::BurstResumedDuringMirror);
        }
        other => panic!("expected AbortPhase1Mirror on true burst, got {other:?}"),
    }
    assert_eq!(dm.health_snapshot().stats.mirror_starts, 1);
    assert_eq!(dm.health_snapshot().stats.mirror_aborts, 1);
}

struct MockPhase1VmmBackend {
    next_event: u64,
}

impl MockPhase1VmmBackend {
    fn new() -> Self {
        Self { next_event: 1 }
    }
}

impl crate::session::vmm_migrate::VmmCopyBackend for MockPhase1VmmBackend {
    fn copy_dtod_async(
        &mut self,
        _stream: u64,
        _dst_va: u64,
        _src_va: u64,
        _bytes: usize,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn event_create_disable_timing(&mut self) -> anyhow::Result<u64> {
        let id = self.next_event;
        self.next_event += 1;
        Ok(id)
    }

    fn event_record(&mut self, _event: u64, _stream: u64) -> anyhow::Result<()> {
        Ok(())
    }

    fn event_query(&mut self, _event: u64) -> anyhow::Result<bool> {
        Ok(true)
    }

    fn event_sync(&mut self, _event: u64) -> anyhow::Result<()> {
        Ok(())
    }

    fn event_destroy(&mut self, _event: u64) -> anyhow::Result<()> {
        Ok(())
    }

    fn stream_wait_event(&mut self, _stream: u64, _event: u64) -> anyhow::Result<()> {
        Ok(())
    }

    fn stream_sync(&mut self, _stream: u64) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Regression for `rev#10970` / `rev#10971` (#1): if a live owner lane finishes
/// mid-Phase-1 and publishes a brand-new unpinned `CachedPrefix` owning
/// `phase1_source_hold.active_pages` (not yet present when
/// `arm_phase1_source_hold` ran), `step_vmm_tier_maintenance_with` MUST skip
/// `HostVmm` demotion until `release_phase1_source_hold` runs so the VRAM pages
/// being read over BAR1 are never demoted and returned to `kv_pool`.
#[test]
fn phase1_source_hold_blocks_vmm_demotion_of_mid_phase1_published_prefix() {
    use crate::session::vmm_controller::{VmmTierRuntime, VmmTierRuntimeConfig};
    use crate::session::vmm_tier::VmmPlaneDescriptor;
    use ember_core::PageTier;

    let world = make_two_rank_world();
    let pool = PagePool::with_tiers(10, 10, KvHygiene::Off, PageAllocPolicy::Buddy);
    let planes = vec![
        VmmPlaneDescriptor {
            name: "kv_latent".to_owned(),
            va: 0x10_0000_0000,
            page_bytes: 65_536,
            total_pages: 20,
            pinned_in_vram: false,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        },
        VmmPlaneDescriptor {
            name: "kv.index_page".to_owned(),
            va: 0x20_0000_0000,
            page_bytes: 8_192,
            total_pages: 20,
            pinned_in_vram: true,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        },
    ];
    let mut runtime = VmmTierRuntime::new_mock(
        planes,
        10,
        10,
        0xD00D,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("mock vmm runtime");
    let mut backend = MockPhase1VmmBackend::new();

    let mut serving = make_serving(0, &world, pool.clone());
    serving.session_cache = true;
    serving.stream = 0xBEEF;

    // Simulate a live owner lane holding 9 of 10 VRAM pages (`90% >= 85%`
    // default `demote_high_water_bps`) when `BeginPhase1Mirror` arms the hold.
    let live_lease = pool
        .lease_in_tier(PageTier::Vram, 9)
        .expect("vram live lease");
    let src_pages: Vec<u32> = live_lease.pages().iter().map(|&p| p as u32).collect();
    let snap = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 1),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: src_pages.len() * 16,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: (0..src_pages.len())
            .map(|i| test_digest((i + 1) as u8))
            .collect(),
        page_ids: src_pages.clone(),
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = plan_wide_to_narrow(std::slice::from_ref(&snap), 2, &empty, &[20, 20], 8, geom)
        .expect("phase1 plan");

    serving.arm_phase1_source_hold(&plan);
    assert!(serving.phase1_source_hold.is_active());
    assert!(
        serving.phase1_source_hold.pinned_seqs.is_empty(),
        "entry did not exist in self.cached when arm_phase1_source_hold ran"
    );

    // Mid-Phase-1: owner lane finishes and publishes a brand-new unpinned
    // `CachedPrefix` owning the exact `src_pages` being read over BAR1.
    serving
        .cached
        .push_back(make_cached_entry(10, live_lease, 1));
    assert!(!serving.cached[0].in_use);

    // VMM maintenance under 90% VRAM pressure MUST NOT demote while the hold is armed.
    let held_rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        held_rep.pages_demoted, 0,
        "VMM maintenance must not demote newly published VRAM source pages during Phase-1 mirror"
    );
    let pages_after_held: Vec<u32> = serving.cached[0].pages.iter().map(|&p| p as u32).collect();
    assert_eq!(
        pages_after_held, src_pages,
        "VRAM source page IDs must remain untouched while Phase-1 BAR1 reads are in flight"
    );

    // Once Barrier 1 / abort releases `phase1_source_hold`, VMM demotion resumes.
    serving.release_phase1_source_hold();
    let after_rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert!(
        after_rep.pages_demoted > 0,
        "VMM maintenance should resume demoting cold VRAM prefixes once Phase-1 hold releases"
    );
}

/// Regression for `rev#10971` (#2): when an evicted `CachedPrefix` overlaps
/// `phase1_source_hold.active_pages`, `clear_released_entries` MUST retire its
/// `DualModeWorldState` parked checkpoint slot and credit `reply_released`
/// *immediately* before deferring KV page reclamation, and later flushing
/// `held_entries` in `release_phase1_source_hold` MUST NOT retire a newly
/// published entry reusing the same snapshot slot or double-count `reply_released`.
#[test]
fn phase1_source_hold_retires_p2p_slot_before_deferring_kv_pages_without_re_retiring_reused_slot() {
    let world = make_two_rank_world();
    let dm = world.dual_mode_arc().expect("installed dual mode");

    let pool = PagePool::new(16);
    let mut serving = make_serving(0, &world, pool.clone());

    let lease = pool.lease(2).expect("evicted reply lease");
    let src_pages: Vec<u32> = lease.pages().iter().map(|&p| p as u32).collect();
    let mut reply_entry = make_cached_entry(10, lease, 1);
    reply_entry.link = Some(crate::serve::cache::ChainLink {
        parent: Some(9),
        reply: true,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });
    assert!(reply_entry.is_reply());

    // Register the old entry at snapshot slot 10 in `DualModeWorldState`.
    let old_cid = dm.register_parked_checkpoint(
        0,
        32,
        vec![test_digest(1), test_digest(2)],
        Vec::new(),
        src_pages.clone(),
        Some(10),
    );
    assert_ne!(old_cid, 0);
    assert_eq!(dm.parked_checkpoint_count(), 1);

    // Arm `phase1_source_hold` for `src_pages`.
    let snap = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 1),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 32,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: vec![test_digest(1), test_digest(2)],
        page_ids: src_pages.clone(),
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = plan_wide_to_narrow(std::slice::from_ref(&snap), 2, &empty, &[16, 16], 8, geom)
        .expect("phase1 plan");
    serving.arm_phase1_source_hold(&plan);

    let free_before_evict = pool.free_pages();
    serving.clear_released_entries(vec![reply_entry]);

    // 1. P2P slot advertisement is retired immediately and `reply_released` is credited once.
    assert_eq!(
        dm.parked_checkpoint_count(),
        0,
        "evicted snapshot slot must retire from DualModeWorldState before deferring KV pages"
    );
    assert_eq!(serving.prefix_hook.metrics().reply_released, 1);
    // 2. Underlying KV pages remain held until Barrier 1.
    assert_eq!(
        pool.free_pages(),
        free_before_evict,
        "KV pages overlapping Phase-1 source hold must remain leased until release"
    );
    assert_eq!(serving.phase1_source_hold.held_entries.len(), 1);

    // 3. A new lane reuses snapshot slot 10 before Barrier 1 and publishes a new checkpoint.
    let fresh_lease = pool.lease(2).expect("fresh slot-10 lease");
    let fresh_pages: Vec<u32> = fresh_lease.pages().iter().map(|&p| p as u32).collect();
    let new_cid = dm.register_parked_checkpoint(
        0,
        32,
        vec![test_digest(9), test_digest(10)],
        Vec::new(),
        fresh_pages,
        Some(10),
    );
    assert_ne!(new_cid, 0);
    assert_eq!(dm.parked_checkpoint_count(), 1);

    // 4. Releasing the Phase-1 hold frees the deferred old KV pages without
    //    retiring the new slot-10 checkpoint or double-counting `reply_released`.
    serving.release_phase1_source_hold();
    assert_eq!(
        pool.free_pages(),
        free_before_evict,
        "old 2 pages freed while fresh 2-page lease stays held"
    );
    assert_eq!(
        dm.parked_checkpoint_count(),
        1,
        "flushing held Phase-1 entries must not retire a newly published entry reusing slot 10"
    );
    assert_eq!(
        serving.prefix_hook.metrics().reply_released,
        1,
        "reply_released must not be double-counted on Phase-1 hold flush"
    );
    drop(fresh_lease);
    assert_eq!(pool.free_pages(), 16);
}

/// Regression for `rev#10971` (#3): if a `SessionCache` entry pinned by
/// `arm_phase1_source_hold` is invalidated mid-Phase-1 (`entry.poisoned = true`,
/// deferred while `entry.in_use == true`), `release_phase1_source_hold` MUST
/// retire the newly unpinned poisoned entry and its descendants via
/// `retire_poisoned_releasing` instead of leaving them stranded in `self.cached`.
#[test]
fn release_phase1_source_hold_retires_poisoned_entry_and_descendant_chain() {
    let world = make_two_rank_world();
    let pool = PagePool::new(16);
    let mut serving = make_serving(0, &world, pool.clone());

    let parent_lease = pool.lease(2).expect("parent lease");
    let src_pages: Vec<u32> = parent_lease.pages().iter().map(|&p| p as u32).collect();
    let mut parent = make_cached_entry(10, parent_lease, 1);
    parent.link = Some(crate::serve::cache::ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: true,
        shared_or_forked: false,
        reused: true,
    });
    let child_lease = pool.lease(1).expect("child lease");
    let mut child = make_cached_entry(11, child_lease, 2);
    child
        .pages
        .splice(0..0, src_pages.iter().map(|&p| p as i32));
    child.stored_pages = child.pages.len();
    child.page_count = child.pages.len();
    child.link = Some(crate::serve::cache::ChainLink {
        parent: Some(10),
        reply: false,
        stored_alloc: 2,
        stored_turns: 2,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });
    serving.cached.push_back(parent);
    serving.cached.push_back(child);
    assert_eq!(pool.free_pages(), 13);

    let snap = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 1),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 32,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: vec![test_digest(1), test_digest(2)],
        page_ids: src_pages,
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = plan_wide_to_narrow(std::slice::from_ref(&snap), 2, &empty, &[16, 16], 8, geom)
        .expect("phase1 plan");

    // Arm hold -> both parent (owns pages) and child (lists parent pages) are pinned.
    serving.arm_phase1_source_hold(&plan);
    assert!(serving.cached[0].in_use);
    assert!(serving.cached[1].in_use);

    // Mid-Phase-1 invalidation poisons parent (cannot remove yet because `in_use`).
    serving.invalidate_prefix_entry(10, "mid-phase1 refusal");
    assert_eq!(serving.cached.len(), 2);
    assert!(serving.cached[0].poisoned);
    assert_eq!(pool.free_pages(), 13);

    // Releasing the Phase-1 hold unpins both and retires the entire poisoned chain.
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, 16);
    serving.release_phase1_source_hold();
    assert!(
        serving.cached.is_empty(),
        "poisoned parent and descendant chain must be retired on release_phase1_source_hold"
    );
    assert_eq!(
        pool.free_pages(),
        16,
        "all 3 KV pages from retired poisoned chain must return to kv_pool"
    );
    assert_eq!(serving.prefix_hook.metrics().invalidations, 2);
}

/// Regression for `rev#10972`/`rev#10974` (`cache.rs:2661` `drop(prefix_share)`):
/// when a cold live owner lane finishes mid-Phase-1 and chains under an existing
/// shared-head parent (`lease_offset > 0`), the split `prefix_share` MUST route
/// through `release_leased_pages` into `phase1_source_hold.held_leases` instead
/// of raw-dropping BAR1 source pages back to `kv_pool` before Barrier 1.
#[test]
fn phase1_source_hold_defers_split_prefix_share_on_child_checkpoint_store() {
    let world = make_two_rank_world();
    let pool = PagePool::new(16);
    let mut serving = sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.generation = 1;
    serving.max_batch = 8;
    serving.state_block_rows = 1;
    serving.slot_lo = 9;
    serving.slot_hi = 16;
    serving.snapshot_row_lo = 9;
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    for (name, kind) in [
        ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
        ("restore1", crate::contract_stage::kind::RESTORE),
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            });
    }

    // Seed a 2-page (32-token) resident shared-head parent at slot 10 (`ids.len() > boundary`).
    let parent_ids: Vec<u32> = (100..133).collect();
    let mut parent_lease = pool.lease(2).expect("parent lease");
    let parent_pages: Vec<i32> = parent_lease.pages().iter().map(|&p| p as i32).collect();
    let parent_base = i64::from(parent_pages[0]);
    assert!(serving.prefix_store_with_dense_and_salt(
        &parent_ids,
        32,
        32,
        false,
        10,
        parent_base,
        &parent_pages,
        Some(&mut parent_lease),
        parent_pages.len(),
        StateArm::Dense,
        &[],
        false,
        false,
        None,
    ));

    // Cold live owner lane holds 4 leased pages `[p0, p1, p2, p3]` for a 65-token prompt
    // sharing the 32-token parent head (`lease_offset = 2`, boundary 64).
    let child_ids: Vec<u32> = (100..165).collect();
    let mut child_lease = pool.lease(4).expect("child lease");
    let child_pages_i32: Vec<i32> = child_lease.pages().iter().map(|&p| p as i32).collect();
    let child_pages_u32: Vec<u32> = child_pages_i32.iter().map(|&p| p as u32).collect();
    let child_base = i64::from(child_pages_i32[0]);

    let snap = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 7),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 64,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: (0..4).map(|i| test_digest((i + 1) as u8)).collect(),
        page_ids: child_pages_u32.clone(),
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = plan_wide_to_narrow(std::slice::from_ref(&snap), 2, &empty, &[16, 16], 8, geom)
        .expect("phase1 plan");
    serving.arm_phase1_source_hold(&plan);
    assert!(serving.phase1_source_hold.is_active());

    let free_before_store = pool.free_pages();
    assert_eq!(free_before_store, 10);

    // Mid-Phase-1 child publish chains under slot 10 and splits off `[p0, p1]` as `prefix_share`.
    assert!(serving.prefix_store_with_dense_and_salt(
        &child_ids,
        64,
        64,
        false,
        11,
        child_base,
        &child_pages_i32,
        Some(&mut child_lease),
        child_pages_i32.len(),
        StateArm::Dense,
        &[],
        false,
        false,
        None,
    ));
    let child_entry = serving
        .cached
        .iter()
        .find(|e| e.slot == 11)
        .expect("child entry stored");
    assert_eq!(child_entry.parent_slot(), Some(10));

    // Split `prefix_share` (`[p0, p1]`) MUST be held in `phase1_source_hold.held_leases`,
    // NOT returned to `kv_pool` while peer BAR1 reads are in flight!
    assert_eq!(
        pool.free_pages(),
        free_before_store,
        "split prefix_share overlapping active Phase-1 source pages must not return to kv_pool before Barrier 1"
    );
    assert_eq!(serving.phase1_source_hold.held_leases.len(), 1);
    assert_eq!(
        serving.phase1_source_hold.held_leases[0].pages(),
        &[u64::from(child_pages_u32[0]), u64::from(child_pages_u32[1])]
    );

    // Releasing the Phase-1 hold returns the 2 deferred `prefix_share` pages to `kv_pool`.
    serving.release_phase1_source_hold();
    assert_eq!(
        pool.free_pages(),
        free_before_store + 2,
        "held prefix_share pages must return to kv_pool after Phase-1 hold releases"
    );
}

/// Regression for `rev#10975` NOTE 2: `clear_abandoned_lanes` must intercept
/// overlapping abandoned-lane leases into `phase1_source_hold.held_leases`
/// regardless of `kv_hygiene` mode so wave aborts during Phase 1 never return
/// or clear active BAR1 source pages before peers finish reading them.
#[test]
fn phase1_source_hold_defers_abandoned_lane_lease_until_release() {
    let world = make_two_rank_world();
    let pool = PagePool::new(16);
    let mut serving = make_serving(0, &world, pool.clone());
    serving.hygiene = KvHygiene::Off;

    let lease = pool.lease(3).expect("lane lease");
    let src_pages: Vec<u32> = lease.pages().iter().map(|&p| p as u32).collect();
    let snap = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 9),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 48,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: vec![test_digest(1), test_digest(2), test_digest(3)],
        page_ids: src_pages,
    };
    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };
    let plan = plan_wide_to_narrow(std::slice::from_ref(&snap), 2, &empty, &[16, 16], 8, geom)
        .expect("phase1 plan");
    serving.arm_phase1_source_hold(&plan);

    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.pool_lease = Some(lease);
    let mut lives = vec![live];

    let free_before = pool.free_pages();
    serving.clear_abandoned_lanes(&mut lives);
    drop(lives);

    assert_eq!(
        pool.free_pages(),
        free_before,
        "abandoned lane pages overlapping Phase-1 hold must stay leased until release_phase1_source_hold"
    );
    assert_eq!(serving.phase1_source_hold.held_leases.len(), 1);

    serving.release_phase1_source_hold();
    assert_eq!(pool.free_pages(), free_before + 3);
}

#[test]
fn phase1_active_page_probe_matches_legacy_oracle_across_all_tiers_and_boundaries() {
    use super::transfer_index::Phase1ActivePageProbe;
    use std::collections::HashSet;

    fn legacy_overlaps(active: &HashSet<u32>, entry: &CachedPrefix) -> bool {
        entry.lease.as_ref().is_some_and(|l| {
            l.pages()
                .iter()
                .any(|&p| u32::try_from(p).is_ok_and(|pid| active.contains(&pid)))
        }) || active.iter().any(|&pid| entry.owns_page(i64::from(pid)))
    }

    fn make_probe_entry(
        page_base: i64,
        stored_pages: usize,
        pages: Vec<i32>,
        lease: Option<ember_core::PageLease>,
    ) -> CachedPrefix {
        CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![1, 2, 3, 4].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 16,
            }),
            slot: 0,
            page_base,
            pages,
            lease,
            stored_pages,
            page_count: stored_pages,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        }
    }

    let pool = PagePool::new(16);
    let lease_5_6 = {
        let _skip = pool.lease(5).expect("skip 0..5");
        pool.lease(2).expect("lease 5..7")
    };

    let tiers: [(&str, Vec<u32>); 3] = [
        ("inline_bitset", vec![5, 64, 65, 4_000]),
        ("heap_bitset", vec![10, 50_000, 100_000, 200_000]),
        ("sorted_sparse", vec![0, 500_000, u32::MAX - 1, u32::MAX]),
    ];

    for (tier_name, pids) in tiers {
        let active: HashSet<u32> = pids.iter().copied().collect();
        let min_pid = *pids.iter().min().unwrap();
        let max_pid = *pids.iter().max().unwrap();
        let probe = Phase1ActivePageProbe::from_set(&active, min_pid, max_pid);
        match tier_name {
            "inline_bitset" => assert!(matches!(probe, Phase1ActivePageProbe::InlineBitset { .. })),
            "heap_bitset" => assert!(matches!(probe, Phase1ActivePageProbe::HeapBitset { .. })),
            "sorted_sparse" => assert!(matches!(probe, Phase1ActivePageProbe::Sorted { .. })),
            _ => unreachable!(),
        }

        // Contiguous range cases (empty `entry.pages`).
        let range_cases: Vec<(i64, usize)> = vec![
            (0, 0),
            (-10, 5),
            (-5, 6),
            (-5, 11),
            (0, 1),
            (0, 5),
            (4, 2),
            (5, 1),
            (6, 58),
            (63, 2),
            (64, 1),
            (66, 3_934),
            (3_999, 2),
            (4_000, 1),
            (4_001, 10),
            (9, 2),
            (11, 49_989),
            (49_999, 2),
            (199_999, 2),
            (200_001, 100),
            (499_999, 2),
            (500_001, 100),
            (i64::from(u32::MAX) - 2, 1),
            (i64::from(u32::MAX) - 1, 1),
            (i64::from(u32::MAX), 1),
            (i64::from(u32::MAX) + 1, 10),
            (i64::MAX - 2, 10),
        ];
        for (base, stored) in range_cases {
            let entry = make_probe_entry(base, stored, Vec::new(), None);
            assert_eq!(
                probe.overlaps_entry(&entry),
                legacy_overlaps(&active, &entry),
                "tier={tier_name} range=({base}, {stored})"
            );
        }

        // Explicit `entry.pages` cases (including 0, boundary hits, misses, and negative i32 bit patterns).
        let page_vec_cases: Vec<Vec<i32>> = vec![
            vec![0],
            vec![4, 6, 63, 66],
            vec![5],
            vec![65],
            vec![4_000],
            vec![50_000],
            vec![200_000],
            vec![500_000],
            vec![-1],
            vec![-2],
            vec![-3, 123_456],
            vec![i32::MAX],
        ];
        for pages in page_vec_cases {
            let entry = make_probe_entry(0, pages.len(), pages.clone(), None);
            assert_eq!(
                probe.overlaps_entry(&entry),
                legacy_overlaps(&active, &entry),
                "tier={tier_name} pages={pages:?}"
            );
        }

        // Lease-only overlap with disjoint `entry.pages`.
        let lease_clone = pool.lease(1).expect("disjoint lease");
        let entry_disjoint_lease = make_probe_entry(0, 1, vec![999_999], Some(lease_clone));
        assert_eq!(
            probe.overlaps_entry(&entry_disjoint_lease),
            legacy_overlaps(&active, &entry_disjoint_lease),
            "tier={tier_name} disjoint lease"
        );
    }

    // Lease overlap (`pages=[5, 6]`) when `entry.pages` does not contain 5 or 6.
    let active: HashSet<u32> = [5u32].into_iter().collect();
    let probe = Phase1ActivePageProbe::from_set(&active, 5, 5);
    let lease_only = make_probe_entry(0, 1, vec![999], Some(lease_5_6));
    assert!(probe.overlaps_entry(&lease_only));
    assert_eq!(
        probe.overlaps_entry(&lease_only),
        legacy_overlaps(&active, &lease_only)
    );
}

#[test]
fn arm_and_release_phase1_source_hold_inline_and_fast_hash_paths() {
    let world = make_two_rank_world();
    let pool = PagePool::new(512);
    let mut serving = make_serving(0, &world, pool.clone());

    // Populate 256 cached entries: 128 explicit-page entries + 128 contiguous-range entries.
    let mut leases_pages: Vec<u32> = Vec::new();
    for i in 0..128usize {
        let lease = pool.lease(1).expect("entry lease");
        let pid = lease.pages()[0] as u32;
        leases_pages.push(pid);
        let entry = make_cached_entry(10 + i as i64, lease, (i + 1) as u64);
        serving.cached.push_back(entry);
    }
    for i in 0..128usize {
        let base = 10_000 + (i as i64) * 4;
        let mut entry = make_cached_entry(
            200 + i as i64,
            pool.lease(1).expect("range placeholder lease"),
            (129 + i) as u64,
        );
        entry.lease = None;
        entry.pages.clear();
        entry.page_base = base;
        entry.stored_pages = 4;
        serving.cached.push_back(entry);
    }
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, 16);

    let empty: [BTreeSet<BlockDigest>; 2] = [BTreeSet::new(), BTreeSet::new()];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::default()
    };

    // Pre-pin one entry (`seq == 4`) with an active reader to also verify
    // `shared_readers` `0 -> 1 -> 0` preservation alongside idle `in_use` pins.
    serving
        .cached
        .mutate_metadata_at(3, &mut serving.resident_chain_index, |e| e.claim_reader());

    // Case 1: 4 overlapping entries (<= 8 inline release path: 2 explicit + 2 contiguous range).
    let small_pages = vec![leases_pages[3], leases_pages[77], 10_008, 10_202];
    let snap_small = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 1),
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 64,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: (0..4).map(|k| test_digest(k + 1)).collect(),
        page_ids: small_pages,
    };
    let plan_small = plan_wide_to_narrow(
        std::slice::from_ref(&snap_small),
        2,
        &empty,
        &[512, 512],
        8,
        geom,
    )
    .expect("small phase1 plan");
    serving.arm_phase1_source_hold(&plan_small);
    assert_eq!(serving.phase1_source_hold.pinned_seqs.len(), 4);
    let expected_small = [4u64, 78, 131, 179];
    for entry in &serving.cached {
        let want_pinned = expected_small.contains(&entry.seq);
        assert_eq!(
            entry.in_use, want_pinned,
            "small arm in_use mismatch on seq={}",
            entry.seq
        );
        let want_shared = u32::from(entry.seq == 4);
        assert_eq!(
            entry.shared_readers, want_shared,
            "small arm shared_readers mismatch on seq={}",
            entry.seq
        );
    }
    serving.release_phase1_source_hold();
    for entry in &serving.cached {
        assert_eq!(
            entry.in_use,
            entry.seq == 4,
            "small release in_use mismatch on seq={}",
            entry.seq
        );
        assert_eq!(entry.shared_readers, 0);
    }
    serving
        .cached
        .mutate_metadata_at(3, &mut serving.resident_chain_index, |e| e.release_reader());
    assert!(!serving.cached[3].in_use);

    // Case 2: 16 overlapping entries (> 8 FastIntBuildHasher release path: 8 explicit + 8 contiguous).
    let mut wide_pages = Vec::with_capacity(16);
    let mut expected_wide = Vec::with_capacity(16);
    for k in 0..8usize {
        wide_pages.push(leases_pages[k * 10]);
        expected_wide.push((k * 10 + 1) as u64);
        wide_pages.push(10_000 + (k as u32 * 10) * 4 + 2);
        expected_wide.push((129 + k * 10) as u64);
    }
    let snap_wide = WideLaneSnapshot {
        lane_id: dual_mode_lane_id(0, 2),
        owner_rank: 0,
        owner_slot: 1,
        consumed_tokens: 256,
        pending_token: Some(1),
        penalties_active: false,
        block_digests: (0..16).map(|k| test_digest(k + 20)).collect(),
        page_ids: wide_pages,
    };
    let plan_wide = plan_wide_to_narrow(
        std::slice::from_ref(&snap_wide),
        2,
        &empty,
        &[512, 512],
        8,
        geom,
    )
    .expect("wide phase1 plan");
    serving.arm_phase1_source_hold(&plan_wide);
    assert_eq!(serving.phase1_source_hold.pinned_seqs.len(), 16);
    for entry in &serving.cached {
        let want_pinned = expected_wide.contains(&entry.seq);
        assert_eq!(
            entry.in_use, want_pinned,
            "wide arm in_use mismatch on seq={}",
            entry.seq
        );
        assert_eq!(entry.shared_readers, 0);
    }
    serving.release_phase1_source_hold();
    assert!(serving
        .cached
        .iter()
        .all(|e| !e.in_use && e.shared_readers == 0));
    assert!(!serving.phase1_source_hold.is_active());
}
