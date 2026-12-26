use super::*;

#[test]
fn step_vmm_tier_maintenance_proactively_evicts_cold_host_vmm_cushion_and_protects_pure_vram() {
    // 20 VRAM + 20 HostVmm: VRAM at 18/20 (90% >= 85% high water) and HostVmm
    // saturated at 20/20 (100% >= 95% L2 high water). Wave maintenance MUST:
    // 1. Evict the coldest idle HostVmm entries down to <= 92% (leaving >= 2
    //    pages cushion and enough room for the VRAM demotion step),
    // 2. Never evict pure-VRAM entries (even if older),
    // 3. Immediately demote cold VRAM pages into the freed L2 cushion so VRAM
    //    drops back toward `demote_low_water_bps` instead of stalling at 100% L2!
    let pool = PagePool::with_tiers(20, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_500;
    cfg.policy.demote_low_water_bps = 7_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(20, 20), 20, 20, 0xB100, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    // 14 pinned live VRAM + 4 cold idle VRAM (slot 10, oldest!) = 18/20 VRAM used.
    let _live_vram = pool.lease_in_tier(PageTier::Vram, 14).unwrap();
    let vram_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let vram_p: Vec<i32> = vram_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_vram = make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        vram_p,
        vram_l,
        None,
        false,
        false,
    );
    cold_vram.last_active_ms = 1; // older than L2 entries — pure-VRAM MUST NOT be L2-evicted!
    serving.cached.push_back(cold_vram);

    // Fill all 20 HostVmm pages with 5 entries × 4 pages (slot 20 coldest .. slot 24 warmest).
    for i in 0..5usize {
        let l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&pid| pid as i32).collect();
        let tok_base = (i as u32 + 1) * 100;
        let mut e = make_cached_entry(
            20 + i as i64,
            10 + i as u64,
            10 + i as u64,
            (tok_base..tok_base + 64).collect(),
            p,
            l,
            None,
            false,
            false,
        );
        e.last_active_ms = 10 + i as u64;
        serving.cached.push_back(e);
    }
    assert_eq!(pool.tier_stats().vram_in_use, 18);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 20);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep.evicted_host_vmm_entries, 1,
        "must evict exactly 1 coldest 4-page HostVmm entry to cover cushion + 4-page demote step"
    );
    assert_eq!(
        rep.pages_demoted, 4,
        "freed L2 cushion must immediately unlock cold VRAM -> HostVmm demotion"
    );
    assert!(
        serving.cached.iter().all(|e| e.slot != 20),
        "coldest HostVmm entry (slot 20) must be evicted first"
    );
    assert!(
        serving.cached.iter().any(|e| e.slot == 10),
        "pure-VRAM entry (slot 10) must be demoted to L2, never evicted by L2 cushion"
    );
    for warm_slot in 21..=24i64 {
        assert!(
            serving.cached.iter().any(|e| e.slot == warm_slot),
            "warmer HostVmm entry {warm_slot} must survive"
        );
    }
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert_eq!(
        pool.tier_stats().vram_in_use,
        14,
        "VRAM must return cleanly to 70% after L2 cushion unlocked demotion"
    );

    // Below 95% L2 occupancy (drop 2 HostVmm entries -> 12/20 = 60%): proactive L2
    // eviction MUST stay completely idle (`evicted_host_vmm_entries == 0`).
    serving.cached.retain(|e| e.slot != 21 && e.slot != 22);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 12);
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep2.evicted_host_vmm_entries, 0);
}

#[test]
fn reclaim_vram_to_host_vmm_evicts_cold_host_vmm_when_l2_full_so_live_lease_stays_in_vram() {
    // 8 VRAM + 8 HostVmm, BOTH tiers 100% full (`vram_free == 0`, `host_vmm_free == 0`).
    // `reclaim_vram_to_host_vmm_with(3)` must evict coldest idle HostVmm pages
    // FIRST, demote 3 cold VRAM pages into L2, drain them, and let `pool.lease(3)`
    // land 100% in GDDR7 VRAM rather than spilling a live lane onto PCIe!
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(8, 8);
    serving.cache_now_override = Some(600_000);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_vram_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_vram_p: Vec<i32> = cold_vram_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        cold_vram_p,
        cold_vram_l,
        None,
        false,
        false,
    ));

    let l2_cold_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_cold_p: Vec<i32> = l2_cold_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_cold = make_cached_entry(
        20,
        2,
        2,
        (100..164).collect(),
        l2_cold_p,
        l2_cold_l,
        None,
        false,
        false,
    );
    l2_cold.last_active_ms = 5;
    serving.cached.push_back(l2_cold);

    let l2_warm_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_warm_p: Vec<i32> = l2_warm_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_warm = make_cached_entry(
        21,
        3,
        30,
        (200..264).collect(),
        l2_warm_p,
        l2_warm_l,
        None,
        false,
        false,
    );
    l2_warm.last_active_ms = 595_000;
    serving.cached.push_back(l2_warm);

    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 3);
    assert_eq!(rep.evicted_host_vmm_entries, 1);
    assert_eq!(rep.pages_demoted, 3);
    assert_eq!(pool.tier_stats().vram_free, 3);
    assert!(serving.cached.iter().all(|e| e.slot != 20));
    assert!(serving.cached.iter().any(|e| e.slot == 21));

    let live_lease = pool.lease(3).expect("live request lease");
    assert!(
        live_lease.pages().iter().all(|&pid| pid < 8),
        "live allocation must land 100% in GDDR7 VRAM even when L2 started 100% full"
    );
}

#[test]
fn promote_cached_chain_on_hit_evicts_cold_l2_when_full_protects_hit_chain_and_returns_refreshed_index(
) {
    // 10 VRAM + 10 HostVmm: VRAM at 9/10 (urgent, vram_free = 1), HostVmm at
    // 10/10 (host_vmm_free = 0). Deque order:
    //   [0] cold L2 entry (slot 30, 6 HostVmm pages, oldest)
    //   [1] cold VRAM entry (slot 10, 5 VRAM pages)
    //   [2] hit chain root (slot 20, 2 HostVmm pages)
    //   [3] hit chain leaf (slot 21, parent 20, 2 HostVmm pages)
    // Calling `promote_cached_chain_on_hit_with(..., 3, 2)` MUST evict cold L2
    // slot 30 (shifting deque indices!), protect hit chain [20 -> 21], return
    // `updated_target_idx == Some(2)` pointing directly at slot 21, swap-demote
    // cold VRAM slot 10 into freed L2, and promote [20 -> 21] into GDDR7 VRAM!
    let pool = PagePool::with_tiers(10, 10, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_urgent_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 6_000;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 10), 10, 10, 0xB200, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();

    // [0] cold L2 victim (6 HostVmm pages) — sits BEFORE the hit chain in `cached`.
    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_cold =
        make_cached_entry(30, 1, 1, (0..96).collect(), l2_p, l2_l, None, false, false);
    l2_cold.last_active_ms = 1;
    serving.cached.push_back(l2_cold);

    // [1] cold VRAM entry (5 VRAM pages) -> 4 + 5 = 9/10 VRAM used (vram_free = 1).
    let cv_l = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let cv_p: Vec<i32> = cv_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_vram = make_cached_entry(
        10,
        2,
        2,
        (100..180).collect(),
        cv_p,
        cv_l,
        None,
        false,
        false,
    );
    cold_vram.last_active_ms = 2;
    serving.cached.push_back(cold_vram);

    // [2] hit root (slot 20, 2 HostVmm) + [3] hit leaf (slot 21, 2 HostVmm) -> 10/10 HostVmm used.
    let hr_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let hr_p: Vec<i32> = hr_l.pages().iter().map(|&p| p as i32).collect();
    let hl_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut hl_p = hr_p.clone();
    hl_p.extend(hl_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        20,
        3,
        3,
        (200..232).collect(),
        hr_p,
        hr_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        21,
        4,
        4,
        (200..264).collect(),
        hl_p,
        hl_l,
        Some(20),
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 1);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 3, 2);
    assert_eq!(rep.evicted_host_vmm_entries, 1);
    assert_eq!(
        rep.updated_target_idx,
        Some(2),
        "evicting index 0 must shift target leaf from deque index 3 to 2"
    );
    let refreshed = &serving.cached[rep.updated_target_idx.unwrap()];
    assert_eq!(refreshed.slot, 21);
    assert!(
        refreshed.pages.iter().all(|&p| p < 10),
        "entire protected hit chain [20 -> 21] must promote to GDDR7 VRAM"
    );
    assert_eq!(rep.pages_promoted, 4);
    assert_eq!(rep.pages_demoted, 5);
    assert_eq!(pool.tier_stats().vram_free, 2);
}

#[test]
fn promote_cached_chain_on_hit_borrows_urgent_cushion_with_zero_host_sync() {
    // 100 VRAM + 100 HostVmm, default watermarks (`demote_high_water = 90%`,
    // `demote_urgent_water = 97.5%` -> `urgent_free_floor = 3`).
    // At steady-state 90% VRAM (`vram_free = 10`), a returning 5-page HostVmm
    // hit with `suffix_pages = 2` (`reserve = 5`, headroom = 5) MUST promote
    // all 5 pages straight from the `90% -> 97.5%` urgent cushion with ZERO
    // swap-demotions and ZERO blocking `cuEventSynchronize` (`sync_events`)!
    let pool = PagePool::with_tiers(100, 100, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(100, 100), 100, 100, 0xB300, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _steady_vram = pool.lease_in_tier(PageTier::Vram, 90).unwrap();
    let hit_l = pool.lease_in_tier(PageTier::HostVmm, 5).unwrap();
    let hit_p: Vec<i32> = hit_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..80).collect(),
        hit_p,
        hit_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 10);

    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 0, 2);
    assert_eq!(rep.pages_promoted, 5);
    assert_eq!(rep.pages_demoted, 0);
    assert!(rep.compute_stream_fenced);
    assert!(
        backend.sync_events.is_empty(),
        "borrowing from the 90%->97.5% urgent cushion must require zero blocking host sync"
    );
    assert_eq!(pool.tier_stats().vram_free, 5);
    assert!(serving.cached[0].pages.iter().all(|&p| p < 100));
}

#[test]
fn pure_cold_vmm_demotion_retires_dual_mode_snapshot_and_non_snapshot_in_ok_without_full_resync() {
    use std::time::Duration;

    use crate::dual_mode::digest_cache::SnapshotPublishDisposition;
    use crate::dual_mode::p2p_transfer::{PeerStateRowSource, WidePeerHydrationPolicy};
    use crate::dual_mode::runtime::ParkedCheckpointSyncMode;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{DualModeObservation, ExecutionMode, TransferGeometry};
    use crate::rank_group::RankWorld;
    use crate::session::KvPlane;

    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().unwrap();
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 16,
        min_peer_free_pages: 16,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    for r in 0..2usize {
        let base = (r as u64 + 1) << 32;
        let _ = dm
            .register_peer_memory(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes: vec![KvPlane {
                    va: base + (1 << 24),
                    pages: 16,
                    page_bytes: 65_536,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + (1 << 28),
                    row_stride: 4096,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .unwrap();
    }

    // 16 VRAM + 16 HostVmm; demote when >= 75% (12/16) down to 50% (8/16 -> 4 pages).
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0xB500, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);
    serving.cache_now_override = Some(600_000);

    // 4 live VRAM pages + 4 idle 2-page VRAM checkpoints (total 12/16 = 75%):
    // - slot 10 (coldest, Snapshot)
    // - slot 11 (2nd coldest, NonSnapshot — e.g. unsettled virtual overflow row)
    // - slot 12 (warm, Snapshot)
    // - slot 13 (warmest, Snapshot)
    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let mut toks = Vec::new();
    for i in 0..4usize {
        let l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&pid| pid as i32).collect();
        let base = (i as u32 + 1) * 100;
        let t: Vec<u32> = (base..base + 32).collect();
        let mut e = make_cached_entry(
            10 + i as i64,
            1 + i as u64,
            10 + i as u64,
            t.clone(),
            p,
            l,
            None,
            false,
            false,
        );
        e.last_active_ms = if i < 2 {
            10 + i as u64
        } else {
            595_000 + i as u64
        };
        serving.cached.push_back(e);
        toks.push(t);
    }

    // Initial Wide parked sync registers all 4 entries (slot 11 as NonSnapshot,
    // slots 10/12/13 as Snapshot).
    let resolve_src = |slot: i64| -> SnapshotPublishDisposition {
        if slot == 11 {
            SnapshotPublishDisposition::NonSnapshot
        } else {
            SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(slot as usize))
        }
    };
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(dm.parked_checkpoint_count(), 4);
    let sync_calls_before = dm.wide_parked_sync_calls(0);

    // Pure cold demotion wave: demotes slot 10 (Snapshot, 2 pages) AND slot 11
    // (NonSnapshot, 2 pages) = 4 pages total!
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_demoted, 4);
    assert_eq!(rep.pages_promoted, 0);

    // BOTH demoted Snapshot (slot 10) AND demoted NonSnapshot (slot 11) MUST be
    // immediately removed from `ParkedCheckpointStore` in O(k) with ZERO full
    // re-registration calls!
    assert_eq!(
        dm.parked_checkpoint_count(),
        2,
        "both demoted snapshot and non-snapshot checkpoints must retire immediately in O(k)"
    );
    assert_eq!(
        dm.wide_parked_sync_calls(0),
        sync_calls_before,
        "pure cold demotion must not trigger a full O(N) parked-checkpoint re-sync"
    );

    // Next incremental sync with the post-demotion ring_key and migration_epoch
    // MUST hit the O(1) dirty-signature fast path (`guard.0 == Some(&full_sig)`
    // with matching post-increment `prefix_seq`)!
    let fast_hits_before = dm.wide_parked_fast_path_hits(0);
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.wide_parked_fast_path_hits(0),
        fast_hits_before + 1,
        "in-place signature advance must hit the O(1) guard.0 == full_sig fast path"
    );
    assert_eq!(
        dm.wide_parked_sync_calls(0),
        sync_calls_before,
        "in-place signature advance must keep the next Wide admission sync O(1)"
    );

    // Sibling Rank 1 must see untouched warm slots 12 and 13, and MUST NOT see
    // demoted slots 10 or 11!
    let geom = TransferGeometry {
        page_bytes: 65_536,
        page_tokens: 16,
        state_row_bytes: 4096,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    let peer_sees = |t: &[u32]| {
        let chain = crate::session_cache::BlockChain::new(16, [0u8; 32], t);
        dm.acquire_wide_peer_hydration(
            1,
            20,
            chain.hashes(),
            t.len(),
            Some(t),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .unwrap()
        .is_some()
    };
    assert!(
        !peer_sees(&toks[0]),
        "demoted snapshot slot 10 must be hidden"
    );
    assert!(
        !peer_sees(&toks[1]),
        "demoted non-snapshot slot 11 must be hidden"
    );
    assert!(
        peer_sees(&toks[2]),
        "untouched warm slot 12 must stay visible"
    );
    assert!(
        peer_sees(&toks[3]),
        "untouched warm slot 13 must stay visible"
    );
}

#[test]
fn step_vmm_tier_maintenance_reclaims_host_vmm_peer_blocks_before_session_cache_l2_eviction() {
    // 10 VRAM + 10 HostVmm: HostVmm is 100% full (4 unpinned HostVmm peer_block_cache
    // blocks + 6 idle SessionCache HostVmm pages), plus 2 unpinned VRAM peer_block_cache
    // blocks. Proactive L2 cushion MUST reclaim the lower-priority unpinned HostVmm
    // peer blocks FIRST without touching the VRAM peer blocks or evicting SessionCache!
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(10, 10);
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    // 2 unpinned VRAM peer blocks (must stay untouched by L2 cushion!).
    for k in 1..=2u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let pid = l.pages()[0] as u32;
        serving.peer_block_cache.insert(d, pid, Some(l));
    }
    // 4 unpinned HostVmm peer blocks (reclaimed FIRST by proactive L2 cushion!).
    for k in 10..=13u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let pid = l.pages()[0] as u32;
        assert!(u64::from(pid) >= vram_cap);
        serving.peer_block_cache.insert(d, pid, Some(l));
    }
    // 6 SessionCache HostVmm pages (must survive when peer blocks satisfy cushion!).
    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..96).collect(),
        l2_p,
        l2_l,
        None,
        false,
        false,
    ));
    // Hold 6 VRAM pages so VRAM sits at 8/10 (deadband for default 85% high water?
    // make_live_vmm_fixture uses 80% high water -> use 5 live + 2 VRAM peer = 7/10 VRAM).
    let _live = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    assert_eq!(pool.tier_stats().host_vmm_in_use, 10);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep.evicted_host_vmm_entries, 0,
        "SessionCache L2 checkpoint must survive when unpinned HostVmm peer blocks cover the cushion"
    );
    assert_eq!(serving.cached.len(), 1);
    assert!(
        pool.tier_stats().host_vmm_free >= 1,
        "reclaimed HostVmm peer blocks must restore the L2 free cushion"
    );
    // Both VRAM peer blocks MUST remain intact!
    for k in 1..=2u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        assert!(
            serving.peer_block_cache.lookup_page(d).is_some(),
            "VRAM peer block {k} must not be touched by L2 HostVmm reclamation"
        );
    }
}

#[test]
fn promote_cached_chain_on_hit_promotes_long_context_chain_above_256_mib_without_truncation() {
    // Model a single-slab 16 MiB/page pool (`800` VRAM + `200` HostVmm) so a
    // `48`-page (`768 MiB`) returning chain exceeds the legacy `256 MiB` cap
    // (`16` pages) and matches the live `7d1f4730` `640k–815k`-token DSV41 hits
    // (`~576–725 MiB`).
    // - At steady-state `90%` VRAM (`720/800`, `80` free), the default `97.5%`
    //   urgent watermark reserves `urgent_free_floor = 21` (`+ 2` suffix = `23`),
    //   leaving `57` cushion pages -> ALL `48` pages (`768 MiB`) MUST promote
    //   in one async pass with ZERO truncation and ZERO blocking host sync.
    // - Subsequent wave-boundary maintenance at `96%` (`768/800`) MUST pace at
    //   `64 MiB` (`4` pages), and an urgent spike at `97.5%` (`780/800`) MUST
    //   open to `256 MiB` (`16` pages).
    let page_bytes = 16 * 1024 * 1024u64;
    let vram_pages = 800u64;
    let host_pages = 200u64;
    let planes = vec![VmmPlaneDescriptor {
        name: "kv_pages".to_owned(),
        va: 0x10_0000_0000,
        page_bytes,
        total_pages: vram_pages + host_pages,
        pinned_in_vram: false,
        vmm_vram_bytes: 0,
        vmm_host_chunk_bytes: 0,
    }];
    let pool = PagePool::with_tiers(
        vram_pages as usize,
        host_pages as usize,
        KvHygiene::Off,
        PageAllocPolicy::Buddy,
    );
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(planes, vram_pages, host_pages, 0xB600, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    // 690 live VRAM pages + 30 cold idle VRAM pages = 720/800 (90.0% steady).
    let _live_vram = pool.lease_in_tier(PageTier::Vram, 690).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 30).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        5,
        1,
        1,
        (0..480).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));

    // Long-context 2-node HostVmm chain: Root (24 pg = 384 MiB) -> Leaf (24 pg = 384 MiB) = 768 MiB.
    let root_l = pool.lease_in_tier(PageTier::HostVmm, 24).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::HostVmm, 24).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        10,
        2,
        20,
        (10_000..10_384).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        3,
        30,
        (10_000..10_768).collect(),
        leaf_p,
        leaf_l,
        Some(10),
        false,
        false,
    ));

    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 2, 2);
    assert_eq!(
        rep.pages_promoted, 48,
        "full 768 MiB (>256 MiB legacy cap) hit chain must promote without truncation"
    );
    assert_eq!(rep.pages_demoted, 0);
    assert_eq!(rep.pcie_bytes, 48 * page_bytes);
    assert!(
        backend.sync_events.is_empty(),
        "768 MiB hit must fit inside the 90%->97.5% cushion with zero blocking drain_all"
    );
    assert!(
        serving.cached[2]
            .pages
            .iter()
            .all(|&p| p < vram_pages as i32),
        "zero HostVmm pages may remain in the promoted long-context chain"
    );

    // Pin the promoted chain (as admission does), finish in-flight promotion,
    // and check background demotion pacing: 768/800 = 96% -> steady 64 MiB (4 pg).
    backend.complete_all_recorded();
    serving.cached[2].in_use = true;
    let steady = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        steady.pages_demoted, 4,
        "steady 90%..97.5% background demotion must drain 64 MiB/step (4 x 16 MiB pages)"
    );
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();

    // Push VRAM to 97.5% (`780/800`) -> urgent background demotion must open to 256 MiB (16 pg).
    let _spike = pool.lease_in_tier(PageTier::Vram, 16).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 780);
    let urgent = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        urgent.pages_demoted, 16,
        "urgent >=97.5% background demotion must drain 256 MiB/step (16 x 16 MiB pages)"
    );

    // Direct 2 GiB `HIT_PROMOTE_MAX_BYTES` boundary check: with ample free VRAM
    // (> 200 pages free), a 140-page (`2,240 MiB`) HostVmm entry MUST cap its
    // single-hit promotion at exactly 128 pages (`2,048 MiB == HIT_PROMOTE_MAX_BYTES`).
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    drop(_spike);
    drop(_live_vram);
    let huge_l = pool.lease_in_tier(PageTier::HostVmm, 140).unwrap();
    let huge_p: Vec<i32> = huge_l.pages().iter().map(|&p| p as i32).collect();
    let huge_idx = serving.cached.len();
    serving.cached.push_back(make_cached_entry(
        12,
        4,
        40,
        (20_000..22_240).collect(),
        huge_p,
        huge_l,
        None,
        false,
        false,
    ));
    let cap_rep =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, huge_idx, 0);
    assert_eq!(
        cap_rep.pages_promoted, 128,
        "single-hit promotion must stop cleanly at the 2 GiB HIT_PROMOTE_MAX_BYTES ceiling (128 x 16 MiB)"
    );
    assert_eq!(cap_rep.pcie_bytes, HIT_PROMOTE_MAX_BYTES);
    let rem_host = serving.cached[huge_idx]
        .pages
        .iter()
        .filter(|&&p| p >= vram_pages as i32)
        .count();
    assert_eq!(
        rem_host, 12,
        "exact 12-page tail above 2 GiB must remain in HostVmm"
    );
}

#[test]
fn promote_cached_chain_on_hit_gated_skips_partial_h2d_and_l2_eviction_when_active_vram_full() {
    // 20 VRAM + 10 HostVmm (`urgent_free_floor = 1` at default 97.5%).
    // Active lanes hold 17 VRAM pages (`vram_free = 3`); `suffix_pages = 1`
    // (`reserve = 2`, leaving only 1 page of headroom above reserve) and ZERO
    // cold idle VRAM exists. HostVmm is 100% full (`host_vmm_free = 0`) with:
    //   [0] cold L2 entry (slot 30, 6 HostVmm pages)
    //   [1] hit root (slot 20, 2 HostVmm pages)
    //   [2] hit leaf (slot 21, parent 20, 2 HostVmm pages, total 4 HostVmm pages)
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 10);
    serving.cache_now_override = Some(600_000);

    let live_a = pool.lease_in_tier(PageTier::Vram, 12).unwrap();
    let live_b = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    assert_eq!(pool.tier_stats().vram_free, 3);

    let cold_l2_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let cold_l2_p: Vec<i32> = cold_l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_l2 = make_cached_entry(
        30,
        1,
        1,
        (0..96).collect(),
        cold_l2_p,
        cold_l2_l,
        None,
        false,
        false,
    );
    cold_l2.last_active_ms = 10;
    serving.cached.push_back(cold_l2);

    let root_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        20,
        2,
        20,
        (1000..1032).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        21,
        3,
        30,
        (1000..1064).collect(),
        leaf_p,
        leaf_l,
        Some(20),
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    // 1. Active VRAM full (`require_full_vram = true`): MUST skip partial H2D
    //    promotion AND skip L2 eviction (zero cold idle VRAM exists to swap).
    let blocked = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        2,
        1,
        true,
    );
    assert_eq!(blocked.pages_promoted, 0);
    assert_eq!(blocked.pages_demoted, 0);
    assert_eq!(blocked.evicted_host_vmm_entries, 0);
    assert_eq!(blocked.pcie_bytes, 0);
    assert!(
        serving.cached.iter().any(|e| e.slot == 30),
        "warm L2 cache entry must not be evicted when zero cold idle VRAM exists"
    );
    assert_eq!(
        serving.cached[2].pages.iter().filter(|&&p| p >= 20).count(),
        4,
        "all 4 hit pages must remain untouched in HostVmm while deferred"
    );

    // 2. Blocked ancestor (`in_use = true` on root): even after releasing
    //    `live_b` (`vram_free = 8 >= 4 + 2`), `require_full_vram = true` must
    //    skip partial leaf-only promotion with zero PCIe bytes.
    drop(live_b);
    assert_eq!(pool.tier_stats().vram_free, 8);
    serving.cached[1].in_use = true;
    let ancestor_busy = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        2,
        1,
        true,
    );
    assert_eq!(ancestor_busy.pages_promoted, 0);
    assert_eq!(ancestor_busy.pages_demoted, 0);
    assert_eq!(ancestor_busy.pcie_bytes, 0);
    serving.cached[1].in_use = false;

    // 3. Once headroom is available and ancestor is unpinned, the full 4-page
    //    chain promotes in one shot and preserves `reserve = 2` free in VRAM.
    let promoted = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        2,
        1,
        true,
    );
    assert_eq!(promoted.pages_promoted, 4);
    assert_eq!(promoted.pages_demoted, 0);
    assert!(
        serving.cached[2].pages.iter().all(|&p| p < 20),
        "promoted hit chain must sit 100% in GDDR7 VRAM"
    );
    assert_eq!(
        pool.tier_stats().vram_free,
        4,
        "post-promotion VRAM free (4) must cover reserve (urgent_free_floor=1 + suffix=1)"
    );
    drop(live_a);
}

#[test]
fn reclaim_vram_to_host_vmm_excluding_chain_protects_target_ancestors_and_skips_l2_evict_when_active_full(
) {
    // 12 VRAM + 8 HostVmm (`host_vmm_free = 0`).
    //   - live lease: 4 VRAM pages
    //   - [0] cold L2 entry (slot 30, 4 HostVmm pages, oldest)
    //   - [1] warm L2 entry (slot 31, 4 HostVmm pages, newer)
    //   - [2] protected hit root (slot 10, 3 VRAM pages)
    //   - [3] protected hit leaf (slot 11, parent 10, 3 VRAM pages)
    //   - [4] cold idle VRAM entry (slot 12, 2 VRAM pages)
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(12, 8);
    serving.cache_now_override = Some(600_000);
    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();

    let l2_cold_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_cold_p: Vec<i32> = l2_cold_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_cold = make_cached_entry(
        30,
        1,
        1,
        (0..64).collect(),
        l2_cold_p,
        l2_cold_l,
        None,
        false,
        false,
    );
    l2_cold.last_active_ms = 5;
    serving.cached.push_back(l2_cold);

    let l2_warm_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_warm_p: Vec<i32> = l2_warm_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_warm = make_cached_entry(
        31,
        2,
        50,
        (100..164).collect(),
        l2_warm_p,
        l2_warm_l,
        None,
        false,
        false,
    );
    l2_warm.last_active_ms = 595_000;
    serving.cached.push_back(l2_warm);

    let root_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        10,
        3,
        10,
        (200..248).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        4,
        11,
        (200..296).collect(),
        leaf_p,
        leaf_l,
        Some(10),
        false,
        false,
    ));

    let cold_vram_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let cold_vram_p: Vec<i32> = cold_vram_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        12,
        5,
        2,
        (400..432).collect(),
        cold_vram_p,
        cold_vram_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    // Ask for 4 free VRAM pages while protecting leaf index 3 (slots 10 & 11).
    // Only 2 non-chain cold VRAM pages exist (slot 12): must evict 1 cold L2
    // entry (slot 30), demote ONLY slot 12 (2 pages), keep slots 10 & 11 100%
    // in GDDR7 VRAM, and return the compacted index of slot 11!
    let rep = serving.reclaim_vram_to_host_vmm_excluding_with(
        &mut runtime,
        &pool,
        &mut backend,
        4,
        Some(3),
        false,
    );
    assert_eq!(rep.evicted_host_vmm_entries, 1);
    assert_eq!(rep.pages_demoted, 2);
    assert_eq!(pool.tier_stats().vram_free, 2);
    let refreshed_leaf_idx = rep.updated_target_idx.expect("refreshed leaf index");
    assert_eq!(serving.cached[refreshed_leaf_idx].slot, 11);
    assert!(
        serving.cached[refreshed_leaf_idx]
            .pages
            .iter()
            .all(|&p| p < 12),
        "protected hit chain (root + leaf) must remain 100% in GDDR7 VRAM"
    );
    assert!(serving.cached.iter().any(|e| e.slot == 31));

    // Fill the remaining 2 free L2 pages so HostVmm is full again, then retry
    // reclaim while zero non-chain cold VRAM remains: MUST evict 0 L2 entries!
    let _fill_l2 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    assert_eq!(pool.tier_stats().host_vmm_free, 0);
    let rep2 = serving.reclaim_vram_to_host_vmm_excluding_with(
        &mut runtime,
        &pool,
        &mut backend,
        4,
        Some(refreshed_leaf_idx),
        false,
    );
    assert_eq!(rep2.pages_demoted, 0);
    assert_eq!(
        rep2.evicted_host_vmm_entries, 0,
        "must not evict warm L2 entries when zero non-chain cold idle VRAM exists"
    );
    assert!(serving.cached.iter().any(|e| e.slot == 31));
}

#[test]
fn vmm_migrations_preserve_resident_chain_index_and_structural_epoch_with_zero_rebuilds() {
    // Verify that both cold VMM demotions (`Vram -> HostVmm`) and on-demand hit
    // promotions (`HostVmm -> Vram`) — including descendant page-table swaps —
    // mutate `self.cached` via `mutate_metadata_at_ret` so `structural_epoch`
    // stays constant and `resident_chain_index` stays synced with ZERO rebuilds.
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 20);
    serving.cache_now_override = Some(600_000);

    // Hold 15 active VRAM pages so 19/20 (95% >= 90% high-water) triggers cold demote.
    let live_vram = pool.lease_in_tier(PageTier::Vram, 15).unwrap();

    // Parent (slot 10, 2 VRAM pages) -> Child (slot 11, 2 VRAM pages) = 4 VRAM pages.
    let p_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let p_pages: Vec<i32> = p_l.pages().iter().map(|&p| p as i32).collect();
    let c_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut c_pages = p_pages.clone();
    c_pages.extend(c_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        p_pages,
        p_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        (0..64).collect(),
        c_pages,
        c_l,
        Some(10),
        false,
        false,
    ));

    // Prime `resident_chain_index` and snapshot `structural_epoch`.
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, 16);
    assert!(serving
        .resident_chain_index
        .is_synced_to_ring(&serving.cached));
    let struct_epoch_before = serving.cached.structural_epoch();

    // 1. Cold demotion wave (`Vram -> HostVmm`, updates both parent & descendant pages).
    let before_demote = serving.cached.epoch();
    let dem = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert!(dem.pages_demoted > 0, "expected cold VRAM demotion");
    assert_eq!(
        serving.cached.epoch() - before_demote,
        (dem.entries_migrated + dem.descendants_updated) as u64,
        "one metadata publication per owner or propagated update"
    );
    assert_eq!(
        &serving.cached[1].pages[..2],
        serving.cached[0].pages.as_slice()
    );
    assert_eq!(
        serving.cached.structural_epoch(),
        struct_epoch_before,
        "VMM demotion must not bump structural_epoch"
    );
    assert!(
        serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached),
        "resident_chain_index must remain synced across VMM demotion with zero rebuilds"
    );
    assert_eq!(
        serving
            .resident_chain_index
            .try_find_slot_deque_index(&serving.cached, 11),
        Some(Some(1))
    );

    // 2. Release active VRAM headroom and promote the chain back (`HostVmm -> Vram`).
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    drop(live_vram);
    let before_promote = serving.cached.epoch();
    let prom = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        1,
        1,
        true,
    );
    assert_eq!(
        prom.pages_promoted, dem.pages_demoted,
        "full demoted chain must promote back to GDDR7 VRAM"
    );
    assert_eq!(
        serving.cached.epoch() - before_promote,
        (prom.entries_migrated + prom.descendants_updated) as u64
    );
    for entry in &serving.cached {
        assert_eq!(entry.page_base, i64::from(entry.pages[0]));
        let owned = entry.lease.as_ref().unwrap().pages();
        let suffix = &entry.pages[entry.pages.len() - owned.len()..];
        assert!(suffix.iter().zip(owned).all(|(&a, &b)| a as u64 == b));
    }
    assert_eq!(
        serving.cached.structural_epoch(),
        struct_epoch_before,
        "VMM hit promotion must not bump structural_epoch"
    );
    assert!(
        serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached),
        "resident_chain_index must remain synced across VMM promotion with zero rebuilds"
    );
    assert!(
        serving.cached[1].pages.iter().all(|&p| p < 20),
        "child chain pages must all reside in GDDR7 VRAM after promotion"
    );
}

#[test]
fn unsettled_hit_promotion_and_l2_eviction_keep_wide_parked_sync_warm_in_ok_until_settled() {
    use std::time::Duration;

    use crate::dual_mode::digest_cache::SnapshotPublishDisposition;
    use crate::dual_mode::p2p_transfer::PeerStateRowSource;
    use crate::dual_mode::runtime::ParkedCheckpointSyncMode;
    use crate::dual_mode::{DualModeObservation, ExecutionMode};
    use crate::rank_group::RankWorld;

    // 32 VRAM + 20 HostVmm with DualModeWorldState attached:
    //   - [0] warm pure-VRAM checkpoint (slot 10, 23 VRAM pages = 71.9% in (70%, 90%) deadband) -> advertised in DualMode
    //   - [1] cold HostVmm L2 entry (slot 30, 16 HostVmm pages, oldest) -> evicted at >=95% L2
    //   - [2] returning HostVmm hit root (slot 20, 2 HostVmm pages)
    //   - [3] returning HostVmm hit leaf (slot 21, parent 20, 2 HostVmm pages)
    // Total HostVmm = 20/20 (100% >= 95% trigger); VRAM = 23/32 (71.9% -> 27/32 = 84.4% after
    // hit promotion, staying squarely inside the (70%, 90%) rebalance deadband).
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(32, 20);
    serving.session_cache = true;
    serving.mtp = true;
    serving.cache_now_override = Some(600_000);
    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().expect("dual mode");
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 32,
        min_peer_free_pages: 32,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    serving.test_world = Some(world);

    let warm_l = pool.lease_in_tier(PageTier::Vram, 23).unwrap();
    let warm_p: Vec<i32> = warm_l.pages().iter().map(|&p| p as i32).collect();
    let mut warm = make_cached_entry(
        10,
        1,
        100,
        (0..368).collect(),
        warm_p,
        warm_l,
        None,
        false,
        false,
    );
    warm.last_active_ms = 599_000;
    serving.cached.push_back(warm);

    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 16).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2 = make_cached_entry(
        30,
        2,
        1,
        (100..356).collect(),
        l2_p,
        l2_l,
        None,
        false,
        false,
    );
    l2.last_active_ms = 10;
    serving.cached.push_back(l2);

    let root_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    let mut root = make_cached_entry(
        20,
        3,
        50,
        (500..532).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    );
    root.last_active_ms = 590_000;
    let mut leaf = make_cached_entry(
        21,
        4,
        55,
        (500..564).collect(),
        leaf_p,
        leaf_l,
        Some(20),
        false,
        false,
    );
    leaf.last_active_ms = 595_000;
    serving.cached.push_back(root);
    serving.cached.push_back(leaf);

    let resolve_src = |slot: i64| {
        if let Ok(row) = usize::try_from(slot) {
            SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(row))
        } else {
            SnapshotPublishDisposition::NonSnapshot
        }
    };
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.parked_checkpoint_count(),
        1,
        "only pure-VRAM slot 10 must be advertised; HostVmm entries skipped with zero alloc"
    );
    let sync_calls_after_init = dm.wide_parked_sync_calls(0);

    // 1. Proactive L2 eviction (HostVmm 20/20 = 100% >= 95%): evicts slot 30 in
    //    O(k) without triggering a full O(N) parked-checkpoint re-sync.
    let maint = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(maint.evicted_host_vmm_entries, 1);
    assert_eq!(maint.pages_promoted, 0);
    assert_eq!(dm.parked_checkpoint_count(), 1);
    assert_eq!(dm.wide_parked_sync_calls(0), sync_calls_after_init);
    let fast_hits_1 = dm.wide_parked_fast_path_hits(0);
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.wide_parked_fast_path_hits(0),
        fast_hits_1 + 1,
        "O(k) L2 eviction must keep wide_parked_sync dirty signature warm"
    );

    // 2. On-demand hit promotion of slots 20 & 21 (now at indices 1 & 2):
    //    unsettled promotions stay hidden from DualMode and keep wide_parked_sync
    //    warm on the O(1) fast path without an O(N) full rescan.
    let leaf_idx = serving
        .cached
        .iter()
        .position(|e| e.slot == 21)
        .expect("leaf slot 21");
    let prom = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        leaf_idx,
        1,
        true,
    );
    assert_eq!(prom.pages_promoted, 4);
    assert!(runtime.has_unsettled_promotions());
    assert_eq!(dm.parked_checkpoint_count(), 1);
    assert_eq!(dm.wide_parked_sync_calls(0), sync_calls_after_init);
    let fast_hits_2 = dm.wide_parked_fast_path_hits(0);
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.wide_parked_fast_path_hits(0),
        fast_hits_2 + 1,
        "unsettled hit promotion must keep wide_parked_sync warm in O(k)"
    );

    // 3. Once the promotion copy event settles, `poll_retirements` advances
    //    `parked_resync_epoch`, triggering immediate republication of slots 20 & 21!
    backend.complete_all_recorded();
    let settled = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(settled.retired_leases, 2);
    assert!(!runtime.has_unsettled_promotions());
    assert_eq!(
        dm.parked_checkpoint_count(),
        3,
        "settled promoted slots 20 & 21 must republish immediately alongside slot 10"
    );

    // 4. Batched single-lock retirement removes multiple parked slots cleanly
    //    and ignores unregistered slots.
    dm.retire_parked_slots_for_eviction_blocking(0, &[10, 20, 999]);
    assert_eq!(dm.parked_checkpoint_count(), 1);
}

#[test]
fn subtree_recency_protects_live_session_ancestors_and_hot_vram_retention_stops_pingpong() {
    // 100 VRAM pages + 100 Host-VMM pages with default watermarks:
    // demote_high = 90%, demote_low = 82%, demote_urgent = 97.5% (urgent hot trim target = 95%).
    let pool = PagePool::with_tiers(100, 100, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(100, 100), 100, 100, 0xB100, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    let now_ms = 600_000u64; // 10 min into the run (> CACHE_PROTECTED_WINDOW_MS = 240s)
    serving.cache_now_override = Some(now_ms);

    // Hot multi-turn chain:
    // - Shared root R (slot 10, 20 VRAM pages) created at t=1s, last_used=1
    // - Interior turn M (slot 11, 20 VRAM pages) created at t=50s, last_used=10
    // - Active reply leaf L (slot 12, 5 VRAM pages) touched 5s ago, last_used=500, reused=true
    let r_lease = pool.lease_in_tier(PageTier::Vram, 20).unwrap();
    let r_pages: Vec<i32> = r_lease.pages().iter().map(|&p| p as i32).collect();
    let m_lease = pool.lease_in_tier(PageTier::Vram, 20).unwrap();
    let mut m_pages = r_pages.clone();
    m_pages.extend(m_lease.pages().iter().map(|&p| p as i32));
    let l_lease = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let mut l_pages = m_pages.clone();
    l_pages.extend(l_lease.pages().iter().map(|&p| p as i32));

    let mut e_r = make_cached_entry(
        10,
        1,
        1,
        (0..320).collect(),
        r_pages,
        r_lease,
        None,
        false,
        false,
    );
    e_r.last_active_ms = 1_000;
    e_r.link.as_mut().unwrap().shared_or_forked = true;
    let mut e_m = make_cached_entry(
        11,
        2,
        10,
        (0..640).collect(),
        m_pages,
        m_lease,
        Some(10),
        false,
        false,
    );
    e_m.last_active_ms = 50_000;
    e_m.mark_reused();
    let mut e_l = make_cached_entry(
        12,
        3,
        500,
        (0..720).collect(),
        l_pages,
        l_lease,
        Some(11),
        false,
        false,
    );
    e_l.last_active_ms = now_ms - 5_000;
    e_l.link.as_mut().unwrap().reply = true;
    e_l.mark_reused();

    // Abandoned cold chain: C_root (slot 20, 10 VRAM) -> C_leaf (slot 21, 5 VRAM), idle > 580s.
    let cr_lease = pool.lease_in_tier(PageTier::Vram, 10).unwrap();
    let cr_pages: Vec<i32> = cr_lease.pages().iter().map(|&p| p as i32).collect();
    let cl_lease = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let mut cl_pages = cr_pages.clone();
    cl_pages.extend(cl_lease.pages().iter().map(|&p| p as i32));
    let mut e_cr = make_cached_entry(
        20,
        4,
        200,
        (2_000..2_160).collect(),
        cr_pages,
        cr_lease,
        None,
        false,
        false,
    );
    e_cr.last_active_ms = 10_000;
    let mut e_cl = make_cached_entry(
        21,
        5,
        201,
        (2_000..2_240).collect(),
        cl_pages,
        cl_lease,
        Some(20),
        false,
        false,
    );
    e_cl.last_active_ms = 20_000;

    // Push older ancestors AFTER leaves (MRU front-to-back order) and hold 32 live VRAM pages:
    // Total VRAM used = 45 (hot) + 15 (cold) + 32 (live) = 92/100 (92% >= 90%, < 97.5%).
    serving.cached.push_back(e_l);
    serving.cached.push_back(e_m);
    serving.cached.push_back(e_r);
    serving.cached.push_back(e_cl);
    serving.cached.push_back(e_cr);
    let _live_32 = pool.lease_in_tier(PageTier::Vram, 32).unwrap();

    // 1. At 92% VRAM (`[90%, 97.5%)`): demotes 10 pages strictly from abandoned
    //    cold chain (slot 20/21), leaving stale-timestamped hot ancestors R (10)
    //    and M (11) 100% resident in GDDR7 VRAM!
    let rep1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep1.pages_demoted, 10);
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    for hot_slot in [10, 11, 12] {
        assert!(
            serving
                .cached
                .iter()
                .find(|e| e.slot == hot_slot)
                .unwrap()
                .pages
                .iter()
                .all(|&p| p < 100),
            "hot chain slot {hot_slot} must stay 100% resident in GDDR7 VRAM"
        );
    }

    // 2. Evict remaining 5 cold pages, then allocate 17 more live VRAM pages so
    //    VRAM sits at 45 (hot chain) + 49 (live) = 94/100 (94% in `[90%, 97.5%)`)
    //    with ONLY hot active-window reused/shared sessions idle: MUST demote 0 pages!
    serving.cached.retain(|e| e.slot != 20 && e.slot != 21);
    let _live_17 = pool.lease_in_tier(PageTier::Vram, 17).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 94);
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep2.pages_demoted, 0,
        "non-urgent [90%, 97.5%) maintenance must NOT demote hot active-window reused/shared chains"
    );

    // 3. Push VRAM to 98/100 (`>= 97.5%` urgent watermark) with ONLY hot chains idle:
    //    MUST trim ONLY 3 pages (`98% -> 95%` urgent cushion), NEVER 16 pages down to 82%!
    let _live_4 = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 98);
    let rep3 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep3.pages_demoted, 3,
        "urgent hot-trim must restore the 95% cushion (3 pages) rather than draining hot sessions to 82%"
    );
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 95);

    // 4. Sparse-graph parity (`slot >= LIVE_DENSE_SLOT_LIMIT = 32_768`):
    //    stale-timestamped sparse ancestor of a fresh reused leaf stays protected
    //    ahead of an abandoned sparse chain.
    let sparse_pool = PagePool::with_tiers(20, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut sp_rt =
        VmmTierRuntime::new_mock(test_planes(20, 20), 20, 20, 0xB101, Some(&sparse_pool), cfg)
            .expect("sparse runtime");
    let mut sp_srv = crate::serve::tests::replay_serving(false, &[], false);
    sp_srv.page_tokens = 16;
    sp_srv.stream = 0xBEEF;
    sp_srv.kv_pool = Some(sparse_pool.clone());
    sp_srv.cache_now_override = Some(now_ms);
    let sr_slot = (LIVE_DENSE_SLOT_LIMIT as i64) + 10;
    let sl_slot = (LIVE_DENSE_SLOT_LIMIT as i64) + 11;
    let sc_slot = (LIVE_DENSE_SLOT_LIMIT as i64) + 20;
    let sr_lease = sparse_pool.lease_in_tier(PageTier::Vram, 6).unwrap();
    let sr_pages: Vec<i32> = sr_lease.pages().iter().map(|&p| p as i32).collect();
    let sl_lease = sparse_pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut sl_pages = sr_pages.clone();
    sl_pages.extend(sl_lease.pages().iter().map(|&p| p as i32));
    let sc_lease = sparse_pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let sc_pages: Vec<i32> = sc_lease.pages().iter().map(|&p| p as i32).collect();
    let mut sr_e = make_cached_entry(
        sr_slot,
        1,
        1,
        (0..96).collect(),
        sr_pages,
        sr_lease,
        None,
        false,
        false,
    );
    sr_e.last_active_ms = 1_000;
    let mut sl_e = make_cached_entry(
        sl_slot,
        2,
        500,
        (0..128).collect(),
        sl_pages,
        sl_lease,
        Some(sr_slot),
        false,
        false,
    );
    sl_e.last_active_ms = now_ms - 5_000;
    sl_e.mark_reused();
    let mut sc_e = make_cached_entry(
        sc_slot,
        3,
        100,
        (500..564).collect(),
        sc_pages,
        sc_lease,
        None,
        false,
        false,
    );
    sc_e.last_active_ms = 10_000;
    // Push parent BEFORE child to verify order-independence too.
    sp_srv.cached.push_back(sr_e);
    sp_srv.cached.push_back(sl_e);
    sp_srv.cached.push_back(sc_e);
    let _sp_live = sparse_pool.lease_in_tier(PageTier::Vram, 6).unwrap(); // 18/20 = 90%
    let sp_rep = sp_srv.step_vmm_tier_maintenance_with(&mut sp_rt, &sparse_pool, &mut backend);
    assert_eq!(sp_rep.pages_demoted, 2);
    assert!(
        sp_srv
            .cached
            .iter()
            .find(|e| e.slot == sr_slot)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p < 20),
        "sparse ancestor of hot reused leaf must stay in GDDR7 VRAM"
    );
    assert_eq!(
        sp_srv
            .cached
            .iter()
            .find(|e| e.slot == sc_slot)
            .unwrap()
            .pages
            .iter()
            .filter(|&&p| p >= 20)
            .count(),
        2,
        "abandoned sparse chain must absorb the demotion instead"
    );
}

#[test]
fn hit_promotion_refreshes_last_used_and_reused_preventing_sibling_swap_livelock() {
    // 10 VRAM + 20 HostVmm; high=80%, urgent=90% (urgent_free_floor = 2).
    // Session A (slot 10 -> slot 11, 2+2 HostVmm, ancient last_used = 1, 2, last_active_ms = 1_000)
    // Session B (slot 20, 4 VRAM, newer last_used = 50, last_active_ms = now_ms - 10s, reused = true)
    // Session C (slot 30, 4 HostVmm, last_used = 3, last_active_ms = 2_000)
    // Plus 2 live VRAM pages -> 6/10 VRAM used (4 free).
    let pool = PagePool::with_tiers(10, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_urgent_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 6_000;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 20), 10, 20, 0xB200, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.prefix_seq = 100;
    let now_ms = 600_000u64;
    serving.cache_now_override = Some(now_ms);

    let a_r_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let a_r_pages: Vec<i32> = a_r_lease.pages().iter().map(|&p| p as i32).collect();
    let a_c_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut a_c_pages = a_r_pages.clone();
    a_c_pages.extend(a_c_lease.pages().iter().map(|&p| p as i32));
    let mut e_ar = make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        a_r_pages,
        a_r_lease,
        None,
        false,
        false,
    );
    e_ar.last_active_ms = 1_000;
    let mut e_ac = make_cached_entry(
        11,
        2,
        2,
        (0..64).collect(),
        a_c_pages,
        a_c_lease,
        Some(10),
        false,
        false,
    );
    e_ac.last_active_ms = 1_000;

    let b_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let b_pages: Vec<i32> = b_lease.pages().iter().map(|&p| p as i32).collect();
    let mut e_b = make_cached_entry(
        20,
        3,
        50,
        (200..264).collect(),
        b_pages,
        b_lease,
        None,
        false,
        false,
    );
    e_b.last_active_ms = now_ms - 10_000;
    e_b.mark_reused();

    let c_lease = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let c_pages: Vec<i32> = c_lease.pages().iter().map(|&p| p as i32).collect();
    let mut e_c = make_cached_entry(
        30,
        4,
        3,
        (400..464).collect(),
        c_pages,
        c_lease,
        None,
        false,
        false,
    );
    e_c.last_active_ms = 2_000;

    serving.cached.push_back(e_ar);
    serving.cached.push_back(e_ac);
    serving.cached.push_back(e_b);
    serving.cached.push_back(e_c);
    let _live = pool.lease_in_tier(PageTier::Vram, 2).unwrap(); // 6/10 used, 4 free

    // 1. Promote Session A (index 1, leaf slot 11) with suffix_pages=0; needs 4 VRAM,
    //    has 4 free (2 above urgent_free_floor=2) -> swap-demotes 2 pages of B and
    //    promotes all 4 pages of A, refreshing last_active_ms, last_used, AND reused!
    let rep_a = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 0);
    assert_eq!(rep_a.pages_promoted, 4);
    for slot in [10, 11] {
        let entry = serving.cached.iter().find(|e| e.slot == slot).unwrap();
        assert_eq!(entry.last_active_ms, now_ms);
        assert!(
            entry.last_used > 50,
            "promoted slot {slot} must refresh last_used above older resident sibling B"
        );
        assert!(
            entry.is_reused(),
            "promoted slot {slot} must be marked reused for tier-2 protection"
        );
    }
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();

    // 2. Now Session C (index 3, slot 30, 4 HostVmm) arrives while A (4 VRAM, just
    //    promoted at now_ms, last_used > 100) and B (2 remaining VRAM, older
    //    now_ms - 10s, last_used = 50) are idle. C's swap-demote MUST demote B's
    //    remaining 2 VRAM pages FIRST before touching freshly-promoted A!
    let rep_c = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 3, 0);
    assert_eq!(rep_c.pages_promoted, 4);
    let b_after = serving.cached.iter().find(|e| e.slot == 20).unwrap();
    assert!(
        b_after.pages.iter().all(|&p| p >= 10),
        "older sibling B must absorb swap-demotion ahead of freshly-promoted A"
    );
}
