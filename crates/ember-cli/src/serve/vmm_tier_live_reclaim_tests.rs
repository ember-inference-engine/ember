use super::*;

#[test]
fn reclaim_vram_to_host_vmm_coalesces_prior_in_flight_demotions_into_one_drain() {
    // 12 VRAM + 16 HostVmm: 4 live VRAM pages + 8 cold VRAM pages (100% used).
    // First queue 2 async cold demotions via maintenance (event 1 in flight).
    // Then live reclaim asks for 5 free VRAM pages while only 2 are in flight:
    // it must leave event 1 queued, append 3 freshly selected demotions behind
    // it on the same copy stream, and retire BOTH events with one coalesced
    // drain after selection instead of draining event 1 synchronously before
    // walking the CachedRing and draining event 2 again after it.
    let pool = PagePool::with_tiers(12, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 9_000;
    cfg.policy.demote_urgent_water_bps = 9_750;
    cfg.policy.demote_low_water_bps = 8_500;
    cfg.policy.max_demote_bytes_per_step = 10 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(12, 16), 12, 16, 0xE042, Some(&pool), cfg)
            .expect("mock vmm runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..128).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));

    // Event 1: demote 2 cold pages asynchronously and leave it uncompleted.
    let first = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(first.pages_demoted, 2);
    assert_eq!(backend.recorded_events.len(), 1);
    assert!(backend.sync_events.is_empty(), "maintenance must not drain");
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 2);
    assert_eq!(pool.tier_stats().vram_free, 0);

    // Event 2: live reclaim needs 5 free VRAM pages; only 3 more cold pages
    // need a new copy because event 1 already holds 2 displaced VRAM pages.
    let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 5);
    assert_eq!(rep.pages_demoted, 3);
    assert_eq!(rep.retired_leases, 2);
    assert_eq!(pool.tier_stats().vram_free, 5);
    assert_eq!(backend.recorded_events.len(), 2);
    assert_eq!(
        backend.event_sync_recorded_counts,
        vec![2, 2],
        "both the pre-existing and newly-queued demotion events must be recorded \
         before the single coalesced drain phase begins"
    );
    assert!(
        pool.lease(5).is_ok(),
        "coalesced drain must return all 5 displaced VRAM pages to the pool"
    );
}

#[test]
fn reclaim_vram_to_host_vmm_refreshes_in_flight_credit_after_l2_fence_drain() {
    // 12 VRAM + 10 HostVmm. Live 4 VRAM; cold entry C (3 VRAM, oldest) and cold
    // entry A (5 VRAM). Maintenance demotes C's 3 pages asynchronously into
    // HostVmm (event 1 in flight, 3 displaced VRAM pages pending). A filler
    // HostVmm lease consumes the remaining 7 HostVmm pages so HostVmm is full.
    //
    // Live reclaim then wants 6 free VRAM pages: only 3 more pages need a new
    // demotion (event 1 already holds 3), but HostVmm has zero free pages, so
    // L2 eviction of C (the only idle HostVmm victim) runs its targeted fence.
    // With `fail_stream_wait=true` that fence fails closed into `drain_all`,
    // retiring event 1 and returning those 3 VRAM pages mid-reclaim. The
    // post-eviction deficit MUST refresh the pending credit to 0 (not continue
    // subtracting the stale 3), otherwise it would select 0 new pages and leave
    // only 3 of the requested 6 free instead of demoting 3 more.
    let pool = PagePool::with_tiers(12, 10, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 9_000;
    cfg.policy.demote_urgent_water_bps = 9_750;
    cfg.policy.demote_low_water_bps = 7_500;
    cfg.policy.max_demote_bytes_per_step = 10 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(12, 10), 12, 10, 0xE043, Some(&pool), cfg)
            .expect("mock vmm runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let c_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let c_p: Vec<i32> = c_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_c = make_cached_entry(30, 1, 1, (0..48).collect(), c_p, c_l, None, false, false);
    cold_c.last_active_ms = 1;
    serving.cached.push_back(cold_c);
    let a_l = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let a_p: Vec<i32> = a_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_a = make_cached_entry(10, 2, 2, (0..80).collect(), a_p, a_l, None, false, false);
    cold_a.last_active_ms = 2;
    serving.cached.push_back(cold_a);

    // Event 1: demote C's 3 pages and leave the event uncompleted.
    let first = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(first.pages_demoted, 3);
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 3);
    assert_eq!(pool.tier_stats().host_vmm_free, 7);

    // Fill every remaining HostVmm page so L2 eviction of C is required.
    let _filler = pool.lease_in_tier(PageTier::HostVmm, 7).unwrap();
    assert_eq!(pool.tier_stats().host_vmm_free, 0);
    backend.fail_stream_wait = true;

    let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 6);
    assert_eq!(
        rep.pages_demoted, 3,
        "must demote 3 fresh pages after the fence fallback frees the 3 pending pages"
    );
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 0);
    assert_eq!(pool.tier_stats().vram_free, 6);
    assert!(
        rep.compute_stream_fenced,
        "fence fallback must drain for safety"
    );
    assert!(
        pool.lease(6).is_ok(),
        "refreshed credit must deliver all 6 requested free VRAM pages"
    );
}

#[test]
fn reclaim_vram_to_host_vmm_early_drains_mixed_queue_to_protect_l2_history() {
    // Enough destinations permit overlap only if the promotion does not
    // also block the only cold source. Exercise both slot graph shapes.
    for (host_pages, tagged, expected_syncs) in [
        (8, None, [2, 2, 3]),
        (10, None, [2, 2, 3]),
        (11, None, [3, 3, 3]),
        (11, Some(10), [2, 2, 3]),
        (11, Some(LIVE_DENSE_SLOT_LIMIT as i64), [2, 2, 3]),
    ] {
        let pool = PagePool::with_tiers(12, host_pages, KvHygiene::Off, PageAllocPolicy::Buddy);
        let cfg = VmmTierRuntimeConfig::default();
        let mut runtime = VmmTierRuntime::new_mock(
            test_planes(12, host_pages as u64),
            12,
            host_pages as u64,
            0xE044,
            Some(&pool),
            cfg,
        )
        .expect("mock vmm runtime");
        let mut backend = MockLiveVmmBackend::new();

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.rank = 0;
        serving.page_tokens = 16;
        serving.session_cache = true;
        serving.stream = 0xBEEF;
        serving.kv_pool = Some(pool.clone());
        serving.cache_now_override = Some(600_000);

        // Event P: promote 3 HostVmm pages to VRAM; displaced lease holds 3 Host.
        let mut promo_lease = pool.lease_in_tier(PageTier::HostVmm, 3).unwrap();
        let (_, displaced_p) = runtime
            .migrate_lease_wave_queued(
                &pool,
                &mut promo_lease,
                &[0, 1, 2],
                PageTier::Vram,
                &mut backend,
            )
            .unwrap();
        let displaced_p = displaced_p.expect("promotion queues displaced Host lease");
        runtime
            .commit_wave_event(
                vec![displaced_p],
                tagged.into_iter().collect(),
                None,
                Vec::new(),
                &mut backend,
            )
            .unwrap();
        assert_eq!(runtime.in_flight_displaced_vram_pages(), 0);

        // Cached L2 entry B owns 3 HostVmm pages (older than A and D).
        let b_l = pool.lease_in_tier(PageTier::HostVmm, 3).unwrap();
        let b_p: Vec<i32> = b_l.pages().iter().map(|&p| p as i32).collect();
        let mut cached_b =
            make_cached_entry(30, 1, 1, (0..48).collect(), b_p, b_l, None, false, false);
        cached_b.last_active_ms = 1;
        serving.cached.push_back(cached_b);

        // Event D: demote 2 VRAM pages to HostVmm; displaced lease holds 2 VRAM.
        let mut demote_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let (_, displaced_d) = runtime
            .migrate_lease_wave_queued(
                &pool,
                &mut demote_lease,
                &[0, 1],
                PageTier::HostVmm,
                &mut backend,
            )
            .unwrap();
        let displaced_d = displaced_d.expect("demotion queues displaced VRAM lease");
        runtime
            .commit_wave_event(
                vec![displaced_d],
                Vec::new(),
                None,
                Vec::new(),
                &mut backend,
            )
            .unwrap();
        let d_p: Vec<i32> = demote_lease.pages().iter().map(|&p| p as i32).collect();
        let mut cached_d = make_cached_entry(
            40,
            3,
            3,
            (0..32).collect(),
            d_p,
            demote_lease,
            None,
            false,
            false,
        );
        cached_d.last_active_ms = 3;
        serving.cached.push_back(cached_d);

        // Three promotion destinations and two pending D2H pages leave
        // seven VRAM pages. For tagged rows all seven are live.
        let _live = pool
            .lease_in_tier(PageTier::Vram, if tagged.is_some() { 7 } else { 1 })
            .unwrap();
        let (slot, a_l) = if let Some(slot) = tagged {
            assert!(runtime.is_slot_promotion_unsettled(slot));
            (slot, promo_lease)
        } else {
            (10, pool.lease_in_tier(PageTier::Vram, 6).unwrap())
        };
        let a_p: Vec<i32> = a_l.pages().iter().map(|&p| p as i32).collect();
        let tokens = vec![1; a_p.len() * 16];
        let mut cold_a = make_cached_entry(slot, 2, 2, tokens, a_p, a_l, None, false, false);
        cold_a.last_active_ms = 2;
        serving.cached.push_back(cold_a);
        assert_eq!(pool.tier_stats().vram_free, 0);
        assert_eq!(pool.tier_stats().host_vmm_free, host_pages - 8);
        assert_eq!(runtime.in_flight_displaced_vram_pages(), 2);
        assert_eq!(runtime.retirements().held_displaced_pages(), 5);

        let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 5);
        assert_eq!(
            rep.evicted_host_vmm_entries, 0,
            "early mixed-queue drain must avoid evicting cached L2 history"
        );
        assert_eq!(rep.pages_demoted, 3);
        assert_eq!(rep.retired_leases, 3);
        assert_eq!(pool.tier_stats().vram_free, 5);
        assert_eq!(runtime.in_flight_displaced_vram_pages(), 0);
        assert_eq!(runtime.retirements().held_displaced_pages(), 0);
        assert_eq!(backend.event_sync_recorded_counts, expected_syncs);
    }
}

#[test]
fn reclaim_idle_vram_prefixes_demotes_to_host_vmm_without_evicting_or_parking() {
    // Mirror the stress run's steady state: GDDR7 VRAM is 100% full (4 live + 8 idle
    // VRAM pages) while L2 Host-NUMA VMM is completely empty (32 free pages).
    // VRAM-only reclamation (`reclaim_idle_vram_prefixes_until`,
    // `alloc_rank_mirror_pages_for_write`, and `reserve_wide_rebalance_dst_lease`)
    // must demote ONLY the needed deficit pages into L2 Host-VMM and keep the
    // idle checkpoint resident in `self.cached` with ZERO evictions (and thus
    // zero L3 `HostTier` parks).
    let pool = PagePool::with_tiers(12, 32, KvHygiene::Off, PageAllocPolicy::Buddy);
    let runtime = VmmTierRuntime::new_mock(
        test_planes(12, 32),
        12,
        32,
        0xE050,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("mock vmm runtime");
    let backend = std::rc::Rc::new(std::cell::RefCell::new(MockLiveVmmBackend::new()));

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);
    serving.s.test_vmm_runtime = Some(runtime);
    serving.s.test_vmm_backend = Some(backend.clone());

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let idle_l = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
    let idle_p: Vec<i32> = idle_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..128).collect(),
        idle_p,
        idle_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 0);

    // 1. Direct `reclaim_idle_vram_prefixes_until(3)` demotes strictly 3 pages
    //    into L2 Host-VMM; slot 10 remains resident (5 VRAM + 3 Host-VMM).
    let evicted = serving.reclaim_idle_vram_prefixes_until(3);
    assert_eq!(
        evicted, 0,
        "L2 demotion must satisfy deficit with 0 evictions"
    );
    assert_eq!(serving.prefix_hook.metrics().evictions, 0);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].slot, 10);
    assert_eq!(pool.tier_stats().vram_free, 3);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 3);

    // 2. Mirror batch alloc needing 5 VRAM pages demotes 2 more pages (total 5
    //    in L2 Host-VMM), leases 5 strictly-VRAM pages, and evicts 0 entries.
    let mut fallback = 1_000u32;
    let mirror_batch = serving
        .alloc_rank_mirror_pages_for_write(5, &mut fallback)
        .expect("mirror alloc must demote 2 more pages to L2");
    assert_eq!(mirror_batch.len(), 5);
    assert!(mirror_batch.iter().all(|(pid, _)| *pid < 12));
    assert_eq!(serving.prefix_hook.metrics().evictions, 0);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 5);

    // 3. Stage 1b Wide rebalance destination lease needing the remaining 3 VRAM
    //    pages demotes slot 10's final 3 VRAM pages into L2 Host-VMM; slot 10
    //    stays warm in `self.cached` (all 8 pages in L2 Host-VMM, 0 evictions).
    let (rebal_lease, rebal_pages) = serving
        .reserve_wide_rebalance_dst_lease(2, 3, 77)
        .expect("rebalance dst lease must demote final 3 pages to L2");
    assert_eq!(rebal_pages.len(), 3);
    assert!(rebal_pages.iter().all(|&pid| pid < 12));
    assert_eq!(serving.prefix_hook.metrics().evictions, 0);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].slot, 10);
    assert!(
        serving.cached[0].pages.iter().all(|&p| p >= 12),
        "all 8 pages of slot 10 should now reside cleanly in L2 Host-VMM"
    );
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 8);
    drop(rebal_lease);
    drop(mirror_batch);
}

#[test]
fn reclaim_idle_vram_prefixes_demotes_disjoint_and_protects_held_during_phase1_source_hold() {
    // While `phase1_source_hold` is armed (`Wide -> Narrow` Phase-1 BAR1 mirror),
    // `reclaim_idle_vram_prefixes_until` must demote disjoint idle VRAM prefixes
    // into free L2 Host-VMM (retaining them in `self.cached` with zero evictions
    // and zero L3 `HostTier` parks) while refusing to demote or evict any entry
    // whose lease overlaps `phase1_source_hold.active_pages`.
    let pool = PagePool::with_tiers(12, 32, KvHygiene::Off, PageAllocPolicy::Buddy);
    let runtime = VmmTierRuntime::new_mock(
        test_planes(12, 32),
        12,
        32,
        0xE051,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("mock vmm runtime");
    let backend = std::rc::Rc::new(std::cell::RefCell::new(MockLiveVmmBackend::new()));

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.s.test_vmm_runtime = Some(runtime);
    serving.s.test_vmm_backend = Some(backend);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let held_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let held_p: Vec<i32> = held_l.pages().iter().map(|&p| p as i32).collect();
    let held_entry_page = *held_l.pages().first().expect("held entry page") as u32;
    let live_held_page = *_live.pages().first().expect("live page") as u32;
    let idle_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let idle_p: Vec<i32> = idle_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        idle_p,
        idle_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        (100..164).collect(),
        held_p,
        held_l,
        None,
        false,
        false,
    ));
    // Hold one live page (disjoint from slot 10) AND one page from slot 11.
    serving
        .phase1_source_hold
        .active_pages
        .insert(live_held_page);
    serving
        .phase1_source_hold
        .active_pages
        .insert(held_entry_page);

    // Asking for 4 VRAM pages demotes disjoint slot 10 to L2 without evicting
    // or cold-starting L3, leaving held slot 11 untouched in VRAM.
    let evicted = serving.reclaim_idle_vram_prefixes_until(4);
    assert_eq!(
        evicted, 0,
        "disjoint idle prefix must demote to L2, not evict"
    );
    assert_eq!(serving.prefix_hook.metrics().evictions, 0);
    assert_eq!(serving.host_tier.metrics_handle().snapshot().parks_total, 0);
    assert_eq!(pool.tier_stats().vram_free, 4);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 4);
    assert_eq!(serving.cached.len(), 2);
    let slot10 = serving
        .cached
        .iter()
        .find(|e| e.slot == 10)
        .expect("slot 10 retained in L2");
    assert!(slot10.pages.iter().all(|&p| p >= 12));
    let slot11 = serving
        .cached
        .iter()
        .find(|e| e.slot == 11)
        .expect("held slot 11 retained in VRAM");
    assert!(slot11.pages.iter().all(|&p| p < 12));

    // Requesting 8 VRAM pages (4 more than free) cannot demote or evict held
    // slot 11 either, so slot 11 stays cached and L3 stays untouched.
    let evicted_held = serving.reclaim_idle_vram_prefixes_until(8);
    assert_eq!(evicted_held, 0);
    assert_eq!(serving.prefix_hook.metrics().evictions, 0);
    assert_eq!(serving.host_tier.metrics_handle().snapshot().parks_total, 0);
    assert_eq!(pool.tier_stats().vram_free, 4);
    assert!(serving.cached.iter().any(|e| e.slot == 11));
}

#[test]
fn evict_idle_vram_prefixes_blocks_held_slot_even_with_live_reclaim_presence() {
    // Regression test for `[REVIEW-B7-45]` P0 (`transfer_index.rs:1126`):
    // when an active (`in_use`) entry exists, `reclaim_slot_presence` returns
    // `Some(...)`. Merging with `|=` must preserve the `phase1_source_hold`
    // block on slot 10 instead of overwriting `node.blocked = false`.
    let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let held_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let held_p: Vec<i32> = held_l.pages().iter().map(|&p| p as i32).collect();
    let held_page = *held_l.pages().first().expect("held page") as u32;
    let active_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let active_p: Vec<i32> = active_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        held_p,
        held_l,
        None,
        false,
        false,
    ));
    let mut active_entry = make_cached_entry(
        11,
        2,
        2,
        (100..164).collect(),
        active_p,
        active_l,
        None,
        false,
        false,
    );
    active_entry.in_use = true;
    serving.cached.push_back(active_entry);
    serving.phase1_source_hold.active_pages.insert(held_page);
    assert_eq!(pool.tier_stats().vram_free, 0);

    let evicted = serving.evict_idle_vram_prefixes_until(4);
    assert_eq!(
        evicted, 0,
        "held slot 10 must stay blocked even when reclaim_slot_presence returns Some"
    );
    assert_eq!(serving.cached.len(), 2);
    assert!(serving.cached.iter().any(|e| e.slot == 10));
    assert_eq!(serving.host_tier.metrics_handle().snapshot().parks_total, 0);
}

#[test]
fn reclaim_during_phase1_hold_protects_held_child_even_when_host_vmm_saturated() {
    // When L2 Host-VMM is 100% full during `phase1_source_hold`, L2 eviction to
    // make room for a disjoint cold VRAM entry must never pop a held VRAM child
    // (or its HostVmm parent) even if the parent is older than a disjoint cold
    // L2 sibling.
    let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let runtime = VmmTierRuntime::new_mock(
        test_planes(8, 8),
        8,
        8,
        0xE053,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("mock vmm runtime");
    let backend = std::rc::Rc::new(std::cell::RefCell::new(MockLiveVmmBackend::new()));

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);
    serving.s.test_vmm_runtime = Some(runtime);
    serving.s.test_vmm_backend = Some(backend);

    // G (slot 10, oldest L2 entry, 4 HostVmm pages) -> H (slot 11, held VRAM child, 2 pages).
    let g_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let g_p: Vec<i32> = g_l.pages().iter().map(|&p| p as i32).collect();
    let h_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let held_page = *h_l.pages().first().expect("held child page") as u32;
    let mut h_p = g_p.clone();
    h_p.extend(h_l.pages().iter().map(|&p| p as i32));
    // S (slot 12, newer disjoint L2 sibling, 4 HostVmm pages).
    let s_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let s_p: Vec<i32> = s_l.pages().iter().map(|&p| p as i32).collect();
    // D (slot 13, disjoint cold VRAM entry, 4 pages) + 2 live VRAM pages.
    let _live = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let d_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let d_p: Vec<i32> = d_l.pages().iter().map(|&p| p as i32).collect();

    let mut g = make_cached_entry(10, 1, 1, (0..64).collect(), g_p, g_l, None, false, false);
    g.last_active_ms = 1;
    let mut h = make_cached_entry(
        11,
        2,
        2,
        (0..96).collect(),
        h_p,
        h_l,
        Some(10),
        false,
        false,
    );
    h.last_active_ms = 2;
    let mut s = make_cached_entry(12, 3, 3, (200..264).collect(), s_p, s_l, None, false, false);
    s.last_active_ms = 10;
    let mut d = make_cached_entry(13, 4, 4, (400..464).collect(), d_p, d_l, None, false, false);
    d.last_active_ms = 4;
    serving.cached.push_back(g);
    serving.cached.push_back(h);
    serving.cached.push_back(s);
    serving.cached.push_back(d);
    serving.phase1_source_hold.active_pages.insert(held_page);
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let evicted = serving.reclaim_idle_vram_prefixes_until(4);
    assert_eq!(evicted, 1, "must evict only disjoint L2 sibling S");
    assert_eq!(pool.tier_stats().vram_free, 4);
    assert!(serving.cached.iter().any(|e| e.slot == 10));
    assert!(serving.cached.iter().any(|e| e.slot == 11));
    assert!(!serving.cached.iter().any(|e| e.slot == 12));
    let d_after = serving
        .cached
        .iter()
        .find(|e| e.slot == 13)
        .expect("disjoint D demoted to L2");
    assert!(d_after.pages.iter().all(|&p| p >= 8));
}

#[test]
fn reclaim_vram_to_host_vmm_lazily_drains_unsettled_promotion_when_in_flight_vram_zero() {
    // 1. Shortfall case: `in_flight_vram == 0` and an unsettled promotion tags
    //    the only demotable VRAM entry (slot 10). Live reclaim must lazily
    //    drain once after selection comes up short, then demote slot 10 to L2.
    {
        let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut runtime = VmmTierRuntime::new_mock(
            test_planes(8, 16),
            8,
            16,
            0xE054,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .expect("mock vmm runtime");
        let mut backend = MockLiveVmmBackend::new();
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.rank = 0;
        serving.page_tokens = 16;
        serving.session_cache = true;
        serving.stream = 0xBEEF;
        serving.kv_pool = Some(pool.clone());
        serving.cache_now_override = Some(600_000);

        let mut promo_lease = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let (_, displaced_p) = runtime
            .migrate_lease_wave_queued(
                &pool,
                &mut promo_lease,
                &[0, 1, 2, 3],
                PageTier::Vram,
                &mut backend,
            )
            .unwrap();
        runtime
            .commit_wave_event(
                vec![displaced_p.expect("displaced host lease")],
                vec![10],
                None,
                Vec::new(),
                &mut backend,
            )
            .unwrap();
        let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let p10: Vec<i32> = promo_lease.pages().iter().map(|&p| p as i32).collect();
        serving.cached.push_back(make_cached_entry(
            10,
            1,
            1,
            (0..64).collect(),
            p10,
            promo_lease,
            None,
            false,
            false,
        ));
        assert_eq!(runtime.in_flight_displaced_vram_pages(), 0);
        assert!(runtime.has_unsettled_promotions());
        assert_eq!(pool.tier_stats().vram_free, 0);

        let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 4);
        assert_eq!(rep.pages_demoted, 4);
        assert_eq!(pool.tier_stats().vram_free, 4);
        assert!(!runtime.has_unsettled_promotions());
        assert!(serving.cached[0].pages.iter().all(|&p| p >= 8));
        assert_eq!(
            backend.event_sync_recorded_counts,
            vec![1, 2],
            "shortfall case must lazily drain event 1 before recording and draining event 2"
        );
    }

    // 2. Non-regression control: when an unpromoted cold VRAM entry (slot 20)
    //    already satisfies `want_vram_free` alongside an unrelated unsettled
    //    promotion (slot 10, `in_flight_vram == 0`), reclaim must NOT drain
    //    eagerly before selection (single coalesced drain after demotion).
    {
        let pool = PagePool::with_tiers(12, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut runtime = VmmTierRuntime::new_mock(
            test_planes(12, 16),
            12,
            16,
            0xE055,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .expect("mock vmm runtime");
        let mut backend = MockLiveVmmBackend::new();
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.rank = 0;
        serving.page_tokens = 16;
        serving.session_cache = true;
        serving.stream = 0xBEEF;
        serving.kv_pool = Some(pool.clone());
        serving.cache_now_override = Some(600_000);

        let mut promo_lease = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let (_, displaced_p) = runtime
            .migrate_lease_wave_queued(
                &pool,
                &mut promo_lease,
                &[0, 1, 2, 3],
                PageTier::Vram,
                &mut backend,
            )
            .unwrap();
        runtime
            .commit_wave_event(
                vec![displaced_p.expect("displaced host lease")],
                vec![10],
                None,
                Vec::new(),
                &mut backend,
            )
            .unwrap();
        let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let cold_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let p10: Vec<i32> = promo_lease.pages().iter().map(|&p| p as i32).collect();
        let p20: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
        serving.cached.push_back(make_cached_entry(
            10,
            1,
            1,
            (0..64).collect(),
            p10,
            promo_lease,
            None,
            false,
            false,
        ));
        serving.cached.push_back(make_cached_entry(
            20,
            2,
            2,
            (100..164).collect(),
            p20,
            cold_l,
            None,
            false,
            false,
        ));
        assert_eq!(runtime.in_flight_displaced_vram_pages(), 0);
        assert!(runtime.has_unsettled_promotions());

        let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 4);
        assert_eq!(rep.pages_demoted, 4);
        assert_eq!(pool.tier_stats().vram_free, 4);
        assert_eq!(
            backend.event_sync_recorded_counts,
            vec![2, 2],
            "must coalesce into one post-demotion drain (both events recorded before first sync), never draining eagerly before selection"
        );
    }
}

#[test]
fn reclaim_idle_vram_prefixes_counts_l2_evictions_when_host_vmm_saturated() {
    // When L2 Host-VMM is 100% full, `reclaim_vram_to_host_vmm` evicts a cold
    // idle L2 entry to make room for demoting idle VRAM pages. Verify that
    // `reclaim_idle_vram_prefixes_until` reports that L2 eviction in its return
    // count rather than returning 0.
    let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let runtime = VmmTierRuntime::new_mock(
        test_planes(8, 8),
        8,
        8,
        0xE052,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("mock vmm runtime");
    let backend = std::rc::Rc::new(std::cell::RefCell::new(MockLiveVmmBackend::new()));

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);
    serving.s.test_vmm_runtime = Some(runtime);
    serving.s.test_vmm_backend = Some(backend);

    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 8).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..128).collect(),
        l2_p,
        l2_l,
        None,
        false,
        false,
    ));
    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let vram_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let vram_p: Vec<i32> = vram_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        (1000..1064).collect(),
        vram_p,
        vram_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let evicted = serving.reclaim_idle_vram_prefixes_until(4);
    assert_eq!(
        evicted, 1,
        "must report the cold L2 Host-VMM eviction performed to make room for VRAM demotion"
    );
    assert_eq!(serving.prefix_hook.metrics().evictions, 1);
    assert_eq!(pool.tier_stats().vram_free, 4);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 4);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].slot, 11);
}

#[test]
fn grow_decode_pages_reclaims_idle_vram_to_host_vmm_instead_of_spilling_live_decode() {
    // 12 VRAM pages + 16 Host-VMM pages:
    // - 2 active decode lanes own 2 VRAM pages each (4 VRAM pages) and each
    //   has 32 prompt tokens (page_tokens = 16), so `lane_pages_needed == 3`
    //   (`missing = 1` each, batched `wanted = 2`).
    // - 1 idle SessionCache prefix holds the remaining 8 VRAM pages ->
    //   `vram_free == 0` while `host_vmm_free == 16` (`pool.free_pages() == 16`).
    // Base `grow_decode_pages` calls `evict_idle_prefixes_until(1)`, sees
    // `pool.free_pages() == 16 >= 1`, demotes 0 pages, and silently spills both
    // live decode lanes onto Host-VMM (`pid >= 12`). With batched
    // `ensure_live_kv_headroom(2)`, strictly 2 deficit pages of the idle prefix
    // are demoted to Host-VMM and BOTH live decode lanes grow in GDDR7 VRAM.
    let (mut serving, pool, runtime, backend) = make_live_vmm_fixture(12, 16);
    let backend = std::rc::Rc::new(std::cell::RefCell::new(backend));
    serving.cache_now_override = Some(600_000);
    serving.s.test_vmm_runtime = Some(runtime);
    serving.s.test_vmm_backend = Some(backend.clone());
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    let mut live = Vec::new();
    let mut clients = Vec::new();
    for slot in 0..2i64 {
        let lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let (conn, client) = crate::serve::tests::pair();
        clients.push(client);
        let mut lane = crate::serve::tests::test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1; 32].into();
        lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
        lane.pool_lease = Some(lease);
        lane.steps = 0;
        live.push(lane);
    }

    let idle_lease = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
    let idle_pages: Vec<i32> = idle_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..128).collect(),
        idle_pages,
        idle_lease,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 16);
    assert_eq!(pool.free_pages(), 16);

    let ended = serving.grow_decode_pages(&mut live);
    assert!(ended.is_empty(), "both growing lanes must be funded");
    assert_eq!(live.len(), 2);
    for (idx, lane) in live.iter().enumerate() {
        assert_eq!(lane.pages.len(), 3, "lane {idx} must grow by 1 page");
        let grown_pid = lane.pages[2] as u64;
        assert!(
            grown_pid < vram_cap,
            "lane {idx} grew onto HostVmm page {grown_pid} >= vram_cap {vram_cap} \
             instead of reclaiming idle VRAM prefix to L2"
        );
    }
    assert_eq!(
        serving.cached.len(),
        1,
        "idle prefix must be demoted to HostVmm, not evicted"
    );
    let demoted_idle_pages = serving.cached[0]
        .pages
        .iter()
        .filter(|&&p| (p as u64) >= vram_cap)
        .count();
    assert_eq!(
        demoted_idle_pages, 2,
        "reclaim_vram_to_host_vmm(2) must demote strictly the 2 needed deficit pages to HostVmm"
    );
    assert_eq!(pool.tier_stats().host_vmm_in_use, 2);
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert!(
        !backend.borrow().copy_ops.is_empty(),
        "VMM demotion DMA must have run to reclaim VRAM ahead of HostVmm spill"
    );
    drop(clients);
}
