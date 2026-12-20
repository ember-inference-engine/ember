use super::*;

#[test]
fn non_urgent_retention_skips_only_active_hot_shared_entries_not_idle_tier3() {
    // Default watermarks: high=90%, urgent=97.5%, low=82%.
    let pool = PagePool::with_tiers(100, 100, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(100, 100), 100, 100, 0xB400, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    let now_ms = 600_000u64;
    serving.cache_now_override = Some(now_ms);

    // Active-window shared entry (tier 3, active) must stay in VRAM.
    let active_lease = pool.lease_in_tier(PageTier::Vram, 10).unwrap();
    let active_pages: Vec<i32> = active_lease.pages().iter().map(|&p| p as i32).collect();
    let mut active = make_cached_entry(
        10,
        1,
        10,
        (0..160).collect(),
        active_pages,
        active_lease,
        None,
        true,
        false,
    );
    active.last_active_ms = now_ms - 5_000;
    // Idle shared entry (tier 3, active=false): 120s idle is outside the active
    // window but still inside the 240s protected window.
    let idle_lease = pool.lease_in_tier(PageTier::Vram, 10).unwrap();
    let idle_pages: Vec<i32> = idle_lease.pages().iter().map(|&p| p as i32).collect();
    let mut idle = make_cached_entry(
        20,
        2,
        20,
        (200..360).collect(),
        idle_pages,
        idle_lease,
        None,
        true,
        false,
    );
    idle.last_active_ms = now_ms - 120_000;
    serving.cached.push_back(active);
    serving.cached.push_back(idle);
    let _live = pool.lease_in_tier(PageTier::Vram, 72).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 92);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep.pages_demoted, 10,
        "only the 120s-idle tier-3 shared entry is eligible at 92% VRAM"
    );
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 10)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p < 100),
        "active-window shared/forked entry (tier>=2 && active) must remain in GDDR7"
    );
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 20)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p >= 100),
        "idle tier-3 shared/forked entry must demote under non-urgent pressure"
    );
}

#[test]
fn cached_chain_unsettled_promotion_check_is_allocation_free_and_walks_ancestors() {
    // 16 VRAM + 16 HostVmm. Root slot 10 (2 HostVmm pages) -> descendant slot 11
    // (parent 10, 2 VRAM pages), plus unrelated VRAM root slot 12 (2 VRAM pages).
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 7_000;
    cfg.policy.promote_min_vram_free_bps = 5_000;
    cfg.policy.max_promote_bytes_per_step = 64 * 1024 * 1024;
    let runtime = VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0x4242, Some(&pool), cfg)
        .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.kv_pool = Some(pool.clone());

    let l10 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let p10: Vec<i32> = l10.pages().iter().map(|&p| p as i32).collect();
    let l11 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut p11 = p10.clone();
    p11.extend(l11.pages().iter().map(|&p| p as i32));
    let l12 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let p12: Vec<i32> = l12.pages().iter().map(|&p| p as i32).collect();

    serving.cached.push_back(make_cached_entry(
        10,
        1,
        50,
        (100..132).collect(),
        p10,
        l10,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        60,
        (100..164).collect(),
        p11,
        l11,
        Some(10),
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        12,
        3,
        70,
        (800..832).collect(),
        p12,
        l12,
        None,
        false,
        false,
    ));

    // Attach the runtime so `cached_chain_has_unsettled_vmm_promotion` observes
    // its live unsettled-promotion state throughout the test.
    serving.s.test_vmm_runtime = Some(runtime);

    // Before any async promotion the fast path exits before touching the chain.
    let (before, unsettled) = crate::serve::tests::count_allocations(|| {
        serving.cached_chain_has_unsettled_vmm_promotion(1)
    });
    assert!(!unsettled);
    assert_eq!(
        before.allocations, 0,
        "no-unsettled-promotion early exit must not allocate"
    );

    // Wave 1 promotes root slot 10 asynchronously; the child slot 11 inherits the
    // updated pages and both slots stay unsettled until the GPU event completes.
    let mut runtime = serving.s.test_vmm_runtime.take().expect("attached runtime");
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_promoted, 2);
    assert!(runtime.is_slot_promotion_unsettled(10));
    assert!(runtime.is_slot_promotion_unsettled(11));
    serving.s.test_vmm_runtime = Some(runtime);

    // Add a fresh resident child of slot 10 *after* the promotion: slot 13 itself is
    // not in the unsettled set, so the check must walk its resident parent chain to
    // find unsettled ancestor slot 10. Base allocates two Vecs through
    // `resolve_cached_chain`; the scratch-backed walk allocates nothing.
    let root_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == 10)
        .expect("promoted root")
        .pages
        .clone();
    let l13 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut p13 = root_pages;
    p13.extend(l13.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        13,
        4,
        80,
        (100..196).collect(),
        p13,
        l13,
        Some(10),
        false,
        false,
    ));
    let child_idx = serving.cached.len() - 1;

    let (walked, unsettled_ancestor) = crate::serve::tests::count_allocations(|| {
        serving.cached_chain_has_unsettled_vmm_promotion(child_idx)
    });
    assert!(
        unsettled_ancestor,
        "fresh child must see its unsettled promoted ancestor slot 10"
    );
    assert_eq!(
        walked.allocations, 0,
        "hot-path ancestor walk must reuse scratch and allocate zero heap memory"
    );

    // Unrelated resident chain slot 12 must still report no unsettled promotion.
    let (unrelated_allocs, unrelated_unsettled) = crate::serve::tests::count_allocations(|| {
        serving.cached_chain_has_unsettled_vmm_promotion(2)
    });
    assert!(!unrelated_unsettled);
    assert_eq!(unrelated_allocs.allocations, 0);
}

#[test]
fn maintenance_credits_pending_demotions_before_and_after_peer_reclaim() {
    // Default low water is 16/20. At 18/20 queue two pages of D2H, but
    // leave their completion event pending while follower blocks arrive.
    for (peers, extra_live, expected_peers, expected_demote) in
        [(2, 0, 1, 0), (1, 1, 0, 0), (1, 2, 0, 1)]
    {
        let (mut s, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 20);
        for (slot, count) in [(10, 2), (11, 15)] {
            let lease = pool.lease_in_tier(PageTier::Vram, count).unwrap();
            let pages = lease.pages().iter().map(|&p| p as i32).collect();
            s.cached.push_back(make_cached_entry(
                slot,
                slot as u64,
                slot as u64,
                vec![slot as u32; count * 16],
                pages,
                lease,
                None,
                false,
                false,
            ));
        }
        let temporary = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let first = s.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(first.pages_demoted, 2);
        assert_eq!(runtime.in_flight_displaced_vram_pages(), 2);
        drop(temporary);
        let _live =
            (extra_live > 0).then(|| pool.lease_in_tier(PageTier::Vram, extra_live).unwrap());
        for i in 0..peers {
            let lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
            s.peer_block_cache
                .insert([i; 16], lease.pages()[0] as u32, Some(lease));
        }
        let second = s.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(s.peer_block_cache.reclaimable_pages(), expected_peers);
        assert_eq!(second.pages_demoted, expected_demote);
        assert_eq!(second.pages_promoted, 0);
        assert!(backend.sync_events.is_empty());
        backend.complete_all_recorded();
        runtime.poll_retirements(&mut backend).unwrap();
        assert_eq!(pool.tier_stats().vram_in_use, 16);
    }
}

#[test]
fn demotion_exclusions_cover_slot_aliases_and_expire_on_reselection() {
    for base in [0, LIVE_DENSE_SLOT_LIMIT as i64] {
        let (mut s, pool, runtime, _) = make_live_vmm_fixture(8, 8);
        for (idx, slot) in [3, 1, 3, 2, 4].into_iter().enumerate() {
            let lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
            let seq = idx as u64 + 1;
            s.cached.push_back(make_cached_entry(
                base + slot,
                seq,
                seq,
                vec![idx as u32; 16],
                vec![lease.pages()[0] as i32],
                lease,
                None,
                false,
                false,
            ));
        }
        let mut scratch = VmmLiveScratch::new();
        let dense = scratch.try_build_dense(&s.cached, None, 0, None, &runtime);
        assert_eq!(dense, base == 0);
        let mut sparse =
            (!dense).then(|| SparseSlotGraph::build(&s.cached, None, 0, None, &runtime));
        scratch.visit_gen_cur = u32::MAX;
        for (protected, expected) in [
            (vec![base + 3, base + 1], vec![3, 4]),
            (vec![base + 2], vec![0, 1, 2, 4]),
            (vec![], vec![0, 1, 2, 3, 4]),
        ] {
            s.select_cold_vram_demote_actions(
                &mut scratch,
                sparse.as_mut(),
                100_000,
                &EvictionContext::default(),
                8,
                8,
                &protected,
                false,
            );
            let selected: Vec<_> = scratch
                .selected_actions
                .iter()
                .map(|a| a.deque_idx)
                .collect();
            assert_eq!(selected, expected);
        }
    }
}

#[test]
fn fence_entries_stack_and_heap_paths_handle_small_and_large_batches() {
    // Exercise both the <=16 stack-array fast path and the >16 heap fallback
    // in `fence_compute_stream_if_entries_hold_host_vmm`.
    for batch_len in [4usize, 20usize] {
        let cap = batch_len + 4;
        let (mut s, pool, mut runtime, mut backend) = make_live_vmm_fixture(cap, cap);
        let mut entries = Vec::with_capacity(batch_len);
        for i in 0..batch_len {
            let lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
            let pages = vec![lease.pages()[0] as i32];
            s.cached.push_back(make_cached_entry(
                (i + 1) as i64,
                (i + 1) as u64,
                (i + 1) as u64,
                vec![i as u32; 16],
                pages,
                lease,
                None,
                false,
                false,
            ));
        }
        let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let rep = s.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert!(rep.pages_demoted > 0);
        // Move entries into a local slice for the fence helper while runtime has
        // an unsettled demotion event.
        while let Some(entry) = s.cached.pop_front() {
            entries.push(entry);
        }
        s.s.test_vmm_runtime = Some(runtime);
        let (cost, ()) = crate::serve::tests::count_allocations(|| {
            s.fence_compute_stream_if_entries_hold_host_vmm(&entries);
        });
        if batch_len <= 16 {
            assert_eq!(
                cost.allocations, 0,
                "small entry fence batch must use stack slot array without heap allocation"
            );
        }
    }
}
