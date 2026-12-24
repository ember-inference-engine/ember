use super::*;

#[test]
fn compute_stream_fence_stream_syncs_copy_stream_when_wait_and_drain_sync_fail() {
    let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 2 * 65_536;
    let mut runtime = VmmTierRuntime::new_mock(test_planes(8, 8), 8, 8, 0x4444, Some(&pool), cfg)
        .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _live = pool.lease_in_tier(PageTier::Vram, 6).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));
    let dem = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(dem.pages_demoted, 2);
    assert!(runtime.has_unsettled_demotions());

    backend.fail_stream_wait = true;
    backend.fail_event_sync = true;
    let copy_stream = runtime.copy_stream();
    let mut report = VmmLiveMaintenanceReport::default();

    serving.fence_compute_stream_for_vmm(&mut runtime, &mut backend, &mut report);

    assert_eq!(
        backend.stream_syncs,
        vec![copy_stream],
        "double fence failure must stream_sync the copy stream as the final safety barrier"
    );
    assert!(backend.stream_waits.is_empty());
    assert!(report.compute_stream_fenced);
}

fn assert_duplicate_root_slot_swaps_update_sibling(root_slot: i64) {
    let pool = PagePool::with_tiers(12, 24, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 2 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(12, 24), 12, 24, 0x9992, Some(&pool), cfg).unwrap();
    let mut backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xaaaa;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(100_000);

    let l_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_sibling = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_fill = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
    let root_pages: Vec<i32> = l_root.pages().iter().map(|&p| p as i32).collect();
    let sibling_tail: Vec<i32> = l_sibling.pages().iter().map(|&p| p as i32).collect();
    let mut sibling_pages = root_pages.clone();
    sibling_pages.extend(sibling_tail.iter().copied());

    // Cold root entry at `root_slot`, plus a duplicate-slot sibling entry
    // (same slot, distinct lease tail) that shares the root's prefix page IDs.
    serving.cached.push_back(make_cached_entry(
        root_slot,
        1,
        10,
        vec![1; 32],
        root_pages.clone(),
        l_root,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        root_slot,
        2,
        20,
        vec![2; 64],
        sibling_pages.clone(),
        l_sibling,
        None,
        false,
        false,
    ));
    // Active filler keeps VRAM at 100% so the watermark selects the cold root.
    let mut filler = make_cached_entry(
        root_slot + 10,
        3,
        30,
        vec![3; 128],
        l_fill.pages().iter().map(|&p| p as i32).collect(),
        l_fill,
        None,
        false,
        false,
    );
    filler.in_use = true;
    serving.cached.push_back(filler);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.entries_migrated, 1);
    assert_eq!(rep.pages_demoted, 2);
    assert_eq!(
        rep.descendants_updated, 1,
        "duplicate root-slot sibling must be updated with the migrated page swaps"
    );
    let migrated = serving
        .cached
        .iter()
        .find(|e| e.seq == 1)
        .expect("root entry");
    let sibling = serving
        .cached
        .iter()
        .find(|e| e.seq == 2)
        .expect("duplicate root-slot sibling");
    assert!(migrated.pages.iter().all(|&p| p >= 12));
    assert_eq!(&sibling.pages[..2], &migrated.pages[..2]);
    assert_eq!(sibling.page_base, i64::from(migrated.pages[0]));
    assert_eq!(&sibling.pages[2..], &sibling_tail[..]);
}

#[test]
fn duplicate_root_slot_sibling_entries_receive_migrated_page_swaps_dense_and_sparse() {
    assert_duplicate_root_slot_swaps_update_sibling(10);
    assert_duplicate_root_slot_swaps_update_sibling((LIVE_DENSE_SLOT_LIMIT as i64) + 100);
}

#[test]
fn try_retire_parked_subtree_leaves_suffix_visible_and_polls_async_pin_watcher() {
    use crate::dual_mode::p2p_transfer::{
        execute_pinned_wide_peer_hydration, PeerTransferSync, WidePeerHydrationOutcome,
        WidePeerHydrationPolicy,
    };
    use crate::dual_mode::runtime::{AsyncWidePinWatcher, DualModeWorldState};
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{
        PeerMemoryTable, PeerMirrorResources, PeerRankMemory, PeerRowPool,
    };
    use crate::dual_mode::{DualModePolicy, TransferGeometry};
    use crate::session::KvPlane;
    use crate::session_cache::{BlockChain, BlockDigest};
    use std::collections::BTreeSet;

    struct SimpleRes(u32);
    impl PeerMirrorResources for SimpleRes {
        fn pin_cached_block(&mut self, _rank: usize, _digest: BlockDigest) -> anyhow::Result<u32> {
            anyhow::bail!("unexpected cached bind")
        }
        fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys_page_id: u32) {}
        fn alloc_page(&mut self, _rank: usize) -> anyhow::Result<u32> {
            let p = self.0;
            self.0 += 1;
            Ok(p)
        }
        fn free_page(&mut self, _rank: usize, _phys_page_id: u32) {}
    }

    let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut runtime = VmmTierRuntime::new_mock(
        test_planes(8, 8),
        8,
        8,
        0x4445,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("runtime");
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());

    let l_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_child = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let p_root: Vec<i32> = l_root.pages().iter().map(|&p| p as i32).collect();
    let mut p_child = p_root.clone();
    p_child.extend(l_child.pages().iter().map(|&p| p as i32));
    let toks10: Vec<u32> = (100..132).collect();
    let mut toks11 = toks10.clone();
    toks11.extend(200..232);

    serving.cached.push_back(make_cached_entry(
        10, 1, 10, toks10, p_root, l_root, None, false, false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        20,
        toks11.clone(),
        p_child,
        l_child,
        Some(10),
        false,
        false,
    ));

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 1,
    )));
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 32,
        active_fleet_pages: 64,
        pages_per_rank: 1024,
        min_peer_free_pages: 900,
        pending_mirror_pages: 0,
    });
    let ranks: Vec<PeerRankMemory> = (0..2)
        .map(|rank| {
            let mem = PeerRankMemory {
                rank,
                context: (rank as u64 + 1) << 40,
                kv_planes: vec![KvPlane {
                    va: ((rank as u64 + 1) << 44) + 0x1000,
                    page_bytes: 256,
                    pages: 16,
                    vmm_vram_bytes: 0,
                    vmm_host_chunk_bytes: 0,
                }],
                state_pool: PeerRowPool {
                    base_va: ((rank as u64 + 1) << 44) + 0x10_0000,
                    row_stride: 128,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            };
            dm.register_peer_memory(mem.clone()).expect("register peer");
            mem
        })
        .collect();
    let mut digests = crate::dual_mode::digest_cache::DualModeDigestCache::default();
    digests.sync_vmm_tier_state(Some(8), runtime.migration_epoch());
    digests.sync_parked_checkpoints_filtered(0, &serving.cached, 16, &dm, false, |_| false);
    assert_eq!(dm.parked_checkpoint_count(), 2);

    let chain11 = BlockChain::new(16, [0u8; 32], &toks11);
    let geom = TransferGeometry {
        page_tokens: 16,
        page_bytes: 256,
        state_row_bytes: 128,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    let pinned_child = dm
        .acquire_wide_peer_hydration(
            1,
            15,
            chain11.hashes(),
            toks11.len(),
            Some(&toks11),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .expect("acquire hydration")
        .expect("rank 1 must pin rank 0 slot 11");
    assert!(dm.is_parked_slot_p2p_pinned(0, 11));
    assert_eq!(dm.pinned_parked_snapshot_rows_for_rank(0), vec![11]);
    assert!(dm.pinned_parked_snapshot_rows_for_rank(1).is_empty());

    // The child pin protects its parent on the owner only. Reuse scratch
    // across ranks to catch stale generation flags as well as missing roots.
    let mut dense = VmmLiveScratch::new();
    for rank in [0, 1] {
        assert!(dense.try_build_dense(&serving.cached, Some(&dm), rank, None, &runtime));
        let sparse = SparseSlotGraph::build(&serving.cached, Some(&dm), rank, None, &runtime);
        for slot in [10, 11] {
            assert_eq!(dense.dense_slot_blocked(slot), rank == 0);
            assert_eq!(sparse.p2p_pinned_subtrees.contains(&slot), rank == 0);
        }
    }

    // Leading negative slot is skipped; pinned slot 11 stops traversal before
    // slot 10, leaving slot 10 visible and epoch unchanged.
    let epoch_before = runtime.migration_epoch();
    let deferred = dm.wide_peer_hydration_stats().evictions_deferred_by_pin;
    let blocked = retire_subtree_for_vmm_migration(&dm, 0, &[-1, 11, 10], &mut runtime);
    assert_eq!(blocked, SubtreeRetireStatus::Pinned { retired_any: false });
    assert_eq!(runtime.migration_epoch(), epoch_before);
    assert_eq!(
        dm.parked_checkpoint_count(),
        2,
        "suffix after a pin must stay visible"
    );
    assert_eq!(
        dm.wide_peer_hydration_stats().evictions_deferred_by_pin,
        deferred + 1
    );

    // Submit the pinned hydration asynchronously and wrap its in-flight guard
    // in an AsyncWidePinWatcher: an incomplete event still defers, while a
    // signaled event settles the watcher mid-subtree and retires both slots.
    let memory = PeerMemoryTable::new(ranks).expect("peer memory table");
    let backend = MockVramPeerBackend::from_memory(&memory);
    let mut res = SimpleRes(0);
    let WidePeerHydrationOutcome::AsyncInFlight(guard) = execute_pinned_wide_peer_hydration(
        &dm,
        pinned_child,
        &memory,
        1,
        PeerTransferSync::RecordEvent(0x77),
        &backend,
        &mut res,
    )
    .expect("async wide hydration") else {
        panic!("expected AsyncInFlight");
    };
    let watcher = AsyncWidePinWatcher::new(0, 11, 1, 0xCAFE, 0x77, guard);
    dm.register_async_wide_pin_watcher(Arc::clone(&watcher));

    let still_pending = retire_subtree_for_vmm_migration_with_poller(
        &dm,
        0,
        &[-1, 11, 10],
        &mut runtime,
        |_, _, _| Ok(false),
    );
    assert_eq!(
        still_pending,
        SubtreeRetireStatus::Pinned { retired_any: false }
    );
    assert_eq!(dm.parked_checkpoint_count(), 2);

    let mut polled_events = Vec::new();
    let settled = retire_subtree_for_vmm_migration_with_poller(
        &dm,
        0,
        &[10, 10, -1, 11],
        &mut runtime,
        |dst_rank, dst_ctx, event| {
            polled_events.push((dst_rank, dst_ctx, event));
            Ok(true)
        },
    );
    assert_eq!(settled, SubtreeRetireStatus::Ready { retired_any: true });
    assert_eq!(polled_events, vec![(1, 0xCAFE, 0x77)]);
    assert_eq!(dm.parked_checkpoint_count(), 0);
    assert_eq!(
        dm.try_retire_parked_subtree(0, &[10, 11]),
        SubtreeRetireStatus::Ready { retired_any: false }
    );
    dm.unregister_async_wide_pin_watcher(&watcher);
}

#[test]
fn demotion_keeps_both_parents_of_a_pinned_descendants_aliased_slot() {
    let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let runtime = VmmTierRuntime::new_mock(
        test_planes(8, 8),
        8,
        8,
        0xFACE,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .unwrap();
    let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(16, [7; 32], &[4; 16]));
    let keys = std::collections::HashSet::from([(chain.domain(), *chain.hashes().last().unwrap())]);
    let ctx = EvictionContext::default().with_pinned_anchors(Some(&keys));
    let mut cached = std::collections::VecDeque::new();
    for (slot, parent) in [
        (10, None),
        (20, None),
        (30, Some(10)),
        (30, Some(20)),
        (40, Some(30)),
        (50, None),
    ] {
        let lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let seq = cached.len() as u64 + 1;
        let mut entry = make_cached_entry(
            slot,
            seq,
            seq,
            vec![seq as u32; 16],
            vec![lease.pages()[0] as i32],
            lease,
            parent,
            false,
            false,
        );
        entry.chain = (slot == 40).then(|| std::sync::Arc::clone(&chain));
        cached.push_back(entry);
    }
    let mut scratch = VmmLiveScratch::new();
    for _ in 0..2 {
        assert!(scratch.try_build_dense(&cached, None, 0, None, &runtime));
        let gen_id = scratch.next_visit_gen();
        scratch.mark_pinned_anchor_ancestors_dense(&cached, &ctx, gen_id);
        let mut sparse = SparseSlotGraph::build(&cached, None, 0, None, &runtime);
        sparse.mark_pinned_anchor_subtrees(&cached, &ctx, &mut scratch.subtree_slots);
        for slot in [10, 20, 30, 40, 50] {
            assert_eq!(scratch.dense_slot_demote_blocked(slot, gen_id), slot != 50);
            assert_eq!(sparse.is_demote_blocked(slot), slot != 50);
        }
        assert!(scratch.try_build_dense(&cached, None, 0, Some(40), &runtime));
        let active = SparseSlotGraph::build(&cached, None, 0, Some(40), &runtime);
        for slot in [10, 20, 30, 40, 50] {
            assert_eq!(scratch.dense_slot_blocked(slot), slot != 50);
            assert_eq!(active.is_blocked(slot), slot != 50);
        }
        cached.swap(2, 3);
    }
}

#[test]
fn vmm_cold_demotion_protects_pinned_anchor_and_ancestor_chain_in_dense_and_sparse_graphs() {
    // Exercise both dense (`slot < LIVE_DENSE_SLOT_LIMIT`) and sparse
    // (`slot >= LIVE_DENSE_SLOT_LIMIT`) slot graphs.
    for (slot_parent, slot_child, slot_sibling) in
        [(10i64, 11i64, 12i64), (70_000i64, 70_001i64, 70_002i64)]
    {
        // 8 VRAM pages + 16 Host-VMM pages; demote when >= 75% VRAM used (6/8)
        // down to 50% (4/8), the same geometry as the active-prepark guard.
        let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 7_500;
        cfg.policy.demote_low_water_bps = 5_000;
        cfg.policy.promote_min_vram_free_bps = 2_500;
        cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
        cfg.policy.max_promote_bytes_per_step = 4 * 65_536;
        let mut runtime =
            VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0xFACE, Some(&pool), cfg)
                .expect("mock vmm runtime");
        let mut backend = MockLiveVmmBackend::new();

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.stream = 0xBEEF;
        serving.kv_pool = Some(pool.clone());

        let root_tokens: Vec<u32> = (0..32).collect();
        let child_tokens: Vec<u32> = (0..64).collect();
        let sibling_tokens: Vec<u32> = (1000..1032).collect();
        let domain = [0x5a; 32];
        let root_chain = crate::session_cache::BlockChain::new(16, domain, &root_tokens);
        let child_chain = crate::session_cache::BlockChain::new(16, domain, &child_tokens);
        let sibling_chain = crate::session_cache::BlockChain::new(16, domain, &sibling_tokens);
        let pin_key = (
            child_chain.domain(),
            *child_chain.hashes().last().expect("child chain tip"),
        );
        // Pin the child anchor through the real #2658 continuation store.
        serving
            .continuations
            .create_or_append(
                &serde_json::json!({
                    "name": "pinned-chain",
                    "messages": [{"role": "user", "content": "anchor"}],
                    "pinned": true
                }),
                None,
                "pinned-scope",
                "",
                1_000,
                |_msgs, _tools, _salt, _pinned, _ids| crate::serve::continuations::PinBasis {
                    token_count: child_tokens.len(),
                    pin_keys: vec![pin_key],
                },
            )
            .expect("pin child continuation anchor");

        let p_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p_pages: Vec<i32> = p_lease.pages().iter().map(|&p| p as i32).collect();
        let c_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let mut c_pages = p_pages.clone();
        c_pages.extend(c_lease.pages().iter().map(|&p| p as i32));
        let s_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let s_pages: Vec<i32> = s_lease.pages().iter().map(|&p| p as i32).collect();

        let mut parent = make_cached_entry(
            slot_parent,
            1,
            1,
            root_tokens,
            p_pages.clone(),
            p_lease,
            None,
            false,
            false,
        );
        parent.chain = Some(std::sync::Arc::new(root_chain));
        let mut child = make_cached_entry(
            slot_child,
            2,
            2,
            child_tokens,
            c_pages.clone(),
            c_lease,
            Some(slot_parent),
            false,
            false,
        );
        child.chain = Some(std::sync::Arc::new(child_chain));
        let mut sibling = make_cached_entry(
            slot_sibling,
            3,
            100,
            sibling_tokens,
            s_pages.clone(),
            s_lease,
            None,
            false,
            false,
        );
        sibling.chain = Some(std::sync::Arc::new(sibling_chain));
        serving.cached.push_back(parent);
        serving.cached.push_back(child);
        serving.cached.push_back(sibling);

        let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(
            rep.pages_demoted, 2,
            "only the unpinned sibling may demote; pinned child and its parent must stay in VRAM"
        );
        let cur_parent = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_parent)
            .unwrap();
        let cur_child = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_child)
            .unwrap();
        let cur_sibling = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_sibling)
            .unwrap();
        assert_eq!(
            cur_parent.pages, p_pages,
            "ancestor of pinned anchor must keep exact VRAM pages"
        );
        assert_eq!(
            cur_child.pages, c_pages,
            "pinned anchor leaf must keep exact VRAM pages"
        );
        assert!(
            cur_sibling.pages.iter().all(|&p| p >= 8),
            "unrelated idle sibling must demote to Host-VMM"
        );
    }
}
