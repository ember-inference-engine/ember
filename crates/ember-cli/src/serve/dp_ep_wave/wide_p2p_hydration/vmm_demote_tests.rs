//! Wide P2P hydration on Two-Tier VMM pools must demote idle VRAM prefixes
//! into L2 Host-NUMA VMM before falling back to eviction/parking, while still
//! vacating a hot snapshot row when the hot ring is 100% full without
//! `--snapshot-overflow`.

use std::cell::RefCell;
use std::rc::Rc;

use super::tests::{
    make_mock_world, make_text_input, make_wide_serving, park_checkpoint_with_vram_pattern,
    PAGE_TOKENS,
};
use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
use crate::serve::cache::{store_key_with_salt, CachedPrefix};
use crate::serve::StateArm;
use crate::session::vmm_controller::{VmmTierRuntime, VmmTierRuntimeConfig};
use crate::session::vmm_tier::VmmPlaneDescriptor;
use crate::vmm_migrate::tests::MockVmmBackend;

#[test]
fn wide_p2p_hydration_demotes_idle_vram_to_host_vmm_instead_of_evicting_when_hot_row_free() {
    // 16 VRAM + 64 Host-VMM on Rank 1 with a mounted VmmTierRuntime:
    // - Slot 5 holds an older idle 14-page Host-VMM checkpoint (`host_vmm_in_use = 14`,
    //   ~78% Host-VMM free — matching the stress run's 26.5%-used L2).
    // - Slots 6 and 7 hold two idle 8-page VRAM checkpoints (`vram_free = 0`),
    //   while free hot snapshot rows exist (`8..15`).
    // Hydrating an 8-page peer prefix from Rank 0 must demote 8 idle VRAM pages
    // cleanly into L2 Host-VMM with ZERO checkpoint evictions (and thus zero L3
    // `HostTier` parks), keeping slots 5, 6, and 7 resident in `t1.cached`.
    let (world, table, backend) = make_mock_world(2);
    let mut t0 = make_wide_serving(0, &world, true);
    let mut t1 = make_wide_serving(1, &world, true);
    let tiered = ember_core::PagePool::with_tiers(
        16,
        64,
        ember_core::KvHygiene::Off,
        ember_core::PageAllocPolicy::default(),
    );
    let planes = vec![VmmPlaneDescriptor {
        name: "kv_pages".to_owned(),
        va: 0x20_0000_0000,
        page_bytes: 4096,
        total_pages: 80,
        pinned_in_vram: false,
        vmm_vram_bytes: 0,
        vmm_host_chunk_bytes: 0,
    }];
    let runtime = VmmTierRuntime::new_mock(
        planes.clone(),
        16,
        64,
        0xD00D,
        Some(&tiered),
        VmmTierRuntimeConfig::default(),
    )
    .expect("mock vmm runtime");
    let vmm_backend = Rc::new(RefCell::new(MockVmmBackend::new(&planes)));
    t1.kv_pool = Some(tiered.clone());
    t1.s.test_vmm_runtime = Some(runtime);
    t1.s.test_vmm_backend = Some(vmm_backend);
    if let Some(boot) = t1.prefix_boot.as_mut() {
        boot.capacity_pages = Some(80);
    }

    // Seed older idle Host-VMM entry on slot 5 (14 Host-VMM pages).
    let host_lease = tiered
        .lease_in_tier(ember_core::PageTier::HostVmm, 14)
        .expect("host vmm lease");
    let host_pages: Vec<i32> = host_lease.pages().iter().map(|&p| p as i32).collect();
    let host_toks: Vec<u32> = (0..(14 * PAGE_TOKENS) as u32)
        .map(|i| 610_000 + i)
        .collect();
    let boot = t1.prefix_boot.as_ref().cloned().expect("t1 boot");
    let host_key = store_key_with_salt(&boot, &host_toks, false, &t1.render, host_toks.len(), None)
        .expect("host key");
    t1.cached.push_back(CachedPrefix {
        key: host_key,
        slot: 5,
        page_base: host_pages[0] as i64,
        pages: host_pages,
        lease: Some(host_lease),
        stored_pages: 14,
        page_count: 14,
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
    });

    // Fill all 16 VRAM pages with two idle 8-page checkpoints (slots 6 and 7).
    t1.prefix_seq = 9;
    for (idx, slot) in [6i64, 7].into_iter().enumerate() {
        let filler: Vec<u32> = (0..(8 * PAGE_TOKENS) as u32)
            .map(|i| 710_000 + (idx as u32) * 4096 + i)
            .collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut t1,
            &table,
            &backend,
            &filler,
            slot,
            None,
            (0x41 + idx) as u8,
        );
        if let Some(entry) = t1.cached.iter_mut().find(|e| e.slot == slot) {
            entry.seq = 10 + idx as u64;
            entry.last_used = 10 + idx as u64;
        }
    }
    assert_eq!(tiered.tier_stats().vram_free, 0);
    assert_eq!(tiered.tier_stats().host_vmm_in_use, 14);

    // Rank 0 parks an 8-page checkpoint; Rank 1 hydrates it while VRAM is full.
    let peer8: Vec<u32> = (0..(8 * PAGE_TOKENS) as u32).map(|i| 130_000 + i).collect();
    let _ = park_checkpoint_with_vram_pattern(&mut t0, &table, &backend, &peer8, 6, None, 0x91);
    let mut prompt = peer8.clone();
    prompt.extend((0..128u32).map(|i| 140_000 + i));
    assert!(
        t1.try_hydrate_wide_peer_prefix_for_input_with_policy(
            &make_text_input(prompt, None),
            &[],
            WidePeerHydrationPolicy {
                min_free_pages_headroom: 4,
                ..WidePeerHydrationPolicy::default()
            },
        ),
        "8-page peer prefix must hydrate into VRAM by demoting idle VRAM to L2 Host-VMM"
    );
    assert_eq!(
        t1.prefix_hook.metrics().evictions,
        0,
        "Wide P2P hydration must demote to L2 Host-VMM instead of evicting/parking to L3 HostTier"
    );
    assert_eq!(
        tiered.tier_stats().host_vmm_in_use,
        22,
        "14 existing L2 pages + 8 demoted VRAM pages must reside in L2 Host-VMM"
    );
    for slot in [5i64, 6, 7] {
        assert!(
            t1.cached.iter().any(|e| e.slot == slot),
            "idle checkpoint on slot {slot} must remain resident in self.cached after L2 demotion"
        );
    }
    let hydrated = t1
        .cached
        .iter()
        .find(|e| e.key.span() == peer8.len())
        .expect("hydrated 8-page VRAM entry");
    assert!(
        hydrated.pages.iter().all(|&p| (0..16).contains(&p)),
        "hydrated Wide P2P pages must reside strictly in VRAM (< 16)"
    );

    // Contrasting case (`!allow_vmm_demote`): when `--snapshot-overflow` is off
    // and EVERY hot snapshot row (`slot_lo..=slot_hi`) is occupied, Wide P2P
    // hydration must still evict a hot-ring VRAM entry so a physical snapshot
    // row is vacated instead of declining `SnapshotRingFull`.
    t1.slot_lo = 6;
    t1.slot_hi = 8;
    assert!(t1.overflow.is_none());
    // Slots 6 (Host-VMM), 7 (8 VRAM pages), and 8 (hydrated 8 VRAM pages) fill `6..=8`.
    assert!(
        (6..=8i64).all(|s| t1.cached.iter().any(|e| e.slot == s)),
        "hot ring 6..=8 must be 100% occupied before testing !allow_vmm_demote fallback"
    );
    let peer8_b: Vec<u32> = (0..(8 * PAGE_TOKENS) as u32).map(|i| 150_000 + i).collect();
    let _ = park_checkpoint_with_vram_pattern(&mut t0, &table, &backend, &peer8_b, 7, None, 0x92);
    let mut prompt_b = peer8_b.clone();
    prompt_b.extend((0..128u32).map(|i| 160_000 + i));
    assert!(
        t1.try_hydrate_wide_peer_prefix_for_input_with_policy(
            &make_text_input(prompt_b, None),
            &[],
            WidePeerHydrationPolicy {
                min_free_pages_headroom: 4,
                ..WidePeerHydrationPolicy::default()
            },
        ),
        "full hot ring without --snapshot-overflow must still evict a hot VRAM row to vacate a slot"
    );
    assert!(
        t1.prefix_hook.metrics().evictions >= 1,
        "full hot ring without --snapshot-overflow must evict at least one hot-ring entry"
    );
    assert!(
        t1.cached.iter().any(|e| e.key.span() == peer8_b.len()),
        "second peer prefix must hydrate into the vacated hot-ring slot"
    );
}
