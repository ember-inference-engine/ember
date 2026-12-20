use super::tests::{make_cached, oracle_digests};
use super::*;

#[test]
fn clear_lanes_drops_per_lane_state_while_preserving_cached_indices() {
    let page_tokens = 16usize;
    let mut cached = VecDeque::new();
    cached.push_back(make_cached(
        10,
        1,
        (0..32u32).collect(),
        vec![1, 2],
        0,
        2,
        false,
    ));
    let mut cache = DualModeDigestCache::default();
    let blocks_before = cache.refresh_cached_versioned(&cached, (42, 5), page_tokens);
    let ids = Arc::new((0..32u32).map(|i| 500 + i).collect::<Vec<_>>());
    let _ = cache.lane_block_digests(99, &ids, &[], 2, page_tokens);
    assert!(cache.has_lanes());

    cache.clear_lanes();
    assert!(!cache.has_lanes());

    let rebuilds_before = cache.cached_rebuilds();
    let full_before = cache.full_index_rebuilds();
    let blocks_after = cache.refresh_cached_versioned(&cached, (42, 5), page_tokens);
    assert_eq!(blocks_before, blocks_after);
    assert_eq!(cache.cached_rebuilds(), rebuilds_before);
    assert_eq!(cache.full_index_rebuilds(), full_before);
}

#[test]
fn sync_vmm_tier_state_epoch_bump_preserves_untouched_chains_and_synced_ids() {
    let page_tokens = 16usize;
    let mut cached = VecDeque::new();
    for i in 0..8usize {
        let base_tok = (i as u32 + 1) * 1000;
        let tokens: Vec<u32> = (base_tok..base_tok + 48).collect();
        let pages = vec![(i * 4 + 1) as i32, (i * 4 + 2) as i32, (i * 4 + 3) as i32];
        cached.push_back(make_cached(
            10 + i as i64,
            1 + i as u64,
            tokens,
            pages,
            0,
            3,
            false,
        ));
    }

    let dm = DualModeWorldState::new(crate::dual_mode::DualModePolicy::for_narrow_lanes(2, 1));
    let mut cache = DualModeDigestCache::default();
    cache.sync_vmm_tier_state(Some(500), 1);
    cache.sync_parked_checkpoints_filtered_versioned(
        0,
        &cached,
        (1, 1),
        page_tokens,
        &dm,
        false,
        |_| false,
    );
    assert_eq!(cache.parked_sync_calls(), 8);
    assert_eq!(cache.cached_rebuilds(), 1);

    // Simulate one VMM migration mutating an interior page of slot 12 (index 2)
    // and retiring-then-aborting slot 15 (index 5) without changing vram_page_limit.
    cached[2].pages[1] = 42;
    cache.invalidate_synced_slots(&[12, 15]);
    cache.sync_vmm_tier_state(Some(500), 2);
    cache.sync_parked_checkpoints_filtered_versioned(
        0,
        &cached,
        (1, 1),
        page_tokens,
        &dm,
        false,
        |_| false,
    );
    // Only slots 12 and 15 re-register; the other 6 untouched entries hit synced_ids
    // in O(1) with zero BlockChain re-hashing!
    assert_eq!(cache.parked_sync_calls(), 10);
}

#[test]
fn in_place_vmm_page_swap_updates_sig_without_rehashing_and_settled_promotion_skips_force_prune() {
    let page_tokens = 16usize;
    let mut cached = VecDeque::new();
    for i in 0..16usize {
        let base_tok = (i as u32 + 1) * 1000;
        let tokens: Vec<u32> = (base_tok..base_tok + 32).collect();
        // Slots 10..21 reside in VRAM (< 100); slots 22..25 reside in Host-VMM (>= 100).
        let pages = if i < 12 {
            vec![(i * 2 + 1) as i32, (i * 2 + 2) as i32]
        } else {
            vec![(100 + i * 2) as i32, (101 + i * 2) as i32]
        };
        cached.push_back(make_cached(
            10 + i as i64,
            1 + i as u64,
            tokens,
            pages,
            0,
            2,
            false,
        ));
    }

    let dm = DualModeWorldState::new(crate::dual_mode::DualModePolicy::for_narrow_lanes(2, 1));
    let mut cache = DualModeDigestCache::default();
    cache.sync_vmm_tier_state(Some(100), 1);
    cache.sync_parked_checkpoints_filtered_versioned(
        0,
        &cached,
        (1, 1),
        page_tokens,
        &dm,
        false,
        |_| false,
    );
    assert_eq!(cache.parked_sync_calls(), 12);
    assert!(!cache.force_prune_parked);

    // 1. In-place VMM page-ID swap on entry 0 (promoting/demoting page 0 + page 1)
    //    updates `prev.sig` in place via Fast path 0 (preserving `BlockChain` buffer pointer
    //    with zero re-hashing and zero `FastMap`/`VecDeque` allocation).
    let chain_ptr_before = cache.cached_entries[0].chain.hashes().as_ptr();
    cached[0].pages = vec![50, 51];
    cached[0].page_base = 50;
    let mut sorted_slots: Vec<i64> = (10..20).collect(); // > 8 sorted slots exercises binary_search path
    cache.invalidate_synced_slots(&sorted_slots);
    assert!(cache.force_prune_parked);
    cache.sync_vmm_tier_state(Some(100), 2);
    cache.sync_parked_checkpoints_filtered_versioned(
        0,
        &cached,
        (1, 2),
        page_tokens,
        &dm,
        false,
        |_| false,
    );
    assert_eq!(
        cache.cached_entries[0].chain.hashes().as_ptr(),
        chain_ptr_before,
        "in-place VMM page-ID update must preserve BlockChain allocation with zero re-hashing"
    );
    assert_eq!(cache.cached_entries[0].sig.first_page, 50);
    assert_eq!(cache.cached_entries[0].sig.last_page, 51);
    assert_eq!(cache.cached_entries[0].sig.page_base, 50);
    assert!(!cache.force_prune_parked);

    // 2. Invalidating non-synced (Host-VMM) slots via unsorted >8 slice does NOT set
    //    `force_prune_parked`, and a settled-promotion epoch bump also keeps
    //    `force_prune_parked == false` while publishing the newly settled VRAM slot!
    sorted_slots.reverse();
    let unsynced_slots: Vec<i64> = vec![25, 24, 23, 22, 99, 98, 97, 96, 95];
    cache.invalidate_synced_slots(&unsynced_slots);
    assert!(
        !cache.force_prune_parked,
        "invalidating slots absent from synced_ids must not force a global parked prune"
    );
    cached[12].pages = vec![60, 61];
    cached[12].page_base = 60;
    cache.sync_vmm_tier_state(Some(100), 3);
    assert!(
        !cache.force_prune_parked,
        "epoch-only sync_vmm_tier_state must not force a global parked prune"
    );
    let calls_before = cache.parked_sync_calls();
    cache.sync_parked_checkpoints_filtered_versioned(
        0,
        &cached,
        (1, 3),
        page_tokens,
        &dm,
        false,
        |_| false,
    );
    assert_eq!(
        cache.parked_sync_calls(),
        calls_before + 1,
        "newly settled promoted VRAM slot must publish incrementally"
    );
}

#[test]
fn consecutive_wide_appends_materialize_as_one_ordered_delta() {
    for limit in [None, Some(100)] {
        let mut cache = DualModeDigestCache::default();
        cache.sync_vmm_tier_state(limit, 1);
        let mut cached = VecDeque::from([make_cached(1, 1, vec![1; 16], vec![1], 0, 1, false)]);
        let original = cache.refresh_cached(&cached, 16);

        // The first duplicate owns the page only when Host-VMM is disabled.
        for (slot, token, page) in [(2, 2, 101), (3, 2, 3), (4, 4, 4)] {
            cached.push_back(make_cached(
                slot,
                slot as u64,
                vec![token; 16],
                vec![page],
                0,
                1,
                false,
            ));
            cache.refresh_entries(&cached, 16);
        }
        let blocks = cache.refresh_cached(&cached, 16);
        assert_eq!(original.len(), 1);
        assert_eq!(blocks.len(), 3);
        let duplicate = oracle_digests(&[2; 16], 16)[0];
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(duplicate),
            Some(if limit.is_some() { (3, 3) } else { (101, 2) })
        );
        assert_eq!(cache.full_index_rebuilds(), 1);
        assert_eq!(cache.incremental_index_updates(), 1);

        // A simultaneous page edit invalidates the pending append.
        cached.push_back(make_cached(5, 5, vec![5; 16], vec![5], 0, 1, false));
        cache.refresh_entries(&cached, 16);
        cached[0].pages[0] = 9;
        cached.push_back(make_cached(6, 6, vec![6; 16], vec![6], 0, 1, false));
        let updated = cache.refresh_cached(&cached, 16);
        assert_eq!(updated.len(), 5);
        assert_eq!(
            cache.lookup_cached_block_page(oracle_digests(&[1; 16], 16)[0]),
            Some(9)
        );

        cached.push_back(make_cached(7, 7, vec![7; 16], vec![7], 0, 1, false));
        cache.refresh_entries(&cached, 16);
        cached.pop_front();
        let rotated = cache.refresh_cached(&cached, 16);
        assert!(!rotated.contains(&oracle_digests(&[1; 16], 16)[0]));
        assert!(rotated.contains(&oracle_digests(&[7; 16], 16)[0]));
    }
}

#[test]
fn complete_prompt_seed_stops_before_remaining_lanes_even_with_partial_tail() {
    let ids: Vec<u32> = (0..16 * 11 + 5).collect();
    let domain = [7; 32];
    let wrong_width = BlockChain::new(8, domain, &ids);
    let wrong_domain = BlockChain::new(16, [8; 32], &ids);
    let short = BlockChain::new(16, domain, &ids[..128]);
    let full = BlockChain::new(16, domain, &ids);
    for len in [176, 181] {
        let mut visited = 0;
        let seeds = [&wrong_width, &wrong_domain, &short, &full, &short]
            .into_iter()
            .map(|chain| {
                visited += 1;
                (ids.as_slice(), chain)
            });
        let result = extend_best_seed(16, domain, &ids[..len], seeds).unwrap();
        assert_eq!(visited, 4);
        assert_eq!(result.tokens(), len);
        assert_eq!(result.hashes(), full.hashes());
        assert_eq!(result.hashed_blocks(), 0);
    }
}

#[test]
fn image_kv_never_owns_a_token_only_digest() {
    let ids = vec![17; 32];
    let digests = oracle_digests(&ids, 16);
    let mut image = make_cached(1, 1, ids.clone(), vec![11, 12], 0, 2, false);
    image
        .key
        .prefix
        .images
        .push(crate::prefix_cache::ImageSpan {
            start: 0,
            len: 4,
            image: crate::prefix_cache::ImageIdentity {
                patches: 4,
                digest: [0x66; 16],
            },
        });
    let mut cached = VecDeque::from([image]);
    let mut dc = DualModeDigestCache::default();
    let _ = dc.refresh_entries(&cached, 16);
    assert_eq!(
        dc.lookup_cached_block_page_slot_pos_with(&cached, digests[0]),
        None
    );
    assert!(dc.refresh_cached(&cached, 16).is_empty());

    // Appending a text duplicate must resolve its own pages, not the
    // image row at deque index zero, both before and after materialization.
    cached.push_back(make_cached(2, 2, ids.clone(), vec![21, 22], 0, 2, false));
    let _ = dc.refresh_entries(&cached, 16);
    assert_eq!(
        dc.lookup_cached_block_page_slot_pos_with(&cached, digests[1]),
        Some((22, 2, Some(1)))
    );
    let _ = dc.refresh_cached(&cached, 16);
    assert_eq!(
        dc.lookup_cached_block_page_and_slot(digests[0]),
        Some((21, 2))
    );

    cached.push_back(make_cached(3, 3, ids, vec![31, 32], 0, 2, false));
    let _ = dc.refresh_cached(&cached, 16);
    cached.remove(1);
    let _ = dc.refresh_cached(&cached, 16);
    assert_eq!(
        dc.lookup_cached_block_page_and_slot(digests[1]),
        Some((32, 3))
    );
    cached.pop_back();
    assert!(dc.refresh_cached(&cached, 16).is_empty());
    assert_eq!(dc.lookup_cached_block_page(digests[0]), None);
}

#[test]
fn digest_cache_block_digest_hasher_avoids_rotated_half_collision() {
    use std::hash::Hasher as _;
    // Every digest in this algebraic family satisfied `lo == hi.rotate_left(31)`,
    // which the old XOR-combining fast path mapped to the single hash value 0.
    let mut distinct_hashes = std::collections::BTreeSet::new();
    for lo in [
        1u64,
        2,
        3,
        0x0102_0304_0506_0708,
        0xdead_beef_cafe_babe,
        u64::MAX,
    ] {
        let hi = lo.rotate_right(31);
        let mut digest = [0u8; 16];
        digest[..8].copy_from_slice(&lo.to_le_bytes());
        digest[8..].copy_from_slice(&hi.to_le_bytes());
        let mut hasher = BlockDigestHasher::default();
        hasher.write(&digest);
        distinct_hashes.insert(hasher.finish());
    }
    assert_eq!(
        distinct_hashes.len(),
        6,
        "rotated-half digests must not collapse into one hash bucket"
    );
}

#[test]
fn vram_filtered_incremental_rotations_match_oracle_without_full_rebuild() {
    let page_tokens = 16usize;
    let shared: Vec<u32> = (0..32u32).map(|i| 20_000 + i).collect();
    let tokens_for = |tag: u32| -> Vec<u32> {
        let mut toks = shared.clone();
        toks.extend((0..16u32).map(|k| tag * 1_000 + k));
        toks
    };
    let make = |slot: i64, seq: u64, tag: u32, pages: Vec<i32>| {
        make_cached(slot, seq, tokens_for(tag), pages, 0, 3, false)
    };
    let d0 = oracle_digests(&tokens_for(1), page_tokens);
    let d_tag4 = oracle_digests(&tokens_for(4), page_tokens);
    let d_tag5 = oracle_digests(&tokens_for(5), page_tokens);

    let mut cached = VecDeque::new();
    cached.push_back(make(10, 1, 1, vec![150, 11, 12]));
    cached.push_back(make(11, 2, 2, vec![42, 43, 44]));
    cached.push_back(make(12, 3, 3, vec![51, 52, 53]));

    let mut cache = DualModeDigestCache::default();
    cache.sync_vmm_tier_state(Some(100), 1);
    let blocks = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(cache.full_index_rebuilds(), 1);
    assert!(blocks.contains(&d0[0]) && blocks.contains(&d0[1]));
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[0]),
        Some((42, 11))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[1]),
        Some((11, 10))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[2]),
        Some((12, 10))
    );

    // Rotation 1: evict the entry whose block 0 is Host-VMM while blocks 1/2
    // are VRAM, and append a Host-VMM-only entry.
    cached.pop_front();
    cached.push_back(make(13, 4, 4, vec![160, 161, 162]));
    let blocks = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(
        cache.full_index_rebuilds(),
        1,
        "Host-VMM rotation must stay incremental"
    );
    assert_eq!(cache.incremental_index_updates(), 1);
    assert!(blocks.contains(&d0[0]) && blocks.contains(&d0[1]));
    assert!(!blocks.contains(&d0[2]));
    assert!(
        !blocks.contains(&d_tag4[2]),
        "Host-VMM-only block must not be advertised"
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[0]),
        Some((42, 11))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[1]),
        Some((43, 11))
    );
    assert_eq!(cache.lookup_cached_block_page_and_slot(d0[2]), None);

    // Rotation 2: evict entry slot 11 (which now owns shared blocks 0/1) and
    // append a VRAM entry; shared mappings hand over to slot 12, not vanish.
    cached.pop_front();
    cached.push_back(make(14, 5, 5, vec![61, 62, 63]));
    let blocks = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(
        cache.full_index_rebuilds(),
        1,
        "second Host-VMM rotation must stay incremental"
    );
    assert_eq!(cache.incremental_index_updates(), 2);
    assert!(blocks.contains(&d0[0]) && blocks.contains(&d0[1]));
    assert!(!blocks.contains(&d0[2]));
    assert!(!blocks.contains(&d_tag4[2]));
    assert!(blocks.contains(&d_tag5[2]));
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[0]),
        Some((51, 12))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d0[1]),
        Some((52, 12))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d_tag5[2]),
        Some((63, 14))
    );
}
