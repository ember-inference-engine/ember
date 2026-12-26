use super::*;
use crate::dual_mode::DualModePolicy;
use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};

fn make_identity(tokens: Vec<u32>) -> PackageIdentity {
    PackageIdentity::new(PrefixIdentity {
        tokens: tokens.into(),
        render: RenderIdentity {
            style: 0,
            thinking: false,
        },
        images: Vec::new(),
        page_tokens: 16,
    })
}

pub(super) fn make_cached(
    slot: i64,
    seq: u64,
    tokens: Vec<u32>,
    pages: Vec<i32>,
    page_base: i64,
    stored_pages: usize,
    poisoned: bool,
) -> CachedPrefix {
    CachedPrefix {
        key: make_identity(tokens),
        slot,
        page_base,
        pages,
        lease: None,
        stored_pages,
        page_count: stored_pages,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned,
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

pub(super) fn oracle_digests(tokens: &[u32], page_tokens: usize) -> Vec<BlockDigest> {
    if page_tokens == 0 || tokens.len() < page_tokens {
        return Vec::new();
    }
    BlockChain::new(page_tokens, [0u8; 32], tokens)
        .hashes()
        .to_vec()
}

#[test]
fn cached_refresh_lookup_and_parked_sync_match_oracle_with_zero_steady_work() {
    let page_tokens = 16usize;
    let t1: Vec<u32> = (0..32u32).map(|i| 100 + i).collect(); // 2 whole blocks (exact page multiple)
    let t2: Vec<u32> = (0..32u32).map(|i| 100 + i).collect(); // duplicate prefix, later pages
    let t3: Vec<u32> = (0..48u32).map(|i| 500 + i).collect(); // 3 whole blocks, legacy page_base
    let t_exact_continue: Vec<u32> = (0..40u32).map(|i| 700 + i).collect(); // non-page-aligned (--exact-continue)

    let mut cached = VecDeque::new();
    cached.push_back(make_cached(10, 1, t1.clone(), vec![7, 8], 0, 2, false));
    cached.push_back(make_cached(11, 2, t2.clone(), vec![70, 80], 0, 2, false));
    cached.push_back(make_cached(12, 3, t3.clone(), vec![], 200, 3, false));
    cached.push_back(make_cached(
        13,
        4,
        (0..32u32).map(|i| 900 + i).collect(),
        vec![99, 100],
        0,
        2,
        true, // poisoned: must be ignored
    ));
    cached.push_back(make_cached(
        15,
        5,
        t_exact_continue.clone(),
        vec![301, 302, 303],
        0,
        3,
        false,
    ));

    let mut cache = DualModeDigestCache::default();
    let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 24));

    let blocks1 = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(cache.cached_rebuilds(), 1);

    let mut expected_set = BTreeSet::new();
    let d1 = oracle_digests(&t1, page_tokens);
    let d3 = oracle_digests(&t3, page_tokens);
    let d_ec = oracle_digests(&t_exact_continue, page_tokens);
    for d in d1.iter().chain(d3.iter()).chain(d_ec.iter()) {
        expected_set.insert(*d);
    }
    assert_eq!(*blocks1, expected_set);

    // First-entry-wins page + cache-slot resolution (t1 beats t2; t3 uses legacy page_base + pos).
    assert_eq!(cache.lookup_cached_block_page(d1[0]), Some(7));
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d1[0]),
        Some((7, 10))
    );
    assert_eq!(cache.lookup_cached_block_page(d1[1]), Some(8));
    assert_eq!(cache.lookup_cached_block_page(d3[0]), Some(200));
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(d3[2]),
        Some((202, 12))
    );
    assert_eq!(cache.lookup_cached_block_page([0xee; 16]), None);

    // Steady round: 0 rebuilds, identical Arc pointer!
    let blocks2 = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(cache.cached_rebuilds(), 1);
    assert!(Arc::ptr_eq(&blocks1, &blocks2));

    // Sync parked checkpoints: registers all 4 non-poisoned entries (the 3
    // whole-block entries plus non-page-aligned `--exact-continue` entry 5),
    // then 0 mutex registrations on steady rounds.
    cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
    assert_eq!(cache.parked_sync_calls(), 4);
    let count_after_first = dm.parked_checkpoint_count();
    assert_eq!(count_after_first, 3); // t1 and t2 deduplicate; t3 + t_exact_continue remain
    for _ in 0..10 {
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
    }
    assert_eq!(cache.parked_sync_calls(), 4);

    // Lookup hydration succeeds cleanly alongside non-page-aligned `--exact-continue` entries!
    let mut prompt_blocks = d3.clone();
    prompt_blocks.push([0x55; 16]);
    let empty_cached = vec![BTreeSet::new(); 4];
    let hyd = dm
        .lookup_parked_hydration(
            &prompt_blocks,
            48 + 8,
            None,
            4,
            &empty_cached,
            &[128; 4],
            crate::dual_mode::TransferGeometry {
                page_tokens,
                ..Default::default()
            },
            false,
        )
        .expect("lookup_parked_hydration must not fail with InconsistentLanePages")
        .expect("whole-block t3 checkpoint must hydrate");
    assert_eq!(hyd.0.hit_tokens, 48);
    assert_eq!(hyd.1, Some(12));

    // Exact-continue non-page-aligned entry 5 (`40` tokens) hydrates when
    // `prompt_token_ids` matches its 8-token tail!
    let mut prompt_ec = t_exact_continue.clone();
    prompt_ec.extend(800..806u32);
    let hyd_ec = dm
        .lookup_parked_hydration(
            &d_ec,
            prompt_ec.len(),
            Some(&prompt_ec),
            4,
            &empty_cached,
            &[128; 4],
            crate::dual_mode::TransferGeometry {
                page_tokens,
                ..Default::default()
            },
            false,
        )
        .expect("exact-continue lookup must succeed")
        .expect("exact-continue entry 5 must hydrate");
    assert_eq!(hyd_ec.0.hit_blocks, 2);
    assert_eq!(hyd_ec.0.hit_tokens, 40);
    assert_eq!(hyd_ec.1, Some(15));

    // In-place extension of entry 1 (seq=1) by 1 whole block (48 tokens): hashes ONLY 1 new block!
    let mut t1_ext = t1.clone();
    t1_ext.extend(132..148u32); // 48 tokens -> 3 whole blocks
    cached[0].key = make_identity(t1_ext.clone());
    cached[0].pages.push(9);
    cached[0].stored_pages = 3;
    cached[0].slot = 14;

    let blocks3 = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(cache.cached_rebuilds(), 2);
    let d1_ext = oracle_digests(&t1_ext, page_tokens);
    assert_eq!(d1_ext.len(), 3);
    assert!(blocks3.contains(&d1_ext[2]));
    assert_eq!(cache.lookup_cached_block_page(d1_ext[2]), Some(9));
    // Only the 1 extended entry re-registers on next parked sync!
    cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
    assert_eq!(cache.parked_sync_calls(), 5);

    // Poisoning entry 1 removes its unique block, hands d1[0..2] to entry 2 (pages 70, 80),
    // and prunes the stale extended checkpoint from `dm.parked_checkpoints`.
    cached[0].poisoned = true;
    let blocks4 = cache.refresh_cached(&cached, page_tokens);
    assert!(!blocks4.contains(&d1_ext[2]));
    assert_eq!(cache.lookup_cached_block_page(d1[0]), Some(70));
    assert_eq!(cache.lookup_cached_block_page(d1[1]), Some(80));
    cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
    assert_eq!(dm.parked_checkpoint_count(), 3); // t2 + t3 + t_exact_continue remain
                                                 // Evicting t3 removes it immediately from `dm.parked_checkpoints`.
    cached.remove(2);
    cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
    assert_eq!(dm.parked_checkpoint_count(), 2);

    // `refresh_cached_with_peer` merges follower `DualModePeerBlockCache` digests
    // and reuses the merged Arc pointer in O(1) while both epochs are unchanged.
    let mut peer_cache = DualModePeerBlockCache::default();
    let peer_digest = [0x42; 16];
    peer_cache.insert(peer_digest, 501, None);
    let merged1 = cache.refresh_cached_with_peer(&cached, &peer_cache, page_tokens);
    assert!(merged1.contains(&peer_digest));
    assert!(merged1.contains(&d1[0]));
    let merged2 = cache.refresh_cached_with_peer(&cached, &peer_cache, page_tokens);
    assert!(Arc::ptr_eq(&merged1, &merged2));
}

#[test]
fn lane_block_digests_and_newly_completed_blocks_match_oracle_with_zero_steady_hashing() {
    let page_tokens = 16usize;
    let lane_id = 0x0001_0000_0000_002a_u64;
    let ids = Arc::new((0..37u32).map(|i| 1000 + i).collect::<Vec<_>>()); // 2 whole + 5 tail
    let mut out = Vec::new();
    let mut cache = DualModeDigestCache::default();

    // First call during prefill (consumed < prompt_len -> only 1 block hashed).
    let d_prefill = cache.lane_block_digests(lane_id, &ids, &out, 1, page_tokens);
    assert_eq!(d_prefill.as_ref(), &oracle_digests(&ids, page_tokens)[..1]);
    assert_eq!(cache.lane_hashed_blocks(lane_id), 1);

    // Full prompt consumed (2 blocks) + steady decode before crossing 48 tokens (block 3).
    let d_two = cache.lane_block_digests(lane_id, &ids, &out, 2, page_tokens);
    assert_eq!(cache.lane_hashed_blocks(lane_id), 2);
    for tok in 0..10u32 {
        out.push(2000 + tok); // total 38..=47 tokens (still 2 whole blocks)
        let again = cache.lane_block_digests(lane_id, &ids, &out, 2, page_tokens);
        assert!(Arc::ptr_eq(&d_two, &again));
        assert_eq!(cache.lane_hashed_blocks(lane_id), 2);
    }

    // Cross block 3 (token #48) via `newly_completed_lane_blocks`, then report round!
    out.push(2010); // total 48 tokens -> 3 whole blocks
    let newly = cache.newly_completed_lane_blocks(lane_id, &ids, &out, 2, 3, page_tokens);
    assert_eq!(cache.lane_hashed_blocks(lane_id), 3);
    let mut all = (*ids).clone();
    all.extend_from_slice(&out);
    let expected = oracle_digests(&all, page_tokens);
    assert_eq!(newly, vec![expected[2]]);

    let d_three = cache.lane_block_digests(lane_id, &ids, &out, 3, page_tokens);
    assert_eq!(d_three.as_ref(), expected.as_slice());
    assert_eq!(cache.lane_hashed_blocks(lane_id), 3); // 0 extra hashes!

    // Deterministic fallback padding when consumed whole_blocks exceeds ids+out blocks.
    let d_padded = cache.lane_block_digests(lane_id, &ids, &out, 5, page_tokens);
    assert_eq!(d_padded.len(), 5);
    assert_eq!(&d_padded[..3], expected.as_slice());
    for idx in 3..5u64 {
        let mut fb = [0u8; 16];
        fb[..8].copy_from_slice(&lane_id.to_le_bytes());
        fb[8..].copy_from_slice(&idx.to_le_bytes());
        assert_eq!(d_padded[idx as usize], fb);
    }

    // Retaining active lanes prunes retired lane state.
    cache.retain_lanes(&BTreeSet::new());
    assert_eq!(cache.lane_hashed_blocks(lane_id), 0);
}

fn oracle_cached_index(
    cached: &VecDeque<CachedPrefix>,
    page_tokens: usize,
) -> (
    BTreeSet<BlockDigest>,
    HashMap<BlockDigest, Option<(u32, i64)>>,
) {
    let mut blocks = BTreeSet::new();
    let mut pages = HashMap::new();
    for entry in cached {
        if entry.poisoned || entry.row_reuse_inflight || !entry.key.prefix.images.is_empty() {
            continue;
        }
        let hashes = oracle_digests(&entry.key.prefix.tokens, page_tokens);
        for (pos, &digest) in hashes.iter().enumerate() {
            blocks.insert(digest);
            if let Some(val) = resolve_entry_page(entry, pos) {
                pages.entry(digest).or_insert(val);
            }
        }
    }
    (blocks, pages)
}

#[test]
fn sync_parked_checkpoints_skips_full_index_rebuild_in_wide_mode() {
    let page_tokens = 16usize;
    let shared_prefix: Vec<u32> = (0..160u32).collect(); // 10 shared blocks
    let mut cached = VecDeque::new();
    for i in 0..32u64 {
        let mut toks = shared_prefix.clone();
        toks.extend((0..96u32).map(|k| 10_000 + (i as u32) * 200 + k)); // +6 unique blocks
        let pages: Vec<i32> = (0..16i32).map(|p| (i as i32) * 32 + p).collect();
        cached.push_back(make_cached(i as i64, i + 1, toks, pages, 0, 16, false));
    }
    let mut cache = DualModeDigestCache::default();
    let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 24));

    // Simulate 40 Wide-mode request completions rotating the prefix cache:
    // `sync_parked_checkpoints` must publish checkpoints without ever
    // constructing `cached_blocks` or `digest_to_page`.
    for step in 0..40u64 {
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
        cached.pop_front();
        let seq = 100 + step;
        let mut toks = shared_prefix.clone();
        toks.extend((0..96u32).map(|k| 50_000 + (step as u32) * 200 + k));
        let pages: Vec<i32> = (0..16i32)
            .map(|p| 10_000 + (step as i32) * 32 + p)
            .collect();
        cached.push_back(make_cached(seq as i64, seq, toks, pages, 0, 16, false));
    }
    cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);

    assert_eq!(cache.full_index_rebuilds(), 0);
    assert_eq!(cache.incremental_index_updates(), 0);
    assert!(cache.parked_sync_calls() >= 72);
    assert!(cache.empty_blocks().is_empty());

    // When a transition boundary finally requests `refresh_cached`, it builds
    // the exact oracle index on demand.
    let blocks = cache.refresh_cached(&cached, page_tokens);
    let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*blocks, exp_blocks);
    assert_eq!(cache.full_index_rebuilds(), 1);
    for (&d, &exp) in &exp_pages {
        assert_eq!(cache.lookup_cached_block_page_and_slot(d), exp);
    }
}

#[test]
fn incremental_refresh_cached_matches_oracle_across_rotations_shared_prefixes_and_edge_cases() {
    let page_tokens = 16usize;
    let shared_prefix: Vec<u32> = (0..96u32).collect(); // 6 shared blocks
    let mut cached = VecDeque::new();
    for i in 0..16u64 {
        let mut toks = shared_prefix.clone();
        toks.extend((0..64u32).map(|k| 1_000 + (i as u32) * 100 + k)); // +4 unique blocks
        let pages: Vec<i32> = (0..10i32).map(|p| (i as i32) * 20 + p).collect();
        cached.push_back(make_cached(i as i64, i + 1, toks, pages, 0, 10, false));
    }
    // Add an entry with a negative page id at pos 0 (must win as `Some(None)` when first)
    // and an entry with `stored_pages < blocks` (`resolved == None` on trailing blocks).
    let neg_toks: Vec<u32> = (0..32u32).map(|k| 90_000 + k).collect();
    cached.push_back(make_cached(
        50,
        50,
        neg_toks.clone(),
        vec![-1, 501],
        0,
        2,
        false,
    ));
    cached.push_back(make_cached(51, 51, neg_toks, vec![600, 601], 0, 2, false));
    let partial_toks: Vec<u32> = (0..48u32).map(|k| 95_000 + k).collect();
    cached.push_back(make_cached(
        52,
        52,
        partial_toks.clone(),
        vec![],
        700,
        1,
        false,
    ));
    cached.push_back(make_cached(53, 53, partial_toks, vec![], 800, 3, false));

    let mut cache = DualModeDigestCache::default();
    let assert_parity =
        |cache: &mut DualModeDigestCache, cached: &VecDeque<CachedPrefix>, pt: usize| {
            let got_blocks = cache.refresh_cached(cached, pt);
            let (exp_blocks, exp_pages) = oracle_cached_index(cached, pt);
            assert_eq!(*got_blocks, exp_blocks);
            for &d in &exp_blocks {
                let exp = exp_pages.get(&d).copied().flatten();
                assert_eq!(
                    cache.lookup_cached_block_page_and_slot(d),
                    exp,
                    "digest {d:?}"
                );
            }
            assert_eq!(cache.lookup_cached_block_page([0xdd; 16]), None);
        };

    // Initial build = 1 full index build.
    assert_parity(&mut cache, &cached, page_tokens);
    assert_eq!(cache.full_index_rebuilds(), 1);
    assert_eq!(cache.incremental_index_updates(), 0);

    // 1. Steady front-evict + tail-push rotations (shared prefix hands over cleanly
    //    to the new front entry, unique blocks drop/insert in O(changed_blocks)).
    for step in 0..10u64 {
        cached.pop_front();
        let seq = 200 + step;
        let mut toks = shared_prefix.clone();
        toks.extend((0..64u32).map(|k| 30_000 + (step as u32) * 100 + k));
        let pages: Vec<i32> = (0..10i32)
            .map(|p| 20_000 + (step as i32) * 20 + p)
            .collect();
        cached.push_back(make_cached(seq as i64, seq, toks, pages, 0, 10, false));
        assert_parity(&mut cache, &cached, page_tokens);
    }
    assert_eq!(
        cache.full_index_rebuilds(),
        1,
        "single-step cache rotations must update incrementally without full BTreeSet rebuild"
    );
    assert_eq!(cache.incremental_index_updates(), 10);

    // 2. Poisoning the negative-page winner hands pos 0 to entry seq=51 (page 600).
    let neg_idx = cached.iter().position(|e| e.seq == 50).unwrap();
    cached[neg_idx].poisoned = true;
    assert_parity(&mut cache, &cached, page_tokens);
    assert_eq!(cache.full_index_rebuilds(), 1);

    // 3. In-place extension of an interior entry (non-tail edit).
    let mid_idx = 2usize;
    let mut ext_toks = cached[mid_idx].key.prefix.tokens.to_vec();
    ext_toks.extend(77_000..77_032u32);
    cached[mid_idx].key = make_identity(ext_toks);
    cached[mid_idx].pages.extend([9_001, 9_002]);
    cached[mid_idx].stored_pages += 2;
    assert_parity(&mut cache, &cached, page_tokens);
    assert_eq!(cache.full_index_rebuilds(), 1);

    // 4a. Promoting an entry to front (`promote_hit_to_front`, `k -> 0`)
    //     updates `digest_to_page` in O(entry_blocks) without rebuilding
    //     `cached_blocks` or `digest_counts`, preserving exact first-entry-wins order.
    cached.swap(0, 1);
    assert_parity(&mut cache, &cached, page_tokens);
    assert_eq!(cache.full_index_rebuilds(), 1);

    // 4b. Arbitrary non-front reordering falls back cleanly to a full rebuild
    //     and preserves exact first-entry-wins order.
    cached.swap(1, 2);
    assert_parity(&mut cache, &cached, page_tokens);
    assert_eq!(cache.full_index_rebuilds(), 2);

    // 5. Changing `page_tokens` triggers a clean full rebuild.
    assert_parity(&mut cache, &cached, 8);
    assert_eq!(cache.full_index_rebuilds(), 3);
}

#[test]
fn parked_sync_retains_2048_c512_checkpoints_and_prunes_evicted_by_id() {
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::{DualModePolicy, TransferGeometry};

    let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 32));
    let page_tokens = 4usize;
    let mut caches: Vec<DualModeDigestCache> =
        (0..4).map(|_| DualModeDigestCache::default()).collect();
    let mut deques: Vec<VecDeque<CachedPrefix>> = (0..4).map(|_| VecDeque::new()).collect();

    // Populate 4 ranks × 512 = 2,048 resident checkpoints (C512 DP4-EP4).
    for rank in 0..4usize {
        for i in 0..512usize {
            let base = (rank as u32) * 100_000 + (i as u32) * 16 + 1;
            let toks: Vec<u32> = (base..base + 12).collect();
            let pages = vec![(i * 3) as i32, (i * 3 + 1) as i32, (i * 3 + 2) as i32];
            deques[rank].push_back(make_cached(
                (129 + i) as i64,
                (i + 1) as u64,
                toks,
                pages,
                0,
                3,
                false,
            ));
        }
        caches[rank].sync_parked_checkpoints(rank, &deques[rank], page_tokens, &dm);
        assert_eq!(caches[rank].parked_sync_calls(), 512);
    }

    // Rank 0's earliest checkpoint must still be present (not FIFO-evicted at 1024).
    let first_r0_toks: Vec<u32> = (1..13u32).collect();
    let first_r0_digests = oracle_digests(&first_r0_toks, page_tokens);
    let peer_blocks: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    let free_pages = vec![1024usize; 4];
    let geometry = TransferGeometry {
        page_tokens,
        ..TransferGeometry::default()
    };
    let hit = dm
        .lookup_parked_hydration(
            &first_r0_digests,
            first_r0_toks.len(),
            Some(&first_r0_toks),
            4,
            &peer_blocks,
            &free_pages,
            geometry,
            true,
        )
        .expect("lookup");
    assert!(
        hit.is_some(),
        "earliest rank-0 checkpoint must survive 4 × 512 parked registrations"
    );

    // Appending one new checkpoint on rank 0 registers only that 1 entry.
    let extra_toks: Vec<u32> = (900_000..900_012u32).collect();
    deques[0].push_back(make_cached(
        641,
        999,
        extra_toks,
        vec![9000, 9001, 9002],
        0,
        3,
        false,
    ));
    caches[0].sync_parked_checkpoints(0, &deques[0], page_tokens, &dm);
    assert_eq!(caches[0].parked_sync_calls(), 513);

    // Evicting rank 0's first entry prunes it cleanly by compact checkpoint_id.
    deques[0].pop_front();
    caches[0].sync_parked_checkpoints(0, &deques[0], page_tokens, &dm);
    let after_evict = dm
        .lookup_parked_hydration(
            &first_r0_digests,
            first_r0_toks.len(),
            Some(&first_r0_toks),
            4,
            &peer_blocks,
            &free_pages,
            geometry,
            true,
        )
        .expect("lookup after evict");
    assert!(
        after_evict.is_none(),
        "evicted rank-0 checkpoint must be pruned from parked table"
    );
}

#[test]
fn refresh_cached_with_peer_applies_incremental_deltas_and_handles_overlap_and_overflow() {
    use ember_core::{KvHygiene, PagePool};

    let page_tokens = 16usize;
    let t_shared: Vec<u32> = (0..32u32).map(|i| 10 + i).collect();
    let t_extra: Vec<u32> = (0..32u32).map(|i| 200 + i).collect();
    let shared_hashes = oracle_digests(&t_shared, page_tokens);
    let extra_hashes = oracle_digests(&t_extra, page_tokens);

    let mut cached = VecDeque::new();
    cached.push_back(make_cached(0, 1, t_shared.clone(), vec![1, 2], 0, 2, false));

    let pool = PagePool::with_hygiene(64, KvHygiene::Strict);
    let mut peer = DualModePeerBlockCache::default();
    let d_peer_only = [0xAA; 16];
    let l1 = pool.lease(1).unwrap();
    peer.insert(shared_hashes[0], l1.pages()[0] as u32, Some(l1));
    let l2 = pool.lease(1).unwrap();
    peer.insert(d_peer_only, l2.pages()[0] as u32, Some(l2));

    let mut dc = DualModeDigestCache::default();
    let oracle_union = |c: &VecDeque<CachedPrefix>, p: &DualModePeerBlockCache| {
        let mut s = BTreeSet::new();
        for e in c {
            if !e.poisoned && !e.row_reuse_inflight && e.key.prefix.images.is_empty() {
                s.extend(oracle_digests(&e.key.prefix.tokens, page_tokens));
            }
        }
        s.extend(p.digests());
        s
    };

    // Initial combined merge performs 1 full build.
    let m0 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    assert_eq!(*m0, oracle_union(&cached, &peer));
    assert_eq!(dc.full_combined_rebuilds(), 1);
    assert_eq!(dc.incremental_combined_updates(), 0);
    drop(m0);

    // Follower mirror retirement adds 1 new block -> incremental update, 0 full rebuilds.
    let d_new = [0xBB; 16];
    let l3 = pool.lease(1).unwrap();
    peer.insert(d_new, l3.pages()[0] as u32, Some(l3));
    let m1 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    assert_eq!(*m1, oracle_union(&cached, &peer));
    assert_eq!(dc.full_combined_rebuilds(), 1);
    assert_eq!(dc.incremental_combined_updates(), 1);
    drop(m1);

    // Owner adds a new cached prefix -> incremental update.
    cached.push_back(make_cached(1, 2, t_extra.clone(), vec![3, 4], 0, 2, false));
    let m2 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    assert_eq!(*m2, oracle_union(&cached, &peer));
    assert!(m2.contains(&extra_hashes[0]));
    assert_eq!(dc.full_combined_rebuilds(), 1);
    assert_eq!(dc.incremental_combined_updates(), 2);
    drop(m2);

    // Remove `t_shared` from `cached`: `shared_hashes[0]` MUST stay (still in `peer`),
    // while `shared_hashes[1]` MUST disappear.
    cached.pop_front();
    let m3 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    assert_eq!(*m3, oracle_union(&cached, &peer));
    assert!(m3.contains(&shared_hashes[0]));
    assert!(!m3.contains(&shared_hashes[1]));
    assert_eq!(dc.full_combined_rebuilds(), 1);
    assert_eq!(dc.incremental_combined_updates(), 3);
    drop(m3);

    // Evict `shared_hashes[0]` (oldest LRU) from `peer` -> now absent from both!
    assert_eq!(peer.evict_unpinned(1), 1);
    let m4 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    assert_eq!(*m4, oracle_union(&cached, &peer));
    assert!(!m4.contains(&shared_hashes[0]));
    assert_eq!(dc.full_combined_rebuilds(), 1);
    assert_eq!(dc.incremental_combined_updates(), 4);
    drop(m4);

    // Switching to a distinct `DualModePeerBlockCache` with the same `epoch()` must rebuild.
    let mut peer_alt = DualModePeerBlockCache::default();
    for i in 0..peer.epoch() {
        let mut d = [0u8; 16];
        d[0] = 0x50 + i as u8;
        peer_alt.insert(d, i as u32, None);
    }
    assert_eq!(peer_alt.epoch(), peer.epoch());
    let m_alt = dc.refresh_cached_with_peer(&cached, &peer_alt, page_tokens);
    assert_eq!(*m_alt, oracle_union(&cached, &peer_alt));
    assert_eq!(dc.full_combined_rebuilds(), 2);
    drop(m_alt);

    // Overflowing `peer`'s delta log triggers 1 clean full rebuild with exact parity.
    let _ = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    let rebuilds_before = dc.full_combined_rebuilds();
    for i in 0..4_200u64 {
        let mut d = [0u8; 16];
        d[..8].copy_from_slice(&(i + 10_000).to_le_bytes());
        peer.insert(d, i as u32, None);
    }
    let m_ov = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
    assert_eq!(*m_ov, oracle_union(&cached, &peer));
    assert_eq!(dc.full_combined_rebuilds(), rebuilds_before + 1);
}

#[test]
fn lane_block_digests_seeded_and_retiring_lane_reuse_match_oracle_exactly() {
    let page_tokens = 16usize;
    // 24-block parent (multiple of checkpoint stride 8) + 4-block suffix.
    let parent: Vec<u32> = (0..24 * page_tokens).map(|i| 100 + i as u32).collect();
    let mut child = parent.clone();
    for i in 0..(4 * page_tokens + 5) {
        child.push(50_000 + i as u32);
    }
    let mut cached = VecDeque::new();
    cached.push_back(make_cached(7, 1, parent.clone(), vec![1; 24], 0, 24, false));

    let mut dc = DualModeDigestCache::default();
    let _ = dc.refresh_cached(&cached, page_tokens);

    // Returning turn join hashes only the 4 new suffix blocks.
    let child_arc = Arc::new(child.clone());
    let got = dc.lane_block_digests_seeded(42, &child_arc, &[], 28, page_tokens, &cached, 7);
    assert_eq!(&*got, oracle_digests(&child, page_tokens).as_slice());
    assert_eq!(dc.lane_hashed_blocks(42), 4);

    // Exact prompt match hashes 0 blocks.
    let exact_arc = Arc::new(parent.clone());
    let got_exact = dc.lane_block_digests_seeded(43, &exact_arc, &[], 24, page_tokens, &cached, 7);
    assert_eq!(&*got_exact, oracle_digests(&parent, page_tokens).as_slice());
    assert_eq!(dc.lane_hashed_blocks(43), 0);

    // Spanning `ids ++ out` block past seeded parent matches concatenated oracle.
    let out_tail: Vec<u32> = (0..27u32).map(|i| 90_000 + i).collect();
    let mut concat = child.clone();
    concat.extend_from_slice(&out_tail);
    let got_span =
        dc.lane_block_digests_seeded(44, &child_arc, &out_tail, 30, page_tokens, &cached, 7);
    assert_eq!(&*got_span, oracle_digests(&concat, page_tokens).as_slice());

    // Interior single-token mutation with identical first & last tokens MUST NOT reuse prefix.
    let mut mutated = child.clone();
    mutated[page_tokens * 5 + 3] ^= 0xFFFF;
    let mutated_arc = Arc::new(mutated.clone());
    let got_mut = dc.lane_block_digests_seeded(45, &mutated_arc, &[], 28, page_tokens, &cached, 7);
    assert_eq!(&*got_mut, oracle_digests(&mutated, page_tokens).as_slice());
    assert_eq!(dc.lane_hashed_blocks(45), 28);

    // New `CachedPrefix` created from live/retiring lane 42 (`parent_slot = None`)
    // reuses lane 42's verified `ids` chain (28 blocks -> 0 hashed blocks on exact prompt!).
    cached.push_back(make_cached(8, 2, child.clone(), vec![2; 29], 0, 29, false));
    let _ = dc.refresh_cached(&cached, page_tokens);
    assert_eq!(dc.cached_entry_hashed_blocks(8), Some(0));
}

#[test]
fn dual_mode_digest_cache_reuses_shared_system_prefix_across_turn0_siblings() {
    let page_tokens = 128usize;
    // 140-block (~18k-token) shared system prompt + distinct 16-block user tasks.
    let system: Vec<u32> = (0..(140 * page_tokens) as u32)
        .map(|i| i.wrapping_mul(17) ^ 0x1357_2468)
        .collect();
    let make_turn0 = |salt: u32| {
        let mut ids = system.clone();
        ids.extend((0..(16 * page_tokens + 9) as u32).map(|i| 0x4000_0000 + salt * 4096 + i));
        ids
    };

    let mut dc = DualModeDigestCache::default();
    let a_ids = Arc::new(make_turn0(1));
    let b_ids = Arc::new(make_turn0(2));
    let c_ids = make_turn0(3);

    // Cold Turn-0 lane 1 hashes all 156 blocks.
    let got_a = dc.lane_block_digests(1, &a_ids, &[], 156, page_tokens);
    assert_eq!(&*got_a, oracle_digests(&a_ids, page_tokens).as_slice());
    assert_eq!(dc.lane_hashed_blocks(1), 156);

    // Sibling Turn-0 lane 2 (no parent_slot hint) reuses checkpoint 136
    // (`136 * 128 = 17,408` tokens) from peer lane 1, hashing only 20 blocks.
    let got_b = dc.lane_block_digests(2, &b_ids, &[], 156, page_tokens);
    assert_eq!(&*got_b, oracle_digests(&b_ids, page_tokens).as_slice());
    assert_eq!(dc.lane_hashed_blocks(2), 20);

    // Parked sibling checkpoint (no parent_slot) also reuses 136 blocks via
    // `build_chain_reusing_prefix`, hashing only 20 blocks.
    let mut cached = VecDeque::new();
    cached.push_back(make_cached(
        10,
        1,
        c_ids.clone(),
        vec![1; 156],
        0,
        156,
        false,
    ));
    let _ = dc.refresh_cached(&cached, page_tokens);
    assert_eq!(dc.cached_entry_hashed_blocks(10), Some(20));
}

#[test]
fn non_owner_eviction_skips_stale_digest_rescan_while_owner_eviction_hands_over() {
    let page_tokens = 16usize;
    let shared: Vec<u32> = (0..128u32).collect(); // 8 shared system blocks
    let mut cached = VecDeque::new();
    for i in 0..8u64 {
        let mut toks = shared.clone();
        toks.extend((0..32u32).map(|k| 10_000 + (i as u32) * 100 + k));
        let pages: Vec<i32> = (0..10i32).map(|p| (i as i32) * 100 + p).collect();
        cached.push_back(make_cached(i as i64, i + 1, toks, pages, 0, 10, false));
    }

    let mut dc = DualModeDigestCache::default();
    let _ = dc.refresh_cached(&cached, page_tokens);
    assert_eq!(dc.full_index_rebuilds(), 1);
    assert_eq!(dc.stale_digest_rescans(), 0);
    let shared_digests = oracle_digests(&shared, page_tokens);
    assert_eq!(
        dc.lookup_cached_block_page_and_slot(shared_digests[0]),
        Some((0, 0))
    );

    // 1. Evict non-owner tail entry (seq=8): zero stale rescans, owner stays seq=1 (slot 0).
    cached.pop_back();
    let got = dc.refresh_cached(&cached, page_tokens);
    let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*got, exp_blocks);
    assert_eq!(dc.stale_digest_rescans(), 0);
    assert_eq!(dc.full_index_rebuilds(), 1);
    for (&d, &exp) in &exp_pages {
        assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
    }

    // 2. Evict non-owner interior entry (seq=4): still zero stale rescans!
    cached.remove(3);
    let got = dc.refresh_cached(&cached, page_tokens);
    let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*got, exp_blocks);
    assert_eq!(dc.stale_digest_rescans(), 0);
    assert_eq!(dc.full_index_rebuilds(), 1);
    for (&d, &exp) in &exp_pages {
        assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
    }

    // 3. Evict head owner (seq=1): triggers 1 stale rescan and hands ownership to seq=2 (slot 1).
    cached.pop_front();
    let got = dc.refresh_cached(&cached, page_tokens);
    let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*got, exp_blocks);
    assert_eq!(dc.stale_digest_rescans(), 1);
    assert_eq!(dc.full_index_rebuilds(), 1);
    assert_eq!(
        dc.lookup_cached_block_page_and_slot(shared_digests[0]),
        Some((100, 1))
    );
    for (&d, &exp) in &exp_pages {
        assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
    }

    // 4. Poisoning another non-owner (seq=6) after handover still triggers 0 rescans!
    let pos_6 = cached.iter().position(|e| e.seq == 6).unwrap();
    cached[pos_6].poisoned = true;
    let got = dc.refresh_cached(&cached, page_tokens);
    let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*got, exp_blocks);
    assert_eq!(dc.stale_digest_rescans(), 1);
    assert_eq!(dc.full_index_rebuilds(), 1);
    for (&d, &exp) in &exp_pages {
        assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
    }
}

#[test]
fn randomized_incremental_digest_cache_matches_oracle_across_all_mutations() {
    let mut rng: u64 = 0x5eed_cafe_1234_9876;
    let mut next_u64 = || -> u64 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };

    let mut page_tokens = 8usize;
    let shared_a: Vec<u32> = (0..32u32).map(|i| 10 + i).collect(); // 4 blocks at pt=8
    let shared_b: Vec<u32> = (0..24u32).map(|i| 500 + i).collect(); // 3 blocks at pt=8
    let mut cached: VecDeque<CachedPrefix> = VecDeque::new();
    let mut dc = DualModeDigestCache::default();
    let mut next_seq = 1u64;
    let mut next_slot = 1i64;
    let mut all_seen_digests: BTreeSet<BlockDigest> = BTreeSet::new();

    let make_random_entry =
        |rng_fn: &mut dyn FnMut() -> u64, seq_gen: &mut u64, slot_gen: &mut i64| -> CachedPrefix {
            let mode = rng_fn() % 5;
            let mut toks = match mode {
                0 | 1 => shared_a.clone(),
                2 => shared_b.clone(),
                _ => Vec::new(),
            };
            let extra_blocks = (rng_fn() % 4) as usize;
            let salt = (rng_fn() % 12) as u32;
            for k in 0..(extra_blocks * 8 + (rng_fn() % 5) as usize) {
                toks.push(20_000 + salt * 64 + k as u32);
            }
            let n_blocks = toks.len() / 8;
            let use_legacy = rng_fn().is_multiple_of(4);
            let (pages, page_base, stored_pages) = if use_legacy {
                let stored = if n_blocks > 0 && rng_fn().is_multiple_of(3) {
                    (rng_fn() as usize) % (n_blocks + 1)
                } else {
                    n_blocks
                };
                let base = if rng_fn().is_multiple_of(5) {
                    -2
                } else {
                    100 + (rng_fn() % 500) as i64
                };
                (Vec::new(), base, stored)
            } else {
                let len = if n_blocks > 0 && rng_fn().is_multiple_of(3) {
                    (rng_fn() as usize) % (n_blocks + 1)
                } else {
                    n_blocks
                };
                let mut ps = Vec::with_capacity(len);
                for _ in 0..len {
                    if rng_fn().is_multiple_of(6) {
                        ps.push(-1);
                    } else {
                        ps.push((rng_fn() % 10_000) as i32);
                    }
                }
                (ps, 0, len)
            };
            let seq = match rng_fn() % 10 {
                0 => 0,                                     // zero seq
                1 if *seq_gen > 2 => (*seq_gen - 1).max(1), // duplicate nonzero seq
                _ => {
                    let s = *seq_gen;
                    *seq_gen += 1;
                    s
                }
            };
            let slot = *slot_gen;
            *slot_gen += 1;
            let poisoned = rng_fn().is_multiple_of(10);
            let mut e = make_cached(slot, seq, toks, pages, page_base, stored_pages, poisoned);
            if rng_fn().is_multiple_of(12) {
                e.row_reuse_inflight = true;
            }
            e
        };

    for step in 0..250usize {
        let op = next_u64() % 12;
        match op {
            0..=2 => {
                // Pure tail append (1 or 2 entries).
                let count = 1 + (next_u64() % 2) as usize;
                for _ in 0..count {
                    if cached.len() < 16 {
                        cached.push_back(make_random_entry(
                            &mut next_u64,
                            &mut next_seq,
                            &mut next_slot,
                        ));
                    }
                }
            }
            3 => {
                // FIFO pop_front + push_back rotation.
                if !cached.is_empty() {
                    cached.pop_front();
                }
                cached.push_back(make_random_entry(
                    &mut next_u64,
                    &mut next_seq,
                    &mut next_slot,
                ));
            }
            4 => {
                // Pure tail truncate.
                if !cached.is_empty() {
                    cached.pop_back();
                }
            }
            5 => {
                // Interior/head eviction.
                if !cached.is_empty() {
                    let idx = (next_u64() as usize) % cached.len();
                    cached.remove(idx);
                }
            }
            6 => {
                // In-place extension or page mutation.
                if !cached.is_empty() {
                    let idx = (next_u64() as usize) % cached.len();
                    let mut toks = cached[idx].key.prefix.tokens.to_vec();
                    let salt = (next_u64() % 200) as u32;
                    toks.extend((0..16u32).map(|k| 80_000 + salt * 32 + k));
                    cached[idx].key = make_identity(toks);
                    if !cached[idx].pages.is_empty() {
                        cached[idx].pages.push((next_u64() % 9000) as i32);
                        cached[idx].pages.push(-1);
                    }
                    cached[idx].stored_pages += 2;
                }
            }
            7 => {
                // Toggle poisoned or row_reuse_inflight.
                if !cached.is_empty() {
                    let idx = (next_u64() as usize) % cached.len();
                    if next_u64().is_multiple_of(2) {
                        cached[idx].poisoned = !cached[idx].poisoned;
                    } else {
                        cached[idx].row_reuse_inflight = !cached[idx].row_reuse_inflight;
                    }
                }
            }
            8 => {
                // Cyclic rotation `[A, B, C] -> [B, C, A]`.
                if cached.len() >= 2 {
                    if let Some(front) = cached.pop_front() {
                        cached.push_back(front);
                    }
                }
            }
            9 => {
                // Arbitrary swap.
                if cached.len() >= 2 {
                    let a = (next_u64() as usize) % cached.len();
                    let b = (next_u64() as usize) % cached.len();
                    cached.swap(a, b);
                }
            }
            10 => {
                // No-op steady round (verify Arc ptr_eq).
            }
            _ => {
                // Occasional page_tokens switch.
                if next_u64().is_multiple_of(6) {
                    page_tokens = if page_tokens == 8 { 16 } else { 8 };
                } else if cached.len() >= 2 {
                    // Insert at front (non-tail add).
                    cached.push_front(make_random_entry(
                        &mut next_u64,
                        &mut next_seq,
                        &mut next_slot,
                    ));
                }
            }
        }

        let got_blocks = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(
            *got_blocks, exp_blocks,
            "step={step} op={op} blocks mismatch"
        );
        all_seen_digests.extend(exp_blocks.iter().copied());
        for &d in &all_seen_digests {
            let exp = exp_pages.get(&d).copied().flatten();
            assert_eq!(
                dc.lookup_cached_block_page_and_slot(d),
                exp,
                "step={step} op={op} digest={d:?} page mismatch"
            );
            assert_eq!(
                dc.lookup_cached_block_page_and_slot_with(&cached, d),
                exp,
                "step={step} op={op} digest={d:?} lookup_with mismatch"
            );
        }
        // Immediate second refresh with unchanged `cached` must reuse exact Arc.
        let steady_blocks = dc.refresh_cached(&cached, page_tokens);
        assert!(
            Arc::ptr_eq(&got_blocks, &steady_blocks),
            "step={step} steady refresh must reuse Arc"
        );
    }
    // Pin exact deterministic incremental/rebuild counts for this fixed-seed
    // 250-step sequence so any regression that shifts work into full rebuilds
    // fails immediately.
    assert_eq!(
        dc.incremental_index_updates(),
        138,
        "deterministic fixed-seed incremental index update count drifted"
    );
    assert_eq!(
        dc.full_index_rebuilds(),
        25,
        "deterministic fixed-seed full index rebuild count drifted"
    );
}

#[test]
fn batch_linked_append_and_shared_prefix_rebuild_capacity_parity() {
    let page_tokens = 16usize;
    let shared_sys: Vec<u32> = (0..(128 * page_tokens) as u32).collect();
    let mut cached = VecDeque::new();
    for i in 0..64i64 {
        let mut toks = shared_sys.clone();
        for k in 0..(4 * page_tokens) as u32 {
            toks.push(500_000 + (i as u32) * 1024 + k);
        }
        let pages: Vec<i32> = (0..132).map(|p| (i as i32) * 200 + p).collect();
        cached.push_back(make_cached(
            i + 1,
            (i + 1) as u64,
            toks,
            pages,
            0,
            132,
            false,
        ));
    }

    let mut dc = DualModeDigestCache::default();
    let blocks = dc.refresh_cached(&cached, page_tokens);
    let expected_unique = 128 + 64 * 4;
    assert_eq!(blocks.len(), expected_unique);
    assert_eq!(dc.full_index_rebuilds(), 1);
    assert_eq!(dc.incremental_index_updates(), 0);
    // On a fresh cache (`digest_counts.len() == 0`), shared-system pre-sizing must
    // stay near unique count (`384`), not `total_blocks` (`8,448`). (On every rebuild,
    // `rebuild_full_index` deliberately retains `self.digest_counts.len().min(MAX_PREALLOC_CAP)`
    // to avoid rehash churn on refill.)
    assert!(
        dc.digest_counts.capacity() <= expected_unique * 4,
        "digest_counts over-reserved: cap={} for unique={} (total_blocks={})",
        dc.digest_counts.capacity(),
        expected_unique,
        64 * 132
    );
    assert!(
        dc.digest_to_page.capacity() <= expected_unique * 4,
        "digest_to_page over-reserved: cap={} for unique={}",
        dc.digest_to_page.capacity(),
        expected_unique
    );

    // Batch tail append of 4 linked children (K = 4 > 1 exercises LazyParentSlotLookup
    // in Fast Path 1, including a grandchild chained off a newly appended sibling).
    let mut prev_slot = 64i64;
    let mut prev_toks = cached.back().unwrap().key.prefix.tokens.to_vec();
    for step in 0..4i64 {
        let mut child_toks = prev_toks.clone();
        for k in 0..(2 * page_tokens) as u32 {
            child_toks.push(900_000 + (step as u32) * 256 + k);
        }
        let n_blocks = child_toks.len() / page_tokens;
        let pages: Vec<i32> = (0..n_blocks as i32)
            .map(|p| 30_000 + (step as i32) * 500 + p)
            .collect();
        let mut child = make_cached(
            100 + step,
            100 + step as u64,
            child_toks.clone(),
            pages,
            0,
            n_blocks,
            false,
        );
        child.link = Some(crate::serve::ChainLink {
            parent: Some(prev_slot),
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        cached.push_back(child);
        prev_slot = 100 + step;
        prev_toks = child_toks;
    }
    let got_after_batch = dc.refresh_cached(&cached, page_tokens);
    let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*got_after_batch, exp_blocks);
    assert_eq!(
        dc.full_index_rebuilds(),
        1,
        "batch tail append must stay incremental"
    );
    assert_eq!(dc.incremental_index_updates(), 1);
    for (&d, &exp) in &exp_pages {
        assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
    }

    // Fast Path 3 (single pop_front + batch linked push_back with K = 3 linked entries).
    cached.pop_front();
    for step in 0..3i64 {
        let mut child_toks = prev_toks.clone();
        for k in 0..(2 * page_tokens) as u32 {
            child_toks.push(950_000 + (step as u32) * 256 + k);
        }
        let n_blocks = child_toks.len() / page_tokens;
        let pages: Vec<i32> = (0..n_blocks as i32)
            .map(|p| 40_000 + (step as i32) * 500 + p)
            .collect();
        let mut child = make_cached(
            200 + step,
            200 + step as u64,
            child_toks.clone(),
            pages,
            0,
            n_blocks,
            false,
        );
        child.link = Some(crate::serve::ChainLink {
            parent: Some(prev_slot),
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        cached.push_back(child);
        prev_slot = 200 + step;
        prev_toks = child_toks;
    }
    let got_after_rotate = dc.refresh_cached(&cached, page_tokens);
    let (exp_blocks2, exp_pages2) = oracle_cached_index(&cached, page_tokens);
    assert_eq!(*got_after_rotate, exp_blocks2);
    assert_eq!(
        dc.full_index_rebuilds(),
        1,
        "FIFO rotate + batch linked append must stay incremental"
    );
    assert_eq!(dc.incremental_index_updates(), 2);
    for (&d, &exp) in &exp_pages2 {
        assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
    }
}

#[test]
fn block_digest_hasher_preserves_prior_state_for_composite_keys() {
    use std::hash::Hash as _;
    let digest: BlockDigest = [0x42; 16];
    let mut h1 = BlockDigestHasher::default();
    (1u64, digest).hash(&mut h1);
    let mut h2 = BlockDigestHasher::default();
    (2u64, digest).hash(&mut h2);
    assert_ne!(
        h1.finish(),
        h2.finish(),
        "16-byte fast path must fold into prior state rather than discarding earlier fields"
    );

    // Hash-distribution + map-level regression check: 64 distinct prefixes sharing
    // the same 16-byte digest must produce 64 distinct `finish()` hash values (not
    // collapse into one bucket masked by `HashMap`'s `Eq` fallback) and must store,
    // overwrite, and remove cleanly in a `HashMap` using `BlockDigestHasher`.
    let mut distinct_hashes = std::collections::BTreeSet::new();
    for prefix in 0..64usize {
        let mut h = BlockDigestHasher::default();
        (prefix, digest).hash(&mut h);
        distinct_hashes.insert(h.finish());
    }
    assert_eq!(
        distinct_hashes.len(),
        64,
        "64 distinct prefixes sharing a 16-byte digest must yield 64 distinct hash values"
    );
    let mut composite: HashMap<(usize, BlockDigest), usize, BuildHasherDefault<BlockDigestHasher>> =
        HashMap::with_hasher(BuildHasherDefault::default());
    for prefix in 0..64usize {
        assert_eq!(composite.insert((prefix, digest), prefix * 10), None);
    }
    assert_eq!(composite.len(), 64);
    for prefix in 0..64usize {
        assert_eq!(composite.get(&(prefix, digest)), Some(&(prefix * 10)));
    }
    assert_eq!(composite.insert((7, digest), 777), Some(70));
    assert_eq!(composite.get(&(7, digest)), Some(&777));
    assert_eq!(composite.remove(&(7, digest)), Some(777));
    assert_eq!(composite.get(&(7, digest)), None);
    assert_eq!(composite.len(), 63);
}

#[test]
fn lazy_parent_slot_lookup_stays_zero_alloc_through_two_lookups_and_indexes_on_third() {
    let page_tokens = 16usize;
    let mut cached = VecDeque::new();
    let mut entries = VecDeque::new();
    // Use non-identity slot ids (`100 + i * 7`) and an offset leading dummy
    // entry in `entries` so neither slot id nor `cached` deque index coincides
    // with the `entries` position, exercising real `np_idx` / chain resolution.
    let dummy = make_cached(9999, 9999, vec![], vec![], 0, 0, false);
    entries.push_back(CachedEntryState {
        sig: CachedEntrySig::of(&dummy),
        chain: BlockChain::new(page_tokens, [0u8; 32], &[]),
        vram_indexed: None,
    });
    for i in 0..8i64 {
        let slot = 100 + i * 7;
        let toks: Vec<u32> = (0..(2 * page_tokens) as u32)
            .map(|t| (i as u32) * 100 + t)
            .collect();
        let entry = make_cached(slot, (i + 1) as u64, toks.clone(), vec![0, 1], 0, 2, false);
        entries.push_back(CachedEntryState {
            sig: CachedEntrySig::of(&entry),
            chain: BlockChain::new(page_tokens, [0u8; 32], &toks),
            vram_indexed: None,
        });
        cached.push_back(entry);
    }

    let mut lookup = LazyParentSlotLookup::new();
    assert!(lookup.by_slot.is_none());

    let slot_for = |i: i64| 100 + i * 7;
    let expected_toks = |i: i64| -> Vec<u32> {
        (0..(2 * page_tokens) as u32)
            .map(|t| (i as u32) * 100 + t)
            .collect()
    };
    let expected_hashes = |i: i64| -> Vec<BlockDigest> {
        let toks = expected_toks(i);
        BlockChain::new(page_tokens, [0u8; 32], &toks)
            .hashes()
            .to_vec()
    };

    // 1st lookup: linear scan, zero allocation; pin concrete expected tokens & digests
    // independently of `find_parent_chain_in_entries`.
    let slot1 = slot_for(1);
    let r1 = lookup.resolve(&cached, slot1, &entries).unwrap();
    assert_eq!(r1.0, expected_toks(1).as_slice());
    assert_eq!(r1.1.hashes(), expected_hashes(1).as_slice());
    assert!(lookup.by_slot.is_none(), "K=1 must stay zero-alloc");

    // 2nd lookup: still linear scan, zero allocation (avoids build+free for K=2).
    let slot2 = slot_for(4);
    let r2 = lookup.resolve(&cached, slot2, &entries).unwrap();
    assert_eq!(r2.0, expected_toks(4).as_slice());
    assert_eq!(r2.1.hashes(), expected_hashes(4).as_slice());
    assert!(lookup.by_slot.is_none(), "K=2 must stay zero-alloc");

    // 3rd lookup: builds the O(N) slot map for K >= 3 batches and matches both concrete
    // expectations and the linear scan (exercising the misaligned fallback scan).
    let slot3 = slot_for(7);
    let r3 = lookup.resolve(&cached, slot3, &entries).unwrap();
    let expected3 = find_parent_chain_in_entries(&cached, slot3, &entries).unwrap();
    assert_eq!(r3.0, expected_toks(7).as_slice());
    assert_eq!(r3.1.hashes(), expected_hashes(7).as_slice());
    assert_eq!(r3.0, expected3.0);
    assert_eq!(r3.1.hashes(), expected3.1.hashes());
    assert!(lookup.by_slot.is_some(), "K=3 must build the slot index");
    // Verify a 4th lookup hitting the built index also resolves the exact chain.
    let slot4 = slot_for(2);
    let r4 = lookup.resolve(&cached, slot4, &entries).unwrap();
    let expected4 = find_parent_chain_in_entries(&cached, slot4, &entries).unwrap();
    assert_eq!(r4.0, expected_toks(2).as_slice());
    assert_eq!(r4.1.hashes(), expected_hashes(2).as_slice());
    assert_eq!(r4.0, expected4.0);
    assert_eq!(r4.1.hashes(), expected4.1.hashes());
    assert!(lookup.resolve(&cached, 999, &entries).is_none());

    // Aligned-index variant: `entries` holds non-poisoned entries at their exact
    // `np_idx` positions (with a poisoned entry interleaved in `cached` to exercise
    // `np_idx` skipping) so the O(1) `entries.get(idx).filter(|s| s.sig == parent_sig)`
    // fast path matches directly.
    let mut aligned_cached = VecDeque::new();
    let mut aligned_entries = VecDeque::new();
    for i in 0..6i64 {
        if i == 2 {
            // Poisoned slot in `cached` has no counterpart in `aligned_entries`.
            aligned_cached.push_back(make_cached(
                500,
                99,
                vec![7; page_tokens],
                vec![0],
                0,
                1,
                true,
            ));
        }
        let slot = slot_for(i);
        let toks = expected_toks(i);
        let entry = make_cached(slot, (i + 1) as u64, toks.clone(), vec![0, 1], 0, 2, false);
        aligned_entries.push_back(CachedEntryState {
            sig: CachedEntrySig::of(&entry),
            chain: BlockChain::new(page_tokens, [0u8; 32], &toks),
            vram_indexed: None,
        });
        aligned_cached.push_back(entry);
    }
    let mut aligned_lookup = LazyParentSlotLookup::new();
    for (step, target_i) in [0i64, 3, 5, 1, 4].into_iter().enumerate() {
        let slot = slot_for(target_i);
        let got = aligned_lookup
            .resolve(&aligned_cached, slot, &aligned_entries)
            .unwrap();
        assert_eq!(got.0, expected_toks(target_i).as_slice());
        assert_eq!(got.1.hashes(), expected_hashes(target_i).as_slice());
        if step >= 2 {
            let &(np_idx, parent_entry) =
                aligned_lookup.by_slot.as_ref().unwrap().get(&slot).unwrap();
            assert_eq!(
                aligned_entries.get(np_idx).map(|s| s.sig),
                Some(CachedEntrySig::of(parent_entry)),
                "aligned lookup must hit O(1) entries[np_idx] fast path for i={target_i}"
            );
        }
    }
    assert!(aligned_lookup
        .resolve(&aligned_cached, 500, &aligned_entries)
        .is_none());
}

/// Reference pre-optimization model (default SipHash maps, unconditional
/// `prev_by_seq` HashMap rebuild, unconditional stale-digest invalidation,
/// and zero-capacity full rebuild) for exact release A/B benchmarking.
#[derive(Default)]
struct LegacyDigestCacheRef {
    cached_page_tokens: usize,
    cached_entries: Vec<CachedEntryState>,
    cached_blocks: Arc<BTreeSet<BlockDigest>>,
    digest_counts: HashMap<BlockDigest, usize>,
    digest_to_page: HashMap<BlockDigest, Option<(u32, i64)>>,
    index_needs_full_rebuild: bool,
}

impl LegacyDigestCacheRef {
    fn rebuild_full(&mut self, cached: &VecDeque<CachedPrefix>, page_tokens: usize) {
        let mut blocks = BTreeSet::new();
        let mut digest_counts: HashMap<BlockDigest, usize> = HashMap::new();
        let mut digest_to_page: HashMap<BlockDigest, Option<(u32, i64)>> = HashMap::new();
        let mut idx = 0usize;
        for entry in cached {
            if !digest_eligible(entry) {
                continue;
            }
            let hashes = self.cached_entries[idx].chain.hashes();
            idx += 1;
            for (pos, &digest) in hashes.iter().enumerate() {
                let count = digest_counts.entry(digest).or_insert(0);
                *count += 1;
                if *count == 1 {
                    blocks.insert(digest);
                }
                if let Some(val) = resolve_entry_page(entry, pos) {
                    digest_to_page.entry(digest).or_insert(val);
                }
            }
        }
        self.cached_blocks = Arc::new(blocks);
        self.digest_counts = digest_counts;
        self.digest_to_page = digest_to_page;
        self.cached_page_tokens = page_tokens;
        self.index_needs_full_rebuild = false;
    }

    fn refresh_cached(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
    ) -> Arc<BTreeSet<BlockDigest>> {
        let page_tokens_changed = self.cached_page_tokens != page_tokens;
        let prev_entries = if !page_tokens_changed {
            std::mem::take(&mut self.cached_entries)
        } else {
            self.cached_entries.clear();
            Vec::new()
        };
        let mut prev_by_seq: HashMap<u64, (usize, CachedEntryState)> =
            HashMap::with_capacity(prev_entries.len());
        for (old_idx, prev) in prev_entries.into_iter().enumerate() {
            prev_by_seq.insert(prev.sig.seq, (old_idx, prev));
        }
        let track_delta = !page_tokens_changed
            && !self.index_needs_full_rebuild
            && !self.digest_counts.is_empty();
        let mut removed_digests: Vec<BlockDigest> = Vec::new();
        let mut added_entries: Vec<usize> = Vec::new();
        let mut surviving_in_order = true;
        let mut last_old: Option<usize> = None;
        let mut saw_added = false;
        let mut saw_added_before_surv = false;
        let mut next_entries = Vec::with_capacity(cached.len());

        for entry in cached {
            if !digest_eligible(entry) {
                continue;
            }
            let new_idx = next_entries.len();
            let sig = CachedEntrySig::of(entry);
            let (chain, unchanged_old) = match prev_by_seq.remove(&sig.seq) {
                Some((old_idx, prev)) if prev.sig == sig => (prev.chain, Some(old_idx)),
                _ => (
                    BlockChain::new(
                        page_tokens,
                        DUAL_MODE_DIGEST_DOMAIN,
                        &entry.key.prefix.tokens,
                    ),
                    None,
                ),
            };
            if track_delta {
                if let Some(old_idx) = unchanged_old {
                    if saw_added {
                        saw_added_before_surv = true;
                    }
                    if last_old.is_some_and(|p| old_idx <= p) {
                        surviving_in_order = false;
                    }
                    last_old = Some(old_idx);
                } else {
                    saw_added = true;
                    added_entries.push(new_idx);
                }
            }
            next_entries.push(CachedEntryState {
                sig,
                chain,
                vram_indexed: None,
            });
        }
        self.cached_entries = next_entries;
        if track_delta && surviving_in_order {
            for (_, prev) in prev_by_seq.into_values() {
                removed_digests.extend_from_slice(prev.chain.hashes());
            }
            let pure_tail_append = !saw_added_before_surv;
            let blocks = Arc::make_mut(&mut self.cached_blocks);
            let mut stale: HashSet<BlockDigest> = HashSet::new();
            for digest in removed_digests {
                if let Some(count) = self.digest_counts.get_mut(&digest) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.digest_counts.remove(&digest);
                        blocks.remove(&digest);
                        self.digest_to_page.remove(&digest);
                    } else {
                        self.digest_to_page.remove(&digest);
                        stale.insert(digest);
                    }
                }
            }
            if !added_entries.is_empty() {
                let non_poisoned: Vec<&CachedPrefix> =
                    cached.iter().filter(|e| digest_eligible(e)).collect();
                for entry_idx in added_entries {
                    let entry = non_poisoned[entry_idx];
                    for (pos, &digest) in self.cached_entries[entry_idx]
                        .chain
                        .hashes()
                        .iter()
                        .enumerate()
                    {
                        let count = self.digest_counts.entry(digest).or_insert(0);
                        *count += 1;
                        if *count == 1 {
                            blocks.insert(digest);
                            if let Some(val) = resolve_entry_page(entry, pos) {
                                self.digest_to_page.insert(digest, val);
                            }
                        } else if pure_tail_append {
                            if !stale.contains(&digest)
                                && !self.digest_to_page.contains_key(&digest)
                            {
                                if let Some(val) = resolve_entry_page(entry, pos) {
                                    self.digest_to_page.insert(digest, val);
                                }
                            }
                        } else {
                            self.digest_to_page.remove(&digest);
                            stale.insert(digest);
                        }
                    }
                }
            }
            if !stale.is_empty() {
                let mut idx = 0usize;
                for entry in cached {
                    if !digest_eligible(entry) {
                        continue;
                    }
                    let hashes = self.cached_entries[idx].chain.hashes();
                    idx += 1;
                    for (pos, &digest) in hashes.iter().enumerate() {
                        if !stale.contains(&digest) {
                            continue;
                        }
                        if let Some(val) = resolve_entry_page(entry, pos) {
                            self.digest_to_page.insert(digest, val);
                            stale.remove(&digest);
                            if stale.is_empty() {
                                break;
                            }
                        }
                    }
                    if stale.is_empty() {
                        break;
                    }
                }
            }
            Arc::clone(&self.cached_blocks)
        } else {
            self.rebuild_full(cached, page_tokens);
            Arc::clone(&self.cached_blocks)
        }
    }

    fn lookup(&self, digest: BlockDigest) -> Option<(u32, i64)> {
        self.digest_to_page.get(&digest).copied().flatten()
    }
}

#[test]
#[ignore = "release microbenchmark; run with --release --ignored --nocapture --test-threads=1"]
fn bench_digest_cache_hot_paths_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    // C512 shared-system workload: 512 cached entries, 128 shared system blocks
    // + 16 unique user blocks (144 blocks/entry, 73,728 total / 8,320 unique blocks).
    // Use small page_tokens=4 so SHA-256 of the 1 new entry doesn't drown out
    // the indexing & HashMap delta overhead we are optimizing.
    let page_tokens = 4usize;
    let shared_blocks = 128usize;
    let unique_blocks = 16usize;
    let total_blocks = shared_blocks + unique_blocks;
    let shared: Vec<u32> = (0..(shared_blocks * page_tokens) as u32)
        .map(|i| i.wrapping_mul(17) ^ 0x1357_2468)
        .collect();
    let make_entry = |id: u64| -> CachedPrefix {
        let mut toks = shared.clone();
        let base = 1_000_000u32 + (id as u32) * 1024;
        toks.extend(base..base + (unique_blocks * page_tokens) as u32);
        let pages: Vec<i32> = (0..total_blocks as i32)
            .map(|p| (id as i32) * 256 + p)
            .collect();
        make_cached(id as i64, id + 1, toks, pages, 0, total_blocks, false)
    };

    let n_entries = 512u64;
    let make_base = || -> VecDeque<CachedPrefix> { (0..n_entries).map(&make_entry).collect() };

    // 1. Pure tail append + tail truncate cadence (512 surviving entries).
    {
        let mut leg = LegacyDigestCacheRef::default();
        let mut opt = DualModeDigestCache::default();
        let mut leg_c = make_base();
        let mut opt_c = make_base();
        let _ = leg.refresh_cached(&leg_c, page_tokens);
        let _ = opt.refresh_cached(&opt_c, page_tokens);

        let extra_leg: Vec<CachedPrefix> = (0..100u64).map(|k| make_entry(10_000 + k)).collect();
        let extra_opt: Vec<CachedPrefix> = (0..100u64).map(|k| make_entry(10_000 + k)).collect();
        let n_steps = extra_leg.len() as f64 * 2.0;

        let t0 = Instant::now();
        for e in extra_leg {
            leg_c.push_back(e);
            black_box(leg.refresh_cached(&leg_c, page_tokens));
            leg_c.pop_back();
            black_box(leg.refresh_cached(&leg_c, page_tokens));
        }
        let leg_us = t0.elapsed().as_secs_f64() * 1e6 / n_steps;

        let t1 = Instant::now();
        for e in extra_opt {
            opt_c.push_back(e);
            black_box(opt.refresh_cached(&opt_c, page_tokens));
            opt_c.pop_back();
            black_box(opt.refresh_cached(&opt_c, page_tokens));
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / n_steps;
        assert_eq!(opt.stale_digest_rescans(), 0);
        eprintln!(
            "BENCH tail_append_evict_c512_144b: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
            leg_us / opt_us
        );
    }

    // 2. Non-owner interior eviction + tail append cadence (LRU/SLRU churn where
    //    the shared system prefix owner at index 0 is untouched).
    {
        let mut leg = LegacyDigestCacheRef::default();
        let mut opt = DualModeDigestCache::default();
        let mut leg_c = make_base();
        let mut opt_c = make_base();
        let _ = leg.refresh_cached(&leg_c, page_tokens);
        let _ = opt.refresh_cached(&opt_c, page_tokens);

        let extra_leg: Vec<CachedPrefix> = (0..100u64).map(|k| make_entry(20_000 + k)).collect();
        let extra_opt: Vec<CachedPrefix> = (0..100u64).map(|k| make_entry(20_000 + k)).collect();
        let n_steps = extra_leg.len() as f64;

        let t0 = Instant::now();
        for e in extra_leg {
            leg_c.remove(256);
            leg_c.push_back(e);
            black_box(leg.refresh_cached(&leg_c, page_tokens));
        }
        let leg_us = t0.elapsed().as_secs_f64() * 1e6 / n_steps;

        let t1 = Instant::now();
        for e in extra_opt {
            opt_c.remove(256);
            opt_c.push_back(e);
            black_box(opt.refresh_cached(&opt_c, page_tokens));
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / n_steps;
        assert_eq!(opt.stale_digest_rescans(), 0);
        eprintln!(
            "BENCH non_owner_churn_c512_144b: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
            leg_us / opt_us
        );
    }

    // 3. FIFO pop_front + push_back cadence (O(1) VecDeque shift, zero prev_by_seq).
    {
        let mut leg = LegacyDigestCacheRef::default();
        let mut opt = DualModeDigestCache::default();
        let mut leg_c = make_base();
        let mut opt_c = make_base();
        let _ = leg.refresh_cached(&leg_c, page_tokens);
        let _ = opt.refresh_cached(&opt_c, page_tokens);

        let extra_leg: Vec<CachedPrefix> = (0..100u64).map(|k| make_entry(30_000 + k)).collect();
        let extra_opt: Vec<CachedPrefix> = (0..100u64).map(|k| make_entry(30_000 + k)).collect();
        let n_steps = extra_leg.len() as f64;

        let t0 = Instant::now();
        for e in extra_leg {
            leg_c.pop_front();
            leg_c.push_back(e);
            black_box(leg.refresh_cached(&leg_c, page_tokens));
        }
        let leg_us = t0.elapsed().as_secs_f64() * 1e6 / n_steps;

        let t1 = Instant::now();
        for e in extra_opt {
            opt_c.pop_front();
            opt_c.push_back(e);
            black_box(opt.refresh_cached(&opt_c, page_tokens));
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / n_steps;
        eprintln!(
            "BENCH fifo_rotate_c512_144b: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
            leg_us / opt_us
        );
    }

    // 4. Full index rebuild from already-hashed `cached_entries` (512 × 144 = 73,728 blocks).
    let base_cached = make_base();
    {
        let mut leg = LegacyDigestCacheRef::default();
        let mut opt = DualModeDigestCache::default();
        let _ = leg.refresh_cached(&base_cached, page_tokens);
        let _ = opt.refresh_cached(&base_cached, page_tokens);

        let iters = 40u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            leg.rebuild_full(&base_cached, page_tokens);
            black_box(leg.digest_counts.len());
        }
        let leg_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let t1 = Instant::now();
        for _ in 0..iters {
            opt.rebuild_full_index(&base_cached, page_tokens);
            black_box(opt.digest_counts.len());
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        eprintln!(
            "BENCH full_rebuild_c512_73k_blocks: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
            leg_us / opt_us
        );
    }

    // 5. Hot `lookup_cached_block_page_and_slot` probes across all 8,320 unique digests.
    {
        let mut leg = LegacyDigestCacheRef::default();
        let mut opt = DualModeDigestCache::default();
        let _ = leg.refresh_cached(&base_cached, page_tokens);
        let blocks = opt.refresh_cached(&base_cached, page_tokens);
        let queries: Vec<BlockDigest> = blocks.iter().copied().collect();

        let iters = 100u32;
        let t0 = Instant::now();
        let mut acc_leg = 0u64;
        for _ in 0..iters {
            for &d in &queries {
                if let Some((pid, _)) = leg.lookup(black_box(d)) {
                    acc_leg = acc_leg.wrapping_add(u64::from(pid));
                }
            }
        }
        let leg_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let t1 = Instant::now();
        let mut acc_opt = 0u64;
        for _ in 0..iters {
            for &d in &queries {
                if let Some((pid, _)) = opt.lookup_cached_block_page_and_slot(black_box(d)) {
                    acc_opt = acc_opt.wrapping_add(u64::from(pid));
                }
            }
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        assert_eq!(acc_leg, acc_opt);
        eprintln!(
            "BENCH lookup_8320_digests: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
            leg_us / opt_us
        );
    }
}

#[test]
fn cache_salt_isolates_dual_mode_digest_cache_and_preserves_unsalted_identity() {
    use crate::prefix_cache::{CacheNamespace, CacheSalt};

    let page_tokens = 16usize;
    let salt_a = CacheSalt::from_raw("tenant-a").expect("salt a");
    let salt_b = CacheSalt::from_raw("tenant-b").expect("salt b");
    let tokens: Vec<u32> = (0..48u32).map(|i| 300 + i).collect();

    // Class A identity: unsalted cached entry & lane produce exact legacy [0u8; 32] digests.
    let mut cache = DualModeDigestCache::default();
    let mut cached = VecDeque::new();
    let entry_unsalted = make_cached(2, 1, tokens.clone(), vec![10, 11, 12], 0, 3, false);
    let mut entry_a = make_cached(3, 2, tokens.clone(), vec![20, 21, 22], 0, 3, false);
    entry_a.key.namespace = Some(CacheNamespace::new(CacheNamespace::with_cache_salt(
        "base",
        Some(salt_a),
    )));
    let mut entry_b = make_cached(4, 3, tokens.clone(), vec![30, 31, 32], 0, 3, false);
    entry_b.key.namespace = Some(CacheNamespace::new(CacheNamespace::with_cache_salt(
        "base",
        Some(salt_b),
    )));
    cached.push_back(entry_unsalted);
    cached.push_back(entry_a);
    cached.push_back(entry_b);

    let blocks = cache.refresh_cached(&cached, page_tokens);
    // 3 identical token streams under 3 distinct domains => 9 distinct whole-block digests.
    assert_eq!(blocks.len(), 9);

    let ids_arc = Arc::new(tokens.clone());
    let lane_u = cache.lane_block_digests_seeded_with_salt(
        1,
        &ids_arc,
        &[],
        3,
        page_tokens,
        &cached,
        2,
        None,
    );
    let oracle_u = oracle_digests(&tokens, page_tokens);
    assert_eq!(lane_u.as_ref(), oracle_u.as_slice());

    let lane_a = cache.lane_block_digests_seeded_with_salt(
        2,
        &ids_arc,
        &[],
        3,
        page_tokens,
        &cached,
        3,
        Some(salt_a),
    );
    let lane_b = cache.lane_block_digests_seeded_with_salt(
        3,
        &ids_arc,
        &[],
        3,
        page_tokens,
        &cached,
        4,
        Some(salt_b),
    );
    // Peer lane with matching salt A gets identical digests even with wrong prefix_slot hint.
    let lane_a_peer = cache.lane_block_digests_seeded_with_salt(
        4,
        &ids_arc,
        &[],
        3,
        page_tokens,
        &cached,
        4,
        Some(salt_a),
    );
    assert_eq!(lane_a.as_ref(), lane_a_peer.as_ref());
    assert_ne!(lane_a.as_ref(), lane_u.as_ref());
    assert_ne!(lane_a.as_ref(), lane_b.as_ref());
    assert_ne!(lane_b.as_ref(), lane_u.as_ref());

    // Each digest resolves strictly to its own domain's physical page & cache slot.
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(lane_u[0]),
        Some((10, 2))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(lane_a[0]),
        Some((20, 3))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(lane_b[0]),
        Some((30, 4))
    );

    // Incremental narrow decode blocks stay in the lane's salted domain.
    let extra: Vec<u32> = (0..16u32).map(|i| 900 + i).collect();
    let new_a = cache.newly_completed_lane_blocks_with_salt(
        2,
        &ids_arc,
        &extra,
        3,
        4,
        page_tokens,
        Some(salt_a),
    );
    let new_b = cache.newly_completed_lane_blocks_with_salt(
        3,
        &ids_arc,
        &extra,
        3,
        4,
        page_tokens,
        Some(salt_b),
    );
    assert_eq!(new_a.len(), 1);
    assert_eq!(new_b.len(), 1);
    assert_ne!(new_a[0], new_b[0]);
}

#[test]
fn vmm_tier_state_change_clears_stale_index_and_falls_through_to_vram_duplicate() {
    let page_tokens = 16usize;
    let tokens: Vec<u32> = (0..32u32).map(|i| 500 + i).collect();
    let expected = oracle_digests(&tokens, page_tokens);
    assert_eq!(expected.len(), 2);

    // Entry 0 (earlier) has block 0 on Host-VMM (pid 150 >= limit 100) and block 1 in VRAM (pid 11).
    // Entry 1 (later) has both blocks in VRAM (pids 42, 43 < limit 100).
    let host_first = make_cached(2, 1, tokens.clone(), vec![150, 11], 150, 2, false);
    let vram_second = make_cached(3, 2, tokens.clone(), vec![42, 43], 42, 2, false);
    let mut cached = VecDeque::from([host_first, vram_second]);

    let mut cache = DualModeDigestCache::default();
    // Before VMM tiering is enabled, entry 0 owns both digests.
    let _ = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(expected[0]),
        Some((150, 2))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(expected[1]),
        Some((11, 2))
    );

    // #2385 rev 9373 NOTE 2: sync_vmm_tier_state immediately invalidates stale
    // `digest_to_page` entries so lookups before the next refresh never return
    // a displaced page ID.
    cache.sync_vmm_tier_state(Some(100), 1);
    assert_eq!(cache.lookup_cached_block_page(expected[0]), None);
    assert_eq!(cache.lookup_cached_block_page_and_slot(expected[0]), None);
    assert_eq!(cache.lookup_cached_block_page_and_slot(expected[1]), None);

    // #2385 rev 9373 NOTE 3 (fallback linear scan path): refresh_entries only
    // without rebuilding `digest_to_page` must skip Host-VMM entry 0 on block 0
    // and fall through to VRAM-resident duplicate entry 1 (pid 42, slot 3).
    assert!(cache.refresh_entries(&cached, page_tokens));
    assert_eq!(
        cache.lookup_cached_block_page_and_slot_with(&cached, expected[0]),
        Some((42, 3))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot_with(&cached, expected[1]),
        Some((11, 2))
    );

    // #2385 rev 9373 NOTE 3 (indexed O(1) path): full rebuild skips Host-VMM
    // entry 0 on block 0 and indexes VRAM duplicate entry 1 (pid 42, slot 3).
    let _ = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(expected[0]),
        Some((42, 3))
    );
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(expected[1]),
        Some((11, 2))
    );

    // Incremental tail-append path: evict entry 1, confirm block 0 resolves to None
    // and is excluded from `cached_blocks` (only Host-VMM copy remains), then tail-append
    // a new VRAM copy (pid 55, slot 4) and confirm O(1) incremental update publishes it.
    cached.pop_back();
    let blocks_after_pop = cache.refresh_cached(&cached, page_tokens);
    assert!(
        !blocks_after_pop.contains(&expected[0]),
        "Host-VMM-only block 0 must not be advertised in cached_blocks"
    );
    assert!(blocks_after_pop.contains(&expected[1]));
    assert_eq!(cache.lookup_cached_block_page_and_slot(expected[0]), None);
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(expected[1]),
        Some((11, 2))
    );

    let vram_third = make_cached(4, 3, tokens, vec![55, 56], 55, 2, false);
    cached.push_back(vram_third);
    let blocks_after_push = cache.refresh_cached(&cached, page_tokens);
    assert!(blocks_after_push.contains(&expected[0]));
    assert!(blocks_after_push.contains(&expected[1]));
    assert_eq!(
        cache.lookup_cached_block_page_and_slot(expected[0]),
        Some((55, 4))
    );
}

#[test]
fn digest_page_entry_24_byte_layout_and_pos_hint_parity() {
    assert_eq!(std::mem::size_of::<DigestPageEntry>(), 24);
    let page_tokens = 16usize;
    let t_pooled: Vec<u32> = (0..64u32).map(|i| 1_000 + i).collect(); // 4 blocks
    let t_contig: Vec<u32> = (0..48u32).map(|i| 2_000 + i).collect(); // 3 blocks
    let t_neg: Vec<u32> = (0..32u32).map(|i| 3_000 + i).collect(); // 2 blocks, negative pid at pos 1
    let d_pooled = oracle_digests(&t_pooled, page_tokens);
    let d_contig = oracle_digests(&t_contig, page_tokens);
    let d_neg = oracle_digests(&t_neg, page_tokens);

    let mut cached = VecDeque::new();
    cached.push_back(make_cached(
        10,
        1,
        t_pooled.clone(),
        vec![10, 20, 30, 40],
        0,
        4,
        false,
    ));
    cached.push_back(make_cached(11, 2, t_contig.clone(), vec![], 500, 3, false));
    cached.push_back(make_cached(12, 3, t_neg.clone(), vec![77, -1], 0, 2, false));
    // Later duplicate of t_neg with valid pid at pos 1 — shadowed by negative pid in slot 12!
    cached.push_back(make_cached(13, 4, t_neg.clone(), vec![88, 99], 0, 2, false));

    // 1. Unindexed fallback path (`refresh_entries` only)
    let mut cache = DualModeDigestCache::default();
    assert!(cache.refresh_entries(&cached, page_tokens));
    for (pos, &d) in d_pooled.iter().enumerate() {
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d),
            Some((((pos + 1) * 10) as u32, 10, Some(pos)))
        );
    }
    for (pos, &d) in d_contig.iter().enumerate() {
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d),
            Some((500 + pos as u32, 11, Some(pos)))
        );
    }
    assert_eq!(
        cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[0]),
        Some((77, 12, Some(0)))
    );
    assert_eq!(
        cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[1]),
        None
    );

    // 2. Indexed O(1) path (`refresh_cached`)
    let _ = cache.refresh_cached(&cached, page_tokens);
    for (pos, &d) in d_pooled.iter().enumerate() {
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d),
            Some((((pos + 1) * 10) as u32, 10, Some(pos)))
        );
    }
    for (pos, &d) in d_contig.iter().enumerate() {
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d),
            Some((500 + pos as u32, 11, Some(pos)))
        );
    }
    assert_eq!(
        cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[0]),
        Some((77, 12, Some(0)))
    );
    assert_eq!(
        cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[1]),
        None
    );

    // 3. Evict slot 12 -> incremental stale rescan resolves d_neg[0..2] to slot 13 with exact pos
    cached.remove(2);
    let _ = cache.refresh_cached(&cached, page_tokens);
    assert_eq!(
        cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[0]),
        Some((88, 13, Some(0)))
    );
    assert_eq!(
        cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[1]),
        Some((99, 13, Some(1)))
    );
}

#[test]
fn versioned_refresh_ring_key_matches_unversioned_oracle_across_mutations() {
    let page_tokens = 16usize;
    let mut cached = VecDeque::new();
    let peer = DualModePeerBlockCache::default();
    let mut fast = DualModeDigestCache::default();
    let mut oracle = DualModeDigestCache::default();

    // 1. Initial empty ring at (ring_id=1, epoch=0)
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (1, 0), &peer, page_tokens),
        oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
    );
    let rebuilds_after_empty = fast.cached_rebuilds();
    // Repeated unchanged ring key -> O(1) skip (zero rebuilds)
    assert!(!fast.refresh_entries_versioned(&cached, (1, 0), page_tokens));
    assert_eq!(fast.cached_rebuilds(), rebuilds_after_empty);

    // 2. Push entry -> epoch bumps to 1
    let t1: Vec<u32> = (0..32u32).map(|i| 10 + i).collect();
    cached.push_back(make_cached(5, 1, t1.clone(), vec![1, 2], 0, 2, false));
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
        oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
    );
    let rebuilds_after_push = fast.cached_rebuilds();
    // Repeated unchanged (1, 1) -> zero rebuilds
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
        oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
    );
    assert_eq!(fast.cached_rebuilds(), rebuilds_after_push);

    // 3. Interleaved unversioned call clears cached_ring_key so a mutated deque
    //    under the same synthetic key still refreshes cleanly.
    let t2: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
    cached.push_back(make_cached(6, 2, t2.clone(), vec![3, 4], 0, 2, false));
    assert!(fast.refresh_entries(&cached, page_tokens));
    assert!(oracle.refresh_entries(&cached, page_tokens));
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
        oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
    );

    // 4. Page-tokens switch under identical ring_key invalidates versioned skip.
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, 32),
        oracle.refresh_cached_with_peer(&cached, &peer, 32)
    );

    // 5. sync_vmm_tier_state clears cached_ring_key even when ring_key stays identical.
    fast.sync_vmm_tier_state(Some(3), 1);
    oracle.sync_vmm_tier_state(Some(3), 1);
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
        oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
    );
    let d2 = oracle_digests(&t2, page_tokens);
    assert_eq!(fast.lookup_cached_block_page(d2[0]), None);
    assert_eq!(oracle.lookup_cached_block_page(d2[0]), None);

    // 6. New ring_id (CachedRing replacement) invalidates cleanly.
    cached.pop_front();
    assert_eq!(
        fast.refresh_cached_with_peer_versioned(&cached, (2, 1), &peer, page_tokens),
        oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
    );
}

#[test]
fn promote_hit_to_front_updates_first_entry_wins_without_full_rebuild_or_parked_resync() {
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;

    let page_tokens = 16usize;
    let shared: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
    let make_prompt = |tag: u32| {
        let mut v = shared.clone();
        v.extend((0..16u32).map(|i| tag * 1000 + i));
        v
    };

    // Build 4 entries sharing blocks 0..2 with distinct physical pages,
    // including an entry with a negative page id at pos 0 and one whose
    // pos 1 page resides in Host-VMM (>= vram_page_limit = 500).
    let mut cached = VecDeque::new();
    cached.push_back(make_cached(
        10,
        1,
        make_prompt(1),
        vec![10, 11, 12],
        0,
        3,
        false,
    ));
    cached.push_back(make_cached(
        11,
        2,
        make_prompt(2),
        vec![-1, 21, 22],
        0,
        3,
        false,
    ));
    cached.push_back(make_cached(
        12,
        3,
        make_prompt(3),
        vec![30, 510, 32],
        0,
        3,
        false,
    ));
    cached.push_back(make_cached(
        13,
        4,
        make_prompt(4),
        vec![40, 41, 42],
        0,
        3,
        false,
    ));

    let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 16));
    let mut fast = DualModeDigestCache::default();
    let mut parked_only = DualModeDigestCache::default();
    fast.sync_vmm_tier_state(Some(500), 1);
    parked_only.sync_vmm_tier_state(Some(500), 1);

    let _ = fast.refresh_cached_versioned(&cached, (7, 1), page_tokens);
    assert_eq!(fast.full_index_rebuilds(), 1);
    parked_only.sync_parked_checkpoints_filtered_versioned(
        0,
        &cached,
        (7, 1),
        page_tokens,
        &dm,
        false,
        |_| false,
    );
    let initial_parked_calls = parked_only.parked_sync_calls();
    let initial_cached_rebuilds = fast.cached_rebuilds();

    // Promote entry index 2 (Host-VMM page 510 at pos 1, VRAM page 30 at pos 0)
    // to index 0, then promote entry index 2 again (negative page at pos 0),
    // then promote tail index 3 to index 0.
    for (step, promote_idx) in [2usize, 2, 3, 1].into_iter().enumerate() {
        let promoted = cached.remove(promote_idx).expect("promote idx");
        cached.push_front(promoted);
        let ring_key = (7, 2 + step as u64);

        let fast_blocks = fast.refresh_cached_versioned(&cached, ring_key, page_tokens);
        let mut oracle = DualModeDigestCache::default();
        oracle.sync_vmm_tier_state(Some(500), 1);
        let oracle_blocks = oracle.refresh_cached(&cached, page_tokens);
        assert_eq!(fast_blocks, oracle_blocks, "step {step} cached_blocks");

        for &d in oracle_blocks.iter() {
            assert_eq!(
                fast.lookup_cached_block_page_and_slot(d),
                oracle.lookup_cached_block_page_and_slot(d),
                "step {step} digest_to_page parity"
            );
        }
        assert_eq!(
            fast.full_index_rebuilds(),
            1,
            "step {step}: promote_hit_to_front must not trigger full index rebuild"
        );
        assert_eq!(
            fast.cached_rebuilds(),
            initial_cached_rebuilds,
            "step {step}: promote_hit_to_front must not rebuild cached_entries"
        );

        // Unmaterialized parked-only cache must also skip parked re-registration.
        parked_only.sync_parked_checkpoints_filtered_versioned(
            0,
            &cached,
            ring_key,
            page_tokens,
            &dm,
            false,
            |_| false,
        );
        assert_eq!(
            parked_only.parked_sync_calls(),
            initial_parked_calls,
            "step {step}: promote_hit_to_front must perform 0 parked re-registrations"
        );
    }
}
