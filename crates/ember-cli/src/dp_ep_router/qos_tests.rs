use super::*;

#[test]
fn interactive_cold_bid_avoids_prefill_busy_rank_in_wide_and_narrow_modes() {
    // Wide mode: Rank 0 has fewer active lanes (4 vs 6) but is buried in a
    // 64k-token (512-page) live prefill backlog while Rank 2 has 0 prefill.
    let mut wide = DpRankAssigner::new(4, 32, 4_096, 4, 64);
    wide.active_lanes = vec![4, 5, 6, 5];
    wide.update_prefill_backlog(0, 512);
    wide.update_prefill_backlog(1, 256);
    wide.update_prefill_backlog(2, 0);
    wide.update_prefill_backlog(3, 128);

    // Baseline normal tiny prompt stays within its `min_active + 1` window
    // (landing on Rank 3, which still has a 128-page prefill backlog).
    let mut normal_bid = [DpLaneBid {
        prefix_hash: Some(0xAA01),
        content_prefixes: ContentPrefixes::EMPTY,
        estimated_pages: 2,
        interactive: false,
        owner: None,
    }];
    wide.assign_batch(&mut normal_bid);
    assert_eq!(
        normal_bid[0].owner,
        Some(3),
        "baseline normal stays within active+1 window on prefill-loaded rank 3"
    );

    // Interactive tiny prompt avoids all prefill-loaded ranks and picks Rank 2!
    let mut interactive_bid = [DpLaneBid {
        prefix_hash: Some(0xBB01),
        content_prefixes: ContentPrefixes::EMPTY,
        estimated_pages: 2,
        interactive: true,
        owner: None,
    }];
    wide.assign_batch(&mut interactive_bid);
    assert_eq!(
        interactive_bid[0].owner,
        Some(2),
        "cold interactive turn must avoid prefill-loaded ranks for lowest TTFT"
    );

    // Narrow mode: same behavior when Rank 0 has heavy prefill and Rank 3 is prefill-free.
    let mut narrow = DpRankAssigner::new(4, 32, 4_096, 4, 64);
    narrow.active_lanes = vec![2, 3, 3, 4];
    narrow.update_prefill_backlog(0, 512);
    narrow.update_prefill_backlog(1, 256);
    narrow.update_prefill_backlog(2, 64);
    narrow.update_prefill_backlog(3, 0);

    let mut narrow_interactive = [DpLaneBid {
        prefix_hash: Some(0xCC01),
        content_prefixes: ContentPrefixes::EMPTY,
        estimated_pages: 2,
        interactive: true,
        owner: None,
    }];
    narrow.assign_narrow_batch(&mut narrow_interactive);
    assert_eq!(
        narrow_interactive[0].owner,
        Some(3),
        "narrow cold interactive turn must pick the prefill-free rank"
    );
}

#[test]
fn interactive_warm_turn_still_preserves_prefix_affinity_on_home_rank() {
    let mut router = DpRankAssigner::new(4, 32, 4_096, 4, 64);
    let session = Some(0xDD42);
    router.record_affinity(0xDD42, 1);
    router.active_lanes = vec![4, 5, 4, 4];
    router.update_prefill_backlog(1, 64);

    let mut warm_interactive = [DpLaneBid {
        prefix_hash: session,
        content_prefixes: ContentPrefixes::EMPTY,
        estimated_pages: 32,
        interactive: true,
        owner: None,
    }];
    router.assign_batch(&mut warm_interactive);
    assert_eq!(
        warm_interactive[0].owner,
        Some(1),
        "warm interactive turn must keep its warm KV home rank instead of cold-spilling"
    );
}

#[test]
fn interactive_cold_bid_does_not_pile_onto_saturated_rank_over_tiny_1_page_prefill() {
    // Counterexample: Rank 0 is idle (active=0) with a negligible 1-page (128 tok) prefill,
    // while Rank 1..3 are saturated (active=240, prefill=0). Cold interactive arrival MUST
    // pick idle Rank 0 rather than piling onto saturated Rank 1!
    let mut wide = DpRankAssigner::new(4, 256, 4_096, 4, 64);
    wide.active_lanes = vec![0, 240, 240, 240];
    wide.update_prefill_backlog(0, 1);
    wide.update_prefill_backlog(1, 0);
    wide.update_prefill_backlog(2, 0);
    wide.update_prefill_backlog(3, 0);

    let mut bid = [DpLaneBid {
        prefix_hash: Some(0xEE01),
        content_prefixes: ContentPrefixes::EMPTY,
        estimated_pages: 2,
        interactive: true,
        owner: None,
    }];
    wide.assign_batch(&mut bid);
    assert_eq!(
        bid[0].owner,
        Some(0),
        "1-page prefill on idle rank 0 must not steer cold interactive onto 240-lane saturated rank 1"
    );
}
