//! Wide P2P hydration headroom must not count pinned Brain Anchor prefixes as
//! reclaimable VRAM: idle eviction never removes them, so an over-estimate would
//! evict unrelated idle prefixes before declining `InsufficientHeadroom`.

use super::tests::{
    make_mock_world, make_text_input, make_wide_serving, park_checkpoint_with_vram_pattern,
    PAGE_TOKENS,
};
use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
use crate::dual_mode::runtime::WidePeerHydrationDeclineReason;
use crate::serve::tests::{response_body, run_handle_request_raw};
use serde_json::json;

#[test]
fn wide_hydration_headroom_excludes_pinned_anchors_and_declines_without_churn() {
    let (world, table, backend) = make_mock_world(4);
    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);

    // Pin two 32-page Brain Anchors on rank 1 (64 pages), plus one unpinned
    // 16-page idle prefix. Raw VRAM free is 48 pages; real reclaimable
    // headroom is only 48 + 16 = 64 pages, not 48 + 64 + 16 = 128.
    let anchor_a: Vec<u32> = (0..(32 * PAGE_TOKENS) as u32)
        .map(|i| 120_000 + i)
        .collect();
    let anchor_b: Vec<u32> = (0..(32 * PAGE_TOKENS) as u32)
        .map(|i| 140_000 + i)
        .collect();
    let filler: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32)
        .map(|i| 160_000 + i)
        .collect();
    let _ = park_checkpoint_with_vram_pattern(&mut r1, &table, &backend, &anchor_a, 6, None, 0x31);
    let _ = park_checkpoint_with_vram_pattern(&mut r1, &table, &backend, &anchor_b, 7, None, 0x32);
    let _ = park_checkpoint_with_vram_pattern(&mut r1, &table, &backend, &filler, 8, None, 0x33);
    for (name, tokens) in [("anchor-a", &anchor_a), ("anchor-b", &anchor_b)] {
        let reply = run_handle_request_raw(
            &mut r1,
            "POST",
            "/v1/continuations",
            serde_json::to_vec(&json!({
                "name": name,
                "messages": [{"role": "user", "content": name}],
                "pinned": true,
                "pin_token_ids": tokens,
            }))
            .unwrap(),
            "",
        );
        assert!(
            reply.starts_with("HTTP/1.1 201 Created\r\n"),
            "pin {name} failed: {reply}"
        );
        assert_eq!(response_body(&reply)["pinned"], true);
    }
    let r1_pool = r1.kv_pool.as_ref().cloned().expect("r1 pool");
    assert_eq!(r1_pool.tier_stats().vram_free, 48);
    assert_eq!(
        r1.wide_vram_headroom_pages(&r1_pool, None),
        64,
        "pinned Brain Anchors must be excluded from reclaimable VRAM headroom"
    );

    // Rank 0 parks a 64-page prefix. A 64-page hydration needs 64 pages plus
    // policy headroom (4), which exceeds rank 1's true 64-page headroom.
    let peer: Vec<u32> = (0..(64 * PAGE_TOKENS) as u32)
        .map(|i| 180_000 + i)
        .collect();
    let _ = park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &peer, 6, None, 0x41);
    let mut prompt = peer;
    prompt.extend((0..(2 * PAGE_TOKENS) as u32).map(|i| 220_000 + i));
    let hydrated = r1.try_hydrate_wide_peer_prefix_for_input_with_policy(
        &make_text_input(prompt, None),
        &[],
        WidePeerHydrationPolicy {
            min_free_pages_headroom: 4,
            ..WidePeerHydrationPolicy::default()
        },
    );
    assert!(
        !hydrated,
        "hydration must decline before reclaiming when pinned anchors leave insufficient headroom"
    );
    assert_eq!(r1_pool.tier_stats().vram_free, 48);
    assert!(
        r1.cached.iter().any(|entry| entry.slot == 8),
        "the unpinned idle prefix must not be evicted on an InsufficientHeadroom decline"
    );
    assert!(r1.cached.iter().any(|entry| entry.slot == 6));
    assert!(r1.cached.iter().any(|entry| entry.slot == 7));
    let dm = world.dual_mode().expect("dm");
    let stats = dm.wide_peer_hydration_stats();
    assert_eq!(stats.hits, 0);
    assert_eq!(
        stats.decline_count(WidePeerHydrationDeclineReason::InsufficientHeadroom),
        1
    );
}
