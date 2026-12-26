use super::*;
use std::collections::HashSet;

fn dp4_contract() -> ParallelismContract {
    ParallelismContract {
        attention: ember_core::AttentionParallel::Dp,
        experts: ember_core::ExpertParallel::Ep,
        dp_world_size: 4,
        ep_world_size: 4,
        ep_dispatch_codec: ember_core::EpCodec::Mxfp8,
        ep_combine_codec: ember_core::EpCodec::Mxfp8,
        ep_expert_layout: ember_core::EpExpertLayout::Interleaved,
        ep_ping_pong: false,
        ep_hetero_recv_tokens: 0,
        ep_max_local_tokens: 0,
        ep_tbo_hetero_recv_tokens: 0,
        ep_prefill_tbo_min_tokens: 0,
        ep_coexec_prefill_max_tokens: 0,
        cp_prefill: None,
        cp_sharded_kv_decode: None,
        ep_shadow: None,
        ep_streaming_bar1: false,
        narrow_mode: None,
    }
}

pub(super) fn bid(prefix_hash: Option<u64>, estimated_pages: usize) -> DpLaneBid {
    DpLaneBid {
        prefix_hash,
        content_prefixes: ContentPrefixes::EMPTY,
        estimated_pages,
        interactive: false,
        owner: None,
    }
}

fn c64_router(loads: [usize; 4]) -> DpRankAssigner {
    let mut router = DpRankAssigner::new(4, 64, 100, 1, 32);
    router.active_lanes.copy_from_slice(&loads);
    // Equal owned-affinity counts: the ordinary cold tie goes to rank 0.
    router.record_affinity(42, 0);
    router.record_affinity(43, 1);
    router
}

#[test]
fn batch_preserves_last_warm_slot_in_either_arrival_order() {
    for warm_first in [false, true] {
        let mut router = c64_router([63, 63, 64, 64]);
        let mut bids = [bid(None, 1), bid(Some(42), 1)];
        if warm_first {
            bids.swap(0, 1);
        }
        router.assign_batch(&mut bids);
        let expected = if warm_first { [0, 1] } else { [1, 0] };
        assert_eq!(bids.map(|b| b.owner), expected.map(Some));
        assert_eq!(router.active_lanes, [64; 4]);
        assert_eq!(
            router.stats(),
            AssignStats {
                total_assignments: 2,
                affinity_hits: 1,
                load_balanced: 1,
                ..AssignStats::default()
            }
        );
    }
}

#[test]
fn batch_ignores_nonbinding_pin_pressure() {
    let mut router = c64_router([62, 62, 64, 64]);
    let mut bids = [bid(None, 1), bid(Some(42), 1)];
    router.assign_batch(&mut bids);
    assert_eq!(bids.map(|b| b.owner), [Some(0), Some(0)]);
    assert_eq!(router.stats().affinity_hits, 1);
}

#[test]
fn roomy_batch_matches_sequential_at_headroom_boundary() {
    let bids = [
        bid(Some(42), 1),
        bid(Some(42), 1),
        bid(Some(44), 1),
        bid(Some(43), 1),
        bid(None, 1),
        bid(Some(42), 1),
    ];
    for free_slots in [bids.len(), bids.len() + 1] {
        let setup = || {
            let mut router = DpRankAssigner::new(4, 64, 100, 0, 2);
            router.active_lanes.fill(64 - free_slots);
            router.record_affinity(42, 0);
            router.record_affinity(43, 1);
            router
        };
        let mut sequential = setup();
        let expected = bids.map(|b| sequential.assign(b.prefix_hash, b.estimated_pages));
        let mut router = setup();
        assert!(!router.needs_pin_lookahead(&bids));
        let mut actual = bids;
        router.assign_batch(&mut actual);
        assert_eq!(actual.map(|b| b.owner), expected);
        assert_eq!(router.stats(), sequential.stats());
        assert_eq!(router.active_lanes, sequential.active_lanes);
        assert_eq!(router.next_rr, sequential.next_rr);
        assert_eq!(router.affinity, sequential.affinity);
        assert_eq!(router.affinity_order, sequential.affinity_order);
        assert_eq!(router.owned_affinities, sequential.owned_affinities);
        assert_eq!(router.remaining_pins, [0; 4]);
        // One rank a slot short prevents skipping the snapshot, even
        // though the other three could each accept the entire batch.
        let mut tight = setup();
        tight.active_lanes[3] = 64 - bids.len() + 1;
        assert!(tight.needs_pin_lookahead(&bids));
    }
}

#[test]
fn singleton_and_page_constrained_batches_keep_sequential_routing() {
    let mut router = c64_router([63, 63, 64, 64]);
    let mut singleton = [bid(None, 1)];
    router.assign_batch(&mut singleton);
    assert_eq!(singleton[0].owner, Some(0));
    router.release(0);
    router.next_rr = 0;
    router.update_free_pages(0, 1);
    // Rank 1 alone can take the larger request. A lookahead tie-break on
    // the cold bid would fill it prematurely.
    let mut bids = [bid(None, 1), bid(None, 2), bid(Some(42), 1)];
    router.assign_batch(&mut bids);
    assert_eq!(bids.map(|b| b.owner), [Some(0), Some(1), None]);
}

#[test]
fn prefix_affinity_routes_multi_turn_agent_sessions_to_warm_rank() {
    let mut router = DpRankAssigner::new(4, 128, 15_000, 4, 1024);

    // First turns of 8 distinct conversations spread evenly across 4 ranks.
    let mut first_ranks = Vec::new();
    for conv in 0..8u64 {
        let r = router.assign(Some(1000 + conv), 64).unwrap();
        first_ranks.push(r);
    }
    assert_eq!(
        (0..4).map(|r| router.active_lanes(r)).collect::<Vec<_>>(),
        vec![2, 2, 2, 2]
    );
    for &r in &first_ranks {
        router.release(r);
    }

    // Subsequent turns of all 8 conversations return to their warm rank!
    for (conv, &expected) in first_ranks.iter().enumerate() {
        let got = router.assign(Some(1000 + conv as u64), 80).unwrap();
        assert_eq!(got, expected, "conversation {conv} lost prefix affinity");
        router.release(got);
    }
    assert_eq!(router.stats().affinity_hits, 8);
    assert_eq!(router.stats().skew_overrides, 0);

    // Sequential new conversations (released between turns) still spread
    // round-robin across all 4 DP ranks rather than concentrating on rank 0.
    let mut seq_ranks = Vec::new();
    for conv in 2000..2008u64 {
        let r = router.assign(Some(conv), 32).unwrap();
        seq_ranks.push(r);
        router.release(r);
    }
    assert_eq!(seq_ranks, vec![0, 1, 2, 3, 0, 1, 2, 3]);
}

#[test]
fn round_robin_skips_ranks_without_capacity_and_wraps() {
    for start in 0..4 {
        for mask in 0..16 {
            let mut router = DpRankAssigner::new(4, 1, 1, 0, 1);
            router.next_rr = start;
            for rank in 0..4 {
                router.update_free_pages(rank, usize::from(mask & (1 << rank) != 0));
            }
            let expected = (0..4)
                .map(|offset| (start + offset) % 4)
                .find(|&r| mask & (1 << r) != 0);
            assert_eq!(router.assign(None, 1), expected);
            assert_eq!(router.next_rr, expected.map_or(start, |r| (r + 1) % 4));
        }
    }
}

#[test]
fn warm_owner_skew_ignores_rank_without_required_pages() {
    let mut router = DpRankAssigner::new(4, 16, 10, 2, 64);
    router.update_free_pages(3, 9);
    assert_eq!(router.assign(Some(42), 10), Some(0));
    router.release_with_hash(0, Some(42));
    for _ in 0..9 {
        assert!(router.assign(None, 10).is_some());
    }
    assert_eq!(router.active_lanes, [3, 3, 3, 0]);

    // Loads [3, 3, 3, 0]. Rank 3 is too small; spilling to equally busy
    // rank 1 (the cold tie-break winner) cannot improve lane balance.
    assert_eq!(router.assign(Some(42), 10), Some(0));
    assert_eq!(router.stats().affinity_hits, 1);
    assert_eq!(router.stats().skew_overrides, 0);
    router.release_with_hash(0, Some(42));

    // At nine pages the idle rank is a real alternative, so skew wins.
    assert_eq!(router.assign(Some(42), 9), Some(3));
    assert_eq!(router.stats().skew_overrides, 1);
}

#[test]
fn skew_guard_spills_hot_prefix_to_sibling_rank_and_backpressures_when_full() {
    let mut router = DpRankAssigner::new(4, 3, 1000, 1, 64);
    // Pin prefix 42 to rank 0, then occupy rank 0 with unrelated traffic:
    // at active=[1,0,0,0], sequential return fits `1 <= 0 + max_skew(1)` -> rank 0;
    // at active=[2,0,0,0], `2 > 0 + max_skew(1)` -> skew override to a sibling!
    assert_eq!(router.assign(Some(42), 10), Some(0));
    router.release_with_hash(0, Some(42));
    router.active_lanes = vec![1, 0, 0, 0];
    assert_eq!(router.assign(Some(42), 10), Some(0));
    router.release_with_hash(0, Some(42));
    router.active_lanes = vec![2, 0, 0, 0];
    let spilled = router.assign(Some(42), 10).unwrap();
    assert_ne!(spilled, 0);
    assert_eq!(router.stats().skew_overrides, 1);

    // Fill remaining 9 slots across the 4 ranks (total capacity 4 * 3 = 12).
    for _ in 0..9 {
        assert!(router.assign(None, 10).is_some());
    }
    assert_eq!(router.total_active_lanes(), 12);
    // 13th concurrent request gets clean backpressure.
    assert_eq!(router.assign(None, 10), None);
    assert_eq!(router.stats().refusals, 1);
}

#[test]
fn transient_spill_preserves_warm_affinity_for_subsequent_turns() {
    let mut router = DpRankAssigner::new(4, 2, 1000, 1, 64);

    // Pin session 77 to rank 0, then release it.
    assert_eq!(router.assign(Some(77), 10), Some(0));
    router.release(0);

    // Fill rank 0 to its 2-lane cap with unrelated traffic so session 77
    // must transiently spill to a sibling rank.
    assert_eq!(router.assign(Some(101), 10), Some(1));
    assert_eq!(router.assign(Some(102), 10), Some(2));
    assert_eq!(router.assign(Some(103), 10), Some(3));
    assert_eq!(router.assign(Some(104), 10), Some(0));
    assert_eq!(router.assign(Some(105), 10), Some(1));
    router.release(1);
    router.release(1);
    assert_eq!(router.assign(Some(106), 10), Some(1));
    // Explicitly occupy rank 0's second slot so rank 0 is full (2/2).
    router.record_affinity(200, 0);
    assert_eq!(router.assign(Some(200), 10), Some(0));
    assert_eq!(router.active_lanes(0), 2);

    // Session 77 spills transiently off full rank 0.
    let spilled = router.assign(Some(77), 10).expect("sibling has capacity");
    assert_ne!(spilled, 0);
    router.release(spilled);

    // Drain rank 0 and submit session 77's next turn: it must return to
    // its original warm owner rank 0 rather than sticking on the cold spill rank.
    router.release(0);
    router.release(0);
    assert_eq!(router.assign(Some(77), 10), Some(0));
    assert_eq!(router.stats().affinity_hits, 2);
}

#[test]
fn repeated_spill_reuses_a_tied_owner_without_taking_a_later_home_slot() {
    let mut router = c64_router([63, 63, 64, 64]);
    router.record_affinity(77, 3);
    // Rank 3 is full. Ranks 0 and 1 tie; two successive turns of 77
    // should visit the same fallback despite the round-robin cursor.
    assert_eq!(router.assign(Some(77), 1), Some(0));
    router.release(0);
    assert_eq!(router.assign(Some(77), 1), Some(0));
    router.release(0);
    // When 42 needs rank 0's last slot, spill 77 elsewhere immediately.
    let mut bids = [bid(Some(77), 1), bid(Some(42), 1)];
    router.assign_batch(&mut bids);
    assert_eq!(bids.map(|b| b.owner), [Some(1), Some(0)]);
    router.release(3);
    assert_eq!(router.assign(Some(77), 1), Some(3));
}

#[test]
fn owned_affinity_tie_breaker_balances_session_partition_evenly() {
    let mut router = DpRankAssigner::new(4, 32, 15_000, 4, 1024);

    // Pre-skew pinned ownership (4 on rank 0, 2 on rank 1, 0 on ranks 2..3)
    // while all ranks are idle (`active_lanes == [0, 0, 0, 0]`).
    for id in 0..4u64 {
        router.record_affinity(1_000 + id, 0);
    }
    for id in 0..2u64 {
        router.record_affinity(2_000 + id, 1);
    }
    assert_eq!(router.owned_affinities, vec![4, 2, 0, 0]);

    // Admitting 10 fresh sequential conversations (each released before the
    // next) breaks equal-active ties by fewest owned affinities and
    // converges to an exact 4/4/4/4 partition instead of drifting via RR.
    for id in 0..10u64 {
        let r = router.assign(Some(5_000 + id), 16).unwrap();
        router.release(r);
    }
    assert_eq!(router.owned_affinities, vec![4, 4, 4, 4]);

    // Active load still takes strict precedence over owned affinity count:
    // when ranks 1..3 each hold 1 active lane and rank 0 holds 0 (even with
    // more owned affinities), the next fresh conversation lands on rank 0.
    router.record_affinity(9_000, 0);
    router.record_affinity(9_001, 0);
    assert_eq!(router.assign(Some(6_001), 16), Some(1));
    assert_eq!(router.assign(Some(6_002), 16), Some(2));
    assert_eq!(router.assign(Some(6_003), 16), Some(3));
    assert_eq!(router.assign(Some(6_004), 16), Some(0));
}

#[test]
fn unequal_boot_free_pages_do_not_collapse_idle_admissions_onto_one_rank() {
    let mut router = DpRankAssigner::new(4, 32, 107_083, 4, 16_384);
    // Reproduce a 1-page per-card boot VRAM difference (observed on 4x RTX
    // PRO 6000 where rank 0 reported 107,083 pages).
    router.update_free_pages(1, 107_084);

    // Sequential unkeyed requests also rotate evenly across all 4 cards
    // instead of piling onto the card with 1 extra boot page.
    let mut unkeyed = Vec::new();
    for _ in 0..4 {
        let r = router.assign(None, 64).unwrap();
        unkeyed.push(r);
        router.release(r);
    }
    assert_eq!(unkeyed, vec![0, 1, 2, 3]);

    // Six sequential C1 conversations (released between turns) must spread
    // across all 4 ranks rather than piling all 6 onto rank 1.
    let mut ranks = Vec::new();
    for sess in 0..6u64 {
        let r = router.assign(Some(10_000 + sess), 64).unwrap();
        ranks.push(r);
        router.release(r);
    }
    assert_eq!(ranks, vec![0, 1, 2, 3, 0, 1]);
    assert_eq!(router.owned_affinities, vec![2, 2, 1, 1]);

    // Re-entering 4 of those warm sessions concurrently at C4 must spread
    // 1 lane per GPU (`b1w8p8`) instead of stacking 4 lanes on rank 1
    // (`b4w8p32`).
    for sess in 0..4u64 {
        let r = router.assign(Some(10_000 + sess), 64).unwrap();
        assert_eq!(r, sess as usize);
    }
    assert_eq!(
        (0..4).map(|r| router.active_lanes(r)).collect::<Vec<_>>(),
        vec![1, 1, 1, 1]
    );
}

#[test]
fn kv_page_exhaustion_repins_owner_while_transient_lane_cap_preserves_it() {
    let mut router = DpRankAssigner::new(4, 2, 1_000, 1, 64);

    // Pin session 88 to rank 0, then release it.
    assert_eq!(router.assign(Some(88), 100), Some(0));
    router.release(0);

    // Exhaust rank 0's free KV pages below `estimated_pages = 100`.
    router.update_free_pages(0, 20);
    let repinned = router
        .assign(Some(88), 100)
        .expect("sibling rank has KV pages");
    assert_ne!(repinned, 0);
    router.release(repinned);

    // Even after rank 0 regains pages, session 88 stays on `repinned`
    // (which now holds its warm KV prefix from the re-prefill).
    router.update_free_pages(0, 1_000);
    assert_eq!(router.assign(Some(88), 100), Some(repinned));
    assert_eq!(router.owned_affinities[0], 0);
    assert_eq!(router.owned_affinities[repinned], 1);
}

#[test]
fn dp_page_pools_unlock_4x_disjoint_kv_pages_and_tp_stays_single_pool() {
    let tp_pools =
        DpPagePools::for_contract(ParallelismContract::tp_default(4), 1024, KvHygiene::Strict);
    assert_eq!(tp_pools.num_pools(), 1);
    assert_eq!(tp_pools.total_capacity_pages(), 1024);

    let dp_pools = DpPagePools::for_contract(dp4_contract(), 1024, KvHygiene::Strict);
    assert_eq!(dp_pools.num_pools(), 4);
    assert_eq!(dp_pools.total_capacity_pages(), 4096);

    let mut all_global = HashSet::new();
    let mut leases = Vec::new();
    for rank in 0..4 {
        let lease = dp_pools.lease(rank, 500).expect("rank lease succeeds");
        assert_eq!(lease.rank(), rank);
        assert_eq!(lease.len(), 500);
        // Local physical IDs stay in 1..1024 (strict hygiene reserves page 0).
        assert!(lease.local_pages().iter().all(|&p| (1..1024).contains(&p)));
        for g in lease.global_pages() {
            assert!(all_global.insert(g), "duplicate global page id {g}");
        }
        leases.push(lease);
    }
    assert_eq!(all_global.len(), 2000);
    // Dropping leases returns every page to its owning rank pool.
    drop(leases);
    assert_eq!(dp_pools.total_free_pages(), 4 * 1023);
}

#[test]
fn ep_step_coordinator_handles_idle_ranks_and_uneven_loads() {
    let coord = DpEpStepCoordinator::new(4, vec![16, 64, 256, 1024, 4096]);

    // All ranks idle -> no launch.
    assert_eq!(coord.plan_wave(&[0, 0, 0, 0]).unwrap(), None);

    // Uneven wave with one completely idle rank (rank 2 = 0 tokens).
    let wave = coord
        .plan_wave(&[192, 64, 0, 210])
        .unwrap()
        .expect("active wave");
    assert_eq!(wave.graph_capacity, 256);
    assert_eq!(wave.max_local_tokens, 210);
    assert_eq!(wave.total_global_tokens, 466);
    assert_eq!(wave.active_ranks, 3);
    assert_eq!(wave.idle_ranks, 1);
    for (rank, live_tokens) in [192, 64, 0, 210].into_iter().enumerate() {
        assert_eq!(
            wave.rank(rank),
            Some(RankStepPlan {
                rank,
                live_tokens,
                graph_capacity: 256,
                is_idle_participant: live_tokens == 0,
            })
        );
    }
    assert_eq!(wave.rank(4), None);

    // Single rank overflowing max prepared capacity returns an explicit error.
    assert!(coord.plan_wave(&[4097, 0, 0, 0]).is_err());
    // Wrong rank count returns an explicit error.
    assert!(coord.plan_wave(&[16, 16]).is_err());
}

#[test]
fn assign_narrow_balanced_spreads_identical_prefixes_for_zero_copy_widen() {
    let mut router = DpRankAssigner::new(4, 16, 4_096, 2, 128);
    // Simultaneous identical-prefix bursts spread strictly by `min_active`
    // (`max - min <= 1`) so zero-copy `Narrow -> Wide` flips never push one
    // rank over a captured wide batch bucket (`b16 -> b32`, `b32 -> b64`).
    let owners: Vec<usize> = (0..10)
        .map(|_| router.assign_narrow_balanced(Some(0xDEAD_BEEF), 8).unwrap())
        .collect();
    let mut counts = [0usize; 4];
    for r in owners {
        counts[r] += 1;
    }
    let min = *counts.iter().min().unwrap();
    let max = *counts.iter().max().unwrap();
    assert_eq!(min, 2);
    assert_eq!(max, 3);
    assert!(max - min <= 1);
    assert_eq!(router.total_active_lanes(), 10);

    // With `max_skew == 0`, strict `max - min <= 1` spread is preserved.
    let mut strict = DpRankAssigner::new(4, 16, 4_096, 0, 128);
    let strict_owners: Vec<usize> = (0..10)
        .map(|_| strict.assign_narrow_balanced(Some(0xDEAD_BEEF), 8).unwrap())
        .collect();
    let mut strict_counts = [0usize; 4];
    for r in strict_owners {
        strict_counts[r] += 1;
    }
    assert_eq!(*strict_counts.iter().min().unwrap(), 2);
    assert_eq!(*strict_counts.iter().max().unwrap(), 3);
}

#[test]
fn assign_narrow_balanced_honors_multi_turn_home_affinity_and_preserves_home_on_spill() {
    let mut router = DpRankAssigner::new(4, 16, 4_096, 2, 128);

    // Sequential C1 turns for one session must always return to its warm
    // owner rank instead of round-robin thrashing cold caches across ranks.
    let home = router.assign_narrow_balanced(Some(0x1111), 8).unwrap();
    router.release_with_hash(home, Some(0x1111));
    for _ in 0..8 {
        assert_eq!(router.assign_narrow_balanced(Some(0x1111), 8), Some(home));
        router.release_with_hash(home, Some(0x1111));
    }
    assert_eq!(router.stats().affinity_hits, 8);

    // Steady C4: 4 distinct sessions pin to ranks 0..4 and return to their
    // own warm home ranks regardless of arrival permutation.
    let mut homes = Vec::new();
    for sess in 0..4u64 {
        homes.push(
            router
                .assign_narrow_balanced(Some(0x2000 + sess), 8)
                .unwrap(),
        );
    }
    for (sess, &r) in homes.iter().enumerate() {
        router.release_with_hash(r, Some(0x2000 + sess as u64));
    }
    for &sess in &[3u64, 1, 0, 2] {
        assert_eq!(
            router.assign_narrow_balanced(Some(0x2000 + sess), 8),
            Some(homes[sess as usize])
        );
    }
    // Transient 1-lane and 2-lane skew stays on warm `busy_home` in Narrow
    // mode for a sequential returning session (all 4 GPUs run TP4 lockstep,
    // so 1-2 lane owner skew has zero compute cost and avoids cold
    // cross-rank hydration bounces).
    let busy_home = homes[0];
    router.release_with_hash(homes[0], Some(0x2000));
    router.release_with_hash(homes[1], Some(0x2001));
    router.active_lanes[busy_home] = 1;
    assert_eq!(
        router.assign_narrow_balanced(Some(0x2000), 8),
        Some(busy_home)
    );
    router.release_with_hash(busy_home, Some(0x2000));
    router.active_lanes[busy_home] = 2;
    assert_eq!(
        router.assign_narrow_balanced(Some(0x2000), 8),
        Some(busy_home)
    );
    router.release_with_hash(busy_home, Some(0x2000));
    // Once `active[busy_home] == min_active + 3 > narrow_skew (2)`, spill
    // cleanly to the least-loaded sibling while preserving `busy_home`.
    router.active_lanes[busy_home] = 3;
    let spilled = router
        .assign_narrow_balanced(Some(0x2000), 8)
        .expect("must spill to least-loaded sibling once skew exceeds narrow_skew");
    assert_eq!(spilled, homes[1]);
    assert!(router.stats().skew_overrides >= 1);
    for r in 0..4 {
        while router.active_lanes(r) > 0 {
            router.release(r);
        }
    }
    assert_eq!(
        router.assign_narrow_balanced(Some(0x2000), 8),
        Some(busy_home),
        "next turn must return to original warm home after transient spill"
    );
    router.release_with_hash(busy_home, Some(0x2000));

    // Batch arrival lookahead prevents a cold newcomer from stealing a rank
    // that a later warm bid in the same batch has affinity for.
    let mut bids = [
        bid(Some(0x9999), 8), // fresh cold session
        bid(Some(0x2000), 8), // warm home[0]
        bid(Some(0x2001), 8), // warm home[1]
        bid(Some(0x2002), 8), // warm home[2]
    ];
    router.assign_narrow_batch(&mut bids);
    assert_eq!(bids[0].owner, Some(homes[3]));
    assert_eq!(bids[1].owner, Some(homes[0]));
    assert_eq!(bids[2].owner, Some(homes[1]));
    assert_eq!(bids[3].owner, Some(homes[2]));
}

#[test]
fn fresh_session_balancing_rebalances_skewed_owned_affinities_under_busy_wide_load() {
    let mut router = DpRankAssigner::new(4, 64, 15_000, 8, 1024);
    // Simulate earlier Narrow/Wide phases leaving uneven session ownership
    // `[12, 8, 4, 8]` while all 4 ranks are busy (`active = [8, 9, 9, 9]`).
    for i in 0..12u64 {
        router.record_affinity(100 + i, 0);
    }
    for i in 0..8u64 {
        router.record_affinity(200 + i, 1);
    }
    for i in 0..4u64 {
        router.record_affinity(300 + i, 2);
    }
    for i in 0..8u64 {
        router.record_affinity(400 + i, 3);
    }
    router.active_lanes = vec![8, 9, 9, 9];
    // Rank 0 has `min_active = 8`, but rank 2 is within `min_active + 1` (9)
    // with only 4 owned sessions vs 12 on rank 0: a fresh keyed conversation
    // must land on under-owned rank 2 rather than worsening rank 0's skew.
    let assigned = router.assign(Some(9_001), 16).unwrap();
    assert_eq!(assigned, 2);
    assert_eq!(router.owned_affinities[2], 5);

    // Once rank 2 exceeds `min_active + 1` (`active = [8, 9, 10, 9]`), active
    // load cap protects rank 2 from piling up past `min_active + 1`!
    let next = router.assign(Some(9_002), 16).unwrap();
    assert_ne!(next, 2);
}

pub(super) fn assert_router_invariants(router: &DpRankAssigner) {
    assert_eq!(
        router.owned_affinities.iter().sum::<usize>(),
        router.affinity.len(),
        "owned_affinities sum must match affinity map len"
    );
    let mut expected_owned = vec![0usize; router.world_size];
    let mut expected_recent = vec![0usize; router.world_size];
    for entry in router.affinity.values() {
        assert!(entry.home < router.world_size);
        assert!(entry.last_spill < router.world_size);
        expected_owned[entry.home] += 1;
        if entry.in_recent {
            expected_recent[entry.home] += 1;
        }
    }
    assert_eq!(router.owned_affinities, expected_owned);
    assert_eq!(router.recent_owned, expected_recent);
    assert!(
        router.recent_order.len() <= router.recency_window,
        "recent_order {} exceeded recency_window {}",
        router.recent_order.len(),
        router.recency_window
    );
    assert_eq!(
        router.stats.total_assignments,
        router.stats.affinity_hits + router.stats.load_balanced
    );
    assert!(router.stats.secondary_affinity_hits <= router.stats.affinity_hits);
    assert!(router.remaining_pins.iter().all(|&p| p == 0));
    assert!(router.active_by_hash.values().all(|&c| c > 0));
    assert!(
        router.active_by_hash.values().sum::<usize>() <= router.total_active_lanes(),
        "active_by_hash sum exceeded total_active_lanes"
    );
    let mut expected_cold = vec![0usize; router.world_size];
    for &(rank, pages) in router.active_cold_by_hash.values() {
        assert!(rank < router.world_size);
        assert!(pages > 0);
        expected_cold[rank] += pages;
    }
    for (rank, fifo) in router.unkeyed_cold_fifo.iter().enumerate() {
        for &pages in fifo {
            expected_cold[rank] += pages;
        }
    }
    assert_eq!(
        router.active_cold_pages, expected_cold,
        "active_cold_pages must match active_cold_by_hash + unkeyed_cold_fifo per-rank sum"
    );
}

#[test]
fn fresh_keyed_session_never_crosses_wide_batch_bucket_when_sibling_has_room() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128, 256, 0]);
    assert_eq!(
        router.wide_batch_buckets(),
        &[1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]
    );
    // Rank 0 owns fewer sessions than rank 2, so legacy `min_active + 1`
    // fresh balancing would place a brand-new cold session onto rank 0
    // (`64 -> 65`), pushing the entire 4-GPU lockstep wave from B=64 into
    // B=96 even though rank 2 has a free slot inside B=64.
    for i in 0..82u64 {
        router.record_affinity(1000 + i, 2);
    }
    for i in 0..70u64 {
        router.record_affinity(2000 + i, 0);
    }
    router.active_lanes = vec![64, 64, 63, 64];
    assert_eq!(router.assign(Some(99_999), 64), Some(2));
    assert_eq!(router.active_lanes, vec![64, 64, 64, 64]);
    assert_router_invariants(&router);
}

#[test]
fn fresh_session_balancing_resists_thinking_warm_sessions_and_aged_dead_keys() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]);
    // Seed 400 ancient dead sessions on rank 0, then age them past
    // `recency_window` with balanced activity across the live C128 pool.
    for i in 0..400u64 {
        router.record_affinity(100_000 + i, 0);
    }
    for i in 0..128u64 {
        router.record_affinity(i, (i % 4) as usize);
    }
    for round in 0..36u64 {
        for i in 0..128u64 {
            let r = router.assign(Some(i), 32).unwrap();
            assert_eq!(r, (i % 4) as usize, "round {round}");
            router.release(r);
        }
    }
    assert_eq!(
        router.recent_owned,
        vec![32, 32, 32, 32],
        "aged-out dead keys on rank 0 must expire from recent_owned"
    );
    assert_eq!(router.owned_affinities, vec![432, 32, 32, 32]);

    // Simulate 64 warm sessions active with transient think-gap skew
    // `[20, 16, 16, 12]` while the complementary 64 warm sessions
    // (`[12, 16, 16, 20]`) pause between turns. Admit 128 fresh sessions,
    // then resume the 64 thinking warm sessions.
    let mut thinking = Vec::new();
    let active_counts = [20usize, 16, 16, 12];
    let mut taken = [0usize; 4];
    for i in 0..128u64 {
        let home = (i % 4) as usize;
        if taken[home] < active_counts[home] {
            assert_eq!(router.assign(Some(i), 32), Some(home));
            taken[home] += 1;
        } else {
            thinking.push(i);
        }
    }
    for i in 0..128u64 {
        router.assign(Some(50_000 + i), 32).unwrap();
    }
    for i in thinking {
        router.assign(Some(i), 32).unwrap();
    }
    assert_eq!(
        router.active_lanes,
        vec![64, 64, 64, 64],
        "fresh placements must stay balanced [64; 4] despite dead keys and thinking skew"
    );
    assert_eq!(router.stats().skew_overrides, 0);
    assert_router_invariants(&router);
}

#[test]
fn batch_lookahead_preserves_last_sub_bucket_slot_for_later_warm_bid() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 16, 1024);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]);
    router.record_affinity(42, 0);
    router.record_affinity(43, 1);
    router.active_lanes = vec![63, 63, 63, 63];

    // Even though `max_lanes_per_rank = 128` has 65 hard slots left, the
    // target bucket for `252 + 4 = 256` is `64`: the two cold bids must
    // yield ranks 0 and 1 so warm bids 42 and 43 stay inside B=64.
    let mut bids = [
        bid(Some(900), 16),
        bid(None, 16),
        bid(Some(42), 16),
        bid(Some(43), 16),
    ];
    assert!(router.needs_pin_lookahead(&bids));
    router.assign_batch(&mut bids);
    assert_eq!(bids[2].owner, Some(0));
    assert_eq!(bids[3].owner, Some(1));
    assert_eq!(router.active_lanes, vec![64, 64, 64, 64]);
    assert_eq!(router.stats().affinity_hits, 2);
    assert_router_invariants(&router);
}

#[test]
fn secondary_warm_rank_avoids_bucket_crossing_and_third_rank_cold_spill() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 16, 1024);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]);
    router.record_affinity(77, 0);
    // Trigger one skew spill from rank 0 onto rank 1 so `last_spill = 1`.
    router.active_lanes = vec![80, 60, 62, 62];
    assert_eq!(router.assign(Some(77), 16), Some(1));
    assert_eq!(router.stats().skew_overrides, 1);
    assert_eq!(router.stats().secondary_affinity_hits, 0);
    router.release_with_hash(1, Some(77));

    // 1. Another skew override while rank 2 is 1 lane lighter than warm
    // secondary rank 1 must reuse warm rank 1 instead of cold-spilling to 2.
    router.active_lanes = vec![80, 61, 60, 62];
    assert_eq!(router.assign(Some(77), 16), Some(1));
    assert_eq!(router.stats().skew_overrides, 2);
    assert_eq!(router.stats().secondary_affinity_hits, 1);
    router.release_with_hash(1, Some(77));

    // 2. Zero-cold-miss bucket redirect: rank 0 is at B=64 (within skew),
    // rank 1 (`last_spill`) is strictly below 64 -> redirects to rank 1
    // without widening to B=96 and without counting a skew override.
    router.active_lanes = vec![64, 63, 62, 63];
    assert_eq!(router.assign(Some(77), 16), Some(1));
    assert_eq!(router.stats().skew_overrides, 2);
    assert_eq!(router.stats().secondary_affinity_hits, 2);
    // 3rd consecutive non-home assignment promotes `home` to 1, keeping 0 as `last_spill`.
    assert_eq!(router.stats().home_rebalances, 1);
    assert_eq!(router.affinity.get(&77).unwrap().home, 1);
    assert_eq!(router.affinity.get(&77).unwrap().last_spill, 0);
    assert_router_invariants(&router);
}

#[test]
fn structural_skew_rebalances_home_while_balanced_transient_burst_keeps_home() {
    // Balanced ownership (`[4, 4, 4, 4]`): a single transient burst spill
    // preserves `home = 0`.
    let mut balanced = DpRankAssigner::new(4, 16, 10_000, 2, 128);
    for i in 0..16u64 {
        balanced.record_affinity(i, (i % 4) as usize);
    }
    balanced.active_lanes = vec![16, 4, 4, 4];
    let spilled = balanced.assign(Some(0), 8).unwrap();
    assert_ne!(spilled, 0);
    assert_eq!(balanced.stats().home_rebalances, 0);
    assert_eq!(balanced.affinity.get(&0).unwrap().home, 0);
    assert_eq!(balanced.affinity.get(&0).unwrap().last_spill, spilled);
    balanced.release_with_hash(spilled, Some(0));
    balanced.active_lanes = vec![0, 0, 0, 0];
    assert_eq!(balanced.assign(Some(0), 8), Some(0));
    assert_router_invariants(&balanced);

    // Structurally skewed ownership (`[10, 2, 2, 2]`): spilling off rank 0
    // immediately rebalances `home` to the lighter rank and retains rank 0
    // as `last_spill`.
    let mut skewed = DpRankAssigner::new(4, 16, 10_000, 2, 128);
    for i in 0..10u64 {
        skewed.record_affinity(100 + i, 0);
    }
    for r in 1..4usize {
        for j in 0..2u64 {
            skewed.record_affinity((r as u64) * 1000 + j, r);
        }
    }
    skewed.active_lanes = vec![16, 4, 4, 4];
    let dest = skewed.assign(Some(100), 8).unwrap();
    assert_ne!(dest, 0);
    assert_eq!(skewed.stats().home_rebalances, 1);
    assert_eq!(skewed.affinity.get(&100).unwrap().home, dest);
    assert_eq!(skewed.affinity.get(&100).unwrap().last_spill, 0);
    assert_eq!(skewed.owned_affinities[0], 9);
    assert_eq!(skewed.owned_affinities[dest], 3);
    assert_router_invariants(&skewed);
}

#[test]
fn randomized_stress_preserves_all_router_accounting_invariants() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for (max_skew, cap, with_buckets) in [(0, 32, false), (4, 96, true), (16, 256, true)] {
        let mut router = DpRankAssigner::new(4, 32, 200, max_skew, cap);
        if with_buckets {
            router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32]);
        }
        let mut leased = Vec::new();
        for step in 0..2_000u64 {
            let op = next_u64() % 10;
            match op {
                0..=3 => {
                    let key = (next_u64() % 5 != 0).then(|| next_u64() % 180);
                    let pages = (next_u64() % 25 + 1) as usize;
                    if let Some(r) = router.assign(key, pages) {
                        leased.push((r, key));
                    }
                }
                4 => {
                    let n = (next_u64() % 5 + 1) as usize;
                    let mut bids: Vec<_> = (0..n)
                        .map(|_| {
                            let key = (next_u64() % 4 != 0).then(|| next_u64() % 180);
                            bid(key, (next_u64() % 20 + 1) as usize)
                        })
                        .collect();
                    if step % 2 == 0 {
                        router.assign_batch(&mut bids);
                    } else {
                        router.assign_narrow_batch(&mut bids);
                    }
                    for b in bids {
                        if let Some(r) = b.owner {
                            leased.push((r, b.prefix_hash));
                        }
                    }
                }
                5 => {
                    let key = (next_u64() % 4 != 0).then(|| next_u64() % 180);
                    if let Some(r) = router.assign_narrow_balanced(key, 10) {
                        leased.push((r, key));
                    }
                }
                6 => {
                    router.record_affinity(next_u64() % 180, (next_u64() % 4) as usize);
                }
                7 => {
                    let rank = (next_u64() % 4) as usize;
                    let pages = if next_u64() % 8 == 0 { 5 } else { 200 };
                    router.update_free_pages(rank, pages);
                }
                _ => {
                    if !leased.is_empty() {
                        let idx = (next_u64() as usize) % leased.len();
                        let (r, key) = leased.swap_remove(idx);
                        router.release_with_hash(r, key);
                    }
                }
            }
            if leased.len() > 110 {
                for _ in 0..20 {
                    let idx = (next_u64() as usize) % leased.len();
                    let (r, key) = leased.swap_remove(idx);
                    router.release_with_hash(r, key);
                }
            }
            if step % 25 == 0 {
                assert_router_invariants(&router);
            }
        }
        for (r, key) in leased {
            router.release_with_hash(r, key);
        }
        assert_eq!(router.total_active_lanes(), 0);
        assert!(router.active_by_hash.is_empty());
        assert_router_invariants(&router);
    }
}

#[test]
fn affinity_slack_keeps_returning_warm_session_on_full_home_while_cold_uses_peer() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 32, 16_384);
    router.set_affinity_slack(8);
    router.record_affinity(42, 0);
    router.active_lanes = vec![128, 127, 127, 127];

    // Wave start (`allow_slack = false`) strictly obeys `max_lanes_per_rank`:
    // spills to a `< 128` peer instead of exceeding 128 on `StartWave`.
    let mut strict = DpRankAssigner::new(4, 128, 80_000, 32, 16_384);
    strict.set_affinity_slack(8);
    strict.record_affinity(42, 0);
    strict.active_lanes = vec![128, 127, 127, 127];
    assert_ne!(strict.assign_with_slack(Some(42), 16, false), Some(0));

    // Continuous epoch (`allow_slack = true`) keeps the returning warm
    // session on rank 0 (`128 -> 129 <= 128 + 8`) with zero cold spill.
    assert_eq!(router.assign_with_slack(Some(42), 16, true), Some(0));
    assert_eq!(router.active_lanes[0], 129);
    assert_eq!(router.stats().affinity_hits, 1);
    assert_eq!(router.stats().load_balanced, 0);

    // Brand-new cold session (`affinity = None`) never uses affinity slack
    // and lands on a `< 128` peer rank.
    let cold = router.assign_with_slack(Some(999), 16, true).unwrap();
    assert_ne!(cold, 0);
    assert!(router.active_lanes[cold] <= 128);

    // Once rank 0 fills its entire slack (`128 + 8 = 136`), a returning
    // session falls back cleanly to a `< 128` peer instead of refusing.
    router.active_lanes = vec![136, 127, 127, 127];
    let spilled = router.assign_with_slack(Some(42), 16, true).unwrap();
    assert_ne!(spilled, 0);
    assert_router_invariants(&router);
}

#[test]
fn bucket_redirect_does_not_ping_pong_to_stale_secondary_after_home_return() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 32, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]);
    router.record_affinity(77, 0);

    // Force one spill onto rank 1 so `last_spill = 1`.
    router.active_lanes = vec![100, 60, 62, 62];
    assert_eq!(router.assign(Some(77), 16), Some(1));
    router.release_with_hash(1, Some(77));

    // Next turn returns to `home = 0`, resetting `spill_streak = 0` so rank 0
    // now holds the latest turn and `last_spill = 1` is stale.
    router.active_lanes = vec![60, 60, 60, 60];
    assert_eq!(router.assign(Some(77), 16), Some(0));
    router.release_with_hash(0, Some(77));

    // Now `home = 0` sits at `target_bucket = 64` while stale `alt = 1` is at 63.
    // Because `spill_streak == 0`, the router MUST stay on fresh `home = 0`
    // instead of ping-ponging back to stale `alt = 1`.
    router.active_lanes = vec![64, 63, 62, 63];
    assert_eq!(router.assign(Some(77), 16), Some(0));
    assert_eq!(router.stats().secondary_affinity_hits, 0);
    assert_router_invariants(&router);
}

#[test]
fn structural_gap_scales_with_rank_width_so_wide_c512_noise_keeps_home() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 32, 16_384);
    // 164 sessions on rank 0 vs 160 on ranks 1..3 (gap = 4 < 128/8 = 16).
    for i in 0..164u64 {
        router.record_affinity(i, 0);
    }
    for r in 1..4usize {
        for j in 0..160u64 {
            router.record_affinity((r as u64) * 10_000 + j, r);
        }
    }
    router.active_lanes = vec![128, 120, 120, 120];
    let dest = router.assign(Some(0), 16).unwrap();
    assert_ne!(dest, 0);
    // A 4-session noise gap at C512 must NOT permanently re-home the session.
    assert_eq!(router.stats().home_rebalances, 0);
    assert_eq!(router.affinity.get(&0).unwrap().home, 0);
    assert_router_invariants(&router);
}

#[test]
fn assign_narrow_fresh_burst_avoids_crossing_wide_batch_bucket_under_recent_skew() {
    let mut router = DpRankAssigner::new(4, 128, 80_000, 32, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128]);
    // Skew historical `recent_owned` onto ranks 1..3 so rank 0 looks cold.
    for r in 1..4usize {
        for j in 0..30u64 {
            router.record_affinity((r as u64) * 1_000 + j, r);
        }
    }
    // A 64-session fresh burst landing while still on the narrow assigner
    // must finish evenly at `[16, 16, 16, 16]` instead of placing a 17th
    // lane onto rank 0 and widening the first lockstep Wide bucket to `b24`.
    for i in 0..64u64 {
        let _ = router
            .assign_narrow_balanced(Some(100_000 + i), 8)
            .expect("fresh session must be admitted");
        let total = i as usize + 1;
        let expected_cap = [1, 2, 4, 6, 8, 12, 16]
            .into_iter()
            .find(|&b| b >= total.div_ceil(4))
            .unwrap();
        let peak = (0..4).map(|r| router.active_lanes(r)).max().unwrap();
        assert!(
            peak <= expected_cap,
            "total={total}: peak {peak} exceeded target bucket {expected_cap} ({:?})",
            router.active_lanes
        );
    }
    assert_eq!(router.active_lanes, vec![16, 16, 16, 16]);
    assert_router_invariants(&router);
}

#[test]
fn identical_prefix_burst_c2_to_c512_balances_evenly_and_never_uses_affinity_slack() {
    let mut router = DpRankAssigner::new(4, 128, 78_344, 32, 16_384);
    router.set_affinity_slack(8);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128]);
    let hash = Some(0xC512_BEEFu64);

    // C=1 pins home on rank 0 (or whichever rank starts), then drains.
    let home = router.assign_narrow_balanced(hash, 1).unwrap();
    router.release_with_hash(home, hash);

    // Simulate community-bench cells C2, C4, C8, C16, C32 (Narrow) and
    // C64, C100, C128, C256, C512 (wave 1 arrives while Narrow, subsequent
    // 64-request waves arrive in Wide continuous mode with allow_slack=true).
    for &(c, narrow_only) in &[
        (2usize, true),
        (4, true),
        (8, true),
        (16, true),
        (32, true),
        (64, false),
        (100, false),
        (128, false),
        (256, false),
        (512, false),
    ] {
        let mut leased = Vec::with_capacity(c);
        let mut remaining = c;
        let mut wave_idx = 0usize;
        while remaining > 0 {
            let batch_len = remaining.min(64);
            let mut bids: Vec<_> = (0..batch_len).map(|_| bid(hash, 1)).collect();
            if narrow_only || wave_idx == 0 {
                router.assign_narrow_batch(&mut bids);
            } else {
                router.assign_batch_with_slack(&mut bids, true);
            }
            for b in bids {
                let r = b.owner.expect("burst bid within fleet capacity must admit");
                leased.push(r);
            }
            remaining -= batch_len;
            wave_idx += 1;
        }
        let min = (0..4).map(|r| router.active_lanes(r)).min().unwrap();
        let max = (0..4).map(|r| router.active_lanes(r)).max().unwrap();
        assert!(
            max - min <= 1,
            "C={c}: unbalanced same-prefix burst {:?}",
            router.active_lanes
        );
        assert!(
            max <= 128,
            "C={c}: burst overflowed max_lanes_per_rank via affinity_slack: {:?}",
            router.active_lanes
        );
        if c.is_multiple_of(4) {
            assert_eq!(
                router.active_lanes,
                vec![c / 4; 4],
                "C={c}: expected exact even split"
            );
        }
        assert_eq!(router.total_active_lanes(), c);
        assert_router_invariants(&router);
        for r in leased {
            router.release_with_hash(r, hash);
        }
        assert_eq!(router.total_active_lanes(), 0);
        assert!(router.active_by_hash.is_empty());
    }
    assert_eq!(router.stats().refusals, 0);
}

#[test]
fn same_prefix_batch_never_overflows_full_home_via_affinity_slack_when_sibling_has_room() {
    let mut router = DpRankAssigner::new(4, 128, 78_344, 32, 16_384);
    router.set_affinity_slack(8);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128]);
    let hash = Some(0xABCD_1234u64);
    router.record_affinity(0xABCD_1234, 3);
    router.active_lanes = vec![120, 120, 120, 128];

    // Even when `active_by_hash[hash] == 0` at entry, a 22-request
    // same-prefix batch must NOT use `affinity_slack` to queue onto full
    // rank 3 while ranks 0..2 have 24 open slots.
    let mut bids: Vec<_> = (0..22).map(|_| bid(hash, 1)).collect();
    router.assign_batch_with_slack(&mut bids, true);
    assert!(bids.iter().all(|b| b.owner.is_some()));
    assert_eq!(router.active_lanes[3], 128);
    assert_eq!(router.total_active_lanes(), 510);
    assert_router_invariants(&router);
}

#[test]
fn concurrent_duplicate_prefers_already_warmed_ranks_on_equal_load() {
    let mut router = DpRankAssigner::new(4, 128, 78_344, 32, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128]);
    let hash = Some(0x7777u64);

    // Warm rank 3 (home) and rank 1 via a 2-way burst, then drain.
    router.record_affinity(0x7777, 3);
    router.next_rr = 1;
    let mut warm_bids = [bid(hash, 1), bid(hash, 1)];
    router.assign_batch(&mut warm_bids);
    assert_eq!(warm_bids[0].owner, Some(3));
    assert_eq!(warm_bids[1].owner, Some(1));
    router.release_with_hash(3, hash);
    router.release_with_hash(1, hash);

    // Next 2-way burst with `next_rr = 0` (cold) must still pick warm
    // ranks 3 and 1 over cold ranks 0 and 2 on equal `min_active = 0`.
    router.next_rr = 0;
    let mut bids = [bid(hash, 1), bid(hash, 1)];
    router.assign_batch(&mut bids);
    assert_eq!(bids[0].owner, Some(3));
    assert_eq!(bids[1].owner, Some(1));
    assert_router_invariants(&router);
}

#[test]
fn returning_turn_racing_prior_lease_release_keeps_warm_home() {
    let mut router = DpRankAssigner::new(4, 16, 78_344, 32, 16_384);
    let hash = Some(0x5E55_CAFE_u64);

    // Turn 1 pins home on rank 3 and has not yet released its proxy lease
    // when the client fires Turn 2 (`active_by_hash == 1`, `!batch_dup`).
    router.record_affinity(0x5E55_CAFE, 3);
    assert_eq!(router.assign(hash, 16), Some(3));
    assert_eq!(router.active_lanes, vec![0, 0, 0, 1]);

    // Turn 2 must still stay on warm rank 3 instead of cold-spilling to an
    // idle peer rank.
    assert_eq!(router.assign(hash, 16), Some(3));
    assert_eq!(router.active_lanes, vec![0, 0, 0, 2]);
    assert_eq!(router.stats().affinity_hits, 2);

    // A third concurrent copy (`active_by_hash == 2`) is a genuine burst
    // and spreads onto a `min_active = 0` peer rank.
    let third = router.assign(hash, 16).unwrap();
    assert_ne!(third, 3);
    assert_eq!(router.active_lanes[third], 1);
    router.release_with_hash(3, hash);
    router.release_with_hash(3, hash);
    router.release_with_hash(third, hash);
    assert_router_invariants(&router);
}

#[test]
fn sequential_returning_session_retains_full_affinity_slack_and_skew() {
    let mut router = DpRankAssigner::new(4, 128, 78_344, 32, 16_384);
    router.set_affinity_slack(8);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128]);
    let hash = Some(0x05E5_5101_u64);

    let home = router.assign(hash, 16).unwrap();
    router.release_with_hash(home, hash);

    // Load `home` to 128 while peers sit at 120; because `hash` released
    // its prior turn (`active_by_hash == 0`), its next turn still gets
    // continuous `affinity_slack` on `home` (`128 -> 129`).
    router.active_lanes = vec![120; 4];
    router.active_lanes[home] = 128;
    assert_eq!(router.assign_with_slack(hash, 16, true), Some(home));
    assert_eq!(router.active_lanes[home], 129);
    assert_eq!(router.stats().affinity_hits, 1);
    router.release_with_hash(home, hash);
    assert_router_invariants(&router);
}

#[test]
fn heavy_cold_churn_arrivals_spread_by_active_cold_prefill_pages_and_release_cleanly() {
    let mut router = DpRankAssigner::new(4, 256, 90_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);

    // Seed 64 warm active lanes per rank (C256 steady state) with a small
    // `recent_owned` deficit on rank 0 (simulating 2 retired warm sessions).
    for r in 0..4usize {
        let owned = if r == 0 { 62u64 } else { 64u64 };
        for i in 0..owned {
            let h = 10_000 + (r as u64) * 1_000 + i;
            router.record_affinity(h, r);
        }
    }
    router.active_lanes = vec![64, 64, 64, 64];

    // Arrival 1: a massive 44k-token cold prompt (~345 pages) lands on
    // rank 0 (lowest `recent_owned`).
    let r0 = router.assign(Some(90_001), 345).unwrap();
    assert_eq!(r0, 0);
    assert_eq!(router.active_cold_pages, vec![345, 0, 0, 0]);

    // Arrivals 2..4: three 14k-token cold prompts (~110 pages each) MUST
    // avoid cold-overloaded rank 0 (345 >= 0 + 64) even though rank 0
    // still has fewer `recent_owned` (63 vs 64)!
    let r1 = router.assign(Some(90_002), 110).unwrap();
    let r2 = router.assign(Some(90_003), 110).unwrap();
    let r3 = router.assign(Some(90_004), 110).unwrap();
    assert_ne!(r1, 0);
    assert_ne!(r2, 0);
    assert_ne!(r3, 0);
    let mut peers = [r1, r2, r3];
    peers.sort_unstable();
    assert_eq!(peers, [1, 2, 3]);
    assert_eq!(router.active_cold_pages, vec![345, 110, 110, 110]);

    // Arrival 5 (18k tokens = 140 pages): rank 0 still sits +235 pages
    // above peers (345 vs 110 >= 64 skew threshold), so it also routes to
    // a lighter peer rather than stacking a second cold prompt onto rank 0.
    let r4 = router.assign(Some(90_005), 140).unwrap();
    assert_ne!(r4, 0);
    assert_router_invariants(&router);

    // Once arrival 1 finishes Turn 0 (`release_with_hash`), rank 0's cold
    // prefill pages return to 0 and it is immediately eligible again.
    router.release_with_hash(r0, Some(90_001));
    assert_eq!(router.active_cold_pages[0], 0);
    assert_eq!(router.assign(Some(90_006), 140), Some(0));
    assert_router_invariants(&router);

    // Returning Turn 1 of arrival 2 (even if released without hash) clears
    // its Turn-0 cold entry cleanly.
    router.release(r1);
    assert_eq!(router.assign(Some(90_002), 110), Some(r1));
    assert!(!router.active_cold_by_hash.contains_key(&90_002));
    assert_router_invariants(&router);

    // Bounded `COLD_PREFILL_MAX_RECENT_SLACK`: if all peers already exceed
    // rank 0's `recent_owned` by more than `COLD_PREFILL_MAX_RECENT_SLACK`,
    // long-term warm ownership balance caps further diversion even while
    // rank 0 holds heavy active cold pages.
    let mut bounded = DpRankAssigner::new(4, 256, 90_000, 16, 16_384);
    bounded.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);
    for r in 0..4usize {
        let owned = if r == 0 { 60u64 } else { 64u64 };
        for i in 0..owned {
            bounded.record_affinity(20_000 + (r as u64) * 1_000 + i, r);
        }
    }
    bounded.active_lanes = vec![64, 64, 64, 64];
    assert_eq!(bounded.assign(Some(91_001), 345), Some(0));
    // Now rank 0 has recent_owned=61 and peers have 64 (excess 3 > slack 2).
    assert_eq!(bounded.assign(Some(91_002), 110), Some(0));
    assert_router_invariants(&bounded);
}

#[test]
fn kv_headroom_and_90pct_watermark_steer_cold_arrivals_without_breaking_warm_affinity() {
    // Reproduces live battle208 C1024 Rank 3 KV skew (69,958 cap, 1,170 free = 98.3% used
    // vs Ranks 0..2 with 10,000..14,000 free pages) while keeping `free_pages` reclaimable.
    let mut router = DpRankAssigner::new(4, 256, 70_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);
    for r in 0..4usize {
        router.set_kv_capacity(r, 70_000);
        // Rank 3 holds fewer *sessions* (58 vs 64) because its sessions have longer prompts.
        let owned = if r == 3 { 58u64 } else { 64u64 };
        for i in 0..owned {
            router.record_affinity(50_000 + (r as u64) * 1_000 + i, r);
        }
    }
    router.active_lanes = vec![64, 64, 64, 64];

    // 1. Small per-card boot jitter (< 2,048 pages, none tight) stays invisible:
    //    rank 3 (lowest recent_owned = 58) still wins.
    router.update_kv_headroom(0, 69_977, 70_000);
    router.update_kv_headroom(1, 69_970, 70_000);
    router.update_kv_headroom(2, 69_965, 70_000);
    router.update_kv_headroom(3, 69_958, 70_000);
    assert!(!router.is_kv_tight(3));
    assert_eq!(router.assign(Some(80_001), 140), Some(3));
    router.release_with_hash(3, Some(80_001));

    // 2. Once Rank 3 crosses the 90% KV watermark (1,170 / 70,000 free) while
    //    Rank 1 has 14,000 free and Ranks 0/2 have 10,000 free, brand-new cold
    //    arrivals steer to highest-headroom non-tight Rank 1 instead of Rank 3,
    //    even though Rank 3 has lower `recent_owned`.
    router.update_kv_headroom(0, 10_000, 70_000);
    router.update_kv_headroom(1, 14_000, 70_000);
    router.update_kv_headroom(2, 10_000, 70_000);
    router.update_kv_headroom(3, 1_170, 70_000);
    assert!(router.is_kv_tight(3));
    assert!(!router.is_kv_tight(1));
    assert_eq!(router.assign(Some(80_002), 140), Some(1));
    router.release_with_hash(1, Some(80_002));

    // 3. Returning warm sessions pinned to Rank 3 STILL hit Rank 3 with zero
    //    refusals or cold spills (`free_pages` reclaimable capacity is unchanged).
    let warm_on_r3 = Some(50_000 + 3 * 1_000);
    let hits_before = router.stats().affinity_hits;
    assert_eq!(router.assign(warm_on_r3, 140), Some(3));
    assert_eq!(router.stats().affinity_hits, hits_before + 1);
    router.release_with_hash(3, warm_on_r3);

    // 4. Healthy non-pressured pool (>= 20% free on every rank) keeps KV-headroom
    //    bucketing inert: even with a 10,000-page spread, lowest `recent_owned`
    //    Rank 3 still wins.
    router.update_kv_headroom(0, 20_000, 70_000);
    router.update_kv_headroom(1, 20_000, 70_000);
    router.update_kv_headroom(2, 30_000, 70_000);
    router.update_kv_headroom(3, 20_000, 70_000);
    assert!(!router.is_kv_pressured(0));
    assert_eq!(router.assign(Some(80_003), 140), Some(3));
    router.release_with_hash(3, Some(80_003));

    // 5. Pressured non-tight pool (< 20% free on some rank) with balanced
    //    `recent_owned`: coarse headroom bucket steering picks Rank 2 (14,500
    //    vs 8,000 free), while a concurrent second cold arrival still spreads
    //    off cold-overloaded Rank 2 (`cold_overloaded` stays ahead of `kv_bucket`).
    let mut pressured = DpRankAssigner::new(4, 256, 70_000, 16, 16_384);
    pressured.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);
    for r in 0..4usize {
        pressured.set_kv_capacity(r, 70_000);
        for i in 0..64u64 {
            pressured.record_affinity(60_000 + (r as u64) * 1_000 + i, r);
        }
    }
    pressured.active_lanes = vec![64, 64, 64, 64];
    pressured.update_kv_headroom(0, 8_000, 70_000);
    pressured.update_kv_headroom(1, 8_000, 70_000);
    pressured.update_kv_headroom(2, 14_500, 70_000);
    pressured.update_kv_headroom(3, 8_000, 70_000);
    assert!(pressured.is_kv_pressured(0));
    assert!(!pressured.is_kv_tight(0));
    assert_eq!(pressured.assign(Some(80_004), 140), Some(2));
    // Concurrent second cold arrival spreads off Rank 2 (cold_overloaded).
    let second = pressured.assign(Some(80_005), 140).unwrap();
    assert_ne!(second, 2);
    pressured.release_with_hash(2, Some(80_004));
    pressured.release_with_hash(second, Some(80_005));
    assert_router_invariants(&pressured);
    assert_router_invariants(&router);
}

#[test]
fn assign_narrow_honors_kv_headroom_and_90pct_watermark_without_breaking_affinity() {
    let mut router = DpRankAssigner::new(4, 256, 70_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);
    for r in 0..4usize {
        router.set_kv_capacity(r, 70_000);
        let owned = if r == 3 { 4u64 } else { 8u64 };
        for i in 0..owned {
            router.record_affinity(90_000 + (r as u64) * 1_000 + i, r);
        }
    }
    router.active_lanes = vec![2, 2, 2, 2];

    // 1. Healthy non-pressured pool (>= 20% free on all ranks): KV bucketing stays
    //    inert in `assign_narrow_inner`, so lowest `recent_owned` Rank 3 wins.
    for r in 0..4 {
        router.update_kv_headroom(r, if r == 1 { 40_000 } else { 20_000 }, 70_000);
    }
    assert_eq!(router.assign_narrow_balanced(Some(99_001), 140), Some(3));
    router.release_with_hash(3, Some(99_001));

    // 2. Once Rank 3 crosses < 10% KV watermark (1,200 / 70,000) while Rank 1 has
    //    14,500 free and Ranks 0/2 have 9,000 free, narrow cold arrivals steer to
    //    non-tight, highest-headroom Rank 1 instead of Rank 3.
    router.update_kv_headroom(0, 9_000, 70_000);
    router.update_kv_headroom(1, 14_500, 70_000);
    router.update_kv_headroom(2, 9_000, 70_000);
    router.update_kv_headroom(3, 1_200, 70_000);
    assert!(router.is_kv_tight(3));
    assert_eq!(router.assign_narrow_balanced(Some(99_002), 140), Some(1));
    router.release_with_hash(1, Some(99_002));

    // 3. Returning warm sessions pinned to Rank 3 still hit Rank 3 via affinity.
    let warm_r3 = Some(90_000 + 3 * 1_000);
    let hits_before = router.stats().affinity_hits;
    assert_eq!(router.assign_narrow_balanced(warm_r3, 140), Some(3));
    assert_eq!(router.stats().affinity_hits, hits_before + 1);
    router.release_with_hash(3, warm_r3);

    // 4. Pressured non-tight narrow pool (< 20% free on some rank) with balanced
    //    `recent_owned` steers cold arrivals toward highest-headroom Rank 2.
    let mut pressured = DpRankAssigner::new(4, 256, 70_000, 16, 16_384);
    pressured.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);
    for r in 0..4usize {
        pressured.set_kv_capacity(r, 70_000);
        for i in 0..8u64 {
            pressured.record_affinity(95_000 + (r as u64) * 1_000 + i, r);
        }
    }
    pressured.active_lanes = vec![2, 2, 2, 2];
    pressured.update_kv_headroom(0, 8_000, 70_000);
    pressured.update_kv_headroom(1, 8_000, 70_000);
    pressured.update_kv_headroom(2, 14_500, 70_000);
    pressured.update_kv_headroom(3, 8_000, 70_000);
    assert!(pressured.is_kv_pressured(0));
    assert!(!pressured.is_kv_tight(0));
    assert_eq!(pressured.assign_narrow_balanced(Some(99_003), 140), Some(2));
    pressured.release_with_hash(2, Some(99_003));
    assert_router_invariants(&pressured);
    assert_router_invariants(&router);
}

#[test]
fn prefix_u64_hasher_mixes_sequential_keys_without_collisions() {
    let mut seen = HashSet::with_capacity(1024);
    for key in 0..1024u64 {
        let mut h = PrefixU64Hasher::default();
        h.write_u64(key);
        assert!(
            seen.insert(h.finish()),
            "unexpected collision for key {key}"
        );
    }
}

/// 4x225 parallel aider benchmark: 225 distinct exercises x 4 simultaneous
/// runs (`r1..r4`) with DISTINCT session headers (`...-r1-<ex>`..`r4-<ex>`)
/// sharing identical Turn-1 prompts must coalesce onto the same DP rank
/// while staying evenly balanced across all 4 ranks, and Turn-2 follow-ups
/// must return to their exact Turn-1 owner rank.
#[test]
fn content_prefix_routing_coalesces_4x225_aider_runs_and_stays_balanced() {
    let mut router = DpRankAssigner::new(4, 256, 100_000, 4, 8_192);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);

    // Warm shared `system + examples` preamble across all 4 ranks (e.g. primers).
    let shared_preamble_hash = 0xaaaa_1111u64;
    for r in 0..4u64 {
        let mut primer = ContentPrefixes::EMPTY;
        primer.push(shared_preamble_hash, 5_120);
        primer.push(0xaaaa_2222, 5_336);
        let owner = router
            .assign_narrow_balanced_with_content(Some(100 + r), primer, 12)
            .unwrap();
        router.release_with_hash(owner, Some(100 + r));
    }

    // Launch 225 exercises x 4 distinct session headers (`r1..r4`) in Wide mode.
    let mut exercise_ranks: Vec<Vec<usize>> = vec![Vec::new(); 225];
    let mut session_owners: HashMap<u64, usize> = HashMap::new();
    for (ex, ranks) in exercise_ranks.iter_mut().enumerate() {
        let repo_hash = 0xbb00_0000u64 + ex as u64;
        let full_t1_hash = 0xcc00_0000u64 + ex as u64;
        let mut cp = ContentPrefixes::EMPTY;
        cp.push(shared_preamble_hash, 5_120);
        cp.push(repo_hash, 7_500);
        cp.push(full_t1_hash, 10_500);
        let mut batch: Vec<DpLaneBid> = (0..4usize)
            .map(|run| DpLaneBid {
                prefix_hash: Some(10_000 + (ex as u64) * 4 + run as u64),
                content_prefixes: cp,
                estimated_pages: 24,
                interactive: false,
                owner: None,
            })
            .collect();
        router.assign_batch_with_slack(&mut batch, false);
        for (run, b) in batch.iter().enumerate() {
            let rank = b.owner.expect("assigned");
            ranks.push(rank);
            session_owners.insert(10_000 + (ex as u64) * 4 + run as u64, rank);
        }
    }

    // Every exercise's r1..r4 must land on the SAME rank (100% coalescing!).
    let coalesced = exercise_ranks
        .iter()
        .filter(|ranks| ranks.iter().all(|&r| r == ranks[0]))
        .count();
    assert_eq!(
        coalesced, 225,
        "all 225 exercises' 4 identical runs must coalesce onto one rank"
    );
    // Ranks must stay evenly balanced (~225 lanes/rank, max skew <= 4).
    let active: Vec<usize> = (0..4).map(|r| router.active_lanes(r)).collect();
    assert_eq!(active.iter().sum::<usize>(), 900);
    let min_a = *active.iter().min().unwrap();
    let max_a = *active.iter().max().unwrap();
    assert!(
        max_a - min_a <= 4,
        "ranks must stay balanced across 900 lanes, got {active:?}"
    );

    // Release Turn 1 and issue Turn 2 for all 900 sessions: 100% return to Turn 1 rank.
    for (&sess, &rank) in &session_owners {
        router.release_with_hash(rank, Some(sess));
    }
    let mut t2_hits = 0usize;
    for ex in 0..225usize {
        let repo_hash = 0xbb00_0000u64 + ex as u64;
        for run in 0..4usize {
            let sess = 10_000 + (ex as u64) * 4 + run as u64;
            let mut cp_t2 = ContentPrefixes::EMPTY;
            cp_t2.push(shared_preamble_hash, 5_120);
            cp_t2.push(repo_hash, 7_500);
            cp_t2.push(0xdd00_0000u64 + sess, 24_000);
            let owner = router
                .assign_with_slack_and_content(Some(sess), cp_t2, 60, true)
                .unwrap();
            if owner == session_owners[&sess] {
                t2_hits += 1;
            }
            router.release_with_hash(owner, Some(sess));
        }
    }
    assert_eq!(
        t2_hits, 900,
        "every Turn-2 session must return to its Turn-1 rank"
    );
    assert_router_invariants(&router);
}

/// Headerless multi-turn coding agents sharing a large few-shot preamble
/// (`system + examples`) must balance Turn-1 across all 4 ranks and route
/// Turn-2 back to Turn-1's rank via the exercise-specific `repo` prefix.
#[test]
fn headerless_multi_turn_agents_route_turn2_by_deepest_content_prefix() {
    let mut router = DpRankAssigner::new(4, 256, 100_000, 4, 8_192);
    let shared_preamble = 0x1111_0000u64;

    let mut owner_by_ex = vec![0usize; 64];
    for (ex, slot) in owner_by_ex.iter_mut().enumerate() {
        let mut cp = ContentPrefixes::EMPTY;
        cp.push(shared_preamble, 5_120);
        cp.push(0x2222_0000u64 + ex as u64, 7_500);
        cp.push(0x3333_0000u64 + ex as u64, 10_000);
        let owner = router
            .assign_with_slack_and_content(None, cp, 24, false)
            .unwrap();
        *slot = owner;
    }
    let active: Vec<usize> = (0..4).map(|r| router.active_lanes(r)).collect();
    assert!(
        active.iter().all(|&n| n >= 12),
        "64 distinct headerless exercises must balance across all 4 ranks, got {active:?}"
    );
    for &owner in &owner_by_ex {
        router.release(owner);
    }

    // Turn 2 shares `shared_preamble` (warm on all 4) and `repo` (unique to Turn-1 rank).
    let mut matched = 0usize;
    for (ex, &expected_owner) in owner_by_ex.iter().enumerate() {
        let mut cp_t2 = ContentPrefixes::EMPTY;
        cp_t2.push(shared_preamble, 5_120);
        cp_t2.push(0x2222_0000u64 + ex as u64, 7_500);
        cp_t2.push(0x4444_0000u64 + ex as u64, 22_000);
        let owner = router
            .assign_with_slack_and_content(None, cp_t2, 55, false)
            .unwrap();
        if owner == expected_owner {
            matched += 1;
        }
        router.release(owner);
    }
    assert_eq!(
        matched, 64,
        "every headerless Turn-2 must hit its Turn-1 rank via deepest content prefix"
    );
    assert_router_invariants(&router);
}

/// Identical prompts with distinct session headers still spread evenly
/// (`[8, 8, 8, 8]` at C32 and `[64, 64, 64, 64]` at C256) even under
/// production `max_skew = 32`, once bounded content skew warms all 4 ranks.
#[test]
fn identical_prompt_c256_burst_with_distinct_sessions_stays_balanced() {
    let mut router = DpRankAssigner::new(4, 256, 100_000, 32, 4_096);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256]);
    let mut cp = ContentPrefixes::EMPTY;
    cp.push(0x5555_0001, 8_192);
    for i in 0..32u64 {
        let owner = router
            .assign_with_slack_and_content(Some(50_000 + i), cp, 16, false)
            .expect("assigned");
        let _ = owner;
    }
    let active_c32: Vec<usize> = (0..4).map(|r| router.active_lanes(r)).collect();
    assert_eq!(active_c32, vec![8, 8, 8, 8]);
    for i in 32..256u64 {
        let owner = router
            .assign_with_slack_and_content(Some(50_000 + i), cp, 16, false)
            .expect("assigned");
        let _ = owner;
    }
    let active: Vec<usize> = (0..4).map(|r| router.active_lanes(r)).collect();
    assert_eq!(active, vec![64, 64, 64, 64]);
    assert_router_invariants(&router);
}

#[test]
fn r3_interactive_arrivals_avoid_heavy_cold_prefill_rank_keyed_and_headerless() {
    // 1. Headerless (prefix_hash == None) 256k cold arrival on rank 0 while
    //    ranks 1..3 serve 3 interactive decode lanes each (all strictly
    //    below `target_bucket = 4`): short interactive arrivals
    //    (`estimated_pages < 32`, both keyed and headerless) must steer
    //    onto cold-free decode ranks instead of queuing behind rank 0's
    //    heavy multi-chunk prefill even though rank 0 has fewer active lanes.
    let mut router = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64]);
    router.active_lanes = vec![1, 3, 3, 3];

    let heavy_owner = router.assign(None, 2_048).expect("heavy headerless");
    assert_eq!(heavy_owner, 0);
    assert_eq!(router.active_cold_pages, vec![2_048, 0, 0, 0]);
    assert_eq!(router.active_lanes, vec![2, 3, 3, 3]);

    // Short headerless interactive arrival (8 pages < 32) avoids rank 0
    // despite rank 0 having `active = 2 < 3`, landing on a cold-free rank.
    let short_unkeyed = router.assign(None, 8).expect("short unkeyed");
    assert_ne!(
        short_unkeyed, 0,
        "short headerless interactive request must avoid rank 0 with 2048 active cold pages"
    );

    // Short keyed interactive arrival (8 pages < 32) also avoids rank 0.
    let short_keyed = router.assign(Some(77_001), 8).expect("short keyed");
    assert_ne!(
        short_keyed, 0,
        "short keyed interactive request must avoid rank 0 with 2048 active cold pages"
    );
    assert_router_invariants(&router);

    // Releasing the heavy headerless request clears rank 0's cold pages cleanly.
    router.release(heavy_owner);
    assert_eq!(router.active_cold_pages[0], 0);
    assert_router_invariants(&router);

    // 2. Keyed heavy 128k cold prefill on rank 0 in C64 steady state: short
    //    keyed arrivals (`estimated_pages = 4`) steer to ranks 1..3 even
    //    when rank 0 has slightly fewer `recent_owned`.
    let mut steady = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    steady.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64]);
    for r in 0..4usize {
        let owned = if r == 0 { 14u64 } else { 16u64 };
        for i in 0..owned {
            steady.record_affinity(30_000 + (r as u64) * 1_000 + i, r);
        }
    }
    steady.active_lanes = vec![16, 16, 16, 16];
    assert_eq!(steady.assign(Some(88_001), 1_024), Some(0));
    assert_eq!(steady.active_cold_pages, vec![1_024, 0, 0, 0]);
    for k in 0..3u64 {
        let assigned = steady.assign(Some(88_100 + k), 4).expect("short");
        assert_ne!(
            assigned, 0,
            "short interactive arrival {k} must steer around heavy cold rank 0"
        );
    }
    assert_router_invariants(&steady);
}

#[test]
fn shared_preamble_content_match_steers_around_heavy_cold_prefill_rank() {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    let mut shared = ContentPrefixes::EMPTY;
    shared.push(0xAAAA_0001, 8_192);

    // Warm the same shared preamble on ranks 0 and 1 (leaving ranks 2 and 3 cold
    // so `lookup_deepest_content_match` returns `warm_mask = 0b11, last_rank = 0`).
    router.record_content_prefixes(&shared, 1);
    router.record_content_prefixes(&shared, 0);
    router.active_lanes = vec![4, 4, 4, 4];

    // Put a heavy 256k cold prefill on rank 0 (`last_rank`).
    router.record_active_cold(Some(99_001), 0, 2_048);

    // An arriving shared-preamble request must still hit a warm rank (`affinity_hits == 1`)
    // while choosing cold-free warm rank 1 over heavy-cold warm rank 0.
    let picked = router
        .assign_with_slack_and_content(None, shared, 16, false)
        .expect("warm content match");
    assert_eq!(picked, 1);
    assert_eq!(router.stats().affinity_hits, 1);
    assert_router_invariants(&router);
}

/// Multi-hop return-to-origin (`0 -> 1 -> 0`) and cross-rank swaps
/// (`A: 0 -> 1`, `C: 1 -> 0`) with early `DpLaneLease` drops never leak
/// `active_lanes` or `pending_origin_releases` (`rev 9284` NOTE).
#[test]
fn migrated_lane_return_to_origin_and_cross_swap_with_early_disconnect_never_leaks() {
    let mut router = DpRankAssigner::new(4, 64, 10_000, 4, 4_096);

    // 1. Return-to-origin (`0 -> 1 -> 0`) with early `DpLaneLease` drop
    //    while the lane is still live on rank 0.
    let r0 = router.assign(None, 4).expect("assign rank 0");
    assert_eq!(r0, 0);
    router.transfer_migrated_lane(0, 1, true);
    assert_eq!(router.active_lanes, vec![0, 1, 0, 0]);
    router.transfer_migrated_lane(1, 0, false);
    assert_eq!(router.active_lanes, vec![1, 0, 0, 0]);
    router.release(0); // early client disconnect before worker drops guard
    assert_eq!(router.active_lanes, vec![0, 0, 0, 0]);
    router.revert_migrated_lane(0, 0);
    assert_eq!(router.active_lanes, vec![0, 0, 0, 0]);
    assert_eq!(router.in_flight_migrations_from, vec![0, 0, 0, 0]);
    assert_eq!(router.pending_origin_releases, vec![0, 0, 0, 0]);

    // 2. Early `DpLaneLease` drop while away on rank 1, then return `1 -> 0`,
    //    then worker drops guard on rank 0.
    let r_a = router.assign(None, 4).expect("assign");
    let r_dst = (r_a + 1) % 4;
    router.transfer_migrated_lane(r_a, r_dst, true);
    router.release(r_a); // early disconnect while away
    router.transfer_migrated_lane(r_dst, r_a, false);
    router.revert_migrated_lane(r_a, r_a);
    assert_eq!(router.active_lanes, vec![0, 0, 0, 0]);
    assert_eq!(router.in_flight_migrations_from, vec![0, 0, 0, 0]);
    assert_eq!(router.pending_origin_releases, vec![0, 0, 0, 0]);

    // 3. Simultaneous cross-rank swap (`A: r1 -> r2`, `C: r2 -> r1`) with
    //    early `DpLaneLease(C)` drop, then `revert(A)` before `revert(C)`.
    let r1 = router.assign(None, 4).expect("assign A");
    let r2 = router.assign(None, 4).expect("assign C");
    assert_ne!(r1, r2);
    router.transfer_migrated_lane(r1, r2, true); // A: r1 -> r2
    router.transfer_migrated_lane(r2, r1, true); // C: r2 -> r1
    router.release(r2); // C's lease drops early while A is live on r2
    router.revert_migrated_lane(r2, r1); // A finishes on r2
    router.revert_migrated_lane(r1, r2); // C finishes on r1
    router.release(r1); // A's lease drops normally
    assert_eq!(router.active_lanes, vec![0, 0, 0, 0]);
    assert_eq!(router.in_flight_migrations_from, vec![0, 0, 0, 0]);
    assert_eq!(router.pending_origin_releases, vec![0, 0, 0, 0]);
    assert_router_invariants(&router);
}

#[test]
fn cp2_pair_spread_places_c2_across_distinct_contiguous_pairs() {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    router.set_cp2_pair_spread(true);
    let r0 = router.assign(Some(1001), 16).expect("r0");
    let r1 = router.assign(Some(1002), 16).expect("r1");
    let r2 = router.assign(Some(1003), 16).expect("r2");
    let r3 = router.assign(Some(1004), 16).expect("r3");
    assert_eq!(r0, 0);
    assert_eq!(
        r1 / 2,
        1,
        "second arrival must land in pair {{2,3}}, got {r1}"
    );
    assert_eq!(r0 / 2 + r1 / 2, 1);
    assert_ne!(r2, r3);
    let mut all = [r0, r1, r2, r3];
    all.sort_unstable();
    assert_eq!(all, [0, 1, 2, 3]);
    assert_router_invariants(&router);
}

#[test]
fn narrow_content_prefixes_keep_multi_turn_owner_and_spread_concurrent_primers() {
    let mut router = DpRankAssigner::new(4, 32, 100_000, 4, 4_096);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32]);

    // 1. Concurrent identical headerless primers in one Narrow batch spread 1 per rank.
    let mut primer = ContentPrefixes::EMPTY;
    primer.push(0xaaa0_0001, 4_096);
    primer.push(0xaaa0_0002, 4_300);
    let mut primer_batch: Vec<DpLaneBid> = (0..4)
        .map(|_| DpLaneBid {
            prefix_hash: None,
            content_prefixes: primer,
            estimated_pages: 16,
            interactive: false,
            owner: None,
        })
        .collect();
    router.assign_narrow_batch(&mut primer_batch);
    let mut primer_ranks: Vec<usize> = primer_batch.iter().map(|b| b.owner.unwrap()).collect();
    for &r in &primer_ranks {
        router.release(r);
    }
    primer_ranks.sort_unstable();
    assert_eq!(
        primer_ranks,
        vec![0, 1, 2, 3],
        "4 concurrent identical headerless primers in Narrow must spread across all 4 ranks"
    );

    // 2. Sequential headerless multi-turn coding agent in Narrow mode: Turn 1 lands on
    //    an owner rank, and Turns 2..4 (prefix_hash == None) MUST all return to that
    //    exact owner rank instead of round-robining 0->1->2->3.
    let mut t1 = ContentPrefixes::EMPTY;
    t1.push(0xaaa0_0001, 4_096);
    t1.push(0xbbb1_0001, 6_000);
    let owner = router
        .assign_narrow_balanced_with_content(None, t1, 24)
        .unwrap();
    router.release(owner);

    let mut prev = t1;
    for turn in 2u64..=5 {
        prev.push(0xccc0_0000 + turn, 6_000 + (turn as u32) * 1_500);
        let got = router
            .assign_narrow_balanced_with_content(None, prev, 24)
            .unwrap();
        assert_eq!(
            got, owner,
            "Narrow headerless Turn {turn} must stick to Turn-1 owner rank {owner}"
        );
        router.release(got);
    }

    // 3. Mixed Narrow batch `[cold_bid, warm_headerless_bid]` protects the warm owner
    //    via `remaining_pins` lookahead.
    let mut cold_cp = ContentPrefixes::EMPTY;
    cold_cp.push(0xddd1_0001, 4_096);
    cold_cp.push(0xddd1_0002, 8_000);
    let mut next_turn = prev;
    next_turn.push(0xccc0_0099, 16_000);
    let mut mixed = [
        DpLaneBid {
            prefix_hash: None,
            content_prefixes: cold_cp,
            estimated_pages: 16,
            interactive: false,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: None,
            content_prefixes: next_turn,
            estimated_pages: 16,
            interactive: false,
            owner: None,
        },
    ];
    router.assign_narrow_batch(&mut mixed);
    assert_eq!(
        mixed[1].owner,
        Some(owner),
        "warm headerless turn must land on its owner rank"
    );
    assert_ne!(
        mixed[0].owner,
        Some(owner),
        "cold arrival in the same Narrow batch must not steal the warm headerless owner rank"
    );
    for b in &mixed {
        router.release(b.owner.unwrap());
    }
    assert_router_invariants(&router);
}

#[test]
fn wide_headerless_content_prefixes_use_affinity_slack_and_pin_lookahead() {
    // 1. Full Wide saturation (`active_lanes == [cap; 4]`, `allow_slack == true`):
    //    a returning headerless multi-turn session with a deep `content_prefixes` match
    //    must be admitted onto its warm owner rank via `affinity_slack`, while a cold
    //    request is still refused.
    let mut router = DpRankAssigner::new(4, 4, 100_000, 4, 4_096);
    router.set_affinity_slack(2);
    let mut warm_t1 = ContentPrefixes::EMPTY;
    warm_t1.push(0x7000_0001, 2_000);
    warm_t1.push(0x7000_0002, 8_000);
    let owner = router
        .assign_with_slack_and_content(None, warm_t1, 16, true)
        .unwrap();
    router.release(owner);

    // Saturate all 4 ranks to hard cap `4`.
    for i in 0..16u64 {
        assert!(router.assign(Some(50_000 + i), 16).is_some());
    }
    assert_eq!(router.active_lanes, vec![4, 4, 4, 4]);

    let mut warm_t2 = warm_t1;
    warm_t2.push(0x7000_0003, 10_000);
    assert_eq!(
        router.assign_with_slack_and_content(None, warm_t2, 16, false),
        None,
        "returning headerless turn must still respect allow_slack=false at saturation"
    );
    assert_eq!(
        router.assign_with_slack_and_content(None, warm_t2, 16, true),
        Some(owner),
        "returning headerless deep-match turn must use affinity_slack at saturation"
    );
    let mut cold = ContentPrefixes::EMPTY;
    cold.push(0x9999_0001, 2_000);
    cold.push(0x9999_0002, 8_000);
    assert_eq!(
        router.assign_with_slack_and_content(None, cold, 16, true),
        None,
        "cold arrival must still be refused at full saturation"
    );

    // 2. Wide batch pin lookahead protects a headerless deep-match owner rank's last
    //    hard-cap slot from an earlier cold bid in the same arrival wave.
    let mut r2 = DpRankAssigner::new(4, 2, 100_000, 4, 4_096);
    let mut cp_a = ContentPrefixes::EMPTY;
    cp_a.push(0x8100_0001, 2_000);
    cp_a.push(0x8100_0002, 8_000);
    let owner_a = r2
        .assign_with_slack_and_content(None, cp_a, 16, false)
        .unwrap();
    r2.release(owner_a);
    // Fill every rank to 1 active lane (1 free slot left below hard cap 2).
    for i in 0..4u64 {
        assert!(r2.assign(Some(60_000 + i), 16).is_some());
    }
    let mut cp_a2 = cp_a;
    cp_a2.push(0x8100_0003, 9_500);
    let mut cp_cold = ContentPrefixes::EMPTY;
    cp_cold.push(0x8200_0001, 2_000);
    cp_cold.push(0x8200_0002, 8_000);
    let mut wave = [
        DpLaneBid {
            prefix_hash: None,
            content_prefixes: cp_cold,
            estimated_pages: 16,
            interactive: false,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: None,
            content_prefixes: cp_a2,
            estimated_pages: 16,
            interactive: false,
            owner: None,
        },
    ];
    r2.assign_batch_with_slack(&mut wave, false);
    assert_eq!(
        wave[1].owner,
        Some(owner_a),
        "headerless warm turn must land on its warm owner rank"
    );
    assert_ne!(
        wave[0].owner,
        Some(owner_a),
        "earlier cold bid in Wide batch must not take headerless warm owner's last slot"
    );
    assert_router_invariants(&r2);
}

#[test]
fn cp2_pair_spread_covers_narrow_heavy_cold_fresh_balance_and_concurrent_dup() {
    // 1. Narrow-mode cold C=2 arrival from idle (`assign_narrow_batch` /
    //    `assign_narrow_balanced`): must spread across distinct CP2 pairs
    //    `{0, 1}` and `{2, 3}` so widening to DP2-CP2-EP4 never collides on `{0, 1}`.
    let mut narrow_router = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    narrow_router.set_cp2_pair_spread(true);
    let mut narrow_batch = [
        DpLaneBid {
            prefix_hash: Some(2001),
            content_prefixes: ContentPrefixes::EMPTY,
            estimated_pages: 256,
            interactive: false,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: Some(2002),
            content_prefixes: ContentPrefixes::EMPTY,
            estimated_pages: 256,
            interactive: false,
            owner: None,
        },
    ];
    narrow_router.assign_narrow_batch(&mut narrow_batch);
    let nr0 = narrow_batch[0].owner.expect("narrow r0");
    let nr1 = narrow_batch[1].owner.expect("narrow r1");
    assert_ne!(
        nr0 / 2,
        nr1 / 2,
        "narrow cold C=2 burst must land in distinct CP2 pairs, got ({nr0}, {nr1})"
    );
    assert_router_invariants(&narrow_router);

    // 2. Wide heavy-cold C=2 (32K prompts -> `estimated_pages = 256` sets
    //    `any_heavy_cold == true`): must honor `cp2_pair_busy` instead of
    //    falling into `{0, 1}`.
    let mut wide_heavy = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    wide_heavy.set_cp2_pair_spread(true);
    let hr0 = wide_heavy.assign(Some(3001), 256).expect("heavy r0");
    let hr1 = wide_heavy.assign(Some(3002), 256).expect("heavy r1");
    assert_ne!(
        hr0 / 2,
        hr1 / 2,
        "wide heavy-cold C=2 must land in distinct CP2 pairs, got ({hr0}, {hr1})"
    );
    assert_router_invariants(&wide_heavy);

    // 3. Wide `concurrent_dup` (`active_hash_count >= 2` on Rank 0, idle
    //    ranks `{1, 2, 3}`): the third identical arrival enters the
    //    `concurrent_dup` branch and must spread into pair `{2, 3}` rather
    //    than colliding in Rank 0's pair `{0, 1}`.
    let mut wide_dup = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    wide_dup.set_cp2_pair_spread(true);
    let dr0 = wide_dup.assign(Some(4001), 256).expect("dup r0");
    let dr1 = wide_dup.assign(Some(4001), 256).expect("dup r1");
    assert_eq!(dr0, 0);
    assert_eq!(dr1, 0);
    let dr2 = wide_dup.assign(Some(4001), 256).expect("dup r2");
    assert_ne!(
        dr0 / 2,
        dr2 / 2,
        "wide concurrent_dup spill must land in distinct CP2 pair {{2,3}}, got ({dr0}, {dr2})"
    );
    assert_router_invariants(&wide_dup);

    // 4. Narrow sequential `assign_narrow_balanced` C=2 (`balance_fresh_owned == true`):
    let mut narrow_seq = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    narrow_seq.set_cp2_pair_spread(true);
    let fr0 = narrow_seq
        .assign_narrow_balanced(Some(5001), 256)
        .expect("narrow seq r0");
    let fr1 = narrow_seq
        .assign_narrow_balanced(Some(5002), 256)
        .expect("narrow seq r1");
    assert_ne!(
        fr0 / 2,
        fr1 / 2,
        "narrow assign_narrow_balanced C=2 must land in distinct CP2 pairs, got ({fr0}, {fr1})"
    );
    assert_router_invariants(&narrow_seq);
}

#[test]
fn heavy_cold_window_never_exceeds_content_skew_on_c256_aider_load() {
    // Production `--max-batch 256` tuning: max_skew = 32 -> fresh_window = 30 at
    // min_active = 180, whereas deep headerless content_skew is capped at 6.
    // Heavy-cold avoidance must cap post-assignment skew <= content_skew so
    // unkeyed cold arrivals on one rank can never push peer ranks > min_active + 6
    // and spill returning warm multi-turn sessions cold.
    let mut router = DpRankAssigner::new(4, 256, 100_000, 32, 65_536);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128, 256]);
    router.active_lanes = vec![180, 180, 180, 180];

    // Record a warm multi-turn session owned uniquely by rank 1.
    let mut warm_r1 = ContentPrefixes::EMPTY;
    warm_r1.push(0x9001_0001, 4_096);
    warm_r1.push(0x9001_0002, 24_576);
    router.record_content_prefixes(&warm_r1, 1);

    // One heavy 64k unkeyed cold arrival lands on rank 0 (`500 >= 128` pages).
    let cold_owner = router.assign(None, 500).expect("heavy cold");
    assert_eq!(cold_owner, 0);
    assert!(router.has_heavy_active_cold());

    // 24 subsequent headerless arrivals must keep post-assignment rank skew
    // <= HEAVY_COLD_MAX_SKEW + 1 (3, strictly below content_skew = 6).
    for _ in 0..24 {
        let r = router.assign(None, 16).expect("headerless arrival");
        assert!(r < 4);
    }
    let min_a = *router.active_lanes.iter().min().unwrap();
    let max_a = *router.active_lanes.iter().max().unwrap();
    assert!(
        max_a - min_a <= HEAVY_COLD_MAX_SKEW + 1,
        "heavy-cold avoidance must keep rank skew <= {} (got active={:?})",
        HEAVY_COLD_MAX_SKEW + 1,
        router.active_lanes
    );

    // Returning warm multi-turn session owned by rank 1 must still hit rank 1
    // instead of spilling cold on `active_lanes[1] > min_active + content_skew(6)`.
    let mut warm_turn2 = warm_r1;
    warm_turn2.push(0x9001_0003, 28_672);
    let before_hits = router.stats().affinity_hits;
    let picked = router
        .assign_with_slack_and_content(None, warm_turn2, 224, true)
        .expect("warm turn 2");
    assert_eq!(
        picked, 1,
        "returning warm session must hit rank 1 (active={:?})",
        router.active_lanes
    );
    assert_eq!(router.stats().affinity_hits, before_hits + 1);
    assert_router_invariants(&router);
}

#[test]
fn narrow_live_prefill_backlog_steers_and_clears_on_zero() {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
    router.active_lanes = vec![2, 2, 2, 2];

    // Multi-home content prefix warm on ranks 0 and 1; rank 0 carries a heavy
    // live Narrow prefill backlog (160 pages >= 128).
    let mut shared = ContentPrefixes::EMPTY;
    shared.push(0x7001_0001, 4_096);
    router.record_content_prefixes(&shared, 0);
    router.record_content_prefixes(&shared, 1);
    router.update_prefill_backlog(0, 160);

    let picked_busy = router
        .assign_narrow_balanced_with_content(None, shared, 32)
        .expect("narrow warm tie-break avoids busy rank 0");
    assert_eq!(
        picked_busy, 1,
        "narrow warm tie-break should prefer non-heavy rank 1 over rank 0"
    );

    // Clearing backlog back to 0 (e.g., on Narrow BreakDone / prefill finish)
    // restores normal least-loaded routing onto rank 0.
    router.update_prefill_backlog(0, 0);
    assert!(!router.is_heavy_prefill_rank(0));
    let picked_cleared = router
        .assign_narrow_balanced_with_content(None, shared, 32)
        .expect("narrow warm tie-break returns to rank 0 once cleared");
    assert_eq!(picked_cleared, 0);
    assert_router_invariants(&router);
}

#[test]
fn multiplexed_content_match_avoids_live_prefill_backlog_in_wide_and_narrow() {
    let key = Some(0xDEAD_BEEF_1234u64);
    let mut shared = ContentPrefixes::EMPTY;
    shared.push(0x8888_0001, 4_096);

    // Build a multiplexed session (`key`) whose shared subagent preamble is
    // warm on ranks 0 and 1 (`last_rank = 0`, `active_cold_pages == 0` on all
    // ranks) while rank 0 carries a heavy live returning-turn prefill backlog
    // (`live_prefill_pages = 160 >= HEAVY_COLD_PREFILL_PAGES`).
    let setup = || {
        let mut router = DpRankAssigner::new(4, 64, 100_000, 8, 4_096);
        let r0 = router
            .assign_with_slack_and_content(key, shared, 16, false)
            .expect("seed home rank 0");
        assert_eq!(r0, 0);
        // Mark multiplexed on rank 1 (`warm_mask = {0, 1}`), then re-touch rank 0
        // so `last_rank == 0` while both ranks have identical active lanes.
        router.record_content_and_multiplex(key, &shared, 1);
        router.record_content_and_multiplex(key, &shared, 0);
        router.release_with_hash(0, key);
        router.active_lanes = vec![2, 2, 2, 2];
        router.update_prefill_backlog(0, 160);
        router
    };

    // 1. Wide multiplexed content match avoids rank 0's live prefill backlog
    //    and routes to warm backlog-free rank 1; once cleared, returns to rank 0.
    let mut wide = setup();
    let picked_wide_busy = wide
        .assign_with_slack_and_content(key, shared, 16, false)
        .expect("wide multiplexed match");
    assert_eq!(
        picked_wide_busy, 1,
        "wide multiplexed match must avoid rank 0 with live prefill backlog"
    );
    assert_eq!(wide.stats().affinity_hits, 1);
    assert_router_invariants(&wide);

    let mut wide_clear = setup();
    wide_clear.update_prefill_backlog(0, 0);
    let picked_wide_clear = wide_clear
        .assign_with_slack_and_content(key, shared, 16, false)
        .expect("wide multiplexed match after backlog clears");
    assert_eq!(picked_wide_clear, 0);
    assert_router_invariants(&wide_clear);

    // 2. Narrow multiplexed content match avoids rank 0's live prefill backlog
    //    and routes to warm backlog-free rank 1; once cleared, returns to rank 0.
    let mut narrow = setup();
    let picked_narrow_busy = narrow
        .assign_narrow_balanced_with_content(key, shared, 16)
        .expect("narrow multiplexed match");
    assert_eq!(
        picked_narrow_busy, 1,
        "narrow multiplexed match must avoid rank 0 with live prefill backlog"
    );
    assert_eq!(narrow.stats().affinity_hits, 1);
    assert_router_invariants(&narrow);

    let mut narrow_clear = setup();
    narrow_clear.update_prefill_backlog(0, 0);
    let picked_narrow_clear = narrow_clear
        .assign_narrow_balanced_with_content(key, shared, 16)
        .expect("narrow multiplexed match after backlog clears");
    assert_eq!(picked_narrow_clear, 0);
    assert_router_invariants(&narrow_clear);
}
