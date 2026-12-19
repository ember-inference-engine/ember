//! Regression tests for multiplexed explicit session keys (`X-Session-Id` /
//! `prompt_cache_key`) shared across a main coding agent, concurrent subagents,
//! and title/side-calls.

use super::tests::assert_router_invariants;
use super::*;

fn warm_system_on_all_ranks(router: &mut DpRankAssigner, sys_hash: u64, sys_bytes: u32, salt: u64) {
    // Seed the shared system prompt across all 4 ranks (equivalent to 4 active
    // cells warming the shared system prompt across all 4 GPUs).
    for r in 0..router.world_size() {
        let mut p = ContentPrefixes::EMPTY;
        p.push(sys_hash, sys_bytes);
        p.push(salt + r as u64, sys_bytes + 1_000);
        router.record_content_prefixes(&p, r);
    }
}

fn make_turn_prefix(sys_hash: u64, sys_bytes: u32, turns: &[(u64, u32)]) -> ContentPrefixes {
    let mut cp = ContentPrefixes::EMPTY;
    cp.push(sys_hash, sys_bytes);
    let mut total = sys_bytes;
    for &(h, delta) in turns {
        total = total.saturating_add(delta);
        cp.push(h, total);
    }
    cp
}

/// Live `omp` swarm pathology (`c141774`, `agent-swarm-006` / `agent-swarm-015`):
/// a single cell sends ONE `X-Session-Id` across its main agent (`tools=11`),
/// 3 concurrent subagents (`tools=9`), and short title calls (`tools=0`).
///
/// Before this fix:
/// 1. When `>= 2` subagents were active, `concurrent_dup` ignored
///    `content_prefixes` and sprayed returning 80k–180k continuations across
///    `min_active` ranks.
/// 2. When concurrency fell back below 2, `affinity[H].home` yanked subagents
///    off their warm ranks back onto `home` (or yanked returning main turns
///    onto a stale rank).
///
/// After this fix: once each subagent is placed on Turn 1, EVERY returning
/// Turn 2..N of Main and every Subagent stays 100% pinned to its own warm
/// rank — whether sibling subagents are active (`concurrent_dup == true`),
/// idle (`concurrent_dup == false`), or arriving in the same batch.
#[test]
fn shared_session_header_main_and_subagents_stay_pinned_in_wide_mode() {
    let mut router = DpRankAssigner::new(4, 256, 100_000, 32, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128, 256]);
    router.set_affinity_slack(8);

    let cell_session = Some(0xCE11_0006u64);
    let main_sys = 0x1000_0001u64;
    let sub_sys = 0x2000_0001u64;

    // Warm both shared system prompts across all 4 ranks (as happens immediately
    // across a multi-cell swarm).
    warm_system_on_all_ranks(&mut router, main_sys, 40_000, 0x9900_0000);
    warm_system_on_all_ranks(&mut router, sub_sys, 20_000, 0x9910_0000);

    // Main agent runs Turns 1..2 sequentially on its home rank.
    let main_t1 = make_turn_prefix(main_sys, 40_000, &[(0xA001, 4_000)]);
    let main_rank = router
        .assign_with_slack_and_content(cell_session, main_t1, 90, true)
        .unwrap();
    router.release_with_hash(main_rank, cell_session);

    let main_t2 = make_turn_prefix(main_sys, 40_000, &[(0xA001, 4_000), (0xA002, 8_000)]);
    assert_eq!(
        router.assign_with_slack_and_content(cell_session, main_t2, 110, true),
        Some(main_rank)
    );
    router.release_with_hash(main_rank, cell_session);

    // Main pauses for 4 minutes while spawning 3 concurrent subagents (SubA,
    // SubB, SubC), ALL carrying the exact same `cell_session` (`X-Session-Id`).
    let sub_a_t1 = make_turn_prefix(sub_sys, 20_000, &[(0xB101, 2_000)]);
    let sub_b_t1 = make_turn_prefix(sub_sys, 20_000, &[(0xB201, 2_000)]);
    let sub_c_t1 = make_turn_prefix(sub_sys, 20_000, &[(0xB301, 2_000)]);
    let rank_a = router
        .assign_with_slack_and_content(cell_session, sub_a_t1, 45, true)
        .unwrap();
    let rank_b = router
        .assign_with_slack_and_content(cell_session, sub_b_t1, 45, true)
        .unwrap();
    // Third concurrent subagent hits `concurrent_dup` and spreads onto a peer rank.
    let rank_c = router
        .assign_with_slack_and_content(cell_session, sub_c_t1, 45, true)
        .unwrap();
    assert_ne!(
        rank_c, main_rank,
        "third concurrent subagent must spill onto a distinct peer rank"
    );

    // SubA and SubB stay active while SubC finishes Turn 1 and returns on Turn 2
    // (`concurrent_dup == true`, `active_by_hash == 2`)! SubC MUST stay on
    // `rank_c` instead of being sprayed onto an idle third rank.
    router.release_with_hash(rank_c, cell_session);
    let sub_c_t2 = make_turn_prefix(sub_sys, 20_000, &[(0xB301, 2_000), (0xB302, 12_000)]);
    let got_c_t2 = router
        .assign_with_slack_and_content(cell_session, sub_c_t2, 70, true)
        .unwrap();
    assert_eq!(
        got_c_t2, rank_c,
        "returning SubC Turn 2 under concurrent_dup must hit rank_c, not bounce"
    );

    // SubA finishes Turn 1 and returns on Turn 2 while SubB + SubC are active
    // (`concurrent_dup == true`): SubA MUST hit `rank_a`!
    router.release_with_hash(rank_a, cell_session);
    let sub_a_t2 = make_turn_prefix(sub_sys, 20_000, &[(0xB101, 2_000), (0xB102, 16_000)]);
    let got_a_t2 = router
        .assign_with_slack_and_content(cell_session, sub_a_t2, 80, true)
        .unwrap();
    assert_eq!(
        got_a_t2, rank_a,
        "returning SubA Turn 2 under concurrent_dup must hit rank_a"
    );

    // Drain ALL subagents (`active_by_hash == 0`, `concurrent_dup == false`).
    router.release_with_hash(rank_a, cell_session);
    router.release_with_hash(rank_b, cell_session);
    router.release_with_hash(rank_c, cell_session);

    // SubC returns alone on Turn 3 (`concurrent_dup == false`!): MUST stay on
    // `rank_c` instead of being yanked back to `affinity[cell_session].home`
    // (`main_rank`) and losing its entire 88k-token KV history!
    let sub_c_t3 = make_turn_prefix(
        sub_sys,
        20_000,
        &[(0xB301, 2_000), (0xB302, 12_000), (0xB303, 18_000)],
    );
    let got_c_t3 = router
        .assign_with_slack_and_content(cell_session, sub_c_t3, 110, true)
        .unwrap();
    assert_eq!(
        got_c_t3, rank_c,
        "returning SubC Turn 3 when alone must stay on rank_c, not yank to main_rank"
    );
    router.release_with_hash(rank_c, cell_session);

    // Run a short title side-call (`tools=0`, unrelated prompt) under the same
    // `cell_session`; it must not corrupt Main or SubC pinning.
    let title = make_turn_prefix(0x7171_0001, 600, &[(0x7171_0002, 400)]);
    let title_rank = router
        .assign_with_slack_and_content(cell_session, title, 4, true)
        .unwrap();
    router.release_with_hash(title_rank, cell_session);

    // Main returns on Turn 3 (after subagent pause) AND SubC returns on Turn 4
    // in the EXACT SAME batch (`batch_dup == true`): BOTH must hit their exact
    // warm ranks (`main_rank` and `rank_c`) with zero bounces!
    let main_t3 = make_turn_prefix(
        main_sys,
        40_000,
        &[(0xA001, 4_000), (0xA002, 8_000), (0xA003, 10_000)],
    );
    let sub_c_t4 = make_turn_prefix(
        sub_sys,
        20_000,
        &[
            (0xB301, 2_000),
            (0xB302, 12_000),
            (0xB303, 18_000),
            (0xB304, 14_000),
        ],
    );
    let mut wave = [
        DpLaneBid {
            prefix_hash: cell_session,
            content_prefixes: main_t3,
            estimated_pages: 130,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: cell_session,
            content_prefixes: sub_c_t4,
            estimated_pages: 140,
            owner: None,
        },
    ];
    router.assign_batch_with_slack(&mut wave, true);
    assert_eq!(
        wave[0].owner,
        Some(main_rank),
        "Main Turn 3 must hit main_rank"
    );
    assert_eq!(wave[1].owner, Some(rank_c), "SubC Turn 4 must hit rank_c");
    router.release_with_hash(main_rank, cell_session);
    router.release_with_hash(rank_c, cell_session);

    // Run 10 interleaved rounds across Main + SubA + SubB + SubC: 100% hit rate!
    let mut prev_main = vec![(0xA001, 4_000), (0xA002, 8_000), (0xA003, 10_000)];
    let mut prev_c = vec![
        (0xB301, 2_000),
        (0xB302, 12_000),
        (0xB303, 18_000),
        (0xB304, 14_000),
    ];
    for step in 0..10u64 {
        prev_main.push((0xA100 + step, 6_000));
        prev_c.push((0xB400 + step, 6_000));
        let cp_m = make_turn_prefix(main_sys, 40_000, &prev_main);
        let cp_c = make_turn_prefix(sub_sys, 20_000, &prev_c);
        let r_m = router
            .assign_with_slack_and_content(cell_session, cp_m, 200, true)
            .unwrap();
        let r_c = router
            .assign_with_slack_and_content(cell_session, cp_c, 200, true)
            .unwrap();
        assert_eq!(r_m, main_rank, "Main drifted at step {step}");
        assert_eq!(r_c, rank_c, "SubC drifted at step {step}");
        router.release_with_hash(r_m, cell_session);
        router.release_with_hash(r_c, cell_session);
    }

    assert_router_invariants(&router);
}

#[test]
fn shared_session_header_main_and_subagents_stay_pinned_in_narrow_mode() {
    let mut router = DpRankAssigner::new(4, 32, 100_000, 8, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32]);

    let cell_session = Some(0xCE11_0015u64);
    let main_sys = 0x3000_0001u64;
    let sub_sys = 0x4000_0001u64;

    // Warm both shared system prompts on all 4 ranks.
    warm_system_on_all_ranks(&mut router, main_sys, 40_000, 0x8800);
    warm_system_on_all_ranks(&mut router, sub_sys, 20_000, 0x8900);

    let main_t1 = make_turn_prefix(main_sys, 40_000, &[(0xC001, 4_000)]);
    let main_rank = router
        .assign_narrow_balanced_with_content(cell_session, main_t1, 80)
        .unwrap();
    router.release_with_hash(main_rank, cell_session);

    // Spawn 3 concurrent subagents in Narrow mode; 3rd spills to a peer rank.
    let r_a = router
        .assign_narrow_balanced_with_content(
            cell_session,
            make_turn_prefix(sub_sys, 20_000, &[(0xD101, 2_000)]),
            40,
        )
        .unwrap();
    let r_b = router
        .assign_narrow_balanced_with_content(
            cell_session,
            make_turn_prefix(sub_sys, 20_000, &[(0xD201, 2_000)]),
            40,
        )
        .unwrap();
    let r_c = router
        .assign_narrow_balanced_with_content(
            cell_session,
            make_turn_prefix(sub_sys, 20_000, &[(0xD301, 2_000)]),
            40,
        )
        .unwrap();
    assert_ne!(r_c, main_rank);

    // SubC returns while SubA and SubB are still active (`concurrent_dup`).
    router.release_with_hash(r_c, cell_session);
    let got_c_dup = router
        .assign_narrow_balanced_with_content(
            cell_session,
            make_turn_prefix(sub_sys, 20_000, &[(0xD301, 2_000), (0xD302, 10_000)]),
            60,
        )
        .unwrap();
    assert_eq!(got_c_dup, r_c);

    router.release_with_hash(r_a, cell_session);
    router.release_with_hash(r_b, cell_session);
    router.release_with_hash(r_c, cell_session);

    // SubC and Main arrive together in one Narrow batch: each hits its own rank.
    let mut narrow_batch = [
        DpLaneBid {
            prefix_hash: cell_session,
            content_prefixes: make_turn_prefix(
                sub_sys,
                20_000,
                &[(0xD301, 2_000), (0xD302, 10_000), (0xD303, 8_000)],
            ),
            estimated_pages: 75,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: cell_session,
            content_prefixes: make_turn_prefix(
                main_sys,
                40_000,
                &[(0xC001, 4_000), (0xC002, 9_000)],
            ),
            estimated_pages: 95,
            owner: None,
        },
    ];
    router.assign_narrow_batch(&mut narrow_batch);
    assert_eq!(narrow_batch[0].owner, Some(r_c));
    assert_eq!(narrow_batch[1].owner, Some(main_rank));
    router.release_with_hash(r_c, cell_session);
    router.release_with_hash(main_rank, cell_session);
    assert_router_invariants(&router);
}

/// Exact identical Turn-1 prompts arriving concurrently with the same
/// `prefix_hash` (`match_bytes == total_bytes`) MUST still spread evenly across
/// all 4 ranks rather than stacking onto Rank 0.
#[test]
fn identical_concurrent_prompts_with_shared_header_still_spread_across_ranks() {
    let mut router = DpRankAssigner::new(4, 128, 100_000, 32, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128]);
    let shared_hdr = Some(0xB34C_0001u64);
    let identical_prompt = make_turn_prefix(0x5555_0001, 24_000, &[(0x5555_0002, 2_000)]);

    let mut batch: Vec<DpLaneBid> = (0..8)
        .map(|_| DpLaneBid {
            prefix_hash: shared_hdr,
            content_prefixes: identical_prompt,
            estimated_pages: 40,
            owner: None,
        })
        .collect();
    router.assign_batch_with_slack(&mut batch, false);
    let active: Vec<usize> = (0..4).map(|r| router.active_lanes(r)).collect();
    assert_eq!(
        active,
        vec![2, 2, 2, 2],
        "8 identical concurrent prompts must spread 2/rank across all 4 GPUs"
    );
    for b in &batch {
        router.release_with_hash(b.owner.unwrap(), shared_hdr);
    }
    assert_router_invariants(&router);
}

/// When `home` lacks KV pages on a multiplexed session, re-pinning `home` must
/// preserve existing warm rank bits so sibling subagents hosted on other ranks
/// continue disambiguating by content prefix.
#[test]
fn repin_on_page_shortage_preserves_multiplexed_subagent_warm_mask() {
    let mut router = DpRankAssigner::new(4, 64, 1_000, 16, 4_096);
    let session = Some(0x7788_9900u64);
    let sys = 0x1111_2222u64;

    // Warm `sys` on all 4 ranks so only per-conversation prefixes match.
    warm_system_on_all_ranks(&mut router, sys, 20_000, 0xF000);

    // Main -> home (rank 0); concurrent SubA/SubB push SubC onto a peer rank.
    let home = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x101, 4_000)]),
            50,
            true,
        )
        .unwrap();
    let r_a = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x201, 4_000)]),
            50,
            true,
        )
        .unwrap();
    let r_c = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x301, 4_000)]),
            50,
            true,
        )
        .unwrap();
    assert_ne!(r_c, home);
    router.release_with_hash(home, session);
    router.release_with_hash(r_a, session);
    router.release_with_hash(r_c, session);

    // Exhaust `home`'s free KV pages and send a compacted (unmatched) prompt so
    // `home` re-pins via `preferred_lacked_pages`.
    router.update_free_pages(home, 10);
    let compacted = make_turn_prefix(sys, 20_000, &[(0x9999, 4_000)]);
    let new_home = router
        .assign_with_slack_and_content(session, compacted, 50, true)
        .unwrap();
    assert_ne!(new_home, home);
    router.release_with_hash(new_home, session);
    router.update_free_pages(home, 1_000);

    // Both Main (on old `home`) and SubC (on `r_c`) must STILL route to their
    // own warm ranks even after `home` re-pinned!
    let got_main = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x101, 4_000), (0x102, 6_000)]),
            60,
            true,
        )
        .unwrap();
    assert_eq!(got_main, home);
    router.release_with_hash(got_main, session);

    let got_c = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x301, 4_000), (0x302, 6_000)]),
            60,
            true,
        )
        .unwrap();
    assert_eq!(got_c, r_c);
    router.release_with_hash(got_c, session);
    assert_router_invariants(&router);
}

/// Under full fleet saturation (`min_active == max_lanes_per_rank`), a
/// returning multiplexed subagent with a deep content prefix match still gets
/// continuous `affinity_slack` on its own warm rank.
#[test]
fn saturated_fleet_grants_affinity_slack_to_returning_multiplexed_subagent() {
    let mut router = DpRankAssigner::new(4, 16, 100_000, 16, 4_096);
    router.set_affinity_slack(4);
    let session = Some(0x51AC_0001u64);
    let sys = 0x6000_0001u64;

    warm_system_on_all_ranks(&mut router, sys, 20_000, 0xD000);

    let r0 = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x1, 4_000)]),
            40,
            true,
        )
        .unwrap();
    let r1 = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x2, 4_000)]),
            40,
            true,
        )
        .unwrap();
    let r_sub = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x3, 4_000)]),
            40,
            true,
        )
        .unwrap();
    assert_ne!(r_sub, r0);
    router.release_with_hash(r_sub, session);

    // Saturate all 4 ranks to `max_lanes_per_rank = 16` while r0 and r1 remain active.
    let saved = router.active_lanes.clone();
    router.active_lanes = vec![16, 16, 16, 16];
    let got = router
        .assign_with_slack_and_content(
            session,
            make_turn_prefix(sys, 20_000, &[(0x3, 4_000), (0x30, 8_000)]),
            60,
            true,
        )
        .expect("returning deep subagent must use affinity_slack on its warm rank");
    assert_eq!(got, r_sub);
    assert_eq!(router.active_lanes[r_sub], 17);

    // Restore lane counts cleanly for invariant check.
    router.release_with_hash(r_sub, session);
    router.active_lanes = saved;
    router.release_with_hash(r0, session);
    router.release_with_hash(r1, session);
    assert_router_invariants(&router);
}
