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

/// Live swarm pathology (`worker-006` / `worker-015`):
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
            interactive: false,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: cell_session,
            content_prefixes: sub_c_t4,
            estimated_pages: 140,
            interactive: false,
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
            interactive: false,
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
            interactive: false,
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
            interactive: false,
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

/// Stress-run reproduction (`worker-068`/`-069`/`-072`/`-107`):
/// a cell runs a parent and 3–4 forked subagents sharing one `prompt_cache_key`,
/// all carrying 100k–232k tokens warm on Card 1.
///
/// 1. Moderate card skew (`+8 > old content_skew 6`, e.g. `[34, 42, 34, 46]`)
///    while sibling forks are active (`concurrent_dup == true`) must keep every
///    large-cache conversation on Card 1.
/// 2. Full card past baseline `affinity_slack` (`active_lanes = [61, 68, 63, 63]`
///    at `max_lanes = 64, affinity_slack = 4`) must grant bounded large-cache
///    extra slack so a 232k conversation queues briefly on Card 1 instead of
///    cold-spilling onto Card 0.
/// 3. Once Card 1 reaches the bounded large-cache slack cap (`64 + 4 + extra`),
///    it spills cleanly to `min_active` so wait stays strictly bounded.
#[test]
fn c149653_shared_key_parent_and_forks_stay_on_busy_warm_card_within_bounded_wait() {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64]);
    router.set_affinity_slack(4);

    let cell_hash = 0x0690_0001u64;
    let cell_key = Some(cell_hash);
    let sys = 0x5150_0001u64;
    warm_system_on_all_ranks(&mut router, sys, 23_040, 0xA000_0000);

    // Warm Parent (232k ≈ 928 KB), ForkA (229k ≈ 916 KB), ForkB (188k ≈ 752 KB),
    // and two active sibling forks on Card 1 (all sharing `cell_key`).
    router.record_affinity(cell_hash, 1);
    let parent_t1 = make_turn_prefix(sys, 23_040, &[(0x1001, 600_000), (0x1002, 305_000)]);
    let fork_a_t1 = make_turn_prefix(sys, 23_040, &[(0x1001, 600_000), (0x2002, 293_000)]);
    let fork_b_t1 = make_turn_prefix(sys, 23_040, &[(0x1001, 600_000), (0x3002, 129_000)]);
    let sib_c = make_turn_prefix(sys, 23_040, &[(0x1001, 600_000), (0x4002, 40_000)]);
    let sib_d = make_turn_prefix(sys, 23_040, &[(0x1001, 600_000), (0x5002, 40_000)]);
    for cp in [parent_t1, fork_a_t1, fork_b_t1, sib_c, sib_d] {
        router.record_content_prefixes(&cp, 1);
    }

    // Hold two sibling forks active on Card 1 so `concurrent_dup == true`.
    let r_c = router
        .assign_with_slack_and_content(cell_key, sib_c, 1_300, true)
        .unwrap();
    let r_d = router
        .assign_with_slack_and_content(cell_key, sib_d, 1_300, true)
        .unwrap();
    assert_eq!(r_c, 1);
    assert_eq!(r_d, 1);
    assert_eq!(router.active_hash_count(cell_key), 2);

    // 1. Live stress-run skew snapshot (`[34, 42, 34, 46]`, Card 1 skew = +8 > old cap 6):
    //    Parent (235k), ForkA (231k), ForkB (190k) MUST all stay on Card 1!
    let saved = router.active_lanes.clone();
    router.active_lanes = vec![34, 42, 34, 46];
    let parent_t2 = make_turn_prefix(
        sys,
        23_040,
        &[(0x1001, 600_000), (0x1002, 305_000), (0x1003, 13_000)],
    );
    let fork_a_t2 = make_turn_prefix(
        sys,
        23_040,
        &[(0x1001, 600_000), (0x2002, 293_000), (0x2003, 8_500)],
    );
    let fork_b_t2 = make_turn_prefix(
        sys,
        23_040,
        &[(0x1001, 600_000), (0x3002, 129_000), (0x3003, 7_600)],
    );
    for (name, cp, pages) in [
        ("parent-235k", parent_t2, 1_840),
        ("fork-a-231k", fork_a_t2, 1_809),
        ("fork-b-190k", fork_b_t2, 1_489),
    ] {
        let got = router
            .assign_with_slack_and_content(cell_key, cp, pages, true)
            .unwrap();
        assert_eq!(
            got, 1,
            "{name} must stay on warm Card 1 under skew=+8 while concurrent_dup=true"
        );
        router.release_with_hash(got, cell_key);
    }

    // 2. Card 1 is full past baseline `affinity_slack` (`64 + 4 = 68`) while
    //    Card 0 has open slots (`[61, 68, 63, 63]`). Parent Turn 3 extends
    //    `parent_t2` (~941 KB ≈ 1,838 cached pages) and gets
    //    `extra_slack = (1838 / 128).min(32).min(24) = 14`, cap = 64 + 4 + 14 = 82.
    let parent_t3 = make_turn_prefix(
        sys,
        23_040,
        &[
            (0x1001, 600_000),
            (0x1002, 305_000),
            (0x1003, 13_000),
            (0x1004, 8_000),
        ],
    );
    router.active_lanes = vec![61, 68, 63, 63];
    let got_slack = router
        .assign_with_slack_and_content(cell_key, parent_t3, 1_856, true)
        .unwrap();
    assert_eq!(
        got_slack, 1,
        "235k conversation must use large-cache extra slack on Card 1 instead of cold-moving to Card 0"
    );
    assert_eq!(router.active_lanes[1], 69);
    router.release_with_hash(got_slack, cell_key);

    // 2b. Full fleet saturation (`[64, 68, 64, 64]`, `min_active == usize::MAX`):
    //     Parent Turn 3b extending `parent_t3` must still admit onto Card 1 via
    //     large-cache extra slack instead of returning `None`.
    let parent_t3b = make_turn_prefix(
        sys,
        23_040,
        &[
            (0x1001, 600_000),
            (0x1002, 305_000),
            (0x1003, 13_000),
            (0x1004, 8_000),
            (0x1005, 8_000),
        ],
    );
    router.active_lanes = vec![64, 68, 64, 64];
    let got_sat = router
        .assign_with_slack_and_content(cell_key, parent_t3b, 1_872, true)
        .expect("full fleet saturation must still grant large-cache extra slack on Card 1");
    assert_eq!(got_sat, 1);
    assert_eq!(router.active_lanes[1], 69);
    router.release_with_hash(got_sat, cell_key);

    // 3. Bounded wait: once Card 1 hits its large-cache slack ceiling (`82`),
    //    Parent Turn 4 spills cleanly to `min_active` (Card 0) instead of queueing forever.
    let parent_t4 = make_turn_prefix(
        sys,
        23_040,
        &[
            (0x1001, 600_000),
            (0x1002, 305_000),
            (0x1003, 13_000),
            (0x1004, 8_000),
            (0x1005, 8_000),
            (0x1006, 8_000),
        ],
    );
    router.active_lanes = vec![61, 82, 63, 63];
    let got_spill = router
        .assign_with_slack_and_content(cell_key, parent_t4, 1_888, true)
        .unwrap();
    assert_eq!(
        got_spill, 0,
        "once Card 1 exceeds its bounded large-cache slack cap, router must spill to min_active"
    );
    router.release_with_hash(got_spill, cell_key);

    router.active_lanes = saved;
    router.release_with_hash(r_c, cell_key);
    router.release_with_hash(r_d, cell_key);
    assert_router_invariants(&router);
}

/// Two distinct returning large-cache conversations sharing one key arriving in
/// the SAME batch (`batch_dup == true`, `a.multiplexed == false`, `active_by_hash == 0`)
/// near `target_bucket` / `max_lanes_per_rank` must BOTH stay on Card 1 (neither
/// rejected by `batch_dup_over_bucket` nor by `is_binding` on their unique warm rank),
/// while a synthetic identical-prompt burst (`match_bytes == total_bytes`) still
/// spreads across quiet cards without consuming `affinity_slack`.
#[test]
fn c149653_same_batch_forks_near_bucket_and_hard_cap_stay_on_warm_card_while_identical_burst_spreads(
) {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64]);
    router.set_affinity_slack(4);

    let cell_hash = 0x0690_0002u64;
    let cell_key = Some(cell_hash);
    let sys = 0x5150_0002u64;
    warm_system_on_all_ranks(&mut router, sys, 23_040, 0xB000_0000);

    router.record_affinity(cell_hash, 1);
    let parent_t1 = make_turn_prefix(sys, 23_040, &[(0xA101, 600_000), (0xA102, 300_000)]);
    let fork_t1 = make_turn_prefix(sys, 23_040, &[(0xA101, 600_000), (0xB102, 160_000)]);
    router.record_content_prefixes(&parent_t1, 1);
    router.record_content_prefixes(&fork_t1, 1);
    assert!(
        !router.affinity.get(&cell_hash).unwrap().multiplexed,
        "precondition: session has never spilled so multiplexed == false"
    );

    // Card 1 sits at 63 (1 slot below both `target_bucket=64` and `max_lanes=64`).
    // Both Parent (230k) and Fork (195k) arrive in the SAME wave (`batch_dup == true`).
    let saved = router.active_lanes.clone();
    router.active_lanes = vec![57, 63, 58, 60];
    let parent_t2 = make_turn_prefix(
        sys,
        23_040,
        &[(0xA101, 600_000), (0xA102, 300_000), (0xA103, 8_000)],
    );
    let fork_t2 = make_turn_prefix(
        sys,
        23_040,
        &[(0xA101, 600_000), (0xB102, 160_000), (0xB103, 8_000)],
    );
    let mut wave = [
        DpLaneBid {
            prefix_hash: cell_key,
            content_prefixes: parent_t2,
            estimated_pages: 1_820,
            interactive: false,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: cell_key,
            content_prefixes: fork_t2,
            estimated_pages: 1_545,
            interactive: false,
            owner: None,
        },
    ];
    router.assign_batch_with_slack(&mut wave, true);
    assert_eq!(
        wave[0].owner,
        Some(1),
        "Parent in same-batch fork wave must not be rejected by is_binding or batch_dup_over_bucket"
    );
    assert_eq!(
        wave[1].owner,
        Some(1),
        "Fork in same-batch fork wave must queue via affinity_slack on Card 1"
    );
    assert_eq!(router.active_lanes[1], 65);
    router.release_with_hash(1, cell_key);
    router.release_with_hash(1, cell_key);

    // Contrasting case: identical-prompt burst (`match_bytes == total_bytes`)
    // arriving when Card 1 is full at `64` must still spread to quiet cards and
    // never use `affinity_slack`.
    let burst_hash = 0xB057_0001u64;
    let burst_key = Some(burst_hash);
    router.record_affinity(burst_hash, 1);
    let exact = make_turn_prefix(sys, 23_040, &[(0xC101, 200_000)]);
    router.record_content_prefixes(&exact, 1);
    router.active_lanes = vec![57, 64, 58, 60];
    let mut burst = [
        DpLaneBid {
            prefix_hash: burst_key,
            content_prefixes: exact,
            estimated_pages: 450,
            interactive: false,
            owner: None,
        },
        DpLaneBid {
            prefix_hash: burst_key,
            content_prefixes: exact,
            estimated_pages: 450,
            interactive: false,
            owner: None,
        },
    ];
    router.assign_batch_with_slack(&mut burst, true);
    assert_eq!(
        router.active_lanes[1], 64,
        "identical-prompt same-batch burst must never overflow full Card 1 via affinity_slack"
    );
    for b in burst {
        let r = b.owner.unwrap();
        assert_ne!(r, 1);
        router.release_with_hash(r, burst_key);
    }

    router.active_lanes = saved;
    assert_router_invariants(&router);
}

/// A long conversation making 15 parallel tool calls in a single turn (+16
/// messages: 1 assistant + 15 tool results) must still hit its prior turn's
/// deep prefix in the sliding tail window of `ContentPrefixes` (`HEAD = 8`,
/// `TAIL = 24`) instead of falling back to the shared preamble on messages 1..8.
#[test]
fn parallel_tool_call_burst_preserves_deep_tail_match_past_sixteen_messages() {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 16, 16_384);
    router.set_affinity_slack(4);
    let cell_hash = 0x7001_0001u64;
    let cell_key = Some(cell_hash);
    let sys = 0x7001_5150u64;
    warm_system_on_all_ranks(&mut router, sys, 23_040, 0xC000_0000);

    // Build a 40-message conversation on Card 1 (~800 KB).
    let mut turns_t1: Vec<(u64, u32)> = (1..=40u64).map(|i| (0x9000 + i, 20_000)).collect();
    let cp_t1 = make_turn_prefix(sys, 23_040, &turns_t1);
    router.record_affinity(cell_hash, 1);
    router.record_content_prefixes(&cp_t1, 1);

    // Simulate a sibling fork that previously ran messages 1..=8 on Card 2 so
    // the shallow head is warm on BOTH Card 1 and Card 2.
    let head_only = make_turn_prefix(sys, 23_040, &turns_t1[..8]);
    router.record_content_prefixes(&head_only, 2);
    router.affinity.get_mut(&cell_hash).unwrap().multiplexed = true;

    // Next turn adds 16 new messages in one step (1 assistant + 15 tool results).
    for j in 41..=56u64 {
        turns_t1.push((0x9000 + j, 2_000));
    }
    let cp_t2 = make_turn_prefix(sys, 23_040, &turns_t1);

    // Card 2 is lighter than Card 1, yet message 40 is warm ONLY on Card 1.
    // With a 24-slot tail window, message 40 remains in `cp_t2`, so Card 1 wins.
    let saved = router.active_lanes.clone();
    router.active_lanes = vec![30, 42, 30, 30];
    let got = router
        .assign_with_slack_and_content(cell_key, cp_t2, 1_700, true)
        .unwrap();
    assert_eq!(
        got, 1,
        "16-message parallel tool burst must still match message 40 on Card 1"
    );
    router.release_with_hash(got, cell_key);
    router.active_lanes = saved;
    assert_router_invariants(&router);
}

/// Single-key large-cache conversations stay on their warm card under skew or
/// full-rank pressure, whereas compacted conversations (only fleet-wide shared
/// system prompt warm -> `matched_bytes_on_rank == 0`) and small conversations
/// (< 32k tokens) keep baseline skew and slack bounds.
#[test]
fn single_key_large_cache_vs_compacted_and_small_conversations() {
    let mut router = DpRankAssigner::new(4, 64, 100_000, 16, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64]);
    router.set_affinity_slack(4);

    let sys = 0x8000_0001u64;
    warm_system_on_all_ranks(&mut router, sys, 23_040, 0xD000_0000);

    let big_hash = 0x8000_B160u64;
    let small_hash = 0x8000_53A1u64;
    let big_key = Some(big_hash);
    let small_key = Some(small_hash);
    router.record_affinity(big_hash, 1);
    router.record_affinity(small_hash, 1);
    let big_t1 = make_turn_prefix(sys, 23_040, &[(0xD101, 800_000)]);
    let small_t1 = make_turn_prefix(sys, 23_040, &[(0xD201, 20_000)]);
    router.record_content_prefixes(&big_t1, 1);
    router.record_content_prefixes(&small_t1, 1);

    let saved = router.active_lanes.clone();

    // 1. Skew = +20 (> baseline max_skew = 16): 200k conversation stays on Card 1,
    //    while 10k conversation obeys baseline max_skew and spills to Card 0.
    router.active_lanes = vec![40, 60, 42, 44];
    let big_t2 = make_turn_prefix(sys, 23_040, &[(0xD101, 800_000), (0xD102, 8_000)]);
    let got_big = router
        .assign_with_slack_and_content(big_key, big_t2, 1_620, true)
        .unwrap();
    assert_eq!(
        got_big, 1,
        "200k single-key conversation must stay on Card 1 at skew=+20"
    );
    router.release_with_hash(got_big, big_key);

    let small_t2 = make_turn_prefix(sys, 23_040, &[(0xD201, 20_000), (0xD202, 4_000)]);
    let got_small = router
        .assign_with_slack_and_content(small_key, small_t2, 92, true)
        .unwrap();
    assert_eq!(
        got_small, 0,
        "small (<32k) conversation must still obey baseline max_skew=16"
    );
    router.release_with_hash(got_small, small_key);

    // 2. Full Card 1 at `64 + 4 = 68`: 200k conversation uses extra slack on Card 1,
    //    whereas a compacted turn under `big_key` (only fleet-wide `sys` matches,
    //    `matched_bytes_on_rank == 0`) spills cleanly to Card 0.
    router.active_lanes = vec![60, 68, 62, 62];
    let got_big_slack = router
        .assign_with_slack_and_content(big_key, big_t2, 1_620, true)
        .unwrap();
    assert_eq!(
        got_big_slack, 1,
        "200k conversation must use large-cache extra slack at 68"
    );
    router.release_with_hash(got_big_slack, big_key);

    let compacted = make_turn_prefix(sys, 23_040, &[(0xC039_AC70, 260_000)]);
    let got_compacted = router
        .assign_with_slack_and_content(big_key, compacted, 560, true)
        .unwrap();
    assert_eq!(
        got_compacted, 0,
        "compacted conversation with zero rank-specific cache must not consume large-cache extra slack"
    );
    router.release_with_hash(got_compacted, big_key);

    router.active_lanes = saved;
    assert_router_invariants(&router);
}

/// Narrow mode protects large-cache conversations past `narrow_skew = 2` while
/// keeping small conversations within `narrow_skew = 2`, and explicit zero-skew /
/// zero-slack configs stay strict even for 230k conversations.
#[test]
fn narrow_large_cache_protection_and_strict_zero_skew_zero_slack_configs() {
    let mut narrow = DpRankAssigner::new(4, 64, 100_000, 16, 16_384);
    let sys = 0x8500_0001u64;
    warm_system_on_all_ranks(&mut narrow, sys, 23_040, 0xE000_0000);
    let key_hash = 0x8500_1111u64;
    let small_hash = 0x8500_2222u64;
    let key = Some(key_hash);
    let small_key = Some(small_hash);
    narrow.record_affinity(key_hash, 1);
    narrow.record_affinity(small_hash, 1);
    let big_t1 = make_turn_prefix(sys, 23_040, &[(0xE101, 800_000)]);
    let small_t1 = make_turn_prefix(sys, 23_040, &[(0xE201, 20_000)]);
    narrow.record_content_prefixes(&big_t1, 1);
    narrow.record_content_prefixes(&small_t1, 1);

    let saved = narrow.active_lanes.clone();
    narrow.active_lanes = vec![2, 7, 2, 2]; // skew = +5 (> narrow_skew = 2)
    let big_t2 = make_turn_prefix(sys, 23_040, &[(0xE101, 800_000), (0xE102, 8_000)]);
    let got_big = narrow
        .assign_narrow_balanced_with_content(key, big_t2, 1_620)
        .unwrap();
    assert_eq!(
        got_big, 1,
        "Narrow mode must keep 200k conversation on owner at skew=+5"
    );
    narrow.release_with_hash(got_big, key);

    let small_t2 = make_turn_prefix(sys, 23_040, &[(0xE201, 20_000), (0xE202, 4_000)]);
    let got_small = narrow
        .assign_narrow_balanced_with_content(small_key, small_t2, 92)
        .unwrap();
    assert_ne!(
        got_small, 1,
        "Narrow mode must still enforce narrow_skew=2 for small prompts"
    );
    narrow.release_with_hash(got_small, small_key);
    narrow.active_lanes = saved;
    assert_router_invariants(&narrow);

    // Explicit `max_skew == 0` and `affinity_slack == 0` remain strict.
    let mut strict = DpRankAssigner::new(4, 64, 100_000, 0, 16_384);
    warm_system_on_all_ranks(&mut strict, sys, 23_040, 0xF000_0000);
    strict.record_affinity(key_hash, 1);
    strict.record_content_prefixes(&big_t1, 1);
    strict.active_lanes = vec![10, 11, 10, 10];
    let got_strict_skew = strict
        .assign_with_slack_and_content(key, big_t2, 1_620, true)
        .unwrap();
    assert_ne!(
        got_strict_skew, 1,
        "explicit max_skew == 0 must remain strict"
    );
    strict.release_with_hash(got_strict_skew, key);

    strict.active_lanes = vec![63, 64, 63, 63];
    let got_strict_slack = strict
        .assign_with_slack_and_content(key, big_t2, 1_620, true)
        .unwrap();
    assert_ne!(
        got_strict_slack, 1,
        "explicit affinity_slack == 0 must remain strict"
    );
    strict.release_with_hash(got_strict_slack, key);
    strict.active_lanes = vec![0; 4];
    assert_router_invariants(&strict);
}
