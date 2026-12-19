//! The KV page pool: admission, refusal, growth, eviction at the plan boundary, and the status surface.
use super::*;

/// The per-lane default slice follows the backing, not the declared table
/// row. 8,208 backed pages over four lanes is 2,052 per lane; a 32-lane
/// boot that maps 65,536 pages gets 2,048 per lane (1,010 pages of 128k
/// between two such lanes), where the declared 8,192-entry row would have
/// handed out 256 and refused the request by construction.
#[test]
fn the_page_stride_follows_the_backing() {
    assert_eq!(pages_per_request_for(16384, 4, Some(8208)), 2052);
    assert_eq!(pages_per_request_for(16384, 4, None), 4096);
    assert_eq!(pages_per_request_for(16384, 4, Some(100)), 25);
    assert_eq!(pages_per_request_for(0, 4, Some(8208)), 2052);
    assert_eq!(pages_per_request_for(8192, 32, Some(65_536)), 2048);
    assert_eq!(lane_page_ceiling_for(Some(8208), 2052, 0), Some(8208));
    assert_eq!(lane_page_ceiling_for(Some(8208), 2052, 3), Some(8208));
    assert_eq!(lane_page_ceiling_for(None, 4096, 3), None);
}

/// The ticket's capacity proof at the admission seam: a 32-lane boot that
/// maps the 8 GiB pool (73,728 pages here) places 32 concurrent
/// 129,280-token windows (1,010 pages each, 32,320 total) without overlap.
/// The same window is placed at a one-lane boot. A request past the pool
/// gets the typed `context_limit` with the real page math, and a request
/// that only loses to a live lane waits instead of being refused.
#[test]
fn a_128k_window_fits_at_width_32_and_past_the_pool_it_is_typed() {
    const PAGE_TOKENS: u32 = 128;
    const PROMPT: usize = 131_072;
    const BUDGET: u32 = 256;
    const PAGES: usize = 1_010;
    const BACKED: u64 = 73_728;
    let empty = std::collections::VecDeque::new();

    // One lane gets the whole pool.
    match place_page_window(PAGE_TOKENS, PROMPT, BUDGET, Some(BACKED), &empty, &[]) {
        PagePlacement::Fit(0) => {}
        _ => panic!("a 128k window must start at page 0 when the pool is empty"),
    }

    // 32 lanes, each with the same request: every placement is disjoint and
    // inside the backing.
    let mut active: Vec<(i64, usize)> = Vec::new();
    for lane in 0..32 {
        match place_page_window(PAGE_TOKENS, PROMPT, BUDGET, Some(BACKED), &empty, &active) {
            PagePlacement::Fit(base) => {
                assert!(
                    base >= 0 && base as u64 + PAGES as u64 <= BACKED,
                    "lane {lane} base {base} is outside the backing"
                );
                active.push((base, PAGES));
            }
            _ => panic!("lane {lane} must be admitted at width 32"),
        }
    }
    let mut sorted = active.clone();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        assert!(
            pair[0].0 + pair[0].1 as i64 <= pair[1].0,
            "windows overlap: {pair:?}"
        );
    }
    assert_eq!(sorted.last().copied(), Some((31_310, PAGES)));

    // Genuinely past the whole pool: 9,500,001 tokens need 74,219 pages,
    // more than the 73,728 this boot mapped. This is the typed refusal,
    // not a static-slice construction.
    match place_page_window(PAGE_TOKENS, 9_500_000, 1, Some(BACKED), &empty, &[]) {
        PagePlacement::TooLarge(e) => {
            let message = e.to_string();
            assert!(
                message.contains("needs 74219 pages of 128 tokens"),
                "{message}"
            );
            assert!(message.contains("mapped 73728 pages"), "{message}");
        }
        _ => panic!("an over-pool request must be refused"),
    }

    // The pool could hold it, but a live lane leaves no room: wait, do not
    // refuse. Once that lane finishes the same call fits at page 0.
    match place_page_window(
        PAGE_TOKENS,
        PROMPT,
        BUDGET,
        Some(2_000),
        &empty,
        &[(0, 1_500)],
    ) {
        PagePlacement::Wait => {}
        _ => panic!("a blocked window must wait for pages"),
    }
    match place_page_window(PAGE_TOKENS, PROMPT, BUDGET, Some(2_000), &empty, &[]) {
        PagePlacement::Fit(0) => {}
        _ => panic!("the same window fits once the live lane is gone"),
    }
}

/// The paged boot is opt-in and fails closed: each unsupported fact is refused
/// by name before the listener exists, and a valid boot fixes the capacity.
/// Speculation is not one of those facts: an `--mtp` boot takes the same pool.
#[test]
fn the_paged_boot_refuses_every_unstated_prerequisite_by_name() {
    let valid = || {
        kv_pool_boot(
            2_000,
            true,
            false,
            16,
            16,
            true,
            16_384,
            40_000,
            Some(backed_pages(8_208)),
        )
    };
    assert_eq!(
        valid(),
        Ok(Some(KvPoolBoot {
            capacity_pages: 2_000,
            page_tokens: 16,
            page_table_reach: 16_384,
        }))
    );
    assert_eq!(
        kv_pool_boot(0, true, false, 16, 16, true, 16_384, 0, None),
        Ok(None),
        "0 is the flag's default and means the legacy path"
    );
    let refuse = |requested, contract, prefix, cache, serving, table, reach, ctx, backed| {
        kv_pool_boot(
            requested, contract, prefix, cache, serving, table, reach, ctx, backed,
        )
        .expect_err("must refuse")
    };
    assert!(refuse(
        1,
        false,
        false,
        16,
        16,
        true,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("--contract"));
    assert!(refuse(
        1,
        true,
        false,
        0,
        0,
        true,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("cache.page_tokens"));
    assert!(refuse(
        1,
        true,
        false,
        16,
        32,
        true,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("page size disagrees"));
    assert!(refuse(
        1,
        true,
        false,
        16,
        16,
        false,
        16_384,
        40_000,
        Some(backed_pages(8))
    )
    .contains("page_tables"));
    assert!(refuse(1, true, false, 16, 16, true, 16_384, 40_000, None).contains("mapped none"));
    assert!(refuse(
        9_000,
        true,
        false,
        16,
        16,
        true,
        16_384,
        40_000,
        Some(backed_pages(8_208))
    )
    .contains("exceeds"));
    assert!(refuse(
        1,
        true,
        false,
        16,
        16,
        true,
        2_000,
        40_000,
        Some(backed_pages(8_208))
    )
    .contains("page_tables row holds 2000"));
}

/// Admission is all-or-nothing and names the shortfall. A request that fits
/// leases exactly its pages; a second one that needs more than remains is
/// refused without taking a partial slice, and a dropped lease returns the
/// pages (the cancellation path).
#[test]
fn a_pooled_admission_leases_its_window_and_refuses_with_the_shortfall() {
    let pool = PagePool::new(4);
    let admitted = kv_pool_lease_request(&pool, 16, 30, 1).expect("2 of 4 pages fit");
    assert_eq!(admitted.ids, vec![0, 1]);
    assert_eq!(admitted.lease.len(), 2);
    assert_eq!(pool.in_use(), 2);

    let refused =
        kv_pool_lease_request(&pool, 16, 40, 8).expect_err("3 pages do not fit the 2 that remain");
    assert_eq!(
        refused,
        KvPoolExhausted {
            wanted: 3,
            available: 2
        }
    );
    assert!(refused.to_string().contains("short by 1"), "{refused}");
    assert_eq!(pool.in_use(), 2, "the refusal took nothing");

    drop(admitted);
    assert_eq!(pool.free_pages(), 4, "a cancelled request leaked nothing");
}

/// The acceptance burst: eight short lanes never need the 40k x 8
/// reservation. The pool holds eight 249-page lanes, frees every burst and
/// yields the same ids next time; a ninth lane is refused, not aliased.
#[test]
fn an_eight_lane_short_burst_reuses_pages_inside_a_tenth_of_the_old_reservation() {
    let page_tokens = 16;
    let short_pages = page_count_for(page_tokens, 3_968, 1);
    assert_eq!(short_pages, 249);
    let pool = PagePool::new(8 * short_pages);
    let old_reservation_pages = page_count_for(page_tokens, 40_000, 1) * 8;
    assert!(
        old_reservation_pages > pool.capacity() * 10,
        "the old sizing would reserve {old_reservation_pages} pages for the same plan"
    );

    let mut peak = 0usize;
    let mut first_id = None;
    for round in 0..20 {
        let mut leases = Vec::new();
        for _ in 0..8 {
            leases.push(pool.lease(short_pages).expect("eight short lanes fit"));
        }
        peak = peak.max(pool.in_use());
        assert!(peak <= pool.capacity());
        assert_eq!(pool.free_pages(), 0, "8 lanes x 249 pages fills the pool");
        match &first_id {
            None => first_id = Some(leases[0].pages().to_vec()),
            Some(first) => assert_eq!(
                leases[0].pages(),
                first.as_slice(),
                "the same burst must reuse the same ids in round {round}"
            ),
        }
        let ninth = pool
            .lease(short_pages)
            .expect_err("a ninth lane does not fit");
        assert_eq!(ninth.available, 0);
        assert_eq!(ninth.wanted, short_pages);
        drop(leases);
        assert_eq!(pool.free_pages(), pool.capacity(), "round {round} leaked");
    }
    assert_eq!(peak, 8 * short_pages);
    assert!(peak * 10 <= old_reservation_pages);
    assert_eq!(pool.watermark(), peak);
}

/// The official reservation: fourteen 165k-token agent prompts with a 384k
/// `max_tokens` fit a real 73 728-page pool because each lane reserves its
/// prompt plus one answer page, not the whole answer window. The eager
/// reservation needed 60 060 pages for the same burst.
#[test]
fn fourteen_agent_lanes_fit_the_real_pool_at_384k_max_tokens() {
    let pool = PagePool::new(73_728);
    let needs = vec![pooled_admission_pages(128, 165_000, 384_000, 0, true); 14];
    assert!(
        needs.iter().all(|&need| need == 1_291),
        "prompt + one 128-token page: {needs:?}"
    );
    let leases = pool
        .lease_wave(&needs)
        .expect("fourteen quantum lanes fit the real pool");
    assert_eq!(leases.len(), 14);
    assert_eq!(pool.in_use(), 18_074);
    assert_eq!(pool.in_use(), 1_291 * 14);

    let eager = page_count_for(128, 165_000, 384_000);
    assert_eq!(
        eager, 4_290,
        "the old reservation reserved the whole window"
    );
    assert_eq!(eager * 14, 60_060);
    assert!(
        pool.in_use() < eager * 14,
        "the quantum rule reserves {} of {} eager pages",
        pool.in_use(),
        eager * 14
    );

    // The prompt floor is the pages the prompt alone occupies; quantum adds
    // exactly one page of answer.
    assert_eq!(
        pooled_admission_pages(128, 453_000, 384_000, 0, false),
        3_540
    );
    assert_eq!(
        pooled_admission_pages(128, 453_000, 384_000, 0, true),
        3_541
    );
    // A hit subtracts the pages its cached entry already owns.
    assert_eq!(
        pooled_admission_pages(128, 165_000, 384_000, 1_000, true),
        291
    );
    drop(leases);
}

/// The reservation question at the new omitted-limit rule: when the client
/// omits `max_tokens` the budget is the served window minus the prompt (the
/// declared context, 1,048,576 on the live package, lowered to the mapped KV).
/// The pooled chat path clamps the answer term to one page, so that budget
/// reserves prompt pages + 1 and the pool's lane count is unchanged; the static
/// path and the written-once-table arms reserve the whole window, which on a
/// boot that backs every page is the declared window (8,192 pages at 128
/// tokens) whatever the prompt.
#[test]
fn an_omitted_million_token_budget_reserves_one_answer_page_on_the_pooled_path() {
    const DECLARED: usize = 1_048_576;
    for prompt in [1_000usize, 165_000, 900_000] {
        let budget = (DECLARED - prompt) as u32;
        assert_eq!(
            pooled_admission_pages(128, prompt, budget, 0, true),
            prompt.div_ceil(128) + 1,
            "{prompt}: the pooled lease is prompt pages plus one answer page"
        );
        assert_eq!(
            page_count_for(128, prompt, budget),
            DECLARED / 128,
            "{prompt}: the static claim is the whole declared window"
        );
    }
    // The live pool is about 15.6M tokens (121,875 pages at 128 tokens). The
    // pooled arm still fits its 32-lane ceiling; the static arm's 8,192-page
    // claim admits 14 lanes.
    const POOL: usize = 121_875;
    let pooled = pooled_admission_pages(128, 165_000, (DECLARED - 165_000) as u32, 0, true);
    assert_eq!(pooled, 1_291);
    assert_eq!(14 * pooled, 18_074);
    assert_eq!(14 * (DECLARED / 128), 114_688);
    assert_eq!(
        POOL / (DECLARED / 128),
        14,
        "the static claim fits 14 lanes, not the 32-lane ceiling"
    );
    let pool = PagePool::new(POOL);
    let leases = pool
        .lease_wave(&vec![pooled; 32])
        .expect("the pooled arm still fits a 32-lane wave");
    assert_eq!(pool.in_use(), 32 * pooled);
    drop(leases);
}

/// The replay-8 boot's 124,143-page pool at the three owner prompt sizes
/// with the clients' 384k `max_tokens`. The quantum rule admits 96 / 66 / 35
/// lanes; the next lane is the first KV refusal. The eager full-window rule
/// would have admitted 28 / 25 / 18. `--max-batch 32` is a separate,
/// tighter ceiling at every size (tested below).
#[test]
fn the_replay_eight_pool_admits_96_66_35_lanes_at_384k_max_tokens() {
    const POOL: usize = 124_143;
    for (prompt, quantum, eager, eager_lanes, lanes) in [
        (165_000usize, 1_291usize, 4_290usize, 28usize, 96usize),
        (240_000, 1_876, 4_875, 25, 66),
        (453_000, 3_541, 6_540, 18, 35),
    ] {
        assert_eq!(
            pooled_admission_pages(128, prompt, 384_000, 0, true),
            quantum,
            "{prompt}: prompt plus one page"
        );
        assert_eq!(
            page_count_for(128, prompt, 384_000),
            eager,
            "{prompt}: the eager full-window lease"
        );
        assert_eq!(POOL / quantum, lanes, "{prompt}: quantum lanes in the pool");
        assert_eq!(
            POOL / eager,
            eager_lanes,
            "{prompt}: the pre-KVRESERVE full-window lanes"
        );
        assert!(
            (lanes + 1) * quantum > POOL,
            "{prompt}: lane {} is the first KV refusal",
            lanes + 1
        );

        let pool = PagePool::new(POOL);
        let leases = pool
            .lease_wave(&vec![quantum; lanes])
            .expect("the last legal quantum cohort fits");
        assert_eq!(pool.in_use(), lanes * quantum);
        drop(leases);
        let refused = pool
            .lease_wave(&vec![quantum; lanes + 1])
            .expect_err("one past the pool is a typed refusal");
        assert_eq!(refused.wanted, (lanes + 1) * quantum);
        assert_eq!(refused.available, POOL);
        assert_eq!(
            refused.shortfall(),
            (lanes + 1) * quantum - POOL,
            "{prompt}: the first refusal is short one more lane"
        );
    }
}

/// `--max-batch 32` binds before the pool at all three prompt sizes: 33
/// lanes still fit 124,143 pages, so lane 33 is a slot wait (the continuous
/// boundary returns `Wait`/`Retry`), not a `503 kv_pool_exhausted`. At 453k
/// the pool itself admits 35; the 36th lane would be the first KV refusal.
#[test]
fn the_batch_cap_binds_before_the_pool_at_the_replay_eight_defaults() {
    const POOL: usize = 124_143;
    for (_prompt, quantum) in [
        (165_000usize, 1_291usize),
        (240_000, 1_876),
        (453_000, 3_541),
    ] {
        let pool = PagePool::new(POOL);
        let leases = pool
            .lease_wave(&vec![quantum; 33])
            .expect("a 33rd lane fits the 124,143-page pool");
        assert_eq!(leases.len(), 33);
        drop(leases);
    }

    let pool = PagePool::new(POOL);
    assert!(pool.lease_wave(&vec![3_541; 35]).is_ok());
    assert_eq!(
        pool.lease_wave(&vec![3_541; 36])
            .expect_err("36 x 3,541 pages exceeds the pool")
            .shortfall(),
        36 * 3_541 - POOL
    );

    // The rank's slot check, not the pool, is what parks the 33rd lane.
    let mut lives = Vec::with_capacity(32);
    for slot in 0..32 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lives.push(lane);
    }
    assert_eq!(
        free_slot_for_lanes(&lives, 32),
        None,
        "a full 32-lane live set has no admission slot"
    );
    assert_eq!(free_slot_for_lanes(&lives[..31], 32), Some(31));
}

/// #505 priced 96 resident 164k sessions at the same 124,143-page pool. A
/// 32-lane live set is inside that bound, not additive: cold lanes own their
/// prompt pages, and a warm lane's hit pins its entry plus one answer page.
/// The total is 96 / 66 / 35 sessions; the entries left beside 32 cold lanes
/// are 64 / 34 / 3, and beside 32 warm hits all 96 / 66 / 35 stay resident.
#[test]
fn thirty_two_live_lanes_fit_inside_the_96_66_35_session_bound() {
    const POOL: usize = 124_143;
    for (prompt, quantum, total) in [
        (164_000usize, 1_283usize, 96usize),
        (165_000, 1_291, 96),
        (240_000, 1_876, 66),
        (453_000, 3_541, 35),
    ] {
        let stored = prompt.div_ceil(128);
        assert_eq!(
            32 * quantum + (total - 32) * stored,
            total * stored + 32,
            "{prompt}: the live lanes are the same 32 sessions"
        );
        assert!(
            total * stored + 32 <= POOL,
            "{prompt}: {total} sessions plus 32 answer pages fit"
        );
        assert!(
            (total + 1) * stored + 32 > POOL,
            "{prompt}: session {} is the first capacity eviction",
            total + 1
        );
        assert_eq!(
            (POOL - 32 * quantum) / stored,
            total - 32,
            "{prompt}: cold lanes leave this many entries"
        );
        assert_eq!(32 + (POOL - 32 * quantum) / stored, total);
    }

    // The measured fleet: 36 sessions at the 164k median, 20 live at the
    // replay-8 peak, is 37.2 % of the pool and far from the 96 wall.
    let fleet_pages = 36 * 164_000usize.div_ceil(128) + 20;
    assert!(
        fleet_pages < POOL * 2 / 5,
        "36 x 1,282 + 20 = {fleet_pages} is 37.2% of the pool"
    );
}

/// A KV-pool refusal is the typed 503 the KVRESERVE arm promised; it never
/// carries `Retry-After` and never becomes the front's queue-full 429. The
/// 429 remains the queue bound's answer (`reject_queue_full`).
#[test]
fn a_pool_refusal_is_a_503_and_never_a_429_queue_full() {
    let error = anyhow::Error::new(KvPoolExhausted {
        wanted: 1_291,
        available: 1_290,
    });
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"kv_pool_exhausted\""), "{body}");
    assert!(!body.contains("queue_full"), "{body}");
    assert_eq!(retry_after_for(&error), None, "not the 429 contract");
}

/// A pooled lane leases its admission window and grows by exactly one page
/// when the next token crosses a page boundary, using the production
/// `PageLease::append` primitive so the ids keep one ownership epoch.
#[test]
fn a_pooled_lane_grows_one_page_at_a_boundary() {
    let pool = PagePool::new(8);
    let admitted = pooled_admission_pages(64, 60, 400, 0, true);
    assert_eq!(admitted, 2, "60 prompt tokens plus one 64-token page");
    let mut lease = pool.lease(admitted).expect("the admission window fits");
    let tag = lease.tag();
    let first = lease.pages().to_vec();
    assert_eq!(first.len(), 2);

    // Inside the reserved window no growth is due.
    assert_eq!(pages_through(64, 60 + 1), 1);
    assert_eq!(pages_through(64, 128), 2);
    assert_eq!(pages_through(64, 128 + 1), 3);
    let missing = pages_through(64, 128 + 1).saturating_sub(lease.len());
    assert_eq!(missing, 1, "the 129th token needs the third page");

    let mut tail = pool.lease(missing).expect("the pool grows one page");
    lease
        .append(&mut tail)
        .expect("append is the growth primitive");
    assert!(tail.is_empty(), "append moved every tail page");
    assert_eq!(lease.len(), 3);
    assert_eq!(
        lease.pages()[..2],
        first[..],
        "the prefix ids keep their order"
    );
    assert!(
        first.iter().all(|id| !lease.pages()[2..].contains(id)),
        "the appended page is disjoint from the admission pages"
    );
    assert_eq!(
        lease.tag(),
        tag,
        "append re-tags the tail to the admission lease's epoch"
    );
    assert_eq!(pool.in_use(), 3);
}

/// A pool refusal ends the lane that could not grow, never the wave: the
/// refused lease names the shortfall and takes nothing, a sibling's lease is
/// untouched, and the ended lane reports `finish_reason: "length"` with the
/// pool detail on the reply.
#[test]
fn pool_exhaustion_ends_a_lane_at_length_not_the_wave() {
    let pool = PagePool::new(2);
    let lane_lease = pool
        .lease(pooled_admission_pages(64, 60, 400, 0, true))
        .expect("the admission window fits");
    let before = lane_lease.pages().to_vec();
    assert_eq!(before.len(), 2);
    let refused = pool.lease(1).expect_err("the pool has no free page");
    assert_eq!(
        refused,
        KvPoolExhausted {
            wanted: 1,
            available: 0
        }
    );
    assert_eq!(
        lane_lease.pages(),
        before.as_slice(),
        "a refused growth leaves the sibling's lease untouched"
    );
    assert_eq!(pool.in_use(), 2);

    // The growth hook's end state is done but not stopped, which the reply
    // renderer maps to "length"; the extension block names the cause.
    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(pool);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.done = true;
    lane.stopped = false;
    lane.finish_detail = Some("kv_pool_pages_exhausted");
    lane.pool_lease = Some(lane_lease);
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert!(first_error.is_none(), "an exhausted lane is not a failure");

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply:?}");
    let body = json_body(&reply);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["ember"]["finish_detail"], "kv_pool_pages_exhausted",
        "the reply names why the lane ended early"
    );
}

/// The production growth hook, not a hand-built end state: a lane whose
/// next page the pool cannot fund is removed from the live set, marked
/// done-not-stopped, and named `kv_pool_pages_exhausted`; the hook returns
/// it so the wave finishes it without aborting its siblings.
#[test]
fn a_pool_exhausted_growth_hook_ends_only_that_lane() {
    let pool = PagePool::new(2);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    let lease = pool.lease(2).expect("the whole two-page pool");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    // 32 prompt tokens at 16 tokens/page need page index 2 for the next
    // write; the lane owns two pages, so the hook asks for a third.
    lane.ids = vec![1; 32].into();
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    lane.steps = 0;
    let mut live = vec![lane];

    let ended = serving.grow_decode_pages(&mut live);
    assert!(live.is_empty(), "the exhausted lane leaves the live set");
    assert_eq!(ended.len(), 1);
    assert!(ended[0].done, "the lane is finished");
    assert!(
        !ended[0].stopped,
        "not a model stop: the renderer maps it to length"
    );
    assert_eq!(
        ended[0].finish_detail,
        Some("kv_pool_pages_exhausted"),
        "the typed reason travels with the lane"
    );
    // The returned lane still holds its lease; dropping it at the lane
    // finalizer returns every page.
    drop(ended);
    assert_eq!(pool.free_pages(), 2, "the ended lane returns its lease");
}

/// Review B1: growth exhaustion is a world decision. Four rank servings
/// hold the same two lanes with the same pool capacity; one rank's free
/// pages are spent by a resident prefix, so it cannot fund lane 1's next
/// page. Each rank reports its own growth verdict, the step plan ends lane 1
/// on all four at the same boundary, the client gets 200 + `length` + the
/// pool detail, and lane 0 keeps its grown page and decodes on every rank.
#[test]
fn a_pool_shortage_on_one_rank_ends_the_lane_on_all_four_and_the_sibling_decodes() {
    use crate::launch_plan::RetireReason;
    use crate::rank_group::RankWorld;
    use std::sync::Arc;

    const RANKS: usize = 4;
    let world = Arc::new(
        RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world"),
    );
    // Rank -> (serving, lives, clients, resident hold). Capacity is 16 on
    // every rank; rank 1's hold leaves one free page where its peers leave
    // twelve, so it runs out of growth pages first.
    let mut servings = Vec::new();
    let mut lives: Vec<Vec<Live>> = Vec::new();
    let mut clients: Vec<Vec<TcpStream>> = Vec::new();
    let mut holds = Vec::new();
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.max_tokens = 1_000_000;
        let pool = PagePool::new(16);
        let mut rank_lives = Vec::new();
        let mut rank_clients = Vec::new();
        for slot in 0..2i64 {
            let (conn, client) = pair();
            let mut lane = test_live(conn);
            lane.slot = slot;
            lane.ids = vec![1; 32].into();
            lane.budget = 4096;
            // Not the sampler's `-1` settle sentinel.
            lane.pending = 0;
            lane.streaming = false;
            // 32 prompt tokens + 16 committed steps = 48; the next token
            // crosses into page 3, so the lane owns two pages and asks for
            // one more.
            lane.steps = 15;
            let lease = pool.lease(2).expect("two admission pages");
            lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
            lane.pool_lease = Some(lease);
            rank_lives.push(lane);
            rank_clients.push(client);
        }
        assert_eq!(pool.free_pages(), 12);
        let hold = if rank == 1 {
            Some(pool.lease(11).expect("the resident prefix keeps 11 pages"))
        } else {
            None
        };
        serving.kv_pool = Some(pool);
        servings.push(serving);
        lives.push(rank_lives);
        clients.push(rank_clients);
        holds.push(hold);
    }
    // One plan round: every rank grows what it can and reports the rest.
    let mut reports = Vec::new();
    for (rank, serving) in servings.iter_mut().enumerate() {
        let short = serving.grow_planned_decode_pages(&mut lives[rank]);
        assert_eq!(short.is_empty(), rank != 1, "rank {rank} growth verdict");
        if rank == 1 {
            assert_eq!(short.iter().copied().collect::<Vec<_>>(), vec![1]);
        }
        reports.push(serving.plan_report(&lives[rank], &[], 1, false, &short));
    }
    let plans: Vec<Arc<crate::launch_plan::StepPlan>> = {
        let mut threads = Vec::new();
        for (rank, report) in reports.into_iter().enumerate() {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                world.plan_step(rank, 7, report).expect("a world plan")
            }));
        }
        threads
            .into_iter()
            .map(|thread| thread.join().expect("a rank thread"))
            .collect()
    };
    for plan in &plans {
        assert_eq!(plan.lanes, vec![0], "only the funded lane launches");
        assert_eq!(
            plan.retire.get(&1),
            Some(&RetireReason::PoolExhausted),
            "the plan ends the lane on the whole world"
        );
        assert_eq!(plan.retire.len(), 1);
    }
    // Every rank applies the same plan: lane 1 ends at length, lane 0 keeps
    // its grown lease.
    for rank in 0..RANKS {
        let mut first_error = None;
        servings[rank].retire_planned_lanes(&mut lives[rank], &mut first_error, &plans[rank]);
        assert!(
            first_error.is_none(),
            "rank {rank} reported the end as a failure"
        );
        assert_eq!(lives[rank].len(), 1, "rank {rank} kept its sibling");
        assert_eq!(lives[rank][0].slot, 0);
        assert_eq!(
            lives[rank][0].pages.len(),
            3,
            "rank {rank} grew the sibling's page table"
        );
        let reply = read_reply(clients[rank].remove(1));
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 200"),
            "rank {rank}: {reply:?}"
        );
        let body = json_body(&reply);
        assert_eq!(body["choices"][0]["finish_reason"], "length", "rank {rank}");
        assert_eq!(
            body["ember"]["finish_detail"], "kv_pool_pages_exhausted",
            "rank {rank}"
        );
        assert_eq!(
            servings[rank].metrics.kv_pool_growth_ended, 1,
            "rank {rank} counts the world's end"
        );
    }
    // The world never aborted: the gate has no failure, and the survivor
    // still owns a live lease on every rank.
    assert!(world.abort_reason().is_none());
    assert!(lives.iter().all(|rank| rank[0].pool_lease.is_some()));
    drop(holds); // the resident prefix's lease is not a lane end
}

/// The status surface names capacity, current use, the monotonic watermark and
/// the last/max per-request page counts, with or without a pool.
#[test]
fn the_status_surface_reports_pool_capacity_watermark_and_request_pages() {
    let pool = PagePool::new(8);
    let mut lease = pool.lease(3).expect("three pages");
    let body = metrics_body_with_pool(&Metrics::default(), Some(&pool));
    for expected in [
        "ember_kv_pool_capacity_pages 8",
        "ember_kv_pool_used_pages 3",
        "ember_kv_pool_free_pages 5",
        "ember_kv_pool_watermark_pages 3",
        "ember_kv_pool_request_pages_last 3",
        "ember_kv_pool_request_pages_max 3",
        "ember_kv_pool_requests_total 1",
        "ember_kv_pool_pages_leased_total 3",
        "ember_kv_pool_exhausted_total 0",
    ] {
        assert!(body.contains(expected), "missing {expected:?} in\n{body}");
    }
    lease.free().expect("free");
    let body = metrics_body_with_pool(&Metrics::default(), Some(&pool));
    assert!(body.contains("ember_kv_pool_used_pages 0"), "{body}");
    assert!(
        body.contains("ember_kv_pool_watermark_pages 3"),
        "the watermark is the run's peak, not the current use: {body}"
    );
    let off = metrics_body(&Metrics::default());
    assert!(
        !off.contains("ember_kv_pool"),
        "the default /metrics body must not gain pool series: {off}"
    );
}

/// A typed pool refusal that escapes a handler is a 503 with the stable public
/// code and the shortfall in the message.
#[test]
fn a_kv_pool_refusal_is_a_503_naming_the_shortfall() {
    let err = anyhow::Error::new(KvPoolExhausted {
        wanted: 10,
        available: 4,
    });
    let (status, body) = error_response(&err, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"code\":\"kv_pool_exhausted\""), "{body}");
    assert!(body.contains("short by 6"), "{body}");
}
