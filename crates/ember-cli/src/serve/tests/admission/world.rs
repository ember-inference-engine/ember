//! World-rank pool behavior: identical publication, eviction and retirement, and the warm-boot eviction order.
use super::*;

/// Four ranks retire one lane with `RetireReason::Client`: the rank that
/// observed the hang-up writes nothing, so every peer must write nothing
/// too. A peer's truncated success tail is a lane divergence the world
/// front compares and aborts on (`#464`, replay 6's hang-up class).
#[test]
fn four_ranks_publish_the_same_bytes_for_a_client_retirement() {
    const RANKS: usize = 4;
    let plan = crate::launch_plan::StepPlan {
        retire: [(0, crate::launch_plan::RetireReason::Client)]
            .into_iter()
            .collect(),
        ..crate::launch_plan::StepPlan::default()
    };
    let responses: Arc<std::sync::Mutex<Vec<(usize, String)>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let plan = plan.clone();
            let responses = Arc::clone(&responses);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = 0;
                // The rank that observed the hang-up; the peers did not.
                lane.gone = rank == 0;
                lane.done = true;
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(lives.is_empty(), "rank {rank}: the lane retires");
                assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                drop(serving);
                responses.lock().unwrap().push((rank, read_reply(client)));
            });
        }
    });
    let responses = responses.lock().unwrap();
    let gone = &responses
        .iter()
        .find(|(rank, _)| *rank == 0)
        .expect("the observing rank")
        .1;
    assert!(gone.is_empty(), "the observing rank publishes no tail");
    for (rank, body) in responses.iter() {
        assert_eq!(
            body, gone,
            "rank {rank} published different terminal bytes for a Client retirement"
        );
    }
}

/// The successful chat body carries `ember.snapshot_slot` and
/// `ember.prefix`, both of which are this rank's admission bookkeeping.
/// The world plan owns the answer and usage; it has no row id. Four ranks
/// that sampled the same answer must publish the same bytes even when
/// their local rows and miss reasons differ.
#[test]
fn four_ranks_publish_the_same_bytes_for_rank_local_admission_diagnostics() {
    let (_tokenizer, ids) = replay_tokenizer();
    let answer: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let prompt: Vec<u32> = "p".chars().map(|ch| ids[&ch]).collect();
    let mut bodies = Vec::new();
    for rank in 0..4usize {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        let (conn, client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        lane.streaming = false;
        lane.ids = prompt.clone().into();
        lane.out = answer.clone();
        lane.generated = answer.len();
        lane.stopped = true;
        lane.done = true;
        lane.budget = 8;
        lane.resume.prefix_len = 0;
        lane.resume.snapshot_slot = rank as i64;
        lane.prefix_view = Some(PrefixDecisionView {
            decision: "miss",
            reason: if rank == 0 { "page_window" } else { "identity" },
        });
        lane.req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        })
        .into();
        let mut first_error = None;
        assert!(
            serving.finish_lane(lane, &mut first_error).is_none(),
            "rank {rank}: a successful lane is finished"
        );
        assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
        let reply = read_reply(client);
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 200"),
            "rank {rank}: {reply:?}"
        );
        bodies.push(reply);
    }
    let body_of = |reply: &str| {
        reply
            .split_once("\r\n\r\n")
            .map(|(_, body)| body.to_string())
            .expect("a complete response")
    };
    let first = body_of(&bodies[0]);
    assert_eq!(
        json_body(&bodies[0])["choices"][0]["message"]["content"],
        "hi"
    );
    for (rank, reply) in bodies.iter().enumerate() {
        let body = body_of(reply);
        assert!(
            crate::world_proxy::bodies_agree(body.as_bytes(), first.as_bytes()),
            "rank {rank} published a body the world front reads as a divergence: {body}"
        );
    }
}

/// A lane whose client left mid-step is held until the next plan names the
/// retirement. Finishing it here removed the slot from this rank's report
/// and turned the world's reason into `Lost`; the plan must see the lane
/// to say `Client` on every rank.
#[test]
fn a_client_gone_done_lane_waits_for_the_next_plan() {
    let (conn, client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.done = true;
    lane.gone = true;
    let mut first_error = None;
    let held = serving
        .finish_done_lane(lane, &mut first_error)
        .expect("the client-gone lane is held for the plan");
    assert!(held.done && held.gone);
    assert!(first_error.is_none(), "{first_error:#?}");
    drop(held);
    assert!(
        read_reply(client).is_empty(),
        "a held client-gone lane publishes no bytes"
    );
}

/// Review point 3: eviction is identical on every rank. The victim is a
/// pure function of the cache's `(last_used, seq, slot)` order and the free
/// target; the capacity is the world minimum (B1a) and every store,
/// restore and checkpoint is a plan decision (#400), so four rank servings
/// with equal caches evict the same entry at the same boundary.
#[test]
fn four_ranks_evict_the_same_idle_prefix_at_the_same_boundary() {
    let mut servings = Vec::new();
    for _ in 0..4 {
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        let pool = PagePool::new(4);
        for (slot, last_used) in [(0i64, 3u64), (1, 1), (2, 2)] {
            let hold = pool.lease(1).expect("the entry's page");
            let mut entry = cached(&[1], slot, 0, 1);
            entry.last_used = last_used;
            entry.seq = last_used;
            entry.pages = hold.pages().iter().map(|page| *page as i32).collect();
            entry.stored_pages = hold.len();
            entry.lease = Some(hold);
            serving.cached.push_back(entry);
        }
        assert_eq!(pool.free_pages(), 1);
        serving.kv_pool = Some(pool);
        servings.push(serving);
    }
    let mut survivors = Vec::new();
    for serving in servings.iter_mut() {
        assert_eq!(
            serving.evict_idle_prefixes_until(2),
            1,
            "one idle entry funds the target"
        );
        assert_eq!(serving.kv_pool.as_ref().map(PagePool::free_pages), Some(2));
        survivors.push(
            serving
                .cached
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(
        survivors[0],
        vec![0, 2],
        "the last-used entry is the victim"
    );
    assert!(
        survivors.iter().all(|slots| slots == &survivors[0]),
        "every rank keeps the same entries: {survivors:?}"
    );
}

/// A warm boot must reproduce the park's eviction order, not its file
/// order. The park writes `cached` in resident order, and resident order is
/// not the eviction order: a hit moves an entry to the front, while an
/// in-place extension advances `last_used` without moving it. The boot
/// renumbers the entries it still holds by the parked clock, so the first
/// idle eviction is the parked-oldest entry, as it was before the restart.
/// This pins the rank logic; `restore_warm_restart` feeds it each record's
/// parked `last_used` and boot `seq` (the device arm is #552).
#[test]
fn a_warm_boot_restores_the_parked_eviction_order() {
    let mut cache = std::collections::VecDeque::new();
    let mut restored = Vec::new();
    // (slot, boot seq, parked last_used). Admission order is the store's
    // file order (seq 1, 2, 3); the parked clock says slot 1 is oldest,
    // slot 2 next and slot 0 newest.
    for (slot, seq, parked) in [(0i64, 1u64, 100u64), (1, 2, 50), (2, 3, 75)] {
        let mut entry = cached(&[slot as u32 + 1], slot, 0, 1);
        entry.seq = seq;
        entry.last_used = 1_000 + seq;
        cache.push_back(entry);
        restored.push((parked, seq));
    }
    assert_eq!(
        idle_victim_index(&cache, 0).map(|index| cache[index].slot),
        Some(0),
        "without the parked rank, the file order makes the newest entry the victim"
    );
    assert_eq!(
        apply_parked_recency(&mut cache, 3, restored),
        3,
        "every admitted record is still resident"
    );
    assert_eq!(
        cache
            .iter()
            .map(|entry| (entry.last_used, entry.slot))
            .collect::<Vec<_>>(),
        vec![(3, 0), (1, 1), (2, 2)],
        "the parked clock becomes a boot-local rank"
    );
    // A record the ring reclaimed later in the pass is not a survivor; the
    // boot line must not count it as a restored session.
    assert_eq!(
        apply_parked_recency(&mut cache, 3, vec![(1, 99)]),
        0,
        "an admitted record that no longer owns a slot is not a survivor"
    );
    let mut keys: Vec<(u64, u64, i64)> = cache
        .iter()
        .map(|entry| (entry.last_used, entry.seq, entry.slot))
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys.iter().map(|(_, _, slot)| *slot).collect::<Vec<_>>(),
        vec![1, 2, 0],
        "eviction takes the parked-oldest entry first"
    );
    assert_eq!(
        idle_victim_index(&cache, 0).map(|index| cache[index].slot),
        Some(1)
    );
    // The restore pass advanced the boot clock once per admitted record.
    // A real next admission gets `last_used = 4`, above every rank, so it
    // cannot displace the parked order it just restored.
    let mut next = cached(&[9], 9, 0, 1);
    next.seq = 4;
    next.last_used = 4;
    cache.push_front(next);
    assert_eq!(
        idle_victim_index(&cache, 0).map(|index| cache[index].slot),
        Some(1),
        "a post-restore admission is newer than every restored rank"
    );
}

/// Review note 1: growth runs before the step plan while `self.cached` is
/// still live, so its idle-prefix eviction is real. The lane's next page is
/// funded by an idle entry's returned lease, not by a cache that a moved-out
/// `cached` made invisible.
#[test]
fn pool_growth_evicts_an_idle_prefix_at_the_plan_boundary() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    let pool = PagePool::new(3);
    serving.kv_pool = Some(pool.clone());
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.pending = 0;
    lane.ids = vec![1; 16].into();
    lane.steps = 16; // the 33rd token crosses into page 2
    let lease = pool.lease(2).expect("two admission pages");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    let mut live = vec![lane];
    // The idle entry owns the last page.
    let hold = pool.lease(1).expect("the idle prefix's page");
    let mut entry = cached(&[1, 2, 3], 9, 0, 1);
    entry.pages = hold.pages().iter().map(|page| *page as i32).collect();
    entry.stored_pages = hold.len();
    entry.lease = Some(hold);
    entry.last_used = 0;
    entry.seq = 0;
    serving.cached.push_back(entry);
    assert_eq!(pool.free_pages(), 0);

    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "idle eviction funded the page");
    assert!(serving.cached.is_empty(), "the idle entry was evicted");
    assert_eq!(live[0].pages.len(), 3, "the lane appended the freed page");
    assert_eq!(pool.free_pages(), 0);
}

/// At the replay-8 pool and a 453k prompt, a decode boundary that needs one
/// more page evicts one idle 164k session before it ends the lane: the
/// eviction is a cache loss (the next turn of that session prefills), not a
/// 503, a preemption, or a world abort.
#[test]
fn a_replay_eight_lane_evicts_an_idle_session_before_it_ends_at_length() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    let pool = PagePool::new(124_143);
    serving.kv_pool = Some(pool.clone());
    // 31 sibling 453k lanes' admission pages + this lane's 3,541.
    let siblings = pool.lease(31 * 3_541).expect("the sibling lanes' pages");
    let lease = pool.lease(3_541).expect("the lane's admission window");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.pending = 0;
    lane.ids = vec![1; 453_000].into();
    lane.steps = 248; // the next token crosses into page 3,542
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    // One idle 164k session (1,282 pages) and the rest of the pool held by
    // a lease no eviction can reclaim.
    let entry_lease = pool.lease(1_282).expect("the idle session's pages");
    let hold = pool.lease(9_549).expect("the rest of the pool");
    let mut entry = cached(&[1, 2, 3], 9, 0, 1_282);
    entry.key = test_boot(0x11, 128).key(vec![1; 164_096], test_render());
    entry.pages = entry_lease
        .pages()
        .iter()
        .map(|page| *page as i32)
        .collect();
    entry.stored_pages = 1_282;
    entry.lease = Some(entry_lease);
    entry.last_used = 0;
    entry.seq = 0;
    serving.cached.push_back(entry);
    assert_eq!(pool.free_pages(), 0);

    let mut live = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "the idle session funded the page");
    assert!(serving.cached.is_empty(), "one idle session was evicted");
    assert_eq!(live[0].pages.len(), 3_542, "the lane appended one page");
    assert_eq!(
        pool.free_pages(),
        1_281,
        "1,282 evicted pages minus the one the lane took"
    );
    drop(siblings);
    drop(hold);
}

/// With no idle session left to evict, the same boundary reports the lane
/// slot to the step plan instead of taking a page, evicting a pinned entry,
/// or failing the wave. `plan_step` makes the retirement a world decision;
/// the positive end state is pinned by
/// `pool_exhaustion_ends_a_lane_at_length_not_the_wave`.
#[test]
fn a_replay_eight_lane_with_no_idle_session_is_reported_for_world_retirement() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    let pool = PagePool::new(124_143);
    serving.kv_pool = Some(pool.clone());
    let siblings = pool.lease(31 * 3_541).expect("the sibling lanes' pages");
    let lease = pool.lease(3_541).expect("the lane's admission window");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.pending = 0;
    lane.ids = vec![1; 453_000].into();
    lane.steps = 248;
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    let hold = pool.lease(10_831).expect("every page no lane owns");
    assert_eq!(pool.free_pages(), 0);

    let mut live = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert_eq!(exhausted, std::collections::BTreeSet::from([0i64]));
    assert_eq!(live.len(), 1, "the hook does not drop the lane itself");
    assert_eq!(live[0].pages.len(), 3_541, "a refused growth takes no page");
    assert_eq!(pool.free_pages(), 0);
    drop(siblings);
    drop(hold);
}

/// Review note 2: a lane whose sampler left the settle sentinel publishes
/// no next token, so growth must neither evict for it nor spend the page the
/// decoding lane needs. Without the skip it would take the free page and
/// starve its sibling into a world-wide end.
#[test]
fn pool_growth_skips_a_lane_that_settles_before_the_step() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving
        .plan_override
        .as_mut()
        .expect("the replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let pool = PagePool::new(3);
    serving.kv_pool = Some(pool.clone());
    let mut live = Vec::new();
    for (slot, pending) in [(0i64, -1i64), (1, 0)] {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.pending = pending;
        lane.ids = vec![1; 16].into();
        // 16 prompt tokens + 15 committed steps = 31; the next token is 32
        // and crosses into page 2.
        lane.steps = 15;
        let lease = pool.lease(1).expect("one admission page");
        lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
        lane.pool_lease = Some(lease);
        live.push(lane);
    }
    assert_eq!(pool.free_pages(), 1);
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "the decoding lane's page fit");
    assert_eq!(live[0].pages.len(), 1, "the settling lane did not grow");
    assert_eq!(live[1].pages.len(), 2, "the decoding lane grew one page");
    assert_eq!(pool.free_pages(), 0);
}

/// A lane the plan will retire for a client event or a local failure takes
/// no next step, so growth must not spend a page on it. Both skip branches
/// are exercised: the gone lane (`cancel_gone_lane`'s state: gone, stopped
/// and done) is first in the live set, so without the filter it would take
/// the one free page and starve the survivor.
#[test]
fn pool_growth_skips_lanes_the_plan_will_retire() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    let pool = PagePool::new(4);
    serving.kv_pool = Some(pool.clone());
    let mut live = Vec::new();
    for slot in 0..3i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.pending = 0;
        lane.ids = vec![1; 16].into();
        lane.steps = 15; // the 32nd token crosses into page 2
        let lease = pool.lease(1).expect("one admission page");
        lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
        lane.pool_lease = Some(lease);
        live.push(lane);
    }
    let gone = anyhow::Error::new(ClientGone);
    assert!(cancel_gone_lane(
        &mut live[0],
        &gone,
        &mut Metrics::default()
    ));
    live[1].failure = Some(anyhow::anyhow!("the lane was lost"));
    assert_eq!(pool.free_pages(), 1);
    let exhausted = serving.grow_planned_decode_pages(&mut live);
    assert!(exhausted.is_empty(), "the survivor's page fit");
    assert_eq!(live[0].pages.len(), 1, "the gone lane did not grow");
    assert_eq!(live[1].pages.len(), 1, "the failed lane did not grow");
    assert_eq!(live[2].pages.len(), 2, "the survivor grew one page");
    assert_eq!(pool.free_pages(), 0);
}

/// Pressure eviction is LRU over idle entries and never takes a pinned one:
/// a live request's restore source must survive, and a running request is
/// never preempted.
#[test]
fn idle_prefix_eviction_is_lru_and_never_takes_a_pinned_entry() {
    let mut entries = std::collections::VecDeque::new();
    for (slot, last_used) in [(0i64, 3u64), (1, 1), (2, 2)] {
        let mut entry = cached(&[1], slot, 0, 1);
        entry.last_used = last_used;
        entry.seq = last_used;
        entries.push_back(entry);
    }
    // The uniquely oldest entry is pinned: it must not be chosen at all.
    let mut pinned = cached(&[1], 9, 0, 1);
    pinned.last_used = 0;
    pinned.seq = 0;
    pinned.in_use = true;
    let pinned_slot = pinned.slot;
    entries.push_back(pinned);

    let mut order = Vec::new();
    while let Some(index) = idle_victim_index(&entries, 0) {
        let victim = entries.remove(index).expect("victim index is live");
        assert!(!victim.in_use, "a pinned entry is never an idle victim");
        assert_ne!(victim.slot, pinned_slot);
        order.push(victim.last_used);
    }
    assert_eq!(order, vec![1, 2, 3], "(last_used, seq, slot) LRU order");
    assert_eq!(entries.len(), 1, "the pinned entry is the sole survivor");
    assert!(entries[0].in_use);
}
