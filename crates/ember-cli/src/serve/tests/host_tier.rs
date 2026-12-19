//! Host-tier CPU coverage: candidate metadata, selection inputs and a failed
//! promotion that must not lose the image.
use super::join::{pending_prefill_ladder, work_plan, work_plan_restaging};
use super::publication::replay_serving;
use super::*;
use crate::session::host_transfer::HostImage;

fn candidate_meta(boot: &PrefixBoot, tokens: Vec<u32>) -> CachedPrefix {
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let pages = tokens.len() / 16;
    CachedPrefix {
        key: boot.key(tokens, render),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: pages,
        page_count: pages,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some([0x77; 32]),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Dense,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
        writer: Some((1, 1)),
    }
}

#[test]
fn a_host_candidate_is_a_prefix_candidate_and_a_failed_promotion_keeps_it() {
    let boot = super::prefix_cache::test_boot(0x11, 16);
    let stored: Vec<u32> = (0..32).collect();
    let prompt: Vec<u32> = (0..48).collect();
    let meta = candidate_meta(&boot, stored.clone());
    let live = boot.key(
        prompt.clone(),
        RenderIdentity {
            style: 0,
            thinking: false,
        },
    );
    let span = crate::serve::cache::prefix_eligible_for(
        &meta,
        &live,
        prompt.len(),
        16,
        boot.mode,
        false,
        PrefixExact::Off,
    )
    .expect("the stripped metadata is a legal prefix candidate");
    assert_eq!(span, stored.len());

    let mut serving = replay_serving(false, &[], false);
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.page_tokens = 16;
    serving.prefix_boot = Some(boot);
    let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
    let image =
        HostImage::test_payload(vec![0u8; 2 + 1], vec![1], 16, 1).expect("a legal test image");
    let id = tier.test_insert([0x77; 32], meta, image);
    assert_ne!(id, 0);
    serving.host_tier = tier;

    let before: Vec<u64> = serving.host_candidates().map(|(id, _)| id).collect();
    assert_eq!(before, vec![id]);
    assert_eq!(serving.host_restore_quantum(), 0);
    // A CPU replay has no device session: promotion must fail closed and
    // leave the candidate exactly where it was, with no pending ticket.
    assert!(!serving.host_restore_begin(id, 0, &[]));
    assert!(serving.host_restore_pending_for(0).is_none());
    assert!(!serving.host_restore_has_pending());
    assert_eq!(
        serving.host_restore_advance(1 << 20, 1, &[]),
        crate::serve::host_tier::RestoreStep::Idle
    );
    assert!(!serving.host_restore_finish_for(0));
    serving.host_restore_abort_for(0);
    assert!(!serving.host_restore(id, &[]));
    let after: Vec<u64> = serving.host_candidates().map(|(id, _)| id).collect();
    assert_eq!(after, before, "a failed prepare retains the host image");
}

/// A small image's synchronous restore owns its ticket locally, so it may run
/// while this rank's paced tickets are pending. Exercises BOTH the early
/// `host_tier_ready()` refusal AND the actual synchronous upload-failure
/// rollback path (`test_drive_sync_restore_ticket`, PR #1363 review notes 1–2):
/// the local ticket's row, lease and candidate roll back cleanly while the
/// paced ticket, its row, its lease and `failed_lanes` stay untouched.
#[test]
fn a_synchronous_restore_beside_a_pending_ticket_rolls_back_and_leaves_it() {
    const PACED_LANE: i64 = 0;
    const PACED_ROW: i64 = 5;
    const SYNC_ROW: i64 = 6;
    let boot = super::prefix_cache::test_boot(0x11, 16);
    let mut serving = replay_serving(false, &[], false);
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.page_tokens = 16;
    serving.kv_pool = Some(ember_core::PagePool::new(64));
    let paced_meta = candidate_meta(&boot, (0..32).collect());
    let small_meta = candidate_meta(&boot, (100..116).collect());
    serving.prefix_boot = Some(boot);
    let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
    let paced = tier.test_insert(
        [0x77; 32],
        paced_meta,
        HostImage::test_payload(vec![0u8; 2 + 1], vec![1], 16, 1).expect("a legal test image"),
    );
    let small = tier.test_insert(
        [0x78; 32],
        small_meta,
        HostImage::test_payload(vec![0u8; 1 + 1], vec![1], 16, 1).expect("a legal test image"),
    );
    assert_ne!(paced, small);
    serving.host_tier = tier;
    assert_eq!(serving.host_candidate_bytes(small), Some(2));
    assert_eq!(serving.host_candidate_bytes(paced), Some(3));

    serving.test_seed_pending_host_restore(paced, PACED_LANE, PACED_ROW, false);
    let progress = serving.host_restore_pending_for(PACED_LANE);
    assert_eq!(progress, Some((0, 3)));
    assert_eq!(
        serving.host_candidate_bytes(paced),
        None,
        "the ticket owns it"
    );
    let free = serving
        .kv_pool
        .as_ref()
        .map(ember_core::PagePool::free_pages);

    // Same lane slot cannot register a second paced ticket while one is pending.
    assert!(!serving.host_restore_begin(small, PACED_LANE, &[]));
    // Without a device session, `host_restore` refuses at the readiness gate.
    assert!(!serving.host_restore(small, &[]));
    // Exercise the actual synchronous upload-failure rollback path on a
    // disjoint tentative row while the paced ticket is pending (notes 1–2).
    assert!(!serving.test_drive_sync_restore_ticket(small, SYNC_ROW, false));

    assert_eq!(
        serving.host_restore_pending_for(PACED_LANE),
        progress,
        "the paced ticket is untouched"
    );
    assert!(serving.reserved_snapshots.contains(&PACED_ROW));
    assert!(
        !serving.reserved_snapshots.contains(&SYNC_ROW),
        "failed sync ticket released its tentative row"
    );
    assert_eq!(
        serving
            .kv_pool
            .as_ref()
            .map(ember_core::PagePool::free_pages),
        free,
        "sync ticket lease returned cleanly; paced lease untouched"
    );
    assert!(
        !serving.host_tier.test_failed_any(),
        "a synchronous upload failure must never poison paced lanes"
    );
    let candidates: Vec<u64> = serving.host_candidates().map(|(id, _)| id).collect();
    assert_eq!(candidates, vec![small], "the small image stays a candidate");
    assert_eq!(serving.host_candidate_bytes(small), Some(2));

    // The paced ticket still rolls back to its candidate at its own age.
    serving.host_restore_abort_for(PACED_LANE);
    assert!(serving.host_restore_pending_for(PACED_LANE).is_none());
    assert!(!serving.host_restore_has_pending());
    assert!(!serving.reserved_snapshots.contains(&PACED_ROW));
    let candidates: Vec<u64> = serving.host_candidates().map(|(id, _)| id).collect();
    assert_eq!(candidates, vec![small, paced]);
}

fn pending_host_return_lane(slot: i64, ids: Vec<u32>, span: usize, origin: [u8; 32]) -> Live {
    let mut lane = test_live(pair().0);
    lane.slot = slot;
    lane.ids = ids.into();
    lane.budget = 8;
    lane.resume.prefix_len = span;
    lane.resume.prefix_slot = HOST_RETURN_PENDING_SLOT;
    lane.resume.snapshot_slot = HOST_RETURN_PENDING_SLOT;
    lane.host_origin = Some(origin);
    lane.cache_boundary = span;
    assert!(lane.host_return_pending());
    assert!(lane.prefill.is_none() && lane.mtp_prefill.is_none());
    lane
}

/// A deferred host return whose upload fails on one rank (`HostRestorePhase::Failed`)
/// is planned as a world demotion (`work.restage`). `prefill_joiner_turns` must
/// keep the still-sentinel lane through the missing-ladder guard and run
/// `apply_planned_restage` on every rank — clearing the sentinel, releasing
/// peer tickets and `failed_owner`, keeping live decoding peers untouched, and
/// advancing the lane onto the miss ladder at the next boundary.
#[test]
fn a_failed_deferred_host_return_restages_to_the_miss_across_ranks() {
    use std::collections::BTreeSet;

    const RANKS: usize = 4;
    const FAILED_RANK: usize = 1;
    const READY_RANK: usize = 3;
    const PAGE: usize = 16;
    const GENERATION: u64 = 17;
    const JOIN_SLOT: i64 = 0;
    const PEER_SLOT: i64 = 1;
    const TENTATIVE_ROW: i64 = 5;
    const ORIGIN: [u8; 32] = [0x77; 32];

    let stored: Vec<u32> = (0..32).collect();
    let prompt: Vec<u32> = (0..48).collect();
    let span = stored.len();
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");

    let results: Vec<(
        usize,
        crate::launch_plan::StepPlan,
        crate::launch_plan::StepPlan,
    )> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let plan_world = Arc::clone(&plan_world);
                let stored = stored.clone();
                let prompt = prompt.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.generation = GENERATION;
                    serving.max_batch = 2;
                    serving.kv_pool = Some(ember_core::PagePool::new(64));
                    serving.test_world = Some(plan_world);

                    let boot = serving.prefix_boot.clone().expect("fixture prefix boot");
                    let meta = candidate_meta(&boot, stored);
                    let image = HostImage::test_payload(vec![0u8; 2 + 1], vec![1], PAGE as u32, 1)
                        .expect("a legal test image");
                    let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
                    let id = tier.test_insert(ORIGIN, meta, image);
                    assert_ne!(id, 0);
                    serving.host_tier = tier;

                    // Every rank begins with an exclusive pending ticket for the join.
                    serving.test_seed_pending_host_restore(
                        id,
                        JOIN_SLOT,
                        TENTATIVE_ROW,
                        rank == READY_RANK,
                    );
                    if rank == FAILED_RANK {
                        // No prepared transfer -> takes the exact slice/fence fault rollback
                        // path in `host_restore_advance`, marking `JOIN_SLOT` failed.
                        assert_eq!(
                            serving.host_restore_advance(64, 1, &[]),
                            crate::serve::host_tier::RestoreStep::Failed,
                            "rank {rank}: upload fault must roll back ticket"
                        );
                        assert!(serving.host_restore_pending_for(JOIN_SLOT).is_none());
                        assert!(serving.host_tier.test_failed_lane(JOIN_SLOT));
                    } else {
                        assert!(serving.host_restore_pending_for(JOIN_SLOT).is_some());
                    }

                    let mut peer = test_live(pair().0);
                    peer.slot = PEER_SLOT;
                    let mut lives = vec![peer];
                    let mut joining = vec![pending_host_return_lane(
                        JOIN_SLOT,
                        prompt.clone(),
                        span,
                        ORIGIN,
                    )];
                    let mut first_error = None;
                    let pool = BTreeSet::new();

                    let first = serving
                        .submit_step_plan(&lives, &joining, 1, false, &pool)
                        .expect("the demoting boundary plan");
                    let work = first.work.as_ref().expect("a prefill decision");
                    assert_eq!(work.restage, vec![JOIN_SLOT], "rank {rank}: demoted");
                    assert!(work.stage_restore.is_empty(), "rank {rank}: not promoted");
                    assert!(work.ready.is_empty(), "rank {rank}: not ready");
                    assert!(work.waiting.is_empty(), "rank {rank}: not waiting");
                    assert!(work.prefill.is_empty(), "rank {rank}: no launch turn");

                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut first_error)
                        .expect("restage applies without aborting the wave");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert!(
                        serving.host_restore_pending_for(JOIN_SLOT).is_none(),
                        "rank {rank}: peer pending ticket must be aborted"
                    );
                    assert!(
                        !serving.host_tier.test_failed_lane(JOIN_SLOT),
                        "rank {rank}: failed lane must be cleared on demotion"
                    );
                    assert!(
                        !serving.reserved_snapshots.contains(&TENTATIVE_ROW),
                        "rank {rank}: tentative row must be released"
                    );
                    assert_eq!(
                        serving
                            .host_candidates()
                            .map(|(cid, _)| cid)
                            .collect::<Vec<_>>(),
                        vec![id],
                        "rank {rank}: host candidate is preserved after demotion"
                    );
                    assert_eq!(
                        serving.metrics.session_world_misses, 1,
                        "rank {rank}: one world miss recorded"
                    );
                    assert!(
                        lives.iter().any(|lane| lane.slot == PEER_SLOT),
                        "rank {rank}: decoding peer survives untouched"
                    );

                    let join_pos = lives
                        .iter()
                        .position(|lane| lane.slot == JOIN_SLOT)
                        .expect("scripted demotion leaves slot 0 ready for its miss ladder");
                    let mut demoted = lives.remove(join_pos);
                    assert!(
                        !demoted.host_return_pending(),
                        "rank {rank}: sentinel cleared"
                    );
                    assert_eq!(demoted.resume.prefix_len, 0, "rank {rank}: miss prefix");
                    assert_eq!(demoted.cache_boundary, 0, "rank {rank}: miss boundary");
                    assert!(demoted.host_origin.is_none(), "rank {rank}: origin cleared");
                    assert!(
                        demoted.pool_lease.is_some(),
                        "rank {rank}: fresh miss lease"
                    );

                    // Next boundary: every rank stages the miss ladder from token zero
                    // and launches it without another restage.
                    demoted.prefill = Some(Box::new(pending_prefill_ladder(0, prompt.len())));
                    let mut joining = vec![demoted];
                    let second = serving
                        .submit_step_plan(&lives, &joining, 2, false, &pool)
                        .expect("the miss boundary plan");
                    let work = second.work.as_ref().expect("a miss prefill decision");
                    assert!(work.restage.is_empty(), "rank {rank}: one restage only");
                    assert_eq!(work.prefill.len(), 1, "rank {rank}: miss turn planned");
                    assert_eq!(
                        (
                            work.prefill[0].slot,
                            work.prefill[0].start,
                            work.prefill[0].end
                        ),
                        (JOIN_SLOT, 0, prompt.len()),
                    );
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                        .expect("miss turn launches cleanly");
                    assert_eq!(serving.prefill_turns, vec![JOIN_SLOT]);
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    (rank, (*first).clone(), (*second).clone())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, first, second) in &results {
        assert_eq!(*first, results[0].1, "rank {rank}: identical demotion plan");
        assert_eq!(*second, results[0].2, "rank {rank}: identical miss plan");
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// A demoted deferred host return that arrives behind a prefetched dense decode
/// step waits one boundary without bailing or double-counting the world miss,
/// then applies `apply_planned_restage` once the prefetch commits.
#[test]
fn a_failed_deferred_host_return_waits_for_a_prefetched_step_then_restages() {
    use std::sync::atomic::AtomicUsize;

    const PAGE: usize = 16;
    const ORIGIN: [u8; 32] = [0x77; 32];
    let stored: Vec<u32> = (0..32).collect();
    let prompt: Vec<u32> = (0..48).collect();
    let span = stored.len();

    let mut serving = join_restore_serving(PAGE);
    serving.world = true;
    serving.rank = 0;
    serving.generation = 19;
    serving.max_batch = 2;
    serving.kv_pool = Some(ember_core::PagePool::new(64));

    let boot = serving.prefix_boot.clone().expect("fixture prefix boot");
    let meta = candidate_meta(&boot, stored);
    let image = HostImage::test_payload(vec![0u8; 2 + 1], vec![1], PAGE as u32, 1)
        .expect("a legal test image");
    let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
    let id = tier.test_insert(ORIGIN, meta, image);
    serving.host_tier = tier;
    serving.cache_events = crate::serve::cache_events::CacheEvents::new(true, None);
    let owner = serving.cache_events.begin_owner();
    serving.test_seed_pending_host_restore(id, 0, 5, false);
    serving.cache_events.end_owner(owner);
    assert_eq!(
        serving.host_restore_advance(64, 1, &[]),
        crate::serve::host_tier::RestoreStep::Failed
    );
    assert!(serving.host_tier.test_failed_lane(0));

    let mut peer = test_live(pair().0);
    peer.slot = 1;
    let mut lives = vec![peer];
    let mut joining = vec![pending_host_return_lane(0, prompt, span, ORIGIN)];
    joining[0].per_request.cache_owner = owner;
    let plan = work_plan_restaging(Vec::new(), Vec::new(), false, vec![0]);

    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![0],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));

    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("deferred restage behind a prefetched step must wait, not abort");
    assert!(first_error.is_none());
    assert_eq!(serving.metrics.session_world_misses, 0);
    assert_eq!(joining.len(), 1);
    assert!(joining[0].host_return_pending());
    assert!(serving.host_tier.test_failed_lane(0));
    assert!(serving.admission_join_active);
    assert!(serving.world_join_pending);

    serving.dense_inflight = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("next boundary applies the restage");
    assert!(first_error.is_none());
    assert_eq!(serving.metrics.session_world_misses, 1);
    assert!(!serving.host_tier.test_failed_lane(0));
    assert!(joining.is_empty());
    let demoted = lives
        .iter()
        .find(|lane| lane.slot == 0)
        .expect("demoted slot 0");
    let ops = serving
        .cache_events
        .take_owned(demoted.per_request.cache_owner);
    let restores: Vec<_> = ops.iter().filter(|op| op.op == "restore").collect();
    assert_eq!(
        restores.len(),
        1,
        "one failed restore survives re-admission"
    );
    assert_eq!((restores[0].outcome, restores[0].span), ("failed", span));
    assert!(!demoted.host_return_pending());
    assert_eq!(demoted.resume.prefix_len, 0);
}

/// A sentinel host-return lane may never be adopted into `lives` through
/// `work.ready`: only promotion (`work.stage_restore`), waiting
/// (`work.waiting`), or demotion (`work.restage`) are legal outcomes.
#[test]
fn a_pending_host_return_never_adopts_into_decode_without_promotion_or_demotion() {
    const PAGE: usize = 16;
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 2;
    let mut lives = Vec::new();
    let mut joining = vec![pending_host_return_lane(
        0,
        (0..48).collect(),
        32,
        [0x77; 32],
    )];
    let bad_plan = work_plan(Vec::new(), vec![0], false);
    let mut first_error = None;
    let err = serving
        .prefill_joiner_turns(&mut joining, &mut lives, &bad_plan, &mut first_error)
        .expect_err("a sentinel lane in work.ready must fail closed");
    assert!(
        format!("{err:#}").contains("pending host restore"),
        "unexpected error: {err:#}"
    );
    assert!(lives.is_empty(), "sentinel must never enter decode lives");
}

/// Overflow host rows registered for a pin after the Engram warm
/// (`EMBER_ENGRAM_PLACEMENT=cards`) still read as free host memory, so the
/// session tier's budget reading subtracts them: at DSV41's stride, four
/// ranks' 2,560 rows are 29.03 GiB the tier must not plan to fill. The
/// subtraction saturates, and an unreadable host stays unreadable, so the
/// tier still fails closed.
#[test]
fn the_host_budget_reading_subtracts_overflow_rows_still_waiting_for_their_pin() {
    use crate::serve::host_tier::usable_after_pending;
    let pending = 4 * 2_560 * 3_043_840u64;
    let reading = 200u64 << 30;
    assert_eq!(usable_after_pending(Some(reading), 0), Some(reading));
    assert_eq!(
        usable_after_pending(Some(reading), pending),
        Some(reading - pending)
    );
    assert_eq!(usable_after_pending(Some(16 << 30), pending), Some(0));
    assert_eq!(usable_after_pending(None, pending), None);
}

/// Multiple concurrent joining lanes queue their paced host restores in FIFO
/// order with per-lane readiness and failure isolation across all four ranks:
/// - slot 0 is `Ready` on every rank -> `work.stage_restore = [0]`
/// - slot 1 fails upload on rank 1 -> `work.restage = [1]` (demoted to miss)
/// - slot 2 is `Queued` behind them (holding zero device KV pages yet) ->
///   `work.waiting = [2]`, untouched when slot 1 demotes or slot 0 finishes.
#[test]
fn multiple_paced_host_returns_queue_and_isolate_one_lanes_failure_across_ranks() {
    use std::collections::BTreeSet;

    const RANKS: usize = 4;
    const FAILED_RANK: usize = 1;
    const PAGE: usize = 16;
    const GENERATION: u64 = 23;
    const SLOT_READY: i64 = 0;
    const SLOT_FAIL: i64 = 1;
    const SLOT_QUEUED: i64 = 2;
    const PEER_SLOT: i64 = 3;
    const ROW_READY: i64 = 5;
    const ROW_FAIL: i64 = 6;
    const ORIGIN_0: [u8; 32] = [0x11; 32];
    const ORIGIN_1: [u8; 32] = [0x22; 32];
    const ORIGIN_2: [u8; 32] = [0x33; 32];

    let p0_stored: Vec<u32> = (0..32).collect();
    let p0_prompt: Vec<u32> = (0..48).collect();
    let p1_stored: Vec<u32> = (100..132).collect();
    let p1_prompt: Vec<u32> = (100..148).collect();
    let p2_stored: Vec<u32> = (200..232).collect();
    let p2_prompt: Vec<u32> = (200..248).collect();
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");

    let plans: Vec<crate::launch_plan::StepPlan> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let plan_world = Arc::clone(&plan_world);
                let p0_stored = p0_stored.clone();
                let p0_prompt = p0_prompt.clone();
                let p1_stored = p1_stored.clone();
                let p1_prompt = p1_prompt.clone();
                let p2_stored = p2_stored.clone();
                let p2_prompt = p2_prompt.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.generation = GENERATION;
                    serving.max_batch = 4;
                    serving.kv_pool = Some(ember_core::PagePool::new(64));
                    serving.test_world = Some(plan_world);

                    let boot = serving.prefix_boot.clone().expect("fixture prefix boot");
                    let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
                    let id0 = tier.test_insert(
                        ORIGIN_0,
                        candidate_meta(&boot, p0_stored),
                        HostImage::test_payload(vec![0u8; 2 + 1], vec![1], PAGE as u32, 1)
                            .expect("image 0"),
                    );
                    let id1 = tier.test_insert(
                        ORIGIN_1,
                        candidate_meta(&boot, p1_stored),
                        HostImage::test_payload(vec![0u8; 2 + 1], vec![1], PAGE as u32, 1)
                            .expect("image 1"),
                    );
                    let id2 = tier.test_insert(
                        ORIGIN_2,
                        candidate_meta(&boot, p2_stored),
                        HostImage::test_payload(vec![0u8; 2 + 1], vec![1], PAGE as u32, 1)
                            .expect("image 2"),
                    );
                    serving.host_tier = tier;

                    // Seed slot 0 Ready, slot 1 Active (incomplete), slot 2 Queued.
                    serving.test_seed_pending_host_restore(id0, SLOT_READY, ROW_READY, true);
                    serving.test_seed_pending_host_restore(id1, SLOT_FAIL, ROW_FAIL, false);
                    let free_before_queue = serving
                        .kv_pool
                        .as_ref()
                        .map(ember_core::PagePool::free_pages);
                    serving.test_seed_queued_host_restore(id2, SLOT_QUEUED);
                    assert_eq!(
                        serving
                            .kv_pool
                            .as_ref()
                            .map(ember_core::PagePool::free_pages),
                        free_before_queue,
                        "rank {rank}: queued ticket must not hoard KV pool pages before activation"
                    );
                    assert_eq!(serving.host_tier.test_pending_count(), 3);
                    assert_eq!(serving.host_restore_pending_for(SLOT_READY), Some((3, 3)));
                    assert_eq!(serving.host_restore_pending_for(SLOT_FAIL), Some((0, 3)));
                    assert_eq!(serving.host_restore_pending_for(SLOT_QUEUED), Some((0, 3)));

                    if rank == FAILED_RANK {
                        // Advancing skips Ready slot 0 and hits incomplete slot 1,
                        // which fails (no transfer engine) without touching slot 0 or slot 2.
                        assert_eq!(
                            serving.host_restore_advance(64, 1, &[]),
                            crate::serve::host_tier::RestoreStep::Failed
                        );
                        assert!(serving.host_tier.test_failed_lane(SLOT_FAIL));
                        assert!(!serving.host_tier.test_failed_lane(SLOT_READY));
                        assert!(!serving.host_tier.test_failed_lane(SLOT_QUEUED));
                        assert_eq!(serving.host_restore_pending_for(SLOT_READY), Some((3, 3)));
                        assert_eq!(serving.host_restore_pending_for(SLOT_FAIL), None);
                        assert_eq!(serving.host_restore_pending_for(SLOT_QUEUED), Some((0, 3)));
                    }

                    let mut peer = test_live(pair().0);
                    peer.slot = PEER_SLOT;
                    let mut lives = vec![peer];
                    let mut joining = vec![
                        pending_host_return_lane(SLOT_READY, p0_prompt, 32, ORIGIN_0),
                        pending_host_return_lane(SLOT_FAIL, p1_prompt, 32, ORIGIN_1),
                        pending_host_return_lane(SLOT_QUEUED, p2_prompt, 32, ORIGIN_2),
                    ];
                    let mut first_error = None;
                    let pool = BTreeSet::new();
                    let plan = serving
                        .submit_step_plan(&lives, &joining, 1, false, &pool)
                        .expect("multi-ticket boundary plan");
                    let work = plan.work.as_ref().expect("prefill work");
                    assert_eq!(work.stage_restore, vec![SLOT_READY], "rank {rank}");
                    assert_eq!(work.restage, vec![SLOT_FAIL], "rank {rank}");
                    assert_eq!(work.waiting, vec![SLOT_QUEUED], "rank {rank}");

                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                        .expect("multi-ticket boundary applies cleanly");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert!(
                        !serving.host_tier.test_failed_lane(SLOT_FAIL),
                        "rank {rank}: failed slot 1 cleared on demotion"
                    );
                    assert!(
                        serving.host_restore_pending_for(SLOT_FAIL).is_none(),
                        "rank {rank}: slot 1 ticket aborted on every rank"
                    );
                    assert_eq!(
                        serving.host_restore_pending_for(SLOT_QUEUED),
                        Some((0, 3)),
                        "rank {rank}: queued slot 2 survives untouched"
                    );
                    assert!(
                        joining.iter().any(|lane| lane.slot == SLOT_QUEUED),
                        "rank {rank}: queued slot 2 stays in joining"
                    );
                    // Per-lane abandon releases slot 2 cleanly back to candidates.
                    serving.prefix_abandon_lane(
                        SLOT_QUEUED,
                        None,
                        HOST_RETURN_PENDING_SLOT,
                        HOST_RETURN_PENDING_SLOT,
                    );
                    assert!(!serving.host_restore_has_pending());
                    assert!(serving.host_candidates().any(|(cid, _)| cid == id2));
                    (*plan).clone()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    });
    for plan in &plans[1..] {
        assert_eq!(
            plan, &plans[0],
            "every rank agreed on the multi-ticket plan"
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// Linear single-child chains stay unmarked (`!is_shared_or_forked()`), while a
/// second exact child or a concurrent shared read marks the parent
/// `shared_or_forked` so shared system-prompt heads and fork points are never
/// suppressed or pruned by host-tier ancestor deduplication.
#[test]
fn chain_fork_and_shared_read_mark_shared_or_forked() {
    use crate::serve::cache::insert_checkpoint_releasing_with_victims;

    const PAGE: usize = 16;
    let boot = super::prefix_cache::test_boot(0x21, PAGE as u32);
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let pool = ember_core::PagePool::new(64);
    let mut cached = std::collections::VecDeque::new();
    let mut seq = 0u64;
    let mut hook = crate::prefix_hook::ServingPrefixHook::default();
    let mut released = Vec::new();
    let mut victims = Vec::new();

    // Root H (16 tokens, 1 page).
    let mut l0 = pool.lease(1).unwrap();
    let p0: Vec<i32> = l0.pages().iter().map(|&p| p as i32).collect();
    let h_tokens: Vec<u32> = (0..16).collect();
    assert_eq!(
        insert_checkpoint_releasing_with_victims(
            &mut cached,
            PAGE,
            Some(64),
            1,
            boot.key(h_tokens.clone(), render),
            10,
            None,
            0,
            p0.clone(),
            Some(&mut l0),
            0,
            1,
            StateArm::Dense,
            16,
            &mut seq,
            &mut hook,
            &mut released,
            &mut victims,
        ),
        StoreOutcome::Stored
    );
    assert!(!cached[0].is_shared_or_forked());

    // First child C1 (32 tokens) -> H.had_child = true, still NOT forked!
    let mut l1 = pool.lease(1).unwrap();
    let mut p1 = p0.clone();
    p1.extend(l1.pages().iter().map(|&p| p as i32));
    let mut c1_tokens = h_tokens.clone();
    c1_tokens.extend(100..116);
    assert_eq!(
        insert_checkpoint_releasing_with_victims(
            &mut cached,
            PAGE,
            Some(64),
            2,
            boot.key(c1_tokens, render),
            11,
            Some(10),
            0,
            p1,
            Some(&mut l1),
            0,
            2,
            StateArm::Dense,
            16,
            &mut seq,
            &mut hook,
            &mut released,
            &mut victims,
        ),
        StoreOutcome::Stored
    );
    let root = cached.iter().find(|e| e.slot == 10).unwrap();
    assert!(root.link.unwrap().had_child);
    assert!(
        !root.is_shared_or_forked(),
        "single linear child is not a fork"
    );

    // Second child C2 (32 tokens, different branch) -> H becomes shared_or_forked!
    let mut l2 = pool.lease(1).unwrap();
    let mut p2 = p0;
    p2.extend(l2.pages().iter().map(|&p| p as i32));
    let mut c2_tokens = h_tokens;
    c2_tokens.extend(200..216);
    assert_eq!(
        insert_checkpoint_releasing_with_victims(
            &mut cached,
            PAGE,
            Some(64),
            3,
            boot.key(c2_tokens, render),
            12,
            Some(10),
            0,
            p2,
            Some(&mut l2),
            0,
            2,
            StateArm::Dense,
            16,
            &mut seq,
            &mut hook,
            &mut released,
            &mut victims,
        ),
        StoreOutcome::Stored
    );
    let root = cached.iter().find(|e| e.slot == 10).unwrap();
    assert!(
        root.is_shared_or_forked(),
        "second branch child marks parent shared_or_forked"
    );

    // A concurrent shared read on C1 also marks C1 shared_or_forked.
    let c1 = cached.iter_mut().find(|e| e.slot == 11).unwrap();
    assert!(!c1.is_shared_or_forked());
    c1.claim_reader();
    assert!(!c1.is_shared_or_forked(), "single reader is not shared");
    c1.claim_reader();
    assert!(
        c1.is_shared_or_forked(),
        "concurrent second reader marks shared"
    );
    c1.release_reader();
    c1.release_reader();
}
