//! Planning the join boundary: retirement, the plan's cover, the
//! prefetch lease and the lookahead ladders the rank stages.
use super::*;

/// Blocker 1 of review 400: `retire_planned_lanes` used to run only when
/// `dense_inflight` was `None`, but a prefetch is in flight on every
/// steady-state step. A lane one rank lost therefore stayed live on its
/// peers, the plan's cover was rejected, the decode fell back to the
/// rank-local groups and the gate aborted the world. The retirement now
/// runs at every boundary: it fences the in-flight launch that still names
/// the lane (waiting on its event) and keeps the survivor's prefetched
/// step.
#[test]
fn a_planned_retirement_applies_with_a_prefetch_in_flight() {
    use crate::launch_plan::{LaneReport, RetireReason, StepReport};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (conn, _client) = pair();
    let mut survivor = test_live(conn);
    survivor.slot = 0;
    let (conn, _client) = pair();
    let mut lost = test_live(conn);
    lost.slot = 1;

    // Four reports; rank 2 no longer names slot 1 (it lost the lane), so
    // the plan retires it on the ranks that still hold it.
    let mut reports = Vec::new();
    for rank in 0..4 {
        let mut lanes = crate::launch_plan::SlotMap::new();
        lanes.insert(0i64, LaneReport::live(0, 0));
        if rank != 2 {
            lanes.insert(1i64, LaneReport::live(1, 0));
        }
        reports.push(StepReport {
            generation: 11,
            step: 4,
            lanes,
            ..StepReport::default()
        });
    }
    let plan = crate::launch_plan::plan_step(&reports);
    assert_eq!(plan.retire_reason(1), Some(RetireReason::Lost));
    assert!(plan.launches_lane(0));

    let mut serving = replay_serving(false, &[], false);
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    // The previous step's real in-flight successor names both rows.
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0, 1],
        vec![1, 1],
        vec![0, 0],
        vec![0, 0],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    serving.current_plan = Some(Arc::new(plan.clone()));
    let mut lives = vec![survivor, lost];
    let mut first_error = None;
    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);

    assert_eq!(lives.len(), 1, "the lost lane left this rank's live set");
    assert_eq!(lives[0].slot, 0);
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the in-flight row is fenced before its pages can return"
    );
    assert!(
        serving.dense_inflight.is_some(),
        "the survivor's prefetched step is kept"
    );
    assert_eq!(
        destroys.load(Ordering::SeqCst),
        0,
        "the inflight still owns its event"
    );
    let error = first_error.expect("the retirement answers the client typed");
    assert!(error.downcast_ref::<LaneRetired>().is_some(), "{error:#}");
}

/// The #391 rebase: the cover's choice of launch shape is a launch
/// decision. `planned_cover` reports it on every rank and the decode path
/// stages the plan's list, so a follower whose own table would decompose
/// the cohort still runs the leader's padded launch. There is no fallback
/// to the local table while a plan exists: a staged row the plan does not
/// name is a typed failure.
#[test]
fn the_decode_path_stages_the_plans_cover_not_its_own_table() {
    use crate::launch_plan::{CoverFailure, CoverGroup, StepPlan};

    let mut serving = replay_serving(false, &[], false);
    serving.decode_wave = DecodeWave::Cover;
    let mut lives = Vec::new();
    for slot in 0..5i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lives.push(lane);
    }
    // This package declares one captured width (`decode1`), so the boot
    // table prices five rows as five exact launches. Before the rebase the
    // `cover` policy reported no cover at all, leaving the decode to this
    // rank-local list.
    assert_eq!(
        serving.planned_cover(&lives, &[]),
        (0..5i64)
            .map(|slot| CoverGroup {
                slots: vec![slot].into(),
                width: 1,
            })
            .collect::<Vec<_>>()
    );
    // The leader's table chose one padded `decode16` for the same rows.
    let plan = StepPlan {
        lanes: (0..5i64).collect(),
        cover: vec![CoverGroup {
            slots: (0..5i64).collect(),
            width: 16,
        }]
        .into(),
        ..StepPlan::default()
    };
    serving.current_plan = Some(Arc::new(plan));
    assert_eq!(
        serving
            .dense_cover_launches(&lives)
            .expect("the plan names every row"),
        vec![crate::decode_cover::CoverLaunch { width: 16, live: 5 }]
    );
    assert_eq!(
        serving
            .wave_fingerprint(&lives)
            .expect("the plan names every row"),
        BatchFingerprint::new_with_slots(5, &[16], &[0, 1, 2, 3, 4]),
        "the gate vote is the planned shape, not this rank's table"
    );
    // A row that does not reach the step (a joining lane still prefilling)
    // leaves the group's planned width and stages the rows that are
    // present. Nothing prices the rank-local table.
    lives.pop();
    assert_eq!(
        serving
            .dense_cover_launches(&lives)
            .expect("the plan names these rows"),
        vec![crate::decode_cover::CoverLaunch { width: 16, live: 4 }],
        "the launch keeps the plan's width"
    );
    assert_eq!(
        serving
            .wave_fingerprint(&lives)
            .expect("the plan names these rows"),
        BatchFingerprint::new_with_slots(4, &[16], &[0, 1, 2, 3])
    );

    // A staged row the plan does not name is a typed step failure, not a
    // second pricing pass over the boot table.
    let (conn, _client) = pair();
    let mut extra = test_live(conn);
    extra.slot = 5;
    lives.push(extra);
    assert_eq!(
        serving.dense_cover_launches(&lives),
        Err(CoverFailure::UnplannedRow { slot: 5 })
    );
    assert_eq!(
        serving.wave_fingerprint(&lives).unwrap_err().to_string(),
        "the step stages slot 5, which the plan's cover does not name"
    );
}

/// Blocker 3 of review 400: the admission plan decides the restore the
/// ranks execute. A lane whose local prefix checks refused reports the miss
/// it reserved, and a lane the world refuses after a local hit is demoted
/// before any prefill launch. The demotion returns the source pin and the
/// snapshot row, takes a fresh miss admission and leases the full window.
#[test]
fn a_world_demotes_a_reserved_hit_before_the_prefill() {
    use crate::launch_plan::LaneKey;

    let page = 16usize;
    let (tokenizer, _) = replay_tokenizer();
    let ids = text_tokens(&tokenizer, &"a".repeat(40));
    assert_eq!(ids.len(), 40);
    let mut serving = session_store_serving(page);
    serving.snapshot_row_lo = 1;
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    // A resident entry for the first two pages, stored under the serving's
    // own render identity. The request is longer than the span, so
    // `restore_destination` accepts it as a hit. The boundary is the
    // prompt's last whole page at or before the last reproduced token.
    assert!(
        serving.prefix_store(
            &ids,
            32,
            32,
            false,
            2,
            0,
            &[],
            None,
            3,
            crate::prefix_cache::StateArm::Dense,
            &[],
            false
        ),
        "the fixture entry stores"
    );
    serving.session_cache = true;

    let (conn, _client) = pair();
    let mut input = chat_input_of(ember_core::stage::Sampling::default(), 4);
    input.ids = ids.clone().into();
    let candidates = vec![WaveCandidate {
        stamp: RequestStamp::now(),
        session: None,
        conn,
        req: serde_json::json!({}).into(),
        reply: LaneReply::Chat,
        input,
        ownership: PrefixOwnership::Batch {
            lane: 0,
            max_batch: 1,
            page_rebinding_measured: true,
        },
        page_base: 0,
        enqueued_at: std::time::Instant::now(),
    }];
    let admitted = serving
        .admit_wave(candidates)
        .unwrap_or_else(|failure| panic!("fixture admission: {:#}", failure.error));
    assert_eq!(admitted.len(), 1);
    assert_eq!(
        admitted[0].resume.prefix_len, 32,
        "the fixture rank reserves the cached span"
    );
    let snapshot_row = admitted[0].resume.snapshot_slot;
    let key = LaneKey::new(serving.generation, 0);
    // Two ranks reserved **different** non-zero spans. The planner decides
    // the world miss, and the plan's prefix must already be the span the
    // demoted ladder runs (zero); naming the pre-demotion minimum would
    // fail `prefill_stage_ladder` at the first launch.
    let report = |reserved: usize| {
        let mut lanes = crate::launch_plan::SlotMap::new();
        lanes.insert(0, crate::launch_plan::LaneReport::live(0, reserved));
        let mut report = crate::launch_plan::StepReport {
            generation: serving.generation,
            step: 0,
            lanes,
            ..crate::launch_plan::StepReport::default()
        };
        report
            .admission
            .hits
            .insert(key, (reserved > 0).then_some(reserved));
        report
    };
    let plan = crate::launch_plan::plan_step(&[report(32), report(16)]);
    assert_eq!(
        plan.admission.restore(key),
        Some(None),
        "different non-zero reservations are the counted world miss"
    );
    assert_eq!(
        plan.prefix(0),
        Some(0),
        "the plan names the span the demoted ladder will run"
    );
    let lives = serving
        .apply_wave_restore(admitted, &plan.admission)
        .unwrap_or_else(|(error, _)| panic!("the demotion is admitted: {error:#}"));
    assert_eq!(lives.len(), 1);
    assert_eq!(
        lives[0].resume.prefix_len, 0,
        "the world's miss is the ladder every rank runs"
    );
    assert_eq!(lives[0].cache_boundary, 0);
    assert!(
        !serving.cached.iter().any(|entry| entry.in_use),
        "the source pin is returned"
    );
    assert!(
        !serving.reserved_snapshots.contains(&snapshot_row)
            || lives[0].resume.snapshot_slot == snapshot_row,
        "the old row is released or re-reserved for this lane"
    );
    // The demotion takes the miss path, so the fresh admission has its own
    // row and epoch and no source entry.
    assert_eq!(lives[0].resume.prefix_slot, 0);
}

/// A row whose staged pages were re-leased after its launch is a typed
/// `PageTagMismatch`; its commit bit is cleared so no token is published,
/// and a sibling whose tag still matches commits normally.
#[test]
fn a_foreign_page_on_one_row_is_a_typed_mismatch_and_never_commits() {
    let mut serving = replay_serving(false, &[], false);
    let pool = PagePool::new(8);
    serving.kv_pool = Some(pool.clone());
    let lease_a = pool.lease(2).expect("lane a pages");
    let tag_a = lease_a.tag();
    let lease_b = pool.lease(2).expect("lane b pages");
    let tag_b = lease_b.tag();

    let mut first = test_live(pair().0);
    first.slot = 0;
    first.resume.generation = 1;
    first.pages = lease_a.pages().iter().map(|page| *page as i32).collect();
    first.pool_lease = Some(lease_a);
    let mut second = test_live(pair().0);
    second.slot = 1;
    second.resume.generation = 1;
    second.pages = lease_b.pages().iter().map(|page| *page as i32).collect();
    second.pool_lease = Some(lease_b);
    let mut live = vec![first, second];
    let inflight = DenseInflight {
        sequence: 9,
        frame: 1,
        slots: vec![0, 1],
        generations: vec![1, 1],
        prefix_tags: vec![0, 0],
        lease_tags: vec![tag_a, tag_b],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };

    let mut commit = vec![true, true];
    serving
        .fail_tag_mismatched_rows(&inflight, &mut live, &mut commit)
        .expect("a matching wave checks");
    assert_eq!(commit, [true, true], "both tags still match");
    assert!(live.iter().all(|lane| lane.failure.is_none() && !lane.done));

    // The prefetch was staged for row 0 before its lane finished; a later
    // lease handed row 0 another lane's pages. The content may look
    // coherent, but the ownership chain does not.
    live[0].pages = vec![2, 3];
    let mut commit = vec![true, true];
    serving
        .fail_tag_mismatched_rows(&inflight, &mut live, &mut commit)
        .expect("a mismatched wave still checks every row");
    assert_eq!(commit, [false, true], "only row 0 refuses to publish");
    let mismatch = live[0]
        .failure
        .as_ref()
        .expect("row 0 carries the typed refusal")
        .downcast_ref::<PageTagMismatch>()
        .expect("the failure is PageTagMismatch");
    assert_eq!(mismatch.row, 0);
    assert_eq!(mismatch.slot, 0);
    assert_eq!(mismatch.page, 2);
    assert_eq!(mismatch.expected, tag_a);
    assert_eq!(mismatch.found, tag_b);
    assert!(live[0].done, "a mismatched row is finished");
    assert!(
        live[1].failure.is_none() && !live[1].done,
        "the matching sibling keeps decoding"
    );
}

/// H1: a lane the drain's prefetch still names must be waited on before its
/// lease returns. The prefetch is kept for the survivor rows, and once the
/// pages are re-leased the stale tag is observable.
#[test]
fn finishing_a_lane_the_prefetch_names_waits_before_its_lease_returns() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut serving = replay_serving(false, &[], false);
    let pool = PagePool::new(4);
    serving.kv_pool = Some(pool.clone());
    let lease = pool.lease(2).expect("the finishing lane's pages");
    let tag = lease.tag();
    let pages: Vec<i32> = lease.pages().iter().map(|page| *page as i32).collect();

    let mut lane = test_live(pair().0);
    lane.gone = true;
    lane.slot = 2;
    lane.resume.generation = 7;
    lane.pages = pages.clone();
    lane.pool_lease = Some(lease);
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![2],
        vec![7],
        vec![0],
        vec![tag],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));

    assert!(
        serving.finish_lane(lane, &mut None).is_none(),
        "no pending world fact"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the prefetch naming row 2 is drained before the lease returns"
    );
    assert!(
        serving.dense_inflight.is_some(),
        "the survivor's prefetched step is preserved, not relaunched"
    );
    assert_eq!(pool.free_pages(), 4, "the finished lane returned its pages");

    // The next admission takes the lowest free ids: the just-freed pages.
    let reused = pool
        .lease(2)
        .expect("the finished lane's pages are reusable");
    assert_ne!(reused.tag(), tag, "a re-lease is a new ownership epoch");
    let stale = ember_core::PageTagCheck {
        row: 0,
        slot: 2,
        page: u64::from(pages[0] as u32),
        expected: tag,
    };
    let mismatch = pool.verify_all([stale]);
    assert_eq!(mismatch.len(), 1);
    assert_eq!(mismatch[0].found, reused.tag());
}

/// The H1 fence must not serialise an unrelated finish: a lane the prefetch
/// does not stage returns immediately and leaves the prefetch for its
/// surviving rows.
#[test]
fn finishing_a_lane_the_prefetch_does_not_name_does_not_wait() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut serving = replay_serving(false, &[], false);
    let pool = PagePool::new(4);
    serving.kv_pool = Some(pool.clone());
    let lease = pool.lease(2).expect("the finishing lane's pages");
    let mut lane = test_live(pair().0);
    lane.gone = true;
    lane.slot = 3;
    lane.resume.generation = 7;
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![2],
        vec![7],
        vec![0],
        vec![1],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));

    assert!(
        serving.finish_lane(lane, &mut None).is_none(),
        "no pending world fact"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        0,
        "a lane with no row in the prefetch returns without waiting"
    );
    assert!(serving.dense_inflight.is_some());
    assert_eq!(pool.free_pages(), 4);
}

/// H2: an abort drains any prefetched launch before `abandon_wave` returns
/// the lanes' leases. Tested at the fence seam; the probe counts the wait.
#[test]
fn a_wave_abort_drains_the_prefetch_before_any_lease_returns() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut serving = replay_serving(false, &[], false);
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![1],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    assert!(serving.fence_all_inflight());
    assert_eq!(waits.load(Ordering::SeqCst), 1);
    assert!(serving.dense_inflight.is_none());
    assert_eq!(
        destroys.load(Ordering::SeqCst),
        1,
        "the drained launch's event is released once"
    );
}

/// A hit's restored prefix half is owned by the cache entry's lease, not by
/// the lane's suffix lease. Evicting the entry while the prefetch is live
/// makes the prefix pages fail the check; the suffix stays valid.
#[test]
fn a_hit_checks_the_entry_tag_for_the_prefix_half() {
    let mut serving = replay_serving(false, &[], false);
    let pool = PagePool::new(16);
    serving.kv_pool = Some(pool.clone());
    let mut store = pool.lease(4).expect("a storing request's window");
    let entry_lease = store.split_prefix(2).expect("the entry owns two pages");
    let entry_tag = entry_lease.tag();
    let mut entry = cached(&[1, 2, 3, 4], 5, 0, 4);
    entry.pages = entry_lease
        .pages()
        .iter()
        .map(|page| *page as i32)
        .collect();
    entry.lease = Some(entry_lease);
    let prefix_pages = entry.pages.clone();
    serving.cached.push_back(entry);

    let suffix = pool.lease(2).expect("the lane's suffix");
    let suffix_tag = suffix.tag();
    let mut lane = test_live(pair().0);
    lane.resume.prefix_len = 32; // two pages at 16 tokens/page
    lane.resume.prefix_slot = 5;
    lane.pages = prefix_pages.clone();
    lane.pages
        .extend(suffix.pages().iter().map(|page| *page as i32));
    lane.pool_lease = Some(suffix);
    serving
        .stage_batch(std::slice::from_mut(&mut lane))
        .expect("the hit's composed list stages");

    assert_eq!(
        serving.dense_row_tags(&lane),
        (entry_tag, suffix_tag),
        "the prefix half is the entry's lease, the suffix the lane's"
    );
    let inflight = DenseInflight {
        sequence: 9,
        frame: 1,
        slots: vec![0],
        generations: vec![lane.resume.generation],
        prefix_tags: vec![entry_tag],
        lease_tags: vec![suffix_tag],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };
    let live = [lane];
    let (checks, _) = collect_page_tag_checks(16, &inflight, &live).expect("checks");
    let checks: Vec<_> = checks.collect();
    assert_eq!(checks.len(), 4);
    assert!(checks[..2].iter().all(|check| check.expected == entry_tag));
    assert!(checks[2..].iter().all(|check| check.expected == suffix_tag));
    assert!(
        pool.verify_all(&checks).is_empty(),
        "entry tag {entry_tag}, suffix tag {suffix_tag}: {:?}",
        pool.verify_all(&checks)
    );

    // Evict the entry (as an unpinned hit allows) and let a new request
    // take its prefix pages. The captured prefix tag must no longer match.
    serving.cached.clear();
    let thief = pool
        .lease(2)
        .expect("the evicted prefix pages are reusable");
    let mismatches = pool.verify_all(&checks);
    assert_eq!(mismatches.len(), 2, "both prefix pages are foreign");
    assert!(mismatches
        .iter()
        .all(|mismatch| mismatch.found == thief.tag()));
}

/// Adding history to a dense lane must not add per-page verifier scratch.
#[test]
fn pooled_dense_tag_checks_use_row_sized_scratch() {
    let mut short_bytes = None;
    for (lanes, pages_per_lane) in [(2usize, 1010), (16, 1), (16, 1024), (32, 1010)] {
        let pool = PagePool::new(lanes * pages_per_lane);
        let leases = pool
            .lease_wave(&vec![pages_per_lane; lanes])
            .expect("the whole wave fits");
        let tags: Vec<u64> = leases.iter().map(PageLease::tag).collect();
        let mut live = Vec::with_capacity(lanes);
        for (index, lease) in leases.into_iter().enumerate() {
            let mut lane = test_live(pair().0);
            lane.slot = index as i64;
            lane.resume.generation = index as i64 + 1;
            lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
            lane.pool_lease = Some(lease);
            live.push(lane);
        }
        let inflight = DenseInflight {
            sequence: 1,
            frame: 0,
            slots: (0..lanes as i64).collect(),
            generations: (1..=lanes as i64).collect(),
            prefix_tags: vec![0; lanes],
            lease_tags: tags,
            event: None,
            timeline: None,
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        };
        // Exercise the production seam, not only the raw pool scan: the
        // row's captured tag is checked before its commit flag is honoured.
        let mut serving = replay_serving(false, &[], false);
        serving.kv_pool = Some(pool);
        let mut commit = vec![true; lanes];
        let (allocated, ()) = super::alloc_probe::count_allocations(|| {
            serving
                .fail_tag_mismatched_rows(&inflight, &mut live, &mut commit)
                .expect("the wave checks");
        });
        if lanes == 16 {
            assert_eq!(*short_bytes.get_or_insert(allocated.bytes), allocated.bytes);
        }
        assert_eq!(commit, vec![true; lanes]);
        assert!(live.iter().all(|lane| lane.failure.is_none() && !lane.done));
    }
}

/// A launch's completion event is released exactly once on every path that
/// drops the inflight: a committed drain, a refused prefetch, the
/// `dense_inflight = None` clear and every `?` early return. The probe
/// counts destroys without needing a CUDA context.
#[test]
fn an_inflight_event_is_destroyed_exactly_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn inflight(counter: &Arc<AtomicUsize>) -> DenseInflight {
        DenseInflight {
            sequence: 9,
            frame: 1,
            slots: vec![2],
            generations: vec![7],
            prefix_tags: vec![0],
            lease_tags: vec![0],
            event: Some(DenseEvent::probe(Arc::clone(counter))),
            timeline: None,
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        }
    }
    let destroyed = Arc::new(AtomicUsize::new(0));
    {
        let step = inflight(&destroyed);
        step.event.as_ref().unwrap().record(0).unwrap();
        assert_eq!(destroyed.load(Ordering::SeqCst), 0, "still owned");
    }
    assert_eq!(
        destroyed.load(Ordering::SeqCst),
        1,
        "a committed drain destroys its event when the inflight drops"
    );
    let mut cleared = Some(inflight(&destroyed));
    drop(cleared.take());
    assert_eq!(
        destroyed.load(Ordering::SeqCst),
        2,
        "the clear path destroys the stored event"
    );
}

/// A failed `event_record` still leaves the event owned by the guard: the
/// `?` in `launch_dense_step` drops the event that was just created.
#[test]
fn a_failed_event_record_still_destroys_the_event() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let destroyed = Arc::new(AtomicUsize::new(0));
    {
        let event = DenseEvent::probe_failing(Arc::clone(&destroyed));
        assert!(event.record(0).is_err(), "the probe injects the failure");
    }
    assert_eq!(
        destroyed.load(Ordering::SeqCst),
        1,
        "the guard destroys the event on the record error path"
    );
}

/// A drain `?` early return drops the local inflight before the function
/// returns; that drop destroys the event on the error path too.
#[test]
fn an_inflight_event_is_destroyed_on_a_drain_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn drain_like(counter: &Arc<AtomicUsize>) -> Result<()> {
        let inflight = DenseInflight {
            sequence: 9,
            frame: 1,
            slots: vec![2],
            generations: vec![7],
            prefix_tags: vec![0],
            lease_tags: vec![0],
            event: Some(DenseEvent::probe(Arc::clone(counter))),
            timeline: None,
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        };
        let _ = inflight.covers(&[]);
        anyhow::bail!("readback failed")
    }
    let destroyed = Arc::new(AtomicUsize::new(0));
    assert!(drain_like(&destroyed).is_err());
    assert_eq!(
        destroyed.load(Ordering::SeqCst),
        1,
        "a `?` early return destroys the inflight event"
    );
}

/// Explicit release is idempotent: neither the explicit destroy nor the
/// destructor can release the same CUDA event twice.
#[test]
fn a_dense_event_destroy_is_idempotent() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let destroyed = Arc::new(AtomicUsize::new(0));
    let mut event = DenseEvent::probe(Arc::clone(&destroyed));
    event.destroy();
    event.destroy();
    drop(event);
    assert_eq!(destroyed.load(Ordering::SeqCst), 1);
}

/// The prefetched step runs before the current step commits, so the budget
/// test must survive both the current token and the launch it precedes. A
/// lane that would finish here is left for the normal launch.
#[test]
fn a_prefetch_reserves_the_budget_for_both_steps() {
    let mut lane = test_live(pair().0);
    lane.budget = 4;
    lane.steps = 1;
    lane.out = vec![1, 2];
    assert!(dense_lane_survives_next(&lane));
    lane.steps = 3;
    assert!(
        !dense_lane_survives_next(&lane),
        "the committed step reaches the budget"
    );
    lane.steps = 1;
    lane.out = vec![1, 2, 3];
    assert!(
        !dense_lane_survives_next(&lane),
        "the next token reaches the budget"
    );
    // A speculative lane's `steps` counts rounds, not tokens. The
    // prefetch budget must read the position its sidecar committed, or a
    // lane one token short of its budget would be prefetched past it.
    lane.steps = 1;
    lane.out = vec![1, 2];
    let mut sidecar = mtp_test_sidecar();
    sidecar.lane.consumed = 4; // one prompt token + three committed
    sidecar.lane.generated = 4;
    lane.mtp = Some(sidecar);
    lane.ids = vec![1].into();
    assert!(
        !dense_lane_survives_next(&lane),
        "the committed position reaches the budget, not the round count"
    );
    lane.mtp = None;
    lane.steps = 0;
    lane.out.clear();
    lane.done = true;
    assert!(!dense_lane_survives_next(&lane));
    assert!(!dense_lane_live(&lane));
    lane.done = false;
    lane.failure = Some(anyhow::anyhow!("failed"));
    assert!(!dense_lane_survives_next(&lane));
}

#[test]
fn the_pending_input_no_publication_verdict_comes_from_the_record() {
    assert!(pending_input_published_nothing(true, &[], 0, false));
    assert!(
        !pending_input_published_nothing(true, &[7], 0, false),
        "a recorded token is a publication"
    );
    assert!(
        !pending_input_published_nothing(true, &[], 2, false),
        "a terminal status publishes no token but is not a failure"
    );
    assert!(
        !pending_input_published_nothing(true, &[], 0, true),
        "a stop id omitted from the record is still a publication"
    );
    assert!(
        !pending_input_published_nothing(false, &[], 0, false),
        "a non-sampling launch has no verdict"
    );
}

/// A terminal status on one row ends only that lane: the sibling shares the
/// publication call, not its record, so it keeps decoding and its sampled
/// token is its own.
#[test]
fn one_terminal_lane_does_not_finish_its_siblings() {
    let mut second = test_live(pair().0);
    second.slot = 1;
    let lives = [test_live(pair().0), second];
    let (sampled, terminal) = decode_readback(
        &lives,
        false,
        &[true, true],
        &[],
        9,
        |row| match row {
            0 => (vec![7, 11], 2, 1, 9),
            1 => (vec![3, 5, 9], 1, 1, 9),
            other => panic!("unexpected publication row {other}"),
        },
        |_| -1,
    );
    assert_eq!(terminal, [true, false], "only the finished row is terminal");
    assert_eq!(sampled, [11, 9], "each row samples its own last token");
    assert_ne!(
        sampled[0], sampled[1],
        "a sibling must not inherit the finished row's token"
    );
}

/// Completed lanes leave holes. A replacement takes the lowest free physical
/// slot; only a full table refuses it. Refused requests never enter the table,
/// so they cannot shift a surviving lane's state row or page lease.
#[test]
fn replacements_take_a_hole_not_a_survivor_slot() {
    assert_eq!(free_lane_slot(&[true, false, true, false]), Some(1));
    assert_eq!(free_lane_slot(&[true, true, false, true]), Some(2));
    assert_eq!(free_lane_slot(&[true, true]), None);
    let mut used = [true, true, false, false];
    used[1] = false;
    assert_eq!(free_lane_slot(&used), Some(1));
}

/// A completed ladder that holds a world fact is adopted only by its own
/// plan, not by world readiness: the peers have already moved on, and the
/// holding rank must apply the fact before it decodes.
#[test]
fn a_held_completed_lane_waits_for_its_own_plan() {
    let mut serving = replay_serving(false, &[], false);
    let mut joiner = test_live(pair().0);
    joiner.slot = 6;
    joiner.streaming = false;
    assert!(joiner.sink.hold(LaneFact::CheckpointRefused));
    let mut joining = vec![joiner];
    let mut lives = Vec::new();
    let plan = work_plan(Vec::new(), Vec::new(), true);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect("a held lane is not a step failure");
    assert_eq!(joining.len(), 1, "the fact keeps the lane live");
    assert!(
        lives.is_empty(),
        "it does not decode before the fact clears"
    );
    assert!(joining[0].sink.release(LaneFact::CheckpointRefused));
    let plan = work_plan(Vec::new(), vec![6], true);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect("the cleared lane joins after the plan");
    assert!(joining.is_empty());
    assert_eq!(lives.len(), 1);
}

/// A completed lane the plan names as waiting is kept joining after this
/// boundary applied the fact that held it; the next plan adopts it. The
/// plan's `waiting` list is what distinguishes this wait from a world that
/// never agreed the lane is ready, which remains a typed step failure. The
/// decision is taken before the drained branch, so both paths handle the
/// same state identically.
#[test]
fn a_completed_lane_the_plan_names_as_waiting_stays_joining() {
    for drained in [false, true] {
        let mut serving = replay_serving(false, &[], false);
        let mut joiner = test_live(pair().0);
        joiner.slot = 6;
        joiner.streaming = false;
        joiner.prefill = None;
        let mut joining = vec![joiner];
        let mut lives = vec![test_live(pair().0)];
        let plan = work_plan_lists(Vec::new(), Vec::new(), vec![6], drained, Vec::new());
        let mut first_error = None;
        serving
            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
            .expect("a waiting lane is not a step failure");
        assert!(first_error.is_none(), "drained={drained}: {first_error:#?}");
        assert_eq!(
            joining.len(),
            1,
            "drained={drained}: the plan's wait keeps the lane joining"
        );
        assert_eq!(
            lives.len(),
            1,
            "drained={drained}: it does not decode before its own plan"
        );
        let next = work_plan(Vec::new(), vec![6], drained);
        serving
            .prefill_joiner_turns(&mut joining, &mut lives, &next, &mut first_error)
            .expect("the next plan adopts it");
        assert!(
            joining.is_empty(),
            "drained={drained}: the next plan adopts the lane"
        );
        assert_eq!(lives.len(), 2, "drained={drained}: it joins the decode set");
    }
}

/// A planned window the rank did not stage is a typed step failure: the
/// plan's `[start, end)` is the shape every rank must launch, so a local
/// rung that moved since the report cannot be launched under its name.
#[test]
fn a_planned_window_the_rank_did_not_stage_fails_the_step() {
    let mut serving = replay_serving(false, &[], false);
    let mut joiner = test_live(pair().0);
    joiner.slot = 4;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(4, 0, 32)], Vec::new(), false);
    let error = serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect_err("a moved window is refused before the launch");
    assert!(error.to_string().contains("staged"), "{error:#}");
}

/// A plan-ordered turn list must remove every finished ladder without
/// re-indexing the vector under the remaining turns. The plan may name the
/// four lanes in any order (here `[2, 0, 3, 1]`); each lane's stored ladder
/// completes on its turn. The pre-plan cursor removal took indices out of a
/// shrinking vector, so a high index after a low one read past the end
/// (the boot-2 rank-thread panic). Slots, not vector positions, are the
/// removal key now.
#[test]
fn a_plan_ordered_prefill_removes_finished_lanes_without_panicking() {
    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 4;
    let mut joining: Vec<Live> = (0..4)
        .map(|slot| {
            let mut lane = test_live(pair().0);
            lane.slot = slot;
            lane.streaming = false;
            lane.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
            lane
        })
        .collect();
    let mut lives = vec![test_live(pair().0)];
    let turns = vec![2, 0, 3, 1]
        .into_iter()
        .map(|slot| planned_turn(slot, 0, 64))
        .collect();
    let plan = work_plan(turns, Vec::new(), false);
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("a plan-ordered joiner list is not an error");
    assert!(joining.is_empty(), "every finished ladder leaves joining");
    assert_eq!(
        lives.len(),
        5,
        "one decoding lane plus the four joined lanes"
    );
    assert!(first_error.is_none(), "{first_error:#?}");
}

/// One plan turn that advances one rung of a stored ladder clears
/// `whole_ladder` before the launch. That selects the deferred lookahead: the
/// decode step in this boundary cannot take over the single-tenant device
/// plane, because the next rung's rows stay in a host buffer until its own
/// launch (`docs/492` §7).
#[test]
fn a_chunk_stepped_join_clears_the_lookahead_before_its_rung() {
    let mut serving = replay_serving(false, &[], false);
    let mut joiner = test_live(pair().0);
    joiner.slot = 3;
    joiner.streaming = false;
    joiner.budget = 10;
    joiner.prefill = Some(Box::new(pending_two_rung_ladder()));
    assert!(
        joiner.prefill.as_ref().expect("staged").whole_ladder,
        "a freshly staged ladder is whole-ladder eligible"
    );
    {
        let script = serving.scripted.as_mut().expect("a replay serving");
        script.prefill_publications.push((0, 3, vec![11], 11));
        script.prefill_publications.push((1, 3, vec![12], 12));
    }
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(3, 0, 64)], Vec::new(), false);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect("the planned turn launches");
    assert_eq!(joining.len(), 1, "one rung is left");
    let state = joining[0]
        .prefill
        .as_ref()
        .expect("the second rung is staged");
    assert_eq!(state.next, 1, "the turn advanced exactly one rung");
    assert!(
        !state.whole_ladder,
        "the chunk-stepped path clears the staged lookahead form"
    );
    assert!(
        state.prearmed.is_none(),
        "a scripted replay has no delivery, so the deferred arm cannot start here"
    );
    assert_eq!(
        crate::engram_delivery::prefill_lookahead_arm(state.whole_ladder),
        crate::engram_delivery::PrefillLookahead::Deferred,
        "a chunk-stepped ladder takes the deferred arm, not the staged one"
    );
}
