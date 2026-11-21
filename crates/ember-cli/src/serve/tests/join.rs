//! The `join` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
/// Blocker 1: `retire_planned_lanes` used to run only when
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
        let mut lanes = std::collections::BTreeMap::new();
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

/// The rebase: the cover's choice of launch shape is a launch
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
                slots: vec![slot],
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
        }],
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

/// Blocker 3: the admission plan decides the restore the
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
    input.ids = ids.clone();
    let candidates = vec![WaveCandidate {
        stamp: RequestStamp::now(),
        conn,
        req: serde_json::json!({}),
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
        let mut lanes = std::collections::BTreeMap::new();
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
    let mismatch = pool.verify_all(&[stale]);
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

/// Ticket step 5: run the 2-lane and 32-lane host waves with the check
/// enabled and report row 0. The row's staged pages are exactly its lease's
/// ids and its expected tag equals the pool's actual tag; row 0 does not
/// trip. This is the CPU/ownership half only (no GPU or package in this
/// cell), so it cannot observe the decode graph's degenerate row 0.
#[test]
fn row_zero_does_not_trip_the_tag_check_in_2_or_32_lane_waves() {
    for lanes in [2usize, 32] {
        let pages_per_lane = 1_010usize;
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
        serving.kv_pool = Some(pool.clone());
        let mut commit = vec![true; lanes];
        serving
            .fail_tag_mismatched_rows(&inflight, &mut live, &mut commit)
            .expect("the wave checks");
        assert_eq!(commit, vec![true; lanes]);
        assert!(live.iter().all(|lane| lane.failure.is_none() && !lane.done));

        let (checks, row_to_live) = collect_page_tag_checks(128, &inflight, &live).expect("checks");
        assert_eq!(checks.len(), lanes * pages_per_lane);
        assert_eq!(row_to_live[0], Some(0));
        assert!(
            pool.verify_all(&checks).is_empty(),
            "{lanes}-lane wave: no row, including row 0, reads foreign pages"
        );
        let row0 = checks[0];
        let actual = pool
            .verify_all(&[ember_core::PageTagCheck {
                expected: 0,
                ..row0
            }])
            .first()
            .map_or(row0.expected, |mismatch| mismatch.found);
        assert_eq!(actual, row0.expected, "row 0's actual tag is its lease tag");
        let mut scan = None;
        for _ in 0..20 {
            let started = std::time::Instant::now();
            assert!(pool.verify_all(&checks).is_empty());
            let elapsed = started.elapsed();
            scan = Some(scan.map_or(elapsed, |best: std::time::Duration| best.min(elapsed)));
        }
        let mut collect = None;
        for _ in 0..20 {
            let started = std::time::Instant::now();
            let (built, _) =
                collect_page_tag_checks(128, &inflight, &live).expect("checks collect");
            let elapsed = started.elapsed();
            std::hint::black_box(built);
            collect = Some(collect.map_or(elapsed, |best: std::time::Duration| best.min(elapsed)));
        }
        eprintln!(
            "[page-tag] {lanes}-lane wave: row 0 slot {} page {} expected tag {} \
                 actual tag {}; {} pages checked, 0 mismatches; collect+scan min {:?} \
                 (scan {:?})",
            row0.slot,
            row0.page,
            row0.expected,
            actual,
            checks.len(),
            collect.expect("twenty collections") + scan.expect("twenty scans"),
            scan.expect("twenty scans")
        );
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
    lane.ids = vec![1];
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

/// A stored ladder with one 64-token rung the plan can name. Advancing it
/// once finishes the ladder without device work in a CPU replay.
pub(crate) fn pending_prefill_ladder(start: usize, end: usize) -> PrefillState {
    PrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: Vec::new(),
            launches: 0,
            unresolved: Vec::new(),
        },
        reports: vec![crate::contract_stage::Report {
            graph: "prefill64".to_string(),
            bytes: 64,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence: 1,
            boundary: None,
        }],
        next: 0,
        first_rung: None,
        sentinel_staged: true,
        cohort: 1,
        prearmed: None,
        whole_ladder: true,
        staging: Default::default(),
    }
}

/// A stored ladder with two rungs: one chunk-stepped plan turn advances
/// only the first, so the state stays live across a boundary.
pub(crate) fn pending_two_rung_ladder() -> PrefillState {
    let mut state = pending_prefill_ladder(0, 64);
    state.reports[0].sample = true;
    state.reports.push(crate::contract_stage::Report {
        graph: "prefill64".to_string(),
        bytes: 64,
        skipped: Vec::new(),
        sample: true,
        pending_input: false,
        prompt_start: 64,
        prompt_end: 128,
        frame: 0,
        sequence: 2,
        boundary: None,
    });
    state
}

/// The plan turn that stages `[start, end` on `slot`.
pub(crate) fn planned_turn(slot: i64, start: usize, end: usize) -> crate::launch_plan::PrefillTurn {
    crate::launch_plan::PrefillTurn {
        slot,
        start,
        end,
        tokens: end.saturating_sub(start),
        cost_us: crate::continuous::prefill_launch_cost_us(end.saturating_sub(start)),
        class: crate::launch_plan::LaneClass::Cold,
    }
}

/// A step plan carrying exactly this prefill decision.
pub(crate) fn work_plan(
    prefill: Vec<crate::launch_plan::PrefillTurn>,
    ready: Vec<i64>,
    drained: bool,
) -> crate::launch_plan::StepPlan {
    work_plan_restaging(prefill, ready, drained, Vec::new())
}

/// [`work_plan`] with the slots the plan demoted to a re-stage.
pub(crate) fn work_plan_restaging(
    prefill: Vec<crate::launch_plan::PrefillTurn>,
    ready: Vec<i64>,
    drained: bool,
    restage: Vec<i64>,
) -> crate::launch_plan::StepPlan {
    work_plan_lists(prefill, ready, Vec::new(), drained, restage)
}

/// A step plan carrying the prefill decision with every explicit list.
pub(crate) fn work_plan_lists(
    prefill: Vec<crate::launch_plan::PrefillTurn>,
    ready: Vec<i64>,
    waiting: Vec<i64>,
    drained: bool,
    restage: Vec<i64>,
) -> crate::launch_plan::StepPlan {
    crate::launch_plan::StepPlan {
        work: Some(crate::launch_plan::StepWork {
            prefill,
            ready,
            waiting,
            restage,
            classes: std::collections::BTreeMap::new(),
            budget: crate::launch_plan::WorkBudget::default(),
            decode_steps: 1,
            drained,
        }),
        ..crate::launch_plan::StepPlan::default()
    }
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
/// plan's `[start, end` is the shape every rank must launch, so a local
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
/// launch.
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
        crate::engram_delivery::prefill_lookahead_arm(
            crate::engram_delivery::prefill_lookahead_switch(false),
            state.whole_ladder
        ),
        crate::engram_delivery::PrefillLookahead::Deferred,
        "a chunk-stepped ladder takes the deferred arm, not the staged one"
    );
}

/// One fitted report at `[start, end` with a graph name and sequence.
fn window_report(
    graph: &str,
    start: usize,
    end: usize,
    sequence: i64,
) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: end.saturating_sub(start),
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: start,
        prompt_end: end,
        frame: 0,
        sequence,
        boundary: None,
    }
}

/// The admission prefetch names the first rung whose graph consumes Engram
/// rows, not the ladder's first report. Both ladders open with `init` (or
/// `restore` on a hit), which stages no rows; selecting report 0 would hash an
/// empty window and leave the first prefill on the captured mailbox handshake.
#[test]
fn the_admission_prefetch_names_the_first_prefill_rung() {
    let consumes = |graph: &str| graph == "prefill64";
    let reports = vec![
        window_report("init1", 0, 0, 1),
        window_report("prefill64", 0, 64, 2),
        window_report("prefill64", 64, 128, 3),
    ];
    assert_eq!(Serving::first_engram_rung(&reports, consumes), Some(1));
    assert_eq!(
        Serving::first_engram_rung(&reports[..1], consumes),
        None,
        "an init-only ladder has no window to prefetch"
    );
    assert_eq!(
        Serving::first_engram_rung(
            &[
                window_report("init1", 0, 0, 1),
                window_report("snapshot1", 0, 0, 2),
            ],
            consumes
        ),
        None,
        "a state-transfer tail has no consuming window"
    );
}

/// A staged admission arm survives the ladder's non-consuming first rung.
///
/// The `init` launch stages no frame; if it took the arm, the guard would drop
/// and abort window 0's delivery before its prefill even launched. A consuming
/// launch takes the arm, and an arm for another graph/sequence is released
/// there rather than left at the FIFO head.
#[test]
fn a_non_consuming_rung_leaves_the_admission_arm_for_the_first_prefill() {
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let mut prearmed = Some(PrearmedEngram::Staged {
        graph: "prefill64".to_string(),
        sequence: 7,
        guard: delivery.arm_for_test("prefill64"),
    });
    assert!(
        Serving::take_prearmed_engram(&mut prearmed, false, "init1", 1).is_none(),
        "init must launch without taking window 0's frame"
    );
    assert!(prearmed.is_some(), "init must not drop window 0's frame");
    let taken = Serving::take_prearmed_engram(&mut prearmed, true, "prefill64", 7)
        .expect("the first prefill takes its admission arm");
    assert!(taken.names("prefill64", 7));
    assert!(prearmed.is_none());

    let mut stale = Some(PrearmedEngram::Staged {
        graph: "prefill64".to_string(),
        sequence: 7,
        guard: delivery.arm_for_test("prefill64"),
    });
    assert!(
        Serving::take_prearmed_engram(&mut stale, true, "prefill64", 8).is_none(),
        "a consuming rung does not launch another rung's frame"
    );
    assert!(
        stale.is_none(),
        "a stale arm must be released, not left at the FIFO head"
    );
}

/// A speculative lane reports the ladder it actually ran.
///
/// Every `--mtp` turn printed `prefill_us 0`: `prefill_step`
/// returned straight into `mtp_prefill_step`, and only the dense branch
/// started `per_request.prefill_started` and wrote `per_request.prefill_us`
/// when the ladder emptied. The stamp is what lets a receipt separate a
/// speculative prefill from its queue.
#[test]
fn an_mtp_lane_reports_the_prefill_ladder_it_ran() {
    let mut serving = replay_serving(false, &[], false);
    // The synthetic admission the scripted rungs stand in for still passes
    // the product vocabulary gate.
    serving.contracts.model.vocabulary = 248_320;
    let mut lane = test_live(pair().0);
    lane.slot = 3;
    lane.streaming = false;
    lane.budget = 4;
    lane.mtp_prefill = Some(Box::new(mtp_chunked_ladder(64, 0, 3, 1, 0, 64, 2)));
    assert!(lane.per_request.prefill_started.is_none());
    serving
        .prefill_step(&mut lane)
        .expect("the first rung launches");
    assert!(
        lane.per_request.prefill_started.is_some(),
        "the ladder's clock starts at its first rung"
    );
    assert_eq!(
        lane.per_request.prefill_us, 0,
        "one rung of two is not the ladder's end"
    );
    std::thread::sleep(std::time::Duration::from_millis(5));
    serving
        .prefill_step(&mut lane)
        .expect("the second rung completes the ladder");
    assert!(
        lane.mtp_prefill.is_none(),
        "the ladder installed its sidecar"
    );
    assert!(
        lane.per_request.prefill_us >= 5_000,
        "the line reports the ladder's wall time, not a zero stamp: {}",
        lane.per_request.prefill_us
    );
    assert!(lane.failure.is_none(), "{:#?}", lane.failure);
}

/// A speculative join advances one rung per boundary with decode steps in
/// between, so its successor is not the immediately following Engram
/// launch. `prefill_joiner_turns` clears the MTP ladder's `whole_ladder`
/// exactly as it clears the dense one; arming across the decode steps would
/// hand the package's single staging frame to the wrong launch
/// .
#[test]
fn a_chunk_stepped_mtp_join_clears_the_lookahead_before_its_rung() {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.vocabulary = 248_320;
    let mut joiner = test_live(pair().0);
    joiner.slot = 3;
    joiner.streaming = false;
    joiner.budget = 4;
    joiner.mtp_prefill = Some(Box::new(mtp_chunked_ladder(64, 0, 3, 1, 0, 64, 2)));
    assert!(
        joiner.mtp_prefill.as_ref().expect("staged").whole_ladder,
        "a freshly staged ladder is whole-ladder eligible"
    );
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(3, 0, 32)], Vec::new(), false);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect("the planned turn launches");
    assert_eq!(joining.len(), 1, "one rung is left");
    let state = joining[0]
        .mtp_prefill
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
        crate::engram_delivery::prefill_lookahead_arm(
            crate::engram_delivery::prefill_lookahead_switch(false),
            state.whole_ladder
        ),
        crate::engram_delivery::PrefillLookahead::Deferred,
        "a chunk-stepped ladder takes the deferred arm, not the staged one"
    );
}

/// Four ranks run the same chunk-stepped continuous join with a decoding
/// lane live under the lookahead's default decision: no switch
/// is set, so the arm is on, and `whole_ladder == false` selects the deferred
/// form. Every rank clears `whole_ladder` before the rung; a scripted replay
/// has no delivery, so no host buffer is actually armed here, and every rank
/// publishes the same joined-lane tokens: rank agreement is unchanged.
#[test]
fn four_ranks_a_chunk_stepped_join_takes_the_deferred_arm_and_its_tokens() {
    const RANKS: usize = 4;
    assert!(
        crate::engram_delivery::prefill_lookahead_switch(false),
        "the lookahead must be on by default"
    );
    let run = || -> Vec<(i64, Vec<u32>)> {
        let results = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for rank in 0..RANKS {
                let results = std::sync::Arc::clone(&results);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.rank = rank;
                    {
                        let script = serving.scripted.as_mut().expect("a replay serving");
                        script.prefill_publications.push((0, 1, vec![11], 11));
                        script.prefill_publications.push((1, 1, vec![12], 12));
                    }
                    let mut joiner = test_live(pair().0);
                    joiner.slot = 1;
                    joiner.streaming = false;
                    joiner.budget = 10;
                    joiner.prefill = Some(Box::new(pending_two_rung_ladder()));
                    let mut decode = test_live(pair().0);
                    decode.slot = 2;
                    decode.streaming = false;
                    decode.budget = 10;
                    let mut joining = vec![joiner];
                    let mut lives = vec![decode];
                    for (index, (start, end)) in
                        [(0usize, 64usize), (64, 128)].into_iter().enumerate()
                    {
                        let plan = work_plan(vec![planned_turn(1, start, end)], Vec::new(), false);
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
                            .expect("the plan turn launches");
                        if index == 0 {
                            let state = joining[0]
                                .prefill
                                .as_ref()
                                .expect("the second rung is staged");
                            assert!(
                                state.prearmed.is_none(),
                                "rank {rank}: a scripted replay has no delivery to arm"
                            );
                            assert_eq!(
                                crate::engram_delivery::prefill_lookahead_arm(
                                    crate::engram_delivery::prefill_lookahead_switch(false),
                                    state.whole_ladder
                                ),
                                crate::engram_delivery::PrefillLookahead::Deferred,
                                "rank {rank}: the chunk-stepped join takes the deferred arm"
                            );
                        }
                    }
                    let lane = lives
                        .iter()
                        .find(|lane| lane.slot == 1)
                        .expect("the joined lane completed into the live set");
                    assert!(lane.failure.is_none(), "rank {rank}: {:#?}", lane.failure);
                    results.lock().unwrap().push((lane.slot, lane.out.clone()));
                });
            }
        });
        let mut out = results.lock().unwrap().clone();
        out.sort_by_key(|(slot, _)| *slot);
        out
    };
    let out = run();
    assert_eq!(out.len(), RANKS);
    for (slot, tokens) in &out {
        assert_eq!(*slot, 1, "every rank ran the same physical lane");
        assert_eq!(
            tokens.as_slice(),
            &[11, 12],
            "the joined ladder published its own tokens"
        );
    }
}

/// The default lookahead decision is taken on a whole-ladder run: four
/// ranks each stage the same two-rung ladder that runs to completion in
/// one call, `whole_ladder` stays true through it, and every rank's
/// default decision (no switch set) arms the next rung. The scripted
/// tokens agree across the ranks.
///
/// A CPU replay has no CUDA delivery to copy rows, so the arm's device
/// half is pinned by the `engram_delivery` tests and by the GPU confirm in
/// this test pins the decision the boot takes and rank
/// agreement on the published tokens.
#[test]
fn four_ranks_take_the_default_lookahead_on_a_whole_ladder() {
    const RANKS: usize = 4;
    let results = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let results = std::sync::Arc::clone(&results);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.rank = rank;
                {
                    let script = serving.scripted.as_mut().expect("a replay serving");
                    script.prefill_publications.push((0, 1, vec![11], 11));
                    script.prefill_publications.push((1, 1, vec![12], 12));
                }
                let mut lane = test_live(pair().0);
                lane.slot = 1;
                lane.streaming = false;
                lane.budget = 10;
                let state = pending_two_rung_ladder();
                assert!(state.whole_ladder, "rank {rank}: the ladder is whole");
                assert_eq!(
                    crate::engram_delivery::prefill_lookahead_arm(
                        crate::engram_delivery::prefill_lookahead_switch(false),
                        state.whole_ladder,
                    ),
                    crate::engram_delivery::PrefillLookahead::Staged,
                    "rank {rank}: a whole ladder takes the staged arm"
                );
                lane.prefill = Some(Box::new(state));
                let mut launches = 0;
                while lane.prefill.is_some() {
                    serving
                        .prefill_step(&mut lane)
                        .expect("the ladder runs without a device");
                    launches += 1;
                    assert!(
                        launches <= 2,
                        "rank {rank}: the ladder did not consume its rungs"
                    );
                }
                assert_eq!(launches, 2, "rank {rank}: both rungs launched");
                assert!(lane.failure.is_none(), "rank {rank}: {:#?}", lane.failure);
                results.lock().unwrap().push((lane.slot, lane.out.clone()));
            });
        }
    });
    let mut out = results.lock().unwrap().clone();
    out.sort_by_key(|(slot, _)| *slot);
    assert_eq!(out.len(), RANKS);
    for (slot, tokens) in &out {
        assert_eq!(*slot, 1, "every rank ran the same physical lane");
        assert_eq!(
            tokens.as_slice(),
            &[11, 12],
            "the whole ladder published its own tokens"
        );
    }
}

/// Four ranks stage one plan and execute its turns in the plan's order: a
/// 40 k-resident hit's suffix launches on the first boundary, the 400 k
/// giant is skipped there and takes the plan's turn on the next boundary.
/// The interesting property is not the policy (the pure planner tests
/// cover it) but that the plan is the launch list: every rank's
/// executed-turn trace and its resulting live set are identical, and no
/// rank derives a turn from its own cost table or cursor.
#[test]
fn four_ranks_execute_the_same_planned_prefill_turns() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let results: std::sync::Arc<
        std::sync::Mutex<Vec<(crate::launch_plan::StepPlan, Vec<i64>, Vec<i64>)>>,
    > = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let results = std::sync::Arc::clone(&results);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(world);
                serving.generation = GENERATION;
                let mut joining = Vec::new();
                for (slot, prompt_len, prefix_len, start, end) in [
                    (1i64, 45_000usize, 40_000usize, 40_000usize, 40_512usize),
                    (2i64, 400_000, 0, 0, 2_048),
                ] {
                    let mut lane = test_live(pair().0);
                    lane.slot = slot;
                    lane.streaming = false;
                    lane.ids = vec![7; prompt_len];
                    lane.resume.prefix_len = prefix_len;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(start, end)));
                    joining.push(lane);
                }
                let mut lives = vec![{
                    let mut lane = test_live(pair().0);
                    lane.slot = 3;
                    lane.streaming = false;
                    lane
                }];
                let pool = std::collections::BTreeSet::new();
                let mut first_error = None;

                let first = serving
                    .submit_step_plan(&lives, &joining, 1, false, &pool)
                    .expect("the first plan");
                let work = first.work.as_ref().expect("a prefill decision");
                assert_eq!(work.prefill.len(), 1, "only the hit fits the budget");
                assert_eq!(work.prefill[0].slot, 1);
                serving
                    .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut first_error)
                    .expect("the hit's turn launches");
                assert_eq!(serving.prefill_turns, vec![1]);
                let mut live_slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                live_slots.sort_unstable();
                assert_eq!(live_slots, vec![1, 3]);
                assert_eq!(joining.len(), 1, "the giant is still prefilling");

                let second = serving
                    .submit_step_plan(&lives, &joining, 4, false, &pool)
                    .expect("the second plan");
                let work = second.work.as_ref().expect("a prefill decision");
                assert_eq!(work.prefill[0].slot, 2, "the giant's turn");
                serving
                    .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                    .expect("the giant's turn launches");
                assert_eq!(serving.prefill_turns, vec![1, 2]);
                let mut live_slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                live_slots.sort_unstable();
                assert_eq!(live_slots, vec![1, 2, 3]);
                results.lock().unwrap().push((
                    (*second).clone(),
                    serving.prefill_turns.clone(),
                    live_slots,
                ));
            });
        }
    });
    let results = results.lock().unwrap();
    assert_eq!(results.len(), RANKS);
    for row in results.iter().skip(1) {
        assert_eq!(row.0, results[0].0, "every rank receives the same plan");
        assert_eq!(row.1, results[0].1, "every rank launches the same turns");
        assert_eq!(row.2, results[0].2, "the same lanes go live");
    }
    assert_eq!(results[0].1, vec![1, 2]);
    assert_eq!(world.abort_reason(), None);
}

/// A session-cache serving for the join-restore tests: the resident ring,
/// the session switch and a boot identity the fixture entries carry.
pub(crate) fn join_restore_serving(page: usize) -> Serving {
    let mut serving = session_store_serving(page);
    serving.snapshot_row_lo = 1;
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.max_batch = 1;
    serving
}

/// The chat body and the prompt ids the batch admission derives from it.
pub(crate) fn join_prompt(page: usize) -> (Vec<u8>, Vec<u32>) {
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello ".repeat(24)}],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");
    let probe = join_restore_serving(page);
    let request: serde_json::Value = serde_json::from_slice(&body).expect("request json");
    let input = chat_input(
        &probe,
        probe.tokenizer.as_ref(),
        &request,
        "/v1/chat/completions",
    )
    .expect("the join prompt admits");
    (body, input.ids)
}

/// Store the resident entry a later join restores, and return its span.
///
/// The store runs on the legacy prefix path (the session store verifies an
/// answer round-trip this fixture has no request for) and the lookup runs
/// on the session index, exactly as the four-rank single-path fixture pins.
pub(crate) fn store_join_prefix(serving: &mut Serving, ids: &[u32]) -> usize {
    let page = serving.page_tokens.max(1);
    let span = ids.len().saturating_sub(1) / page * page;
    assert!(span > 0, "the fixture prompt needs a whole page");
    let session_cache = serving.session_cache;
    serving.session_cache = false;
    let stored = serving.prefix_store(
        ids,
        span,
        span,
        false,
        2,
        0,
        &[],
        None,
        span.div_ceil(page) + 1,
        // The fixture stores under the boot's own staged arm: a dense boot
        // stages `Dense`, a speculation-capable one `Speculative`
        // (`prefix_store`'s `dense_arm` gate follows the same rule).
        StateArm::staged(serving.mtp),
        &[],
        false,
    );
    serving.session_cache = session_cache;
    assert!(stored, "the fixture entry stores");
    span
}

/// Run one real continuous boundary that admits the one-lane join, and
/// return the lane. A scripted replay stages no ladder, so the admitted
/// lane is live; the caller attaches the rung the real staging would have
/// produced and moves it to the joining set.
pub(crate) fn join_boundary(
    serving: &mut Serving,
    admission: &crate::continuous::WorldAdmission,
    rank: usize,
    body: &[u8],
) -> Live {
    let (server, _client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.to_vec(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane: 0,
            lanes: 1,
        }),
        wave_checked: true,
        permit: None,
    }]);
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission,
        rank,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .unwrap_or_else(|error| panic!("rank {rank} boundary: {error:#}"));
    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
    assert_eq!(admitted_here, 1, "rank {rank} admits the join");
    assert!(
        joining.is_empty(),
        "rank {rank}: a scripted replay stages no ladder"
    );
    assert_eq!(lives.len(), 1, "rank {rank} holds the admitted lane");
    lives.pop().expect("the admitted lane")
}

/// Prepare one join's admission off the boundary and return the reserved
/// slot. The fixture is pooled and scripted: the CPU replay stages no
/// ladder, so the proposal carries the real admission, lease and slot.
pub(crate) fn pre_admit_join(serving: &mut Serving, body: &[u8]) -> i64 {
    let (server, _client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.to_vec(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane: 0,
            lanes: 1,
        }),
        wave_checked: true,
        permit: None,
    }]);
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let prep = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    prep.announce_initial(1, 1, &[false])
        .expect("the preparation world's initial wave");
    prep.enter_wave(0, 1).expect("the preparation rank enters");
    prep.set_live(0, 1);
    assert!(
        prep.announce_join(2, 1, &[false]),
        "the preparation world's join"
    );
    serving.pre_admit_next_join(&mut held, &mut lives, &mut joining, 0, &prep);
    assert!(held.is_empty(), "the prepared request left the held queue");
    assert!(lives.is_empty() && joining.is_empty());
    assert_eq!(serving.prepared_joins.len(), 1, "one proposal");
    serving.prepared_joins[0]
        .slot()
        .expect("a prepared lane reserves a slot")
}

/// The off-boundary admission is a proposal: the next boundary's board
/// names the key, and only then is the staged lane committed. The reserved
/// slot is the lane's, and the synchronous admission path did not run.
#[test]
fn a_prepared_join_is_committed_only_when_the_board_names_it() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let slot = pre_admit_join(&mut serving, &body);
    assert_eq!(serving.metrics.session_admission_misses, 1);

    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the join is announced"
    );

    let mut held = std::collections::VecDeque::new();
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the prepared commit");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1);
    assert!(serving.prepared_joins.is_empty(), "the proposal committed");
    assert_eq!(lives.len() + joining.len(), 1);
    let lane = lives
        .first()
        .or_else(|| joining.first())
        .expect("the committed lane");
    assert_eq!(lane.slot, slot, "the reserved slot is the lane's");
}

/// A proposal whose reserved slot is taken by a synchronous admission is
/// not a decision: the boundary drops it and admits the same request
/// through the ordinary path with a different slot.
#[test]
fn a_prepared_join_whose_slot_was_taken_falls_back_to_synchronous_admission() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let reserved = pre_admit_join(&mut serving, &body);

    // A live lane took the prepared slot between the two boundaries.
    let (server, _client) = pair();
    let mut squatter = test_live(server);
    squatter.slot = reserved;
    let mut lives = vec![squatter];

    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the join is announced"
    );

    let mut held = std::collections::VecDeque::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the fallback admission");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1);
    assert!(serving.prepared_joins.is_empty());
    assert_eq!(
        lives.len() + joining.len(),
        2,
        "the squatter and the fallback lane"
    );
    let join = lives
        .iter()
        .chain(joining.iter())
        .find(|lane| lane.slot != reserved)
        .expect("the fallback lane took another slot");
    assert_ne!(
        join.slot, reserved,
        "the proposal did not reuse a taken slot"
    );
}

/// A proposal's prebuilt first rung is copied into its physical slot's
/// rows (`page_tables` and `request_state_rows` at `slot * row`; a partial
/// `row_slot_ids` row in the shared compact row). The slot is not reserved,
/// so a lane admitted into it between the proposal and the commit stages
/// its own rows there; when it has left again, the slot is free and next
/// again, so the commit's "is the slot free and next" checks pass and the
/// stale rung would launch against that lane's rows.
///
/// The commit compares the slot's admission epoch with the one the
/// proposal's own admission was issued: a changed epoch discards the rung
/// and admits the request through the same synchronous path the taken-slot
/// case uses, so every rank still admits the lane the board named.
#[test]
fn a_prepared_join_whose_slot_was_reused_falls_back_to_synchronous_admission() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let reserved = pre_admit_join(&mut serving, &body);
    let proposal_generation = match &serving.prepared_joins[0].outcome {
        PreparedOutcome::Lane(lane) => lane.resume.generation,
        _ => panic!("a pooled proposal stages a lane"),
    };

    // A second lane is admitted into the proposal's slot and finishes
    // before the commit. It stages its own page table and state row at
    // `slot * row`, which is what the proposal copied at prebuild.
    let (server, _client) = pair();
    let attempt = serving
        .admit_one_attempt(
            server.stream,
            "POST",
            "/v1/chat/completions",
            &body,
            "",
            reserved as usize,
            &mut [],
            RefusalReply::Deferred,
            true,
            None,
        )
        .expect("the second lane admits");
    let AdmissionAttempt::Lane(mut squatter) = attempt else {
        panic!("the second lane must be admitted into the proposal's slot");
    };
    assert_eq!(squatter.slot, reserved, "the squatter took the slot");
    assert!(
        squatter.resume.generation > proposal_generation,
        "the reuse advances the slot's admission epoch"
    );
    serving.prefix_abandon(
        squatter.prefix_ticket.take(),
        squatter.resume.prefix_slot,
        squatter.resume.snapshot_slot,
    );
    serving.release_lane_pages(&mut squatter);
    drop(squatter);
    assert!(
        free_slot_for_lanes(&[], serving.max_batch) == Some(reserved as usize),
        "the slot is free and next again: only the epoch remembers the reuse"
    );

    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the join is announced"
    );

    let mut held = std::collections::VecDeque::new();
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the fallback admission");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1);
    assert!(
        serving.prepared_joins.is_empty(),
        "the stale rung is dropped"
    );
    assert_eq!(lives.len() + joining.len(), 1, "the fallback lane");
    let join = lives
        .first()
        .or_else(|| joining.first())
        .expect("the admitted lane");
    assert_eq!(join.slot, reserved, "the slot is free, so it is picked");
    assert!(
        join.resume.generation > proposal_generation,
        "the lane is a fresh admission, not the prebuilt proposal"
    );
}

/// A client that disconnects after its lane was prepared leaves a canceled
/// proposal behind. The stale-boundary seam must return that proposal's
/// prefix ticket, cache pin and snapshot row through the same release a
/// canceled held job uses; dropping the lane leaks all three,
/// blocker 1).
#[test]
fn a_canceled_prepared_join_releases_its_prefix_and_snapshot() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let world = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    world.enter_wave(0, 1).expect("rank enters");
    world.set_live(0, 1);
    assert!(world.announce_join(2, 1, &[false]), "the join is announced");

    let (server, _client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body,
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane: 0,
            lanes: 1,
        }),
        wave_checked: true,
        permit: None,
    }]);
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    serving.pre_admit_next_join(&mut held, &mut lives, &mut joining, 0, &world);
    assert_eq!(serving.prepared_joins.len(), 1, "one proposal");
    let (snapshot_slot, prefix_slot) = match &serving.prepared_joins[0].outcome {
        PreparedOutcome::Lane(lane) => (lane.resume.snapshot_slot, lane.resume.prefix_slot),
        _ => panic!("a pooled proposal stages a lane"),
    };
    assert!(
        serving.reserved_snapshots.contains(&snapshot_slot),
        "the proposal reserved its snapshot row"
    );

    // The client disconnects while the lane waits: the board records the
    // cancellation but deliberately records no refusal.
    let key = crate::continuous::LaneKey::new(2, 0);
    world.cancel(key);
    assert!(world.is_canceled(key));
    assert!(
        world.refusal(key).is_none(),
        "a cancellation is not a refusal"
    );

    // A lagging rank reaches the boundary at an old step: the world has
    // consumed generation 5, so step 0 is stale.
    let local = std::collections::BTreeSet::new();
    world
        .boundary(0, 5, serving.max_batch, &local)
        .expect("the world advances");
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the stale boundary");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert!(
        serving.prepared_joins.is_empty(),
        "the canceled proposal is released"
    );
    assert!(
        !serving.reserved_snapshots.contains(&snapshot_slot),
        "its snapshot row returns"
    );
    assert!(
        !serving
            .cached
            .iter()
            .any(|entry| entry.slot == prefix_slot && entry.in_use),
        "its prefix pin returns"
    );
    assert!(held.is_empty(), "no answer is queued for a gone client");
}

/// A buffered cohort's refused prepared join must answer that lane on its
/// own socket. A prepared lane's connection is deferred, and the stale
/// boundary's refusal was only written into that buffer: the socket then
/// closed with zero bytes, so the front read an empty rank answer for a
/// lane it did not record as canceled. Every retired proposal answers with
/// a status instead, and the sibling lane of the same refused cohort is
/// answered once on its own socket.
#[test]
fn a_refused_prepared_join_answers_its_lane_in_a_buffered_cohort() {
    const PAGE: usize = 16;
    // A buffered (non-streaming) chat cohort: `stream: false` is the
    // default framing, and it is the shape whose lane answer is a whole
    // HTTP response rather than an SSE stream.
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello ".repeat(24)}],
        "max_tokens": 8,
        "stream": false
    }))
    .expect("request body");
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let world = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    world.enter_wave(0, 1).expect("rank enters");
    world.set_live(0, 1);
    assert!(
        world.announce_join(2, 2, &[false, false]),
        "a two-lane join is announced"
    );

    // Lane 0 is prepared off the boundary; lane 1 stays in the held queue.
    // Both clients stay bound: the assertion is the bytes each receives.
    let (server0, client0) = pair();
    let (server1, client1) = pair();
    let job = |stream, lane: usize| Job {
        stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.clone(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane,
            lanes: 2,
        }),
        wave_checked: true,
        permit: None,
    };
    let mut held = std::collections::VecDeque::from([job(server0.stream, 0)]);
    held.push_back(job(server1.stream, 1));
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    serving.pre_admit_next_join(&mut held, &mut lives, &mut joining, 0, &world);
    assert_eq!(serving.prepared_joins.len(), 1, "one proposal");
    assert_eq!(
        serving.prepared_joins[0].key,
        crate::continuous::LaneKey::new(2, 0),
        "lane 0 is the prepared proposal"
    );
    assert_eq!(held.len(), 1, "lane 1 is still held");
    assert_eq!(held[0].wave.expect("a wave tag").lane, 1);

    // The world moves past generation 5 without naming the join, so the
    // boundary at step 0 is stale and settles the announced cohort with a
    // typed refusal for every ready lane.
    let local = std::collections::BTreeSet::new();
    world
        .boundary(0, 5, serving.max_batch, &local)
        .expect("the world advances");
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the stale boundary");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 0, "a refused cohort admits nothing");
    assert!(serving.prepared_joins.is_empty(), "the proposal is retired");
    assert!(held.is_empty(), "the refused held lane is answered");
    assert!(
        world
            .refusal(crate::continuous::LaneKey::new(2, 0))
            .is_some_and(|reason| reason.contains("admission boundary moved past this join")),
        "the world recorded a typed refusal for the prepared lane"
    );
    assert!(
        world.aborted_reason().is_none(),
        "one refused lane must not end the world"
    );
    assert_eq!(
        serving.metrics.errors, 2,
        "each refused lane is answered exactly once"
    );
    for (client, label) in [(client0, "prepared"), (client1, "held")] {
        let reply = read_reply(client);
        assert_eq!(
            reply.matches("HTTP/1.1").count(),
            1,
            "{label}: one status line, not a silent close and not two replies: {reply:?}"
        );
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 500"),
            "{label}: the refusal is on the wire: {reply:?}"
        );
        assert_eq!(
            json_body(&reply)["error"]["code"],
            "internal_error",
            "{label}: the typed failure body"
        );
    }
}

/// A prepared first rung is launched at a later plan, after other launches
/// have selected their own completion frame and submission sequence. The
/// two reserved words must therefore be copied at the launch, not at
/// prebuild: a stale `frame_index` makes the graph publish the init/restore
/// row into a frame the host is not reading, and the state-transfer read
/// then finds a row no request wrote
/// . A write that spans a whole shared buffer is the same class —
/// `live_rows`, the one-lane submission arrays and the command rows — while
/// a partial write into a lane-scoped buffer stays prebuilt.
#[test]
fn a_prepared_first_rung_defers_launch_wide_words_to_its_launch() {
    let buffer = |name: &str, capacity: u64| ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: "int64".to_string(),
        shape: Vec::new(),
        device: None,
        offset: None,
        arena_selector: None,
    };
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 32,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            // Deliberately larger than the selector write: the name rule,
            // not the whole-buffer rule, must defer these two.
            buffer("frame_index", 8),
            buffer("submission_sequence", 16),
            buffer("live_rows", 4),
            buffer("state_command", 64),
            buffer("sampling_grammar_mask", 64),
            buffer("prompt_tokens", 64),
            buffer("page_tables", 64),
            buffer("row_slot_ids", 64),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let write = |name: &str, len: usize| ember_core::frame::FrameWrite {
        launch: 0,
        buffer: name.to_string(),
        offset: 0,
        alloc: None,
        data: None,
        len,
        addr: 0,
        synchronous: false,
        stream: None,
    };
    for (name, len) in [
        ("frame_index", 4),
        ("submission_sequence", 8),
        ("live_rows", 4),
        ("state_command", 8),
        ("sampling_grammar_mask", 8),
        ("row_slot_ids", 64),
    ] {
        assert!(
            prebuild_defers(&plan, &write(name, len)),
            "{name} must be copied at the launch, not at prebuild"
        );
    }
    for (name, len) in [
        ("prompt_tokens", 8),
        ("page_tables", 8),
        ("row_slot_ids", 8),
    ] {
        assert!(
            !prebuild_defers(&plan, &write(name, len)),
            "{name} is a partial lane row and safe to copy at prebuild"
        );
    }
}

/// A proposal the board never names is returned to the held queue before
/// its page lease or snapshot row can pin a later wave.
#[test]
fn a_prepared_join_that_never_commits_is_requeued_after_its_age() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let _slot = pre_admit_join(&mut serving, &body);
    assert_eq!(serving.prepared_joins.len(), 1);
    let mut held = std::collections::VecDeque::new();
    serving.expire_prepared_joins(&mut held, 7);
    assert_eq!(serving.prepared_joins.len(), 1, "young proposals stay");
    serving.expire_prepared_joins(&mut held, 8);
    assert!(
        serving.prepared_joins.is_empty(),
        "the eighth boundary ages the proposal out"
    );
    assert_eq!(held.len(), 1, "the original request is held again");
    assert_eq!(held[0].wave.expect("the wave tag").id, 2);
}

/// Four ranks prepare the same join off the boundary. The board is still
/// the admission: every rank commits the proposal it holds, every plan is
/// identical, and no rank's preparation changes the lane set.
#[test]
fn four_ranks_commit_the_same_prepared_join() {
    const RANKS: usize = 4;
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.max_batch = 3;
                    serving.kv_pool = Some(ember_core::PagePool::new(256));
                    serving.join_preadmit = true;
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = 2;
                    let slot = pre_admit_join(&mut serving, &body);
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    ready.wait();
                    ready.wait();
                    let mut held = std::collections::VecDeque::new();
                    let mut lives = Vec::new();
                    let mut joining = Vec::new();
                    let mut deferred = DeferredWave::default();
                    let ctx = WaveAdmissionContext {
                        admission: &admission,
                        rank,
                        wave: 2,
                    };
                    let mut step = 0u64;
                    let mut admitted_here = 0usize;
                    let mut oldest_admitted = None;
                    let mut first_error = None;
                    serving
                        .continuous_boundary(
                            &mut held,
                            &mut lives,
                            &mut joining,
                            &mut deferred,
                            &ctx,
                            &mut step,
                            &mut admitted_here,
                            &mut oldest_admitted,
                            &mut first_error,
                        )
                        .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(admitted_here, 1, "rank {rank}: one join");
                    assert!(serving.prepared_joins.is_empty(), "rank {rank}");
                    assert_eq!(
                        lives.len() + joining.len(),
                        1,
                        "rank {rank}: the prepared lane"
                    );
                    let lane = lives
                        .first()
                        .or_else(|| joining.first())
                        .expect("the prepared lane");
                    assert_eq!(lane.slot, slot, "rank {rank}: its own slot");
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            !joining.is_empty(),
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the boundary plan");
                    (rank, (*plan).clone(), lane.slot)
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for row in results.iter().skip(1) {
        assert_eq!(row.1, results[0].1, "rank {}: the same plan", row.0);
        assert_eq!(
            row.2, results[0].2,
            "rank {}: the same prepared slot",
            row.0
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// One rank prepares the join and its peers admit it synchronously at the
/// boundary. Preparation is rank-local; membership is not. The four plans
/// and lane sets still agree.
#[test]
fn one_ranks_preparation_does_not_change_the_worlds_join() {
    const RANKS: usize = 4;
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.max_batch = 3;
                    serving.kv_pool = Some(ember_core::PagePool::new(256));
                    serving.join_preadmit = true;
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = 2;
                    let prepared_slot = (rank == 0).then(|| pre_admit_join(&mut serving, &body));
                    let (server, _client) = pair();
                    let mut held = std::collections::VecDeque::from([Job {
                        stream: server.stream,
                        request: Some((
                            "POST".to_string(),
                            "/v1/chat/completions".to_string(),
                            body.clone(),
                            String::new(),
                        )),
                        enqueued_at: std::time::Instant::now(),
                        wave: Some(WaveTag {
                            id: 2,
                            lane: 0,
                            lanes: 1,
                        }),
                        wave_checked: true,
                        permit: None,
                    }]);
                    if rank == 0 {
                        held.clear();
                    }
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    ready.wait();
                    ready.wait();
                    let mut lives = Vec::new();
                    let mut joining = Vec::new();
                    let mut deferred = DeferredWave::default();
                    let ctx = WaveAdmissionContext {
                        admission: &admission,
                        rank,
                        wave: 2,
                    };
                    let mut step = 0u64;
                    let mut admitted_here = 0usize;
                    let mut oldest_admitted = None;
                    let mut first_error = None;
                    serving
                        .continuous_boundary(
                            &mut held,
                            &mut lives,
                            &mut joining,
                            &mut deferred,
                            &ctx,
                            &mut step,
                            &mut admitted_here,
                            &mut oldest_admitted,
                            &mut first_error,
                        )
                        .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(admitted_here, 1, "rank {rank}: one join");
                    assert!(serving.prepared_joins.is_empty(), "rank {rank}");
                    assert_eq!(lives.len() + joining.len(), 1, "rank {rank}: one lane");
                    let lane = lives
                        .first()
                        .or_else(|| joining.first())
                        .expect("the admitted lane");
                    if let Some(slot) = prepared_slot {
                        assert_eq!(lane.slot, slot, "rank 0 commits its proposal");
                    }
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            !joining.is_empty(),
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the boundary plan");
                    (rank, (*plan).clone(), lane.slot)
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for row in results.iter().skip(1) {
        assert_eq!(row.1, results[0].1, "rank {}: the same plan", row.0);
        assert_eq!(row.2, results[0].2, "rank {}: the same slot", row.0);
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// The 168k-token body the join-handoff receipt prices.
pub(crate) fn large_join_prompt(tokens: usize) -> (Vec<u8>, Vec<u32>) {
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{
            "role": "user",
            "content": "hello ".repeat(tokens / 6 + 1)
        }],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");
    let probe = join_restore_serving(16);
    let request: serde_json::Value = serde_json::from_slice(&body).expect("request json");
    let input = chat_input(
        &probe,
        probe.tokenizer.as_ref(),
        &request,
        "/v1/chat/completions",
    )
    .expect("the large join prompt admits");
    (body, input.ids)
}

/// Per-join boundary cost with pre-admission off (the synchronous path) and
/// on (the off-boundary proposal committed by the board).
///
/// ```text
/// cargo test --release -p ember-cli --bin ember -- \
///   --ignored --nocapture pre_admit_join_boundary_costs
/// ```
///
/// The same binary and request body are measured both ways; `off` is the
/// pre-change boundary path, `on` is the proposal commit. The pre-admit
/// column is the work moved off the boundary.
#[test]
#[ignore = "measurement probe: prints per-join boundary cost, not a test gate"]
fn pre_admit_join_boundary_costs() {
    use std::time::Instant;

    const PAGE: usize = 16;
    const TOKENS: usize = 168_000;
    const RUNS: usize = 3;
    let (body, ids) = large_join_prompt(TOKENS);
    assert!(
        ids.len() >= 160_000,
        "the probe prompt is 168k tokens: {}",
        ids.len()
    );
    let mut before = Vec::with_capacity(RUNS);
    let mut after = Vec::with_capacity(RUNS);
    let mut preadmit = Vec::with_capacity(RUNS);

    for _ in 0..RUNS {
        // Before: the boundary parses, renders, matches, chains, validates,
        // leases and stages the lane.
        let mut serving = join_restore_serving(PAGE);
        serving.max_batch = 3;
        serving.max_tokens = 200_000;
        serving.kv_pool = Some(ember_core::PagePool::new(1 << 16));
        serving.join_preadmit = false;
        let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
        admission
            .announce_initial(1, 1, &[false])
            .expect("the initial wave");
        admission.enter_wave(0, 1).expect("rank enters");
        admission.set_live(0, 1);
        assert!(admission.announce_join(2, 1, &[false]));
        let started = Instant::now();
        let lane = join_boundary(&mut serving, &admission, 0, &body);
        before.push(started.elapsed());
        assert_eq!(lane.ids.len(), ids.len());

        // After: the boundary commits a lane whose admission work and
        // first rung were prepared before it.
        let mut serving = join_restore_serving(PAGE);
        serving.max_batch = 3;
        serving.max_tokens = 200_000;
        serving.kv_pool = Some(ember_core::PagePool::new(1 << 16));
        serving.join_preadmit = true;
        let prep_started = Instant::now();
        let slot = pre_admit_join(&mut serving, &body);
        preadmit.push(prep_started.elapsed());
        let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
        admission
            .announce_initial(1, 1, &[false])
            .expect("the initial wave");
        admission.enter_wave(0, 1).expect("rank enters");
        admission.set_live(0, 1);
        assert!(admission.announce_join(2, 1, &[false]));
        let mut held = std::collections::VecDeque::new();
        let mut lives = Vec::new();
        let mut joining = Vec::new();
        let mut deferred = DeferredWave::default();
        let ctx = WaveAdmissionContext {
            admission: &admission,
            rank: 0,
            wave: 2,
        };
        let mut step = 0u64;
        let mut admitted_here = 0usize;
        let mut oldest_admitted = None;
        let mut first_error = None;
        let started = Instant::now();
        serving
            .continuous_boundary(
                &mut held,
                &mut lives,
                &mut joining,
                &mut deferred,
                &ctx,
                &mut step,
                &mut admitted_here,
                &mut oldest_admitted,
                &mut first_error,
            )
            .expect("the prepared commit");
        after.push(started.elapsed());
        assert_eq!(admitted_here, 1);
        let lane = lives
            .first()
            .or_else(|| joining.first())
            .expect("the prepared lane");
        assert_eq!(lane.slot, slot);
        assert!(first_error.is_none());
    }
    let median = |values: &mut Vec<Duration>| {
        values.sort();
        values[values.len() / 2]
    };
    println!(
        "[ preadmit-cost ] tokens {} ({} chars): boundary before {:?}, after {:?} \
             ({} runs each); pre-admit off-boundary {:?}",
        ids.len(),
        body.len(),
        median(&mut before),
        median(&mut after),
        RUNS,
        median(&mut preadmit)
    );
    assert!(
        after
            .iter()
            .all(|value| *value < *before.iter().max().expect("runs")),
        "the prepared commit must be cheaper than the slowest synchronous boundary"
    );
}

/// Four ranks admit the same join against a session cache that holds its
/// prefix: every rank reports `prefix_len` = the cached span, and the plan
/// orders the rung that starts at that span, so only the suffix is
/// prefilled. The plan and the executed turn are identical on all ranks.
///
/// This is the acceptance case of slice 2: the hit fast lane is
/// reachable from a real continuous join, not only from the pure planner.
#[test]
fn four_ranks_admit_a_join_with_its_cached_prefix_and_plan_the_suffix() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len(), "a hit needs a suffix");
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let restored = std::sync::Arc::new(AtomicUsize::new(0));
    let results: Vec<(usize, i64, crate::launch_plan::StepPlan, Vec<i64>, Vec<i64>)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..RANKS)
                .map(|rank| {
                    let admission = std::sync::Arc::clone(&admission);
                    let plan_world = std::sync::Arc::clone(&plan_world);
                    let ready = std::sync::Arc::clone(&ready);
                    let restored = std::sync::Arc::clone(&restored);
                    let body = body.clone();
                    let ids = ids.clone();
                    scope.spawn(move || {
                        let mut serving = join_restore_serving(PAGE);
                        serving.world = true;
                        serving.rank = rank;
                        serving.test_world = Some(plan_world);
                        serving.generation = GENERATION;
                        assert_eq!(
                            store_join_prefix(&mut serving, &ids),
                            span,
                            "rank {rank} stores the same span"
                        );
                        admission.enter_wave(rank, 1).expect("rank enters");
                        admission.set_live(rank, 1);
                        // Every rank is running and live; the front
                        // announces the join between the two barriers, so
                        // no boundary can run before the cohort exists.
                        ready.wait();
                        ready.wait();
                        let mut lane = join_boundary(&mut serving, &admission, rank, &body);
                        assert_eq!(
                            lane.resume.prefix_len, span,
                            "rank {rank} reports the cached prefix at admission"
                        );
                        assert_eq!(
                            serving.metrics.session_admission_hits, 1,
                            "rank {rank}'s admission is the session hit"
                        );
                        assert_eq!(
                            serving
                                .metrics
                                .session_admission_hits
                                .saturating_sub(serving.metrics.session_world_misses),
                            1,
                            "rank {rank}: the restored lane is one true hit"
                        );
                        restored.fetch_add(lane.resume.prefix_len, Ordering::SeqCst);
                        // The rung the real staging produces for this
                        // prefix: the suffix begins at the restored span.
                        lane.prefill = Some(Box::new(pending_prefill_ladder(span, span + 512)));
                        let mut joining = vec![lane];
                        // One decoding lane makes this a steady-state
                        // boundary (not the drained fast path), so the
                        // completed hit joins the live set here.
                        let mut decoding = test_live(pair().0);
                        decoding.slot = 1;
                        decoding.streaming = false;
                        let mut lives = vec![decoding];
                        let mut first_error = None;
                        let plan = serving
                            .submit_step_plan(
                                &lives,
                                &joining,
                                1,
                                false,
                                &std::collections::BTreeSet::new(),
                            )
                            .expect("the join-restore plan");
                        let work = plan.work.as_ref().expect("a prefill decision");
                        assert_eq!(
                            plan.prefix(0),
                            Some(span),
                            "rank {rank}: the plan names the cached span"
                        );
                        assert_eq!(
                            (work.prefill[0].start, work.prefill[0].end),
                            (span, span + 512),
                            "rank {rank}: the turn starts at the restored span"
                        );
                        assert!(work.restage.is_empty());
                        // This fixture's prompt is far below the 32 k
                        // resident threshold, so the class is `Cold` by the
                        // planner's table (the class order itself is
                        // `launch_plan`'s test over a 164 k prefix). What
                        // this asserts is the hit lane's reachability: the
                        // ladder starts at the restored span, not at zero.
                        assert_eq!(
                            work.classes.get(&0).copied(),
                            Some(crate::launch_plan::LaneClass::Cold),
                            "rank {rank}: a short resident prefix is cold"
                        );
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                            .expect("the hit's suffix turn launches");
                        assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                        assert_eq!(serving.prefill_turns, vec![0]);
                        assert!(joining.is_empty(), "rank {rank}: the hit ladder finished");
                        let mut live: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                        live.sort_unstable();
                        (
                            rank,
                            plan.prefix(0).expect("the plan's prefix") as i64,
                            (*plan).clone(),
                            serving.prefill_turns.clone(),
                            live,
                        )
                    })
                })
                .collect();
            ready.wait();
            assert!(
                admission.announce_join(2, 1, &[false; RANKS]),
                "a one-lane join is announced"
            );
            ready.wait();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
    assert_eq!(
        restored.load(Ordering::SeqCst),
        RANKS * span,
        "every rank restored the cached prefix"
    );
    assert_eq!(results.len(), RANKS);
    for (rank, prefix, plan, turns, live) in &results {
        assert_eq!(*prefix, span as i64, "rank {rank}: prefix");
        assert_eq!(*turns, vec![0], "rank {rank}: one suffix turn");
        assert_eq!(
            *live,
            vec![0, 1],
            "rank {rank}: the hit joins the decoding lane"
        );
        assert_eq!(*plan, results[0].2, "rank {rank}: the same plan");
        assert_eq!(*turns, results[0].3, "rank {rank}: the same turns");
        assert_eq!(*live, results[0].4, "rank {rank}: the same live set");
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// The control for the acceptance: with no resident entry the same join is
/// a miss on every rank, reports `prefix_len = 0` and plans the full
/// ladder from token zero. The hit above is the cache's decision, not an
/// artefact of the fixture.
#[test]
fn four_ranks_admit_a_miss_join_from_token_zero() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let plans: Vec<crate::launch_plan::StepPlan> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = GENERATION;
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    // Every rank is running and live; the front announces
                    // the join between the two barriers.
                    ready.wait();
                    ready.wait();
                    let mut lane = join_boundary(&mut serving, &admission, rank, &body);
                    assert_eq!(
                        lane.resume.prefix_len, 0,
                        "rank {rank}: an empty cache admits the miss"
                    );
                    assert_eq!(serving.metrics.session_admission_misses, 1);
                    lane.prefill = Some(Box::new(pending_prefill_ladder(0, 512)));
                    let mut joining = vec![lane];
                    let mut lives = Vec::new();
                    let mut first_error = None;
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the miss plan");
                    let work = plan.work.as_ref().expect("a prefill decision");
                    assert_eq!(plan.prefix(0), Some(0));
                    assert_eq!((work.prefill[0].start, work.prefill[0].end), (0, 512));
                    assert!(work.restage.is_empty());
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                        .expect("the miss ladder's turn launches");
                    assert_eq!(serving.prefill_turns, vec![0]);
                    (*plan).clone()
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(plans.len(), RANKS);
    for rank in 1..RANKS {
        assert_eq!(plans[rank], plans[0], "rank {rank}: the same miss plan");
    }
    assert_eq!(plan_world.abort_reason(), None);
    assert!(
        plans[0]
            .work
            .as_ref()
            .is_some_and(|work| work.restage.is_empty()),
        "nothing needed a re-stage"
    );
}

/// One rank's cache lacks the prefix the others reserved. The plan demotes
/// the lane to token zero and names it for a re-stage, launching nothing on
/// any rank (`plan_admission`'s world miss). Every rank then returns its
/// hit — the pin, the row and the composed window — takes the fresh miss
/// admission, and re-stages the ladder from zero. The next plan prices the
/// miss ladder's first rung, and every rank runs it: the two-boundary
/// handshake.
#[test]
fn a_join_one_rank_cannot_restore_is_demoted_and_restaged_on_every_rank() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len());
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    // The rank whose cache misses the span: the last one.
    const MISSED: usize = RANKS - 1;
    let results: Vec<(usize, PrefillOutcome)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                let ids = ids.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = GENERATION;
                    if rank != MISSED {
                        assert_eq!(store_join_prefix(&mut serving, &ids), span);
                    }
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    // Every rank is running and live; the front announces
                    // the join between the two barriers.
                    ready.wait();
                    ready.wait();
                    let mut lane = join_boundary(&mut serving, &admission, rank, &body);
                    assert_eq!(
                        lane.resume.prefix_len,
                        if rank == MISSED { 0 } else { span },
                        "rank {rank}: its own cache decides the reservation"
                    );
                    let start = lane.resume.prefix_len;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(start, start + 512)));
                    let mut joining = vec![lane];
                    let mut lives = Vec::new();
                    let mut first_error = None;
                    // The stager had not run a rung yet: `launched` is 0.
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the disagreeing plan");
                    assert_eq!(
                        plan.admission
                            .restore(crate::launch_plan::LaneKey::new(GENERATION, 0)),
                        Some(None),
                        "rank {rank}: one cache rank missed, so the world runs the miss"
                    );
                    assert_eq!(
                        plan.prefix(0),
                        Some(0),
                        "rank {rank}: the plan names the re-staged span"
                    );
                    let work = plan.work.as_ref().expect("a work decision");
                    assert!(work.prefill.is_empty(), "rank {rank}: no divergent rung");
                    assert_eq!(work.restage, vec![0], "rank {rank}: the lane re-stages");
                    assert!(work.ready.is_empty(), "rank {rank}: not adopted");
                    // The handshake's second half: demote, re-admit and
                    // re-stage before any rung launches.
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                        .expect("the demotion re-stages");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert!(
                        serving.prefill_turns.is_empty(),
                        "rank {rank}: the demotion boundary launches nothing"
                    );
                    assert_eq!(lives.len(), 1, "rank {rank}: the lane waits for its plan");
                    let lane = lives.pop().expect("the re-staged lane");
                    assert_eq!(
                        lane.resume.prefix_len, 0,
                        "rank {rank}: the hit is demoted to the miss"
                    );
                    assert_eq!(lane.cache_boundary, 0, "rank {rank}: no restored boundary");
                    assert_eq!(lane.resume.prefix_slot, 0, "rank {rank}: no source entry");
                    assert!(
                        serving.cached.iter().all(|entry| !entry.in_use),
                        "rank {rank}: the source pin is returned"
                    );
                    assert_eq!(
                        serving.metrics.session_world_misses, 1,
                        "rank {rank}: the silent cliff is counted once"
                    );
                    assert_eq!(
                        serving
                            .metrics
                            .session_admission_hits
                            .saturating_sub(serving.metrics.session_world_misses),
                        0,
                        "rank {rank}: a demoted hit is not a restored lane; \
                             hits - world_misses is the true-hit count"
                    );
                    // The next boundary: the miss ladder's first rung is
                    // priced from zero and every rank runs it.
                    let mut lane = lane;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(0, 512)));
                    let mut joining = vec![lane];
                    let second = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            2,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the miss plan");
                    let work = second.work.as_ref().expect("a prefill decision");
                    assert_eq!(second.prefix(0), Some(0));
                    assert_eq!(
                        (work.prefill[0].start, work.prefill[0].end),
                        (0, 512),
                        "rank {rank}: the miss ladder starts at token zero"
                    );
                    assert!(work.restage.is_empty(), "rank {rank}: one re-stage only");
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                        .expect("the miss turn launches");
                    assert_eq!(serving.prefill_turns, vec![0]);
                    (
                        rank,
                        PrefillOutcome {
                            prefix: second.prefix(0).expect("the plan prefix"),
                            plan: (*second).clone(),
                        },
                    )
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, outcome) in &results {
        assert_eq!(outcome.prefix, 0, "rank {rank}: the miss");
        assert_eq!(
            outcome.plan, results[0].1.plan,
            "rank {rank}: the same plan"
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// A re-stage deferred by the in-flight dense step is not a boundary's
/// demotion: the counter moves when the demotion actually runs, exactly
/// once for the join. Counting the plan at both boundaries was the
/// earlier check's double count, and a lane retired `Lost` never runs a prefill.
#[test]
fn a_deferred_restage_counts_one_world_miss() {
    use crate::continuous::WorldAdmission;
    use std::sync::atomic::AtomicUsize;

    const PAGE: usize = 16;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len(), "a hit needs a suffix");
    let mut serving = join_restore_serving(PAGE);
    serving.world = true;
    serving.rank = 0;
    serving.generation = 9;
    assert_eq!(store_join_prefix(&mut serving, &ids), span);
    let admission = WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 0, &[])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the front announces the join"
    );
    let mut lane = join_boundary(&mut serving, &admission, 0, &body);
    assert_eq!(lane.resume.prefix_len, span, "the join reserved the hit");
    lane.prefill = Some(Box::new(pending_prefill_ladder(span, span + 512)));
    let mut joining = vec![lane];
    let mut live = test_live(pair().0);
    live.slot = 1;
    let mut lives = vec![live];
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
        .expect("the deferred restage waits one step");
    assert_eq!(
        serving.metrics.session_world_misses, 0,
        "a deferred restage demoted nothing and counts nothing"
    );
    assert_eq!(joining.len(), 1, "the join still waits");
    assert_eq!(joining[0].resume.prefix_len, span, "the hit is intact");
    assert!(serving.admission_join_active);
    assert!(serving.dense_inflight.is_some());

    serving.dense_inflight = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("the next boundary re-stages");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(
        serving.metrics.session_world_misses, 1,
        "one join, one world miss"
    );
    assert_eq!(
        serving
            .metrics
            .session_admission_hits
            .saturating_sub(serving.metrics.session_world_misses),
        0,
        "the demoted join is not a restored lane"
    );
    assert!(
        joining.is_empty(),
        "the re-staged lane waits in the live set"
    );
    assert_eq!(lives.len(), 2, "the decoding lane and the re-staged join");
    let restaged = lives
        .iter()
        .find(|lane| lane.slot == 0)
        .expect("the re-staged join");
    assert_eq!(
        restaged.resume.prefix_len, 0,
        "the hit was demoted to the miss"
    );
}

/// The plan a re-staged join runs, for the cross-rank comparison.
#[derive(Clone)]
pub(crate) struct PrefillOutcome {
    pub(crate) prefix: usize,
    pub(crate) plan: crate::launch_plan::StepPlan,
}

/// A joining lane whose restore one rank read back as refused is retired on
/// every rank at the same plan, before any turn it would have launched: the
/// join is not a second retirement path. The four ranks receive one plan and
/// none of them advances the ladder.
#[test]
fn a_joining_lane_whose_restore_was_refused_is_retired_on_every_rank() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const REFUSING: usize = 2;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let results: Vec<(usize, crate::launch_plan::StepPlan, bool)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = std::sync::Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(world);
                    serving.generation = GENERATION;
                    let mut lane = test_live(pair().0);
                    lane.slot = 0;
                    lane.resume.prefix_len = 4_000;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(4_000, 4_512)));
                    if rank == REFUSING {
                        assert!(lane.sink.hold(LaneFact::RestoreRefused));
                    }
                    let joining = vec![lane];
                    let plan = serving
                        .submit_step_plan(
                            &[],
                            &joining,
                            1,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the refusal plan");
                    assert_eq!(
                        plan.retire.get(&0),
                        Some(&crate::launch_plan::RetireReason::RestoreRefused),
                        "rank {rank}: the world retires the refused join"
                    );
                    assert!(!plan.launches_lane(0), "rank {rank}: no suffix launch");
                    assert!(
                        plan.work.is_none(),
                        "rank {rank}: no turn is priced for a retired lane"
                    );
                    let mut joining = joining;
                    let mut first_error = None;
                    serving.retire_planned_lanes(&mut joining, &mut first_error, &plan);
                    assert!(joining.is_empty(), "rank {rank}: the retired lane left");
                    assert!(first_error.is_some(), "rank {rank}: the lane is answered");
                    (rank, (*plan).clone(), true)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, plan, retired) in &results {
        assert!(*retired, "rank {rank} retires");
        assert_eq!(*plan, results[0].1, "rank {rank}: the same retirement");
    }
    assert_eq!(world.abort_reason(), None);
}

/// A refused snapshot checkpoint on a join whose ladder has already
/// completed is not a step failure. The plan neither prices the lane nor
/// names it `ready`; the serving path keeps it in `joining` and the next
/// plan adopts it. One rank holds `CheckpointRefused`; the peers never had
/// the fact and must reach the same decision from the plan alone.
///
/// The boundary order is the production one: `apply_planned_refusals`
/// clears the hold on every rank *before* `prefill_joiner_turns`. A
/// serving path that read `ready` as the only readiness signal failed the
/// boundary on the cleared lane on every rank ("finished its prefill on
/// this rank but the world has not agreed it is ready"), which aborts the
/// wave and then the world.: a refused snapshot costs that
/// turn's checkpoint, not its answer.
#[test]
fn a_refused_checkpoint_on_a_completed_join_waits_for_the_next_plan() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const SLOT: i64 = 0;
    const DECODING: i64 = 1;
    const REFUSING: usize = 2;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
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
                let world = std::sync::Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(world);
                    serving.generation = GENERATION;
                    let mut lane = test_live(pair().0);
                    lane.slot = SLOT;
                    lane.streaming = false;
                    lane.resume.prefix_len = 4_000;
                    // The ladder finished on every rank; the join waits
                    // for the world to agree it is ready.
                    lane.prefill = None;
                    if rank == REFUSING {
                        assert!(lane.sink.hold(LaneFact::CheckpointRefused));
                    }
                    let mut joining = vec![lane];
                    let mut decoding = test_live(pair().0);
                    decoding.slot = DECODING;
                    decoding.streaming = false;
                    let mut lives = vec![decoding];
                    let pool = std::collections::BTreeSet::new();
                    let mut first_error = None;
                    let first = serving
                        .submit_step_plan(&lives, &joining, 1, true, &pool)
                        .expect("the refusal plan");
                    let work = first.work.as_ref().expect("a prefill decision");
                    assert!(work.ready.is_empty(), "rank {rank}: not world-ready");
                    assert!(work.prefill.is_empty(), "rank {rank}: no turn is priced");
                    assert!(work.restage.is_empty(), "rank {rank}: no demotion");
                    assert!(!first.retires(SLOT), "rank {rank}: the join survives");
                    assert!(
                        first.checkpoints_refused.contains(&SLOT),
                        "rank {rank}: the plan carries the checkpoint refusal"
                    );
                    // The real boundary order: the refusal applies to
                    // every rank before the join turns run.
                    serving.apply_planned_refusals(&first, &mut lives, &mut joining);
                    serving.retire_planned_lanes(&mut lives, &mut first_error, &first);
                    let mut planned = std::mem::take(&mut joining);
                    serving.retire_planned_lanes(&mut planned, &mut first_error, &first);
                    joining = planned;
                    assert!(
                        !joining[0].holds_world_fact(),
                        "rank {rank}: the plan cleared the checkpoint hold"
                    );
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut first_error)
                        .expect("a refused checkpoint does not fail the step");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(joining.len(), 1, "rank {rank}: the join waits");
                    assert_eq!(joining[0].slot, SLOT);
                    assert!(
                        joining[0].prefill.is_none(),
                        "rank {rank}: the completed ladder is not re-staged"
                    );
                    assert_eq!(lives.len(), 1, "rank {rank}: only the decode lane is live");
                    assert!(serving.prefill_turns.is_empty(), "rank {rank}: no launch");
                    // The next plan sees no fact anywhere and adopts it.
                    let second = serving
                        .submit_step_plan(&lives, &joining, 2, false, &pool)
                        .expect("the adopting plan");
                    let work = second.work.as_ref().expect("a prefill decision");
                    assert_eq!(work.ready, vec![SLOT], "rank {rank}: adopted");
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                        .expect("the next plan adopts the join");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert!(joining.is_empty(), "rank {rank}: the join left waiting");
                    let mut live: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                    live.sort_unstable();
                    assert_eq!(live, vec![SLOT, DECODING], "rank {rank}: the live set");
                    (rank, (*first).clone(), (*second).clone())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, first, second) in &results {
        assert_eq!(*first, results[0].1, "rank {rank}: the same boundary plan");
        assert_eq!(*second, results[0].2, "rank {rank}: the same adopting plan");
    }
    assert_eq!(world.abort_reason(), None);
}

/// A turn the plan names but this rank does not hold is a typed step
/// failure, not a local skip: a skip would leave the peers waiting at the
/// launch gate for a shape this rank never ran.
#[test]
fn a_planned_turn_the_rank_does_not_hold_fails_the_step() {
    let mut serving = replay_serving(false, &[], false);
    let mut joiner = test_live(pair().0);
    joiner.slot = 5;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(6, 0, 64)], Vec::new(), false);
    let error = serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect_err("a turn for an unheld slot is refused");
    assert!(error.to_string().contains("does not stage it"), "{error:#}");
}

/// A dense successor prefetched before a boundary is still in flight when a
/// join announced inside the boundary's blocking world call arrives. The
/// successor must not be discarded: its drain launched it with
/// `extra_steps = 1` on a graph that consumes `request_pending_token`, so
/// its sampler has already advanced the device page while the host's
/// `Live::pending` is one step behind. The joiner's prefill is deferred for
/// one decode step instead; that step drains and commits the prefetch, and
/// the next boundary stages the prefill over an idle stream.
#[test]
fn a_joiner_prefill_waits_for_an_inflight_step_to_be_committed() {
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
    let mut joiner = test_live(pair().0);
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let slot = joiner.slot;
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(slot, 0, 64)], Vec::new(), false);
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("a deferred joiner prefill is not an error");
    assert_eq!(
        waits.load(Ordering::SeqCst),
        0,
        "the completed prefetched step is left for the decode step to commit"
    );
    assert_eq!(
        destroys.load(Ordering::SeqCst),
        0,
        "its event still owns the commit the decode step owes it"
    );
    assert!(
        serving.dense_inflight.is_some(),
        "the prefetched step is committed by the next decode, never dropped"
    );
    assert!(
        serving.admission_join_active,
        "the decode step must not prefetch a successor while the join waits"
    );
    assert_eq!(joining.len(), 1, "the joiner waits one decode step");
    assert_eq!(lives.len(), 1, "the decoding lane is untouched");
}

/// Only a prefetch no live lane can read is fenced before a joiner's
/// synchronous prefill copies: every row it wrote belongs to a lane that
/// has already finished, so no later decode can consume it.
#[test]
fn a_joiner_prefill_fences_a_launch_no_live_lane_can_consume() {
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
    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let slot = joiner.slot;
    let mut joining = vec![joiner];
    let mut lives = Vec::new();
    let plan = work_plan(vec![planned_turn(slot, 0, 64)], Vec::new(), true);
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("a drained joiner prefill");
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "a launch with no live row is still waited on before staging over it"
    );
    assert_eq!(destroys.load(Ordering::SeqCst), 1, "its event is released");
    assert!(serving.dense_inflight.is_none());
    assert!(
        lives.is_empty(),
        "a ladder that completed here waits for the next boundary's plan"
    );
    assert_eq!(joining.len(), 1, "the joiner's rungs ran");
    assert!(
        joining[0].prefill.is_none(),
        "the joiner's ladder is exhausted"
    );
    // The next boundary's plan is the first one that can carry a refusal
    // the ladder read back; only after it may the joiner join the decode
    // set.
    let next = work_plan(Vec::new(), vec![slot], true);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &next, &mut first_error)
        .expect("the next boundary adopts the completed joiner");
    assert!(joining.is_empty());
    assert_eq!(lives.len(), 1, "the completed joiner joins after the plan");
}

/// A settled rank-local `pending < 0` changes the cohort. On the prefetched
/// path `decode_step` would otherwise return into the drain before the only
/// fingerprint vote, and the drain's successor prefetch launches under
/// `launch_fingerprint`: one rank prefetches N-1 rows under the old N-lane
/// fingerprint while a peer that still holds the lane prefetches N rows
/// under the same one, and the gate cannot see the difference. The reduced
/// shape must be voted before the drain can launch anything.
#[test]
fn a_settled_lane_votes_the_reduced_cohort_before_the_prefetch() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (first, _first_client) = pair();
    let (second, _second_client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 8,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let mut settled = test_live(first);
    settled.slot = 0;
    settled.pending = -1;
    let mut survivor = test_live(second);
    survivor.slot = 1;
    survivor.pending = 7;
    let mut live = vec![settled, survivor];
    serving.launch_fingerprint = Some(
        serving
            .wave_fingerprint(&live)
            .expect("the single path prices its own cover"),
    );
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

    let done = serving
        .decode_step(&mut live, 0)
        .expect("one settled lane does not fail the step");
    assert_eq!(
        done.len(),
        1,
        "the settled lane is answered request-locally"
    );
    assert_eq!(live.len(), 1, "its sibling keeps decoding");
    assert_eq!(live[0].slot, 1);
    assert_eq!(
        serving.launch_fingerprint,
        Some(
            serving
                .wave_fingerprint(&live)
                .expect("the reduced cohort prices the same table")
        ),
        "the reduced cohort is voted before the drain's successor prefetch"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the in-flight step the drain owed is waited on"
    );
    assert_eq!(
        serving.metrics.decode_lanes.count, 1,
        "the drained prefetched step is one ember_decode_lanes sample"
    );
    assert_eq!(
        serving.metrics.decode_lanes.sum, 1.0,
        "the sample is the drained launch width"
    );
}

/// Open blocker, failing before the fix: `handle_batch_inner`
/// runs every decode step with `self.metrics` moved out, and the restored
/// instance merged only `offline_completions`. G0's `ember_decode_lanes` was
/// therefore observed into a temporary and dropped, so the histogram read 0
/// on the production wave/continuous path while `[ step ]` kept counting.
/// One admitted lane through the real wave loop: the step's sample must
/// survive the restore.
#[test]
fn a_wave_keeps_the_decode_lane_sample_its_step_observed() {
    use std::sync::mpsc;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    }))
    .expect("a chat body");
    let (server, _client) = pair();
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body,
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    assert!(
        serving.metrics.decode_lanes.count > 0,
        "the wave's decode steps observed no ember_decode_lanes sample: the driver's \
             take/restore discarded them"
    );
    assert_eq!(
        serving.metrics.decode_lanes.sum, serving.metrics.decode_lanes.count as f64,
        "one live lane runs one-lane steps, so every sample is the width 1"
    );
}

/// The wave driver's round seam emits exactly one line per decode step, with
/// the round's lane set and its own span. The scripted step stands in for the
/// device launch, so the per-lane rows stay at zero; this pins the wiring, not
/// a measurement.
#[test]
fn a_wave_step_emits_one_world_round_line() {
    use std::sync::mpsc;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    }))
    .expect("a chat body");
    let (server, _client) = pair();
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body,
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    let line = crate::serve::round_trace::take_last_round_line()
        .expect("the wave's last step emitted a round line");
    assert!(line.starts_with("[ round ] rank 0 wave 1 step "), "{line}");
    assert!(line.contains(" lanes 1 arm dense "), "{line}");
    assert!(line.contains(" lane 0 0/0/0"), "{line}");
    assert!(line.contains(" gap_cold="), "{line}");
}

/// A request the dispatch loop serves on the single path
/// (`jobs.len() == 1`, no world) publishes exactly one `[ request ]` line
/// and one set of per-request histograms, buffered or streamed.
///
/// The pre-fix path answered and counted the prompt but wrote neither the
/// line nor `ember_request_*`; a buffered request also never started the
/// lane clock, so `ember_time_to_first_token_seconds_count` stayed 0. The
/// assertions below fail on that body and fail again on a duplicate
/// publish, which is what makes this the regression for the live run.
#[test]
fn a_single_row_dispatch_publishes_one_request_line_and_counters() {
    fn fields(line: &str) -> std::collections::BTreeMap<&str, &str> {
        let rest = line.strip_prefix("[ request ] ").expect("the record tag");
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        assert_eq!(tokens.len() % 2, 0, "key/value pairs: {line}");
        tokens.chunks(2).map(|pair| (pair[0], pair[1])).collect()
    }

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    // The front stamped this row a quarter second before the dispatch ran,
    // so the queue wait is separable from a zero/missing stamp.
    let arrived = std::time::Instant::now() - std::time::Duration::from_millis(250);
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut ttft_seen = 0.0f64;
    for (index, streamed) in [false, true].into_iter().enumerate() {
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
        });
        if streamed {
            body["stream"] = serde_json::json!(true);
        }
        let requests = index as u64 + 1;
        let (server, client) = pair();
        serving
            .handle(
                server.stream,
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                serde_json::to_vec(&body).expect("a chat body"),
                String::new(),
                Some(arrived),
            )
            .expect("the single path serves");
        let reply = read_reply(client);
        assert!(
            streamed || reply.starts_with("HTTP/1.1 200"),
            "a buffered answer: {reply}"
        );
        let line = crate::serve_log::take_last_request_line()
            .expect("a finished single-path request emits one line");
        let field = fields(&line);
        assert_eq!(field["rank"], "0");
        assert!(
            seen_ids.insert(field["id"].to_string()),
            "one id per request"
        );
        assert_eq!(field["out"], "2", "the scripted answer: {line}");
        assert_eq!(field["widths"], "1-1", "one decoded lane: {line}");
        assert!(
            field["queue_us"].parse::<u64>().expect("queue_us") >= 250_000,
            "the front's arrival stamp is the queue clock: {line}"
        );
        assert!(
            field["ttft_us"].parse::<u64>().expect("ttft_us") > 0,
            "the first published token starts the lane clock: {line}"
        );
        // One line per request, and the counters name the same request: a
        // duplicate publish, a missing sample or a second clock shows up
        // here. The TTFT histogram observes the same microsecond value the
        // line prints.
        assert_eq!(serving.metrics.requests, requests);
        assert_eq!(serving.metrics.time_to_first_token_seconds.count, requests);
        assert_eq!(serving.metrics.request_cached_tokens.count, requests);
        assert_eq!(serving.metrics.request_queue_wait_seconds.count, requests);
        assert_eq!(serving.metrics.request_prefill_seconds.count, requests);
        ttft_seen += field["ttft_us"].parse::<u64>().expect("ttft_us") as f64 / 1e6;
        let sum = serving.metrics.time_to_first_token_seconds.sum;
        // The line prints truncated integer microseconds; the histogram
        // observes the same span as f64 seconds, so the sums differ by up
        // to one microsecond per request.
        assert!(
            (sum - ttft_seen).abs() < 1e-5,
            "the TTFT histogram sum {sum} is the two lines' {ttft_seen}"
        );
    }
}

/// The template single path (`--contract` off) publishes the same record
/// for a buffered answer: the TTFT and inter-token observations come from
/// the line's own clock, not from the streaming arm. Before the fix the
/// buffered arm printed `ttft_us > 0` while
/// `ember_time_to_first_token_seconds_count` stayed 0.
#[test]
fn a_template_boot_buffered_answer_publishes_the_request_timing() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    serving.contract = false;
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
            }))
            .expect("a chat body"),
            String::new(),
            None,
        )
        .expect("the template single path serves");
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "a buffered answer: {reply}"
    );
    let line = crate::serve_log::take_last_request_line()
        .expect("a finished template request emits one line");
    let ttft: u64 = line
        .split_whitespace()
        .skip_while(|field| *field != "ttft_us")
        .nth(1)
        .expect("the line names ttft_us")
        .parse()
        .expect("an integer ttft_us");
    assert!(
        ttft > 0,
        "the first published token starts the lane clock: {line}"
    );
    assert_eq!(serving.metrics.requests, 1);
    assert_eq!(serving.metrics.time_to_first_token_seconds.count, 1);
    assert_eq!(serving.metrics.inter_token_seconds.count, 1);
    assert_eq!(serving.metrics.request_queue_wait_seconds.count, 1);
    assert_eq!(serving.metrics.request_prefill_seconds.count, 1);
}

/// The prompt-array form of `max_tokens: 0` answers one request carrying
/// several prompt rows and publishes one line and one histogram set, not
/// one per choice.
#[test]
fn a_zero_budget_prompt_array_publishes_one_request_line() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "prompt": ["hi", "ho"],
                "max_tokens": 0,
            }))
            .expect("a completions body"),
            String::new(),
            None,
        )
        .expect("a zero-budget prompt array");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let line = crate::serve_log::take_last_request_line()
        .expect("a zero-budget prompt array emits one line");
    for field in [
        "out 0",
        "prefill_us 0",
        "ttft_us 0",
        "widths 0-0",
        "finish length",
    ] {
        assert!(line.contains(field), "the line names {field}: {line}");
    }
    assert_eq!(serving.metrics.requests, 1);
    assert_eq!(serving.metrics.request_cached_tokens.count, 1);
    assert_eq!(serving.metrics.request_prefill_seconds.count, 1);
    assert_eq!(serving.metrics.time_to_first_token_seconds.count, 0);
}

/// A `max_tokens: 0` answer is a device-free request that still counts:
/// one line, one histogram set, and a zero prefill/decode span.
#[test]
fn a_zero_budget_answer_publishes_one_request_line() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "prompt": "hi",
                "max_tokens": 0,
            }))
            .expect("a completions body"),
            String::new(),
            None,
        )
        .expect("a zero-budget answer");
    let _ = read_reply(client);
    let line =
        crate::serve_log::take_last_request_line().expect("a zero-budget answer emits one line");
    for field in [
        "out 0",
        "prefill_us 0",
        "ttft_us 0",
        "widths 0-0",
        "finish length",
    ] {
        assert!(line.contains(field), "the line names {field}: {line}");
    }
    assert_eq!(serving.metrics.requests, 1);
    assert_eq!(serving.metrics.request_cached_tokens.count, 1);
    assert_eq!(serving.metrics.request_prefill_seconds.count, 1);
    assert_eq!(serving.metrics.time_to_first_token_seconds.count, 0);
}

///  part 2-3: one `[ request ]` line and one set of per-request
/// histograms per finished request, built from one record, and four ranks of
/// the same wave agree on every count they report.
///
/// The ranks share the front-assigned request stamp, so the line's `id` is
/// the world's identity; only the clocks (and the rank that printed them)
/// differ. The assertions tie the line to the counters: `prompt`, `cached`,
/// `prefill` and `out` equal the counters `record_answer` moved, and the TTFT
/// histogram's sum is the line's `ttft_us`. A rank that dropped a sample, a
/// line that named a different number, or a count that diverged across ranks
/// fails here.
#[test]
fn four_ranks_report_the_same_per_request_line_and_counters() {
    use std::sync::mpsc;
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    }))
    .expect("a chat body");
    // The world front stamps every lane identically for every rank; that is
    // what makes the request id world-consistent.
    let headers = format!(
        "x-ember-request-stamp: {:x}.{:016x}\n",
        1_700_000_000u64, 0x5590_0000_0000_0001u64
    );
    let ready = Arc::new(Barrier::new(RANKS));
    // The front stamped every lane 6.6 s before this wave was admitted: the
    // C8 join-serialization shape is a multi-second queue wait
    // under a tens-of-milliseconds lane TTFT, so one fixture makes the two
    // series separable in one scrape.
    let arrived = std::time::Instant::now() - std::time::Duration::from_millis(6_600);

    let rows: Vec<(usize, String, Metrics)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let tokens = tokens.clone();
            let body = body.clone();
            let headers = headers.clone();
            let ready = Arc::clone(&ready);
            handles.push(scope.spawn(move || {
                let (server, _client) = pair();
                let mut serving = replay_serving(false, &tokens, false);
                serving.rank = rank;
                serving.begin_wave(1);
                // The scripted launch needs the real launch gate, which a CPU
                // replay reaches through the SIM4 hooks. Each rank gets its
                // own one-rank world: this test pins the per-request record,
                // not the world protocol. The gate keys on the world's own
                // rank ids, so every private world is rank 0 while
                // `serving.rank` stays the real one.
                let world =
                    crate::rank_group::RankWorld::new(vec![0]).expect("a one-rank test world");
                let hooks = crate::serve::sim4::Hooks {
                    world,
                    rank: 0,
                    ordinal: 0,
                    launches: Arc::new(std::sync::Mutex::new(Vec::new())),
                    prefill_delay: std::time::Duration::ZERO,
                    decode_delay: Arc::new(|_| std::time::Duration::ZERO),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                };
                let (_tx, work) = mpsc::channel::<Job>();
                let mut queue = crate::admission::Queue::new();
                ready.wait();
                crate::serve::sim4::with_hooks(hooks, || {
                    serving
                        .handle_batch(
                            vec![BatchRow {
                                stream: server.stream,
                                method: "POST".to_string(),
                                path: "/v1/chat/completions".to_string(),
                                body,
                                headers,
                                enqueued_at: arrived,
                            }],
                            &work,
                            &mut queue,
                            None,
                        )
                        .expect("the wave serves")
                });
                let line = crate::serve_log::take_last_request_line()
                    .expect("one finished request emits one line");
                (rank, line, serving.metrics.clone())
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank wave"))
            .collect()
    });

    // Parse the line once per rank, and hold the records' numbers next to
    // the counters they were derived with.
    let mut seen = Vec::new();
    for (rank, line, metrics) in &rows {
        let mut pairs = std::collections::BTreeMap::new();
        let mut fields = line.split_whitespace();
        assert_eq!(
            (fields.next(), fields.next(), fields.next()),
            (Some("["), Some("request"), Some("]")),
            "rank {rank} line lost its prefix: {line}"
        );
        while let (Some(key), Some(value)) = (fields.next(), fields.next()) {
            pairs.insert(key, value);
        }
        let number = |key: &str| -> u64 {
            pairs
                .get(key)
                .unwrap_or_else(|| panic!("rank {rank} line lost {key}: {line}"))
                .parse()
                .unwrap_or_else(|_| panic!("rank {rank} {key} is not a number: {line}"))
        };
        let id = *pairs.get("id").expect("a request id");
        let finish = *pairs.get("finish").expect("a finish reason");
        let widths = *pairs.get("widths").expect("a width span");
        assert_eq!(number("rank"), *rank as u64, "the line names its rank");
        // The line and the counters are the same record: these are the
        // counts `record_answer` moved for this request.
        assert_eq!(number("prompt"), metrics.prompt_tokens, "prompt count");
        assert_eq!(number("cached"), metrics.cached_tokens, "cached count");
        assert_eq!(number("out"), metrics.completion_tokens, "output count");
        assert_eq!(metrics.requests, 1, "one finished request");
        assert_eq!(
            number("prefill"),
            number("prompt") - number("cached"),
            "prefill is the prompt minus the restored prefix"
        );
        // Every per-request histogram took exactly one sample, and the TTFT
        // histogram's sum is the line's own ttft (microseconds, so the
        // seconds sum matches to float precision).
        assert_eq!(metrics.time_to_first_token_seconds.count, 1, "one TTFT");
        assert_eq!(
            metrics.request_queue_wait_seconds.count, 1,
            "one queue-wait sample"
        );
        assert_eq!(
            metrics.request_prefill_seconds.count, 1,
            "one prefill sample"
        );
        assert_eq!(
            metrics.request_cached_tokens.count, 1,
            "one cached-token sample"
        );
        assert_eq!(
            metrics.request_decode_tokens_per_second.count, 1,
            "one decode-rate sample"
        );
        let ttft_seconds = metrics.time_to_first_token_seconds.sum;
        assert!(
            (ttft_seconds * 1_000_000.0 - number("ttft_us") as f64).abs() <= 1.0,
            "rank {rank}: the TTFT histogram sum {ttft_seconds} is not the line's {}us",
            number("ttft_us")
        );
        // The C8 shape: a 6.6 s queue wait under a sub-second
        // lane TTFT, resolved by the 2.5/10 s queue bounds rather than one
        // collapsed 5, 20] bucket. A scrape can therefore separate
        // admission serialization from slow prefill or decode.
        let queue_us = number("queue_us");
        let ttft_us = number("ttft_us");
        assert!(
            queue_us >= 6_600_000,
            "rank {rank}: the front's 6.6 s arrival stamp is not the queue wait: {line}"
        );
        assert!(
            ttft_us < 1_000_000,
            "rank {rank}: lane TTFT {ttft_us}us is not the sub-second lane clock: {line}"
        );
        let queue_seconds = queue_us as f64 / 1_000_000.0;
        assert!(
            (metrics.request_queue_wait_seconds.sum - queue_seconds).abs() <= 1e-9,
            "rank {rank}: queue histogram sum {} is not the line's {queue_seconds} s",
            metrics.request_queue_wait_seconds.sum
        );
        let body = metrics_body(metrics);
        assert!(
            body.contains("ember_request_queue_wait_seconds_bucket{le=\"2.5\"} 0"),
            "rank {rank}: a 6.6 s wait landed below 2.5 s:\n{body}"
        );
        assert!(
            body.contains("ember_request_queue_wait_seconds_bucket{le=\"10\"} 1"),
            "rank {rank}: the 6.6 s wait is not resolved by the 10 s bound:\n{body}"
        );
        assert!(
            number("decode_us") > 0 && number("out") > 1,
            "rank {rank} decoded no interval: {line}"
        );
        assert!(
            metrics.decode_lanes.count > 0,
            "rank {rank} lost the G0 lane samples"
        );
        seen.push((
            id,
            finish,
            widths,
            number("prompt"),
            number("cached"),
            number("out"),
        ));
    }
    assert_eq!(seen.len(), RANKS, "one line per rank");
    let first = seen[0];
    for (rank, row) in seen.iter().enumerate() {
        assert_eq!(
            *row, first,
            "rank {rank} reported {row:?}; the world ran one request, so every rank \
                 must agree on the id, finish, width span and token counts"
        );
    }
}

/// A lane a hold releases into the world's retirement is still an answered
/// lane: one `[ request ]` record, one sample per per-request histogram and
/// one `usage` chunk before its typed terminal frame, on every rank.
///
/// The lane carries a refused restore, so `finish_lane` returns it **held**
/// and the next step plan is the authority that releases it: the plan
/// retires the slot with `WorldRestoreRefused` on every rank, and
/// `retire_planned_lanes` releases the fact and hands the lane to the
/// finalizer. Before the failure exit published its answer, these four
/// clients got a 200 and a terminal frame with no line, no count in
/// `ember_requests_total`/`time_to_first_token`/`request_cached_tokens` and
/// no usage (the agent-loop receipt's missing rows: 14/8/10/16 of 25).
#[test]
fn four_ranks_record_a_held_lane_the_world_retires() {
    use crate::launch_plan::RetireReason;
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    const LANE: i64 = 2;
    const GENERATION: u64 = 9;
    let (tokenizer, _) = replay_tokenizer();
    let ids = text_tokens(&tokenizer, "hi");
    let out = text_tokens(&tokenizer, "AB");
    // The front stamps every rank's lane once; that is what makes the
    // record's id world-consistent.
    let stamp = RequestStamp::from_headers(&format!(
        "x-ember-request-stamp: {:x}.{:016x}\n",
        1_700_000_000u64, 0x6030_0000_0000_0002u64
    ));
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let ready = Arc::new(Barrier::new(RANKS));

    let rows: Vec<(usize, String, Metrics, String)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let ready = Arc::clone(&ready);
            let stamp = stamp.clone();
            let ids = ids.clone();
            let out = out.clone();
            handles.push(scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.ids = ids;
                lane.out = out;
                lane.timing.note(lane.out.len(), std::time::Instant::now());
                lane.include_usage = true;
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                // The wave commits the 200 before the plan, so the refusal
                // is a typed terminal frame inside a committed stream.
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                lane.sink.hold(LaneFact::RestoreRefused);
                assert!(lane.holds_world_fact(), "the lane starts held");
                ready.wait();
                // The plan that carries the fact is the only authority that
                // may answer this lane; until it arrives the finalizer must
                // return it, not answer it.
                let lane = serving
                    .finish_lane(lane, &mut None)
                    .expect("a held lane is not finished");
                assert_eq!(serving.metrics.requests, 0, "a held lane is not counted");
                assert!(
                    crate::serve_log::take_last_request_line().is_none(),
                    "rank {rank}: a held lane published a record before its plan"
                );
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered plan round");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane"
                );
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(lives.is_empty(), "rank {rank}: the lane left the live set");
                assert!(
                    format!(
                        "{:#}",
                        first_error.expect("the retirement is a lane failure")
                    )
                    .contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer"
                );
                let line = crate::serve_log::take_last_request_line()
                    .expect("the answered lane publishes one record");
                (rank, line, serving.metrics.clone(), read_reply(client))
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank wave"))
            .collect()
    });

    let mut seen = Vec::new();
    for (rank, line, metrics, reply) in &rows {
        let mut pairs = std::collections::BTreeMap::new();
        let mut fields = line.split_whitespace();
        assert_eq!(
            (fields.next(), fields.next(), fields.next()),
            (Some("["), Some("request"), Some("]")),
            "rank {rank} line lost its prefix: {line}"
        );
        while let (Some(key), Some(value)) = (fields.next(), fields.next()) {
            pairs.insert(key, value);
        }
        let number = |key: &str| -> u64 {
            pairs
                .get(key)
                .unwrap_or_else(|| panic!("rank {rank} line lost {key}: {line}"))
                .parse()
                .unwrap_or_else(|_| panic!("rank {rank} {key} is not a number: {line}"))
        };
        assert_eq!(number("rank"), *rank as u64, "the line names its rank");
        assert_eq!(*pairs.get("finish").expect("a finish word"), "error");
        assert_eq!(number("prompt"), 2, "the prompt count");
        assert_eq!(number("cached"), 0, "no prefix restored");
        assert_eq!(number("out"), 2, "the published token count");
        assert_eq!(
            *pairs.get("widths").expect("a width span"),
            "0-0",
            "a lane that decoded no dense step reports 0-0"
        );
        // The line and the counters are the same record: one answer, every
        // per-request histogram took exactly one sample.
        assert_eq!(metrics.requests, 1, "rank {rank}: one answer");
        assert_eq!(metrics.prompt_tokens, 2, "rank {rank}: prompt total");
        assert_eq!(metrics.completion_tokens, 2, "rank {rank}: output total");
        assert_eq!(metrics.cached_tokens, 0, "rank {rank}: cached total");
        assert_eq!(
            metrics.time_to_first_token_seconds.count, 1,
            "rank {rank}: one TTFT sample"
        );
        assert_eq!(
            metrics.request_queue_wait_seconds.count, 1,
            "rank {rank}: one queue-wait sample"
        );
        assert_eq!(
            metrics.request_prefill_seconds.count, 1,
            "rank {rank}: one prefill sample"
        );
        assert_eq!(
            metrics.request_cached_tokens.count, 1,
            "rank {rank}: one cached-token sample"
        );
        // The terminal frame is still the last event; the usage chunk is
        // published before it from the same counts.
        let frames = data_frames(reply);
        let usage = frames
            .iter()
            .find(|frame| frame["choices"].as_array().is_some_and(Vec::is_empty))
            .unwrap_or_else(|| panic!("rank {rank}: no usage chunk: {reply}"));
        assert_eq!(
            usage["usage"]["prompt_tokens"], 2,
            "rank {rank}: usage prompt"
        );
        assert_eq!(
            usage["usage"]["completion_tokens"], 2,
            "rank {rank}: usage completion"
        );
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
            "rank {rank}: usage cached"
        );
        let terminal = frames.last().expect("a terminal frame");
        assert_eq!(
            terminal["error"]["type"], "server_error",
            "rank {rank}: the last frame is the typed world refusal: {reply}"
        );
        seen.push((
            *pairs.get("id").expect("a request id"),
            *pairs.get("finish").expect("a finish word"),
            *pairs.get("widths").expect("a width span"),
            number("prompt"),
            number("cached"),
            number("out"),
        ));
    }
    let first = seen[0];
    for (rank, row) in seen.iter().enumerate() {
        assert_eq!(
            *row, first,
            "rank {rank} reported {row:?}; the world answered one lane, so every rank \
                 must agree on the record's deterministic fields"
        );
    }
}

#[test]
fn a_rank_panic_becomes_a_world_abort_not_a_process_unwind() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let result = run_rank_body(1, &world, || panic!("rank thread failure"));
    assert!(result.is_err(), "the panic is returned as an error");
    let reason = world.abort_reason().expect("the world aborted");
    assert!(
        reason.contains("rank 1") && reason.contains("panicked"),
        "{reason}"
    );

    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let result = run_rank_body(1, &world, || Err(anyhow::anyhow!("device lost")));
    assert_eq!(result.unwrap_err().to_string(), "device lost");
    let reason = world.abort_reason().expect("an error still aborts");
    assert!(reason.contains("device lost"), "{reason}");
}

/// A plan round timeout is a wave failure, not a world abort. The board
/// dropped the undecided round and every rank answers the same typed
/// failure; the continuous front must stay alive for the next cohort. A
/// generic wave failure and a lane failure keep their old classes, so this
/// exception cannot hide a real rank divergence.
#[test]
fn a_plan_timeout_does_not_abort_the_world_but_other_waves_do() {
    let timeout = BatchFailure::Wave(anyhow::Error::new(crate::launch_plan::PlanTimeout {
        key: 32,
    }));
    assert!(!wave_failure_aborts_world(&timeout));
    assert!(matches!(&timeout, BatchFailure::Wave(error)
            if error.downcast_ref::<crate::launch_plan::PlanTimeout>().is_some()));
    assert!(wave_failure_aborts_world(&BatchFailure::Wave(
        anyhow::anyhow!("the ranks staged different shapes")
    )));
    assert!(!wave_failure_aborts_world(&BatchFailure::Lane(
        anyhow::anyhow!("one lane failed")
    )));
}
