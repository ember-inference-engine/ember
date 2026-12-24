use super::*;
use std::sync::Arc;

#[test]
fn lazy_compute_stream_fence_skips_cold_demotion_and_fences_only_unsettled_hit_or_eviction() {
    // 10 VRAM + 10 HostVmm:
    // 1. Cold idle demotion (`step_vmm_tier_maintenance_with`) MUST skip
    //    `fence_compute_stream` (`stream_waits.is_empty()`).
    // 2. A subsequent `!require_full_vram` hit on the demoted entry (slot 10)
    //    whose promotion is blocked MUST lazily fence `compute_stream` behind
    //    its exact demotion event (`ev1`).
    // 3. Re-touching/evicting slot 10 after `compute_stream` already waited on
    //    `ev1` emits ZERO redundant second `stream_wait_event` calls.
    // 4. On a fresh unfenced demotion wave (`ev2`, slot 12), evicting a settled
    //    unrelated cold L2 entry (slot 11) emits ZERO `stream_wait_event` calls,
    //    while evicting the unsettled demoted slot 12 DOES emit `(0xBEEF, ev2)`.
    let pool = PagePool::with_tiers(10, 10, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 10), 10, 10, 0xB400, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _live = pool.lease_in_tier(PageTier::Vram, 6).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));

    // Step 1: cold demotion queues async copy WITHOUT fencing compute_stream.
    let dem = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(dem.pages_demoted, 4);
    assert!(!dem.compute_stream_fenced);
    assert!(backend.stream_waits.is_empty());
    assert!(runtime.has_unsettled_demotions());
    assert!(runtime.is_slot_demotion_unsettled(10));
    let ev1 = runtime.retirements().latest_event().expect("ev1");

    // Step 2: `!require_full_vram` hit on unsettled demoted slot 10 with
    // promotion blocked MUST lazily fence compute_stream behind `ev1`!
    serving.phase1_source_hold.active_pages.insert(0);
    let hit = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 0, 0);
    assert_eq!(hit.pages_promoted, 0);
    assert!(
        hit.compute_stream_fenced,
        "hit on unsettled HostVmm entry must lazily fence compute_stream"
    );
    assert_eq!(backend.stream_waits, vec![(0xBEEF, ev1)]);
    serving.phase1_source_hold.active_pages.clear();

    // Step 3: fill remaining 6 HostVmm pages (`10/10 = 100%` L2) while `ev1` is
    // still in flight; evicting slot 10 skips redundant re-fencing because
    // `0xBEEF` already waited on `ev1` in Step 2!
    let l2_fill = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let l2_p: Vec<i32> = l2_fill.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        (100..196).collect(),
        l2_p,
        l2_fill,
        None,
        false,
        false,
    ));
    let ev = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert!(ev.evicted_host_vmm_entries >= 1);
    assert!(
        !ev.compute_stream_fenced,
        "evicting slot 10 after 0xBEEF already waited on ev1 must skip redundant stream_wait_event"
    );
    assert_eq!(backend.stream_waits.len(), 1);

    // Retire `ev1`, then queue a fresh unfenced cold demotion of slot 12 (`ev2`).
    backend.completed_events.insert(ev1);
    assert_eq!(runtime.poll_retirements(&mut backend).unwrap(), 1);
    // Reset recycled event handle in the mock so the re-recorded `ev2` stays in flight.
    backend.completed_events.remove(&ev1);
    let cold2_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold2_p: Vec<i32> = cold2_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        12,
        3,
        3,
        (200..264).collect(),
        cold2_p,
        cold2_l,
        None,
        false,
        false,
    ));
    let dem2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(dem2.pages_demoted, 4);
    assert!(!dem2.compute_stream_fenced);
    assert_eq!(backend.stream_waits.len(), 1);
    let ev2 = runtime.retirements().latest_event().expect("ev2");
    assert!(runtime.is_slot_demotion_unsettled(12));
    assert!(!runtime.is_slot_demotion_unsettled(11));

    // Step 4a: L2 is now 10/10 (slot 11 = 6 settled pages, oldest `last_used=2`;
    // slot 12 = 4 unsettled pages, newer `last_used=3`). Proactive L2 eviction
    // evicts ONLY settled slot 11 -> ZERO `stream_wait_event` calls despite `ev2`
    // being in flight!
    let ev_settled = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(ev_settled.evicted_host_vmm_entries, 1);
    assert!(
        !ev_settled.compute_stream_fenced,
        "evicting settled cold slot 11 while unrelated slot 12 demotes must NOT stall compute_stream"
    );
    assert_eq!(backend.stream_waits.len(), 1);
    assert!(serving.cached.iter().any(|e| e.slot == 12));

    // Step 4b: refill 6 newer HostVmm pages (slot 13, `last_used=4`) so L2 hits
    // 10/10 again and proactive L2 eviction picks unsettled slot 12 (`last_used=3`) ->
    // MUST emit `(0xBEEF, ev2)`!
    let l2_new = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let l2_new_p: Vec<i32> = l2_new.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        13,
        4,
        4,
        (300..396).collect(),
        l2_new_p,
        l2_new,
        None,
        false,
        false,
    ));
    let ev_unsettled = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert!(ev_unsettled.evicted_host_vmm_entries >= 1);
    assert!(
        ev_unsettled.compute_stream_fenced,
        "evicting unsettled demoted slot 12 while ev2 is in flight MUST fence compute_stream"
    );
    assert_eq!(backend.stream_waits, vec![(0xBEEF, ev1), (0xBEEF, ev2)]);
}

#[test]
fn centralized_lazy_eviction_fence_covers_capacity_ring_and_lease_release_paths() {
    use std::cell::RefCell;
    use std::rc::Rc;

    // Verify the centralized targeted lazy compute-stream fence in
    // `clear_released_entries`, `clear_released_entries_sequential`, and
    // `release_leased_pages`:
    // 1. Releasing pure-VRAM entries/leases OR settled/unrelated HostVmm
    //    entries (slots 21/22/23) while slot 10's demotion is in flight MUST
    //    NOT emit any `stream_wait_event`.
    // 2. Releasing an UNSETTLED demoted entry via `clear_released_entries_caused`,
    //    `clear_released_entries_sequential_caused` (including after overflow
    //    rekey!), or a standalone `HostVmm` lease via `release_leased_pages`
    //    while an unfenced demotion is in flight MUST emit `(0xBEEF, exact_event)`.
    // 3. Once `0xBEEF` has already waited on an event, re-releasing another
    //    slot from that same event emits 0 redundant waits.
    // 4. If `stream_wait_event` returns an error on an unfenced HostVmm release,
    //    the fence MUST fall back to synchronous `drain_all` (`event_sync`).
    // 5. With no unsettled demotions remaining, subsequent releases emit 0 waits.
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0xB600, Some(&pool), cfg)
            .expect("runtime");
    let backend = Rc::new(RefCell::new(MockLiveVmmBackend::new()));

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _live = pool.lease_in_tier(PageTier::Vram, 9).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));

    // Queue an unfenced cold demotion of slot 10 on `copy_stream`.
    let dem = {
        let mut guard = backend.borrow_mut();
        serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut *guard)
    };
    assert_eq!(dem.pages_demoted, 4);
    assert!(!dem.compute_stream_fenced);
    assert!(runtime.is_slot_demotion_unsettled(10));
    assert!(backend.borrow().stream_waits.is_empty());
    let copy_event_1 = runtime
        .retirements()
        .latest_event()
        .expect("in-flight event 1");

    // Queue a SECOND newer unfenced demotion wave (`copy_event_2` for slot 15)
    // so we also verify targeted fencing waits on `copy_event_1` (NOT newer `copy_event_2`)!
    let copy_event_2 = {
        let mut guard = backend.borrow_mut();
        let d2 = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        match runtime
            .commit_wave_event(vec![d2], Vec::new(), None, vec![15], &mut *guard)
            .unwrap()
        {
            crate::session::vmm_controller::VmmWaveCommitOutcome::Recorded(ev) => ev,
            other => panic!("expected Recorded event 2, got {other:?}"),
        }
    };

    // Mount `runtime` + live mock `VmmCopyBackend` on `serving.s` so centralized
    // release hooks execute the exact `fence_compute_stream_for_vmm_demoted_slots` path.
    serving.s.test_vmm_runtime = Some(runtime);
    serving.s.test_vmm_backend = Some(backend.clone());

    // 1a. Releasing pure-VRAM entries/leases while copies are in flight: 0 stream waits.
    let vram_l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
    let vram_p = vec![vram_l.pages()[0] as i32];
    let vram_entry = make_cached_entry(
        20,
        2,
        2,
        (100..116).collect(),
        vram_p,
        vram_l,
        None,
        false,
        false,
    );
    serving.clear_released_entries_caused(vec![vram_entry], "capacity");
    let vram_share = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
    serving.release_leased_pages(vram_share);

    // 1b. Releasing UNRELATED settled HostVmm entries (slots 21/22/23) while
    //     slots 10 and 15 are demoting: MUST emit ZERO stream waits!
    let h1 = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let h1_p = vec![h1.pages()[0] as i32];
    serving.clear_released_entries_caused(
        vec![make_cached_entry(
            21,
            3,
            3,
            (200..216).collect(),
            h1_p,
            h1,
            None,
            false,
            false,
        )],
        "capacity",
    );
    let h2 = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let h2_p = vec![h2.pages()[0] as i32];
    let h3 = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let h3_p = vec![h3.pages()[0] as i32];
    serving.clear_released_entries_sequential_caused(
        vec![
            make_cached_entry(22, 4, 4, (300..316).collect(), h2_p, h2, None, false, false),
            make_cached_entry(23, 5, 5, (400..416).collect(), h3_p, h3, None, false, false),
        ],
        "ring",
    );
    assert!(
        backend.borrow().stream_waits.is_empty(),
        "pure-VRAM and settled unrelated HostVmm releases must emit zero stream_wait_event calls"
    );

    // 2a. Overflow rekey moves unsettled demotion tracking `10 -> 10_768`, then
    //     single-entry eviction of `10_768` waits ONLY on `copy_event_1` (NOT newer `copy_event_2`!).
    serving.rekey_vmm_unsettled_slot(10, 10_768);
    let mut demoted_entry = serving.cached.pop_front().expect("demoted slot 10");
    demoted_entry.slot = 10_768;
    serving.clear_released_entries_caused(vec![demoted_entry], "capacity");
    assert_eq!(backend.borrow().stream_waits, vec![(0xBEEF, copy_event_1)]);

    // 2b. Multi-entry sequential eviction containing unsettled slot 15 advances
    //     `0xBEEF` to `copy_event_2`.
    let h4 = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let h4_p = vec![h4.pages()[0] as i32];
    let h5 = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let h5_p = vec![h5.pages()[0] as i32];
    serving.clear_released_entries_sequential_caused(
        vec![
            make_cached_entry(24, 6, 6, (500..516).collect(), h4_p, h4, None, false, false),
            make_cached_entry(15, 7, 7, (600..616).collect(), h5_p, h5, None, false, false),
        ],
        "ring",
    );
    assert_eq!(
        backend.borrow().stream_waits,
        vec![(0xBEEF, copy_event_1), (0xBEEF, copy_event_2)]
    );

    // 2c. Queue a third unfenced demotion wave (`copy_event_3`, slot 16):
    //     standalone `release_leased_pages` with a HostVmm lease -> emits `(0xBEEF, copy_event_3)`.
    let copy_event_3 = {
        let mut guard = backend.borrow_mut();
        let d3 = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        match serving
            .s
            .test_vmm_runtime
            .as_mut()
            .unwrap()
            .commit_wave_event(vec![d3], Vec::new(), None, vec![16], &mut *guard)
            .unwrap()
        {
            crate::session::vmm_controller::VmmWaveCommitOutcome::Recorded(ev) => ev,
            other => panic!("expected Recorded event 3, got {other:?}"),
        }
    };
    let host_share = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    serving.release_leased_pages(host_share);
    assert_eq!(
        backend.borrow().stream_waits,
        vec![
            (0xBEEF, copy_event_1),
            (0xBEEF, copy_event_2),
            (0xBEEF, copy_event_3),
        ]
    );
    assert!(backend.borrow().sync_events.is_empty());

    // 3. Queue a fourth unfenced demotion wave (`copy_event_4`, slot 17) and
    //    inject `fail_stream_wait`: centralized HostVmm release MUST fall back
    //    to synchronous `drain_all`, retiring all in-flight demotion events!
    let copy_event_4 = {
        let mut guard = backend.borrow_mut();
        let d4 = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        match serving
            .s
            .test_vmm_runtime
            .as_mut()
            .unwrap()
            .commit_wave_event(vec![d4], Vec::new(), None, vec![17], &mut *guard)
            .unwrap()
        {
            crate::session::vmm_controller::VmmWaveCommitOutcome::Recorded(ev) => ev,
            other => panic!("expected Recorded event 4, got {other:?}"),
        }
    };
    backend.borrow_mut().fail_stream_wait = true;
    let host_fallback = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    serving.release_leased_pages(host_fallback);
    assert_eq!(
        backend.borrow().sync_events,
        vec![copy_event_1, copy_event_2, copy_event_3, copy_event_4],
        "failed stream_wait_event on centralized HostVmm release must fail closed via drain_all"
    );
    assert!(
        !serving
            .s
            .test_vmm_runtime
            .as_ref()
            .unwrap()
            .has_unsettled_demotions(),
        "fallback drain_all must retire every in-flight demotion event"
    );

    // 4. With no unsettled demotion remaining, subsequent HostVmm release takes
    //    the zero-cost fast path with 0 new waits or syncs.
    backend.borrow_mut().fail_stream_wait = false;
    let waits_before = backend.borrow().stream_waits.len();
    let syncs_before = backend.borrow().sync_events.len();
    let host_after = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    serving.release_leased_pages(host_after);
    assert_eq!(backend.borrow().stream_waits.len(), waits_before);
    assert_eq!(backend.borrow().sync_events.len(), syncs_before);
}

#[test]
fn require_full_vram_skips_doomed_sync_drain_and_l2_eviction_when_vram_deficit_cannot_fit() {
    // 20 VRAM + 16 HostVmm:
    //   - 10 VRAM held by active live lanes (un-demotable)
    //   - 3 VRAM displaced in-flight on `copy_stream` (uncompleted async demotion -> 3 HostVmm)
    //   - 2 VRAM held by cold idle checkpoint slot 10 (demotable)
    //   - 4 VRAM held by a second active-pinned hold (released later in step 3)
    //   - Remaining free VRAM = 1 page; urgent reserve = ceil(20 * 250 / 10000) = 1 page
    //   - Returning HostVmm hit slot 20 holds 6 HostVmm pages (`want_promote = 6`, `suffix = 1`)
    //   - Cold HostVmm L2 entry slot 30 holds 7 HostVmm pages (`host_vmm_free = 0`)
    // Total `swap_target` = reserve(1) + want_promote(6) - vram_free(1) = 6 (with suffix=1 -> reserve=1,
    // wait: `reserve = max(urgent_floor=1, suffix=1) = 1`, `swap_target = 1 + 6 - 1 = 6`).
    // Actually give hit 6 HostVmm pages + suffix 2 -> reserve = 2, `swap_target = 2 + 6 - 1 = 7`:
    //   `in_flight_vram (3) + demotable_vram (2) = 5 < 7` -> GUARANTEED `VramTierBusy`!
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 16);
    serving.cache_now_override = Some(600_000);

    let _active_vram = pool.lease_in_tier(PageTier::Vram, 10).unwrap();
    let hold_extra_vram = pool.lease_in_tier(PageTier::Vram, 4).unwrap();

    // Cold idle VRAM entry that will be demoted asynchronously (3 pages in flight).
    let inflight_src_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let inflight_src_p: Vec<i32> = inflight_src_l.pages().iter().map(|&p| p as i32).collect();
    let mut inflight_entry = make_cached_entry(
        11,
        1,
        1,
        (0..48).collect(),
        inflight_src_p,
        inflight_src_l,
        None,
        false,
        false,
    );
    inflight_entry.last_active_ms = 500_000;
    serving.cached.push_back(inflight_entry);

    // Cold idle VRAM entry (2 pages demotable).
    let cold_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_entry = make_cached_entry(
        10,
        2,
        2,
        (100..132).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    );
    cold_entry.last_active_ms = 580_000;
    serving.cached.push_back(cold_entry);

    // Returning HostVmm hit (6 HostVmm pages).
    let hit_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let hit_p: Vec<i32> = hit_l.pages().iter().map(|&p| p as i32).collect();
    let mut hit_entry = make_cached_entry(
        20,
        3,
        100,
        (200..296).collect(),
        hit_p,
        hit_l,
        None,
        false,
        false,
    );
    hit_entry.last_active_ms = 590_000;
    serving.cached.push_back(hit_entry);

    // Cold HostVmm L2 entry (7 HostVmm pages -> leaves 3 HostVmm free for async demote below).
    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 7).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_entry = make_cached_entry(
        30,
        4,
        1,
        (500..612).collect(),
        l2_p,
        l2_l,
        None,
        false,
        false,
    );
    l2_entry.last_active_ms = 500;
    serving.cached.push_back(l2_entry);

    // Trigger one async background cold demotion of 3 VRAM pages (19/20 = 95% >= 90%, target 82% = 16 -> 3 pages).
    // Do NOT complete the recorded GPU event yet!
    let maint = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(maint.pages_demoted, 3);
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 3);
    assert_eq!(pool.tier_stats().vram_free, 1);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);
    assert!(backend.sync_events.is_empty());

    // 1. Doomed `require_full_vram` hit-promotion probe: needs `swap_target = reserve(2) + 6 - 1 = 7`,
    //    but `in_flight_vram (3) + demotable_vram (2) = 5 < 7`.
    //    Must perform ZERO sync `drain_all`, ZERO L2 evictions, ZERO swap-demotes!
    let hit_idx = serving
        .cached
        .iter()
        .position(|e| e.slot == 20)
        .expect("hit slot 20");
    let prom = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        hit_idx,
        2,
        true,
    );
    assert_eq!(prom.pages_promoted, 0);
    assert_eq!(prom.pages_demoted, 0);
    assert_eq!(prom.evicted_host_vmm_entries, 0);
    assert!(
        !prom.compute_stream_fenced && backend.stream_waits.is_empty(),
        "doomed require_full_vram hit probe must NOT fence compute_stream behind unrelated demotions"
    );
    assert!(
        backend.sync_events.is_empty(),
        "doomed require_full_vram hit promotion must NOT block on synchronous drain_all"
    );
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 3);

    // 2. Doomed `require_full_vram` live VRAM reclaim (`want_vram_free = 8`, deficit = 7 > 3 + 2):
    //    must ALSO skip sync `drain_all`, L2 eviction, and swap-demote!
    let rec = serving.reclaim_vram_to_host_vmm_excluding_with(
        &mut runtime,
        &pool,
        &mut backend,
        8,
        None,
        true,
    );
    assert_eq!(rec.pages_demoted, 0);
    assert_eq!(rec.evicted_host_vmm_entries, 0);
    assert!(
        backend.sync_events.is_empty(),
        "doomed require_full_vram reclaim must NOT block on synchronous drain_all"
    );
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 3);

    // 3. Once 4 active VRAM pages free (`vram_free = 5`), `reserve = urgent_floor(1) + suffix(2) = 3`
    //    so `swap_target = 3 + 6 - 5 = 4 <= in_flight_vram(3) + demotable_vram(2) = 5`,
    //    with `extra_needed = 4 - 3 = 1`.
    //    3a. Wave 1: `promote_cached_chain_on_hit_gated_with(..., true)` evicts 1 cold L2 entry
    //        and queues ONLY the 1 extra cold VRAM page asynchronously on `copy_stream` with
    //        ZERO blocking `drain_all` (`sync_events`) and ZERO `stream_waits`!
    drop(hold_extra_vram);
    let swap_wave = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        hit_idx,
        2,
        true,
    );
    assert_eq!(swap_wave.pages_promoted, 0);
    assert_eq!(swap_wave.pages_demoted, 1);
    assert_eq!(swap_wave.evicted_host_vmm_entries, 1);
    assert!(
        backend.sync_events.is_empty(),
        "wave-overlapped require_full_vram swap-demote must NOT block on synchronous drain_all"
    );
    assert!(
        !swap_wave.compute_stream_fenced && backend.stream_waits.is_empty(),
        "wave-overlapped require_full_vram swap-demote must NOT fence compute_stream"
    );
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 4);

    //    3b. Wave 2: once the two async D2H demotions complete during the running GPU wave,
    //        `promote_cached_chain_on_hit_gated_with(..., true)` retires all 4 displaced VRAM
    //        pages via non-blocking `poll_retirements` (`vram_free = 9 >= 3 + 6`) and launches
    //        all 6 hit pages asynchronously on `copy_stream` with ZERO `sync_events` and ZERO
    //        `stream_waits`!
    backend.complete_all_recorded();
    let hit_idx_after_evict = swap_wave.updated_target_idx.unwrap_or(hit_idx);
    let prom_wave = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        hit_idx_after_evict,
        2,
        true,
    );
    assert_eq!(prom_wave.pages_promoted, 6);
    assert_eq!(prom_wave.pages_demoted, 0);
    assert_eq!(prom_wave.evicted_host_vmm_entries, 0);
    assert!(
        backend.sync_events.is_empty(),
        "wave-overlapped require_full_vram hit promotion must NOT block on synchronous drain_all"
    );
    assert!(
        !prom_wave.compute_stream_fenced && backend.stream_waits.is_empty(),
        "wave-overlapped require_full_vram hit promotion must NOT fence compute_stream"
    );
    assert_eq!(runtime.in_flight_displaced_vram_pages(), 0);
    assert!(runtime.is_slot_promotion_unsettled(20));
    let final_idx = prom_wave.updated_target_idx.unwrap_or(hit_idx_after_evict);
    assert_eq!(serving.cached[final_idx].slot, 20);
    assert!(
        serving.cached[final_idx].pages.iter().all(|&p| p < 20),
        "promoted hit slot 20 must reside 100% in GDDR7 VRAM"
    );

    //    3c. Wave 3: once the H2D promotion completes during the wave, `poll_retirements`
    //        settles slot 20 with zero syncs and zero stream waits across the entire lifecycle.
    backend.complete_all_recorded();
    let retired = runtime.poll_retirements(&mut backend).unwrap();
    assert_eq!(retired, 1);
    assert!(!runtime.is_slot_promotion_unsettled(20));
    assert!(backend.sync_events.is_empty());
    assert!(backend.stream_waits.is_empty());
}

#[test]
fn targeted_hit_demotion_fence_skips_settled_and_doomed_probes_and_fences_unsettled_ancestor() {
    // 16 VRAM + 16 HostVmm:
    // 1. Demote parent slot 10 (with child slot 11) in `ev1` -> BOTH 10 and 11
    //    are marked unsettled on `ev1`.
    // 2. Demote unrelated slot 20 in newer `ev2`.
    // 3. A doomed `require_full_vram` probe on unsettled child slot 11 MUST emit
    //    ZERO `stream_wait_event` calls (admission defers via `VramTierBusy`).
    // 4. A `!require_full_vram` hit on settled HostVmm slot 30 while `ev1`/`ev2`
    //    are in flight MUST emit ZERO `stream_wait_event` calls.
    // 5. A `!require_full_vram` hit on child slot 11 (whose ancestor 10 was
    //    demoted in `ev1`) MUST fence `0xBEEF` behind `ev1` ONLY — NOT newer `ev2`!
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_low_water_bps = 6_000;
    cfg.policy.max_demote_bytes_per_step = 3 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0xB800, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    // 10 active VRAM pages (`vram_free = 0` after adding 6 idle VRAM below).
    let _live = pool.lease_in_tier(PageTier::Vram, 10).unwrap();

    // Parent slot 10 (3 VRAM pages, oldest -> demoted first in `ev1`) +
    // child slot 11 (2 HostVmm pages, inherits parent 10's pages).
    let p10_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let p10_p: Vec<i32> = p10_l.pages().iter().map(|&p| p as i32).collect();
    let mut p10 = make_cached_entry(
        10,
        1,
        1,
        (0..48).collect(),
        p10_p.clone(),
        p10_l,
        None,
        false,
        false,
    );
    p10.last_active_ms = 1_000;
    serving.cached.push_back(p10);

    let c11_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut c11_p = p10_p;
    c11_p.extend(c11_l.pages().iter().map(|&p| p as i32));
    let mut c11 = make_cached_entry(
        11,
        2,
        1,
        (0..80).collect(),
        c11_p,
        c11_l,
        Some(10),
        false,
        false,
    );
    c11.last_active_ms = 1_500;
    serving.cached.push_back(c11);

    // Unrelated cold VRAM slot 20 (3 VRAM pages, demoted in `ev2`).
    let s20_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let s20_p: Vec<i32> = s20_l.pages().iter().map(|&p| p as i32).collect();
    let mut s20 = make_cached_entry(
        20,
        3,
        2,
        (100..148).collect(),
        s20_p,
        s20_l,
        None,
        false,
        false,
    );
    s20.last_active_ms = 2_000;
    serving.cached.push_back(s20);

    // Settled HostVmm slot 30 (2 HostVmm pages, never demoted in an unsettled wave).
    let s30_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let s30_p: Vec<i32> = s30_l.pages().iter().map(|&p| p as i32).collect();
    let mut s30 = make_cached_entry(
        30,
        4,
        3,
        (200..232).collect(),
        s30_p,
        s30_l,
        None,
        false,
        false,
    );
    s30.last_active_ms = 3_000;
    serving.cached.push_back(s30);

    // Wave 1 demotes parent slot 10 (`ev1`) -> marks BOTH 10 and descendant 11 unsettled!
    let dem1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(dem1.pages_demoted, 3);
    assert!(!dem1.compute_stream_fenced);
    let ev1 = runtime.retirements().latest_event().expect("ev1");
    assert!(runtime.is_slot_demotion_unsettled(10));
    assert!(runtime.is_slot_demotion_unsettled(11));

    // Wave 2 demotes unrelated slot 20 (`ev2`).
    let dem2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(dem2.pages_demoted, 3);
    assert!(!dem2.compute_stream_fenced);
    let ev2 = runtime.retirements().latest_event().expect("ev2");
    assert_ne!(ev1, ev2);
    assert!(runtime.is_slot_demotion_unsettled(20));
    assert!(!runtime.is_slot_demotion_unsettled(30));
    assert!(backend.stream_waits.is_empty());

    // Block promotion with Phase-1 hold so probes do not drain or promote.
    serving.phase1_source_hold.active_pages.insert(0);

    // 1. Doomed `require_full_vram` probe on unsettled child slot 11: 0 stream waits!
    let c11_idx = serving.cached.iter().position(|e| e.slot == 11).unwrap();
    let doomed = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        c11_idx,
        0,
        true,
    );
    assert_eq!(doomed.pages_promoted, 0);
    assert!(!doomed.compute_stream_fenced);
    assert!(backend.stream_waits.is_empty());

    // 2. `!require_full_vram` hit on settled HostVmm slot 30: 0 stream waits!
    let s30_idx = serving.cached.iter().position(|e| e.slot == 30).unwrap();
    let settled_hit =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, s30_idx, 0);
    assert_eq!(settled_hit.pages_promoted, 0);
    assert!(!settled_hit.compute_stream_fenced);
    assert!(backend.stream_waits.is_empty());

    // 3. `!require_full_vram` hit on child slot 11 (unsettled ancestor 10 in `ev1`):
    //    MUST fence `0xBEEF` behind `ev1` ONLY — NOT newer unrelated `ev2`!
    let unsettled_hit =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, c11_idx, 0);
    assert_eq!(unsettled_hit.pages_promoted, 0);
    assert!(unsettled_hit.compute_stream_fenced);
    assert_eq!(backend.stream_waits, vec![(0xBEEF, ev1)]);
    serving.phase1_source_hold.active_pages.clear();
}

#[test]
fn wave_overlapped_async_promotion_protects_unsettled_chain_ancestors_from_post_admit_demotion() {
    // Exercise BOTH dense (`slot < 16_384`) and sparse (`slot >= 16_384`) slot graphs:
    // - Root slot (`root_slot`, 3 VRAM pages, VERY cold `last_active_ms = 1`)
    // - Child slot (`child_slot`, parent = `root_slot`, 3 HostVmm pages, `last_active_ms = 2`)
    // - Unrelated cold idle slot (`other_slot`, 3 VRAM pages, `last_active_ms = 100`)
    // - Active VRAM hold: 10 pages -> total 20 VRAM, 16 free-cap HostVmm.
    // 1. `promote_cached_chain_on_hit_gated_with(..., require_full_vram = true)` promotes
    //    `child_slot` asynchronously on `copy_stream` (`0` syncs, `0` stream waits) -> VRAM
    //    jumps to 19/20 (95% >= 90% high-water).
    // 2. Post-admit `step_vmm_tier_maintenance_with` MUST skip BOTH unsettled `child_slot`
    //    AND its much colder VRAM ancestor `root_slot` (`LIVE_FLAG_UNSETTLED_PROMO`),
    //    demoting ONLY unrelated `other_slot`!
    for &(root_slot, child_slot, other_slot) in &[(10i64, 11i64, 20i64), (20_010, 20_011, 20_020)] {
        let pool = PagePool::with_tiers(20, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 9_000;
        cfg.policy.demote_urgent_water_bps = 9_500;
        cfg.policy.demote_low_water_bps = 7_000;
        cfg.policy.max_demote_bytes_per_step = 6 * 65_536;
        let mut runtime =
            VmmTierRuntime::new_mock(test_planes(20, 16), 20, 16, 0xA910, Some(&pool), cfg)
                .expect("runtime");
        let mut backend = MockLiveVmmBackend::new();

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.stream = 0xBEEF;
        serving.kv_pool = Some(pool.clone());
        serving.cache_now_override = Some(600_000);

        let _active_hold = pool.lease_in_tier(PageTier::Vram, 9).unwrap();

        let root_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
        let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
        let mut root_e = make_cached_entry(
            root_slot,
            1,
            1,
            (0..48).collect(),
            root_p.clone(),
            root_l,
            None,
            false,
            false,
        );
        root_e.last_active_ms = 1; // coldest VRAM entry by far
        serving.cached.push_back(root_e);

        let child_l = pool.lease_in_tier(PageTier::HostVmm, 3).unwrap();
        let mut child_p = root_p;
        child_p.extend(child_l.pages().iter().map(|&p| p as i32));
        let mut child_e = make_cached_entry(
            child_slot,
            2,
            2,
            (0..96).collect(),
            child_p,
            child_l,
            Some(root_slot),
            false,
            false,
        );
        child_e.last_active_ms = 2;
        serving.cached.push_back(child_e);

        let other_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
        let other_p: Vec<i32> = other_l.pages().iter().map(|&p| p as i32).collect();
        let mut other_e = make_cached_entry(
            other_slot,
            3,
            3,
            (200..248).collect(),
            other_p,
            other_l,
            None,
            false,
            false,
        );
        other_e.last_active_ms = 100; // warmer than root_slot, but unrelated
        serving.cached.push_back(other_e);

        // 1. Mid-wave hit promotion (`require_full_vram = true`) promotes `child_slot`
        //    asynchronously with 0 syncs and 0 stream waits, touching `last_active_ms`.
        let child_idx = serving
            .cached
            .iter()
            .position(|e| e.slot == child_slot)
            .unwrap();
        let prom = serving.promote_cached_chain_on_hit_gated_with(
            &mut runtime,
            &pool,
            &mut backend,
            child_idx,
            0,
            true,
        );
        assert_eq!(prom.pages_promoted, 3);
        assert!(!prom.compute_stream_fenced);
        assert!(backend.sync_events.is_empty());
        assert!(backend.stream_waits.is_empty());
        assert!(runtime.is_slot_promotion_unsettled(child_slot));
        assert_eq!(serving.cached[child_idx].last_active_ms, 600_000);

        // 2. Post-admit maintenance runs while VRAM is at 19/20 (95% >= 90% high-water):
        //    MUST protect BOTH `child_slot` and its colder VRAM parent `root_slot`,
        //    demoting ONLY `other_slot`!
        let post = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(
            post.pages_demoted, 3,
            "post-admit maintenance must demote only unrelated cold slot {other_slot}"
        );
        let root_entry = serving.cached.iter().find(|e| e.slot == root_slot).unwrap();
        let child_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == child_slot)
            .unwrap();
        let other_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == other_slot)
            .unwrap();
        assert!(
            root_entry.pages.iter().all(|&p| p < 20),
            "unsettled promoted slot's ancestor {root_slot} must stay 100% in VRAM"
        );
        assert!(
            child_entry.pages.iter().all(|&p| p < 20),
            "unsettled promoted slot {child_slot} must stay 100% in VRAM"
        );
        assert!(
            other_entry.pages.iter().all(|&p| p >= 20),
            "unrelated cold slot {other_slot} must absorb post-admit demotion"
        );
    }
}

#[test]
fn early_idle_admission_and_l2_eviction_emit_targeted_promotion_fence() {
    // Verify that when a wave-overlapped async H2D promotion (`ev1` on slot 10,
    // `ev2` on slot 20) is still unsettled:
    // 1. An idle (`!require_full_vram`) hit on an unrelated settled VRAM slot 30
    //    emits ZERO `stream_wait_event` calls.
    // 2. An idle (`!require_full_vram`) hit on already-promoted slot 10
    //    (`target_host_vmm_pages == 0`) emits ONLY `(0xBEEF, ev1)` — NOT newer `ev2`!
    // 3. An idle (`!require_full_vram`) hit on a child slot 21 (still in HostVmm,
    //    parent = unsettled promoted slot 20) when `byte_cap_pages == 0` advances
    //    `0xBEEF` to `(0xBEEF, ev2)` so compute never reads half-copied parent VRAM!
    // 4. Early L2 eviction of an unsettled promoted slot (with a HostVmm ancestor)
    //    fences a fresh compute stream behind that exact promotion event.
    let pool = PagePool::with_tiers(20, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 9_500;
    cfg.policy.demote_urgent_water_bps = 9_800;
    cfg.policy.demote_low_water_bps = 7_000;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(20, 20), 20, 20, 0xA920, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    let s10_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let s10_p: Vec<i32> = s10_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        s10_p,
        s10_l,
        None,
        false,
        false,
    ));

    let s20_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let s20_p: Vec<i32> = s20_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        20,
        2,
        2,
        (100..132).collect(),
        s20_p.clone(),
        s20_l,
        None,
        false,
        false,
    ));

    let s21_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut s21_p = s20_p;
    s21_p.extend(s21_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        21,
        3,
        3,
        (100..164).collect(),
        s21_p,
        s21_l,
        Some(20),
        false,
        false,
    ));

    let s30_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let s30_p: Vec<i32> = s30_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        30,
        4,
        4,
        (300..332).collect(),
        s30_p,
        s30_l,
        None,
        false,
        false,
    ));

    // Wave 1: async promote slot 10 (`ev1`, no fence).
    let p1 = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        0,
        0,
        true,
    );
    assert_eq!(p1.pages_promoted, 2);
    assert!(!p1.compute_stream_fenced);
    let ev1 = runtime.retirements().latest_event().expect("ev1");

    // Wave 2: async promote parent slot 20 (`ev2`, no fence); marks 20 and descendant 21 unsettled!
    let p2 = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        1,
        0,
        true,
    );
    assert_eq!(p2.pages_promoted, 2);
    assert!(!p2.compute_stream_fenced);
    let ev2 = runtime.retirements().latest_event().expect("ev2");
    assert_ne!(ev1, ev2);
    assert!(backend.stream_waits.is_empty());

    // 1. Unrelated settled VRAM slot 30 (`!require_full_vram`) emits 0 stream waits.
    let unrelated =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 3, 0);
    assert!(!unrelated.compute_stream_fenced);
    assert!(backend.stream_waits.is_empty());

    // 2. Idle hit on already-promoted slot 10 (`target_host_vmm_pages == 0`, `!require_full_vram`)
    //    waits ONLY on `ev1` — NOT newer `ev2`!
    let hit10 = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 0, 0);
    assert!(hit10.compute_stream_fenced);
    assert_eq!(backend.stream_waits, vec![(0xBEEF, ev1)]);

    // 3. Idle hit on child slot 21 (still has 2 HostVmm pages, ancestor 20 unsettled on `ev2`)
    //    when promotion cannot run (Phase-1 hold + zero VRAM free): MUST advance `0xBEEF` to `ev2`!
    let _fill_vram = pool
        .lease_in_tier(PageTier::Vram, pool.tier_stats().vram_free)
        .unwrap();
    serving.phase1_source_hold.active_pages.insert(0);
    let hit21 = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 2, 0);
    assert_eq!(hit21.pages_promoted, 0);
    assert!(hit21.compute_stream_fenced);
    assert_eq!(backend.stream_waits, vec![(0xBEEF, ev1), (0xBEEF, ev2)]);
    serving.phase1_source_hold.active_pages.clear();

    // 4. Early L2 eviction of unsettled child slot 21 (which still has HostVmm pages AND an
    //    unsettled promoted ancestor on `ev2`) fences a fresh compute stream behind `ev2`!
    serving.stream = 0xCAFE;
    let _fill_l2 = pool
        .lease_in_tier(PageTier::HostVmm, pool.tier_stats().host_vmm_free)
        .unwrap();
    let mut ev_rep = VmmLiveMaintenanceReport::default();
    let evicted =
        serving.evict_idle_host_vmm_pages_with_fence_slots(2, &[], |serving_ref, evicted_slots| {
            serving_ref.fence_compute_stream_for_vmm_promoted_slots(
                &mut runtime,
                evicted_slots,
                &mut backend,
                &mut ev_rep,
            );
        });
    assert_eq!(evicted, vec![21]);
    assert!(ev_rep.compute_stream_fenced);
    assert_eq!(
        backend.stream_waits,
        vec![(0xBEEF, ev1), (0xBEEF, ev2), (0xCAFE, ev2)]
    );
}

#[test]
fn vmm_migration_preserves_unrelated_prepark_watch_clears_descendant_watch_and_skips_unsettled_candidate(
) {
    // 10 VRAM + 10 HostVmm:
    // 1. Demoting an unrelated VRAM slot (slot 10) MUST preserve an armed
    //    `PreparkWatch` on a quiet settled cold Host-VMM leaf (slot 21).
    // 2. While slot 10 has an unsettled demotion, `slot_has_unsettled_vmm_copy(10)`
    //    is true (and false for quiet slot 21), preventing `read_stream` from
    //    selecting slot 10 before its `copy_stream` event retires.
    // 3. Promoting/migrating ancestor slot 20 (parent of slot 21) rewrites
    //    descendant slot 21 in `subtree_slots`, immediately clearing the armed
    //    `PreparkWatch` on slot 21!
    let pool = PagePool::with_tiers(10, 10, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 10), 10, 10, 0xB400, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _live = pool.lease_in_tier(PageTier::Vram, 6).unwrap();

    // Unrelated VRAM entry (slot 10): will demote on maintenance.
    let v_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let v_pages: Vec<i32> = v_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        v_pages,
        v_lease,
        None,
        false,
        false,
    ));

    // Settled cold Host-VMM parent (slot 20) -> child (slot 21).
    let p_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let p_pages: Vec<i32> = p_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        20,
        2,
        2,
        (100..132).collect(),
        p_pages.clone(),
        p_lease,
        None,
        false,
        false,
    ));
    let c_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut c_pages = p_pages;
    c_pages.extend(c_lease.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        21,
        3,
        3,
        (100..164).collect(),
        c_pages,
        c_lease,
        Some(20),
        false,
        false,
    ));

    // Arm `PreparkWatch` on quiet Host-VMM leaf slot 21.
    serving.host_tier.test_arm_prepark_watch(21, 3, 0);
    assert!(serving.host_tier.test_has_prepark_watch());

    // 1. Unrelated demotion of slot 10 preserves `PreparkWatch` on slot 21.
    let dem = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(dem.pages_demoted, 4);
    assert!(
        serving.host_tier.test_has_prepark_watch(),
        "unrelated VMM demotion of slot 10 must not clear PreparkWatch on quiet Host-VMM slot 21"
    );

    // 2. Unsettled copy check reports true for slot 10 and false for slot 21.
    serving.s.test_vmm_runtime = Some(runtime);
    assert!(serving.slot_has_unsettled_vmm_copy(10));
    assert!(!serving.slot_has_unsettled_vmm_copy(21));
    let mut runtime = serving.s.test_vmm_runtime.take().unwrap();

    // 3. Retire slot 10's displaced VRAM lease so VRAM has headroom, then
    //    promote ancestor slot 20 on hit: descendant slot 21 is in
    //    `subtree_slots`, so its `PreparkWatch` MUST be cleared immediately!
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    let hit20 = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 0);
    assert_eq!(hit20.pages_promoted, 2);
    assert!(
        !serving.host_tier.test_has_prepark_watch(),
        "migrating ancestor slot 20 must clear descendant slot 21's PreparkWatch"
    );
}

fn live_promotion_test_lane_report(
    slot: usize,
    page_ids: Vec<u32>,
) -> crate::dual_mode::live::DualModeLaneReport {
    crate::dual_mode::live::DualModeLaneReport {
        lane_id: 1,
        owner_rank: 0,
        slot,
        narrow_slot: None,
        generation: 1,
        consumed_tokens: 16,
        pending_token: Some(7),
        penalties_active: false,
        sampling: Some(ember_core::stage::Sampling::default()),
        budget: 16,
        eos_count: 1,
        grammar_mask: None,
        is_prefill: false,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: false,
        is_spec_ready: true,
        is_dense_ready: false,
        spec_ceiling: 4,
        width_one: false,
        mask: None,
        block_digests: Arc::from(Vec::<crate::session_cache::BlockDigest>::new()),
        page_ids,
    }
}

fn live_promotion_test_join(
    prefix_pages: Vec<u32>,
) -> crate::dual_mode::live::NarrowJoinAnnouncement {
    crate::dual_mode::live::NarrowJoinAnnouncement {
        lane_id: 9,
        owner_rank: 0,
        owner_local_slot: 10,
        generation: 1,
        prompt_tokens: Arc::new(vec![1, 2, 3, 4]),
        prompt_blocks: Arc::from(Vec::<crate::session_cache::BlockDigest>::new()),
        owner_local_prefix_len: 16,
        owner_local_snapshot_row: Some(10),
        owner_local_prefix_pages: prefix_pages,
        owner_exact_resume: false,
        sampling: ember_core::stage::Sampling::default(),
        budget: 16,
        eos_count: 1,
        penalties_active: false,
        is_mtp: false,
        has_narrow_prefill: false,
        grammar_mask: None,
    }
}

#[test]
fn vmm_report_promotion_overlap_gate_uses_exact_promoted_pages_and_fails_closed_on_unknown_evidence(
) {
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut runtime = VmmTierRuntime::new_mock(
        test_planes(16, 16),
        16,
        16,
        0xF00D,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    // Two cached-prefix aliases share slot 7 in both orders. Exact promoted
    // destination page ids come from the in-flight event, not from whichever
    // alias happens to be visited first in the ring.
    let alias_first_l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
    let alias_first_pid = u32::try_from(alias_first_l.pages()[0]).unwrap();
    let alias_second_l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
    let alias_second_pid = u32::try_from(alias_second_l.pages()[0]).unwrap();
    assert_ne!(alias_first_pid, alias_second_pid);
    serving.cached.push_back(make_cached_entry(
        7,
        1,
        10,
        (1..17).collect(),
        vec![alias_first_pid as i32],
        alias_first_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        7,
        2,
        20,
        (17..33).collect(),
        vec![alias_second_pid as i32],
        alias_second_l,
        None,
        false,
        false,
    ));

    let ev1 = match runtime
        .commit_wave_event(
            Vec::new(),
            vec![7],
            Some(vec![alias_second_pid]),
            Vec::new(),
            &mut backend,
        )
        .unwrap()
    {
        crate::session::vmm_controller::VmmWaveCommitOutcome::Recorded(ev) => ev,
        other => panic!("expected recorded promotion event, got {other:?}"),
    };
    serving.s.test_vmm_runtime = Some(runtime);

    let mut disjoint_report = crate::dual_mode::live::DualModeRankReport::default();
    disjoint_report
        .lanes
        .push(live_promotion_test_lane_report(7, vec![9_999]));
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&disjoint_report));

    let mut overlapping_report = crate::dual_mode::live::DualModeRankReport::default();
    overlapping_report
        .lanes
        .push(live_promotion_test_lane_report(7, vec![alias_second_pid]));
    assert!(serving.vmm_report_requires_promotion_peer_read_fence(&overlapping_report));

    let mut other_alias_report = crate::dual_mode::live::DualModeRankReport::default();
    other_alias_report
        .lanes
        .push(live_promotion_test_lane_report(7, vec![alias_first_pid]));
    assert!(
        !serving.vmm_report_requires_promotion_peer_read_fence(&other_alias_report),
        "only the exact promoted alias destination needs a fence"
    );

    let mut join_overlap_report = crate::dual_mode::live::DualModeRankReport::default();
    join_overlap_report
        .new_joins
        .push(live_promotion_test_join(vec![alias_second_pid]));
    assert!(serving.vmm_report_requires_promotion_peer_read_fence(&join_overlap_report));

    let mut join_disjoint_report = crate::dual_mode::live::DualModeRankReport::default();
    join_disjoint_report
        .new_joins
        .push(live_promotion_test_join(vec![9_999]));
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&join_disjoint_report));

    // No advertised report pages keep the original zero-settle fast path.
    let empty_report = crate::dual_mode::live::DualModeRankReport::default();
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&empty_report));

    // Retire event 1 and commit the opposite alias destination as event 2.
    let mut runtime = serving.s.test_vmm_runtime.take().unwrap();
    backend.completed_events.insert(ev1);
    assert_eq!(runtime.poll_retirements(&mut backend).unwrap(), 0);
    assert!(!runtime.has_unsettled_promotions());
    assert!(matches!(
        runtime
            .commit_wave_event(
                Vec::new(),
                vec![7],
                Some(vec![alias_first_pid]),
                Vec::new(),
                &mut backend,
            )
            .unwrap(),
        crate::session::vmm_controller::VmmWaveCommitOutcome::Recorded(_)
    ));
    serving.s.test_vmm_runtime = Some(runtime);
    assert!(serving.vmm_report_requires_promotion_peer_read_fence(&other_alias_report));
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&overlapping_report));

    // Overlapping waves may share destinations. A later wave must not
    // replace the first one's evidence, even with duplicate page ids.
    let mut runtime = serving.s.test_vmm_runtime.take().unwrap();
    let _ = runtime
        .commit_wave_event(
            Vec::new(),
            vec![9],
            Some(vec![alias_second_pid, alias_first_pid, alias_second_pid]),
            Vec::new(),
            &mut backend,
        )
        .unwrap();
    let mut expected = [alias_first_pid, alias_second_pid];
    expected.sort_unstable();
    let (known, complete) = runtime.unsettled_promoted_page_ids();
    assert!(complete);
    assert_eq!(known.as_ref(), expected.as_slice());
    serving.s.test_vmm_runtime = Some(runtime);
    assert!(serving.vmm_report_requires_promotion_peer_read_fence(&other_alias_report));
    assert!(serving.vmm_report_requires_promotion_peer_read_fence(&overlapping_report));
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&disjoint_report));

    // An additional unsettled promotion with no exact destination page evidence
    // makes the snapshot incomplete: any non-empty report must fail closed.
    let mut runtime = serving.s.test_vmm_runtime.take().unwrap();
    let _ = runtime
        .commit_wave_event(Vec::new(), vec![8], None, Vec::new(), &mut backend)
        .unwrap();
    let (known_pages, complete) = runtime.unsettled_promoted_page_ids();
    assert!(!complete);
    assert_eq!(known_pages.as_ref(), expected.as_slice());
    serving.s.test_vmm_runtime = Some(runtime);
    assert!(
        serving.vmm_report_requires_promotion_peer_read_fence(&disjoint_report),
        "mixed known/unknown promotion evidence must fail closed"
    );
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&empty_report));
}

#[test]
fn vmm_report_failed_event_sync_taint_forces_fence_for_disjoint_nonempty_report() {
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut runtime = VmmTierRuntime::new_mock(
        test_planes(16, 16),
        16,
        16,
        0xF00E,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _ = runtime
        .commit_wave_event(
            Vec::new(),
            vec![7],
            Some(vec![10]),
            Vec::new(),
            &mut backend,
        )
        .unwrap();
    backend.fail_event_sync = true;
    assert!(runtime.drain_unsettled_promotions(&mut backend).is_err());
    assert!(runtime.has_permanently_unsettled_promotions());
    backend.fail_event_sync = false;

    let healthy_event = match runtime
        .commit_wave_event(
            Vec::new(),
            vec![8],
            Some(vec![20]),
            Vec::new(),
            &mut backend,
        )
        .unwrap()
    {
        crate::session::vmm_controller::VmmWaveCommitOutcome::Recorded(ev) => ev,
        other => panic!("expected recorded healthy promotion event, got {other:?}"),
    };
    backend.completed_events.insert(healthy_event);
    assert_eq!(runtime.poll_retirements(&mut backend).unwrap(), 0);
    assert!(runtime.has_permanently_unsettled_promotions());
    let (_known_pages, complete) = runtime.unsettled_promoted_page_ids();
    assert!(!complete);

    serving.s.test_vmm_runtime = Some(runtime);
    let mut disjoint_report = crate::dual_mode::live::DualModeRankReport::default();
    disjoint_report
        .lanes
        .push(live_promotion_test_lane_report(8, vec![9_999]));
    assert!(
        serving.vmm_report_requires_promotion_peer_read_fence(&disjoint_report),
        "permanent event_sync taint must force the original settlement path"
    );
    let empty_report = crate::dual_mode::live::DualModeRankReport::default();
    assert!(!serving.vmm_report_requires_promotion_peer_read_fence(&empty_report));
}
