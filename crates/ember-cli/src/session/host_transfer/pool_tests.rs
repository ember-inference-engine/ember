//! Focused unit tests for [`super::pinned_pool`] covering contention retry
//! without heap fallback, custom-allocator and `Pinned::new`/`new_mapped` cap
//! safety, staging-threshold sizing boundaries, out-of-lock idle slab trimming,
//! transient-vs-fault backoff recovery, and poisoned-mutex fail-closed budgeting.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

const TEST_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

#[test]
fn pinned_slab_pool_wakes_waiters_on_inflight_error_and_panic_without_deadlock() {
    // 1. Allocator returns Err while a waiter is parked in `WaitInFlight` for
    //    projected remainder -> waiter wakes, observes backoff, and returns `None`.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let entered_tx = Mutex::new(entered_tx);
    let err_pool = PinnedSlabPool::with_allocator(
        4096,
        4096,
        Arc::new(move |_| {
            let _ = entered_tx.lock().unwrap().send(());
            let _ = release_rx.lock().unwrap().recv();
            Err(anyhow::anyhow!("simulated RLIMIT_MEMLOCK failure"))
        }),
    );
    let (t1_tx, t1_rx) = mpsc::channel();
    let p1 = err_pool.clone();
    let t1 = std::thread::spawn(move || {
        let _ = t1_tx.send(p1.allocate(1024));
    });
    entered_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("allocator did not start");
    let (t2_tx, t2_rx) = mpsc::channel();
    let p2 = err_pool.clone();
    let t2 = std::thread::spawn(move || {
        let _ = t2_tx.send(p2.allocate(1024));
    });
    assert!(
        err_pool.wait_for_parked_waiters(1, TEST_WAIT_TIMEOUT),
        "waiter must deterministically park in WaitInFlight before allocator finishes"
    );
    assert!(
        err_pool.total_wait_entries() >= 1,
        "waiter must have entered WaitInFlight"
    );
    release_tx.send(()).unwrap();
    assert!(t1_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("leader timed out")
        .is_none());
    assert!(t2_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("waiter timed out after allocator Err")
        .is_none());
    t1.join().unwrap();
    t2.join().unwrap();
    assert_eq!(err_pool.total_allocated(), 0);

    // 2. Allocator panics while a waiter is parked in `WaitInFlight` ->
    //    `SlabReserveGuard::drop` clears `reserved_bytes` + `inflight_remainders`
    //    and wakes the waiter, leaving the pool usable for a subsequent allocation.
    let (p_entered_tx, p_entered_rx) = mpsc::channel();
    let (p_release_tx, p_release_rx) = mpsc::channel();
    let p_release_rx = Arc::new(Mutex::new(p_release_rx));
    let p_entered_tx = Mutex::new(p_entered_tx);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let panic_pool = PinnedSlabPool::with_allocator(
        4096,
        4096,
        Arc::new(move |len| {
            let n = calls_cb.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                let _ = p_entered_tx.lock().unwrap().send(());
                let _ = p_release_rx.lock().unwrap().recv();
                panic!("simulated allocator panic");
            }
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );
    let (pt1_tx, pt1_rx) = mpsc::channel();
    let pp1 = panic_pool.clone();
    let pt1 = std::thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pp1.allocate(1024)));
        let _ = pt1_tx.send(res.is_err());
    });
    p_entered_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("panicking allocator did not start");
    let (pt2_tx, pt2_rx) = mpsc::channel();
    let pp2 = panic_pool.clone();
    let pt2 = std::thread::spawn(move || {
        let _ = pt2_tx.send(pp2.allocate(1024));
    });
    assert!(
        panic_pool.wait_for_parked_waiters(1, TEST_WAIT_TIMEOUT),
        "waiter must deterministically park in WaitInFlight before allocator panics"
    );
    assert!(
        panic_pool.total_wait_entries() >= 1,
        "waiter must have entered WaitInFlight"
    );
    p_release_tx.send(()).unwrap();
    assert!(
        pt1_rx
            .recv_timeout(TEST_WAIT_TIMEOUT)
            .expect("panicking leader timed out"),
        "allocator thread must surface panic"
    );
    let recovered = pt2_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("waiter timed out after allocator panic rollback")
        .expect("waiter must wake after rollback and allocate Slab 0 cleanly");
    pt1.join().unwrap();
    pt2.join().unwrap();
    assert_eq!(recovered.capacity(), 1024);
    assert_eq!(panic_pool.total_allocated(), 4096);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn pinned_slab_pool_concurrent_burst_shares_landing_slab_without_cap_overshoot() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let entered_tx = Mutex::new(entered_tx);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);

    // 1 slab cap (4096 B): 1 requester + 4 concurrent waiters each ask for 1024 B.
    // Exactly 4 of the 5 must receive disjoint pinned slots on the single slab;
    // the 5th must wake and return `None` without a 2nd allocator call.
    let pool = PinnedSlabPool::with_allocator(
        4096,
        4096,
        Arc::new(move |len| {
            let n = calls_cb.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                let _ = entered_tx.lock().unwrap().send(());
                let _ = release_rx.lock().unwrap().recv();
            }
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );

    let (done_tx, done_rx) = mpsc::channel();
    let p0 = pool.clone();
    let tx0 = done_tx.clone();
    let leader = std::thread::spawn(move || {
        let _ = tx0.send(p0.allocate(1024));
    });
    entered_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("leader allocation did not start");

    let waiters: Vec<_> = (0..4)
        .map(|_| {
            let p = pool.clone();
            let tx = done_tx.clone();
            std::thread::spawn(move || {
                let _ = tx.send(p.allocate(1024));
            })
        })
        .collect();
    assert!(
        pool.wait_for_parked_waiters(4, TEST_WAIT_TIMEOUT),
        "all 4 waiters must deterministically park in WaitInFlight"
    );
    assert!(
        pool.total_wait_entries() >= 4,
        "all 4 waiters must have entered WaitInFlight"
    );
    release_tx.send(()).unwrap();

    let mut payloads = Vec::new();
    for idx in 0..5 {
        if let Some(pl) = done_rx
            .recv_timeout(TEST_WAIT_TIMEOUT)
            .unwrap_or_else(|e| panic!("worker {idx} timed out after slab landing: {e}"))
        {
            payloads.push(pl);
        }
    }
    leader.join().unwrap();
    for w in waiters {
        w.join().unwrap();
    }
    assert_eq!(
        payloads.len(),
        4,
        "4x1024 B must fit cleanly in one 4096 B slab"
    );
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.leased_bytes(), 4096);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // Verify all 4 leased slices occupy distinct non-overlapping addresses.
    let mut addrs: Vec<usize> = payloads.iter().map(|p| p.as_ptr() as usize).collect();
    addrs.sort_unstable();
    for pair in addrs.windows(2) {
        assert_eq!(pair[1] - pair[0], 1024);
    }
}

#[test]
fn finish_new_slab_rejects_oversized_or_undersized_custom_allocator_chunks() {
    // Oversized chunk (`len + 4096 > reserved_len = 4096`) must be rejected
    // fail-closed so `total_allocated` can never exceed `max_bytes`.
    let oversized = PinnedSlabPool::with_allocator(
        4096,
        4096,
        Arc::new(|len| Ok(PinnedSlabChunk::from_test_bytes(len + 4096))),
    );
    assert!(oversized.allocate(512).is_none());
    assert_eq!(oversized.total_allocated(), 0);
    assert_eq!(oversized.leased_bytes(), 0);
    assert_eq!(oversized.stats(), (0, 0, 0, true));

    // Undersized chunk (`len < aligned`) must also fail closed cleanly.
    let undersized = PinnedSlabPool::with_allocator(
        4096,
        4096,
        Arc::new(|_| Ok(PinnedSlabChunk::from_test_bytes(128))),
    );
    assert!(undersized.allocate(512).is_none());
    assert_eq!(undersized.total_allocated(), 0);
    assert_eq!(undersized.leased_bytes(), 0);
}

#[test]
fn default_pinned_image_pool_bytes_enforces_tier_bound_thresholds() {
    const MIB: usize = 1 << 20;
    // Bounds in [0, 128 MiB) (including [32 MiB, 128 MiB) -> staging [4, 16) MiB)
    // intentionally disable the pinned slab pool so a 64 MiB slab cannot overshoot.
    for staging in [
        0,
        4 * MIB,
        8 * MIB,
        15 * MIB,
        PINNED_IMAGE_POOL_MIN_STAGING_BYTES - 1,
    ] {
        assert_eq!(
            default_pinned_image_pool_bytes(staging),
            0,
            "staging={} MiB must disable pinned pool",
            staging / MIB
        );
    }
    // Bounds in [128 MiB, 512 MiB) scale in whole 64 MiB slabs <= bound / 2.
    assert_eq!(default_pinned_image_pool_bytes(16 * MIB), 64 * MIB);
    assert_eq!(default_pinned_image_pool_bytes(31 * MIB), 64 * MIB);
    assert_eq!(default_pinned_image_pool_bytes(32 * MIB), 128 * MIB);
    assert_eq!(default_pinned_image_pool_bytes(48 * MIB), 192 * MIB);
    // Bounds >= 512 MiB (staging >= 64 MiB) receive the full 512 MiB cap.
    assert_eq!(
        default_pinned_image_pool_bytes(STAGING_TARGET_BYTES_FOR_POOL),
        DEFAULT_PINNED_IMAGE_POOL_BYTES
    );
    assert_eq!(
        default_pinned_image_pool_bytes(128 * MIB),
        DEFAULT_PINNED_IMAGE_POOL_BYTES
    );
}

#[test]
fn trim_idle_slabs_reclaims_only_unpinned_idle_slabs_and_preserves_live_leases() {
    let alloc_calls = Arc::new(AtomicUsize::new(0));
    let alloc_calls_cb = Arc::clone(&alloc_calls);
    let pool = PinnedSlabPool::with_allocator(
        4096,
        3 * 4096,
        Arc::new(move |len| {
            alloc_calls_cb.fetch_add(1, Ordering::SeqCst);
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );
    assert_eq!(pool.cap_bytes(), 3 * 4096);

    // Allocate 3 full slabs: Slab 0 (live payload), Slab 1 (in-flight DMA clone),
    // Slab 2 (released -> completely idle).
    let mut p0 = pool.allocate(3000).unwrap();
    p0.extend_from_slice(&[0xA5u8; 3000]);
    let mut p1 = pool.allocate(3000).unwrap();
    p1.extend_from_slice(&[0x5Au8; 3000]);
    let p2 = pool.allocate(3000).unwrap();
    assert_eq!(pool.total_allocated(), 3 * 4096);
    assert_eq!(pool.leased_bytes(), 9000);
    assert_eq!(pool.reclaimable_idle_bytes(), 0);

    // Hold a simulated in-flight DMA clone of Slab 1's lease, then drop `p1` and `p2`.
    let dma_pin_s1 = Arc::clone(&p1.lease);
    drop(p1);
    drop(p2);

    // Only Slab 2 is reclaimable: Slab 0 still has `p0`, and Slab 1 still has `dma_pin_s1`.
    assert_eq!(pool.leased_bytes(), 6000);
    assert_eq!(pool.reclaimable_idle_bytes(), 4096);
    assert_eq!(pool.trim_idle_slabs(0), 0);
    assert_eq!(pool.trim_idle_slabs(1), 4096);
    assert_eq!(pool.total_allocated(), 2 * 4096);
    assert_eq!(pool.reclaimable_idle_bytes(), 0);
    assert_eq!(pool.stats().0, 2);

    // Slab 0's live payload remains intact and releases cleanly into Slab 0.
    assert!(p0.as_slice().iter().all(|&b| b == 0xA5));

    // Once Slab 1's DMA clone finishes, Slab 1 becomes reclaimable and trims cleanly.
    drop(dma_pin_s1);
    assert_eq!(pool.leased_bytes(), 3000);
    assert_eq!(pool.reclaimable_idle_bytes(), 4096);
    assert_eq!(pool.trim_idle_slabs(usize::MAX), 4096);
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.unleased_bytes(), 4096 - 3000);
    assert_eq!(pool.stats().0, 1);

    // Re-allocating reuses the vacated slot without breaking `p0`'s `slab_idx`.
    let p_new = pool.allocate(3000).unwrap();
    assert_eq!(pool.total_allocated(), 2 * 4096);
    assert_eq!(alloc_calls.load(Ordering::SeqCst), 4);
    drop(p0);
    drop(p_new);
    assert_eq!(pool.reclaimable_idle_bytes(), 2 * 4096);
    assert_eq!(pool.trim_idle_slabs(usize::MAX), 2 * 4096);
    assert_eq!(pool.total_allocated(), 0);
    assert_eq!(pool.leased_bytes(), 0);
    assert_eq!(pool.unleased_bytes(), 0);
}

#[test]
fn trim_idle_slabs_clears_alloc_retry_backoff_for_subsequent_allocations() {
    let fail_once = Arc::new(AtomicUsize::new(0));
    let fail_once_cb = Arc::clone(&fail_once);
    let pool = PinnedSlabPool::with_allocator(
        4096,
        2 * 4096,
        Arc::new(move |len| {
            let n = fail_once_cb.fetch_add(1, Ordering::SeqCst);
            if n == 1 {
                return Err(anyhow::anyhow!("transient memlock exhaustion"));
            }
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );

    let p0 = pool.allocate(3000).unwrap();
    // Second slab fails -> arms `alloc_retry_after` cooldown backoff.
    assert!(pool.allocate(3000).is_none());
    assert!(pool.stats().3, "alloc failure must arm retry cooldown");

    // Releasing `p0` and trimming Slab 0 frees host pinned memory and clears
    // `alloc_retry_after`, allowing a subsequent slab allocation to succeed.
    drop(p0);
    assert_eq!(pool.trim_idle_slabs(4096), 4096);
    assert!(!pool.stats().3, "trimming must clear retry cooldown");
    let recovered = pool
        .allocate(3000)
        .expect("pool must allocate again after trim clears transient backoff");
    assert_eq!(recovered.capacity(), 3000);
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(fail_once.load(Ordering::SeqCst), 3);
}

#[test]
fn pinned_slab_pool_new_cuda_enforces_logical_len_cap_invariant() {
    // Note: in default CPU-only builds (`--no-default-features`), `Pinned::new` /
    // `Pinned::new_mapped` exercise `ember-cuda`'s stub implementation; under
    // `--features cuda`, this same test exercises real `cuMemHostAlloc` / THP
    // registered-mmap allocations. Both uphold `Pinned::len() == logical_len`.
    // 1. Sub-threshold `Pinned::new` path: exact logical length matches `reserved_len`.
    let small = PinnedSlabPool::new_cuda(4096, 8192);
    assert_eq!(small.cap_bytes(), 8192);
    let mut p0 = small
        .allocate(3000)
        .expect("new_cuda slab 0 must pass chunk.len <= reserved_len guard");
    p0.extend_from_slice(&[0x3Cu8; 3000]);
    let mut p1 = small
        .allocate(3000)
        .expect("new_cuda slab 1 must pass chunk.len <= reserved_len guard");
    p1.extend_from_slice(&[0xC3u8; 3000]);
    assert!(
        small.allocate(3000).is_none(),
        "3rd slab must stay bounded by max_bytes = 8192"
    );
    assert_eq!(small.total_allocated(), 8192);
    assert_eq!(small.leased_bytes(), 6000);
    assert!(
        !small.stats().3,
        "valid new_cuda chunks must not fault pool"
    );
    assert!(p0.as_slice().iter().all(|&b| b == 0x3C));
    assert!(p1.as_slice().iter().all(|&b| b == 0xC3));
    drop(p0);
    drop(p1);
    assert_eq!(small.trim_idle_slabs(usize::MAX), 8192);
    assert_eq!(small.total_allocated(), 0);

    // 2. `>= LARGE_MAPPED_PIN_THRESHOLD` (`Pinned::new_mapped`) path with a non-2 MiB-multiple
    //    logical length: verifies `Pinned::len()` reports exact logical length rather than
    //    rounded THP `map_len`, so `finish_new_slab`'s `chunk.len <= reserved_len` guard holds.
    let unaligned_large = PINNED_IMAGE_SLAB_BYTES + 4096;
    let large = PinnedSlabPool::new_cuda(unaligned_large, unaligned_large);
    let mut lp = large
        .allocate(1024)
        .expect("new_cuda new_mapped slab must report logical len <= reserved_len");
    lp.extend_from_slice(&[0x7Eu8; 1024]);
    assert_eq!(large.total_allocated(), unaligned_large);
    assert!(!large.stats().3);
    assert!(lp.as_slice().iter().all(|&b| b == 0x7E));
    drop(lp);
    assert_eq!(large.trim_idle_slabs(usize::MAX), unaligned_large);
    assert_eq!(large.total_allocated(), 0);
}

#[test]
fn transient_alloc_error_recovers_after_cooldown_while_contract_fault_stays_latched() {
    // 1. Transient `Err` backs off for `retry_cooldown`, then automatically recovers
    //    without requiring an explicit `trim_idle_slabs` call.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let transient = PinnedSlabPool::with_allocator_and_cooldown(
        4096,
        4096,
        Duration::from_millis(15),
        Arc::new(move |len| {
            let n = calls_cb.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return Err(anyhow::anyhow!("transient memlock spike"));
            }
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );
    assert!(transient.allocate(1024).is_none());
    // Immediate retry within cooldown window must skip allocator syscall.
    assert!(transient.allocate(1024).is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(transient.stats().3);

    // Wait past the 15 ms test cooldown; next allocation probes and succeeds cleanly.
    let deadline = std::time::Instant::now() + TEST_WAIT_TIMEOUT;
    let recovered = loop {
        if let Some(pl) = transient.allocate(1024) {
            break pl;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "transient error backoff must expire and allow recovery"
        );
        std::thread::yield_now();
    };
    assert_eq!(recovered.capacity(), 1024);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(!transient.stats().3);

    // 2. Contract violation (oversized chunk) permanently faults slab growth even if
    //    cooldown is 0 and `trim_idle_slabs` reclaims an earlier valid slab.
    let bad_calls = Arc::new(AtomicUsize::new(0));
    let bad_calls_cb = Arc::clone(&bad_calls);
    let faulted = PinnedSlabPool::with_allocator_and_cooldown(
        4096,
        2 * 4096,
        Duration::ZERO,
        Arc::new(move |len| {
            let n = bad_calls_cb.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                Ok(PinnedSlabChunk::from_test_bytes(len))
            } else {
                Ok(PinnedSlabChunk::from_test_bytes(len + 4096))
            }
        }),
    );
    let p0 = faulted.allocate(3000).unwrap();
    assert!(faulted.allocate(3000).is_none());
    assert!(
        faulted.stats().3,
        "oversized chunk must latch allocator_faulted"
    );
    drop(p0);
    assert_eq!(faulted.trim_idle_slabs(4096), 4096);
    assert!(
        faulted.stats().3,
        "trimming idle slabs must NOT clear a permanent allocator contract fault"
    );
    assert!(faulted.allocate(3000).is_none());
    assert_eq!(
        bad_calls.load(Ordering::SeqCst),
        2,
        "faulted allocator must not be invoked again"
    );
}

#[test]
fn poisoned_pool_mutex_fails_closed_on_budget_accessors() {
    let pool = PinnedSlabPool::new_test(4096, 2 * 4096);
    let _live = pool.allocate(1024).unwrap();
    assert_eq!(pool.cap_bytes(), 8192);
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.leased_bytes(), 1024);

    pool.poison_for_test();

    // Budget accessors must never report `0` on a poisoned lock (which could cause
    // a future `HostTier` budgeter to under-charge and over-admit).
    assert_eq!(pool.cap_bytes(), 8192);
    assert_eq!(pool.total_allocated(), 8192);
    assert_eq!(pool.unleased_bytes(), 8192);
    assert_eq!(pool.leased_bytes(), 1024);
    assert_eq!(pool.reclaimable_idle_bytes(), 0);
    assert_eq!(pool.trim_idle_slabs(usize::MAX), 0);
    assert!(pool.allocate(1024).is_none());
}

#[test]
fn stats_is_pure_observer_and_earlier_commit_preserves_fresher_error_cooldown() {
    // 1. `stats()` must observe an expired retry deadline without mutating `alloc_retry_after`.
    let fail_once = Arc::new(AtomicUsize::new(0));
    let fail_once_cb = Arc::clone(&fail_once);
    let pure_pool = PinnedSlabPool::with_allocator_and_cooldown(
        4096,
        4096,
        Duration::from_millis(5),
        Arc::new(move |len| {
            if fail_once_cb.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(anyhow::anyhow!("transient err"));
            }
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );
    assert!(pure_pool.allocate(1024).is_none());
    assert!(pure_pool.has_retry_deadline_for_test());
    let deadline = std::time::Instant::now() + TEST_WAIT_TIMEOUT;
    while pure_pool.stats().3 {
        assert!(
            std::time::Instant::now() < deadline,
            "stats() must report unsuppressed once cooldown passes"
        );
        std::thread::yield_now();
    }
    assert!(
        pure_pool.has_retry_deadline_for_test(),
        "pure observer stats() must not clear alloc_retry_after as a side effect"
    );

    // 2. When thread A reserves slab 0 before thread B hits an allocator `Err(_)`,
    //    thread A's later `Ok(chunk)` commit must NOT clear thread B's fresher cooldown.
    let (a_entered_tx, a_entered_rx) = mpsc::channel();
    let (release_a_tx, release_a_rx) = mpsc::channel();
    let release_a_rx = Arc::new(Mutex::new(release_a_rx));
    let call_num = Arc::new(AtomicUsize::new(0));
    let call_num_cb = Arc::clone(&call_num);
    let pool = PinnedSlabPool::with_allocator_and_cooldown(
        4096,
        3 * 4096,
        Duration::from_secs(30),
        Arc::new(move |len| {
            let n = call_num_cb.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                let _ = a_entered_tx.send(());
                release_a_rx
                    .lock()
                    .expect("rx lock")
                    .recv_timeout(TEST_WAIT_TIMEOUT)
                    .expect("release thread A");
                Ok(PinnedSlabChunk::from_test_bytes(len))
            } else {
                Err(anyhow::anyhow!("thread B fresher memlock error"))
            }
        }),
    );

    let pool_a = pool.clone();
    let handle_a = std::thread::spawn(move || pool_a.allocate(3000));
    a_entered_rx
        .recv_timeout(TEST_WAIT_TIMEOUT)
        .expect("thread A entered allocator");

    // Thread B reserves a second slab concurrently and fails -> arms 30 s cooldown.
    assert!(pool.allocate(3000).is_none());
    assert!(pool.stats().3, "thread B failure must arm cooldown");

    // Now release thread A; its commit succeeds, but must preserve thread B's fresher cooldown.
    let _ = release_a_tx.send(());
    let lease_a = handle_a
        .join()
        .expect("thread A join")
        .expect("thread A slab commit succeeds");
    assert_eq!(lease_a.capacity(), 3000);
    assert!(
        pool.stats().3,
        "earlier thread A commit must not prematurely clear thread B's fresher error cooldown"
    );
    // A subsequent slab-growing allocation must still honor the cooldown (not invoke allocator).
    assert!(pool.allocate(3000).is_none());
    assert_eq!(call_num.load(Ordering::SeqCst), 2);
}
