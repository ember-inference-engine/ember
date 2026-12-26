use super::*;

#[test]
fn host_slab_plan_partitions_dsv41_rows_into_uniform_slabs_and_exact_tail() {
    // DSV41 shape: 2,560 rows x 3,043,840 B at 64 MiB target = 116 x 22 + 1 x 8.
    let (stride, counts) = host_slab_plan(2_560, 3_043_840, HOST_SLAB_TARGET_BYTES);
    assert_eq!(stride, 22);
    assert_eq!(counts.len(), 117);
    assert!(counts[..116].iter().all(|&c| c == 22));
    assert_eq!(counts[116], 8);
    assert_eq!(counts.iter().sum::<u64>(), 2_560);

    // Exact multiple leaves no short tail slab.
    let (stride_exact, counts_exact) = host_slab_plan(44, 3_043_840, HOST_SLAB_TARGET_BYTES);
    assert_eq!(stride_exact, 22);
    assert_eq!(counts_exact, vec![22, 22]);

    // Zero rows produces an empty plan.
    assert_eq!(
        host_slab_plan(0, 3_043_840, HOST_SLAB_TARGET_BYTES),
        (0, vec![])
    );

    // Row wider than target still yields 1 row per slab.
    assert_eq!(
        host_slab_plan(3, 512 << 20, HOST_SLAB_TARGET_BYTES),
        (1, vec![1, 1, 1])
    );
}

#[test]
fn multi_slab_adopt_resolves_exact_addresses_and_rolls_back_atomically_on_bad_slab() {
    const ROW: u64 = 4096;
    let base = 512;
    let mut tier = SnapshotOverflow::new(4, 4, base, &[], ROW).expect("tier");
    let mk_slab = |rows: u64| {
        ember_cuda::PreparedHostSlab::allocate_thp((rows * ROW) as usize)
            .expect("alloc slab")
            .register_mapped()
            .expect("register slab")
    };

    // Short tail slab must be refused without mutating tier metadata.
    let short_err = tier.adopt_host_slabs(
        5,
        2,
        vec![
            (2, mk_slab(2)),
            (2, mk_slab(2)),
            (1, ember_cuda::Pinned::new_mapped(128).unwrap()),
        ],
    );
    assert!(short_err.is_err());
    assert_eq!(
        (tier.rows(), tier.host_rows(), tier.host_bytes()),
        (4, 0, 0)
    );

    // Non-uniform interior slab must be refused atomically.
    let stride_err = tier.adopt_host_slabs(5, 2, vec![(1, mk_slab(1)), (4, mk_slab(4))]);
    assert!(stride_err.is_err());
    assert_eq!(
        (tier.rows(), tier.host_rows(), tier.host_bytes()),
        (4, 0, 0)
    );

    // Valid 3-slab layout (2 + 2 + 1 = 5 rows).
    let s0 = mk_slab(2);
    let s1 = mk_slab(2);
    let s2 = mk_slab(1);
    let a0 = s0.as_ptr() as u64;
    let a1 = s1.as_ptr() as u64;
    let a2 = s2.as_ptr() as u64;
    tier.adopt_host_slabs(5, 2, vec![(2, s0), (2, s1), (1, s2)])
        .expect("adopt 3 slabs");
    assert_eq!(
        (tier.rows(), tier.host_rows(), tier.host_bytes()),
        (9, 5, 5 * ROW)
    );
    assert_eq!(tier.row_va(base + 5), Some(a0));
    assert_eq!(tier.row_va(base + 6), Some(a0 + ROW));
    assert_eq!(tier.row_va(base + 7), Some(a1));
    assert_eq!(tier.row_va(base + 8), Some(a1 + ROW));
    assert_eq!(tier.row_va(base + 9), Some(a2));
    assert_eq!(tier.row_va(base + 10), None);
    assert_eq!(
        tier.end_of(RowAt::Overflow(base + 8), 0).unwrap(),
        RowEnd::Host(a1 + ROW)
    );
}

#[test]
fn deferred_host_pin_runs_multi_slab_and_guard_drop_clears_in_progress() {
    const ROW: u64 = 4096;
    let slot = Arc::new(Mutex::new(PinSlot {
        alive: true,
        pending: None,
        in_progress: Vec::new(),
        landed: None,
    }));
    let job = HostPinJob {
        slot: Arc::clone(&slot),
        rows: 5,
        row_bytes: ROW,
        bytes: (5 * ROW) as usize,
        slab_stride: None,
        context: 0,
        rank: 0,
    };
    let roomy = || ember_core::engram::resident::HostMemory {
        available: Some(1 << 40),
        cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
        lock_limit: None,
        locked_vm: None,
    };
    // Force 2-row slabs (2 + 2 + 1 = 3 slabs).
    job.run_with_slab_target(|| true, roomy, 2 * ROW);
    let landed = slot
        .lock()
        .unwrap()
        .landed
        .take()
        .expect("landed")
        .pinned
        .expect("multi-slab pin succeeded");
    assert_eq!(landed.rows_per_slab, 2);
    assert_eq!(landed.slabs.len(), 3);
    assert_eq!(landed.slabs[0].0, 2);
    assert_eq!(landed.slabs[1].0, 2);
    assert_eq!(landed.slabs[2].0, 1);

    // Guard drop clears any in_progress slabs safely while alive transitions false.
    let guard_slot = Arc::new(Mutex::new(PinSlot {
        alive: true,
        pending: None,
        in_progress: vec![(
            1,
            ember_cuda::PreparedHostSlab::allocate_thp(ROW as usize)
                .unwrap()
                .register_mapped()
                .unwrap(),
        )],
        landed: None,
    }));
    let guard = HostPinGuard(Arc::clone(&guard_slot));
    drop(guard);
    let locked = guard_slot.lock().unwrap();
    assert!(!locked.alive);
    assert!(locked.in_progress.is_empty());
}

#[test]
fn host_row_slice_resolves_multi_slab_bytes_and_skips_device_or_synthetic_rows() {
    const ROW: u64 = 1024;
    let base = 512;
    let mut tier = SnapshotOverflow::new(4, 4, base, &[], ROW).unwrap();
    let mut s0 = ember_cuda::Pinned::new_mapped((2 * ROW) as usize).unwrap();
    let mut s1 = ember_cuda::Pinned::new_mapped((2 * ROW) as usize).unwrap();
    let mut s2 = ember_cuda::Pinned::new_mapped(ROW as usize).unwrap();
    s0.as_mut_slice()[..ROW as usize].fill(0x11);
    s0.as_mut_slice()[ROW as usize..].fill(0x22);
    s1.as_mut_slice()[..ROW as usize].fill(0x33);
    s1.as_mut_slice()[ROW as usize..].fill(0x44);
    s2.as_mut_slice().fill(0x55);
    tier.adopt_host_slabs(5, 2, vec![(2, s0), (2, s1), (1, s2)])
        .expect("adopt slabs");

    // Device rows (base+1..=base+4) and out-of-range slots return None.
    assert_eq!(tier.host_row_slice(base), None);
    assert_eq!(tier.host_row_slice(base + 1), None);
    assert_eq!(tier.host_row_slice(base + 4), None);
    assert_eq!(tier.host_row_slice(base + 10), None);

    // Host rows across all three slabs return exact backing bytes.
    for (offset, byte) in [(5, 0x11u8), (6, 0x22), (7, 0x33), (8, 0x44), (9, 0x55)] {
        let slice = tier
            .host_row_slice(base + offset)
            .expect("host slab row slice");
        assert_eq!(slice.len(), ROW as usize);
        assert!(slice.iter().all(|&b| b == byte));
    }

    // Synthetic VA model (`attach_host_va`) has no real host slabs -> None.
    tier.attach_host_va(0xdead_beef_0000);
    assert_eq!(tier.host_row_slice(base + 5), None);
}

#[test]
fn pipelined_deferred_host_pin_uses_thp_batch_and_aborts_or_rolls_back_promptly() {
    const ROW: u64 = 1024 * 1024; // 1 MiB rows -> 4 MiB slabs (>= 2 MiB THP threshold).
    let roomy = || ember_core::engram::resident::HostMemory {
        available: Some(1 << 40),
        cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
        lock_limit: None,
        locked_vm: None,
    };

    // 1. Multi-slab THP batch (4 slabs x 4 MiB = 16 MiB) lands in order,
    // 2 MiB-aligned, zero-initialized, and contiguous on Linux.
    let slot = Arc::new(Mutex::new(PinSlot {
        alive: true,
        pending: None,
        in_progress: Vec::new(),
        landed: None,
    }));
    let job = HostPinJob {
        slot: Arc::clone(&slot),
        rows: 16,
        row_bytes: ROW,
        bytes: (16 * ROW) as usize,
        slab_stride: None,
        context: 0,
        rank: 0,
    };
    let mut seen_ptrs = Vec::new();
    job.run_with_slab_target_and_register(
        || true,
        roomy,
        4 * ROW,
        |prepared| {
            #[cfg(target_os = "linux")]
            assert_eq!(prepared.as_ptr() as usize % ember_cuda::HUGE_PAGE_BYTES, 0);
            seen_ptrs.push((prepared.as_ptr() as usize, prepared.map_len()));
            prepared.register_mapped()
        },
    );
    let landed = slot
        .lock()
        .unwrap()
        .landed
        .take()
        .expect("landed")
        .pinned
        .expect("4-slab THP pin succeeded");
    assert_eq!(landed.rows_per_slab, 4);
    assert_eq!(landed.slabs.len(), 4);
    assert_eq!(seen_ptrs.len(), 4);
    for &(rows, ref pinned) in &landed.slabs {
        assert_eq!(rows, 4);
        assert_eq!(pinned.len(), (4 * ROW) as usize);
        assert_eq!(pinned.as_slice()[0], 0);
        assert_eq!(pinned.as_slice()[pinned.len() - 1], 0);
    }
    #[cfg(target_os = "linux")]
    for pair in seen_ptrs.windows(2) {
        assert_eq!(
            pair[1].0,
            pair[0].0 + pair[0].1,
            "single-reservation THP batch hands out contiguous aligned slabs"
        );
    }

    // 2. Guard drop before slabs begin aborts immediately with 0 registrations
    // and no `landed` publication.
    let abort_slot = Arc::new(Mutex::new(PinSlot {
        alive: true,
        pending: None,
        in_progress: Vec::new(),
        landed: None,
    }));
    let abort_guard = HostPinGuard(Arc::clone(&abort_slot));
    let abort_job = HostPinJob {
        slot: Arc::clone(&abort_slot),
        rows: 24,
        row_bytes: ROW,
        bytes: (24 * ROW) as usize,
        slab_stride: None,
        context: 0,
        rank: 1,
    };
    let mut abort_calls = 0usize;
    abort_job.run_with_slab_target_and_register(
        move || {
            drop(abort_guard);
            true
        },
        roomy,
        4 * ROW,
        |prepared| {
            abort_calls += 1;
            prepared.register_mapped()
        },
    );
    assert_eq!(abort_calls, 0);
    assert!(abort_slot.lock().unwrap().landed.is_none());

    // 3. Registration error on slab 2 clears earlier `in_progress` slabs
    // under the slot lock and lands `Err(...)` without registering slabs 3..5.
    let err_slot = Arc::new(Mutex::new(PinSlot {
        alive: true,
        pending: None,
        in_progress: Vec::new(),
        landed: None,
    }));
    let err_job = HostPinJob {
        slot: Arc::clone(&err_slot),
        rows: 20,
        row_bytes: ROW,
        bytes: (20 * ROW) as usize,
        slab_stride: None,
        context: 0,
        rank: 2,
    };
    let mut err_calls = 0usize;
    err_job.run_with_slab_target_and_register(
        || true,
        roomy,
        4 * ROW,
        |prepared| {
            err_calls += 1;
            if err_calls == 2 {
                anyhow::bail!("simulated cuMemHostRegister OOM");
            }
            prepared.register_mapped()
        },
    );
    assert_eq!(err_calls, 2);
    let locked = err_slot.lock().unwrap();
    assert!(locked.in_progress.is_empty());
    assert!(locked.landed.as_ref().expect("landed").pinned.is_err());
}

#[test]
fn overflow_device_reserve_sizes_full_tier_on_roomy_cards_and_caps_on_tight_vram() {
    const ROW: u64 = 3_041_280; // ~2.90 MiB (DSV41 state row)
    const GIB: u64 = 1 << 30;
    const BASE_MARGIN: u64 = 320 << 20;

    // Disabled or missing geometry -> zero reserve.
    assert_eq!(
        overflow_device_reserve_bytes(false, Some(ROW), Some(40 * GIB), BASE_MARGIN),
        0
    );
    assert_eq!(
        overflow_device_reserve_bytes(true, None, Some(40 * GIB), BASE_MARGIN),
        0
    );
    assert_eq!(
        overflow_device_reserve_bytes(true, Some(ROW), None, BASE_MARGIN),
        0
    );

    // Roomy 96 GiB card (40 GiB free after weights/graphs): reserves all 256 rows (~742 MiB),
    // so `overflow_rows(256, ROW, Some(reserve))` keeps all 256 device rows unclamped.
    let roomy_reserve = overflow_device_reserve_bytes(true, Some(ROW), Some(40 * GIB), BASE_MARGIN);
    assert_eq!(roomy_reserve, DEFAULT_SNAPSHOT_OVERFLOW_ROWS * ROW);
    assert_eq!(
        overflow_rows(DEFAULT_SNAPSHOT_OVERFLOW_ROWS, ROW, Some(roomy_reserve)),
        DEFAULT_SNAPSHOT_OVERFLOW_ROWS
    );

    // Tight card (2 GiB free after weights/graphs): capped at 10% of post-margin free VRAM
    // so >=90% remains for KV pages.
    let tight_free = 2 * GIB;
    let tight_reserve =
        overflow_device_reserve_bytes(true, Some(ROW), Some(tight_free), BASE_MARGIN);
    assert_eq!(tight_reserve, (tight_free - BASE_MARGIN) / 10);
    let tight_rows = overflow_rows(DEFAULT_SNAPSHOT_OVERFLOW_ROWS, ROW, Some(tight_reserve));
    assert!(tight_rows > 1 && tight_rows < DEFAULT_SNAPSHOT_OVERFLOW_ROWS);

    // Free VRAM at or below base margin -> zero reserve (safe fallback to 1 row).
    assert_eq!(
        overflow_device_reserve_bytes(true, Some(ROW), Some(BASE_MARGIN), BASE_MARGIN),
        0
    );
}

#[test]
fn deferred_host_pin_wait_blocks_until_self_test_settles_and_aborts_on_failure() {
    use super::super::self_test::{BootMode, Handle, SelfTest, WaitOutcome};

    // Disabled / skipped self-tests proceed immediately.
    assert_eq!(
        wait_warm_and_self_test(|_| true, None, Duration::from_secs(1), || false),
        WaitOutcome::Proceed
    );
    let skipped = Handle::new(BootMode::SkippedTokens).unwrap().into_state();
    assert_eq!(
        wait_warm_and_self_test(
            |_| true,
            skipped.as_deref(),
            Duration::from_secs(1),
            || false
        ),
        WaitOutcome::Proceed
    );

    // Armed self-test holds the deferred pin until `Ok` is published.
    let ok_state = SelfTest::new();
    let bg = Arc::clone(&ok_state);
    let released = Arc::new(AtomicBool::new(false));
    let released_bg = Arc::clone(&released);
    let worker = std::thread::spawn(move || {
        let out = wait_warm_and_self_test(|_| true, Some(&bg), Duration::from_secs(5), || false);
        released_bg.store(true, Ordering::Release);
        out
    });
    std::thread::sleep(Duration::from_millis(40));
    assert!(
        !released.load(Ordering::Acquire),
        "pin wait must not proceed while boot self-test is still pending"
    );
    ok_state.test_settle(true);
    assert_eq!(worker.join().unwrap(), WaitOutcome::Proceed);

    // Failed self-test aborts the deferred pin so doomed boots skip pinning.
    let fail_state = SelfTest::new();
    fail_state.test_settle(false);
    assert_eq!(
        wait_warm_and_self_test(
            |_| true,
            Some(&fail_state),
            Duration::from_secs(1),
            || false
        ),
        WaitOutcome::Abort
    );

    // Caller cancellation exits while self-test is still running.
    let cancel_state = SelfTest::new();
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_bg = Arc::clone(&cancelled);
    let bg_cancel = Arc::clone(&cancel_state);
    let cancel_worker = std::thread::spawn(move || {
        wait_warm_and_self_test(
            |_| true,
            Some(&bg_cancel),
            Duration::from_secs(5),
            || cancelled_bg.load(Ordering::Acquire),
        )
    });
    std::thread::sleep(Duration::from_millis(20));
    cancelled.store(true, Ordering::Release);
    assert_eq!(cancel_worker.join().unwrap(), WaitOutcome::Abort);
}

#[test]
fn host_pin_urgency_thresholds() {
    assert_eq!(host_pin_pressure(1, 0, 1274), HostPinPressure::Idle);
    assert_eq!(host_pin_pressure(8, 341, 1274), HostPinPressure::Idle);
    assert_eq!(
        host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES, 636, 1274),
        HostPinPressure::Idle
    );
    // Wide bursts under 25% of device snapshot capacity (e.g. Turn-1 4x225
    // aider holding ~225 / 1,274 rows/rank) stay Idle so background 4x11.6 GiB
    // host pinning does not collide with active Turn-1 prefill/decode waves.
    assert_eq!(
        host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 225, 1274),
        HostPinPressure::Idle
    );
    assert_eq!(
        host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 318, 1274),
        HostPinPressure::Idle
    );
    // Crossing 25% under wide concurrency (319 / 1,274) or 50% at any lane
    // count (637 / 1,274) steps up to Paced (single-slab serialized + yield).
    assert_eq!(
        host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 319, 1274),
        HostPinPressure::Paced
    );
    assert_eq!(host_pin_pressure(1, 637, 1274), HostPinPressure::Paced);
    assert_eq!(
        host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 955, 1274),
        HostPinPressure::Paced
    );
    // Crossing 75% (956 / 1,274) or zero device capacity escalates to Critical.
    assert_eq!(host_pin_pressure(1, 956, 1274), HostPinPressure::Critical);
    assert_eq!(host_pin_pressure(1, 0, 0), HostPinPressure::Critical);

    // Scoped hot->overflow demotion uses `OverflowBitset::count_first(device_rows)`
    // so early demotions keep Idle, >=50% enters Paced, and >=75% enters Critical.
    let mut bits = OverflowBitset::new(200);
    for i in 0..63usize {
        bit_set(bits.words_mut(), i);
    }
    // Host-row bits beyond `device_rows` must not count toward device-overflow fill.
    for i in 128..190usize {
        bit_set(bits.words_mut(), i);
    }
    assert_eq!(bits.count_first(128), 63);
    assert_eq!(
        host_pin_pressure(0, bits.count_first(128), 128),
        HostPinPressure::Idle,
        "63/128 (<50%) device overflow rows stays Idle"
    );
    assert_eq!(
        host_pin_pressure(0, bits.count_first(128).saturating_add(1), 128),
        HostPinPressure::Paced,
        "demoting the 64th row (50% of 128 device overflow rows) enters Paced"
    );
    assert_eq!(
        host_pin_pressure(0, 96, 128),
        HostPinPressure::Critical,
        "96/128 (75%) device overflow rows escalates to Critical"
    );
    assert_eq!(bits.count_first(70), 63);
    assert_eq!(
        host_pin_pressure(0, bits.count_first(0).saturating_add(1), 0),
        HostPinPressure::Critical
    );
}

#[test]
fn host_pin_pace_gate_pauses_active_honors_grace_wakes_urgent_and_cancels() {
    // Fresh gate proceeds immediately without delay.
    let idle_gate = HostPinPaceGate::new();
    assert!(idle_gate.wait_until_permitted(|| false));

    // Active serving blocks until leave_active + idle_grace expires.
    let grace_gate = Arc::new(HostPinPaceGate::new());
    grace_gate.enter_active();
    let entered = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let g1 = Arc::clone(&grace_gate);
    let e1 = Arc::clone(&entered);
    let f1 = Arc::clone(&finished);
    let t1 = std::thread::spawn(move || {
        e1.store(true, Ordering::Release);
        let ok = g1.wait_until_permitted(|| false);
        f1.store(true, Ordering::Release);
        ok
    });
    while !entered.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(30));
    assert!(!finished.load(Ordering::Acquire));
    let released = Instant::now();
    grace_gate.leave_active(Duration::from_millis(60));
    assert!(t1.join().unwrap());
    assert!(released.elapsed() >= Duration::from_millis(45));

    // mark_urgent wakes immediately even while an active rank remains.
    let urgent_gate = Arc::new(HostPinPaceGate::new());
    urgent_gate.enter_active();
    urgent_gate.extend_grace(Duration::from_secs(30));
    let g2 = Arc::clone(&urgent_gate);
    let t2 = std::thread::spawn(move || g2.wait_until_permitted(|| false));
    std::thread::sleep(Duration::from_millis(20));
    urgent_gate.mark_urgent();
    assert!(t2.join().unwrap());

    // Cancellation returns false while paused without waiting for idle.
    let cancel_gate = Arc::new(HostPinPaceGate::new());
    cancel_gate.enter_active();
    let cancelled = Arc::new(AtomicBool::new(false));
    let g3 = Arc::clone(&cancel_gate);
    let c3 = Arc::clone(&cancelled);
    let t3 = std::thread::spawn(move || g3.wait_until_permitted(|| c3.load(Ordering::Acquire)));
    std::thread::sleep(Duration::from_millis(20));
    cancelled.store(true, Ordering::Release);
    cancel_gate.notify_all();
    assert!(!t3.join().unwrap());

    // HostPinJob pauses across slabs while active and completes on mark_urgent.
    const ROW: u64 = 4096;
    let job_gate = Arc::new(HostPinPaceGate::new());
    job_gate.enter_active();
    let slot = Arc::new(Mutex::new(PinSlot {
        alive: true,
        pending: None,
        in_progress: Vec::new(),
        landed: None,
    }));
    let job = HostPinJob {
        slot: Arc::clone(&slot),
        rows: 8,
        row_bytes: ROW,
        bytes: (8 * ROW) as usize,
        slab_stride: None,
        context: 0,
        rank: 0,
    };
    let regs = Arc::new(AtomicU64::new(0));
    let g4 = Arc::clone(&job_gate);
    let r4 = Arc::clone(&regs);
    let t4 = std::thread::spawn(move || {
        let roomy = || ember_core::engram::resident::HostMemory {
            available: Some(64 << 30),
            cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
            lock_limit: None,
            locked_vm: None,
        };
        job.run_with_slab_target_and_register_gated(
            || true,
            roomy,
            4 * ROW,
            Some(&g4),
            |prepared| {
                r4.fetch_add(1, Ordering::AcqRel);
                prepared.register_mapped()
            },
        );
    });
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(regs.load(Ordering::Acquire), 0);
    job_gate.mark_urgent();
    t4.join().unwrap();
    assert_eq!(regs.load(Ordering::Acquire), 2);
    let landed = slot.lock().unwrap().landed.take().expect("landed");
    assert!(landed.pinned.is_ok());
}

#[test]
fn host_pin_pace_gate_serializes_unurgent_slabs_and_prevents_multi_rank_convoy() {
    const ROW: u64 = 4096;
    let gate = Arc::new(HostPinPaceGate::new());
    let regs = Arc::new(AtomicU64::new(0));
    let concurrent_regs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let max_unurgent_concurrent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let first_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release_first = Arc::new((Mutex::new(false), Condvar::new()));
    let mut slots = Vec::new();
    let mut handles = Vec::new();

    for rank in 0..4usize {
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        slots.push(Arc::clone(&slot));
        let job = HostPinJob {
            slot,
            rows: 8,
            row_bytes: ROW,
            bytes: (8 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank,
        };
        let g = Arc::clone(&gate);
        let regs_c = Arc::clone(&regs);
        let conc_c = Arc::clone(&concurrent_regs);
        let max_c = Arc::clone(&max_unurgent_concurrent);
        let fe = Arc::clone(&first_entered);
        let rf = Arc::clone(&release_first);
        handles.push(std::thread::spawn(move || {
            let roomy = || ember_core::engram::resident::HostMemory {
                available: Some(64 << 30),
                cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
                lock_limit: None,
                locked_vm: None,
            };
            job.run_with_slab_target_and_register_gated(
                || true,
                roomy,
                4 * ROW,
                Some(&g),
                |prepared| {
                    let cur = conc_c.fetch_add(1, Ordering::AcqRel) + 1;
                    max_c.fetch_max(cur, Ordering::AcqRel);
                    let n = regs_c.fetch_add(1, Ordering::AcqRel) + 1;
                    if n == 1 {
                        {
                            let (mu, cv) = &*fe;
                            *mu.lock().unwrap() = true;
                            cv.notify_all();
                        }
                        let (mu, cv) = &*rf;
                        let mut released = mu.lock().unwrap();
                        while !*released {
                            released = cv.wait(released).unwrap();
                        }
                    }
                    let res = prepared.register_mapped();
                    conc_c.fetch_sub(1, Ordering::AcqRel);
                    res
                },
            );
        }));
    }

    // Wait until exactly one rank enters registration.
    {
        let (mu, cv) = &*first_entered;
        let mut started = mu.lock().unwrap();
        while !*started {
            started = cv.wait(started).unwrap();
        }
    }
    // Give sibling ranks plenty of time to race the gate while rank 0 is mid-slab.
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(
        regs.load(Ordering::Acquire),
        1,
        "sibling ranks must not enter registration while one un-urgent slab is in flight"
    );
    assert_eq!(max_unurgent_concurrent.load(Ordering::Acquire), 1);

    // A serving burst arrives while the single in-flight slab finishes.
    gate.enter_active();
    {
        let (mu, cv) = &*release_first;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(
        regs.load(Ordering::Acquire),
        1,
        "no sibling rank may convoy into registration after enter_active() fires"
    );

    // Marking urgent unblocks all 4 ranks to finish all 8 slabs cleanly.
    gate.mark_urgent();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(regs.load(Ordering::Acquire), 8);
    for slot in slots {
        let landed = slot.lock().unwrap().landed.take().expect("landed");
        assert!(landed.pinned.is_ok());
    }
}

#[test]
fn host_pin_paced_mode_makes_serialized_yielded_progress_during_active_serving() {
    const ROW: u64 = 4096;
    let gate = Arc::new(HostPinPaceGate::with_paced_cooldown(Duration::from_millis(
        20,
    )));
    gate.enter_active();

    let regs = Arc::new(AtomicU64::new(0));
    let concurrent_regs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let max_concurrent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut slots = Vec::new();
    let mut handles = Vec::new();

    for rank in 0..4usize {
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        slots.push(Arc::clone(&slot));
        let job = HostPinJob {
            slot,
            rows: 4,
            row_bytes: ROW,
            bytes: (4 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank,
        };
        let g = Arc::clone(&gate);
        let regs_c = Arc::clone(&regs);
        let conc_c = Arc::clone(&concurrent_regs);
        let max_c = Arc::clone(&max_concurrent);
        handles.push(std::thread::spawn(move || {
            let roomy = || ember_core::engram::resident::HostMemory {
                available: Some(64 << 30),
                cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
                lock_limit: None,
                locked_vm: None,
            };
            job.run_with_slab_target_and_register_gated(
                || true,
                roomy,
                4 * ROW,
                Some(&g),
                |prepared| {
                    let cur = conc_c.fetch_add(1, Ordering::AcqRel) + 1;
                    max_c.fetch_max(cur, Ordering::AcqRel);
                    std::thread::sleep(Duration::from_millis(5));
                    regs_c.fetch_add(1, Ordering::AcqRel);
                    let res = prepared.register_mapped();
                    conc_c.fetch_sub(1, Ordering::AcqRel);
                    res
                },
            );
        }));
    }

    // While Idle + active serving, zero slabs may prepare or register.
    std::thread::sleep(Duration::from_millis(35));
    assert_eq!(regs.load(Ordering::Acquire), 0);

    // Escalating to Paced unblocks forward progress during active serving
    // while strictly serializing to 1 slab across all 4 ranks with cooldown.
    let started = Instant::now();
    gate.raise_pressure(HostPinPressure::Paced);
    for h in handles {
        h.join().unwrap();
    }
    let elapsed = started.elapsed();
    assert_eq!(regs.load(Ordering::Acquire), 4);
    assert_eq!(
        max_concurrent.load(Ordering::Acquire),
        1,
        "Paced mode must serialize slab prep/register to 1 rank at a time"
    );
    // 4 ranks x (prep + reg) = 8 serialized permits with >= 7 inter-permit
    // 20 ms cooldown intervals (at least 100 ms total, zero 4-rank burst).
    assert!(
        elapsed >= Duration::from_millis(100),
        "Paced mode must pace inter-slab cooldown while active (took {elapsed:?})"
    );
    for slot in slots {
        let landed = slot.lock().unwrap().landed.take().expect("landed");
        assert!(landed.pinned.is_ok());
    }
}
