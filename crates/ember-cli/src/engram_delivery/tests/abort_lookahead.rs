//! An abort against a chunk-stepped joiner's deferred gather (#998).
//!
//! The order a world abort took: a lone lane's staged successor arms its
//! captured mailbox job, whose worker waits on the ring for a graph that has
//! not launched; a joiner admitted at the next boundary sends its deferred
//! gather to the same worker, behind that wait; the boundary then fences the
//! successor, and its guard's `abort` moved the one cancellation word both
//! jobs were stamped with. The joiner's next rung read `mailbox delivery
//! cancelled` and failed the wave. Split from `tests` to keep
//! `engram_delivery.rs` under the source-size limit.

use super::*;

/// One real table and its worker over CPU stand-ins. The ring, flags and
/// frames the worker writes through are owned here and declared after the
/// delivery, so the worker is joined before they are freed.
///
/// The delivery's two abort actions are the production [`abort_action`] over
/// this table's words; only the transfer-stream sync is a stand-in. It waits,
/// as `cuStreamSynchronize` does, until the worker has signalled every armed
/// captured frame: the queued HtoD of such a frame waits on that flag.
pub(super) struct OneTable {
    pub(super) delivery: MailboxDelivery,
    pub(super) slot: Arc<PrefetchSlot>,
    pub(super) cancel_generation: Arc<AtomicU64>,
    pub(super) errors: Arc<ErrorSlots>,
    expire_ring_generation: Arc<AtomicU64>,
    _ring: Vec<i64>,
    pub(super) flags: Arc<[std::sync::atomic::AtomicU32; STAGING_FRAMES]>,
    _frames: Box<[Vec<u8>; STAGING_FRAMES]>,
}

impl OneTable {
    pub(super) fn new() -> Self {
        Self::with_options(true, None)
    }

    #[cfg(not(feature = "cuda"))]
    fn new_shared_worker() -> Self {
        Self::with_options(false, None)
    }

    fn with_options(
        dedicated_prefetch: bool,
        before_gather: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        let mut delivery = MailboxDelivery::empty_for_test();
        delivery.catalog = Arc::new(lookahead_catalog());
        let geometry = small_geometry(DSV41_HEADS, DSV41_HEADS);
        let mut ring = vec![0; DSV41_HEADS + 1];
        let (flags, frames) = frames(&geometry);
        let (mut flags, mut frames) = (Arc::new(flags), Box::new(frames));
        let (mut setup, consumed, errors, stats) = setup_frames(
            1,
            geometry,
            &mut ring,
            DSV41_HEADS,
            Arc::get_mut(&mut flags).expect("the flags are not shared yet"),
            &mut frames,
        );
        let expire_ring_generation = Arc::new(AtomicU64::new(0));
        setup.expire_ring_generation = Some(Arc::clone(&expire_ring_generation));
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let (tx, rx) = job_channel(STAGING_FRAMES);
        let worker_cancel_generation = Arc::clone(&cancel_generation);
        let source =
            ember_core::engram::RowSource::ram(1, 1000, 8, 2, plane(1000, 8), plane(1000, 2))
                .unwrap();
        let prefetch_cancel = Arc::new(AtomicU64::new(0));
        let (prefetch_pool, prefetch_max_slots, slot, prefetch_sender, prefetch_worker) =
            if dedicated_prefetch {
                let mut pool = Vec::with_capacity(PREFETCH_POOL_SLOTS);
                for _ in 0..PREFETCH_PINNED_SLOTS {
                    let plane_buf = ember_cuda::Pinned::new(geometry.staging_bytes).unwrap();
                    let slot = Arc::new(PrefetchSlot::with_cancel(
                        plane_buf.as_ptr() as usize,
                        Arc::clone(&prefetch_cancel),
                    ));
                    pool.push(PrefetchBuffer {
                        slot,
                        backing: PrefetchBacking::Pinned(plane_buf),
                    });
                }
                let first_slot = Arc::clone(&pool[0].slot);
                let (ptx, prx) = job_channel(PREFETCH_QUEUE_DEPTH);
                let prefetch_source = source.fork_readers().unwrap();
                let prefetch_setup = PrefetchWorkerSetup {
                    layer: 1,
                    geometry,
                    prefetch: Vec::new(),
                    gather: Arc::clone(&delivery.gather),
                    shared: None,
                    before_gather,
                };
                let leak = Arc::clone(&delivery.leak_row_sources);
                let pworker = thread::spawn(move || {
                    prefetch_worker_loop(prefetch_source, prefetch_setup, prx, leak)
                });
                setup.prefetch = Vec::new();
                (
                    pool,
                    PREFETCH_POOL_SLOTS,
                    first_slot,
                    Some(ptx),
                    Some(pworker),
                )
            } else {
                let slot = Arc::new(PrefetchSlot::with_cancel(
                    setup.prefetch.as_ptr() as usize,
                    Arc::clone(&prefetch_cancel),
                ));
                let pool = vec![PrefetchBuffer {
                    slot: Arc::clone(&slot),
                    backing: PrefetchBacking::External,
                }];
                (pool, 1, slot, None, None)
            };
        let leak = Arc::clone(&delivery.leak_row_sources);
        let worker = thread::spawn(move || {
            worker_loop(source, setup, rx, worker_cancel_generation, leak)
        });
        let staging: [ember_cuda::Pinned; STAGING_FRAMES] =
            std::array::from_fn(|_| ember_cuda::Pinned::new(geometry.staging_bytes).unwrap());
        let staging_ptrs = Arc::new([
            AtomicUsize::new(staging[0].as_ptr() as usize),
            AtomicUsize::new(staging[1].as_ptr() as usize),
        ]);
        delivery.tables.push(MailboxTable {
            layer: 1,
            geometry,
            ring: ring.as_ptr() as u64,
            stream: 0,
            event: 0,
            staging_flag: std::array::from_fn(|_| ember_cuda::Pinned::new_mapped(4).unwrap()),
            staging_flag_dev: [0; STAGING_FRAMES],
            staging,
            staging_ptrs,
            sender: Some(tx),
            worker: Some(worker),
            prefetch_sender,
            prefetch_worker,
            cancel_generation: Arc::clone(&cancel_generation),
            prefetch_cancel: Arc::clone(&prefetch_cancel),
            error: Arc::clone(&errors),
            stats,
            ring_consumed: consumed,
            prefetch_pool,
            prefetch_max_slots,
        });
        let sync: std::rc::Rc<dyn Fn(u64) -> bool> = {
            let state = std::rc::Rc::clone(&delivery.state);
            let flags = Arc::clone(&flags);
            std::rc::Rc::new(move |_stream| {
                wait_armed_frames(&state.borrow(), &flags);
                true
            })
        };
        let words = || {
            std::iter::once((
                0,
                Arc::clone(&cancel_generation),
                Arc::clone(&prefetch_cancel),
            ))
        };
        delivery.abort = abort_action(
            std::rc::Rc::clone(&delivery.state),
            std::rc::Rc::clone(&sync),
            words(),
            std::rc::Rc::clone(&delivery.unproven),
            true,
        );
        delivery.abort_stop = abort_action(
            std::rc::Rc::clone(&delivery.state),
            sync,
            words(),
            std::rc::Rc::clone(&delivery.unproven),
            false,
        );
        Self {
            delivery,
            slot,
            cancel_generation,
            errors,
            expire_ring_generation,
            _ring: ring,
            flags,
            _frames: frames,
        }
    }

    /// A device-wide synchronization (`cuMemHostAlloc`, `cuMemFreeHost`):
    /// the host waits until every stream has drained, including this table's
    /// transfer stream, whose head is the staging-flag wait of each armed
    /// captured frame ([`enqueue_frame_copy`]). If the stream depends on an
    /// unpublished sequence, only a ring timeout can break the cycle; advance
    /// that worker deadline and report the sequence that held up the host.
    pub(super) fn implicit_sync(&self) -> Option<i64> {
        let state = self.delivery.state.borrow();
        // Only the newest arm can still need a ring publication: arming it
        // waited for the previous generation to consume the shared word.
        // SAFETY: this table owns the ring for the worker's lifetime; the
        // graph stand-in publishes this same word atomically.
        let ring = unsafe { AtomicI64::from_ptr(self.delivery.tables[0].ring_flag()) };
        let parked = state.tickets.iter().find(|ticket| {
            !ticket.host_prefetch
                && Some(ticket.generation) == state.last_armed
                && self.flags[ticket.frame].load(Ordering::Acquire) != ticket.generation
                && ring.load(Ordering::Acquire) != ticket.sequence
        });
        if let Some(ticket) = parked {
            self.expire_ring_generation
                .store(u64::from(ticket.generation), Ordering::Release);
        }
        wait_armed_frames(&state, &self.flags);
        parked.map(|ticket| ticket.sequence)
    }

    /// A staged successor's captured mailbox job on frame 1 (the joiner's rung
    /// takes frame 0): the worker waits on the ring for `sequence`, which no
    /// graph publishes here.
    fn arm_unlaunched_successor(&self, sequence: i64) {
        self.delivery.tables[0]
            .sender
            .as_ref()
            .unwrap()
            .send(Job {
                sequence,
                rows: DSV41_HEADS,
                generation: 1,
                frame: 1,
                cancel_generation: self.cancel_generation.load(Ordering::Acquire),
                ids: None,
                prefetch: None,
                coalesce: CoalesceHint::Auto,
            })
            .unwrap();
    }

    /// The joiner's deferred gather for one token, queued behind any job
    /// already on the worker.
    pub(super) fn defer_gather(&mut self, token: u32) -> PendingPrefetch {
        self.delivery
            .prefetch_prefill_rows_deferred(1, 1, &[token], 0, 1)
            .unwrap()
            .unwrap()
    }

    /// The abort's per-table cancellation, in its normal or stop form.
    fn abort(&self, stop: bool) {
        cancel_jobs(&self.cancel_generation, &self.slot.cancel, stop);
    }

    /// The joiner's next rung: complete the gather into a frame. The HtoD is
    /// the injected no-op; the waits, failure check and ticket push are real.
    pub(super) fn complete(&mut self, pending: PendingPrefetch) -> Result<u32> {
        self.delivery
            .complete_prefetch_with("prefill16", 3, pending, |_, _, _, _, _| Ok(()))
    }
}

/// The transfer-stream stand-in: wait, as `cuStreamSynchronize` does, until
/// the worker has signalled every armed captured frame; the queued HtoD of
/// such a frame waits on that flag. The wall deadline diagnoses a hung worker.
fn wait_armed_frames(
    state: &TicketState,
    flags: &[std::sync::atomic::AtomicU32; STAGING_FRAMES],
) {
    let deadline = Instant::now() + MAILBOX_TIMEOUT;
    for ticket in state.tickets.iter().filter(|ticket| !ticket.host_prefetch) {
        while flags[ticket.frame].load(Ordering::Acquire) != ticket.generation {
            assert!(
                Instant::now() < deadline,
                "frame {} never signalled generation {}",
                ticket.frame, ticket.generation
            );
            thread::yield_now();
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_normal_abort_keeps_a_joiners_deferred_gather() {
    let mut table = OneTable::new();
    table.arm_unlaunched_successor(7);
    let pending = table.defer_gather(5);
    // The boundary fences the successor: its guard's normal abort.
    table.abort(false);
    let completed = table.complete(pending);
    assert!(
        completed.is_ok(),
        "the joiner's rung must not inherit the successor's abort: {:#}",
        completed.unwrap_err()
    );
    // The abort still ended the successor's ring wait on the separate decode
    // worker; await its staging-flag release before reading `table.errors`.
    table.await_signal(1, 1);
    assert_eq!(take_failure(&table.errors, 1), Some(Failure::Cancelled));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_stop_cancels_a_deferred_gather_queued_behind_a_ring_wait() {
    let mut table = OneTable::new_shared_worker();
    table.arm_unlaunched_successor(7);
    let pending = table.defer_gather(5);
    // The stop form also bounds the gather: the drain joins this worker.
    table.abort(true);
    let error = table.complete(pending).unwrap_err();
    assert!(
        format!("{error:#}").contains("mailbox delivery cancelled"),
        "{error:#}"
    );
    assert_eq!(take_failure(&table.errors, 1), Some(Failure::Cancelled));
}

/// With a dedicated off-decode prefetch worker, a deferred prefill lookahead
/// gather starts and completes immediately even while the decode mailbox worker
/// is parked waiting on an unpublished ring sequence.
#[cfg(not(feature = "cuda"))]
#[test]
fn deferred_gather_completes_while_decode_worker_is_parked_on_ring_wait() {
    let mut table = OneTable::new();
    table.arm_unlaunched_successor(7);
    let pending = table.defer_gather(5);
    let done = table
        .slot
        .wait(pending.generation)
        .expect("prefetch completes off the parked decode worker");
    assert_eq!(done.failure, None);
    assert_eq!(done.rows, DSV41_HEADS);
    drop(pending);
    // The decode worker stayed parked until cancelled, confirming the two
    // workers ran independently.
    assert!(table.errors.peek(1).is_none());
    table.abort(false);
    table.delivery.disarm_workers();
    assert_eq!(take_failure(&table.errors, 1), Some(Failure::Cancelled));
}

/// A slow deferred prefill lookahead gather in flight on the dedicated prefetch
/// worker must not head-of-line block a concurrent live decode mailbox job.
#[cfg(not(feature = "cuda"))]
#[test]
fn decode_job_completes_while_prefetch_worker_is_blocked_in_gather() {
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_entered = Arc::clone(&entered);
    let hook_release = Arc::clone(&release);
    let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        hook_entered.store(true, Ordering::Release);
        let (lock, cv) = &*hook_release;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
    });
    let mut table = OneTable::with_options(true, Some(hook));
    let pending = table.defer_gather(5);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !entered.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "prefetch worker never entered gather");
        thread::yield_now();
    }
    // Prefetch is deterministically paused mid-gather. Arm, publish, and drain
    // a live decode job on the table's mailbox worker — it must complete
    // immediately without waiting for the prefetch worker.
    let launch = table.arm_launch(11).expect("arm decode");
    let decode_ids: Vec<i64> = (0..DSV41_HEADS).map(|i| 10 + i as i64).collect();
    table._ring[..DSV41_HEADS].copy_from_slice(&decode_ids);
    table.publish(11);
    table.await_signal(launch.frame, launch.generation);
    table.delivery.finish().expect("decode finishes");
    drop(launch.guard);
    let ref_weights = reference_rows(&plane(1000, 8), 8, &decode_ids);
    let ref_scales = reference_rows(&plane(1000, 2), 2, &decode_ids);
    let geom = table.delivery.tables[0].geometry;
    assert_eq!(
        &table._frames[launch.frame][..geom.weight_bytes(DSV41_HEADS)],
        ref_weights.as_slice()
    );
    assert_eq!(
        &table._frames[launch.frame]
            [geom.scale_offset..geom.scale_offset + geom.scale_bytes(DSV41_HEADS)],
        ref_scales.as_slice()
    );
    // Release the paused prefetch worker and verify its prefill rows complete
    // cleanly too.
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    let expected_prefetch_ids = host_prefill_rows(
        &table.delivery.catalog,
        &table.delivery.catalog.tables[0],
        &[5],
        0,
        1,
    )
    .unwrap();
    let expected_w = reference_rows(&plane(1000, 8), 8, &expected_prefetch_ids);
    let expected_s = reference_rows(&plane(1000, 2), 2, &expected_prefetch_ids);
    let mut checked = false;
    table
        .delivery
        .complete_prefetch_with("prefill16", 12, pending, |tbl, _, frame, _, rows| {
            assert_eq!(rows, DSV41_HEADS);
            // SAFETY: `staging[frame]` owns `geometry.staging_bytes` readable bytes.
            let buf = unsafe {
                std::slice::from_raw_parts(tbl.staging[frame].as_ptr(), tbl.geometry.staging_bytes)
            };
            assert_eq!(&buf[..tbl.geometry.weight_bytes(rows)], expected_w.as_slice());
            assert_eq!(
                &buf[tbl.geometry.scale_offset
                    ..tbl.geometry.scale_offset + tbl.geometry.scale_bytes(rows)],
                expected_s.as_slice()
            );
            checked = true;
            Ok(())
        })
        .expect("prefetch completes");
    assert!(checked);
}

/// Dropping an in-flight `PendingPrefetch` clears `active_generation`, so the
/// prefetch worker aborts that stale gather early and immediately serves the
/// next joiner's window.
#[cfg(not(feature = "cuda"))]
#[test]
fn abandoned_deferred_gather_cancels_early_and_serves_next_window() {
    let calls = Arc::new(AtomicU64::new(0));
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_calls = Arc::clone(&calls);
    let hook_entered = Arc::clone(&entered);
    let hook_release = Arc::clone(&release);
    let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if hook_calls.fetch_add(1, Ordering::AcqRel) == 0 {
            hook_entered.store(true, Ordering::Release);
            let (lock, cv) = &*hook_release;
            let mut ready = lock.lock().unwrap();
            while !*ready {
                ready = cv.wait(ready).unwrap();
            }
        }
    });
    let mut table = OneTable::with_options(true, Some(hook));
    let abandoned = table.defer_gather(5);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !entered.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "first gather never entered");
        thread::yield_now();
    }
    // Abandon generation 1 while it is blocked in the hook, then immediately
    // arm generation 2 and release generation 1.
    drop(abandoned);
    let next = table.defer_gather(6);
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    table
        .complete(next)
        .expect("second window completes cleanly after first was abandoned");
}

/// A stop cancels an in-flight prefetch gather on the dedicated prefetch
/// worker and `join_at_stop` joins both the mailbox and prefetch workers.
#[cfg(not(feature = "cuda"))]
#[test]
fn stop_cancels_in_flight_prefetch_and_join_at_stop_drains_both_workers() {
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_entered = Arc::clone(&entered);
    let hook_release = Arc::clone(&release);
    let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        hook_entered.store(true, Ordering::Release);
        let (lock, cv) = &*hook_release;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
    });
    let mut table = OneTable::with_options(true, Some(hook));
    table.arm_unlaunched_successor(7);
    let pending = table.defer_gather(5);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !entered.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "prefetch worker never entered gather");
        thread::yield_now();
    }
    table.abort(true);
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    let error = table.complete(pending).unwrap_err();
    assert!(
        format!("{error:#}").contains("mailbox delivery cancelled"),
        "{error:#}"
    );
    table.delivery.join_at_stop();
    assert!(table.delivery.tables[0].worker.is_none());
    assert!(table.delivery.tables[0].prefetch_worker.is_none());
    assert_eq!(take_failure(&table.errors, 1), Some(Failure::Cancelled));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn ef885_first_deferred_job_after_normal_abort() {
    let mut table = OneTable::new();
    let pending = table.defer_gather(5);
    assert_eq!(table.slot.wait(pending.generation).unwrap().failure, None);
    drop(pending);
    // Both words have moved and nothing is enqueued: a job stamped after the
    // abort is served, in either form.
    table.abort(false);
    table.abort(true);
    let pending = table.defer_gather(6);
    assert_eq!(
        table.slot.wait(pending.generation).unwrap().failure,
        None,
        "a new request inherited the previous wave's cancellation"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn failed_abort_sync_quarantines_frames_and_prefetch_slots() {
    let mut table = OneTable::new();
    let pending = table.defer_gather(7);
    let delivery = &mut table.delivery;
    let syncs = std::rc::Rc::new(std::cell::Cell::new(0));
    let calls = std::rc::Rc::clone(&syncs);
    delivery.abort = abort_action(
        std::rc::Rc::clone(&delivery.state),
        std::rc::Rc::new(move |_| {
            calls.set(calls.get() + 1);
            false
        }),
        [(
            0,
            Arc::clone(&table.cancel_generation),
            Arc::clone(&table.slot.cancel),
        )],
        std::rc::Rc::clone(&delivery.unproven),
        true,
    );
    drop(delivery.arm_for_test("prefill"));
    assert!(delivery.staging_unproven());
    assert!(delivery.pending_graph_for_test().is_none());
    assert!(delivery
        .prefetch_prefill_rows_deferred(1, 1, &[8], 0, 1)
        .is_err());
    let error = table.complete(pending).unwrap_err();
    assert!(error.to_string().contains("transfer completion unproven"));
    table.delivery.abort();
    assert_eq!(
        syncs.get(),
        1,
        "an unproven stream must not be waited twice"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn pending_peer_copy_fault_retains_staging_without_resync() {
    // request_fault is process-wide. Isolate the real stop transition.
    const CHILD: &str = "EMBER_TEST_PEER_COPY_FAULT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
        return;
    }
    let world = crate::rank_group::RankWorld::new(vec![0]).unwrap();
    let mut table = OneTable::new();
    let guard = table.delivery.arm_for_test("prefill");
    let result: anyhow::Result<()> = world.gate().launch(
        0,
        ember_cuda::LaunchIdentity::new(1, 1, "prefill"),
        ember_cuda::BatchFingerprint::unshaped(),
        true,
        || {
            anyhow::ensure!(
                table.delivery.state.borrow().tickets.iter().all(|ticket| {
                    ticket.host_prefetch
                        || table.flags[ticket.frame].load(Ordering::Acquire) == ticket.generation
                }),
                "pending transfer"
            );
            Ok(())
        },
        || panic!("submitted with a live transfer"),
        || panic!("waited for an unsubmitted graph"),
    );
    assert!(result.unwrap_err().to_string().contains("pending transfer"));
    assert!(crate::serve::shutdown::faulted());
    // The normal sync action would wait for an unsignalled staging frame.
    table.delivery.abort();
    drop(guard);
    assert!(table.delivery.staging_unproven());
    assert!(table.delivery.pending_graph_for_test().is_none());
}

/// Concurrent chunk-stepped joiners claim distinct slots from the per-table
/// prefetch pool (`0..PREFETCH_PINNED_SLOTS` zero-copy pinned swaps, then lazy
/// pageable overflow up to `PREFETCH_POOL_SLOTS`), complete out of order with
/// bit-exact weight & scale planes, and release every slot cleanly.
#[cfg(not(feature = "cuda"))]
#[test]
fn concurrent_joiners_arm_full_pool_and_complete_out_of_order_bit_exact() {
    let mut table = OneTable::new();
    let orig_pinned_ptrs: Vec<usize> = table.delivery.tables[0]
        .prefetch_pool
        .iter()
        .map(|buf| buf.slot.buffer.load(Ordering::Acquire))
        .collect();
    assert_eq!(orig_pinned_ptrs.len(), PREFETCH_PINNED_SLOTS);

    let tokens: Vec<u32> = (10..10 + PREFETCH_POOL_SLOTS as u32).collect();
    let mut pendings: Vec<Option<PendingPrefetch>> = Vec::with_capacity(PREFETCH_POOL_SLOTS);
    for (idx, &tok) in tokens.iter().enumerate() {
        let pending = table
            .delivery
            .prefetch_prefill_rows_deferred(1, 1, &[tok], 0, 1)
            .unwrap()
            .unwrap_or_else(|| panic!("joiner {idx} must claim a prefetch pool slot"));
        assert_eq!(pending.tables[0].1, idx);
        pendings.push(Some(pending));
    }
    assert_eq!(
        table.delivery.tables[0].prefetch_pool.len(),
        PREFETCH_POOL_SLOTS
    );
    // Pool exhausted: an extra concurrent joiner degrades gracefully to None.
    assert!(
        table
            .delivery
            .prefetch_prefill_rows_deferred(1, 1, &[99], 0, 1)
            .unwrap()
            .is_none(),
        "overflow beyond PREFETCH_POOL_SLOTS must return Ok(None)"
    );

    let catalog = lookahead_catalog();
    let catalog_table = catalog.layer(1).unwrap();
    let w_plane = plane(1000, 8);
    let s_plane = plane(1000, 2);

    // Complete out of order, mixing pinned and pageable overflow slots.
    let order = [3usize, 0, 7, 1, 5, 2, 6, 4];
    for &idx in &order {
        let pending = pendings[idx].take().unwrap();
        let expected_ids = host_prefill_rows(&catalog, catalog_table, &[tokens[idx]], 0, 1)
            .expect("host_prefill_rows");
        let expected_w = reference_rows(&w_plane, 8, &expected_ids);
        let expected_s = reference_rows(&s_plane, 2, &expected_ids);
        let mut staged_ptr = 0usize;
        let mut staged_w = Vec::new();
        let mut staged_s = Vec::new();
        table
            .delivery
            .complete_prefetch_with("prefill16", idx as i64 + 1, pending, |tbl, _, frame, _, rows| {
                assert_eq!(rows, DSV41_HEADS);
                let ptr = tbl.staging[frame].as_ptr();
                staged_ptr = ptr as usize;
                let w_bytes = tbl.geometry.weight_bytes(rows);
                let s_bytes = tbl.geometry.scale_bytes(rows);
                // SAFETY: `staging[frame]` holds `staging_bytes` bytes with
                // `scale_offset >= w_bytes` and `scale_offset + s_bytes <= staging_bytes`.
                unsafe {
                    staged_w = std::slice::from_raw_parts(ptr, w_bytes).to_vec();
                    staged_s =
                        std::slice::from_raw_parts(ptr.add(tbl.geometry.scale_offset), s_bytes)
                            .to_vec();
                }
                Ok(())
            })
            .unwrap_or_else(|e| panic!("joiner {idx} completion failed: {e:#}"));
        assert_eq!(staged_w, expected_w, "joiner {idx} weight bytes mismatch");
        assert_eq!(staged_s, expected_s, "joiner {idx} scale bytes mismatch");
        if idx < PREFETCH_PINNED_SLOTS {
            assert_eq!(
                staged_ptr, orig_pinned_ptrs[idx],
                "pinned slot {idx} must O(1)-swap into staging[frame] without copying"
            );
        }
        table.delivery.state.borrow_mut().tickets.clear();
    }

    // All slots are free again; the next joiner reclaims pinned slot 0.
    let reused = table.defer_gather(42);
    assert_eq!(reused.tables[0].1, 0);
    table.complete(reused).unwrap();
}

/// Abandoning one concurrent joiner releases its pinned slot for immediate
/// reuse without growing pageable overflow or disturbing sibling joiners.
#[cfg(not(feature = "cuda"))]
#[test]
fn abandoning_one_concurrent_joiner_preserves_siblings_and_frees_slot() {
    let mut table = OneTable::new();
    let p0 = table.defer_gather(10);
    let p1 = table.defer_gather(11);
    let p2 = table.defer_gather(12);
    let p3 = table.defer_gather(13);
    assert_eq!(
        table.delivery.tables[0].prefetch_pool.len(),
        PREFETCH_PINNED_SLOTS
    );
    drop(p1);
    let replacement = table.defer_gather(21);
    assert_eq!(
        replacement.tables[0].1, 1,
        "abandoned pinned slot 1 must be reclaimed before growing pageable overflow"
    );
    assert_eq!(
        table.delivery.tables[0].prefetch_pool.len(),
        PREFETCH_PINNED_SLOTS
    );
    for pending in [p0, p2, p3, replacement] {
        table.complete(pending).unwrap();
        table.delivery.state.borrow_mut().tickets.clear();
    }
}

/// A stop abort cancels every concurrently armed slot in the prefetch pool
/// atomically through the table's shared `prefetch_cancel` word.
#[cfg(not(feature = "cuda"))]
#[test]
fn stop_abort_cancels_every_concurrent_prefetch_slot_in_pool() {
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_entered = Arc::clone(&entered);
    let hook_release = Arc::clone(&release);
    let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        hook_entered.store(true, Ordering::Release);
        let (lock, cv) = &*hook_release;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
    });
    let mut table = OneTable::with_options(true, Some(hook));
    let pendings: Vec<PendingPrefetch> = (0..5).map(|i| table.defer_gather(10 + i)).collect();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !entered.load(Ordering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "prefetch worker never entered first gather"
        );
        thread::yield_now();
    }
    // Stop abort moves the shared prefetch_cancel word once; release the hook
    // so every armed slot (pinned + pageable overflow) observes cancellation.
    table.abort(true);
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    for (idx, pending) in pendings.into_iter().enumerate() {
        let err = table.complete(pending).unwrap_err();
        assert!(
            format!("{err:#}").contains("mailbox delivery cancelled"),
            "slot {idx} must observe stop cancellation: {err:#}"
        );
    }
    table.delivery.disarm_workers();
}

/// Legacy single-worker CPU harnesses (no dedicated prefetch worker) keep a
/// 1-slot cap because they share `WorkerSetup::prefetch`.
#[cfg(not(feature = "cuda"))]
#[test]
fn legacy_shared_worker_stays_single_slot() {
    let mut table = OneTable::new_shared_worker();
    let p0 = table.defer_gather(5);
    assert!(
        table
            .delivery
            .prefetch_prefill_rows_deferred(1, 1, &[6], 0, 1)
            .unwrap()
            .is_none(),
        "shared worker must cap at 1 deferred prefetch slot"
    );
    table.complete(p0).unwrap();
}
