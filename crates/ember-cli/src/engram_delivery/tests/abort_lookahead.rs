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
        let mut delivery = MailboxDelivery::empty_for_test();
        delivery.catalog = lookahead_catalog();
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
        let slot = Arc::new(PrefetchSlot::new(setup.prefetch.as_ptr() as usize));
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let (tx, rx) = job_channel(STAGING_FRAMES);
        let worker_cancel_generation = Arc::clone(&cancel_generation);
        let source =
            ember_core::engram::RowSource::ram(1, 1000, 8, 2, plane(1000, 8), plane(1000, 2))
                .unwrap();
        let worker = thread::spawn(move || {
            worker_loop(
                source,
                setup,
                rx,
                worker_cancel_generation,
                Arc::new(AtomicBool::new(false)),
            )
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
            prefetch_plane: None,
            sender: Some(tx),
            worker: Some(worker),
            cancel_generation: Arc::clone(&cancel_generation),
            error: Arc::clone(&errors),
            stats,
            ring_consumed: consumed,
            prefetch: Arc::clone(&slot),
        });
        let sync: std::rc::Rc<dyn Fn(u64)> = {
            let state = std::rc::Rc::clone(&delivery.state);
            let flags = Arc::clone(&flags);
            std::rc::Rc::new(move |_stream| {
                wait_armed_frames(&state.borrow(), &flags);
            })
        };
        let words = || std::iter::once((0, Arc::clone(&cancel_generation), Arc::clone(&slot)));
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
        cancel_jobs(&self.cancel_generation, &self.slot, stop);
    }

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
    // The abort still ended the successor's ring wait.
    assert_eq!(take_failure(&table.errors, 1), Some(Failure::Cancelled));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_stop_cancels_a_deferred_gather_queued_behind_a_ring_wait() {
    let mut table = OneTable::new();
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

#[cfg(not(feature = "cuda"))]
#[test]
fn mailbox_first_deferred_job_after_normal_abort() {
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
