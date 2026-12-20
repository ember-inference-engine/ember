//! The deferred completion guard against a failing table.
//!
//! `complete_prefetch_with` must leave every table's [`PrefetchSlot`] free
//! for the next generation when a worker reports a failure on any table.
//! These tests drive the production completion with two real slots; only the
//! per-table HtoD enqueue is injected, as in the CPU success-path test.

use super::*;

fn geometry() -> MailboxGeometry {
    MailboxGeometry::checked(1, 8, 2, 8, 2, 0x2000, 0x3000, 0x4000, 2).expect("geometry")
}

/// A table harness for the deferred completion path. It has no sender or
/// worker, so the test publishes each gather itself. The returned buffer
/// backs the slot's `buffer` pointer and must outlive the delivery.
fn completion_table(layer: u32) -> (MailboxTable, Arc<PrefetchSlot>, Vec<u8>) {
    let geometry = geometry();
    let mut buffer = vec![0u8; geometry.staging_bytes];
    let slot = Arc::new(PrefetchSlot::new(buffer.as_mut_ptr() as usize));
    let staging: [ember_cuda::Pinned; STAGING_FRAMES] = std::array::from_fn(|_| {
        ember_cuda::Pinned::new(geometry.staging_bytes).expect("staging plane")
    });
    let staging_ptrs = Arc::new([
        AtomicUsize::new(staging[0].as_ptr() as usize),
        AtomicUsize::new(staging[1].as_ptr() as usize),
    ]);
    let prefetch_cancel = Arc::clone(&slot.cancel);
    let table = MailboxTable {
        layer,
        geometry,
        ring: 0,
        stream: 0,
        event: 0,
        staging_flag: std::array::from_fn(|_| {
            ember_cuda::Pinned::new_mapped(4).expect("staging flag")
        }),
        staging_flag_dev: [0; STAGING_FRAMES],
        staging,
        staging_ptrs,
        sender: None,
        worker: None,
        prefetch_sender: None,
        prefetch_worker: None,
        cancel_generation: Arc::new(AtomicU64::new(0)),
        prefetch_cancel,
        error: Arc::new(ErrorSlots::new()),
        stats: Arc::new(std::array::from_fn(|_| Stats::default())),
        ring_consumed: Arc::new(AtomicU64::new(0)),
        prefetch_pool: vec![PrefetchBuffer {
            slot: Arc::clone(&slot),
            backing: PrefetchBacking::External,
        }],
        prefetch_max_slots: 1,
    };
    (table, slot, buffer)
}

/// A delivery with two completion-only tables and the slots it armed.
fn two_table_completion() -> (MailboxDelivery, Vec<Arc<PrefetchSlot>>, Vec<Vec<u8>>) {
    let mut delivery = MailboxDelivery::empty_for_test();
    let mut buffers = Vec::new();
    let mut slots = Vec::new();
    for layer in 1..=2 {
        let (table, slot, buffer) = completion_table(layer);
        buffers.push(buffer);
        slots.push(slot);
        delivery.tables.push(table);
    }
    (delivery, slots, buffers)
}

/// Arm every table for `generation` and publish one gather per table;
/// indices in `failures` publish a gather failure instead.
fn prefetch_pending(
    slots: &[Arc<PrefetchSlot>],
    generation: u64,
    failures: &[usize],
) -> PendingPrefetch {
    for slot in slots {
        assert!(slot.arm(generation), "generation {generation} arm");
    }
    let pending = PendingPrefetch {
        generation,
        tokens: 1,
        live_tokens: 1,
        rows: vec![1; slots.len()],
        tables: slots
            .iter()
            .enumerate()
            .map(|(index, slot)| (index as u32 + 1, 0, Arc::clone(slot)))
            .collect(),
        window: None,
        cp_shard: None,
        consumed_tokens: 0,
        settled: false,
    };
    for (index, slot) in slots.iter().enumerate() {
        slot.publish(PrearmDone {
            generation,
            rows: 1,
            failure: failures
                .contains(&index)
                .then(|| Failure::Gather(format!("layer {}", index + 1))),
            gather_ns: 1,
            gather_start_ns: 1,
            gather_end_ns: 2,
        });
    }
    pending
}

/// Complete one request after a failure: both tables must arm, both gathers
/// must be consumed and both HtoDs enqueued.
fn next_prefetch_request_completes(
    delivery: &mut MailboxDelivery,
    slots: &[Arc<PrefetchSlot>],
    generation: u64,
) {
    let pending = prefetch_pending(slots, generation, &[]);
    let mut enqueued = Vec::new();
    delivery
        .complete_prefetch_with(
            "prefill",
            1,
            pending,
            |table, _generation, _frame, _consumer, rows| {
                assert_eq!(rows, 1);
                enqueued.push(table.layer);
                Ok(())
            },
        )
        .expect("the next request completes");
    assert_eq!(enqueued, vec![1, 2], "both tables enqueue their HtoD");
    // The caller's `finish` consumes the ticket; the test does not launch a
    // graph, so clear the arm it leaves here.
    delivery.state.borrow_mut().tickets.clear();
    for (index, slot) in slots.iter().enumerate() {
        assert!(
            !slot.is_armed(),
            "layer {} stays free after success",
            index + 1
        );
    }
}

#[test]
fn completion_rejects_a_foreign_pool_with_identical_layer_and_slot_numbers() {
    let (mut delivery, local, _local_buffers) = two_table_completion();
    let (_other, foreign, _foreign_buffers) = two_table_completion();
    let pending = prefetch_pending(&foreign, 1, &[]);
    let error = delivery
        .complete_prefetch_with("prefill", 1, pending, |_, _, _, _, _| {
            panic!("foreign buffers must never reach upload")
        })
        .expect_err("layer and index alone do not identify the gathered plane");
    assert!(error.to_string().contains("another delivery"));
    assert!(foreign.iter().all(|slot| !slot.is_armed()));
    next_prefetch_request_completes(&mut delivery, &local, 2);
}

#[test]
fn sliced_completion_checks_table_count_before_reading_rows() {
    let (mut delivery, _, _buffers) = two_table_completion();
    let mut pending = PendingPrefetch::for_window_test(2, 2, &[10, 11], 0, 2);
    let error = delivery
        .complete_prefetch_prefix_slice_with("prefill", 1, 1, &mut pending, 1, |_, _, _, _, _| {
            panic!("a missing table cannot supply a prefix")
        })
        .expect_err("prefix table mismatch");
    assert!(error.to_string().contains("0 table(s) for 2 table(s)"));
    pending.consumed_tokens = 1;
    let error = delivery
        .complete_prefetch_tail_with("prefill", 2, 1, pending, |_, _, _, _, _| {
            panic!("a missing table cannot supply a tail")
        })
        .expect_err("tail table mismatch");
    assert!(error.to_string().contains("0 table(s) for 2 table(s)"));
}

/// The first table's gather failure used to empty the pending guard before
/// the wait, so the second table stayed armed and the next generation could
/// not claim it (tp4's two-table witness).
#[test]
fn a_failed_first_table_leaves_both_prefetch_slots_free_for_the_next_request() {
    let (mut delivery, slots, _buffers) = two_table_completion();
    let pending = prefetch_pending(&slots, 1, &[0]);
    let error = delivery
        .complete_prefetch_with(
            "prefill",
            1,
            pending,
            |_table, _generation, _frame, _consumer, _rows| {
                panic!("a failed first table must not enqueue")
            },
        )
        .expect_err("table 1 reports its gather failure");
    let message = format!("{error:#}");
    assert!(message.contains("Engram layer 1"), "{message}");
    for (index, slot) in slots.iter().enumerate() {
        assert!(
            !slot.is_armed(),
            "layer {} stayed armed after the failed request",
            index + 1
        );
    }
    next_prefetch_request_completes(&mut delivery, &slots, 2);
}

/// A failure on the last table still leaves every slot free for the next
/// generation; the guard must survive the earlier tables' successful waits
/// as well as its own failure.
#[test]
fn a_failed_last_table_leaves_both_prefetch_slots_free_for_the_next_request() {
    let (mut delivery, slots, _buffers) = two_table_completion();
    let pending = prefetch_pending(&slots, 1, &[1]);
    let error = delivery
        .complete_prefetch_with(
            "prefill",
            1,
            pending,
            |_table, _generation, _frame, _consumer, _rows| {
                panic!("a failed last table must not enqueue")
            },
        )
        .expect_err("table 2 reports its gather failure");
    let message = format!("{error:#}");
    assert!(message.contains("Engram layer 2"), "{message}");
    for (index, slot) in slots.iter().enumerate() {
        assert!(
            !slot.is_armed(),
            "layer {} stayed armed after the failed request",
            index + 1
        );
    }
    next_prefetch_request_completes(&mut delivery, &slots, 2);
}

/// Both workers can fail in the same window. The completion stops at the
/// first failure, and the guard must abandon the other table's published
/// failure so the next generation still arms both.
#[test]
fn both_tables_failing_leaves_both_prefetch_slots_free_for_the_next_request() {
    let (mut delivery, slots, _buffers) = two_table_completion();
    let pending = prefetch_pending(&slots, 1, &[0, 1]);
    let error = delivery
        .complete_prefetch_with(
            "prefill",
            1,
            pending,
            |_table, _generation, _frame, _consumer, _rows| {
                panic!("a failed table must not enqueue")
            },
        )
        .expect_err("both tables report a gather failure");
    let message = format!("{error:#}");
    assert!(message.contains("Engram layer 1"), "{message}");
    for (index, slot) in slots.iter().enumerate() {
        assert!(
            !slot.is_armed(),
            "layer {} stayed armed after the failed request",
            index + 1
        );
    }
    next_prefetch_request_completes(&mut delivery, &slots, 2);
}

/// When `MailboxTable` owns a CUDA-pinned `prefetch_plane`, completing a
/// deferred gather swaps it with the idle `staging[frame]` allocation in O(1)
/// instead of copying bytes, updating both atomic pointer tables for the next
/// round.
#[test]
fn complete_prefetch_swaps_pinned_plane_without_copy() {
    let geometry = geometry();
    let staging: [ember_cuda::Pinned; STAGING_FRAMES] = std::array::from_fn(|_| {
        ember_cuda::Pinned::new(geometry.staging_bytes).expect("staging plane")
    });
    let mut prefetch_plane =
        ember_cuda::Pinned::new(geometry.staging_bytes).expect("prefetch plane");
    let orig_staging0 = staging[0].as_ptr() as usize;
    let orig_prefetch = prefetch_plane.as_ptr() as usize;
    assert_ne!(orig_staging0, orig_prefetch);
    // SAFETY: `prefetch_plane` owns `geometry.staging_bytes` writable bytes.
    unsafe {
        std::ptr::write_bytes(prefetch_plane.as_mut_ptr(), 0x5Au8, geometry.staging_bytes);
    }
    let staging_ptrs = Arc::new([
        AtomicUsize::new(staging[0].as_ptr() as usize),
        AtomicUsize::new(staging[1].as_ptr() as usize),
    ]);
    let slot = Arc::new(PrefetchSlot::new(orig_prefetch));
    let prefetch_cancel = Arc::clone(&slot.cancel);
    let mut delivery = MailboxDelivery::empty_for_test();
    delivery.tables.push(MailboxTable {
        layer: 1,
        geometry,
        ring: 0,
        stream: 0,
        event: 0,
        staging_flag: std::array::from_fn(|_| {
            ember_cuda::Pinned::new_mapped(4).expect("staging flag")
        }),
        staging_flag_dev: [0; STAGING_FRAMES],
        staging,
        staging_ptrs: Arc::clone(&staging_ptrs),
        sender: None,
        worker: None,
        prefetch_sender: None,
        prefetch_worker: None,
        cancel_generation: Arc::new(AtomicU64::new(0)),
        prefetch_cancel,
        error: Arc::new(ErrorSlots::new()),
        stats: Arc::new(std::array::from_fn(|_| Stats::default())),
        ring_consumed: Arc::new(AtomicU64::new(0)),
        prefetch_pool: vec![PrefetchBuffer {
            slot: Arc::clone(&slot),
            backing: PrefetchBacking::Pinned(prefetch_plane),
        }],
        prefetch_max_slots: 1,
    });

    let pending = prefetch_pending(std::slice::from_ref(&slot), 1, &[]);
    let mut seen_ptr = 0usize;
    let mut seen_first_byte = 0u8;
    delivery
        .complete_prefetch_with("prefill", 1, pending, |table, _, frame, _, _| {
            seen_ptr = table.staging[frame].as_ptr() as usize;
            // SAFETY: `staging[frame]` is `geometry.staging_bytes >= 1` bytes.
            seen_first_byte = unsafe { *table.staging[frame].as_ptr() };
            Ok(())
        })
        .expect("zero-copy swap completes");
    assert_eq!(
        seen_ptr, orig_prefetch,
        "staging[0] took ownership of prefetch_plane"
    );
    assert_eq!(
        seen_first_byte, 0x5A,
        "swapped plane carries gathered bytes"
    );
    assert_eq!(staging_ptrs[0].load(Ordering::Acquire), orig_prefetch);
    assert_eq!(slot.buffer.load(Ordering::Acquire), orig_staging0);
}
