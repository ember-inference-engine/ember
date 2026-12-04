//! Thread-scoped allocation counting for CPU harnesses.
//!
//! [`count_allocations`] counts this thread's successful `alloc`, `alloc_zeroed`
//! and `realloc` calls (`allocations`) and their requested bytes (`bytes`).
//! Counting is off unless a probe is open; the closed path is one const TLS
//! cell access per allocation. A timing arm runs outside the probe, so the
//! probe's bookkeeping is not inside a measured interval.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// Allocator traffic observed by one probe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AllocationCount {
    pub allocations: u64,
    pub bytes: u64,
}

thread_local! {
    static COUNTER: Cell<Option<AllocationCount>> = const { Cell::new(None) };
}

struct ProbeAllocator;

// SAFETY: every method forwards its caller's pointer/layout contract to the
// same `System` implementation; the counter is thread-local test
// instrumentation and `try_with` skips it during TLS teardown.
unsafe impl GlobalAlloc for ProbeAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc(layout);
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc_zeroed(layout);
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_pointer = System.realloc(pointer, layout, new_size);
        if !new_pointer.is_null() {
            record(new_size);
        }
        new_pointer
    }
}

#[global_allocator]
static ALLOCATOR: ProbeAllocator = ProbeAllocator;

#[inline]
fn record(size: usize) {
    let bytes = u64::try_from(size).unwrap_or(u64::MAX);
    let _ = COUNTER.try_with(|counter| {
        if let Some(mut count) = counter.get() {
            count.allocations = count.allocations.saturating_add(1);
            count.bytes = count.bytes.saturating_add(bytes);
            counter.set(Some(count));
        }
    });
}

struct Guard;

impl Guard {
    fn finish(self) -> AllocationCount {
        COUNTER
            .with(|counter| counter.replace(None))
            .unwrap_or_default()
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        COUNTER.with(|counter| counter.set(None));
    }
}

/// Count the allocation traffic of `body` on the calling thread.
///
/// Only this thread is counted; work spawned elsewhere is excluded. A probe is
/// per thread and cannot be nested. The guard clears the counter if `body`
/// unwinds.
pub(crate) fn count_allocations<R>(body: impl FnOnce() -> R) -> (AllocationCount, R) {
    assert!(
        COUNTER.with(Cell::get).is_none(),
        "count_allocations cannot be nested on one thread"
    );
    COUNTER.with(|counter| counter.set(Some(AllocationCount::default())));
    let guard = Guard;
    let result = body();
    (guard.finish(), result)
}
