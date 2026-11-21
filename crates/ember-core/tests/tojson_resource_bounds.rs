//! A hostile `tojson(indent=...)` must be refused before it
//! can allocate the indentation. This integration test measures the process
//! allocator directly, because a typed error alone would not prove that the
//! gigabyte-sized intermediate was never requested.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ember_core::chat::Message;
use ember_core::chat_jinja::{render_chat_template, MAX_RENDER_OUTPUT_BYTES};
use ember_core::RenderOptions;

struct TrackingAllocator;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn record(size: usize) {
    let current = CURRENT.fetch_add(size, Ordering::SeqCst) + size;
    PEAK.fetch_max(current, Ordering::SeqCst);
}

// SAFETY: every method forwards its caller's layout/pointer contract to the
// same `System` implementation (`alloc`, `alloc_zeroed`, `dealloc`, `realloc`)
// and only records the size; it neither invents a pointer nor changes an
// alignment. The counters are process-global test instrumentation.
unsafe impl GlobalAlloc for TrackingAllocator {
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
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_pointer = System.realloc(pointer, layout, new_size);
        if !new_pointer.is_null() {
            if new_size >= layout.size() {
                record(new_size - layout.size());
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        new_pointer
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

#[test]
fn oversized_indent_is_refused_without_allocating_it() {
    let messages = [Message::user("resource bound")];
    let baseline = CURRENT.load(Ordering::SeqCst);
    PEAK.store(baseline, Ordering::SeqCst);

    for width in [i64::MAX, 1_000_000_000_i64] {
        let source = format!("{{{{ messages[0] | tojson(indent={width}) }}}}");
        let started = Instant::now();
        let error = render_chat_template(&source, &messages, None, &RenderOptions::default())
            .expect_err("oversized indent must be a typed refusal");
        assert!(error.to_string().contains("indent"), "{width}: {error}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "indent {width} did not fail quickly"
        );
    }

    let peak = PEAK.load(Ordering::SeqCst);
    let allocated = peak.saturating_sub(baseline);
    assert!(
        allocated < MAX_RENDER_OUTPUT_BYTES,
        "refusal allocated {allocated} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte render bound"
    );
}
