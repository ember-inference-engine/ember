use super::*;
use anyhow::Result;
use ember_core::plan::Allocation;

/// What a mapped page holds before the clear: a value that is neither zero
/// nor another page's fill, so a clear that missed a byte is distinguishable
/// from one that hit it.
const FILL: u8 = 0xA5;
const PLANE_LO: u64 = 0x1000;
const PLANE_HI: u64 = 0x2000;
/// 4 pages per plane, with plane 1's pages twice as wide as plane 0's.
const PLANE_LO_BYTES: u64 = 4 * 0x100;
const PLANE_HI_BYTES: u64 = 4 * 0x200;

/// An in-memory `KvClearDevice`: records the bytes behind every VA and every
/// fence stream, so a clear's effect and its fencing are both observable.
struct RecordingClear {
    bytes: std::cell::RefCell<std::collections::BTreeMap<u64, u8>>,
    fences: std::cell::RefCell<Vec<u64>>,
}

impl RecordingClear {
    fn new(range: std::ops::Range<u64>) -> Self {
        Self {
            bytes: std::cell::RefCell::new(range.map(|at| (at, FILL)).collect()),
            fences: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn zeroed(&self, mut range: std::ops::Range<u64>) -> bool {
        let bytes = self.bytes.borrow();
        range.all(|at| bytes.get(&at) == Some(&0))
    }

    fn untouched(&self, mut range: std::ops::Range<u64>) -> bool {
        let bytes = self.bytes.borrow();
        range.all(|at| bytes.get(&at) == Some(&FILL))
    }

    fn zeros(&self, range: std::ops::Range<u64>) -> usize {
        let bytes = self.bytes.borrow();
        range.filter(|at| bytes.get(at) == Some(&0)).count()
    }

    fn fences(&self) -> Vec<u64> {
        self.fences.borrow().clone()
    }
}

impl KvClearDevice for RecordingClear {
    fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
        let mut bytes = self.bytes.borrow_mut();
        for at in va..va.saturating_add(len as u64) {
            bytes.insert(at, 0);
        }
        Ok(())
    }

    fn fence_stream(&self, stream: u64) -> Result<()> {
        self.fences.borrow_mut().push(stream);
        Ok(())
    }
}

fn planes() -> [KvPlane; 2] {
    [
        KvPlane {
            va: PLANE_LO,
            page_bytes: 0x100,
            pages: 4,
            ..Default::default()
        },
        KvPlane {
            va: PLANE_HI,
            page_bytes: 0x200,
            pages: 4,
            ..Default::default()
        },
    ]
}

fn buffer() -> RecordingClear {
    RecordingClear::new(PLANE_LO..PLANE_HI + PLANE_HI_BYTES)
}

#[test]
fn a_reuse_clear_zeroes_the_page_in_every_plane_and_counts_unique_ids() {
    let dev = buffer();
    let planes = planes();
    let cleared = clear_kv_page_ids_with(&dev, &planes, &[1, 3, 1]).unwrap();
    assert_eq!(cleared, 2, "page 1 named twice is one unique id");
    // Plane 0: ids 1 and 3 at its 0x100 stride.
    assert!(dev.zeroed(PLANE_LO + 0x100..PLANE_LO + 0x200));
    assert!(dev.zeroed(PLANE_LO + 0x300..PLANE_LO + 0x400));
    // Plane 1: the same ids at its own 0x200 stride.
    assert!(dev.zeroed(PLANE_HI + 0x200..PLANE_HI + 0x400));
    assert!(dev.zeroed(PLANE_HI + 0x600..PLANE_HI + 0x800));
    // Every other byte is still the old page's fill.
    assert!(dev.untouched(PLANE_LO..PLANE_LO + 0x100));
    assert!(dev.untouched(PLANE_LO + 0x200..PLANE_LO + 0x300));
    assert!(dev.untouched(PLANE_HI..PLANE_HI + 0x200));
    assert!(dev.untouched(PLANE_HI + 0x400..PLANE_HI + 0x600));
    assert!(
        dev.fences().is_empty(),
        "fencing belongs to the caller, not the clear helper"
    );
}

#[test]
fn a_span_clear_zeroes_pages_times_page_bytes_in_every_plane() {
    let dev = buffer();
    let planes = planes();
    let cleared = clear_kv_page_span_with(&dev, &planes, 1, 2).unwrap();
    assert_eq!(cleared, 2);
    assert_eq!(
        dev.zeros(PLANE_LO..PLANE_LO + PLANE_LO_BYTES),
        2 * 0x100,
        "plane 0 clears exactly its two pages, not the whole plane"
    );
    assert_eq!(
        dev.zeros(PLANE_HI..PLANE_HI + PLANE_HI_BYTES),
        2 * 0x200,
        "plane 1 clears exactly its two wider pages"
    );
    assert!(dev.zeroed(PLANE_LO + 0x100..PLANE_LO + 0x300));
    assert!(dev.zeroed(PLANE_HI + 0x200..PLANE_HI + 0x600));
    assert!(dev.untouched(PLANE_LO..PLANE_LO + 0x100));
    assert!(dev.untouched(PLANE_LO + 0x300..PLANE_LO + PLANE_LO_BYTES));
    assert!(dev.untouched(PLANE_HI..PLANE_HI + 0x200));
    assert!(dev.untouched(PLANE_HI + 0x600..PLANE_HI + PLANE_HI_BYTES));
    assert!(dev.fences().is_empty());
}

#[test]
fn a_page_past_the_plane_is_refused_before_any_byte_is_written() {
    let dev = buffer();
    let planes = planes();
    let err = clear_kv_page_ids_with(&dev, &planes, &[4]).unwrap_err();
    assert!(err.to_string().contains("backs 4 page(s)"), "{err}");
    assert!(
        dev.untouched(PLANE_LO..PLANE_HI + PLANE_HI_BYTES),
        "a refused page id must not leave a half-cleared plane"
    );

    let err = clear_kv_page_span_with(&dev, &planes, 3, 2).unwrap_err();
    assert!(err.to_string().contains("backs 4"), "{err}");
    assert!(
        dev.untouched(PLANE_LO..PLANE_HI + PLANE_HI_BYTES),
        "a refused span must not leave a half-cleared plane"
    );
}

#[test]
fn a_caller_fence_follows_the_clears_rather_than_preceding_them() {
    let dev = buffer();
    let planes = planes();
    clear_kv_page_ids_with(&dev, &planes, &[2]).unwrap();
    assert!(dev.fences().is_empty());
    dev.fence_stream(0).unwrap();
    assert_eq!(dev.fences(), vec![0]);
    // The bytes the fence covers were zero at the moment the caller fenced.
    assert!(dev.zeroed(PLANE_LO + 0x200..PLANE_LO + 0x300));
    assert!(dev.zeroed(PLANE_HI + 0x400..PLANE_HI + 0x600));
}

fn arena(name: &str, memory: ember_core::Memory) -> Allocation {
    Allocation {
        name: name.to_string(),
        va: 0x1_0000,
        size: 4096,
        declared: 0,
        storage: String::new(),
        extents: 0,
        stored: 0,
        arena: 0,
        memory,
    }
}

#[test]
fn declared_planes_and_arenas_always_zero_at_boot() {
    for hygiene in [
        KvHygiene::Off,
        KvHygiene::Boot,
        KvHygiene::ReuseAsync,
        KvHygiene::Strict,
    ] {
        assert!(zero_declared_planes(hygiene));
        assert!(zero_arenas(hygiene));
    }
}

#[test]
fn only_a_device_unstored_named_arena_is_boot_clearable() {
    assert!(boot_clearable_arena(&arena(
        "scratch",
        ember_core::Memory::Device
    )));
    // Identical geometry on peer memory is another rank's bytes at its
    // owner's VA; memsetting it here corrupts that rank.
    assert!(!boot_clearable_arena(&arena(
        "scratch",
        ember_core::Memory::Peer
    )));
    let mut stored = arena("weights", ember_core::Memory::Device);
    stored.storage = "payload0".to_string();
    stored.stored = 4096;
    assert!(!boot_clearable_arena(&stored));
    assert!(!boot_clearable_arena(&arena(
        "host-scratch",
        ember_core::Memory::Device
    )));
    let mut empty = arena("scratch", ember_core::Memory::Device);
    empty.size = 0;
    assert!(!boot_clearable_arena(&empty));
}

#[test]
fn the_forced_scratch_pass_skips_peer_and_host_owned_blocks() {
    // A stored device allocation is why the pass exists: its package-free
    // ranges are the only bytes it may clear.
    let mut stored = arena("weights", ember_core::Memory::Device);
    stored.storage = "payload0".to_string();
    stored.stored = 4096;
    assert!(scratch_clearable(&stored));
    assert!(scratch_clearable(&arena(
        "scratch",
        ember_core::Memory::Device
    )));
    // Another rank's bytes at its owner's VA.
    assert!(!scratch_clearable(&arena(
        "peer-1",
        ember_core::Memory::Peer
    )));
    // Registered host memory (`map_host_at` zeroes it on first touch).
    assert!(!scratch_clearable(&arena(
        "scratch",
        ember_core::Memory::MappedHost
    )));
    assert!(!scratch_clearable(&arena(
        "host-0",
        ember_core::Memory::Device
    )));
}

/// Records the `(va, len)` of every scratch memset a pass issues.
#[derive(Default)]
struct ScratchRecorder {
    clears: std::cell::RefCell<Vec<(u64, usize)>>,
}

impl ScratchClearDevice for ScratchRecorder {
    fn zero(&self, va: u64, len: usize) -> Result<()> {
        self.clears.borrow_mut().push((va, len));
        Ok(())
    }
}

fn stored_allocation(name: &str, size: u64) -> Allocation {
    let mut a = arena(name, ember_core::Memory::Device);
    a.size = size;
    a.storage = "payload0".to_string();
    a
}

fn extent(dst_offset: u64, length: u64) -> ember_core::manifest::Extent {
    ember_core::manifest::Extent { dst_offset, length }
}

fn extents_map(
    rows: &[(String, Vec<ember_core::manifest::Extent>)],
) -> std::collections::HashMap<&str, &[ember_core::manifest::Extent]> {
    rows.iter()
        .map(|(name, extents)| (name.as_str(), extents.as_slice()))
        .collect()
}

#[test]
fn the_scratch_pass_clears_a_non_zero_free_range_with_end_minus_start() {
    // One tensor at +0x1000: the free ranges are (0, 0x1000) and
    // (0x2000, 0x3000), so the first does not start at 0 and the second does
    // not end at the allocation's end. `package_free_ranges` returns
    // `(start, end)`; the old caller zeroed `end` bytes from `start` and ran
    // 0x1000 B past the allocation.
    let rows = vec![("weights".to_string(), vec![extent(0x1000, 0x1000)])];
    let extents = extents_map(&rows);
    let dev = ScratchRecorder::default();
    let (bytes, cleared) = clear_scratch(
        &dev,
        &[stored_allocation("weights", 0x3000)],
        &extents,
        false,
    )
    .unwrap();
    assert_eq!(
        *dev.clears.borrow(),
        vec![(0x1_0000, 0x1000), (0x1_2000, 0x1000)]
    );
    assert_eq!(bytes, 0x2000);
    assert_eq!(cleared, 1);
}

#[test]
fn the_official_placement_clears_a_not_fully_covered_allocation_in_full() {
    // Before the payload, a stored byte may be cleared: the upload writes it
    // back. One clear for the whole allocation, including the extent.
    let rows = vec![("weights".to_string(), vec![extent(0x1000, 0x1000)])];
    let extents = extents_map(&rows);
    let dev = ScratchRecorder::default();
    let (bytes, cleared) = clear_scratch(
        &dev,
        &[stored_allocation("weights", 0x3000)],
        &extents,
        true,
    )
    .unwrap();
    assert_eq!(*dev.clears.borrow(), vec![(0x1_0000, 0x3000)]);
    assert_eq!(bytes, 0x3000);
    assert_eq!(cleared, 1);
}

#[test]
fn a_fully_covered_allocation_and_excluded_blocks_are_never_cleared() {
    let rows = vec![("weights".to_string(), vec![extent(0, 0x1000)])];
    let extents = extents_map(&rows);
    let mut peer = stored_allocation("peer-1", 0x1000);
    peer.memory = ember_core::Memory::Peer;
    let host = stored_allocation("host-0", 0x1000);
    let dev = ScratchRecorder::default();
    let (bytes, cleared) = clear_scratch(
        &dev,
        &[
            stored_allocation("weights", 0x1000),
            peer,
            host,
            stored_allocation("zero-size", 0),
        ],
        &extents,
        true,
    )
    .unwrap();
    assert!(dev.clears.borrow().is_empty());
    assert_eq!((bytes, cleared), (0, 0));
}

#[test]
fn clear_kv_page_ids_coalesces_contiguous_runs_and_preserves_exact_bytes() {
    struct SpanRecorder {
        inner: RecordingClear,
        calls: std::cell::RefCell<Vec<(u64, usize)>>,
    }
    impl KvClearDevice for SpanRecorder {
        fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
            self.calls.borrow_mut().push((va, len));
            self.inner.clear_bytes(va, len)
        }
        fn fence_stream(&self, stream: u64) -> Result<()> {
            self.inner.fence_stream(stream)
        }
    }
    let wide_planes = [
        KvPlane {
            va: 0x10_0000,
            page_bytes: 0x100,
            pages: 32,
            ..Default::default()
        },
        KvPlane {
            va: 0x20_0000,
            page_bytes: 0x200,
            pages: 32,
            ..Default::default()
        },
    ];
    let rec = SpanRecorder {
        inner: RecordingClear::new(0x10_0000..0x20_4000),
        calls: std::cell::RefCell::new(Vec::new()),
    };
    // Unsorted with duplicates: two maximal contiguous runs [10..13) and [20..22).
    let cleared = clear_kv_page_ids_with(&rec, &wide_planes, &[12, 10, 11, 11, 21, 20]).unwrap();
    assert_eq!(cleared, 5);
    assert_eq!(
        *rec.calls.borrow(),
        vec![
            (0x10_0000 + 10 * 0x100, 3 * 0x100),
            (0x10_0000 + 20 * 0x100, 2 * 0x100),
            (0x20_0000 + 10 * 0x200, 3 * 0x200),
            (0x20_0000 + 20 * 0x200, 2 * 0x200),
        ],
        "5 pages in 2 runs across 2 planes coalesce to 4 clear_bytes calls"
    );
    assert!(rec
        .inner
        .zeroed(0x10_0000 + 10 * 0x100..0x10_0000 + 13 * 0x100));
    assert!(rec
        .inner
        .zeroed(0x10_0000 + 20 * 0x100..0x10_0000 + 22 * 0x100));
    assert!(rec.inner.untouched(0x10_0000..0x10_0000 + 10 * 0x100));
    assert!(rec
        .inner
        .untouched(0x10_0000 + 13 * 0x100..0x10_0000 + 20 * 0x100));
    assert!(rec
        .inner
        .zeroed(0x20_0000 + 10 * 0x200..0x20_0000 + 13 * 0x200));
    assert!(rec
        .inner
        .zeroed(0x20_0000 + 20 * 0x200..0x20_0000 + 22 * 0x200));
}

#[test]
fn clear_kv_page_ids_validates_all_planes_before_writing_any_byte() {
    let dev = buffer();
    let mixed_planes = [
        KvPlane {
            va: PLANE_LO,
            page_bytes: 0x100,
            pages: 8,
            ..Default::default()
        },
        KvPlane {
            va: PLANE_HI,
            page_bytes: 0x200,
            pages: 4,
            ..Default::default()
        },
    ];
    // Pages 0 and 1 fit both planes, page 4 fits plane 0 but fails plane 1:
    // no byte in either plane may be written.
    let err = clear_kv_page_ids_with(&dev, &mixed_planes, &[0, 5, 4, 1]).unwrap_err();
    assert!(
        err.to_string().contains("names page 4") && err.to_string().contains("backs 4 page(s)"),
        "{err}"
    );
    assert!(dev.untouched(PLANE_LO..PLANE_HI + PLANE_HI_BYTES));
}

#[test]
fn page_table_row_bytes_matches_page_table_row_le_encoding() {
    let full_4096: Vec<i32> = (0..4096i32).map(|i| i * 3 - 5).collect();
    for (pages, entries) in [
        (&[][..], 0usize),
        (&[][..], 8usize),
        (&[0, 1, 2, 3][..], 8usize),
        (&[10, 20, 30, 40, 50][..], 4usize),
        (&[-1, 0, i32::MIN, i32::MAX, 42][..], 64usize),
        (&full_4096[..], 4096usize),
        (&full_4096[..2048], 4096usize),
    ] {
        let row = page_table_row(pages, entries);
        let mut expected = Vec::with_capacity(entries * 4);
        for v in &row {
            expected.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(page_table_row_bytes(pages, entries), expected);
    }
}

#[test]
fn clear_kv_page_ids_on_with_routes_to_stream_and_validates_all_planes() {
    struct AsyncSpanRecorder {
        inner: RecordingClear,
        async_calls: std::cell::RefCell<Vec<(u64, u64, usize)>>,
        sync_calls: std::cell::RefCell<Vec<(u64, usize)>>,
    }
    impl KvClearDevice for AsyncSpanRecorder {
        fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
            self.sync_calls.borrow_mut().push((va, len));
            self.inner.clear_bytes(va, len)
        }
        fn fence_stream(&self, stream: u64) -> Result<()> {
            self.inner.fence_stream(stream)
        }
        fn supports_async_clear(&self) -> bool {
            true
        }
        fn clear_bytes_on(&self, stream: u64, va: u64, len: usize) -> Result<()> {
            self.async_calls.borrow_mut().push((stream, va, len));
            self.inner.clear_bytes(va, len)
        }
    }

    let mixed_planes = [
        KvPlane {
            va: PLANE_LO,
            page_bytes: 0x100,
            pages: 8,
            ..Default::default()
        },
        KvPlane {
            va: PLANE_HI,
            page_bytes: 0x200,
            pages: 4,
            ..Default::default()
        },
    ];
    let rec = AsyncSpanRecorder {
        inner: RecordingClear::new(PLANE_LO..PLANE_HI + PLANE_HI_BYTES),
        async_calls: std::cell::RefCell::new(Vec::new()),
        sync_calls: std::cell::RefCell::new(Vec::new()),
    };

    // Contiguous strictly-ascending fast path: OOB on plane 1 must write zero bytes to plane 0.
    let err = clear_kv_page_ids_on_with(&rec, 9, &mixed_planes, &[2, 3, 4, 5]).unwrap_err();
    assert!(
        err.to_string().contains("names page 4") && err.to_string().contains("backs 4 page(s)"),
        "{err}"
    );
    assert!(rec.async_calls.borrow().is_empty());
    assert!(rec.inner.untouched(PLANE_LO..PLANE_HI + PLANE_HI_BYTES));

    // Span variant: OOB on plane 1 must also refuse before touching plane 0.
    let err = clear_kv_page_span_on_with(&rec, 9, &mixed_planes, 2, 3).unwrap_err();
    assert!(err.to_string().contains("backs 4"), "{err}");
    assert!(rec.async_calls.borrow().is_empty());
    assert!(rec.inner.untouched(PLANE_LO..PLANE_HI + PLANE_HI_BYTES));

    // Valid contiguous strictly-ascending fast path routes to `clear_bytes_on` on stream 9.
    let cleared = clear_kv_page_ids_on_with(&rec, 9, &mixed_planes, &[1, 2]).unwrap();
    assert_eq!(cleared, 2);
    assert!(rec.sync_calls.borrow().is_empty());
    assert_eq!(
        *rec.async_calls.borrow(),
        vec![(9, PLANE_LO + 0x100, 0x200), (9, PLANE_HI + 0x200, 0x400)]
    );
    assert!(rec.inner.zeroed(PLANE_LO + 0x100..PLANE_LO + 0x300));
    assert!(rec.inner.zeroed(PLANE_HI + 0x200..PLANE_HI + 0x600));
    assert!(rec.inner.untouched(PLANE_LO..PLANE_LO + 0x100));
    assert!(rec.inner.untouched(PLANE_HI..PLANE_HI + 0x200));
}

#[test]
fn clear_kv_page_ids_and_span_split_two_tier_vmm_segment_boundaries() {
    struct SplitRecorder {
        calls: std::cell::RefCell<Vec<(Option<u64>, u64, usize)>>,
    }
    impl KvClearDevice for SplitRecorder {
        fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
            self.calls.borrow_mut().push((None, va, len));
            Ok(())
        }
        fn fence_stream(&self, _stream: u64) -> Result<()> {
            Ok(())
        }
        fn supports_async_clear(&self) -> bool {
            true
        }
        fn clear_bytes_on(&self, stream: u64, va: u64, len: usize) -> Result<()> {
            self.calls.borrow_mut().push((Some(stream), va, len));
            Ok(())
        }
    }

    // Synthetic two-tier VMM plane where page_bytes = 300 does NOT divide
    // vmm_vram_bytes = 1_000 (page 3 straddles 900..1_000 | 1_000..1_200) or
    // vmm_host_chunk_bytes = 1_000 (page 6 straddles 1_800..2_000 | 2_000..2_100).
    let base = 0x4000_0000u64;
    let plane = KvPlane {
        va: base,
        page_bytes: 300,
        pages: 10,
        vmm_vram_bytes: 1_000,
        vmm_host_chunk_bytes: 1_000,
    };
    let rec = SplitRecorder {
        calls: std::cell::RefCell::new(Vec::new()),
    };

    // 1. Single straddling page 3 (`900..1_200`) splits into `900..1_000` (100 B) + `1_000..1_200` (200 B).
    let cleared = clear_kv_page_ids_on_with(&rec, 7, &[plane], &[3]).unwrap();
    assert_eq!(cleared, 1);
    assert_eq!(
        *rec.calls.borrow(),
        vec![(Some(7), base + 900, 100), (Some(7), base + 1_000, 200)]
    );

    // 2. Contiguous span covering pages 2..8 (`600..2_400`) crosses BOTH `1_000` and `2_000`
    //    and must split into 3 exact segment-contained async clears: [600,1000), [1000,2000), [2000,2400).
    rec.calls.borrow_mut().clear();
    let cleared_span = clear_kv_page_span_on_with(&rec, 9, &[plane], 2, 6).unwrap();
    assert_eq!(cleared_span, 6);
    assert_eq!(
        *rec.calls.borrow(),
        vec![
            (Some(9), base + 600, 400),
            (Some(9), base + 1_000, 1_000),
            (Some(9), base + 2_000, 400),
        ]
    );
}
