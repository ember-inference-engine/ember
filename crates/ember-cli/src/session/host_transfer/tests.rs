//! CPU tests for the logical-order run planner, image shape/digest validation
//! and the full gather/scatter flow. `FakeCopy` is an in-memory stand-in for
//! the two CUDA directions; no test here touches a device or a `Pinned`.

use super::*;
use std::mem::ManuallyDrop;

/// An in-memory device plus its staging window. Reads come from `mem`,
/// writes land in it, and counters prove a refusal happened before any I/O.
struct FakeCopy {
    mem: Vec<u8>,
    window: Vec<u8>,
    read_chunk: usize,
    write_chunk: usize,
    reads: usize,
    writes: usize,
    fences: usize,
    sites: Vec<CopySite>,
    /// Every byte handed to a successful physical write, in call order. A
    /// sliced upload must append exactly the image payload once.
    written: Vec<u8>,
    fail_write_at: Option<usize>,
    fail_fence_at: Option<usize>,
}

impl FakeCopy {
    fn new(read_chunk: usize, write_chunk: usize) -> Self {
        FakeCopy {
            mem: vec![0; 0x8000],
            window: vec![0; read_chunk],
            read_chunk,
            write_chunk,
            reads: 0,
            writes: 0,
            fences: 0,
            sites: Vec::new(),
            written: Vec::new(),
            fail_write_at: None,
            fail_fence_at: None,
        }
    }
}

impl CopyDevice for FakeCopy {
    fn read(&mut self, len: usize, va: u64, site: CopySite) -> Result<&[u8]> {
        assert!(len <= self.read_chunk, "a read exceeds the fake window");
        let at = usize::try_from(va).expect("a fake address fits usize");
        let end = at.checked_add(len).expect("a fake read fits");
        let (mem, window) = (&self.mem, &mut self.window);
        window[..len].copy_from_slice(mem.get(at..end).expect("a fake read is in memory"));
        self.reads += 1;
        self.sites.push(site);
        Ok(&self.window[..len])
    }

    fn write(&mut self, src: &[u8], va: u64) -> Result<()> {
        assert!(
            src.len() <= self.write_chunk,
            "a write exceeds the fake slot"
        );
        self.writes += 1;
        if self.fail_write_at == Some(self.writes) {
            return Err(anyhow::anyhow!("injected fake write failure"));
        }
        let at = usize::try_from(va).expect("a fake address fits usize");
        let end = at.checked_add(src.len()).expect("a fake write fits");
        self.mem
            .get_mut(at..end)
            .expect("a fake write is in memory")
            .copy_from_slice(src);
        self.sites.push(CopySite::Plane);
        self.written.extend_from_slice(src);
        Ok(())
    }

    fn fence(&mut self) -> Result<()> {
        self.fences += 1;
        if self.fail_fence_at == Some(self.fences) {
            return Err(anyhow::anyhow!("injected fake fence failure"));
        }
        Ok(())
    }

    fn read_chunk(&self) -> usize {
        self.read_chunk
    }

    fn write_chunk(&self) -> usize {
        self.write_chunk
    }
}

const PAGE_TOKENS: u32 = 4;
const ROW_BYTES: usize = 64;
const SOURCE_PAGES: [u32; 3] = [5, 6, 9];
const DEST_PAGES: [u32; 3] = [20, 22, 23];
const SOURCE_ROW: u64 = 0x4000;
const DEST_ROW: u64 = 0x4800;
const OVERFLOW_ROW: u64 = 0x7000;

fn planes() -> Vec<KvPlane> {
    vec![
        KvPlane {
            va: 0x1000,
            page_bytes: 8,
            pages: 32,
        },
        KvPlane {
            va: 0x2000,
            page_bytes: 4,
            pages: 32,
        },
        KvPlane {
            va: 0x3000,
            page_bytes: 12,
            pages: 32,
        },
    ]
}

fn geometry() -> Geometry {
    Geometry::new(&planes(), PAGE_TOKENS, ROW_BYTES).expect("test geometry")
}

/// A byte pattern that depends on the **logical** page and plane, never on the
/// physical id, so a source/destination fragmentation mismatch cannot pass by
/// accident.
fn pattern(plane: usize, logical_page: usize, byte: usize) -> u8 {
    (logical_page as u8)
        .wrapping_mul(17)
        .wrapping_add((plane as u8).wrapping_mul(53))
        .wrapping_add(byte as u8)
        .wrapping_add(1)
}

fn seed(fake: &mut FakeCopy) {
    for (plane, mapped) in planes().iter().enumerate() {
        for (logical, id) in SOURCE_PAGES.iter().enumerate() {
            let base = mapped.va as usize + *id as usize * mapped.page_bytes as usize;
            for byte in 0..mapped.page_bytes as usize {
                fake.mem[base + byte] = pattern(plane, logical, byte);
            }
        }
    }
    for byte in 0..ROW_BYTES {
        fake.mem[SOURCE_ROW as usize + byte] = (byte as u8).wrapping_mul(7).wrapping_add(3);
    }
}

fn gather(fake: &mut FakeCopy) -> HostImage {
    gather_image(fake, &geometry(), &SOURCE_PAGES, SOURCE_ROW, None).expect("a fragmented gather")
}

fn scatter(fake: &mut FakeCopy, image: &HostImage) {
    scatter_image(fake, &geometry(), &DEST_PAGES, DEST_ROW, image).expect("a fragmented scatter");
}

#[test]
fn coalesces_logical_ids_into_physical_runs() {
    assert!(page_runs(&[]).unwrap().is_empty());
    assert_eq!(
        page_runs(&[5, 6, 7, 10, 12, 13]).unwrap(),
        vec![
            PageRun {
                first_page: 0,
                pages: 3,
                first_id: 5,
            },
            PageRun {
                first_page: 3,
                pages: 1,
                first_id: 10,
            },
            PageRun {
                first_page: 4,
                pages: 2,
                first_id: 12,
            },
        ]
    );
    // Wrapping physical ids are not one run even when the logical ids are.
    assert_eq!(page_runs(&[u32::MAX, 0]).unwrap().len(), 2);
}

#[test]
fn a_duplicate_or_out_of_range_page_is_refused_before_io() {
    assert!(page_runs(&[5, 5])
        .unwrap_err()
        .to_string()
        .contains("twice"));
    let mut fake = FakeCopy::new(64, 16);
    seed(&mut fake);
    let error = gather_image(&mut fake, &geometry(), &[5, 32], SOURCE_ROW, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("past plane"), "{error}");
    let error = gather_image(&mut fake, &geometry(), &[5, 5], SOURCE_ROW, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("twice"), "{error}");
    let no_planes = Geometry::new(&[], PAGE_TOKENS, ROW_BYTES).unwrap();
    let error = gather_image(&mut fake, &no_planes, &[1], SOURCE_ROW, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("plane"), "{error}");
    // A row-only image is still legal with no planes.
    let row_only =
        gather_image(&mut fake, &no_planes, &[], SOURCE_ROW, None).expect("a row-only gather");
    assert_eq!(row_only.pages(), 0);
    assert_eq!(row_only.bytes(), ROW_BYTES);
    let error = scatter_image(&mut fake, &no_planes, &[1], DEST_ROW, &row_only)
        .unwrap_err()
        .to_string();
    assert!(error.contains("plane"), "{error}");
    assert_eq!(fake.reads, 1, "the refused gathers did no I/O");
    assert_eq!(fake.writes, 0, "the refused scatter did no I/O");
}

#[test]
fn copies_a_fragmented_source_into_a_differently_fragmented_destination() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    assert_eq!(page_runs(&SOURCE_PAGES).unwrap().len(), 2);
    assert_eq!(page_runs(&DEST_PAGES).unwrap().len(), 2);
    let image = gather(&mut fake);
    assert_eq!(image.shape.whole_pages, SOURCE_PAGES.len());
    assert_eq!(image.shape.page_tokens, PAGE_TOKENS);
    assert_eq!(image.shape.row_bytes, ROW_BYTES);
    assert_eq!(image.shape.plane_widths.as_slice(), &[8, 4, 12]);
    assert_eq!(
        image.bytes() as u64,
        3 * 8 + 3 * 4 + 3 * 12 + ROW_BYTES as u64
    );
    assert_eq!(
        image.bytes() as u64,
        image_bytes(&planes(), SOURCE_PAGES.len(), ROW_BYTES).unwrap()
    );
    scatter(&mut fake, &image);

    // The destination logical order is exactly the payload's logical order,
    // even though its two runs have different boundaries from the source's.
    for (plane, mapped) in planes().iter().enumerate() {
        for (logical, id) in DEST_PAGES.iter().enumerate() {
            let base = mapped.va as usize + *id as usize * mapped.page_bytes as usize;
            for byte in 0..mapped.page_bytes as usize {
                assert_eq!(
                    fake.mem[base + byte],
                    pattern(plane, logical, byte),
                    "plane {plane} logical page {logical} byte {byte}"
                );
            }
        }
    }
    assert_eq!(
        &fake.mem[DEST_ROW as usize..DEST_ROW as usize + ROW_BYTES],
        &image.payload[image.bytes() - ROW_BYTES..]
    );
    assert_eq!(fake.fences, 1, "scatter waits the upload before returning");
}

#[test]
fn a_staging_smaller_than_a_page_orders_every_byte() {
    let mut fake = FakeCopy::new(5, 3);
    seed(&mut fake);
    let image = gather(&mut fake);
    assert!(fake.reads > SOURCE_PAGES.len() + planes().len());
    scatter(&mut fake, &image);
    for (logical, id) in DEST_PAGES.iter().enumerate() {
        let mapped = &planes()[0];
        let base = mapped.va as usize + *id as usize * mapped.page_bytes as usize;
        for byte in 0..mapped.page_bytes as usize {
            assert_eq!(fake.mem[base + byte], pattern(0, logical, byte));
        }
    }
    assert_eq!(
        &fake.mem[DEST_ROW as usize..DEST_ROW as usize + ROW_BYTES],
        &image.payload[image.bytes() - ROW_BYTES..]
    );
}

#[test]
fn rank_images_share_a_shape_but_not_their_local_bytes() {
    let mut first = FakeCopy::new(16, 16);
    seed(&mut first);
    let mut second = FakeCopy::new(16, 16);
    seed(&mut second);
    for byte in &mut second.mem[0x1000..0x1100] {
        *byte ^= 0x5A;
    }
    let one = gather(&mut first);
    let two = gather(&mut second);
    assert!(one.shape.same_shape(&two.shape));
    assert_ne!(one.digest, two.digest);
    assert_ne!(one.payload, two.payload);
    assert_eq!(one.bytes(), two.bytes());
}

#[test]
fn overflow_row_va_is_an_address_like_any_other() {
    let mut fake = FakeCopy::new(64, 64);
    seed(&mut fake);
    // A row-only image from the package row into the overflow row VA.
    let image =
        gather_image(&mut fake, &geometry(), &[], SOURCE_ROW, None).expect("row-only gather");
    assert_eq!(image.shape.whole_pages, 0);
    assert_eq!(image.bytes(), ROW_BYTES);
    scatter_image(&mut fake, &geometry(), &[], OVERFLOW_ROW, &image).expect("overflow scatter");
    assert_eq!(
        &fake.mem[OVERFLOW_ROW as usize..OVERFLOW_ROW as usize + ROW_BYTES],
        image.payload.as_slice()
    );
    assert_eq!(
        image.payload.as_slice(),
        &fake.mem[SOURCE_ROW as usize..SOURCE_ROW as usize + ROW_BYTES]
    );
}

#[test]
fn preflight_refuses_shape_digest_payload_and_destination_mismatches_before_a_write() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let writes = fake.writes;

    let mut corrupt =
        HostImage::allocate(geometry().shape(image.shape.whole_pages).unwrap()).unwrap();
    corrupt.payload.copy_from_slice(&image.payload);
    corrupt.seal().unwrap();
    corrupt.payload[0] ^= 0xFF;
    scatter_image(&mut fake, &geometry(), &DEST_PAGES, DEST_ROW, &corrupt).unwrap_err();
    assert_eq!(fake.writes, writes, "a digest mismatch writes nothing");

    let mut short =
        HostImage::allocate(geometry().shape(image.shape.whole_pages).unwrap()).unwrap();
    short.payload.copy_from_slice(&image.payload);
    short.seal().unwrap();
    short.payload.pop();
    let error = scatter_image(&mut fake, &geometry(), &DEST_PAGES, DEST_ROW, &short)
        .unwrap_err()
        .to_string();
    assert!(error.contains("holds"), "{error}");
    assert_eq!(fake.writes, writes, "a short payload writes nothing");

    let row_geometry = Geometry::new(&planes(), PAGE_TOKENS, ROW_BYTES / 2).unwrap();
    let error = scatter_image(&mut fake, &row_geometry, &DEST_PAGES, DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("shape"), "{error}");
    assert_eq!(fake.writes, writes, "a shape mismatch writes nothing");

    let token_geometry = Geometry::new(&planes(), PAGE_TOKENS * 2, ROW_BYTES).unwrap();
    let error = scatter_image(&mut fake, &token_geometry, &DEST_PAGES, DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("shape"), "{error}");
    assert_eq!(fake.writes, writes, "a token-width mismatch writes nothing");

    let error = scatter_image(&mut fake, &geometry(), &[20, 22, 22], DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("twice"), "{error}");
    assert_eq!(
        fake.writes, writes,
        "a duplicate destination writes nothing"
    );

    let error = scatter_image(&mut fake, &geometry(), &DEST_PAGES[..2], DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("shape"), "{error}");
    assert_eq!(fake.writes, writes, "a short destination writes nothing");

    let error = scatter_image(&mut fake, &geometry(), &[20, 22, 23, 24], DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("shape"), "{error}");
    assert_eq!(fake.writes, writes, "a long destination writes nothing");

    let error = scatter_image(&mut fake, &geometry(), &[20, 22, 32], DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("past plane"), "{error}");
    assert_eq!(
        fake.writes, writes,
        "an out-of-range destination writes nothing"
    );
}

#[test]
fn a_failed_write_drains_what_was_already_enqueued() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    fake.fail_write_at = Some(2);
    let error = scatter_image(&mut fake, &geometry(), &DEST_PAGES, DEST_ROW, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("injected"), "{error}");
    assert!(fake.fences >= 1, "the partial upload is drained");
}

#[test]
fn bounded_staging_and_image_sizing_refuse_bad_requests() {
    assert!(checked_staging_bytes(0).is_err());
    assert!(checked_staging_bytes(MIN_STAGING_BYTES - 1).is_err());
    assert!(checked_staging_bytes(MAX_STAGING_BYTES).is_ok());
    assert!(checked_staging_bytes(MAX_STAGING_BYTES + 1).is_err());

    assert!(image_bytes(&planes(), 0, 0).is_err());
    assert!(image_bytes(&planes(), 0, ROW_BYTES).is_ok());
    assert!(image_bytes(&[], 1, ROW_BYTES).is_err());
    let zero_width = [KvPlane {
        va: 0x1000,
        page_bytes: 0,
        pages: 1,
    }];
    assert!(image_bytes(&zero_width, 1, ROW_BYTES).is_err());
    let huge = [KvPlane {
        va: 0x1000,
        page_bytes: u64::MAX,
        pages: 1,
    }];
    assert!(image_bytes(&huge, 2, ROW_BYTES).is_err());
    assert!(ImageShape::new(&huge, PAGE_TOKENS, 2, ROW_BYTES).is_err());

    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    assert_eq!(image.payload.len(), image.bytes());
    assert_eq!(
        image.payload.len() as u64,
        geometry()
            .shape(image.shape.whole_pages)
            .unwrap()
            .bytes()
            .unwrap()
    );
}

#[test]
fn a_row_whose_end_overflows_is_refused_before_any_copy() {
    let mut fake = FakeCopy::new(64, 64);
    seed(&mut fake);
    let last = u64::MAX - ROW_BYTES as u64 + 1;
    let error = gather_image(&mut fake, &geometry(), &[], last, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("end device address overflows"), "{error}");
    assert_eq!(fake.reads, 0, "the refused gather did no I/O");

    let image = gather_image(&mut fake, &geometry(), &[], SOURCE_ROW, None).unwrap();
    let writes = fake.writes;
    let error = scatter_image(&mut fake, &geometry(), &[], last, &image)
        .unwrap_err()
        .to_string();
    assert!(error.contains("end device address overflows"), "{error}");
    assert_eq!(fake.writes, writes, "the refused scatter did no I/O");
}

#[test]
fn malformed_geometry_is_refused_before_any_copy() {
    assert!(Geometry::new(&planes(), 0, ROW_BYTES).is_err());
    assert!(Geometry::new(&planes(), PAGE_TOKENS, 0).is_err());
    let zero_width = [KvPlane {
        va: 0x1000,
        page_bytes: 0,
        pages: 1,
    }];
    assert!(Geometry::new(&zero_width, PAGE_TOKENS, ROW_BYTES).is_err());
    let no_planes = Geometry::new(&[], PAGE_TOKENS, ROW_BYTES).unwrap();
    assert!(no_planes.shape(0).is_ok());
    assert!(no_planes.shape(1).is_err());
}

#[test]
fn the_row_uses_the_agreed_witness_site() {
    let mut fake = FakeCopy::new(64, 64);
    seed(&mut fake);
    let image = gather(&mut fake);
    let row_sites = fake
        .sites
        .iter()
        .filter(|site| **site == CopySite::Row)
        .count();
    assert_eq!(row_sites, 1, "the whole row is one read at the row site");
    assert_eq!(
        fake.sites
            .iter()
            .filter(|site| **site == CopySite::Plane)
            .count(),
        2 * planes().len(),
        "two plane runs per plane with this allocation"
    );
    assert_eq!(image.bytes(), image.payload.len());
}

#[test]
fn the_test_payload_factory_seals_the_shape_it_is_given() {
    let widths = vec![8, 4, 12];
    let bytes = 2 * (8 + 4 + 12) + ROW_BYTES;
    let image = HostImage::test_payload(vec![0x5A; bytes], widths.clone(), PAGE_TOKENS, ROW_BYTES)
        .expect("a real test image");
    assert_eq!(image.bytes(), bytes);
    assert_eq!(image.pages(), 2);
    assert_eq!(image.page_tokens(), PAGE_TOKENS);
    assert_eq!(image.row_bytes(), ROW_BYTES);
    assert_eq!(image.plane_widths(), widths.as_slice());
    assert_eq!(
        image.digest,
        xxhash_rust::xxh3::xxh3_128(&image.payload).to_le_bytes()
    );

    assert!(
        HostImage::test_payload(vec![0; bytes - 1], widths.clone(), PAGE_TOKENS, ROW_BYTES)
            .is_err()
    );
    assert!(
        HostImage::test_payload(vec![0; ROW_BYTES + 1], vec![8], PAGE_TOKENS, ROW_BYTES).is_err()
    );
    let row_only = HostImage::test_payload(vec![0; ROW_BYTES], Vec::new(), PAGE_TOKENS, ROW_BYTES)
        .expect("a row-only test image");
    assert_eq!(row_only.pages(), 0);
    assert_eq!(row_only.bytes(), ROW_BYTES);
}

#[test]
fn a_faulted_staging_window_refuses_reuse() {
    let mut staging = Staging {
        pinned: ManuallyDrop::new([0u8; 16]),
        read_stream: 1,
        read_events: [2, 7],
        read_pending: [false; 2],
        source_event: 3,
        write_stream: 4,
        write_events: [5, 6],
        write_pending: [false; 2],
        write_used: [0; 2],
        write_cursor: 0,
        faulted: false,
    };
    assert!(staging.ensure_live().is_ok());
    staging.faulted = true;
    let error = staging.ensure_live().unwrap_err().to_string();
    assert!(error.contains("unusable"), "{error}");
}

#[test]
fn dropping_a_staging_with_in_flight_upload_requests_a_fault_stop() {
    struct Lifetime<'a>(&'a std::cell::Cell<bool>);
    impl Drop for Lifetime<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let freed = std::cell::Cell::new(false);
    let before = FAULT_STOPS.with(|count| count.get());
    let staging = Staging {
        pinned: ManuallyDrop::new(Lifetime(&freed)),
        read_stream: 1,
        read_events: [2, 7],
        read_pending: [false; 2],
        source_event: 3,
        write_stream: 4,
        write_events: [5, 6],
        write_pending: [true, false],
        write_used: [0; 2],
        write_cursor: 0,
        faulted: false,
    };
    drop(staging);
    assert!(
        !freed.get(),
        "pending DMA must retain its staging allocation"
    );
    assert_eq!(FAULT_STOPS.with(|count| count.get()), before + 1);
    let origin = LAST_FAULT_STOP.with(|last| last.borrow().clone());
    assert!(
        origin
            .as_deref()
            .is_some_and(|at| at.contains("dropped with H2D")),
        "{origin:?}"
    );

    // An unflushed packed half (`write_used > 0` before `fence`) also holds
    // in-flight H2D DMA and must retain the pinned allocation and fault-stop.
    let staging_packed = Staging {
        pinned: ManuallyDrop::new(Lifetime(&freed)),
        read_stream: 1,
        read_events: [2, 7],
        read_pending: [false; 2],
        source_event: 3,
        write_stream: 4,
        write_events: [5, 6],
        write_pending: [false; 2],
        write_used: [4096, 0],
        write_cursor: 0,
        faulted: false,
    };
    drop(staging_packed);
    assert!(
        !freed.get(),
        "packed in-flight DMA must retain its staging allocation"
    );
    assert_eq!(FAULT_STOPS.with(|count| count.get()), before + 2);

    // A window already poisoned by an earlier failed drain has already asked
    // for the stop; dropping it must not ask again (or free its pinned bytes).
    let staging = Staging {
        pinned: ManuallyDrop::new(Lifetime(&freed)),
        read_stream: 1,
        read_events: [2, 7],
        read_pending: [false; 2],
        source_event: 3,
        write_stream: 4,
        write_events: [5, 6],
        write_pending: [false; 2],
        write_used: [0; 2],
        write_cursor: 0,
        faulted: true,
    };
    drop(staging);
    assert!(!freed.get(), "an undrained stream still owns this memory");
    assert_eq!(FAULT_STOPS.with(|count| count.get()), before + 2);
}

#[test]
fn write_half_packer_eliminates_mid_slice_syncs_and_overlaps_full_halves() {
    let chunk = 32 * 1024 * 1024;
    // 64 fragmented 128 KiB pieces (one 8 MiB paced restore slice):
    // every piece packs into half 0 with zero intermediate event records or syncs.
    let mut used = [0usize; 2];
    let mut pending = [false; 2];
    let mut cursor = 0usize;
    let mut flushes = 0usize;
    let mut syncs = 0usize;
    for i in 0..64usize {
        let len = 128 * 1024;
        let step = plan_write_half_step(&used, &pending, cursor, len, chunk);
        assert_eq!(step.flush_half, None);
        assert_eq!(step.sync_half, None);
        assert_eq!(step.target_half, 0);
        assert_eq!(step.offset, i * len);
        used[step.target_half] = step.offset + len;
    }
    assert_eq!(used, [8 * 1024 * 1024, 0]);

    // Continue across a 512 MiB synchronous restore (4,096 x 128 KiB pieces):
    // 16 halves total => 15 half flushes and 14 intermediate syncs (vs 4,094 unbatched).
    used = [0; 2];
    pending = [false; 2];
    cursor = 0;
    for _ in 0..4096usize {
        let len = 128 * 1024;
        let step = plan_write_half_step(&used, &pending, cursor, len, chunk);
        if let Some(old) = step.flush_half {
            pending[old] = true;
            cursor = step.target_half;
            flushes += 1;
        }
        if let Some(wait) = step.sync_half {
            pending[wait] = false;
            used[wait] = 0;
            syncs += 1;
        }
        assert!(step.offset + len <= chunk);
        used[step.target_half] = step.offset + len;
    }
    assert_eq!(flushes, 15);
    assert_eq!(syncs, 14);
}

#[test]
fn page_runs_bitset_and_sparse_fallback_match_and_catch_duplicates() {
    let dense = vec![10, 11, 12, 5, 6, 100, 101];
    let runs = page_runs(&dense).expect("dense bitset runs");
    assert_eq!(
        runs,
        vec![
            PageRun {
                first_page: 0,
                pages: 3,
                first_id: 10,
            },
            PageRun {
                first_page: 3,
                pages: 2,
                first_id: 5,
            },
            PageRun {
                first_page: 5,
                pages: 2,
                first_id: 100,
            },
        ]
    );
    assert!(page_runs(&[10, 11, 10]).is_err());

    let sparse = vec![u32::MAX - 2, u32::MAX - 1, 7, 8];
    let sparse_runs = page_runs(&sparse).expect("sparse fallback runs");
    assert_eq!(
        sparse_runs,
        vec![
            PageRun {
                first_page: 0,
                pages: 2,
                first_id: u32::MAX - 2,
            },
            PageRun {
                first_page: 2,
                pages: 2,
                first_id: 7,
            },
        ]
    );
    assert!(page_runs(&[u32::MAX, 1, u32::MAX]).is_err());
}

fn upload_cursor(image: &HostImage, write_chunk: usize) -> UploadCursor {
    upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, image, write_chunk)
        .expect("a validated upload cursor")
}

fn assert_scattered_destination(fake: &FakeCopy, image: &HostImage) {
    for (plane, mapped) in planes().iter().enumerate() {
        for (logical, id) in DEST_PAGES.iter().enumerate() {
            let base = mapped.va as usize + *id as usize * mapped.page_bytes as usize;
            for byte in 0..mapped.page_bytes as usize {
                assert_eq!(
                    fake.mem[base + byte],
                    pattern(plane, logical, byte),
                    "plane {plane} logical page {logical} byte {byte}"
                );
            }
        }
    }
    assert_eq!(
        &fake.mem[DEST_ROW as usize..DEST_ROW as usize + ROW_BYTES],
        &image.payload[image.bytes() - ROW_BYTES..]
    );
}

#[test]
fn a_bounded_upload_cursor_slices_in_order_and_fences_each_slice() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let mut cursor = upload_cursor(&image, 16);
    assert_eq!(cursor.total_bytes(), image.bytes());
    assert_eq!(cursor.uploaded_bytes(), 0);
    assert_eq!(cursor.remaining_bytes(), image.bytes());
    assert_eq!(cursor.planned_pieces(), cursor.plan.len());
    assert!(cursor.plan.iter().all(|piece| piece.len <= 16));
    assert!(!cursor.is_done());

    let mut bytes = 0;
    let mut pieces = 0;
    let mut slices = 0;
    let mut worst = 0;
    while !cursor.is_done() {
        let fences = fake.fences;
        let progress = cursor
            .advance_with(&mut fake, &image, 7)
            .expect("one bounded slice");
        assert!(progress.bytes > 0 && progress.bytes <= 7);
        assert_eq!(progress.pieces, cursor.scratch.len());
        assert!(progress.pieces > 0);
        bytes += progress.bytes;
        pieces += progress.pieces;
        slices += 1;
        worst = worst.max(progress.bytes);
        assert_eq!(cursor.uploaded_bytes(), bytes);
        assert_eq!(cursor.remaining_bytes(), image.bytes() - bytes);
        assert_eq!(fake.written.as_slice(), &image.payload[..bytes]);
        assert!(fake.fences > fences, "a returned slice is fenced");
    }
    assert!(cursor.is_done());
    assert_eq!(bytes, image.bytes());
    assert_eq!(pieces, cursor.pieces_sent());
    assert_eq!(slices, cursor.slices());
    assert_eq!(worst, cursor.worst_slice_bytes());
    assert_eq!(fake.writes, pieces);
    assert_eq!(fake.fences, slices, "one fence per bounded slice");
    assert_eq!(fake.written, image.payload);
    assert_scattered_destination(&fake, &image);

    cursor.finish_with(&mut fake).expect("a complete upload");
    assert!(cursor.is_finished());
    let fences = fake.fences;
    let writes = fake.writes;
    cursor.finish_with(&mut fake).expect("finish is idempotent");
    assert_eq!(fake.fences, fences, "a repeated finish waits nothing");
    let error = cursor
        .advance_with(&mut fake, &image, 7)
        .unwrap_err()
        .to_string();
    assert!(error.contains("finished"), "{error}");
    assert_eq!(fake.writes, writes, "consumption is never restarted");
}

#[test]
fn a_budget_can_split_a_physical_piece_without_restarting() {
    let mut fake = FakeCopy::new(64, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let before = fake.writes;
    let mut cursor = upload_cursor(&image, 16);
    assert!(
        cursor.plan[0].len > 5,
        "the first planned piece is larger than one budget"
    );
    let error = cursor
        .advance_with(&mut fake, &image, 0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("nonzero"), "{error}");
    assert_eq!(cursor.uploaded_bytes(), 0);
    assert_eq!(fake.writes, before);

    let first = cursor
        .advance_with(&mut fake, &image, 5)
        .expect("a split first piece");
    assert_eq!(first.bytes, 5);
    assert_eq!(first.pieces, 1);
    assert_eq!(cursor.uploaded_bytes(), 5);
    assert_eq!(fake.written.as_slice(), &image.payload[..5]);
    assert_eq!(fake.writes, before + 1);

    let error = cursor.finish_with(&mut fake).unwrap_err().to_string();
    assert!(error.contains("to send"), "{error}");
    assert_eq!(
        cursor.uploaded_bytes(),
        5,
        "finish before done sends nothing"
    );

    let error = cursor
        .advance_with(&mut fake, &image, 0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("nonzero"), "{error}");
    assert_eq!(cursor.uploaded_bytes(), 5, "a zero budget does not reset");
    assert_eq!(fake.writes, before + 1);

    let second = cursor
        .advance_with(&mut fake, &image, 5)
        .expect("resume inside the same physical piece");
    assert_eq!(second.bytes, 5);
    assert_eq!(cursor.uploaded_bytes(), 10);
    assert_eq!(fake.written.as_slice(), &image.payload[..10]);
    while !cursor.is_done() {
        let progress = cursor
            .advance_with(&mut fake, &image, 5)
            .expect("another bounded slice");
        assert!(progress.bytes > 0 && progress.bytes <= 5);
    }
    assert_eq!(fake.written, image.payload);
    assert_scattered_destination(&fake, &image);
    cursor.finish_with(&mut fake).expect("a complete upload");
}

#[test]
fn upload_begin_validates_image_and_destination_once_before_io() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let writes = fake.writes;

    let error = upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &image, 0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("staging"), "{error}");

    let mut corrupt =
        HostImage::allocate(geometry().shape(image.shape.whole_pages).unwrap()).unwrap();
    corrupt.payload.copy_from_slice(&image.payload);
    corrupt.seal().unwrap();
    corrupt.payload[0] ^= 0xFF;
    let error = upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &corrupt, 16)
        .unwrap_err()
        .to_string();
    assert!(error.contains("digest"), "{error}");

    let mut short =
        HostImage::allocate(geometry().shape(image.shape.whole_pages).unwrap()).unwrap();
    short.payload.copy_from_slice(&image.payload);
    short.seal().unwrap();
    short.payload.pop();
    let error = upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &short, 16)
        .unwrap_err()
        .to_string();
    assert!(error.contains("holds"), "{error}");

    let row_geometry = Geometry::new(&planes(), PAGE_TOKENS, ROW_BYTES / 2).unwrap();
    let error = upload_cursor_image(&row_geometry, &DEST_PAGES, DEST_ROW, &image, 16)
        .unwrap_err()
        .to_string();
    assert!(error.contains("shape"), "{error}");

    let error = upload_cursor_image(&geometry(), &[20, 22, 22], DEST_ROW, &image, 16)
        .unwrap_err()
        .to_string();
    assert!(error.contains("twice"), "{error}");

    let error = upload_cursor_image(&geometry(), &[20, 22, 32], DEST_ROW, &image, 16)
        .unwrap_err()
        .to_string();
    assert!(error.contains("past plane"), "{error}");

    let row_only =
        gather_image(&mut fake, &geometry(), &[], SOURCE_ROW, None).expect("a row-only gather");
    let last = u64::MAX - ROW_BYTES as u64 + 1;
    let error = upload_cursor_image(&geometry(), &[], last, &row_only, 16)
        .unwrap_err()
        .to_string();
    assert!(error.contains("end device address overflows"), "{error}");
    assert_eq!(
        fake.writes, writes,
        "no preparation refusal issued a device write"
    );

    // The one-time validation is bound to this image, not to its shape: a
    // different rank-local payload is refused before any copy.
    let mut other = FakeCopy::new(16, 16);
    seed(&mut other);
    for byte in &mut other.mem[0x1000..0x1100] {
        *byte ^= 0x5A;
    }
    let other_image = gather(&mut other);
    let mut cursor = upload_cursor(&image, 16);
    let error = cursor
        .advance_with(&mut fake, &other_image, 7)
        .unwrap_err()
        .to_string();
    assert!(error.contains("different image"), "{error}");
    assert_eq!(fake.writes, writes, "a mismatched image writes nothing");
    assert_eq!(cursor.uploaded_bytes(), 0);
    let progress = cursor
        .advance_with(&mut fake, &image, 7)
        .expect("the prepared image still resumes");
    assert!(progress.bytes > 0);
}

#[test]
fn a_failed_upload_slice_is_terminal_and_drains() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let mut cursor = upload_cursor(&image, 16);
    fake.fail_write_at = Some(3);

    let error = loop {
        match cursor.advance_with(&mut fake, &image, 7) {
            Ok(_) => assert!(cursor.slices() < 3, "the injection must hit"),
            Err(error) => break error.to_string(),
        }
    };
    assert!(error.contains("injected"), "{error}");
    assert!(cursor.is_failed());
    assert!(!cursor.is_done());
    assert!(cursor.uploaded_bytes() > 0);
    assert!(
        fake.fences >= cursor.slices(),
        "the partial slice is drained"
    );

    let writes = fake.writes;
    let fences = fake.fences;
    let error = cursor
        .advance_with(&mut fake, &image, 7)
        .unwrap_err()
        .to_string();
    assert!(error.contains("failed"), "{error}");
    assert_eq!(fake.writes, writes, "a failed cursor never resumes");
    let error = cursor.finish_with(&mut fake).unwrap_err().to_string();
    assert!(error.contains("failed"), "{error}");
    assert_eq!(fake.writes, writes);
    assert_eq!(fake.fences, fences, "refusals issue no I/O");
}

#[test]
fn a_failed_terminal_fence_is_terminal() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let mut cursor = upload_cursor(&image, 16);
    fake.fail_fence_at = Some(1);

    let error = cursor
        .advance_with(&mut fake, &image, 7)
        .unwrap_err()
        .to_string();
    assert!(error.contains("injected"), "{error}");
    assert!(cursor.is_failed());
    assert_eq!(
        cursor.uploaded_bytes(),
        0,
        "a slice is consumed only after its fence returns"
    );

    let writes = fake.writes;
    let fences = fake.fences;
    let error = cursor
        .advance_with(&mut fake, &image, 7)
        .unwrap_err()
        .to_string();
    assert!(error.contains("failed"), "{error}");
    let error = cursor.finish_with(&mut fake).unwrap_err().to_string();
    assert!(error.contains("failed"), "{error}");
    assert_eq!(fake.writes, writes);
    assert_eq!(fake.fences, fences);
}

#[test]
fn upload_finish_accepts_only_a_fully_fenced_image() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let mut cursor = upload_cursor(&image, 16);

    let error = cursor.finish_with(&mut fake).unwrap_err().to_string();
    assert!(error.contains("to send"), "{error}");
    assert!(!cursor.is_failed());
    assert_eq!(fake.writes, 0);
    assert_eq!(fake.fences, 0);

    let total = cursor.total_bytes();
    let first = cursor
        .advance_with(&mut fake, &image, total - 1)
        .expect("all but the last byte");
    assert_eq!(first.bytes, total - 1);
    assert!(!first.done);
    let error = cursor.finish_with(&mut fake).unwrap_err().to_string();
    assert!(error.contains("to send"), "{error}");
    assert_eq!(cursor.uploaded_bytes(), total - 1);

    let last = cursor
        .advance_with(&mut fake, &image, 1)
        .expect("the final byte");
    assert_eq!(last.bytes, 1);
    assert!(last.done);
    assert!(cursor.is_done());
    cursor.finish_with(&mut fake).expect("a complete image");
    assert!(cursor.is_finished());
    let fences = fake.fences;
    cursor.finish_with(&mut fake).expect("finish is idempotent");
    assert_eq!(fake.fences, fences);
}

#[test]
fn a_full_budget_cursor_matches_synchronous_scatter() {
    let mut sliced = FakeCopy::new(16, 16);
    seed(&mut sliced);
    let image = gather(&mut sliced);
    let mut direct = FakeCopy::new(16, 16);
    seed(&mut direct);
    sliced.writes = 0;
    sliced.fences = 0;
    sliced.written.clear();
    direct.writes = 0;
    direct.fences = 0;
    direct.written.clear();

    scatter_image(&mut direct, &geometry(), &DEST_PAGES, DEST_ROW, &image)
        .expect("the synchronous path");
    let mut cursor = upload_cursor(&image, 16);
    let progress = cursor
        .advance_with(&mut sliced, &image, usize::MAX)
        .expect("one unbounded slice");
    assert_eq!(progress.bytes, image.bytes());
    assert_eq!(progress.pieces, cursor.planned_pieces());
    assert!(progress.done);
    cursor.finish_with(&mut sliced).expect("a complete upload");

    assert_eq!(cursor.slices(), 1);
    assert_eq!(cursor.worst_slice_bytes(), image.bytes());
    assert_eq!(sliced.mem, direct.mem);
    assert_eq!(sliced.written, direct.written);
    assert_eq!(sliced.writes, direct.writes);
    assert_eq!(sliced.fences, direct.fences);
    assert_eq!(sliced.fences, 1, "the synchronous path waits once");
    assert_scattered_destination(&sliced, &image);
}

#[derive(Debug, PartialEq, Eq)]
enum MockOp {
    Copy(usize),
    Record(u64),
    Sync(u64),
    StreamSync,
}

struct MockD2h {
    mem: Vec<u8>,
    ops: Vec<MockOp>,
    copies: usize,
    records: usize,
    syncs: usize,
    stream_syncs: usize,
    fail_copy_at: Option<usize>,
    fail_record_at: Option<usize>,
    fail_sync_at: Option<usize>,
    fail_stream_sync: bool,
}

impl MockD2h {
    fn new(mem: Vec<u8>) -> Self {
        Self {
            mem,
            ops: Vec::new(),
            copies: 0,
            records: 0,
            syncs: 0,
            stream_syncs: 0,
            fail_copy_at: None,
            fail_record_at: None,
            fail_sync_at: None,
            fail_stream_sync: false,
        }
    }
}

impl super::super::readback::PinnedD2hOps for MockD2h {
    fn copy_dtoh_async(&mut self, _stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
        self.copies += 1;
        self.ops.push(MockOp::Copy(dst.len()));
        if self.fail_copy_at == Some(self.copies) {
            bail!("injected D2H copy failure at copy {}", self.copies);
        }
        let at = usize::try_from(src).expect("mock address fits usize");
        dst.copy_from_slice(&self.mem[at..at + dst.len()]);
        Ok(())
    }

    fn event_record(&mut self, event: u64, _stream: u64) -> Result<()> {
        self.records += 1;
        self.ops.push(MockOp::Record(event));
        if self.fail_record_at == Some(self.records) {
            bail!("injected D2H event_record failure at {}", self.records);
        }
        Ok(())
    }

    fn event_sync(&mut self, event: u64) -> Result<()> {
        self.syncs += 1;
        self.ops.push(MockOp::Sync(event));
        if self.fail_sync_at == Some(self.syncs) {
            bail!("injected D2H event_sync failure at {}", self.syncs);
        }
        Ok(())
    }

    fn stream_sync(&mut self, _stream: u64) -> Result<()> {
        self.stream_syncs += 1;
        self.ops.push(MockOp::StreamSync);
        if self.fail_stream_sync {
            bail!("injected D2H stream_sync failure");
        }
        Ok(())
    }
}

#[test]
fn batched_d2h_gather_collapses_syncs_overlaps_halves_and_matches_unbatched() {
    // 128 fragmented 64 KiB plane pieces (8 MiB = 2 double-buffered 4 MiB
    // batches) + 128 KiB state row.
    const PIECE_LEN: usize = 64 * 1024;
    const ROW_LEN: usize = 128 * 1024;
    const CHUNK: usize = 8 * 1024 * 1024;
    const NUM_PLANES: usize = 128;

    let mut mem = vec![0u8; NUM_PLANES * PIECE_LEN + ROW_LEN];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(97) ^ (i >> 6)).wrapping_add(13) & 0xFF) as u8;
    }
    let mut plan = Vec::with_capacity(NUM_PLANES + 1);
    for p in 0..NUM_PLANES {
        plan.push(Piece {
            logical: p * PIECE_LEN,
            va: (p * PIECE_LEN) as u64,
            len: PIECE_LEN,
            site: CopySite::Plane,
        });
    }
    plan.push(Piece {
        logical: NUM_PLANES * PIECE_LEN,
        va: (NUM_PLANES * PIECE_LEN) as u64,
        len: ROW_LEN,
        site: CopySite::Row,
    });

    let shape = ImageShape {
        page_tokens: 128,
        whole_pages: NUM_PLANES,
        row_bytes: ROW_LEN,
        plane_widths: vec![PIECE_LEN as u64],
    };

    // Unbatched reference via FakeCopy.
    let mut fake = FakeCopy {
        mem: mem.clone(),
        window: vec![0; CHUNK],
        read_chunk: CHUNK,
        write_chunk: CHUNK,
        reads: 0,
        writes: 0,
        fences: 0,
        sites: Vec::new(),
        written: Vec::new(),
        fail_write_at: None,
        fail_fence_at: None,
    };
    let mut expected_img = HostImage::empty(shape.clone(), None).unwrap();
    let expected_digest = gather_plan_unbatched(&mut fake, &plan, &mut expected_img).unwrap();

    // Batched double-buffered D2H via `gather_plan_batched_with`.
    let mut mock = MockD2h::new(mem);
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut quiesced = true;
    let mut actual_img = HostImage::empty(shape, None).unwrap();
    let actual_digest = gather_plan_batched_with(
        &mut mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut actual_img,
        &mut quiesced,
    )
    .unwrap();

    assert!(quiesced);
    assert_eq!(pending, [false, false]);
    assert_eq!(actual_digest, expected_digest);
    assert_eq!(actual_img.payload, expected_img.payload);
    // 128 planes (2 x 4 MiB batches) + 2 row copies = 130 copies,
    // collapsed from 130 event syncs down to 3 (2 plane batches + 1 row agree).
    assert_eq!(mock.copies, NUM_PLANES + 2);
    assert_eq!(mock.records, 3);
    assert_eq!(mock.syncs, 3);

    // Prove true double-buffering: batch 1's Record(11) is enqueued BEFORE
    // batch 0's Sync(10)!
    let pos_rec0 = mock
        .ops
        .iter()
        .position(|op| *op == MockOp::Record(10))
        .unwrap();
    let pos_rec1 = mock
        .ops
        .iter()
        .position(|op| *op == MockOp::Record(11))
        .unwrap();
    let pos_sync0 = mock
        .ops
        .iter()
        .position(|op| *op == MockOp::Sync(10))
        .unwrap();
    let pos_sync1 = mock
        .ops
        .iter()
        .position(|op| *op == MockOp::Sync(11))
        .unwrap();
    assert!(
        pos_rec0 < pos_rec1 && pos_rec1 < pos_sync0 && pos_sync0 < pos_sync1,
        "batch 1 must be enqueued before waiting on batch 0"
    );
}

#[test]
fn batched_d2h_gather_recovers_from_unlanded_plane_and_row_faults() {
    // 10 plane pieces of 16 B across 2 batches (chunk = 64 B, so batch 0 holds
    // 4 pieces = 64 B, batch 1 holds 4 pieces, batch 2 holds 2 pieces) + 32 B row.
    const CHUNK: usize = 64;
    let mut mem = vec![0u8; 10 * 16 + 32];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(29).wrapping_add(5);
    }
    let mut plan = Vec::new();
    for p in 0..10usize {
        plan.push(Piece {
            logical: p * 16,
            va: (p * 16) as u64,
            len: 16,
            site: CopySite::Plane,
        });
    }
    plan.push(Piece {
        logical: 160,
        va: 160,
        len: 32,
        site: CopySite::Row,
    });
    let shape = ImageShape {
        page_tokens: 4,
        whole_pages: 10,
        row_bytes: 32,
        plane_widths: vec![16],
    };

    // Fault plane copy #2 (inside batch 0 while batch 1 is ALREADY pre-enqueued!)
    // AND fault row copy #1 with zeros (testing single-fence Agree recopy).
    let _plane_fault = super::super::readback::fault::install(
        super::super::readback::fault::Plan::parse("park-plane:unlanded:2:1").unwrap(),
    );
    let mut mock = MockD2h::new(mem.clone());
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut quiesced = true;
    let mut actual_img = HostImage::empty(shape.clone(), None).unwrap();
    let digest = gather_plan_batched_with(
        &mut mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut actual_img,
        &mut quiesced,
    )
    .unwrap();
    drop(_plane_fault);

    assert!(quiesced);
    assert_eq!(pending, [false, false]);
    assert_eq!(actual_img.payload, mem);
    assert_eq!(digest, xxhash_rust::xxh3::xxh3_128(&mem).to_le_bytes());

    // Now fault ParkStateRow's first copy with zeros: single-fence Agree must
    // detect the disagreement and recopy until two consecutive copies match.
    let _row_fault = super::super::readback::fault::install(
        super::super::readback::fault::Plan::parse("park-state-row:zeros:1:1").unwrap(),
    );
    let mut mock2 = MockD2h::new(mem.clone());
    let mut img2 = HostImage::empty(shape, None).unwrap();
    let digest2 = gather_plan_batched_with(
        &mut mock2,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut img2,
        &mut quiesced,
    )
    .unwrap();
    assert!(quiesced);
    assert_eq!(img2.payload, mem);
    assert_eq!(digest2, digest);
    // 10 planes + 3 row copies (copy 0 faulted zeros, copy 1 good, copy 2 good agrees).
    assert_eq!(mock2.copies, 13);
}

#[test]
fn batched_d2h_gather_handles_unaligned_pieces_and_sentinel_payload_bytes() {
    // Mix odd piece lengths (5, 7, 13, 1, 9 bytes) and embed both sentinel
    // patterns directly in the real data so the recopy-as-data path is proven.
    let lens = [5usize, 7, 13, 1, 9];
    let total_plane: usize = lens.iter().sum();
    let row_len = 13usize;
    let mut mem = vec![0x42u8; total_plane + row_len];
    // Embed SENTINELS[0] (0xA5C3_5A3C) inside piece 2 (13 bytes).
    mem[5 + 7..5 + 7 + 4].copy_from_slice(&0xA5C3_5A3Cu32.to_le_bytes());
    // Embed SENTINELS[1] (0x3C5A_C3A5) inside the row.
    mem[total_plane..total_plane + 4].copy_from_slice(&0x3C5A_C3A5u32.to_le_bytes());

    let mut plan = Vec::new();
    let mut off = 0usize;
    for &len in &lens {
        plan.push(Piece {
            logical: off,
            va: off as u64,
            len,
            site: CopySite::Plane,
        });
        off += len;
    }
    plan.push(Piece {
        logical: off,
        va: off as u64,
        len: row_len,
        site: CopySite::Row,
    });

    let shape = ImageShape {
        page_tokens: 1,
        whole_pages: 1,
        row_bytes: row_len,
        plane_widths: vec![total_plane as u64],
    };
    let mut mock = MockD2h::new(mem.clone());
    let mut buf = vec![0u8; 2 * 64];
    let mut pending = [false; 2];
    let mut quiesced = true;
    let mut img = HostImage::empty(shape, None).unwrap();
    let digest = gather_plan_batched_with(
        &mut mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        64,
        &plan,
        &mut img,
        &mut quiesced,
    )
    .unwrap();
    assert!(quiesced);
    assert_eq!(pending, [false, false]);
    assert_eq!(img.payload, mem);
    assert_eq!(digest, xxhash_rust::xxh3::xxh3_128(&mem).to_le_bytes());
}

#[test]
fn batched_d2h_error_drains_or_poisons_and_drop_guards_read_pending() {
    let plan = vec![
        Piece {
            logical: 0,
            va: 0,
            len: 32,
            site: CopySite::Plane,
        },
        Piece {
            logical: 32,
            va: 32,
            len: 32,
            site: CopySite::Plane,
        },
    ];
    let shape = ImageShape {
        page_tokens: 4,
        whole_pages: 2,
        row_bytes: 0,
        plane_widths: vec![32],
    };

    // 1) Mid-batch copy failure with healthy stream_sync: quiesced == true.
    let mut mock = MockD2h::new(vec![7u8; 64]);
    mock.fail_copy_at = Some(2);
    let mut buf = vec![0u8; 128];
    let mut pending = [false; 2];
    let mut quiesced = false;
    let mut img = HostImage {
        shape: shape.clone(),
        payload: Vec::with_capacity(64),
        digest: [0; 16],
    };
    assert!(gather_plan_batched_with(
        &mut mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        64,
        &plan,
        &mut img,
        &mut quiesced,
    )
    .is_err());
    assert!(quiesced);
    assert_eq!(pending, [false, false]);
    assert_eq!(mock.stream_syncs, 1);

    // 2) event_record failure + failed stream_sync: quiesced == false and
    //    read_pending remains armed.
    let mut mock2 = MockD2h::new(vec![7u8; 64]);
    mock2.fail_record_at = Some(1);
    mock2.fail_stream_sync = true;
    let mut pending2 = [false; 2];
    let mut quiesced2 = true;
    let mut img2 = HostImage {
        shape,
        payload: Vec::with_capacity(64),
        digest: [0; 16],
    };
    assert!(gather_plan_batched_with(
        &mut mock2,
        1,
        [10, 11],
        &mut pending2,
        &mut buf,
        64,
        &plan,
        &mut img2,
        &mut quiesced2,
    )
    .is_err());
    assert!(!quiesced2);
    assert!(pending2[0]);

    struct Lifetime<'a>(&'a std::cell::Cell<bool>);
    impl Drop for Lifetime<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let freed = std::cell::Cell::new(false);
    let before = FAULT_STOPS.with(|count| count.get());
    let staging = Staging {
        pinned: ManuallyDrop::new(Lifetime(&freed)),
        read_stream: 1,
        read_events: [2, 7],
        read_pending: [true, false],
        source_event: 3,
        write_stream: 4,
        write_events: [5, 6],
        write_pending: [false; 2],
        write_used: [0; 2],
        write_cursor: 0,
        faulted: false,
    };
    drop(staging);
    assert!(!freed.get(), "pending D2H DMA must retain pinned staging");
    assert_eq!(FAULT_STOPS.with(|count| count.get()), before + 1);
    let origin = LAST_FAULT_STOP.with(|last| last.borrow().clone());
    assert!(
        origin
            .as_deref()
            .is_some_and(|at| at.contains("dropped with D2H")),
        "{origin:?}"
    );
}

#[test]
fn pack_plane_read_batches_respects_target_and_large_single_piece() {
    let chunk = 32 << 20;
    let mut out_pieces = Vec::new();
    let mut out_ranges = Vec::new();
    // Mix small 1 MiB pieces and one 10 MiB contiguous run (> 4 MiB target,
    // <= 32 MiB chunk).
    let planes = vec![
        Piece {
            logical: 0,
            va: 0,
            len: 2 << 20,
            site: CopySite::Plane,
        },
        Piece {
            logical: 2 << 20,
            va: 2 << 20,
            len: 2 << 20,
            site: CopySite::Plane,
        },
        Piece {
            logical: 4 << 20,
            va: 4 << 20,
            len: 10 << 20,
            site: CopySite::Plane,
        },
        Piece {
            logical: 14 << 20,
            va: 14 << 20,
            len: 1 << 20,
            site: CopySite::Plane,
        },
    ];
    pack_plane_read_batches(&planes, chunk, &mut out_pieces, &mut out_ranges).unwrap();
    assert_eq!(
        out_ranges,
        vec![(0..2, 0), (2..3, 4 << 20), (3..4, 14 << 20)]
    );
    assert_eq!(out_pieces[0].offset, 0);
    assert_eq!(out_pieces[1].offset, 2 << 20);
    assert_eq!(out_pieces[2].offset, 0);
    assert_eq!(out_pieces[3].offset, 0);

    // Oversized piece past `chunk` is refused cleanly.
    let too_big = [Piece {
        logical: 0,
        va: 0,
        len: chunk + 1,
        site: CopySite::Plane,
    }];
    assert!(pack_plane_read_batches(&too_big, chunk, &mut out_pieces, &mut out_ranges).is_err());
}

#[test]
fn a_recycled_payload_gathers_the_same_image_into_the_same_allocation() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let fresh = gather(&mut fake);
    assert_eq!(fresh.footprint(), fresh.bytes(), "a fresh payload is exact");

    // A larger spare full of stale bytes: the gather must clear it and append
    // exactly the new image, never keep a stale byte past the packed length.
    let mut spare = vec![0xee; fresh.bytes() + 37];
    spare.truncate(5);
    let spare_ptr = spare.as_ptr();
    let spare_capacity = spare.capacity();
    let recycled = gather_image(
        &mut fake,
        &geometry(),
        &SOURCE_PAGES,
        SOURCE_ROW,
        Some(spare),
    )
    .expect("a gather into a recycled payload");
    assert_eq!(recycled.payload, fresh.payload);
    assert_eq!(recycled.digest, fresh.digest);
    assert_eq!(recycled.bytes(), fresh.bytes());
    assert_eq!(recycled.payload.as_ptr(), spare_ptr, "the spare is reused");
    assert_eq!(recycled.footprint(), spare_capacity);
    recycled.validate().expect("a recycled image validates");
    scatter(&mut fake, &recycled);

    let payload = recycled.into_payload();
    assert_eq!(payload.as_ptr(), spare_ptr, "the payload is handed back");
    assert_eq!(payload.capacity(), spare_capacity);
}

#[test]
fn a_short_spare_is_freed_and_the_payload_is_reserved_exactly() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let fresh = gather(&mut fake);
    let short: Vec<u8> = Vec::with_capacity(fresh.bytes() - 1);
    let image = gather_image(
        &mut fake,
        &geometry(),
        &SOURCE_PAGES,
        SOURCE_ROW,
        Some(short),
    )
    .expect("a gather with a short spare");
    assert_eq!(image.payload, fresh.payload);
    assert_eq!(image.digest, fresh.digest);
    assert_eq!(image.footprint(), fresh.bytes());
}

#[test]
fn a_failed_gather_consumes_its_spare() {
    let mut fake = FakeCopy::new(64, 16);
    seed(&mut fake);
    let spare = vec![0u8; 4096];
    let error = gather_image(&mut fake, &geometry(), &[5, 32], SOURCE_ROW, Some(spare))
        .unwrap_err()
        .to_string();
    assert!(error.contains("past plane"), "{error}");
}

#[test]
fn a_batched_gather_into_a_recycled_payload_matches_a_fresh_one() {
    const PIECE_LEN: usize = 4096;
    const ROW_LEN: usize = 1024;
    const PAGES: usize = 24;
    const CHUNK: usize = 16 * 1024;
    let mut mem = vec![0u8; PAGES * PIECE_LEN + ROW_LEN];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = (i.wrapping_mul(2_654_435_761) >> 13) as u8;
    }
    let mut plan: Vec<Piece> = (0..PAGES)
        .map(|p| Piece {
            logical: p * PIECE_LEN,
            va: (p * PIECE_LEN) as u64,
            len: PIECE_LEN,
            site: CopySite::Plane,
        })
        .collect();
    plan.push(Piece {
        logical: PAGES * PIECE_LEN,
        va: (PAGES * PIECE_LEN) as u64,
        len: ROW_LEN,
        site: CopySite::Row,
    });
    let shape = ImageShape {
        page_tokens: 128,
        whole_pages: PAGES,
        row_bytes: ROW_LEN,
        plane_widths: vec![PIECE_LEN as u64],
    };
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut run = |spare: Option<Vec<u8>>| {
        let mut image = HostImage::empty(shape.clone(), spare).unwrap();
        let mut mock = MockD2h::new(mem.clone());
        let mut pending = [false; 2];
        let mut quiesced = true;
        let digest = gather_plan_batched_with(
            &mut mock,
            1,
            [10, 11],
            &mut pending,
            &mut buf,
            CHUNK,
            &plan,
            &mut image,
            &mut quiesced,
        )
        .unwrap();
        image.seal_with_digest(digest).unwrap();
        image
    };
    let fresh = run(None);
    let spare = vec![0x5a; mem.len() + 100];
    let spare_ptr = spare.as_ptr();
    let recycled = run(Some(spare));
    assert_eq!(recycled.payload, mem);
    assert_eq!(recycled.payload, fresh.payload);
    assert_eq!(recycled.digest, fresh.digest);
    assert_eq!(recycled.payload.as_ptr(), spare_ptr);
    recycled.validate().unwrap();
}

/// CPU replay of one 104k-token park on the builder's TP4 geometry: 815 pages
/// of 117,504 B plus a 1 MiB row (96,814,336 B), gathered through the real
/// batched D2H path with the memcpy mock and 32 MiB staging halves.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn park_gather_recycled_buffer_report() {
    use std::time::Instant;
    const PAGES: usize = 815;
    const WIDTH: usize = 117_504;
    const ROW: usize = 1 << 20;
    const CHUNK: usize = 32 << 20;
    const RUNS: usize = 9;
    let total = PAGES * WIDTH + ROW;
    let mut mem = vec![0u8; total];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = (i.wrapping_mul(2_654_435_761) >> 13) as u8;
    }
    let mut plan: Vec<Piece> = (0..PAGES)
        .map(|p| Piece {
            logical: p * WIDTH,
            va: (p * WIDTH) as u64,
            len: WIDTH,
            site: CopySite::Plane,
        })
        .collect();
    plan.push(Piece {
        logical: PAGES * WIDTH,
        va: (PAGES * WIDTH) as u64,
        len: ROW,
        site: CopySite::Row,
    });
    let shape = ImageShape {
        page_tokens: 128,
        whole_pages: PAGES,
        row_bytes: ROW,
        plane_widths: vec![WIDTH as u64],
    };
    let mut staging = vec![0u8; 2 * CHUNK];
    let mut ops = MockD2h::new(mem.clone());
    let mut gather = |spare: Option<Vec<u8>>| -> (HostImage, u128) {
        ops.ops.clear();
        let mut pending = [false; 2];
        let mut quiesced = true;
        let started = Instant::now();
        let mut image = HostImage::empty(shape.clone(), spare).unwrap();
        let digest = gather_plan_batched_with(
            &mut ops,
            1,
            [2, 3],
            &mut pending,
            &mut staging,
            CHUNK,
            &plan,
            &mut image,
            &mut quiesced,
        )
        .unwrap();
        image.seal_with_digest(digest).unwrap();
        (image, started.elapsed().as_micros())
    };
    let stats = |mut samples: Vec<u128>| -> (u128, u128) {
        samples.sort_unstable();
        (samples[0], samples[samples.len() / 2])
    };

    let mut fresh = Vec::new();
    let mut drops = Vec::new();
    let mut recycled = Vec::new();
    let (image, _) = gather(None);
    let mut spare = Some(image.into_payload());
    for run in 0..RUNS + 2 {
        let (image, fresh_us) = gather(None);
        let dropped = Instant::now();
        drop(image);
        let drop_us = dropped.elapsed().as_micros();
        let (image, recycled_us) = gather(spare.take());
        assert_eq!(image.bytes(), total);
        assert_eq!(&image.payload[..], &mem[..]);
        spare = Some(image.into_payload());
        // The first two rounds warm the allocator and the mock.
        if run >= 2 {
            fresh.push(fresh_us);
            drops.push(drop_us);
            recycled.push(recycled_us);
        }
    }
    let mut dst = vec![0u8; total];
    let memcpy: Vec<u128> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            for (d, s) in dst.chunks_mut(4 << 20).zip(mem.chunks(4 << 20)) {
                d.copy_from_slice(s);
            }
            std::hint::black_box(&dst);
            started.elapsed().as_micros()
        })
        .collect();
    let report = |name: &str, samples: Vec<u128>| {
        let (min, median) = stats(samples);
        println!("[ park-bench ] {name}: min_us={min} median_us={median} runs={RUNS}");
    };
    println!("[ park-bench ] bytes={total}");
    report("gather fresh payload", fresh);
    report("gather recycled payload", recycled);
    report("mock dma memcpy", memcpy);
    report("drop 96 MB image", drops);
}
