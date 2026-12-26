use super::*;

#[test]
fn streaming_upload_digest_rejects_corrupt_payload_at_first_middle_last_and_mid_flight_bitflip() {
    let mut seed_copy = FakeCopy::new(16, 16);
    seed(&mut seed_copy);
    let good = gather(&mut seed_copy);
    let len = good.payload.len();
    assert!(len >= 32);

    // First byte, middle byte, and final byte corrupted before upload_begin.
    for flip_at in [0usize, len / 2, len - 1] {
        let mut fake = FakeCopy::new(16, 16);
        let mut corrupt =
            HostImage::allocate(geometry().shape(good.shape.whole_pages).unwrap()).unwrap();
        corrupt.payload.copy_from_slice(&good.payload);
        corrupt.seal().unwrap();
        corrupt.payload[flip_at] ^= 0x80;

        let mut cursor = upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &corrupt, 16)
            .expect("structural validation passes without scanning payload");
        assert_eq!(fake.writes, 0);

        let mut slices_ok = 0usize;
        let mut err = None;
        while !cursor.is_done() {
            match cursor.advance_with(&mut fake, &corrupt, 7) {
                Ok(slice) => {
                    assert!(!slice.done, "corrupt upload must never report done=true");
                    slices_ok += 1;
                }
                Err(error) => {
                    err = Some(error.to_string());
                    break;
                }
            }
        }
        let msg = err.expect("final slice must reject corrupted payload");
        assert!(msg.contains("digest"), "flip_at={flip_at}: {msg}");
        assert!(slices_ok > 0, "earlier slices ran before final check");
        assert_eq!(
            fake.fences,
            slices_ok + 1,
            "final failing slice must fence its H2D writes before returning"
        );
        assert!(cursor.is_failed());
        assert!(!cursor.is_done());
        assert!(cursor.advance_with(&mut fake, &corrupt, 7).is_err());
        assert!(cursor.finish_with(&mut fake).is_err());
    }

    // Mid-flight DRAM bit-flip occurring AFTER upload_begin and slice 1:
    // previously invisible to upload_begin-only validation, now caught.
    let mut fake = FakeCopy::new(16, 16);
    let mut mutating =
        HostImage::allocate(geometry().shape(good.shape.whole_pages).unwrap()).unwrap();
    mutating.payload.copy_from_slice(&good.payload);
    mutating.seal().unwrap();
    let mut cursor =
        upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &mutating, 16).expect("prepare");
    let first = cursor
        .advance_with(&mut fake, &mutating, 9)
        .expect("first slice succeeds");
    assert!(!first.done);
    mutating.payload[len - 3] ^= 0x01;
    let mut err = None;
    while !cursor.is_done() {
        match cursor.advance_with(&mut fake, &mutating, 9) {
            Ok(slice) => assert!(!slice.done),
            Err(error) => {
                err = Some(error.to_string());
                break;
            }
        }
    }
    let msg = err.expect("mid-flight bit-flip must be caught on final slice");
    assert!(msg.contains("digest"), "{msg}");
    assert!(cursor.is_failed());
    assert!(cursor.finish_with(&mut fake).is_err());
}

#[test]
fn streaming_upload_digest_matches_oneshot_across_arbitrary_slice_budgets() {
    let mut seed_copy = FakeCopy::new(16, 16);
    seed(&mut seed_copy);
    let image = gather(&mut seed_copy);

    for budget in [1usize, 3, 7, 16, 63, usize::MAX] {
        let mut fake = FakeCopy::new(16, 16);
        let mut cursor =
            upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &image, 16).unwrap();
        while !cursor.is_done() {
            let slice = cursor.advance_with(&mut fake, &image, budget).unwrap();
            assert!(slice.bytes > 0 && slice.bytes <= budget);
        }
        assert!(cursor.digest_verified);
        assert!(!cursor.is_failed());
        cursor.finish_with(&mut fake).unwrap();
        assert_scattered_destination(&fake, &image);
    }
}

#[test]
fn staging_write_hashing_matches_oneshot_across_multi_stripe_and_half_flips() {
    // Mix sub-stripe (< 64 KiB), exact-stripe (64 KiB), and multi-stripe
    // (> 64 KiB) pieces across double-buffered 512 KiB halves.
    const CHUNK: usize = 512 << 10;
    let piece_lens: [usize; 7] = [
        13,
        4096,
        COPY_HASH_STRIPE_BYTES,
        COPY_HASH_STRIPE_BYTES * 3 + 17,
        300 << 10,
        COPY_HASH_STRIPE_BYTES * 2 + 5,
        190 << 10,
    ];
    let total: usize = piece_lens.iter().sum();
    let mut payload = vec![0u8; total];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i.wrapping_mul(197) ^ (i >> 6) ^ 0x5A) as u8;
    }

    let mut mock = MockH2d::new(total);
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut used = [0usize; 2];
    let mut cursor = 0usize;
    let mut batch = Vec::new();
    let mut batch_bytes = 0usize;
    let mut scratch = Vec::new();
    let mut faulted = false;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();

    let mut offset = 0usize;
    for &len in &piece_lens {
        let src = &payload[offset..offset + len];
        staging_write_hashing_with(
            &mut mock,
            &mut buf,
            CHUNK,
            1,
            [10, 11],
            &mut pending,
            &mut used,
            &mut cursor,
            &mut batch,
            &mut batch_bytes,
            &mut scratch,
            &mut faulted,
            src,
            offset as u64,
            Some(&mut hasher),
        )
        .unwrap();
        offset += len;
    }
    staging_fence_with(
        &mut mock,
        &buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
    )
    .unwrap();
    assert!(!faulted);
    assert_eq!(mock.mem, payload);
    assert_eq!(
        hasher.digest128().to_le_bytes(),
        xxhash_rust::xxh3::xxh3_128(&payload).to_le_bytes()
    );
}

#[test]
fn upload_finish_refuses_unverified_digest_fail_closed() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    let mut cursor = UploadCursor::test_cursor(&image, true);
    cursor.digest_verified = false;
    let error = cursor
        .finish_with(&mut fake)
        .expect_err("finish must refuse a cursor whose digest was never verified")
        .to_string();
    assert!(error.contains("digest"), "{error}");
    assert!(cursor.is_failed());
    assert!(!cursor.is_finished());
}

#[test]
fn split_enqueue_and_complete_issues_zero_event_syncs_during_enqueue_and_matches_advance() {
    struct StagedCopy {
        ops: MockH2d,
        buf: Vec<u8>,
        chunk: usize,
        write_pending: [bool; 2],
        write_used: [usize; 2],
        write_cursor: usize,
        write_batch: Vec<(u64, usize, usize)>,
        write_batch_bytes: usize,
        write_sort_scratch: Vec<(u64, usize, usize)>,
        faulted: bool,
    }

    impl StagedCopy {
        fn new(mem_size: usize, chunk: usize) -> Self {
            Self {
                ops: MockH2d::new(mem_size),
                buf: vec![0u8; 2 * chunk],
                chunk,
                write_pending: [false; 2],
                write_used: [0; 2],
                write_cursor: 0,
                write_batch: Vec::new(),
                write_batch_bytes: 0,
                write_sort_scratch: Vec::new(),
                faulted: false,
            }
        }
    }

    impl CopyDevice for StagedCopy {
        fn read(&mut self, _len: usize, _va: u64, _site: CopySite) -> Result<&[u8]> {
            unreachable!("upload test")
        }

        fn write(&mut self, src: &[u8], va: u64) -> Result<()> {
            staging_write_with(
                &mut self.ops,
                &mut self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
                src,
                va,
            )
        }

        fn write_hashing(
            &mut self,
            src: &[u8],
            va: u64,
            hasher: &mut xxhash_rust::xxh3::Xxh3,
        ) -> Result<usize> {
            staging_write_hashing_with(
                &mut self.ops,
                &mut self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
                src,
                va,
                Some(hasher),
            )
        }

        fn flush_writes(&mut self) -> Result<usize> {
            staging_flush_writes_with(
                &mut self.ops,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }

        fn fence(&mut self) -> Result<()> {
            staging_fence_with(
                &mut self.ops,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }

        fn read_chunk(&self) -> usize {
            self.chunk
        }

        fn write_chunk(&self) -> usize {
            self.chunk
        }
    }

    // 48 pages x 64 KiB + 4 KiB row = 3,076 KiB uploaded in 1 MiB slices inside
    // a 4 MiB staging half (mirrors DSV4.1 quantum <= write_chunk / 4).
    const PAGES: usize = 48;
    const PAGE_BYTES: usize = 64 << 10;
    const ROW_B: usize = 4096;
    const CHUNK: usize = 4 << 20;
    const QUANTUM: usize = 1 << 20;
    let total = PAGES * PAGE_BYTES + ROW_B;
    let plane = KvPlane {
        va: 0,
        page_bytes: PAGE_BYTES as u64,
        pages: PAGES as u64,
        ..Default::default()
    };
    let geom = Geometry::new(&[plane], 128, ROW_B).unwrap();
    let shape = geom.shape(PAGES).unwrap();
    let mut image = HostImage::allocate(shape).unwrap();
    for (i, b) in image.payload.iter_mut().enumerate() {
        *b = (i.wrapping_mul(173) ^ (i >> 8) ^ 0x3A) as u8;
    }
    image.seal().unwrap();
    let dest: Vec<u32> = (0..PAGES as u32).rev().collect();
    let row_va = (PAGES * PAGE_BYTES) as u64;

    // 1) Reference synchronous `advance_with`.
    let mut ref_copy = StagedCopy::new(total, CHUNK);
    let mut ref_cursor = UploadCursor::prepare(&geom, &dest, row_va, &image, CHUNK).unwrap();
    while !ref_cursor.is_done() {
        ref_cursor
            .advance_with(&mut ref_copy, &image, QUANTUM)
            .unwrap();
    }
    ref_cursor.finish_with(&mut ref_copy).unwrap();

    // 2) Split overlapped `enqueue_with` + `complete_enqueued_with`.
    let mut copy = StagedCopy::new(total, CHUNK);
    let mut cursor = UploadCursor::prepare(&geom, &dest, row_va, &image, CHUNK).unwrap();
    let mut slices = 0usize;
    while !cursor.is_done() {
        let syncs_before = copy.ops.event_syncs;
        let records_before = copy.ops.event_records;
        let batches_before = copy.ops.batch_calls;
        let uploaded_before = cursor.uploaded_bytes();

        cursor.enqueue_with(&mut copy, &image, QUANTUM).unwrap();
        // All H2D DMA submitted and event recorded with ZERO blocking event_syncs.
        assert!(copy.ops.batch_calls > batches_before);
        assert_eq!(copy.ops.event_records, records_before + 1);
        assert_eq!(copy.ops.event_syncs, syncs_before);
        assert_eq!(cursor.uploaded_bytes(), uploaded_before);
        assert!(copy.write_pending[copy.write_cursor]);

        // Re-enqueue, advance, or finish while a slice is in flight must refuse.
        assert!(cursor.enqueue_with(&mut copy, &image, QUANTUM).is_err());
        assert!(cursor.advance_with(&mut copy, &image, QUANTUM).is_err());
        assert!(cursor.finish_with(&mut copy).is_err());

        // Now complete after simulated GPU decode finishes: waits exactly 1 event.
        let slice = cursor.complete_enqueued_with(&mut copy).unwrap();
        assert_eq!(copy.ops.event_syncs, syncs_before + 1);
        assert!(!copy.write_pending[0] && !copy.write_pending[1]);
        assert!(slice.bytes > 0 && slice.bytes <= QUANTUM);
        slices += 1;
    }
    cursor.finish_with(&mut copy).unwrap();
    assert_eq!(slices, ref_cursor.slices());
    assert_eq!(cursor.uploaded_bytes(), ref_cursor.uploaded_bytes());
    assert_eq!(copy.ops.mem, ref_copy.ops.mem);

    // 3) Corrupt payload still fails closed on final `complete_enqueued_with`.
    let mut corrupt = HostImage::allocate(geom.shape(PAGES).unwrap()).unwrap();
    corrupt.payload.copy_from_slice(&image.payload);
    corrupt.seal().unwrap();
    corrupt.payload[total - 11] ^= 0x40;
    let mut bad_copy = StagedCopy::new(total, CHUNK);
    let mut bad_cursor = UploadCursor::prepare(&geom, &dest, row_va, &corrupt, CHUNK).unwrap();
    let mut saw_digest = false;
    while !bad_cursor.is_done() {
        bad_cursor
            .enqueue_with(&mut bad_copy, &corrupt, QUANTUM)
            .unwrap();
        match bad_cursor.complete_enqueued_with(&mut bad_copy) {
            Ok(s) => assert!(!s.done),
            Err(err) => {
                assert!(err.to_string().contains("digest"), "{err}");
                saw_digest = true;
                break;
            }
        }
    }
    assert!(saw_digest);
    assert!(bad_cursor.is_failed());
    assert!(!bad_cursor.is_done());
    assert!(bad_cursor.finish_with(&mut bad_copy).is_err());

    // 4) Staging::ensure_idle_for_gather refuses while H2D write is pending.
    let mut staging = Staging {
        pinned: ManuallyDrop::new(vec![0u8; 64]),
        read_stream: 1,
        read_events: [2, 3],
        read_pending: [false; 2],
        source_event: 4,
        write_source_event: 8,
        write_stream: 5,
        write_events: [6, 7],
        write_pending: [true, false],
        write_used: [16, 0],
        write_cursor: 0,
        write_batch: Vec::new(),
        write_batch_bytes: 0,
        write_sort_scratch: Vec::new(),
        in_flight_leases: Vec::new(),
        h2d_batch_fallback: false,
        faulted: false,
    };
    let err = staging.ensure_idle_for_gather().unwrap_err().to_string();
    assert!(err.contains("in flight"), "{err}");
    staging.write_pending = [false; 2];
    staging.write_used = [0; 2];
    assert!(staging.ensure_idle_for_gather().is_ok());
}

#[test]
fn split_enqueue_error_drains_and_marks_cursor_terminal() {
    let mut fake = FakeCopy::new(16, 16);
    seed(&mut fake);
    let image = gather(&mut fake);
    fake.fail_write_at = Some(fake.writes + 2);
    let fences_before = fake.fences;
    let mut cursor = upload_cursor_image(&geometry(), &DEST_PAGES, DEST_ROW, &image, 16).unwrap();
    assert!(cursor.enqueue_with(&mut fake, &image, 16).is_err());
    assert!(
        fake.fences > fences_before,
        "failed enqueue must drain already-enqueued writes"
    );
    assert!(cursor.is_failed());
    assert!(cursor.complete_enqueued_with(&mut fake).is_err());
    assert!(cursor.finish_with(&mut fake).is_err());
}

#[test]
fn fence_stream_behind_orders_write_stream_without_stream_sync() {
    let mut mock = MockH2d::new(64);
    fence_stream_behind_with(&mut mock, 100, 200, 300).unwrap();
    assert_eq!(mock.recorded_events, vec![(300, 100)]);
    assert_eq!(mock.waited_events, vec![(200, 300)]);
    assert_eq!(mock.stream_syncs, 0);
    assert_eq!(mock.event_syncs, 0);

    // Record failure stops before queuing stream_wait_event.
    let mut fail_record = MockH2d::new(64);
    fail_record.fail_record_at = Some(1);
    let err = fence_stream_behind_with(&mut fail_record, 100, 200, 300)
        .unwrap_err()
        .to_string();
    assert!(err.contains("producer fence event"), "{err}");
    assert_eq!(fail_record.stream_waits, 0);
    assert_eq!(fail_record.stream_syncs, 0);

    // Wait failure propagates cleanly without stream_sync.
    let mut fail_wait = MockH2d::new(64);
    fail_wait.fail_wait_at = Some(1);
    let err = fence_stream_behind_with(&mut fail_wait, 100, 200, 300)
        .unwrap_err()
        .to_string();
    assert!(err.contains("behind the serving stream"), "{err}");
    assert_eq!(fail_wait.event_records, 1);
    assert_eq!(fail_wait.stream_waits, 1);
    assert_eq!(fail_wait.stream_syncs, 0);
}

#[test]
fn full_half_shadow_quantum_uploads_with_zero_event_syncs_and_matches_sync_advance() {
    struct HalfCopy {
        ops: MockH2d,
        buf: Vec<u8>,
        chunk: usize,
        write_pending: [bool; 2],
        write_used: [usize; 2],
        write_cursor: usize,
        write_batch: Vec<(u64, usize, usize)>,
        write_batch_bytes: usize,
        write_sort_scratch: Vec<(u64, usize, usize)>,
        faulted: bool,
    }

    impl HalfCopy {
        fn new(mem_size: usize, chunk: usize) -> Self {
            Self {
                ops: MockH2d::new(mem_size),
                buf: vec![0u8; 2 * chunk],
                chunk,
                write_pending: [false; 2],
                write_used: [0; 2],
                write_cursor: 0,
                write_batch: Vec::new(),
                write_batch_bytes: 0,
                write_sort_scratch: Vec::new(),
                faulted: false,
            }
        }
    }

    impl CopyDevice for HalfCopy {
        fn read(&mut self, _len: usize, _va: u64, _site: CopySite) -> Result<&[u8]> {
            unreachable!("upload test")
        }

        fn write(&mut self, src: &[u8], va: u64) -> Result<()> {
            staging_write_with(
                &mut self.ops,
                &mut self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
                src,
                va,
            )
        }

        fn write_hashing(
            &mut self,
            src: &[u8],
            va: u64,
            hasher: &mut xxhash_rust::xxh3::Xxh3,
        ) -> Result<usize> {
            staging_write_hashing_with(
                &mut self.ops,
                &mut self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
                src,
                va,
                Some(hasher),
            )
        }

        fn flush_writes(&mut self) -> Result<usize> {
            staging_flush_writes_with(
                &mut self.ops,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }

        fn fence(&mut self) -> Result<()> {
            staging_fence_with(
                &mut self.ops,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }

        fn read_chunk(&self) -> usize {
            self.chunk
        }

        fn write_chunk(&self) -> usize {
            self.chunk
        }
    }

    // DSV4.1 non-power-of-two page width (117,504 B) that does not evenly
    // divide a 4 MiB staging half: 145 pages + 262,144 B row (~17.3 MiB)
    // across fragmented descending page ids.
    const PAGES: usize = 145;
    const PAGE_BYTES: usize = 117_504;
    const ROW_B: usize = 256 << 10;
    const CHUNK: usize = 4 << 20;
    const SYNC_QUANTUM: usize = CHUNK / 4; // pinned_bytes / 8
    const SHADOW_QUANTUM: usize = CHUNK; // pinned_bytes / 2 (1 full half)
    let total = PAGES * PAGE_BYTES + ROW_B;
    let plane = KvPlane {
        va: 0,
        page_bytes: PAGE_BYTES as u64,
        pages: PAGES as u64,
        ..Default::default()
    };
    let geom = Geometry::new(&[plane], 128, ROW_B).unwrap();
    let shape = geom.shape(PAGES).unwrap();
    let mut image = HostImage::allocate(shape).unwrap();
    for (i, b) in image.payload.iter_mut().enumerate() {
        *b = (i.wrapping_mul(131) ^ (i >> 7) ^ 0xA5) as u8;
    }
    image.seal().unwrap();
    // Fragmented page order (even descending, then odd ascending).
    let mut dest: Vec<u32> = (0..PAGES as u32).filter(|p| p % 2 == 0).rev().collect();
    dest.extend((0..PAGES as u32).filter(|p| p % 2 == 1));
    let row_va = (PAGES * PAGE_BYTES) as u64;

    // Baseline 1/8-window slices.
    let mut base_copy = HalfCopy::new(total, CHUNK);
    let mut base_cursor = UploadCursor::prepare(&geom, &dest, row_va, &image, CHUNK).unwrap();
    while !base_cursor.is_done() {
        base_cursor
            .advance_with(&mut base_copy, &image, SYNC_QUANTUM)
            .unwrap();
    }
    base_cursor.finish_with(&mut base_copy).unwrap();

    // Full-half shadow slices: every enqueue must issue 0 event_syncs and 1
    // event_record (never wrapping into the second half).
    let mut shadow_copy = HalfCopy::new(total, CHUNK);
    let mut shadow_cursor = UploadCursor::prepare(&geom, &dest, row_va, &image, CHUNK).unwrap();
    let mut shadow_slices = 0usize;
    while !shadow_cursor.is_done() {
        let syncs_before = shadow_copy.ops.event_syncs;
        let records_before = shadow_copy.ops.event_records;
        shadow_cursor
            .enqueue_with(&mut shadow_copy, &image, SHADOW_QUANTUM)
            .unwrap();
        assert_eq!(
            shadow_copy.ops.event_syncs, syncs_before,
            "full-half shadow enqueue must never block on cuEventSynchronize"
        );
        assert_eq!(
            shadow_copy.ops.event_records,
            records_before + 1,
            "full-half shadow slice packs into one half with a single fence event"
        );
        let slice = shadow_cursor
            .complete_enqueued_with(&mut shadow_copy)
            .unwrap();
        assert_eq!(shadow_copy.ops.event_syncs, syncs_before + 1);
        assert!(slice.bytes > 0 && slice.bytes <= SHADOW_QUANTUM);
        shadow_slices += 1;
    }
    shadow_cursor.finish_with(&mut shadow_copy).unwrap();

    assert_eq!(base_cursor.slices(), 17);
    assert_eq!(shadow_slices, 5);
    assert_eq!(shadow_cursor.uploaded_bytes(), base_cursor.uploaded_bytes());
    assert_eq!(shadow_copy.ops.mem, base_copy.ops.mem);
}

#[test]
fn direct_host_row_gather_matches_settled_device_row_bit_for_bit_with_zero_row_dma() {
    const ROW: usize = 3_043_840;
    const HALF: usize = 32 << 20;
    const WIDTHS: [u64; 4] = [18_432, 18_432, 36_864, 8_704];
    const PAGES: u32 = 16;

    let mut va = 0u64;
    let planes: Vec<_> = WIDTHS
        .into_iter()
        .map(|width| {
            let plane = KvPlane {
                va,
                page_bytes: width,
                pages: u64::from(PAGES),
                ..Default::default()
            };
            va += width * u64::from(PAGES);
            plane
        })
        .collect();
    let row_va = va;
    let plane_bytes = usize::try_from(row_va).unwrap();
    let total_bytes = plane_bytes + ROW;
    let data: Vec<u8> = (0..total_bytes)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 9) ^ 0x5c) as u8)
        .collect();
    let host_row = &data[plane_bytes..];

    let geometry = Geometry::new(&planes, 128, ROW).unwrap();
    let ids: Vec<u32> = (0..PAGES).collect();

    // 1. Baseline: device-alias row goes through double-copy ParkStateRow DMA.
    let (dev_shape, dev_plan) = prepare_gather(&geometry, &ids, row_va, HALF).unwrap();
    let mut dev_mock = MockD2h::new(data.clone());
    let mut staging = vec![0u8; 2 * HALF];
    let mut dev_img = HostImage::empty(dev_shape, None).unwrap();
    let mut pending = [false; 2];
    let mut quiesced = true;
    let dev_digest = gather_plan_batched_with(
        &mut dev_mock,
        1,
        [2, 3],
        &mut pending,
        &mut staging,
        HALF,
        &dev_plan,
        &mut dev_img,
        &mut quiesced,
    )
    .unwrap();
    dev_img.seal_with_digest(dev_digest).unwrap();
    let dev_d2h_ops = dev_mock.ops.len();

    // 2. Direct host-row path: planes via D2H, host overflow row copied & hashed
    //    directly on CPU after the `before_host_row` hook runs once.
    let host_shape = geometry.shape(ids.len()).unwrap();
    let runs = geometry.checked_runs(&ids, "source").unwrap();
    let host_plan = geometry
        .plan_with_optional_row(&runs, &host_shape, None, HALF)
        .unwrap();
    assert!(
        host_plan.iter().all(|p| p.site == CopySite::Plane),
        "host-row plan must omit CopySite::Row pieces"
    );
    let mut host_mock = MockD2h::new(data.clone());
    let mut host_img = HostImage::empty(host_shape, None).unwrap();
    let mut sync_called = 0usize;
    let host_digest = gather_plan_batched_with_host_row(
        &mut host_mock,
        1,
        [2, 3],
        &mut pending,
        &mut staging,
        HALF,
        &host_plan,
        &mut host_img,
        &mut quiesced,
        false,
        Some(host_row),
        || {
            sync_called += 1;
            Ok(())
        },
    )
    .unwrap();
    host_img.seal_with_digest(host_digest).unwrap();

    assert_eq!(sync_called, 1);
    assert_eq!(host_digest, dev_digest);
    assert_eq!(host_img.payload, dev_img.payload);
    assert!(
        host_mock.ops.len() < dev_d2h_ops,
        "direct host-row gather must eliminate the two ParkStateRow D2H ops ({} vs {})",
        host_mock.ops.len(),
        dev_d2h_ops
    );

    // 3. Zero-page (tail-only) checkpoint with direct host row performs 0 D2H
    //    ops, invokes the source-sync hook once, and matches exact payload/digest.
    let zero_shape = geometry.shape(0).unwrap();
    let zero_plan = geometry
        .plan_with_optional_row(&[], &zero_shape, None, HALF)
        .unwrap();
    assert!(zero_plan.is_empty());
    let mut zero_mock = MockD2h::new(Vec::new());
    let mut zero_img = HostImage::empty(zero_shape, None).unwrap();
    let mut zero_sync = 0usize;
    let zero_digest = gather_plan_batched_with_host_row(
        &mut zero_mock,
        1,
        [2, 3],
        &mut pending,
        &mut staging,
        HALF,
        &zero_plan,
        &mut zero_img,
        &mut quiesced,
        false,
        Some(host_row),
        || {
            zero_sync += 1;
            Ok(())
        },
    )
    .unwrap();
    zero_img.seal_with_digest(zero_digest).unwrap();
    assert_eq!(zero_sync, 1);
    assert!(zero_mock.ops.is_empty());
    assert_eq!(zero_img.payload, host_row);
    assert_eq!(
        zero_digest,
        xxhash_rust::xxh3::xxh3_128(host_row).to_le_bytes()
    );

    // 4. Sync failure aborts before touching the host row; mismatched length is refused.
    let mut fail_img = HostImage::empty(geometry.shape(0).unwrap(), None).unwrap();
    let sync_err = gather_plan_batched_with_host_row(
        &mut zero_mock,
        1,
        [2, 3],
        &mut pending,
        &mut staging,
        HALF,
        &[],
        &mut fail_img,
        &mut quiesced,
        false,
        Some(host_row),
        || bail!("synthetic source_event sync failure"),
    )
    .unwrap_err();
    assert!(format!("{sync_err:#}").contains("synthetic source_event sync failure"));
    assert!(fail_img.payload.is_empty());

    let mut short_img = HostImage::empty(geometry.shape(0).unwrap(), None).unwrap();
    let short_err = gather_plan_batched_with_host_row(
        &mut zero_mock,
        1,
        [2, 3],
        &mut pending,
        &mut staging,
        HALF,
        &[],
        &mut short_img,
        &mut quiesced,
        false,
        Some(&host_row[..ROW - 1]),
        || Ok(()),
    )
    .unwrap_err();
    assert!(format!("{short_err:#}").contains("direct row holds"));
}

#[test]
fn shadow_gather_cursor_matches_sync_gather_bit_for_bit_for_device_and_host_rows() {
    // 2 planes, 80 fragmented pages (~9.2 MiB of KV -> 3 x <=4 MiB plane
    // batches) + 256 KiB row: verifies exact multi-round shadow splitting,
    // zero sync during enqueue, exact bit/digest parity with sync gather,
    // host-row direct append, 0-page tail-only host row, and drain-on-error.
    const PAGES: u32 = 80;
    const ROW: usize = 256 << 10;
    const HALF: usize = 8 << 20;
    const WIDTHS: [u64; 2] = [65_536, 52_224];

    let mut va = 0u64;
    let planes: Vec<_> = WIDTHS
        .into_iter()
        .map(|width| {
            let plane = KvPlane {
                va,
                page_bytes: width,
                pages: u64::from(PAGES),
                ..Default::default()
            };
            va += width * u64::from(PAGES);
            plane
        })
        .collect();
    let row_va = va;
    let plane_bytes = usize::try_from(row_va).unwrap();
    let total_bytes = plane_bytes + ROW;
    let data: Vec<u8> = (0..total_bytes)
        .map(|i| (i.wrapping_mul(41) ^ (i >> 8) ^ 0x3a) as u8)
        .collect();
    let host_row = &data[plane_bytes..];

    let geometry = Geometry::new(&planes, 128, ROW).unwrap();
    // Fragmented page order: even pages descending, then odd pages ascending.
    let mut ids: Vec<u32> = (0..PAGES).filter(|p| p % 2 == 0).rev().collect();
    ids.extend((0..PAGES).filter(|p| p % 2 == 1));

    // 1. Synchronous batched reference (device row).
    let (sync_shape, sync_plan) = prepare_gather(&geometry, &ids, row_va, HALF).unwrap();
    let mut sync_mock = MockD2h::new(data.clone());
    let mut staging = vec![0u8; 2 * HALF];
    let mut sync_img = HostImage::empty(sync_shape, None).unwrap();
    let mut pending = [false; 2];
    let mut quiesced = true;
    let sync_digest = gather_plan_batched_with(
        &mut sync_mock,
        1,
        [2, 3],
        &mut pending,
        &mut staging,
        HALF,
        &sync_plan,
        &mut sync_img,
        &mut quiesced,
    )
    .unwrap();
    sync_img.seal_with_digest(sync_digest).unwrap();

    // 2. Shadow GatherCursor with DeviceRow: every enqueue issues 0 event_syncs
    //    and 1 event_record; every complete issues 1 event_sync and leaves
    //    staging idle (`read_pending == [false, false]`).
    let mut cursor = GatherCursor::prepare(&geometry, &ids, Some(row_va), HALF, None).unwrap();
    assert!(
        cursor.total_steps() >= 4,
        "9.2 MiB + row must split into >=4 bounded shadow slices, got {}",
        cursor.total_steps()
    );
    let mut shadow_mock = MockD2h::new(data.clone());
    let mut slices = 0usize;
    let mut total_slice_bytes = 0usize;
    while !cursor.is_device_done() {
        let syncs_before = shadow_mock.syncs;
        let records_before = shadow_mock.records;
        let submitted = cursor
            .enqueue_shadow_with(
                &mut shadow_mock,
                1,
                2,
                &mut pending,
                &mut staging,
                HALF,
                &mut quiesced,
            )
            .unwrap();
        assert!(submitted);
        assert!(cursor.has_pending());
        assert!(quiesced);
        assert_eq!(
            shadow_mock.syncs, syncs_before,
            "shadow D2H enqueue must never block on cuEventSynchronize"
        );
        assert_eq!(shadow_mock.records, records_before + 1);
        let slice = cursor
            .complete_shadow_with(
                &mut shadow_mock,
                1,
                2,
                &mut pending,
                &mut staging,
                HALF,
                &mut quiesced,
            )
            .unwrap();
        assert!(quiesced && !pending[0] && !pending[1]);
        assert!(!cursor.has_pending());
        assert_eq!(shadow_mock.syncs, syncs_before + 1);
        assert!(slice.bytes > 0 && slice.bytes <= SHADOW_GATHER_SLICE_BYTES);
        total_slice_bytes += slice.bytes;
        slices += 1;
    }
    assert!(cursor.is_complete());
    assert_eq!(slices, cursor.total_steps());
    assert_eq!(total_slice_bytes, total_bytes);
    let shadow_img = cursor.into_image().unwrap();
    assert_eq!(shadow_img.digest, sync_img.digest);
    assert_eq!(shadow_img.payload, sync_img.payload);

    // 3. Shadow GatherCursor with HostRow: planes via shadow D2H, row via CPU
    //    direct append after device steps finish.
    let mut host_cursor = GatherCursor::prepare(&geometry, &ids, None, HALF, None).unwrap();
    assert!(host_cursor.needs_host_row());
    let mut host_mock = MockD2h::new(data.clone());
    while !host_cursor.is_device_done() {
        assert!(host_cursor
            .enqueue_shadow_with(
                &mut host_mock,
                1,
                2,
                &mut pending,
                &mut staging,
                HALF,
                &mut quiesced,
            )
            .unwrap());
        let _ = host_cursor
            .complete_shadow_with(
                &mut host_mock,
                1,
                2,
                &mut pending,
                &mut staging,
                HALF,
                &mut quiesced,
            )
            .unwrap();
    }
    assert!(!host_cursor.is_complete());
    host_cursor.finish_host_row(host_row).unwrap();
    assert!(host_cursor.is_complete());
    let host_img = host_cursor.into_image().unwrap();
    assert_eq!(host_img.digest, sync_img.digest);
    assert_eq!(host_img.payload, sync_img.payload);
    assert!(
        host_mock.copies < shadow_mock.copies,
        "host-row shadow cursor skips both ParkStateRow witness copies"
    );

    // 4. Zero-page (tail-only) checkpoint with HostRow: enqueue returns false
    //    with 0 D2H ops, finish_host_row seals exact payload.
    let mut zero_cursor = GatherCursor::prepare(&geometry, &[], None, HALF, None).unwrap();
    let mut zero_mock = MockD2h::new(Vec::new());
    assert!(!zero_cursor
        .enqueue_shadow_with(
            &mut zero_mock,
            1,
            2,
            &mut pending,
            &mut staging,
            HALF,
            &mut quiesced,
        )
        .unwrap());
    assert!(zero_mock.ops.is_empty());
    zero_cursor.finish_host_row(host_row).unwrap();
    let zero_img = zero_cursor.into_image().unwrap();
    assert_eq!(zero_img.payload, host_row);
    assert_eq!(
        zero_img.digest,
        xxhash_rust::xxh3::xxh3_128(host_row).to_le_bytes()
    );

    // 5. Enqueue failure drains read_stream cleanly (#563), marks cursor
    //    terminal, and still lets the caller reclaim the payload spare.
    let mut fail_cursor = GatherCursor::prepare(&geometry, &ids, Some(row_va), HALF, None).unwrap();
    let mut fail_mock = MockD2h::new(data.clone());
    fail_mock.fail_record_at = Some(1);
    let err = fail_cursor
        .enqueue_shadow_with(
            &mut fail_mock,
            1,
            2,
            &mut pending,
            &mut staging,
            HALF,
            &mut quiesced,
        )
        .unwrap_err();
    assert!(format!("{err:#}").contains("event_record"));
    assert!(quiesced && !pending[0] && !pending[1]);
    assert_eq!(fail_mock.stream_syncs, 1);
    assert!(fail_cursor
        .enqueue_shadow_with(
            &mut fail_mock,
            1,
            2,
            &mut pending,
            &mut staging,
            HALF,
            &mut quiesced,
        )
        .is_err());
    assert!(fail_cursor.into_payload().is_some());

    // 6. Unquiesced stream_sync failure on complete sets quiesced = false so
    //    HostTransfer poisons Staging (#563).
    let mut poison_cursor =
        GatherCursor::prepare(&geometry, &ids, Some(row_va), HALF, None).unwrap();
    let mut poison_mock = MockD2h::new(data);
    poison_mock.fail_sync_at = Some(1);
    poison_mock.fail_stream_sync = true;
    assert!(poison_cursor
        .enqueue_shadow_with(
            &mut poison_mock,
            1,
            2,
            &mut pending,
            &mut staging,
            HALF,
            &mut quiesced,
        )
        .unwrap());
    assert!(poison_cursor
        .complete_shadow_with(
            &mut poison_mock,
            1,
            2,
            &mut pending,
            &mut staging,
            HALF,
            &mut quiesced,
        )
        .is_err());
    assert!(!quiesced, "failed drain must report unquiesced for #563");
}

#[test]
fn large_contiguous_h2d_run_stripes_into_4mib_overlapped_batches_and_fills_half_tails() {
    // 1. A 14 MiB Buddy-coalesced contiguous KV run inside a 16 MiB staging half
    //    must stripe into 4 MiB H2D submissions (4 + 4 + 4 + 2 MiB) so PCIe DMA
    //    overlaps CPU copy+hash after the first 4 MiB with zero extra event syncs.
    const CHUNK: usize = 16 << 20;
    const RUN_BYTES: usize = 14 << 20;
    let mut payload = vec![0u8; RUN_BYTES];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i.wrapping_mul(149) ^ (i >> 11) ^ 0xA5) as u8;
    }
    let mut mock = MockH2d::new(RUN_BYTES + (4 << 20));
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut used = [0usize; 2];
    let mut cursor = 0usize;
    let mut batch = Vec::new();
    let mut batch_bytes = 0usize;
    let mut scratch = Vec::new();
    let mut faulted = false;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();

    staging_write_hashing_with(
        &mut mock,
        &mut buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        &mut cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
        &payload,
        0,
        Some(&mut hasher),
    )
    .unwrap();
    // First 12 MiB (3 x 4 MiB stripes) already launched onto `write_stream`
    // while the remaining 2 MiB stays buffered in half 0 with zero syncs.
    assert_eq!(mock.batch_calls, 3);
    assert_eq!(mock.event_syncs, 0);
    assert_eq!(used, [RUN_BYTES, 0]);

    // 2. Next 6 MiB contiguous run crosses the 16 MiB half boundary: the first
    //    2 MiB must fill half 0 to 100% (16 MiB) before flipping to half 1 for
    //    the remaining 4 MiB, wasting zero staging-half bytes.
    const RUN2_BYTES: usize = 6 << 20;
    let mut payload2 = vec![0u8; RUN2_BYTES];
    for (i, b) in payload2.iter_mut().enumerate() {
        *b = (i.wrapping_mul(73) ^ (i >> 8) ^ 0x3C) as u8;
    }
    mock.mem.resize(RUN_BYTES + RUN2_BYTES, 0);
    staging_write_hashing_with(
        &mut mock,
        &mut buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        &mut cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
        &payload2,
        RUN_BYTES as u64,
        Some(&mut hasher),
    )
    .unwrap();
    assert_eq!(used[0], CHUNK, "half 0 should be filled 100% before flip");
    assert_eq!(
        used[1],
        4 << 20,
        "half 1 should carry exact 4 MiB remainder"
    );
    assert_eq!(cursor, 1);
    assert_eq!(mock.event_syncs, 0, "half 1 was idle so no blocking sync");

    staging_fence_with(
        &mut mock,
        &buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
    )
    .unwrap();
    assert!(!faulted);
    assert_eq!(&mock.mem[..RUN_BYTES], payload.as_slice());
    assert_eq!(&mock.mem[RUN_BYTES..], payload2.as_slice());
    let mut expected_hasher = xxhash_rust::xxh3::Xxh3::new();
    expected_hasher.update(&payload);
    expected_hasher.update(&payload2);
    assert_eq!(
        hasher.digest128().to_le_bytes(),
        expected_hasher.digest128().to_le_bytes()
    );
}

#[test]
fn coalesce_adjacent_htod_batch_merges_contiguous_pairs_without_touching_gaps() {
    let mut batch = vec![
        (0x1000, 0, 1024),
        (0x1400, 1024, 2048),
        (0x1C00, 3072, 512),
        // Same device adjacency, non-contiguous host offset -> keep separate.
        (0x1E00, 4096, 512),
        // Disjoint device VA -> keep separate.
        (0x4000, 4608, 1024),
        (0x4400, 5632, 1024),
    ];
    coalesce_adjacent_htod_batch(&mut batch);
    assert_eq!(
        batch,
        vec![(0x1000, 0, 3584), (0x1E00, 4096, 512), (0x4000, 4608, 2048),]
    );
}

#[test]
fn pack_plane_read_batches_enforces_entry_cap_on_zero_length_pieces() {
    let chunk = 32 << 20;
    let planes: Vec<Piece> = (0..(READ_BATCH_MAX_ENTRIES + 4))
        .map(|i| Piece {
            logical: i,
            va: 0,
            len: 0,
            site: CopySite::Plane,
        })
        .collect();
    let mut out_pieces = Vec::new();
    let mut out_ranges = Vec::new();
    pack_plane_read_batches(&planes, chunk, &mut out_pieces, &mut out_ranges).unwrap();
    assert_eq!(out_ranges.len(), 2);
    assert_eq!(out_ranges[0].0.len(), READ_BATCH_MAX_ENTRIES);
    assert_eq!(out_ranges[1].0.len(), 4);
    assert!(out_ranges
        .iter()
        .all(|(r, _)| r.len() <= READ_BATCH_MAX_ENTRIES));
}

#[test]
fn batched_d2h_gather_stripes_14mib_contiguous_piece_end_to_end_at_32mib_chunk() {
    // End-to-end bit-exact coverage of >4 MiB contiguous Buddy piece striping
    // through `gather_plan_batched_with` at a 32 MiB staging half.
    const CHUNK: usize = 32 << 20;
    const CONTIG_BYTES: usize = 14 << 20;
    const ROW_BYTES: usize = 64 << 10;
    let total = CONTIG_BYTES + ROW_BYTES;
    let mut mem = vec![0u8; total];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = (i.wrapping_mul(131) ^ (i >> 9) ^ 0x5E) as u8;
    }
    let plan = vec![
        Piece {
            logical: 0,
            va: 0,
            len: CONTIG_BYTES,
            site: CopySite::Plane,
        },
        Piece {
            logical: CONTIG_BYTES,
            va: CONTIG_BYTES as u64,
            len: ROW_BYTES,
            site: CopySite::Row,
        },
    ];
    let shape = ImageShape {
        page_tokens: 128,
        whole_pages: 1,
        row_bytes: ROW_BYTES,
        plane_widths: vec![CONTIG_BYTES as u64],
    };

    let mut mock = MockD2h::new(mem.clone());
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut quiesced = true;
    let mut img = HostImage::empty(shape, None).unwrap();
    let digest = gather_plan_batched_with(
        &mut mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut img,
        &mut quiesced,
    )
    .unwrap();
    assert!(quiesced);
    assert_eq!(pending, [false, false]);
    assert_eq!(img.payload, mem);
    assert_eq!(digest, xxhash_rust::xxh3::xxh3_128(&mem).to_le_bytes());
    // 14 MiB -> 4 plane batches (4+4+4+2 MiB) + 2 ParkStateRow copies = 6 copies,
    // 5 records/syncs (4 plane batches + 1 row agree).
    assert_eq!(mock.copies, 6);
    assert_eq!(mock.records, 5);
    assert_eq!(mock.syncs, 5);
    // Double-buffering: second 4 MiB stripe recorded before first stripe synced.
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
    assert!(pos_rec0 < pos_rec1 && pos_rec1 < pos_sync0);
}

#[test]
fn h2d_striping_tail_heuristic_resets_when_active_half_is_pending_and_cursor_counts_stripes() {
    // 1. Sync-aware half-tail heuristic (#2185 rev=8473 Note 2): when
    //    `staging_flush_writes_with` leaves half 0 pending with `write_used = 15 MiB`
    //    (1 MiB tail), the next >4 MiB write syncs half 0 back to offset 0 and must
    //    take a full 4 MiB first stripe rather than a shrunk 1 MiB tail.
    const CHUNK: usize = 16 << 20;
    const PREFIX: usize = 15 << 20;
    const BIG_RUN: usize = 10 << 20;
    let mut mock = MockH2d::new(PREFIX + BIG_RUN);
    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut used = [0usize; 2];
    let mut cursor = 0usize;
    let mut batch = Vec::new();
    let mut batch_bytes = 0usize;
    let mut scratch = Vec::new();
    let mut faulted = false;

    let prefix = vec![0x33u8; PREFIX];
    let flushed_prefix = staging_write_hashing_with(
        &mut mock,
        &mut buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        &mut cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
        &prefix,
        0,
        None,
    )
    .unwrap();
    let tail_prefix = staging_flush_writes_with(
        &mut mock,
        &buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
    )
    .unwrap();
    assert_eq!(
        flushed_prefix + tail_prefix,
        4,
        "15 MiB -> 4+4+4 flushed + 3 MiB tail flushed = 4 physical descriptors"
    );
    assert!(pending[0] && used[0] == PREFIX);

    // Without an intervening `fence`, write a 10 MiB run: half 0 has only 1 MiB
    // raw tail (`16 - 15`), so `plan_write_half_step` switches to idle half 1?
    // Wait: if `effective_used` is 0 because `pending[0]` is true, first stripe is
    // 4 MiB (not 1 MiB!), which exceeds `16 - 15` and cleanly flips to idle half 1
    // with 3 full stripes (4+4+2 MiB) instead of 4 fragmented stripes (1+4+4+1 MiB)!
    let big = vec![0x77u8; BIG_RUN];
    let flushed_big = staging_write_hashing_with(
        &mut mock,
        &mut buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        &mut cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
        &big,
        PREFIX as u64,
        None,
    )
    .unwrap();
    let tail_big = staging_flush_writes_with(
        &mut mock,
        &buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
    )
    .unwrap();
    assert_eq!(
        flushed_big + tail_big,
        3,
        "pending half must not trigger a spurious 1 MiB tail split (4+4+2 MiB = 3 physical descriptors)"
    );
    staging_fence_with(
        &mut mock,
        &buf,
        CHUNK,
        1,
        [10, 11],
        &mut pending,
        &mut used,
        cursor,
        &mut batch,
        &mut batch_bytes,
        &mut scratch,
        &mut faulted,
    )
    .unwrap();
    assert_eq!(&mock.mem[..PREFIX], prefix.as_slice());
    assert_eq!(&mock.mem[PREFIX..], big.as_slice());

    // 2. UploadCursor reports exact post-coalesce physical H2D descriptors:
    //    - adjacent 10 MiB plane (`va=0`) + 4 KiB row (`va=10 MiB`) merges the
    //      2 MiB plane tail with the 4 KiB row -> 3 exact physical descriptors.
    //    - non-adjacent 10 MiB plane (`va=0`) + 4 KiB row (`va=11 MiB`) keeps
    //      both tails separate -> 4 exact physical descriptors.
    struct CountingStagedCopy {
        ops: MockH2d,
        buf: Vec<u8>,
        chunk: usize,
        write_pending: [bool; 2],
        write_used: [usize; 2],
        write_cursor: usize,
        write_batch: Vec<(u64, usize, usize)>,
        write_batch_bytes: usize,
        write_sort_scratch: Vec<(u64, usize, usize)>,
        faulted: bool,
    }
    impl CopyDevice for CountingStagedCopy {
        fn read(&mut self, _len: usize, _va: u64, _site: CopySite) -> Result<&[u8]> {
            unreachable!()
        }
        fn write(&mut self, _src: &[u8], _va: u64) -> Result<()> {
            unreachable!()
        }
        fn write_hashing(
            &mut self,
            src: &[u8],
            va: u64,
            hasher: &mut xxhash_rust::xxh3::Xxh3,
        ) -> Result<usize> {
            staging_write_hashing_with(
                &mut self.ops,
                &mut self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
                src,
                va,
                Some(hasher),
            )
        }
        fn flush_writes(&mut self) -> Result<usize> {
            staging_flush_writes_with(
                &mut self.ops,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }
        fn fence(&mut self) -> Result<()> {
            staging_fence_with(
                &mut self.ops,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }
        fn read_chunk(&self) -> usize {
            self.chunk
        }
        fn write_chunk(&self) -> usize {
            self.chunk
        }
    }

    const ROW: usize = 4096;
    let plane = KvPlane {
        va: 0,
        page_bytes: (10 << 20) as u64,
        pages: 1,
        ..Default::default()
    };
    let geom = Geometry::new(&[plane], 128, ROW).unwrap();
    let img = HostImage::test_payload(vec![0x5A; BIG_RUN + ROW], vec![(10 << 20) as u64], 128, ROW)
        .unwrap();
    let mut dev = CountingStagedCopy {
        ops: MockH2d::new(BIG_RUN + ROW),
        buf: vec![0u8; 2 * CHUNK],
        chunk: CHUNK,
        write_pending: [false; 2],
        write_used: [0; 2],
        write_cursor: 0,
        write_batch: Vec::new(),
        write_batch_bytes: 0,
        write_sort_scratch: Vec::new(),
        faulted: false,
    };
    let mut up = UploadCursor::prepare(&geom, &[0], BIG_RUN as u64, &img, CHUNK).unwrap();
    assert_eq!(up.planned_pieces(), 2);
    let slice = up.advance_with(&mut dev, &img, usize::MAX).unwrap();
    up.finish_with(&mut dev).unwrap();
    assert!(slice.done);
    let submitted: usize = dev.ops.batch_sizes.iter().sum();
    assert_eq!(
        slice.pieces, 3,
        "adjacent 2 MiB plane tail + 4 KiB row coalesce -> 4 + 4 + (2M+4K) = 3 physical descriptors"
    );
    assert_eq!(slice.pieces, submitted);
    assert_eq!(up.pieces_sent(), submitted);
    assert_eq!(dev.ops.mem, img.payload);

    let gap_row_va = (BIG_RUN + (1 << 20)) as u64;
    let mut dev_gap = CountingStagedCopy {
        ops: MockH2d::new(BIG_RUN + (1 << 20) + ROW),
        buf: vec![0u8; 2 * CHUNK],
        chunk: CHUNK,
        write_pending: [false; 2],
        write_used: [0; 2],
        write_cursor: 0,
        write_batch: Vec::new(),
        write_batch_bytes: 0,
        write_sort_scratch: Vec::new(),
        faulted: false,
    };
    let mut up_gap = UploadCursor::prepare(&geom, &[0], gap_row_va, &img, CHUNK).unwrap();
    let slice_gap = up_gap.advance_with(&mut dev_gap, &img, usize::MAX).unwrap();
    up_gap.finish_with(&mut dev_gap).unwrap();
    let submitted_gap: usize = dev_gap.ops.batch_sizes.iter().sum();
    assert_eq!(
        slice_gap.pieces, 4,
        "non-adjacent 10 MiB plane + 4 KiB row -> 4 physical descriptors"
    );
    assert_eq!(slice_gap.pieces, submitted_gap);
    assert_eq!(&dev_gap.ops.mem[..BIG_RUN], &img.payload[..BIG_RUN]);
    assert_eq!(
        &dev_gap.ops.mem[gap_row_va as usize..gap_row_va as usize + ROW],
        &img.payload[BIG_RUN..]
    );
}

#[test]
fn stream_fenced_direct_gpu_row_park_uses_single_landed_read_and_recovers_on_unlanded_fault() {
    // 16 x 64 KiB plane pieces (1 MiB) + 512 KiB device row inside a 4 MiB half:
    // - unfenced (`row_stream_fenced = false`): 1 plane batch + 2 ParkStateRow copies = 18 copies, 2 syncs.
    // - stream-fenced (`row_stream_fenced = true`): planes + row coalesce into 1 single landed batch = 17 copies, 1 sync!
    const PIECE_LEN: usize = 64 << 10;
    const NUM_PLANES: usize = 16;
    const ROW_LEN: usize = 512 << 10;
    const CHUNK: usize = 4 << 20;
    let total = NUM_PLANES * PIECE_LEN + ROW_LEN;
    let mem: Vec<u8> = (0..total)
        .map(|i| (i.wrapping_mul(53) ^ (i >> 7) ^ 0x2B) as u8)
        .collect();
    let mut plan: Vec<Piece> = (0..NUM_PLANES)
        .map(|p| Piece {
            logical: p * PIECE_LEN,
            va: (p * PIECE_LEN) as u64,
            len: PIECE_LEN,
            site: CopySite::Plane,
        })
        .collect();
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

    let mut buf = vec![0u8; 2 * CHUNK];
    let mut pending = [false; 2];
    let mut quiesced = true;

    let mut unfenced_mock = MockD2h::new(mem.clone());
    let mut unfenced_img = HostImage::empty(shape.clone(), None).unwrap();
    let unfenced_digest = gather_plan_batched_with_host_row(
        &mut unfenced_mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut unfenced_img,
        &mut quiesced,
        false,
        None,
        || Ok(()),
    )
    .unwrap();
    assert_eq!(unfenced_mock.copies, NUM_PLANES + 2);
    assert_eq!(unfenced_mock.syncs, 2);

    let mut fenced_mock = MockD2h::new(mem.clone());
    let mut fenced_img = HostImage::empty(shape.clone(), None).unwrap();
    let fenced_digest = gather_plan_batched_with_host_row(
        &mut fenced_mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut fenced_img,
        &mut quiesced,
        true,
        None,
        || Ok(()),
    )
    .unwrap();
    assert!(quiesced);
    assert_eq!(pending, [false, false]);
    assert_eq!(fenced_digest, unfenced_digest);
    assert_eq!(fenced_img.payload, unfenced_img.payload);
    assert_eq!(
        fenced_mock.copies,
        NUM_PLANES + 1,
        "stream-fenced direct GPU row park must eliminate the duplicate ParkStateRow D2H copy"
    );
    assert_eq!(
        fenced_mock.syncs, 1,
        "stream-fenced row packs into the same 4 MiB landed batch with zero extra sync"
    );

    // Unlanded PCIe relaxed-ordering fault on the row piece (copy #17) must
    // still be detected by the sentinel scan and recovered bit-for-bit.
    let _fault = super::super::super::readback::fault::install(
        super::super::super::readback::fault::Plan::parse("park-plane:unlanded:17:1").unwrap(),
    );
    let mut fault_mock = MockD2h::new(mem.clone());
    let mut fault_img = HostImage::empty(shape, None).unwrap();
    let fault_digest = gather_plan_batched_with_host_row(
        &mut fault_mock,
        1,
        [10, 11],
        &mut pending,
        &mut buf,
        CHUNK,
        &plan,
        &mut fault_img,
        &mut quiesced,
        true,
        None,
        || Ok(()),
    )
    .unwrap();
    assert!(quiesced);
    assert_eq!(fault_digest, unfenced_digest);
    assert_eq!(fault_img.payload, mem);
    assert!(fault_mock.copies > NUM_PLANES + 1);
}

#[test]
fn pinned_slab_pool_suballocates_recycles_falls_back_and_direct_h2d_bypasses_staging() {
    // 1. PinnedSlabPool alignment, coalescing free-list reuse, footprint exactness,
    //    and `into_payload()` recycling back to the slab pool (returning empty Vec).
    let pool = PinnedSlabPool::new_test(4096, 8192);
    let shape_a = ImageShape {
        page_tokens: 16,
        whole_pages: 1,
        row_bytes: 1000,
        plane_widths: vec![500],
    };
    let shape_b = ImageShape {
        page_tokens: 16,
        whole_pages: 1,
        row_bytes: 1500,
        plane_widths: vec![500],
    };
    let mut img_a = HostImage::empty_with_pool(shape_a.clone(), None, Some(&pool)).unwrap();
    assert!(img_a.is_pinned());
    assert_eq!(
        img_a.footprint(),
        1500,
        "exact footprint matches logical bytes"
    );
    assert_eq!(img_a.payload.as_ptr() as usize % PINNED_SLOT_ALIGN, 0);
    let mut img_b = HostImage::empty_with_pool(shape_b.clone(), None, Some(&pool)).unwrap();
    assert!(img_b.is_pinned());
    assert_eq!(img_b.payload.as_ptr() as usize % PINNED_SLOT_ALIGN, 0);
    // Both fit inside slab 0 (`align(1500)=1536 + align(2000)=2048 = 3584 <= 4096`).
    let (slabs, allocated, free_bytes, exhausted) = pool.stats();
    assert_eq!(
        (slabs, allocated, free_bytes, exhausted),
        (1, 4096, 512, false)
    );

    // Write distinct patterns and verify zero overlap.
    img_a.payload.extend_from_slice(&vec![0xAAu8; 1500]);
    img_b.payload.extend_from_slice(&vec![0x55u8; 2000]);
    assert!(img_a.payload.iter().all(|&b| b == 0xAA));
    assert!(img_b.payload.iter().all(|&b| b == 0x55));

    // Releasing via `into_payload()` returns empty Vec and coalesces slab 0 to 4096 B.
    assert_eq!(img_a.into_payload().capacity(), 0);
    assert_eq!(img_b.into_payload().capacity(), 0);
    assert_eq!(pool.stats(), (1, 4096, 4096, false));

    // 2. Allocator failure latches `alloc_exhausted` and falls back to Heap(Vec<u8>).
    let fail_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let fail_calls_clone = Arc::clone(&fail_calls);
    let failing_pool = PinnedSlabPool::with_allocator(
        4096,
        8192,
        Arc::new(move |_| {
            fail_calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            bail!("CUDA_ERROR_OUT_OF_MEMORY");
        }),
    );
    let fallback1 = HostImage::empty_with_pool(shape_a.clone(), None, Some(&failing_pool)).unwrap();
    let fallback2 = HostImage::empty_with_pool(shape_a, None, Some(&failing_pool)).unwrap();
    assert!(!fallback1.is_pinned());
    assert!(!fallback2.is_pinned());
    assert_eq!(
        fail_calls.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "allocator exhaustion must latch after first failure"
    );

    // 3. Direct-pinned H2D through UploadCursor bypasses staging completely,
    //    verifies XXH3-128 bit-for-bit, refuses corrupted payloads, and leaks the
    //    slab lease safely if `event_sync` fails under a wedged DMA.
    struct DirectPinnedCopy {
        ops: MockH2d,
        staging_buf: Vec<u8>,
        write_pending: [bool; 2],
        write_used: [usize; 2],
        write_batch: Vec<(u64, usize, usize)>,
        write_batch_bytes: usize,
        write_sort_scratch: Vec<(u64, usize, usize)>,
        in_flight_leases: Vec<Arc<PinnedSlotLease>>,
        h2d_batch_fallback: bool,
        faulted: bool,
        chunk: usize,
    }
    impl CopyDevice for DirectPinnedCopy {
        fn read(&mut self, _len: usize, _va: u64, _site: CopySite) -> Result<&[u8]> {
            unreachable!()
        }
        fn write(&mut self, _src: &[u8], _va: u64) -> Result<()> {
            panic!("pinned HostImage must bypass staged write bounce copy")
        }
        fn enqueue_pinned_hashing(
            &mut self,
            plan: &[Piece],
            image: &HostImage,
            hasher: &mut xxhash_rust::xxh3::Xxh3,
        ) -> Result<Option<usize>> {
            let ImagePayload::Pinned(ref pinned) = image.payload else {
                return Ok(None);
            };
            let mut guarded = GuardedH2dOps {
                inner: &mut self.ops,
                batch_fallback: &mut self.h2d_batch_fallback,
            };
            enqueue_direct_pinned_hashing_with(
                &mut guarded,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.in_flight_leases,
                &mut self.faulted,
                plan,
                pinned,
                hasher,
            )
        }
        fn fence(&mut self) -> Result<()> {
            let mut guarded = GuardedH2dOps {
                inner: &mut self.ops,
                batch_fallback: &mut self.h2d_batch_fallback,
            };
            let res = staging_fence_with(
                &mut guarded,
                &self.staging_buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                0,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            );
            match res {
                Ok(()) => {
                    self.in_flight_leases.clear();
                    Ok(())
                }
                Err(error) => {
                    if self.faulted {
                        std::mem::forget(std::mem::take(&mut self.in_flight_leases));
                    } else {
                        self.in_flight_leases.clear();
                    }
                    Err(error)
                }
            }
        }
        fn read_chunk(&self) -> usize {
            self.chunk
        }
        fn write_chunk(&self) -> usize {
            self.chunk
        }
    }

    const PAGES: usize = 16;
    const PAGE_BYTES: usize = 4096;
    const ROW_B: usize = 2048;
    let total = PAGES * PAGE_BYTES + ROW_B;
    let big_pool = PinnedSlabPool::new_test(256 << 10, 512 << 10);
    let plane = KvPlane {
        va: 0,
        page_bytes: PAGE_BYTES as u64,
        pages: PAGES as u64,
        ..Default::default()
    };
    let geom = Geometry::new(&[plane], 128, ROW_B).unwrap();
    let mut pinned_img =
        HostImage::empty_with_pool(geom.shape(PAGES).unwrap(), None, Some(&big_pool)).unwrap();
    assert!(pinned_img.is_pinned());
    let pattern: Vec<u8> = (0..total)
        .map(|i| (i.wrapping_mul(89) ^ (i >> 6) ^ 0x4D) as u8)
        .collect();
    pinned_img.payload.extend_from_slice(&pattern);
    pinned_img.seal().unwrap();

    // Reversed destination pages test sorting + direct-pinned H2D in 2 slices.
    let dest: Vec<u32> = (0..PAGES as u32).rev().collect();
    let row_va = (PAGES * PAGE_BYTES) as u64;
    let mut dev = DirectPinnedCopy {
        ops: MockH2d::new(total),
        staging_buf: vec![0xEEu8; 2 * (64 << 10)],
        write_pending: [false; 2],
        write_used: [0; 2],
        write_batch: Vec::new(),
        write_batch_bytes: 0,
        write_sort_scratch: Vec::new(),
        in_flight_leases: Vec::new(),
        h2d_batch_fallback: false,
        faulted: false,
        chunk: 64 << 10,
    };
    let mut cur = UploadCursor::prepare(&geom, &dest, row_va, &pinned_img, 64 << 10).unwrap();
    while !cur.is_done() {
        cur.enqueue_with(&mut dev, &pinned_img, 32 << 10).unwrap();
        assert_eq!(dev.in_flight_leases.len(), 1);
        assert_eq!(dev.write_used, [0, 0], "zero staging bytes touched");
        let _ = cur.complete_enqueued_with(&mut dev).unwrap();
        assert!(dev.in_flight_leases.is_empty());
    }
    cur.finish_with(&mut dev).unwrap();
    assert!(
        dev.staging_buf.iter().all(|&b| b == 0xEE),
        "direct pinned H2D must never write into the staging bounce buffer"
    );
    for (logical_p, &phys_p) in dest.iter().enumerate() {
        let dst_off = phys_p as usize * PAGE_BYTES;
        let src_off = logical_p * PAGE_BYTES;
        assert_eq!(
            &dev.ops.mem[dst_off..dst_off + PAGE_BYTES],
            &pattern[src_off..src_off + PAGE_BYTES]
        );
    }
    assert_eq!(
        &dev.ops.mem[PAGES * PAGE_BYTES..],
        &pattern[PAGES * PAGE_BYTES..]
    );

    // Wedged fence failure leaks the slab lease so dropping the HostImage cannot
    // return the in-flight slot interval back to `big_pool`'s free list.
    let before_free = big_pool.stats().2;
    let mut wedged = DirectPinnedCopy {
        ops: MockH2d::new(total),
        staging_buf: vec![0u8; 2 * (64 << 10)],
        write_pending: [false; 2],
        write_used: [0; 2],
        write_batch: Vec::new(),
        write_batch_bytes: 0,
        write_sort_scratch: Vec::new(),
        in_flight_leases: Vec::new(),
        h2d_batch_fallback: false,
        faulted: false,
        chunk: 64 << 10,
    };
    wedged.ops.fail_event_sync_at = Some(1);
    let mut wcur = UploadCursor::prepare(&geom, &dest, row_va, &pinned_img, 64 << 10).unwrap();
    wcur.enqueue_with(&mut wedged, &pinned_img, usize::MAX)
        .unwrap();
    assert!(wcur.complete_enqueued_with(&mut wedged).is_err());
    assert!(wedged.faulted);
    drop(pinned_img);
    assert_eq!(
        big_pool.stats().2,
        before_free,
        "wedged DMA drain failure must leak its slab lease instead of recycling it"
    );
}

#[test]
fn guarded_h2d_ops_bypasses_batch_for_single_entry_and_latches_scalar_fallback_on_driver_refusal() {
    let payload: Vec<u8> = (0usize..4096)
        .map(|i| (i.wrapping_mul(17) & 0xFF) as u8)
        .collect();
    let mut mock = MockH2d::new(4096);
    let mut fallback = false;

    // 1. Single-entry batch goes directly to `copy_htod_async` (0 batch calls).
    {
        let mut guarded = GuardedH2dOps {
            inner: &mut mock,
            batch_fallback: &mut fallback,
        };
        guarded
            .copy_htod_batch_async(1, &payload, &[(0, 0, 1024)])
            .unwrap();
    }
    assert_eq!(mock.batch_calls, 0);
    assert_eq!(mock.scalar_calls, 1);
    assert!(!fallback);
    assert_eq!(&mock.mem[..1024], &payload[..1024]);

    // 2. Multi-entry atomic batch hitting CUDA_ERROR_NOT_SUPPORTED latches
    //    scalar fallback, replays cleanly, and skips batch API on future calls.
    mock.fail_batch_unsupported_at = Some(1);
    let batch_a = [(1024, 1024, 512), (1536, 1536, 512)];
    let batch_b = [(2048, 2048, 1024), (3072, 3072, 1024)];
    {
        let mut guarded = GuardedH2dOps {
            inner: &mut mock,
            batch_fallback: &mut fallback,
        };
        guarded
            .copy_htod_batch_async(1, &payload, &batch_a)
            .unwrap();
        assert!(*guarded.batch_fallback);
        guarded
            .copy_htod_batch_async(1, &payload, &batch_b)
            .unwrap();
    }
    assert_eq!(
        mock.batch_calls, 1,
        "latched fallback must skip cuMemcpyBatchAsync on subsequent batches"
    );
    assert_eq!(mock.scalar_calls, 1 + 2 + 2);
    assert_eq!(mock.mem, payload);

    // 3. Non-driver errors (e.g. generic failure) do NOT latch fallback.
    let mut mock_err = MockH2d::new(1024);
    mock_err.fail_batch_at = Some(1);
    let mut err_fallback = false;
    {
        let mut guarded = GuardedH2dOps {
            inner: &mut mock_err,
            batch_fallback: &mut err_fallback,
        };
        assert!(guarded
            .copy_htod_batch_async(1, &payload, &[(0, 0, 256), (256, 256, 256)])
            .is_err());
    }
    assert!(!err_fallback);
}

#[test]
fn pinned_slab_pool_accounting_scales_with_staging_and_tracks_unleased_bytes() {
    assert_eq!(default_pinned_image_pool_bytes(4 << 20), 0);
    assert_eq!(default_pinned_image_pool_bytes(8 << 20), 0);
    assert_eq!(default_pinned_image_pool_bytes(16 << 20), 64 << 20);
    assert_eq!(default_pinned_image_pool_bytes(32 << 20), 128 << 20);
    assert_eq!(default_pinned_image_pool_bytes(48 << 20), 192 << 20);
    assert_eq!(
        default_pinned_image_pool_bytes(64 << 20),
        DEFAULT_PINNED_IMAGE_POOL_BYTES
    );

    let pool = PinnedSlabPool::new_test(4096, 8192);
    assert_eq!(pool.total_allocated(), 0);
    assert_eq!(pool.unleased_bytes(), 0);
    let p1 = pool.allocate(1000).unwrap();
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.unleased_bytes(), 4096 - 1000);
    let p2 = pool.allocate(1500).unwrap();
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.unleased_bytes(), 4096 - 2500);
    drop(p1);
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.unleased_bytes(), 4096 - 1500);
    drop(p2);
    assert_eq!(pool.total_allocated(), 4096);
    assert_eq!(pool.unleased_bytes(), 4096);
}

#[test]
fn direct_pinned_h2d_falls_back_to_staged_path_when_staging_half_is_busy() {
    struct FallbackDirectCopy {
        ops: MockH2d,
        buf: Vec<u8>,
        chunk: usize,
        write_pending: [bool; 2],
        write_used: [usize; 2],
        write_cursor: usize,
        write_batch: Vec<(u64, usize, usize)>,
        write_batch_bytes: usize,
        write_sort_scratch: Vec<(u64, usize, usize)>,
        in_flight_leases: Vec<Arc<PinnedSlotLease>>,
        h2d_batch_fallback: bool,
        faulted: bool,
        staged_writes: usize,
    }
    impl CopyDevice for FallbackDirectCopy {
        fn read(&mut self, _len: usize, _va: u64, _site: CopySite) -> Result<&[u8]> {
            unreachable!()
        }
        fn write(&mut self, _src: &[u8], _va: u64) -> Result<()> {
            unreachable!()
        }
        fn write_hashing(
            &mut self,
            src: &[u8],
            va: u64,
            hasher: &mut xxhash_rust::xxh3::Xxh3,
        ) -> Result<usize> {
            self.staged_writes += 1;
            let mut guarded = GuardedH2dOps {
                inner: &mut self.ops,
                batch_fallback: &mut self.h2d_batch_fallback,
            };
            staging_write_hashing_with(
                &mut guarded,
                &mut self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
                src,
                va,
                Some(hasher),
            )
        }
        fn enqueue_pinned_hashing(
            &mut self,
            plan: &[Piece],
            image: &HostImage,
            hasher: &mut xxhash_rust::xxh3::Xxh3,
        ) -> Result<Option<usize>> {
            let ImagePayload::Pinned(ref pinned) = image.payload else {
                return Ok(None);
            };
            let mut guarded = GuardedH2dOps {
                inner: &mut self.ops,
                batch_fallback: &mut self.h2d_batch_fallback,
            };
            enqueue_direct_pinned_hashing_with(
                &mut guarded,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.in_flight_leases,
                &mut self.faulted,
                plan,
                pinned,
                hasher,
            )
        }
        fn flush_writes(&mut self) -> Result<usize> {
            let mut guarded = GuardedH2dOps {
                inner: &mut self.ops,
                batch_fallback: &mut self.h2d_batch_fallback,
            };
            staging_flush_writes_with(
                &mut guarded,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )
        }
        fn fence(&mut self) -> Result<()> {
            let mut guarded = GuardedH2dOps {
                inner: &mut self.ops,
                batch_fallback: &mut self.h2d_batch_fallback,
            };
            staging_fence_with(
                &mut guarded,
                &self.buf,
                self.chunk,
                1,
                [10, 11],
                &mut self.write_pending,
                &mut self.write_used,
                self.write_cursor,
                &mut self.write_batch,
                &mut self.write_batch_bytes,
                &mut self.write_sort_scratch,
                &mut self.faulted,
            )?;
            self.in_flight_leases.clear();
            Ok(())
        }
        fn read_chunk(&self) -> usize {
            self.chunk
        }
        fn write_chunk(&self) -> usize {
            self.chunk
        }
    }

    const CHUNK: usize = 64 << 10;
    const PAGES: usize = 4;
    const PAGE_B: usize = 4096;
    const ROW_B: usize = 2048;
    let total = PAGES * PAGE_B + ROW_B;
    let pool = PinnedSlabPool::new_test(128 << 10, 256 << 10);
    let plane = KvPlane {
        va: 0,
        page_bytes: PAGE_B as u64,
        pages: PAGES as u64,
        ..Default::default()
    };
    let geom = Geometry::new(&[plane], 128, ROW_B).unwrap();
    let mut img =
        HostImage::empty_with_pool(geom.shape(PAGES).unwrap(), None, Some(&pool)).unwrap();
    assert!(img.is_pinned());
    let payload: Vec<u8> = (0..total)
        .map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8)
        .collect();
    img.payload.extend_from_slice(&payload);
    img.seal().unwrap();

    // Seed half 0 with unfenced bytes (simulating another cursor's partial half).
    let mut dev = FallbackDirectCopy {
        ops: MockH2d::new(total + 512),
        buf: vec![0u8; 2 * CHUNK],
        chunk: CHUNK,
        write_pending: [false; 2],
        write_used: [512, 0],
        write_cursor: 0,
        write_batch: Vec::new(),
        write_batch_bytes: 0,
        write_sort_scratch: Vec::new(),
        in_flight_leases: Vec::new(),
        h2d_batch_fallback: false,
        faulted: false,
        staged_writes: 0,
    };
    let mut cur =
        UploadCursor::prepare(&geom, &[0, 1, 2, 3], (PAGES * PAGE_B) as u64, &img, CHUNK).unwrap();
    let slice = cur.advance_with(&mut dev, &img, usize::MAX).unwrap();
    cur.finish_with(&mut dev).unwrap();
    assert!(slice.done);
    assert!(
        dev.staged_writes > 0,
        "busy staging half must trigger graceful staged fallback instead of bailing"
    );
    assert!(dev.in_flight_leases.is_empty());
    assert_eq!(&dev.ops.mem[..total], payload.as_slice());
}

#[test]
fn host_transfer_plan_splits_two_tier_vmm_segment_boundaries() {
    // Two-tier VMM plane: page_bytes = 300, vmm_vram_bytes = 1_000, vmm_host_chunk_bytes = 1_000.
    // Run pages 2..8 (`600..2_400`) straddles BOTH `1_000` (DEVICE|HOST0) and `2_000` (HOST0|HOST1)
    // even when `chunk` is far larger than the whole run.
    let base = 0x8000_0000u64;
    let plane = KvPlane {
        va: base,
        page_bytes: 300,
        pages: 10,
        vmm_vram_bytes: 1_000,
        vmm_host_chunk_bytes: 1_000,
    };
    let geom = Geometry::new(&[plane], 128, 64).unwrap();
    let runs = geom.checked_runs(&[2, 3, 4, 5, 6, 7], "gather").unwrap();
    let shape = geom.shape(6).unwrap();
    let pieces = geom
        .plan_with_optional_row(&runs, &shape, None, 64 * 1024)
        .unwrap();
    let spans: Vec<(usize, u64, usize)> = pieces
        .iter()
        .map(|p| (p.logical, p.va - base, p.len))
        .collect();
    assert_eq!(
        spans,
        vec![(0, 600, 400), (400, 1_000, 1_000), (1_400, 2_000, 400)]
    );
    for p in &pieces {
        assert!(
            (p.len as u64) <= plane.segment_remaining_bytes(p.va),
            "host-transfer piece {p:?} crosses cuMemMap segment boundary"
        );
    }
}

#[test]
#[should_panic(expected = "in flight")]
fn pinned_payload_as_mut_slice_panics_while_dma_lease_in_flight() {
    let pool = PinnedSlabPool::new_test(4096, 4096);
    let mut payload = pool.allocate(256).unwrap();
    payload.extend_from_slice(&[0x11u8; 64]);
    let _in_flight = Arc::clone(&payload.lease);
    let _ = payload.as_mut_slice();
}

#[test]
#[should_panic(expected = "in flight")]
fn pinned_payload_extend_panics_while_dma_lease_in_flight() {
    let pool = PinnedSlabPool::new_test(4096, 4096);
    let mut payload = pool.allocate(256).unwrap();
    let _in_flight = Arc::clone(&payload.lease);
    payload.extend_from_slice(&[0x22u8; 32]);
}

#[test]
fn pinned_slab_pool_allocates_new_slab_outside_mutex_without_overshooting_cap() {
    use std::sync::mpsc;

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let alloc_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let alloc_calls_cb = Arc::clone(&alloc_calls);
    let entered_tx = Mutex::new(entered_tx);

    // 2 slabs max (4096 B each -> 8192 B cap). Slab 0 allocates immediately; Slab 1 blocks
    // inside the allocator callback until released.
    let pool = PinnedSlabPool::with_allocator(
        4096,
        8192,
        Arc::new(move |len| {
            let n = alloc_calls_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 1 {
                let _ = entered_tx.lock().unwrap().send(());
                let _ = release_rx.lock().unwrap().recv();
            }
            Ok(PinnedSlabChunk::from_test_bytes(len))
        }),
    );

    // Fill 3072 B of Slab 0, leaving 1024 B free on Slab 0.
    let first = pool.allocate(3072).unwrap();
    assert_eq!(pool.total_allocated(), 4096);

    // Thread 1 requests 2048 B -> does not fit Slab 0's 1024 B tail -> reserves Slab 1
    // and blocks inside `allocate_slab` OUTSIDE the pool mutex.
    let pool_t1 = pool.clone();
    let t1 = std::thread::spawn(move || pool_t1.allocate(2048));
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("Slab 1 allocation did not start");

    // While Thread 1 is blocked inside `allocate_slab`, the mutex MUST NOT be held:
    // 1. Existing Slab 0 can serve a 512 B allocation and release it immediately.
    let small = pool
        .allocate(512)
        .expect("pool mutex must not be held during out-of-lock slab allocation");
    assert_eq!(pool.total_allocated(), 4096);
    drop(small);
    // 2. A concurrent request needing more than Slab 1's projected remainder
    //    (3072 B > 4096 - 2048 = 2048 B) returns `None` immediately without
    //    blocking or overshooting the 8192 B cap.
    assert!(
        pool.allocate(3072).is_none(),
        "oversized concurrent request must fail fast without cap overshoot while Slab 1 allocates"
    );
    // 3. A concurrent request that fits Slab 1's projected remainder (2048 B)
    //    waits on `slab_ready` and lands on Slab 1 once it commits, keeping the
    //    pinned direct-H2D fast path without allocating a 3rd slab.
    let pool_t2 = pool.clone();
    let t2 = std::thread::spawn(move || pool_t2.allocate(2048));

    // Unblock Slab 1 and verify both Thread 1 and Thread 2 succeed on Slab 1.
    release_tx.send(()).unwrap();
    let second = t1
        .join()
        .unwrap()
        .expect("Slab 1 allocation should succeed");
    let third = t2
        .join()
        .unwrap()
        .expect("concurrent waiter fitting Slab 1 remainder should hit pinned slab");
    assert_eq!(pool.total_allocated(), 8192);
    assert_eq!(alloc_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    drop(first);
    drop(second);
    drop(third);
    assert_eq!(pool.unleased_bytes(), 8192);
}
