//! The `warm_restart` tests, moved out of `warm_restart.rs` unchanged.

#[test]
fn streaming_validate_and_coalesced_runs_preserve_refusal_precedence() {
    let dir = TempDir::new();
    let sample = record();
    let mut writer = StoreWriter::create(&dir.0, identity(31), 1 << 30).expect("writer");
    writer.write(&sample).expect("write 1");
    writer.write(&sample).expect("write 2");
    writer.finish().expect("finish");

    // 1. Streaming validate_all + rewind + streaming next_record round-trip.
    let mut reader = StoreReader::open(&dir.0, identity(31))
        .expect("open")
        .expect("store");
    assert_eq!(reader.validate_all().expect("validate_all"), 2);
    reader.rewind().expect("rewind");
    assert_eq!(reader.next_record().expect("rec 1"), Some(sample.clone()));
    assert_eq!(reader.next_record().expect("rec 2"), Some(sample.clone()));
    assert_eq!(reader.next_record().expect("eof"), None);

    // 2. Corrupt digest takes precedence over LayoutMismatch on a mismatched page_tokens.
    let mut raw = std::fs::read(dir.0.join(FILE_NAME)).expect("read store");
    // Patch the first record's encoded page_tokens (immediately after HEADER + len + digest).
    let rec_start = HEADER_BYTES + 24;
    raw[rec_start..rec_start + 4].copy_from_slice(&64u32.to_le_bytes());
    std::fs::write(dir.0.join(FILE_NAME), &raw).expect("write tampered");
    let mut reader = StoreReader::open(&dir.0, identity(31))
        .expect("open")
        .expect("store");
    assert_eq!(reader.validate_all().unwrap_err(), Refusal::Corrupt);
    reader.rewind().expect("rewind");
    assert_eq!(reader.next_record().unwrap_err(), Refusal::Corrupt);

    // 3. Valid digest with mismatched record page_tokens reports LayoutMismatch.
    let mut mismatch = sample.clone();
    mismatch.page_tokens = 64;
    mismatch.page_count = 4;
    mismatch.plane_widths = WIDTHS.iter().map(|w| w / 2).collect();
    let mut writer = StoreWriter::create(&dir.0, identity(31), 1 << 30).expect("writer");
    writer.write(&mismatch).expect("write mismatch");
    writer.finish().expect("finish");
    let mut reader = StoreReader::open(&dir.0, identity(31))
        .expect("open")
        .expect("store");
    assert_eq!(reader.validate_all().unwrap_err(), Refusal::LayoutMismatch);
    reader.rewind().expect("rewind");
    assert_eq!(reader.next_record().unwrap_err(), Refusal::LayoutMismatch);

    // 4. Fragmented page_ids coalesce maximal contiguous runs and singletons.
    struct RunSpy {
        io: PatternIo,
        runs: std::sync::Mutex<Vec<(usize, u32, usize)>>,
        pages: std::sync::Mutex<Vec<(usize, u32)>>,
    }
    impl ParkIo for RunSpy {
        fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
            self.pages.lock().unwrap().push((plane, page));
            self.io.read_plane_page(plane, page, out)
        }
        fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
            self.pages.lock().unwrap().push((plane, page));
            self.io.write_plane_page(plane, page, src)
        }
        fn read_plane_run(
            &self,
            plane: usize,
            first_page: u32,
            page_bytes: usize,
            out: &mut [u8],
        ) -> Result<()> {
            self.runs
                .lock()
                .unwrap()
                .push((plane, first_page, out.len() / page_bytes));
            self.io.read_plane_run(plane, first_page, page_bytes, out)
        }
        fn write_plane_run(
            &self,
            plane: usize,
            first_page: u32,
            page_bytes: usize,
            src: &[u8],
        ) -> Result<()> {
            self.runs
                .lock()
                .unwrap()
                .push((plane, first_page, src.len() / page_bytes));
            self.io.write_plane_run(plane, first_page, page_bytes, src)
        }
        fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
            self.io.read_state_row(slot, out)
        }
        fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
            self.io.write_state_row(slot, src)
        }
    }
    let page_ids = vec![0u32, 1, 2, 10, 20, 21, 22, 23];
    let spec = SessionSpec {
        tokens: (0..page_ids.len() as u32 * PAGE_TOKENS).collect(),
        page_tokens: PAGE_TOKENS,
        render_style: 1,
        thinking: false,
        images: Vec::new(),
        page_count: page_ids.len() as u32,
        last_used: 5,
        domain_digest: [0x22; 32],
        page_ids: page_ids.clone(),
    };
    let spy = RunSpy {
        io: PatternIo,
        runs: std::sync::Mutex::new(Vec::new()),
        pages: std::sync::Mutex::new(Vec::new()),
    };
    let captured = capture(&spy, &spec, &WIDTHS, 3).expect("capture");
    assert_eq!(
        *spy.runs.lock().unwrap(),
        vec![(0, 0, 3), (0, 20, 4), (1, 0, 3), (1, 20, 4)]
    );
    assert_eq!(*spy.pages.lock().unwrap(), vec![(0, 10), (1, 10)]);
    spy.runs.lock().unwrap().clear();
    spy.pages.lock().unwrap().clear();
    write_to(&spy, &captured, &page_ids, 3).expect("write_to");
    assert_eq!(
        *spy.runs.lock().unwrap(),
        vec![(0, 0, 3), (0, 20, 4), (1, 0, 3), (1, 20, 4)]
    );
    assert_eq!(*spy.pages.lock().unwrap(), vec![(0, 10), (1, 10)]);
}

    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    const PAGE_TOKENS: u32 = 128;
    const TOKENS: usize = 256;
    const WIDTHS: [u64; 2] = [32, 16];

    /// An in-memory device: plane pages and state rows keyed by placement.
    #[derive(Default)]
    struct FakeIo {
        pages: std::sync::Mutex<BTreeMap<(usize, u32), Vec<u8>>>,
        rows: std::sync::Mutex<BTreeMap<i64, Vec<u8>>>,
    }

    impl FakeIo {
        fn fill(&self, page_ids: &[u32], row_slot: i64) {
            for (plane, width) in WIDTHS.iter().copied().enumerate() {
                for (index, page) in page_ids.iter().copied().enumerate() {
                    let byte = (plane as u8 + 1) * 10 + index as u8;
                    self.pages
                        .lock()
                        .unwrap()
                        .insert((plane, page), vec![byte; width as usize]);
                }
            }
            self.rows
                .lock()
                .unwrap()
                .insert(row_slot, vec![0x5a; STATE_ROW_BYTES as usize]);
        }
    }

    impl ParkIo for FakeIo {
        fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
            let pages = self.pages.lock().unwrap();
            let bytes = pages
                .get(&(plane, page))
                .ok_or_else(|| anyhow::anyhow!("missing plane {plane} page {page}"))?;
            out.copy_from_slice(bytes);
            Ok(())
        }

        fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
            self.pages
                .lock()
                .unwrap()
                .insert((plane, page), src.to_vec());
            Ok(())
        }

        fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
            let rows = self.rows.lock().unwrap();
            let bytes = rows
                .get(&slot)
                .ok_or_else(|| anyhow::anyhow!("missing state row {slot}"))?;
            out.copy_from_slice(bytes);
            Ok(())
        }

        fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
            self.rows.lock().unwrap().insert(slot, src.to_vec());
            Ok(())
        }
    }

    fn spec() -> SessionSpec {
        SessionSpec {
            tokens: (0..TOKENS as u32).collect(),
            page_tokens: PAGE_TOKENS,
            render_style: 3,
            thinking: true,
            images: vec![ImageRecord {
                start: 4,
                len: 16,
                patches: 64,
                digest: [7; 16],
            }],
            page_count: 4,
            last_used: 99,
            domain_digest: [0x33; 32],
            page_ids: vec![7, 3],
        }
    }

    fn record() -> SessionRecord {
        let io = FakeIo::default();
        io.fill(&[7, 3], 11);
        capture(&io, &spec(), &WIDTHS, 11).expect("capture")
    }

    fn identity(seed: u8) -> StoreIdentity {
        StoreIdentity {
            content_id: [seed; 32],
            content_kind: 1,
            package_domain: [seed.wrapping_add(1); 32],
            binary_digest: [seed.wrapping_add(2); 32],
            layout_digest: [seed.wrapping_add(3); 32],
            page_tokens: PAGE_TOKENS,
            state_row_bytes: STATE_ROW_BYTES as u32,
            rank: 0,
            world: 1,
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "ember-warm-restart-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_parked_record_round_trips_through_every_placement() {
        let record = record();
        let encoded = record.encode().expect("encode");
        let decoded = SessionRecord::decode(&encoded).expect("decode");
        assert_eq!(decoded, record);
        assert_eq!(decoded.tokens, (0..TOKENS as u32).collect::<Vec<_>>());
        assert_eq!(decoded.pages(), 2);

        // A restore into different physical ids and a different state row must
        // reproduce the exact plane bytes and row.
        let target = FakeIo::default();
        write_to(&target, &decoded, &[12, 4], 5).expect("restore");
        for (plane, width) in WIDTHS.iter().copied().enumerate() {
            for (index, page) in [12u32, 4].into_iter().enumerate() {
                let got = target
                    .pages
                    .lock()
                    .unwrap()
                    .get(&(plane, page))
                    .cloned()
                    .expect("restored page");
                let source = decoded.planes[plane]
                    [index * width as usize..(index + 1) * width as usize]
                    .to_vec();
                assert_eq!(got, source, "plane {plane} page {page}");
            }
        }
        assert_eq!(
            target.rows.lock().unwrap().get(&5).cloned().expect("row"),
            decoded.row
        );

        // One flipped byte in the framed file is refused by the record digest,
        // never decoded into a partial restore.
        let dir = TempDir::new();
        let mut writer =
            StoreWriter::create(&dir.0, identity(5), 1 << 30).expect("corrupt-store writer");
        writer.write(&record).expect("corrupt-store write");
        writer.finish().expect("corrupt-store finish");
        let path = dir.0.join(FILE_NAME);
        let mut bytes = std::fs::read(&path).expect("read store");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, bytes).expect("write corrupt store");
        let mut reader = StoreReader::open(&dir.0, identity(5))
            .expect("open corrupt store")
            .expect("store exists");
        assert_eq!(
            reader
                .next_record()
                .expect_err("corrupt record must refuse"),
            Refusal::Corrupt
        );
    }

    #[test]
    fn a_store_refuses_another_package_or_binary() {
        let dir = TempDir::new();
        let writer_identity = identity(7);
        let mut writer = StoreWriter::create(&dir.0, writer_identity, 1 << 30).expect("writer");
        writer.write(&record()).expect("write");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);

        let reader = StoreReader::open(&dir.0, writer_identity).expect("same identity");
        let mut reader = reader.expect("store exists");
        assert!(reader.next_record().expect("record").is_some());
        assert!(reader.next_record().expect("end").is_none());

        let mut other_package = writer_identity;
        other_package.content_id[0] ^= 1;
        assert_eq!(
            StoreReader::open(&dir.0, other_package).expect_err("package refusal"),
            Refusal::PackageMismatch
        );

        let mut other_binary = writer_identity;
        other_binary.binary_digest[0] ^= 1;
        assert_eq!(
            StoreReader::open(&dir.0, other_binary).expect_err("binary refusal"),
            Refusal::BinaryMismatch
        );

        let mut other_layout = writer_identity;
        other_layout.layout_digest[0] ^= 1;
        assert_eq!(
            StoreReader::open(&dir.0, other_layout).expect_err("layout refusal"),
            Refusal::LayoutMismatch
        );
    }

    #[test]
    fn a_forged_frame_length_is_refused_without_reading_past_the_file() {
        let dir = TempDir::new();
        let mut writer = StoreWriter::create(&dir.0, identity(11), 1 << 30).expect("writer");
        writer.write(&record()).expect("write");
        writer.finish().expect("finish");
        let path = dir.0.join(FILE_NAME);
        let mut bytes = std::fs::read(&path).expect("read store");
        // Claim a second record in the header, then append eight length bytes
        // and a zero digest: the length is far larger than the file remainder.
        bytes[172..176].copy_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(64u64 << 20).to_le_bytes());
        bytes.extend_from_slice(&[0u8; DIGEST_BYTES]);
        std::fs::write(&path, bytes).expect("write forged store");
        let mut reader = StoreReader::open(&dir.0, identity(11))
            .expect("open forged store")
            .expect("store exists");
        assert!(reader.next_record().expect("first").is_some());
        assert_eq!(
            reader.next_record().expect_err("forged length must refuse"),
            Refusal::Corrupt
        );
    }

    #[test]
    fn the_store_bound_never_writes_past_its_limit() {
        let dir = TempDir::new();
        let sample = record();
        let one = sample.encoded_len() + FRAME_OVERHEAD;
        let mut writer = StoreWriter::create(&dir.0, identity(9), one * 2).expect("writer");
        writer.write(&sample).expect("first record");
        writer.write(&sample).expect("second record");
        assert!(writer.write(&sample).is_err(), "third record must refuse");
        drop(writer);

        // Dropping an unfininished writer leaves no visible store.
        assert!(StoreReader::open(&dir.0, identity(9))
            .expect("open")
            .is_none());

        let mut writer = StoreWriter::create(&dir.0, identity(9), one * 2).expect("writer");
        writer.write(&sample).expect("first record");
        writer.write(&sample).expect("second record");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 2);
        assert!(report.bytes <= one * 2);

        let mut reader = StoreReader::open(&dir.0, identity(9))
            .expect("open")
            .expect("store");
        assert!(reader.next_record().expect("one").is_some());
        assert!(reader.next_record().expect("two").is_some());
        assert!(reader.next_record().expect("end").is_none());
    }

    #[test]
    fn the_park_cutoff_is_the_watchdog_deadline_minus_the_margin() {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let cutoff = park_cutoff(Some(deadline)).expect("cutoff");
        assert_eq!(deadline - cutoff, PARK_MARGIN);
        assert_eq!(park_cutoff(None), None);

        // The predicate is inclusive and is the one the writer and the park
        // loop both use; a fixed clock pins it without a stop.
        let base = std::time::Instant::now();
        assert!(!at_or_past(None, base));
        assert!(!at_or_past(
            Some(base),
            base - std::time::Duration::from_millis(1)
        ));
        assert!(at_or_past(Some(base), base));
        assert!(at_or_past(
            Some(base),
            base + std::time::Duration::from_millis(1)
        ));
    }

    #[test]
    fn a_writer_past_its_cutoff_starts_no_record() {
        let dir = TempDir::new();
        let sample = record();
        let past = std::time::Instant::now() - std::time::Duration::from_secs(1);
        let mut writer = StoreWriter::create(&dir.0, identity(17), 1 << 30)
            .expect("writer")
            .with_stop_at(Some(past));
        let error = writer
            .write(&sample)
            .expect_err("a record past the cutoff must be refused");
        assert!(
            error.downcast_ref::<DeadlineReached>().is_some(),
            "expected DeadlineReached, got {error:#}"
        );
        // The refused record wrote nothing, so there is nothing to publish.
        let error = writer
            .finish()
            .expect_err("a park that wrote no record must refuse to publish");
        assert!(error.downcast_ref::<NothingParked>().is_some());
        assert!(StoreReader::open(&dir.0, identity(17))
            .expect("open")
            .is_none());
    }

    #[test]
    fn a_record_that_reaches_the_cutoff_before_its_sync_is_truncated() {
        let dir = TempDir::new();
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(21), 1 << 30).expect("writer");
        writer.write(&sample).expect("first record");
        // The seam crosses the cutoff after the frame is encoded: the record
        // must be discarded before `sync_data`, not flushed and published.
        let mut writer = writer.expire_before_sync();
        let error = writer
            .write(&sample)
            .expect_err("the cutoff must discard the second record");
        assert!(
            error.downcast_ref::<DeadlineReached>().is_some(),
            "expected DeadlineReached, got {error:#}"
        );
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);
        assert_eq!(report.bytes, sample.encoded_len() + FRAME_OVERHEAD);

        let mut reader = StoreReader::open(&dir.0, identity(21))
            .expect("open")
            .expect("store");
        assert_eq!(
            reader.next_record().expect("first").expect("record"),
            sample
        );
        assert!(reader.next_record().expect("end").is_none());
    }

    #[test]
    fn a_reused_temp_is_tightened_to_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new();
        let temp = dir.0.join(TEMP_NAME);
        std::fs::write(&temp, b"stale").expect("stale temp");
        std::fs::set_permissions(&temp, std::fs::Permissions::from_mode(0o644))
            .expect("chmod the stale temp");
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(23), 1 << 30).expect("writer");
        writer.write(&sample).expect("write");
        writer.finish().expect("finish");
        let mode = std::fs::metadata(dir.0.join(FILE_NAME))
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode, 0o600,
            "a reused temp must be tightened before the rename"
        );
    }

    #[test]
    fn a_record_aborted_at_the_cutoff_is_truncated_and_not_published() {
        let dir = TempDir::new();
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(19), 1 << 30).expect("writer");
        writer.write(&sample).expect("first record");
        // The seam crosses the cutoff after the first encoded field, i.e.
        // mid-frame: the writer must truncate that frame instead of leaving a
        // partial record the reader would refuse as corrupt.
        let mut writer = writer.abort_after_bytes(1);
        let error = writer
            .write(&sample)
            .expect_err("the cutoff must abort the second record");
        assert!(
            error.downcast_ref::<DeadlineReached>().is_some(),
            "expected DeadlineReached, got {error:#}"
        );
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);
        assert_eq!(report.bytes, sample.encoded_len() + FRAME_OVERHEAD);

        let mut reader = StoreReader::open(&dir.0, identity(19))
            .expect("open")
            .expect("store");
        assert_eq!(
            reader.next_record().expect("first").expect("record"),
            sample
        );
        assert!(reader.next_record().expect("end").is_none());

        // The rename keeps the temp's mode: the record digest is a corruption
        // check, not a security boundary.
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.0.join(FILE_NAME))
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn an_all_skipped_park_leaves_the_previous_store() {
        let dir = TempDir::new();
        let sample = record();
        let mut writer = StoreWriter::create(&dir.0, identity(13), 1 << 30).expect("writer");
        writer.write(&sample).expect("one record");
        assert_eq!(writer.finish().expect("finish").records, 1);

        // A park that skipped every resident session writes nothing; finishing
        // it must refuse rather than publish a header-only store.
        let writer = StoreWriter::create(&dir.0, identity(13), 1 << 30).expect("writer");
        let error = writer
            .finish()
            .expect_err("finish must refuse an empty park");
        assert!(
            error.downcast_ref::<NothingParked>().is_some(),
            "expected NothingParked, got {error:#}"
        );

        // The previous store survives untouched.
        let mut reader = StoreReader::open(&dir.0, identity(13))
            .expect("open")
            .expect("store");
        let first = reader.next_record().expect("first").expect("record");
        assert_eq!(first, sample);
        assert!(reader.next_record().expect("end").is_none());

        let temp_left = dir.0.join(TEMP_NAME).exists();
        assert!(!temp_left, "a refused park must remove its temp file");

        // A refusal in a directory with no previous store must not create one.
        let fresh = TempDir::new();
        let writer = StoreWriter::create(&fresh.0, identity(13), 1 << 30).expect("writer");
        assert!(
            writer.finish().is_err(),
            "an empty park must refuse with no previous store too"
        );
        assert!(StoreReader::open(&fresh.0, identity(13))
            .expect("open")
            .is_none());
    }

    #[test]
    fn the_default_bound_covers_the_ticket_fleet() {
        // 36 x 164.5k: 1,286 whole 128-token pages of 113,920 B plus one row.
        // (1,281 pages would be 163,968 tokens, not 164,500.)
        let page_bytes = 113_920u64;
        let row = STATE_ROW_BYTES;
        let per_session = 1_286 * page_bytes + row;
        let fleet = 36 * per_session;
        assert_eq!(per_session, 149_544_960);
        assert_eq!(fleet, 5_383_618_560);
        // The ticket's 890 B/token arithmetic is the same payload without the
        // page rounding and without the state rows. The difference is exactly
        // those two terms, not an approximation.
        let ticket = 36 * 164_500 * 890;
        let rows = 36 * row;
        let padding = 36 * (1_286 * 128 - 164_500) * 890;
        assert_eq!(fleet - ticket, rows + padding);
        // The store bound counts framed bytes: the payload plus token ids,
        // plane widths/prefixes, the 65 B fixed part and the 24 B frame.
        let tokens = 1_286 * 128 * 4;
        let framed = 36 * (per_session + tokens + 64 + 64 + 65 + 8 + FRAME_OVERHEAD);
        assert_eq!(framed, 5_407_330_212);
        assert!(framed < DEFAULT_LIMIT_BYTES);
    }

    /// The ticket store's real shape: 8 planes totalling 113,920 B per
    /// 128-token page, 1,286 pages (164,608 tokens), plus the 3,043,840 B row.
    const REAL_WIDTHS: [u64; 8] = [14_240; 8];

    /// A device-free `ParkIo` that generates and verifies bytes from
    /// `(plane, page, offset)` and `(slot, offset)`, so the realistic store does
    /// not need 5.38 GB of host RAM to hold the source.
    struct PatternIo;

    impl PatternIo {
        fn byte(plane: usize, page: u32, offset: usize) -> u8 {
            (plane as u32)
                .wrapping_mul(31)
                .wrapping_add(page.wrapping_mul(7))
                .wrapping_add(offset as u32) as u8
        }

        fn row_byte(slot: i64, offset: usize) -> u8 {
            (slot as u8).wrapping_add(offset as u8)
        }
    }

    impl ParkIo for PatternIo {
        fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
            for (offset, byte) in out.iter_mut().enumerate() {
                *byte = Self::byte(plane, page, offset);
            }
            Ok(())
        }

        fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
            for (offset, byte) in src.iter().enumerate() {
                anyhow::ensure!(
                    *byte == Self::byte(plane, page, offset),
                    "plane {plane} page {page} offset {offset} differs"
                );
            }
            Ok(())
        }

        fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
            for (offset, byte) in out.iter_mut().enumerate() {
                *byte = Self::row_byte(slot, offset);
            }
            Ok(())
        }

        fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
            for (offset, byte) in src.iter().enumerate() {
                anyhow::ensure!(
                    *byte == Self::row_byte(slot, offset),
                    "state row {slot} offset {offset} differs"
                );
            }
            Ok(())
        }
    }

    /// The CPU size/timing harness for the ticket's 36-session store. It is
    /// ignored by default because it writes 5.38 GB; run it to re-measure the
    /// park/restore wall clock on the host in question. It does not need CUDA
    /// and it is not a hit-rate claim.
    #[test]
    #[ignore = "writes the 5.41 GB ticket store; run manually"]
    fn the_ticket_store_round_trips_at_a_realistic_size() {
        const PAGES: u32 = 1_286;
        let dir = TempDir::new();
        let io = PatternIo;
        let spec = SessionSpec {
            tokens: (0..PAGES * PAGE_TOKENS).collect(),
            page_tokens: PAGE_TOKENS,
            render_style: 1,
            thinking: false,
            images: Vec::new(),
            page_count: PAGES,
            last_used: 7,
            domain_digest: [0x44; 32],
            page_ids: (0..PAGES).collect(),
        };
        let sample = capture(&io, &spec, &REAL_WIDTHS, 11).expect("capture");
        // Payload (planes + row) is 149,544,960 B; the encoded record adds the
        // 658,432 B token ids, the plane-width/prefix metadata and the 65 B
        // fixed part.
        assert_eq!(sample.encoded_len(), 150_203_593);
        let park_started = std::time::Instant::now();
        let mut writer =
            StoreWriter::create(&dir.0, identity(23), DEFAULT_LIMIT_BYTES).expect("writer");
        for _ in 0..36 {
            writer.write(&sample).expect("write");
        }
        let report = writer.finish().expect("finish");
        let park = park_started.elapsed();
        assert_eq!(report.records, 36);
        assert_eq!(report.bytes, 36 * (sample.encoded_len() + FRAME_OVERHEAD));

        let restore_started = std::time::Instant::now();
        let mut reader = StoreReader::open(&dir.0, identity(23))
            .expect("open")
            .expect("store");
        let mut restored = 0usize;
        while let Some(record) = reader.next_record().expect("record") {
            write_to(&io, &record, &(0..PAGES).collect::<Vec<_>>(), 11).expect("restore");
            restored += 1;
        }
        let restore = restore_started.elapsed();
        assert_eq!(restored, 36);
        println!(
            "ticket store: park {:.2} s, restore {:.2} s, {} B",
            park.as_secs_f64(),
            restore.as_secs_f64(),
            report.bytes
        );
    }

    #[test]
    fn a_records_encoded_len_is_its_real_length() {
        let sample = record();
        let encoded = sample.encode().expect("encode");
        assert_eq!(sample.encoded_len(), encoded.len() as u64);
        // Two pages per plane in this fixture: 256 tokens / 128 per page.
        let pages = TOKENS as u64 / PAGE_TOKENS as u64;
        let mut bare = sample.clone();
        bare.images.clear();
        let encoded = bare.encode().expect("encode bare");
        assert_eq!(bare.encoded_len(), encoded.len() as u64);
        let expected = 65
            + 4 * TOKENS as u64
            + 2 * 8
            + (8 + WIDTHS[0] * pages)
            + (8 + WIDTHS[1] * pages)
            + 8
            + STATE_ROW_BYTES;
        assert_eq!(
            bare.encoded_len(),
            expected,
            "the fixed part is 65 B: a 4-byte token count, not 8"
        );
    }

    #[test]
    fn a_stale_temp_is_replaced_and_never_published() {
        let dir = TempDir::new();
        // A watchdog `_exit` leaves the fixed temp behind; the next park
        // truncates it and publishes only after the rename.
        std::fs::write(dir.0.join(TEMP_NAME), b"orphaned park").expect("stale temp");
        let mut writer = StoreWriter::create(&dir.0, identity(17), 1 << 30).expect("writer");
        writer.write(&record()).expect("write");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 1);
        assert!(
            !dir.0.join(TEMP_NAME).exists(),
            "the rename must consume the temp"
        );
        let mut reader = StoreReader::open(&dir.0, identity(17))
            .expect("open")
            .expect("store");
        assert!(reader.next_record().expect("record").is_some());
    }

    #[test]
    fn a_symlink_at_the_temp_name_is_refused() {
        let dir = TempDir::new();
        let victim = dir.0.join("victim");
        std::fs::write(&victim, b"do not touch").expect("victim");
        std::os::unix::fs::symlink(&victim, dir.0.join(TEMP_NAME)).expect("symlink");
        let error = StoreWriter::create(&dir.0, identity(19), 1 << 30)
            .err()
            .expect("a symlink at the temp name must refuse");
        assert!(
            format!("{error:#}").contains("warm-restart.tmp"),
            "the refusal names the temp: {error:#}"
        );
        assert_eq!(
            std::fs::read(&victim).expect("victim reads"),
            b"do not touch",
            "O_NOFOLLOW must not write through the link"
        );
        assert!(!dir.0.join(FILE_NAME).exists());
    }

    #[test]
    fn a_second_live_park_cannot_share_the_directory() {
        let dir = TempDir::new();
        let first = StoreWriter::create(&dir.0, identity(21), 1 << 30).expect("first writer");
        let error = StoreWriter::create(&dir.0, identity(21), 1 << 30)
            .err()
            .expect("a second live writer must refuse");
        assert!(
            format!("{error:#}").contains("another park holds"),
            "the refusal names the lock: {error:#}"
        );
        drop(first);
        // The same directory is usable once the first writer is gone.
        let second = StoreWriter::create(&dir.0, identity(21), 1 << 30).expect("second writer");
        drop(second);
    }

    #[test]
    fn the_store_config_ignores_the_bound_without_a_directory() {
        assert!(config(None, 0).expect("no directory").is_none());
        assert!(config(None, 1234).expect("no directory").is_none());
        assert!(
            config(Some(PathBuf::from("/tmp/ember-warm")), 0).is_err(),
            "an enabled store must refuse a zero bound"
        );
        let config = config(Some(PathBuf::from("/tmp/ember-warm")), 1234)
            .expect("enabled store")
            .expect("config");
        assert_eq!(config.limit_bytes, 1234);
    }

    #[test]
    fn the_store_refuses_a_different_mapped_row_stride() {
        assert_eq!(
            store_row_bytes(Some(STATE_ROW_BYTES)).expect("DSV41"),
            STATE_ROW_BYTES
        );
        for wrong in [0, 122_023_177, STATE_ROW_BYTES + 1] {
            assert!(
                store_row_bytes(Some(wrong)).is_err(),
                "row stride {wrong} must disable the store"
            );
        }
        assert!(store_row_bytes(None).is_err(), "no state pool must refuse");
    }

    #[test]
    fn buffered_reader_and_reusable_writer_round_trip_and_refuse_trailing_bytes() {
        let dir = TempDir::new();
        let ident = identity(36);
        let rec1 = record();
        let mut rec2 = record();
        rec2.last_used = rec1.last_used + 77;
        rec2.tokens[0] = rec1.tokens[0].wrapping_add(11);

        let mut writer = StoreWriter::create(&dir.0, ident, 1 << 30).expect("writer");
        writer.write(&rec1).expect("write rec1");
        writer.write(&rec2).expect("write rec2");
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 2);

        let mut reader = StoreReader::open(&dir.0, ident).unwrap().unwrap();
        assert_eq!(reader.validate_all().unwrap(), 2);
        reader.rewind().unwrap();
        assert_eq!(reader.next_record().unwrap(), Some(rec1.clone()));
        assert_eq!(reader.next_record().unwrap(), Some(rec2.clone()));
        assert_eq!(reader.next_record().unwrap(), None);

        // Appending a stray trailing byte past header_count records must still refuse as Corrupt.
        let path = dir.0.join(FILE_NAME);
        let mut raw = std::fs::read(&path).unwrap();
        raw.push(0x00);
        std::fs::write(&path, &raw).unwrap();
        let mut reader = StoreReader::open(&dir.0, ident).unwrap().unwrap();
        assert_eq!(reader.validate_all().unwrap_err(), Refusal::Corrupt);
        reader.rewind().unwrap();
        assert_eq!(reader.next_record().unwrap(), Some(rec1));
        assert_eq!(reader.next_record().unwrap(), Some(rec2));
        assert_eq!(reader.next_record().unwrap_err(), Refusal::Corrupt);
    }

    #[test]
    fn parallel_validate_pipelined_restore_and_park_preserve_order_and_refusal_precedence() {
        let ident = identity(81);
        let base = record();
        let mut recs = Vec::with_capacity(6);
        for i in 0..6u64 {
            let mut r = base.clone();
            r.last_used = 500 + i;
            r.tokens[0] = i as u32;
            recs.push(r);
        }

        // 1. park_pipelined with interleaved skipped entries -> parallel validate_all ->
        //    pipelined Pass-2 restore must reproduce every record in exact order.
        let dir = TempDir::new();
        let mut writer = StoreWriter::create(&dir.0, ident, DEFAULT_LIMIT_BYTES).expect("writer");
        let inputs: Vec<Option<SessionRecord>> = vec![
            Some(recs[0].clone()),
            None,
            Some(recs[1].clone()),
            Some(recs[2].clone()),
            None,
            Some(recs[3].clone()),
            Some(recs[4].clone()),
            Some(recs[5].clone()),
        ];
        let out = park_pipelined(&mut writer, None, inputs, |item| item);
        assert_eq!(out.parked, 6);
        assert_eq!(out.skipped, 2);
        assert!(matches!(out.stop, ParkStopReason::Completed));
        let report = writer.finish().expect("finish");
        assert_eq!(report.records, 6);

        let mut reader = StoreReader::open(&dir.0, ident).unwrap().unwrap();
        assert_eq!(reader.validate_all().expect("parallel validate_all"), 6);
        assert!(reader.frame_index.is_some());
        reader.rewind().expect("rewind");
        let mut restored = Vec::new();
        reader
            .for_each_record_pipelined(|r| restored.push(r))
            .expect("pipelined restore");
        assert_eq!(restored, recs);

        // 2. Trailing stray byte on a multi-record store is refused by parallel validate_all.
        let path = dir.0.join(FILE_NAME);
        let mut with_tail = std::fs::read(&path).unwrap();
        with_tail.push(0x99);
        std::fs::write(&path, &with_tail).unwrap();
        let mut reader = StoreReader::open(&dir.0, ident).unwrap().unwrap();
        assert_eq!(reader.validate_all().unwrap_err(), Refusal::Corrupt);

        // 3. Refusal precedence: frame 0 LayoutMismatch must win over frame 3 Corrupt
        //    AND over a truncated/forged frame header at frame 2.
        let dir_prec = TempDir::new();
        let mut mismatch = base.clone();
        mismatch.page_tokens = 64;
        mismatch.page_count = 4;
        mismatch.plane_widths = WIDTHS.iter().map(|w| w / 2).collect();
        let mut w = StoreWriter::create(&dir_prec.0, ident, DEFAULT_LIMIT_BYTES).unwrap();
        w.write(&mismatch).unwrap();
        w.write(&recs[1]).unwrap();
        w.write(&recs[2]).unwrap();
        w.write(&recs[3]).unwrap();
        w.finish().unwrap();

        let prec_path = dir_prec.0.join(FILE_NAME);
        let orig_bytes = std::fs::read(&prec_path).unwrap();
        // Flip a byte in frame 3 (near EOF): frame 0 LayoutMismatch must still win.
        let mut bad_frame3 = orig_bytes.clone();
        let last = bad_frame3.len() - 1;
        bad_frame3[last] ^= 0xff;
        std::fs::write(&prec_path, &bad_frame3).unwrap();
        let mut reader = StoreReader::open(&dir_prec.0, ident).unwrap().unwrap();
        assert_eq!(reader.validate_all().unwrap_err(), Refusal::LayoutMismatch);

        // Truncate inside frame 2: frame 0 LayoutMismatch must STILL win over
        // the framing/EOF corruption at frame 2.
        let rec0_end = HEADER_BYTES + (mismatch.encoded_len() + FRAME_OVERHEAD) as usize;
        let rec1_end = rec0_end + (recs[1].encoded_len() + FRAME_OVERHEAD) as usize;
        std::fs::write(&prec_path, &orig_bytes[..rec1_end + 12]).unwrap();
        let mut reader = StoreReader::open(&dir_prec.0, ident).unwrap().unwrap();
        assert_eq!(reader.validate_all().unwrap_err(), Refusal::LayoutMismatch);

        // 4. park_pipelined respects StoreFull without deadlocking or publishing partial records.
        let dir_full = TempDir::new();
        let one_framed = base.encoded_len() + FRAME_OVERHEAD;
        let mut w_full = StoreWriter::create(&dir_full.0, ident, one_framed * 2).unwrap();
        let out_full = park_pipelined(&mut w_full, None, recs.iter().cloned(), Some);
        assert_eq!(out_full.parked, 2);
        assert!(matches!(out_full.stop, ParkStopReason::StoreFull));
        let rep_full = w_full.finish().unwrap();
        assert_eq!(rep_full.records, 2);

        // 5. park_pipelined respects past cutoff before capturing any record.
        let dir_cut = TempDir::new();
        let past = std::time::Instant::now() - std::time::Duration::from_secs(1);
        let mut w_cut = StoreWriter::create(&dir_cut.0, ident, DEFAULT_LIMIT_BYTES)
            .unwrap()
            .with_stop_at(Some(past));
        let mut captured = 0usize;
        let out_cut = park_pipelined(&mut w_cut, Some(past), recs.iter().cloned(), |r| {
            captured += 1;
            Some(r)
        });
        assert_eq!(captured, 0);
        assert_eq!(out_cut.parked, 0);
        assert!(matches!(out_cut.stop, ParkStopReason::CutoffBeforeCapture));
    }

    mod transfer_tests {
        use super::*;
        use crate::session::readback::PinnedD2hOps;
        use crate::warm_restart::transfer::{
            take_test_fault_stops, ParkTransferOps, ParkTransferStaging, PARK_STAGING_BYTES,
        };

        const PLANE_STRIDE_VA: u64 = 1u64 << 32;
        const ROW_BASE_VA: u64 = 1u64 << 48;

        struct MockTransferOps {
            planes: Vec<Vec<u8>>,
            row: Vec<u8>,
            dtoh_calls: usize,
            htod_calls: usize,
            event_records: usize,
            event_syncs: usize,
            stream_syncs: usize,
            skip_dtoh_call: Option<usize>,
            corrupt_row_copy: Option<usize>,
            fail_htod_at: Option<usize>,
            fail_dtoh_at: Option<usize>,
            fail_stream_sync: bool,
        }

        impl MockTransferOps {
            fn new(plane_count: usize, pages: usize, page_bytes: usize, row_bytes: usize) -> Self {
                let mut planes = Vec::with_capacity(plane_count);
                for p in 0..plane_count {
                    let mut buf = vec![0u8; pages * page_bytes];
                    for (i, b) in buf.iter_mut().enumerate() {
                        *b = ((p * 37 + i * 13 + 7) & 0xff) as u8;
                    }
                    planes.push(buf);
                }
                let mut row = vec![0u8; row_bytes];
                for (i, b) in row.iter_mut().enumerate() {
                    *b = ((i * 29 + 19) & 0xff) as u8;
                }
                Self {
                    planes,
                    row,
                    dtoh_calls: 0,
                    htod_calls: 0,
                    event_records: 0,
                    event_syncs: 0,
                    stream_syncs: 0,
                    skip_dtoh_call: None,
                    corrupt_row_copy: None,
                    fail_htod_at: None,
                    fail_dtoh_at: None,
                    fail_stream_sync: false,
                }
            }

            fn src_slice(&self, va: u64, len: usize) -> &[u8] {
                if va >= ROW_BASE_VA {
                    let off = (va - ROW_BASE_VA) as usize;
                    &self.row[off..off + len]
                } else {
                    let p = (va / PLANE_STRIDE_VA) as usize;
                    let off = (va % PLANE_STRIDE_VA) as usize;
                    &self.planes[p][off..off + len]
                }
            }

            fn dst_slice_mut(&mut self, va: u64, len: usize) -> &mut [u8] {
                if va >= ROW_BASE_VA {
                    let off = (va - ROW_BASE_VA) as usize;
                    &mut self.row[off..off + len]
                } else {
                    let p = (va / PLANE_STRIDE_VA) as usize;
                    let off = (va % PLANE_STRIDE_VA) as usize;
                    &mut self.planes[p][off..off + len]
                }
            }
        }

        impl PinnedD2hOps for MockTransferOps {
            fn copy_dtoh_async(&mut self, _stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
                self.dtoh_calls += 1;
                if self.fail_dtoh_at == Some(self.dtoh_calls) {
                    anyhow::bail!("injected dtoh error");
                }
                if self.skip_dtoh_call == Some(self.dtoh_calls) {
                    // Leave sentinel words untouched to force rollback + recopy.
                    return Ok(());
                }
                dst.copy_from_slice(self.src_slice(src, dst.len()));
                if src >= ROW_BASE_VA && self.corrupt_row_copy == Some(self.dtoh_calls) {
                    dst[0] ^= 0xff;
                }
                Ok(())
            }

            fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
                self.event_records += 1;
                Ok(())
            }

            fn event_sync(&mut self, _event: u64) -> Result<()> {
                self.event_syncs += 1;
                Ok(())
            }

            fn stream_sync(&mut self, _stream: u64) -> Result<()> {
                self.stream_syncs += 1;
                if self.fail_stream_sync {
                    anyhow::bail!("injected stream_sync drain failure");
                }
                Ok(())
            }
        }

        impl ParkTransferOps for MockTransferOps {
            fn copy_htod_async(&mut self, _stream: u64, dst: u64, src: &[u8]) -> Result<()> {
                self.htod_calls += 1;
                if self.fail_htod_at == Some(self.htod_calls) {
                    anyhow::bail!("injected htod error");
                }
                self.dst_slice_mut(dst, src.len()).copy_from_slice(src);
                Ok(())
            }
        }

        #[test]
        fn pinned_transfer_roundtrip_contiguous_and_fragmented_reduces_syncs() {
            let plane_count = 32usize;
            let page_bytes = 16 * 1024usize;
            let widths = vec![page_bytes as u64; plane_count];
            let frag_ids = vec![0u32, 1, 5, 6, 9, 10, 14, 15];
            let row_bytes = STATE_ROW_BYTES as usize;
            let mut src_ops = MockTransferOps::new(plane_count, 20, page_bytes, row_bytes);
            let mut staging =
                ParkTransferStaging::from_parts(vec![0u8; PARK_STAGING_BYTES], 1, [10, 11]);

            let mut captured_planes = Vec::new();
            let mut captured_row = Vec::new();
            staging
                .capture_record_with(
                    &mut src_ops,
                    &frag_ids,
                    &widths,
                    0,
                    row_bytes,
                    &mut captured_planes,
                    &mut captured_row,
                    |p, first, _len| {
                        Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * (page_bytes as u64))
                    },
                    |_| Ok(ROW_BASE_VA),
                )
                .expect("capture");

            // 32 planes x 4 fragmented runs = 128 plane runs (4 MiB total) + 3.04 MiB row:
            // legacy synchronous path takes 128 + 6 = 134 syncs; batched pinned takes <= 4.
            assert!(
                src_ops.event_syncs + src_ops.stream_syncs <= 4,
                "expected <= 4 syncs, got event={} stream={}",
                src_ops.event_syncs,
                src_ops.stream_syncs
            );
            assert_eq!(captured_planes.len(), plane_count);
            assert_eq!(captured_row, src_ops.row);
            for (p, got) in captured_planes.iter().enumerate() {
                for (logical, &phys) in frag_ids.iter().enumerate() {
                    let expected = &src_ops.planes[p]
                        [phys as usize * page_bytes..(phys as usize + 1) * page_bytes];
                    assert_eq!(&got[logical * page_bytes..(logical + 1) * page_bytes], expected);
                }
            }

            // Restore 3 records into distinct target pages with cross-record
            // packing and one trailing finish_writes_with fence.
            let dst_ids = vec![2u32, 3, 4, 5, 11, 12, 13, 14];
            let mut dst_ops = MockTransferOps::new(plane_count, 20, page_bytes, row_bytes);
            for p in &mut dst_ops.planes {
                p.fill(0);
            }
            dst_ops.row.fill(0);
            for _ in 0..3 {
                staging
                    .restore_record_with(
                        &mut dst_ops,
                        &dst_ids,
                        &widths,
                        0,
                        &captured_planes,
                        &captured_row,
                        |p, first, _len| {
                            Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * (page_bytes as u64))
                        },
                        |_| Ok(ROW_BASE_VA),
                    )
                    .expect("restore");
            }
            staging
                .finish_writes_with(&mut dst_ops)
                .expect("finish_writes");
            assert_eq!(dst_ops.stream_syncs, 0);
            // 3 records x 7.04 MiB = 21.1 MiB packed across 4 MiB halves -> <= 6 event syncs
            // (vs 3 x (65 + 2) = 201 syncs on legacy path).
            assert!(
                dst_ops.event_syncs <= 6,
                "expected <= 6 H2D event syncs across 3 records, got {}",
                dst_ops.event_syncs
            );
            assert_eq!(dst_ops.row, src_ops.row);
            for (p, expected_plane) in captured_planes.iter().enumerate() {
                for (logical, &phys) in dst_ids.iter().enumerate() {
                    let got = &dst_ops.planes[p]
                        [phys as usize * page_bytes..(phys as usize + 1) * page_bytes];
                    assert_eq!(
                        got,
                        &expected_plane[logical * page_bytes..(logical + 1) * page_bytes]
                    );
                }
            }
            assert!(!staging.has_in_flight());
        }

        #[test]
        fn pinned_transfer_d2h_recopy_rollback_recovers_exact_planes_and_state_row() {
            let plane_count = 6usize;
            let page_bytes = 4 * 1024usize;
            let widths = vec![page_bytes as u64; plane_count];
            let page_ids = vec![0u32, 1];
            let row_bytes = 2048usize;
            // Small 16 KiB halves force multiple batches across the 6 planes (48 KiB total).
            let mut ops = MockTransferOps::new(plane_count, 4, page_bytes, row_bytes);
            // Force unlanded sentinel on plane copy 3 (batch 1) to exercise Rollback + recopy,
            // and corrupt first state-row copy to exercise Witness::Agree recopy.
            ops.skip_dtoh_call = Some(3);
            ops.corrupt_row_copy = Some(8);
            let mut staging = ParkTransferStaging::from_parts(vec![0u8; 32 * 1024], 1, [20, 21]);
            let mut planes = Vec::new();
            let mut row = Vec::new();
            staging
                .capture_record_with(
                    &mut ops,
                    &page_ids,
                    &widths,
                    0,
                    row_bytes,
                    &mut planes,
                    &mut row,
                    |p, first, _len| {
                        Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * (page_bytes as u64))
                    },
                    |_| Ok(ROW_BASE_VA),
                )
                .expect("capture recovers via rollback + recopy");
            assert_eq!(planes.len(), plane_count);
            for (p, got) in planes.iter().enumerate() {
                assert_eq!(got, &ops.planes[p][..2 * page_bytes]);
            }
            assert_eq!(row, ops.row);
            assert!(!staging.is_faulted());
        }

        #[test]
        fn pinned_transfer_upfront_va_validation_issues_zero_dma() {
            let widths = vec![4096u64; 4];
            let page_ids = vec![0u32, 1];
            let mut ops = MockTransferOps::new(4, 4, 4096, 1024);
            let mut staging = ParkTransferStaging::from_parts(vec![0u8; 32 * 1024], 1, [30, 31]);

            let mut planes = Vec::new();
            let mut row = Vec::new();
            let err = staging
                .capture_record_with(
                    &mut ops,
                    &page_ids,
                    &widths,
                    0,
                    1024,
                    &mut planes,
                    &mut row,
                    |p, first, _len| {
                        if p == 3 {
                            anyhow::bail!("plane 3 OOB");
                        }
                        Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * 4096)
                    },
                    |_| Ok(ROW_BASE_VA),
                )
                .unwrap_err();
            assert!(err.to_string().contains("plane 3 OOB"));
            assert_eq!(ops.dtoh_calls, 0);
            assert_eq!(ops.event_records, 0);
            assert_eq!(ops.event_syncs, 0);
            assert!(!staging.is_faulted());

            let src_planes = vec![vec![0x5Au8; 8192]; 4];
            let src_row = vec![0x3Cu8; 1024];
            let err = staging
                .restore_record_with(
                    &mut ops,
                    &page_ids,
                    &widths,
                    -1,
                    &src_planes,
                    &src_row,
                    |p, first, _len| Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * 4096),
                    |_| anyhow::bail!("invalid state row slot"),
                )
                .unwrap_err();
            assert!(err.to_string().contains("invalid state row slot"));
            assert_eq!(ops.htod_calls, 0);
            assert!(!staging.is_faulted());
        }

        #[test]
        fn pinned_transfer_error_drains_cleanly_or_poisons_with_fault_stop_563() {
            let _ = take_test_fault_stops();
            let widths = vec![4096u64; 2];
            let page_ids = vec![0u32];
            let src_planes = vec![vec![0xABu8; 4096]; 2];
            let src_row = vec![0xCDu8; 1024];

            // 1. Drained H2D error: stream_sync succeeds -> unpoisoned, 0 fault stops.
            let mut ops = MockTransferOps::new(2, 2, 4096, 1024);
            ops.fail_htod_at = Some(2);
            let mut staging = ParkTransferStaging::from_parts(vec![0u8; 32 * 1024], 1, [40, 41]);
            let err = staging
                .restore_record_with(
                    &mut ops,
                    &page_ids,
                    &widths,
                    0,
                    &src_planes,
                    &src_row,
                    |p, first, _len| Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * 4096),
                    |_| Ok(ROW_BASE_VA),
                )
                .unwrap_err();
            assert!(format!("{err:#}").contains("injected htod error"));
            assert_eq!(ops.stream_syncs, 1);
            assert!(!staging.is_faulted());
            assert!(!staging.has_in_flight());
            assert_eq!(take_test_fault_stops(), 0);

            // Subsequent restore succeeds cleanly after drain.
            ops.fail_htod_at = None;
            staging
                .restore_record_with(
                    &mut ops,
                    &page_ids,
                    &widths,
                    0,
                    &src_planes,
                    &src_row,
                    |p, first, _len| Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * 4096),
                    |_| Ok(ROW_BASE_VA),
                )
                .expect("restore after drained failure");
            staging.finish_writes_with(&mut ops).expect("finish");
            assert_eq!(ops.row, src_row);

            // 2. Undrained H2D error (#563): stream_sync fails -> poisoned + fault_stop.
            ops.fail_htod_at = Some(ops.htod_calls + 1);
            ops.fail_stream_sync = true;
            let _ = staging
                .restore_record_with(
                    &mut ops,
                    &page_ids,
                    &widths,
                    0,
                    &src_planes,
                    &src_row,
                    |p, first, _len| Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * 4096),
                    |_| Ok(ROW_BASE_VA),
                )
                .unwrap_err();
            assert!(staging.is_faulted());
            assert_eq!(take_test_fault_stops(), 1);
            // Subsequent call is refused while poisoned.
            let poisoned_err = staging.finish_writes_with(&mut ops).unwrap_err();
            assert!(poisoned_err.to_string().contains("poisoned"));
            drop(staging);
            // Drop of an already-faulted window does not emit a duplicate fault stop.
            assert_eq!(take_test_fault_stops(), 0);

            // 3. Undrained D2H error (#563): stream_sync fails -> poisoned + fault_stop.
            let mut d2h_ops = MockTransferOps::new(2, 2, 4096, 1024);
            d2h_ops.fail_dtoh_at = Some(1);
            d2h_ops.fail_stream_sync = true;
            let mut d2h_staging =
                ParkTransferStaging::from_parts(vec![0u8; 32 * 1024], 1, [50, 51]);
            let mut out_planes = Vec::new();
            let mut out_row = Vec::new();
            let _ = d2h_staging
                .capture_record_with(
                    &mut d2h_ops,
                    &page_ids,
                    &widths,
                    0,
                    1024,
                    &mut out_planes,
                    &mut out_row,
                    |p, first, _len| Ok((p as u64) * PLANE_STRIDE_VA + (first as u64) * 4096),
                    |_| Ok(ROW_BASE_VA),
                )
                .unwrap_err();
            assert!(d2h_staging.is_faulted());
            assert_eq!(take_test_fault_stops(), 1);
            drop(d2h_staging);
            assert_eq!(take_test_fault_stops(), 0);
        }
    }
