use super::{
    bulk_row_tokens, check_completion_table_capacity, feedback_frame_byte_offset,
    feedback_uses_mapped_host, landed_or_unsampled, pending_row_offset, pending_slot_words,
    record_header, record_header_bytes, record_tokens_from_words, FeedbackSource, RecordLayout,
    StagingIndex, PENDING_UNLANDED,
};

/// pkg31's own declaration: `[2, 16, 24]` int64, 6,144 B. The three strides every
/// slot-aware read depends on come from these numbers, not from a constant.
#[test]
fn pkg31_row_and_frame_strides_come_from_the_declared_shape() {
    let l = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
    assert_eq!((l.frames(), l.lanes(), l.words()), (2, 16, 24));
    assert_eq!(l.row_bytes(), 192, "24 int64 per lane row");
    assert_eq!(l.frame_bytes(), 3_072, "16 lanes per frame");
    assert_eq!(l.table_bytes(), 6_144, "the declared buffer capacity");
    assert_eq!(l.row_offset(0, 0), Some(0));
    assert_eq!(l.row_offset(0, 1), Some(192), "lane 1 is one row in");
    assert_eq!(l.row_offset(0, 15), Some(2_880), "last lane of frame 0");
    assert_eq!(
        l.row_offset(1, 0),
        Some(3_072),
        "frame 1 starts after 16 rows"
    );
    assert_eq!(l.row_offset(1, 15), Some(5_952), "last row of the table");
}

/// A reference-packed package declares the header only. The same arithmetic must
/// give a 64 B row and a 1,024 B frame, which is why nothing may assume 24 words.
#[test]
fn a_header_only_record_has_its_own_strides() {
    let l = RecordLayout::from_shape(&[2, 16, 8]).unwrap();
    assert_eq!(l.row_bytes(), 64);
    assert_eq!(l.frame_bytes(), 1_024);
    assert_eq!(l.table_bytes(), 2_048);
    assert_eq!(l.row_offset(0, 1), Some(64));
    assert_eq!(l.row_offset(1, 3), Some(1_024 + 192));
}

#[test]
fn feedback_frames_are_selected_by_the_staged_frame_index() {
    let (frame, at) = feedback_frame_byte_offset(2, 16, 7, 0).unwrap();
    assert_eq!((frame, at), (0, 0));
    let (frame, at) = feedback_frame_byte_offset(2, 16, 7, 1).unwrap();
    assert_eq!((frame, at), (1, 16 * 7 * 4));
    let (frame, at) = feedback_frame_byte_offset(2, 16, 7, 9).unwrap();
    assert_eq!((frame, at), (1, 16 * 7 * 4), "a frame past the pair clamps");
    assert!(feedback_frame_byte_offset(2, usize::MAX, 2, 1).is_err());
}

/// Fewer axes still mean the same thing: one frame of lanes, or one record.
#[test]
fn two_and_one_axis_shapes_are_one_frame() {
    let flat = RecordLayout::from_shape(&[16, 24]).unwrap();
    assert_eq!((flat.frames(), flat.lanes(), flat.words()), (1, 16, 24));
    assert_eq!(flat.row_offset(0, 2), Some(384));
    let one = RecordLayout::from_shape(&[24]).unwrap();
    assert_eq!((one.frames(), one.lanes(), one.words()), (1, 1, 24));
    assert_eq!(one.row_offset(0, 0), Some(0));
    assert_eq!(one.row_offset(0, 1), None, "a one-row table has one row");
}

/// A slot the package does not declare has no row: the reader must fail rather
/// than fall back to row 0, which is another live request's record.
#[test]
fn a_slot_past_the_declared_lanes_has_no_row() {
    let l = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
    assert_eq!(l.row_offset(0, 16), None);
    assert_eq!(l.row_offset(2, 0), None);
    assert_eq!(l.row_offset(9, 9), None);
    assert_eq!(RecordLayout::from_shape(&[0, 16, 24]), None);
    assert_eq!(RecordLayout::from_shape(&[]), None);
}

/// The vector rule, both widths, on rows that look like real ones.
#[test]
fn the_token_vector_is_read_at_word_sixteen() {
    let mut row = vec![0i64; 24];
    row[..8].copy_from_slice(&[7, 12, 14, 1, 818, 1, 0, 0]);
    row[8] = 1;
    row[16] = 818;
    assert_eq!(record_tokens_from_words(&row, 24), vec![818]);
    // Four ids with one unused (-1) entry.
    row[8] = 4;
    row[16..20].copy_from_slice(&[818, 5279, -1, 529]);
    assert_eq!(record_tokens_from_words(&row, 24), vec![818, 5279, 529]);
    // A truncated read that does not reach the vector fields yields nothing, and
    // must not panic on the slice.
    assert!(record_tokens_from_words(&row[..10], 24).is_empty());
    assert!(record_tokens_from_words(&[], 24).is_empty());
}

/// A header-only row publishes its scalar token at field 4, and a set error word
/// suppresses it - the rule the Qwen3.5 `err=72` refused init needed.
#[test]
fn a_header_only_row_publishes_field_four_unless_it_failed() {
    assert_eq!(
        record_tokens_from_words(&[1, 2, 14, 1, 818, 1, 0, 0], 8),
        vec![818]
    );
    assert!(record_tokens_from_words(&[1, 2, 14, 1, 818, 1, 72, 0], 8).is_empty());
    assert!(record_tokens_from_words(&[1, 2, 0, 0, -1, 1, 0, 0], 8).is_empty());
}

/// The full header read is clamped to the declared row width and to the table,
/// the way the token-vector reader clamps its own read. A fixed 64 B read from a
/// narrower row takes the next row's header (or, on the last row, memory past the
/// table).
#[test]
fn a_header_read_stops_at_the_declared_row_width() {
    // A full 8-word row is exactly the header.
    assert_eq!(record_header_bytes(8, 0, 128), 64);
    assert_eq!(record_header_bytes(24, 0, 6_144), 64);
    // A 3-word row declares 24 B; reading 64 would take two more lanes' words.
    assert_eq!(record_header_bytes(3, 0, 72), 24);
    // The last row of a [2, lanes, 8] table still reads its own 64 B.
    assert_eq!(record_header_bytes(8, 64, 128), 64);
    // ... and a row at the very end of the table reads nothing, never past it.
    assert_eq!(record_header_bytes(8, 128, 128), 0);
}

/// A table allocation shorter than the shape it declares is malformed, not an
/// empty table, so the reader refuses it before copying any row.
#[test]
fn a_completion_table_shorter_than_its_declared_shape_is_refused() {
    let layout = RecordLayout::from_shape(&[2, 16, 21]).unwrap();
    assert_eq!(layout.table_bytes(), 5_376);
    assert!(check_completion_table_capacity(5_376, &layout).is_ok());
    let error = check_completion_table_capacity(5_375, &layout)
        .unwrap_err()
        .to_string();
    assert!(error.contains("completion_records"), "{error}");
    assert!(error.contains("5376"), "{error}");
}

/// A narrow row publishes no status or error word; the header reader must return
/// zeros there, not the next row's values and not a panic.
#[test]
fn a_narrow_header_pads_with_zero_instead_of_the_next_row() {
    assert_eq!(
        record_header(&[1, 2, 3, 4, 5, 6, 7, 8]),
        (1, 2, 3, 4, 5, 6, 7, 8)
    );
    assert_eq!(record_header(&[9, 10, 11]), (9, 10, 11, 0, 0, 0, 0, 0));
    assert_eq!(record_header(&[]), (0, 0, 0, 0, 0, 0, 0, 0));
}

/// The pending-token array is one int64 per slot: slot 3 is byte 24, and a slot
/// past the capacity reads nothing.
#[test]
fn the_pending_token_row_is_the_slot() {
    assert_eq!(pending_row_offset(&[16], 0), Some(0));
    assert_eq!(pending_row_offset(&[16], 3), Some(24));
    assert_eq!(pending_row_offset(&[16], 15), Some(120));
    assert_eq!(pending_row_offset(&[16], 16), None);
    assert_eq!(pending_row_offset(&[16], -1), None);
    assert_eq!(pending_row_offset(&[1], 0), Some(0));
    assert_eq!(pending_row_offset(&[1], 1), None);
    assert_eq!(pending_row_offset(&[], 0), None);
}

/// A pinned page copy answers each lane its own slot's word. A word the copy
/// has not landed still reads the sentinel, so the wave's settle predicate can
/// copy again instead of committing it as a sample; a slot past the page reads
/// `-1`, never a neighbour's word.
#[test]
fn a_pinned_page_answers_each_slot_and_keeps_an_unlanded_word_visible() {
    let page: Vec<u8> = [11i64, PENDING_UNLANDED, 248_044]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let words = pending_slot_words(&page, &[2, 1, 0, 3, -1]);
    assert_eq!(words, vec![248_044, PENDING_UNLANDED, 11, -1, -1]);
    assert_eq!(landed_or_unsampled(words[1]), -1);
    assert_eq!(landed_or_unsampled(words[0]), 248_044);
    // Grouped speculative readback borrows the validated usize slot order.
    let mut from_wave = Vec::new();
    super::pending_slot_words_into(&page, 0, &[2usize, 1, 0, 3, usize::MAX], &mut from_wave);
    assert_eq!(from_wave, words);
}

#[test]
fn speculative_pending_reads_copy_the_physical_slot_window() {
    // #998 c98055: all four rank bodies bind an int64[64] request_pending_token.
    let page: Vec<_> = (0..64i64)
        .map(|i| if i == 5 { PENDING_UNLANDED } else { i + 100 })
        .flat_map(i64::to_le_bytes)
        .collect();
    for (slots, expected) in [
        (&[19][..], 152..160),
        (&[7, 4, 6, 5, 4], 32..64),
        (&[0, 63], 0..512),
        (&[3, -1], 0..512),
        (&[64, 5], 0..512),
        (&[], 0..512),
    ] {
        let range =
            super::CompletionRows::covering(slots.iter().copied()).pending_range(page.len());
        assert_eq!(range, expected);
        let mut words = Vec::new();
        super::pending_slot_words_into(&page[range.clone()], range.start / 8, slots, &mut words);
        assert_eq!(words, pending_slot_words(&page, slots));
    }
}

/// The bulk reader's row rule is the per-lane pair's: a valid ABI3 row
/// publishes its vector and status, the sampler's fail-closed sentinel
/// publishes nothing, and a header the ABI-4 invariants refuse degrades to
/// the status 1 the per-lane call site used.
#[test]
fn the_bulk_row_reader_matches_the_per_lane_reader() {
    let layout = RecordLayout::from_shape(&[3, 24]).unwrap();
    let mut record = [0i64; 24];
    record[..8].copy_from_slice(&[1, 7, 2, 0, 22, 1, 0, 0]);
    record[8] = 2; // emitted
    record[9] = 1; // offered
    record[12] = -1;
    record[15] = 2; // width
    record[16..18].copy_from_slice(&[11, 22]);
    record[18..].fill(-1);

    let mut sentinel = [0i64; 24];
    sentinel[..8].copy_from_slice(&[1, 7, 2, 0, -1, 1, 0, 0]);
    sentinel[8] = 1;
    sentinel[12] = -1;
    sentinel[15] = 1;
    sentinel[16..].fill(-1);

    // A refused header: generation 0. Word 5 says "finished", so a reader
    // that took the status from an unchecked row would report terminal.
    let mut refused = [0i64; 24];
    refused[..8].copy_from_slice(&[0, 7, 0, 0, -1, 2, 0, 0]);
    refused[12] = -1;
    refused[15] = 1;
    refused[16..].fill(-1);

    let raw: Vec<u8> = record
        .iter()
        .chain(&sentinel)
        .chain(&refused)
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(bulk_row_tokens(&raw, &layout, 0, 0), (vec![11, 22], 1));
    assert_eq!(
        bulk_row_tokens(&raw, &layout, 0, 1),
        (Vec::new(), 1),
        "the -1 sampler sentinel is no publication"
    );
    assert_eq!(
        bulk_row_tokens(&raw, &layout, 0, 2),
        (Vec::new(), 1),
        "a refused header is the call site's status 1, not its words[5]"
    );
}

/// A header-only package publishes field 4 unless its error word is set -
/// the same rule `read_record_tokens` applies to an eight-word row.
#[test]
fn a_bulk_header_only_row_publishes_field_four_unless_it_failed() {
    let layout = RecordLayout::from_shape(&[1, 8]).unwrap();
    let ok: Vec<u8> = [7i64, 12, 14, 1, 818, 1, 0, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(bulk_row_tokens(&ok, &layout, 0, 0), (vec![818], 1));
    let failed: Vec<u8> = [7i64, 12, 14, 1, 818, 1, 72, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(bulk_row_tokens(&failed, &layout, 0, 0), (Vec::new(), 1));
}

#[test]
fn feedback_uses_mapped_host_covers_pipelined_c1_side_ahead_and_preserves_device_paths() {
    let mut arena: Option<ember_cuda::Pinned> = None;
    let ahead1 = super::readback::Ahead::for_test(super::readback::Site::FeedbackFrame, 0x1000, 64);
    let ahead2 = super::readback::Ahead::for_test(super::readback::Site::FeedbackFrame, 0x1000, 64);

    // Mapped-host buffers take direct host readback for both Ahead(None) and
    // SideAhead { side: Some(readback_stream), ahead: None } (C=1 pipelined).
    assert!(feedback_uses_mapped_host(&FeedbackSource::Ahead(None), true));
    assert!(feedback_uses_mapped_host(
        &FeedbackSource::SideAhead {
            side: None,
            ahead: None,
        },
        true
    ));
    assert!(feedback_uses_mapped_host(
        &FeedbackSource::SideAhead {
            side: Some(0xdead_beef),
            ahead: None,
        },
        true
    ));

    // When an ahead copy is present, or the buffer is device memory, or Side(stream)
    // is explicitly requested, direct mapped-host readback is not used.
    assert!(!feedback_uses_mapped_host(
        &FeedbackSource::SideAhead {
            side: Some(0xdead_beef),
            ahead: None,
        },
        false
    ));
    assert!(!feedback_uses_mapped_host(
        &FeedbackSource::Ahead(Some((ahead1, &mut arena))),
        true
    ));
    assert!(!feedback_uses_mapped_host(
        &FeedbackSource::SideAhead {
            side: Some(0xdead_beef),
            ahead: Some((ahead2, &mut arena)),
        },
        true
    ));
    assert!(!feedback_uses_mapped_host(
        &FeedbackSource::Side(Some(0xdead_beef)),
        true
    ));
}

#[test]
fn cached_pending_page_and_completion_table_match_map_lookups_on_gb202() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let man = ember_core::Manifest::parse(&raw).unwrap();
    let dir = man.directory().unwrap();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let index = StagingIndex::new(&plan, &dir);

    for slot in -2i64..=128 {
        let via_cache = index.pending_page.and_then(|(va, bytes)| {
            let off = u64::try_from(slot).ok()?.checked_mul(8)?;
            (off < bytes as u64).then_some(va + off)
        });
        let via_maps = index
            .plan_buffers
            .get("request_pending_token")
            .and_then(|b| pending_row_offset(&b.shape, slot))
            .and_then(|at| Some(index.buffer_va("request_pending_token")? + at));
        assert_eq!(via_cache, via_maps, "slot={slot}");
    }

    if let Some((layout, va)) = index.completion_table {
        assert_eq!(index.record_layout, Some(layout));
        assert_eq!(index.scheduler_va("completion_records").unwrap(), va);
    }
}
