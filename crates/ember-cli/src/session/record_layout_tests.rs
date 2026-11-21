use super::{
    bulk_row_tokens, check_completion_table_capacity, feedback_frame_byte_offset,
    pending_row_offset, record_header, record_header_bytes, record_tokens_from_words,
    RecordLayout, RECORD_DUMP_ROWS,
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
/// The diagnostic samples a bounded number of the schedule table's rows: the
/// bound is the reference package's lane count, so a wide table does not turn one
/// trace into pages.
#[test]
fn the_dump_samples_a_bounded_number_of_rows() {
    assert_eq!(RECORD_DUMP_ROWS, 16);
    assert_eq!(
        RecordLayout::from_shape(&[2, 32, 24])
            .unwrap()
            .lanes()
            .min(RECORD_DUMP_ROWS),
        16
    );
    assert_eq!(
        RecordLayout::from_shape(&[2, 4, 24])
            .unwrap()
            .lanes()
            .min(RECORD_DUMP_ROWS),
        4
    );
}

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
