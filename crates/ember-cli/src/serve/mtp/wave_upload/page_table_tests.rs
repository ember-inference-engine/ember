use super::*;
use std::collections::BTreeMap;

fn apply_bytes(image: &mut BTreeMap<u64, u8>, va: u64, bytes: &[u8]) {
    for (idx, &b) in bytes.iter().enumerate() {
        image.insert(va + idx as u64, b);
    }
}

fn frame_write(
    launch: usize,
    va: u64,
    data: Option<Vec<u8>>,
    len: usize,
) -> ember_core::frame::FrameWrite {
    ember_core::frame::FrameWrite {
        launch,
        buffer: String::new(),
        alloc: None,
        addr: va,
        offset: 0,
        len,
        data,
        synchronous: false,
        stream: None,
    }
}

#[test]
fn fill_page_table_row_bytes_matches_allocating_helper_for_all_lengths() {
    let cases: &[(&[i32], usize)] = &[
        (&[], 8),
        (&[3], 8),
        (&[0, 1, 2, 7, 42], 5),
        (&[10, 20, 30, 40, 50], 3),
        (&[100, -1, 777, 888], 16),
    ];
    for &(pages, entries) in cases {
        let expected = crate::session::page_table_row_bytes(pages, entries);
        let mut actual = vec![0x5Au8; entries * 4];
        crate::session::fill_page_table_row_bytes(pages, entries, &mut actual);
        assert_eq!(actual, expected, "pages={pages:?} entries={entries}");
    }
}

#[test]
fn fused_page_table_pack_and_pageable_match_serial_write_disjoint_and_overlapping() {
    let pages = [11i32, 22, 33, 44, 55];
    let entries = 8usize;
    let pt_va = 0x10_0000u64;
    let pt_bytes = crate::session::page_table_row_bytes(&pages, entries);
    let extra_va = 0x20_0000u64;
    let extra = [0xAAu8, 0xBB, 0xCC, 0xDD];

    // Case 1: disjoint out-of-order writes where a frame write sits right after
    // the page-table row (so pinned pack coalesces them into one contiguous copy).
    let frame_disjoint = Frame {
        writes: vec![
            frame_write(0, pt_va + 0x100, Some(vec![1, 2, 3, 4]), 4),
            frame_write(0, pt_va + (entries * 4) as u64, Some(vec![9, 8, 7, 6]), 4),
            frame_write(1, pt_va, Some(vec![0xEE; 8]), 8), // different launch, ignored
        ],
        host: Vec::new(),
        launch_streams: Vec::new(),
        launches: 2,
        unresolved: Vec::new(),
    };

    // Case 2: frame write overlaps inside the page-table row; serial semantics
    // ran `write_page_table_row` BEFORE frame writes and `extra` LAST, so the
    // overlapping frame write must overwrite the page-table bytes.
    let frame_overlap = Frame {
        writes: vec![
            frame_write(0, pt_va + 8, Some(vec![0x11, 0x22, 0x33, 0x44]), 4),
            frame_write(0, extra_va, Some(vec![0x01, 0x02, 0x03, 0x04]), 4),
        ],
        host: Vec::new(),
        launch_streams: Vec::new(),
        launches: 1,
        unresolved: Vec::new(),
    };

    for (label, frame, expect_coalesced) in [
        ("disjoint", &frame_disjoint, true),
        ("overlap", &frame_overlap, false),
    ] {
        let mut expected = BTreeMap::new();
        apply_bytes(&mut expected, pt_va, &pt_bytes);
        for w in frame.writes.iter().filter(|w| w.launch == 0) {
            if let Some(data) = &w.data {
                apply_bytes(&mut expected, w.addr, data);
            } else {
                apply_bytes(&mut expected, w.addr, &vec![0u8; w.len]);
            }
        }
        apply_bytes(&mut expected, extra_va, &extra);

        // Pinned arena path
        if RoundUploadArena::new(64).is_ok() {
            let mut upload = WaveUpload::default();
            let packed = upload
                .pack_launch_with_page_table(
                    frame,
                    0,
                    Some((pt_va, &pages, entries)),
                    Some((extra_va, &extra)),
                    |w| Ok(w.addr),
                )
                .unwrap();
            assert!(packed, "{label}: expected pinned pack");
            let arena = upload.arena.as_ref().expect("arena allocated");
            let mut actual = BTreeMap::new();
            for &(va, off, len) in &upload.copies {
                apply_bytes(&mut actual, va, arena.get(off, len));
            }
            assert_eq!(actual, expected, "{label}: pinned bytes mismatch");
            if expect_coalesced {
                // pt_va..pt_va+32 coalesced with adjacent pt_va+32..pt_va+36!
                assert_eq!(
                    upload.copies.len(),
                    3,
                    "expected coalesced pt+adjacent, pt+0x100, extra"
                );
                assert_eq!(upload.copies[0].0, pt_va);
                assert_eq!(upload.copies[0].2, entries * 4 + 4);
            }
        }

        // Pageable fallback path
        let mut pageable_actual = BTreeMap::new();
        let mut owner = enqueue_prefill_pageable_with_page_table(
            frame.writes.iter().filter(|w| w.launch == 0),
            Some((pt_va, &pages, entries)),
            Some((extra_va, extra)),
            |w| Ok(w.addr),
            |va, bytes| {
                apply_bytes(&mut pageable_actual, va, bytes);
                Ok(())
            },
        )
        .unwrap();
        owner.mark_drained();
        assert_eq!(
            pageable_actual, expected,
            "{label}: pageable bytes mismatch"
        );
    }
}

#[test]
fn dense_writes_with_page_table_indexed_admission_packs_row_and_invalidates_shadow() {
    let pages = [7i32, 19, 42];
    let entries = 6usize;
    let pt_va = 0x10_0000u64;
    let pt_bytes = crate::session::page_table_row_bytes(&pages, entries);
    let extra_va = 0x30_0000u64;
    let extra = [0xDEu8, 0xAD, 0xBE, 0xEF];
    let w1 = frame_write(0, pt_va + (entries * 4) as u64, Some(vec![1, 2, 3, 4]), 4);
    let w2 = frame_write(0, 0x20_0000, Some(vec![5, 6, 7, 8]), 4);
    let writes = [&w1, &w2];

    let mut expected = BTreeMap::new();
    apply_bytes(&mut expected, pt_va, &pt_bytes);
    apply_bytes(&mut expected, w1.addr, w1.data.as_deref().unwrap());
    apply_bytes(&mut expected, w2.addr, w2.data.as_deref().unwrap());
    apply_bytes(&mut expected, extra_va, &extra);

    if RoundUploadArena::new(64).is_ok() {
        const GB202: &[u8] = include_bytes!("../../../../../../fixtures/gb202-manifest.bin");
        let meta = ember_core::Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
        let dir = meta.directory().expect("directory");
        let plan = ember_core::LoadPlan::build(&dir).expect("load plan");
        let staging = crate::session::StagingIndex::new(&plan, &dir);
        let resident = WaveResident::default();
        let mut shadow = resident.begin_admission_burst();
        // Seed a uniform zero cached entry at `pt_va` so we prove
        // `pack_writes_with_page_table_indexed_admission` invalidates the
        // `page_tables` VA span in `AdmissionBurstShadow`.
        assert!(shadow.filter_frame_write("admission_histogram", pt_va, None, pt_bytes.len()));
        assert!(!shadow.filter_frame_write("admission_histogram", pt_va, None, pt_bytes.len()));

        let mut upload = WaveUpload::default();
        let packed = upload
            .pack_writes_with_page_table_indexed_admission(
                &writes,
                Some((pt_va, &pages, entries)),
                Some((extra_va, &extra)),
                &staging,
                &mut shadow,
            )
            .unwrap();
        assert!(packed);
        // `pt_va` was invalidated in `shadow`, so a subsequent uniform write at `pt_va` is not elided.
        assert!(shadow.filter_frame_write("admission_histogram", pt_va, None, pt_bytes.len()));

        let arena = upload.arena.as_ref().expect("arena allocated");
        let mut actual = BTreeMap::new();
        for &(va, off, len) in &upload.copies {
            apply_bytes(&mut actual, va, arena.get(off, len));
        }
        assert_eq!(actual, expected);
        // `pt_va..pt_va+24` coalesces with adjacent `w1` at `pt_va+24..pt_va+28`.
        assert_eq!(upload.copies.len(), 3);
        assert_eq!(upload.copies[0].0, pt_va);
        assert_eq!(upload.copies[0].2, entries * 4 + 4);
    }
}
