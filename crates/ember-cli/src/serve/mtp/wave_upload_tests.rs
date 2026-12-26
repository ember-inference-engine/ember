use super::*;
use std::collections::BTreeMap;

type DeviceImage = BTreeMap<u64, u8>;

fn apply(image: &mut DeviceImage, va: u64, bytes: &[u8]) {
    for (index, byte) in bytes.iter().enumerate() {
        image.insert(va + index as u64, *byte);
    }
}

fn apply_zero(image: &mut DeviceImage, va: u64, len: usize) {
    for index in 0..len {
        image.insert(va + index as u64, 0);
    }
}

/// The CPU arena is a `Vec`-backed stub; a host without a CUDA context
/// cannot lock, and then the wave is deliberately pageable. Skip there,
/// like the arena's own test in `session`.
fn arena_available() -> bool {
    RoundUploadArena::new(64).is_ok()
}

fn pack(wave: &mut WaveUpload, writes: &[(u64, Option<&[u8]>, usize)]) -> bool {
    let total = writes.iter().fold(0usize, |total, &(_, data, len)| {
        total.saturating_add(data.map_or(len, <[u8]>::len))
    });
    wave.pack(
        total,
        writes
            .iter()
            .map(|&(va, data, len)| Ok::<_, anyhow::Error>((va, data, len))),
    )
    .expect("the CPU arena packs the round")
}

/// Apply the writes the way the pageable path does, then the merged copies
/// the way `enqueue_wave_frame` would, and report whether the arena ran.
fn stage_round(
    wave: &mut WaveUpload,
    writes: &[(u64, Option<&[u8]>, usize)],
    reference: &mut DeviceImage,
    arena_image: &mut DeviceImage,
) -> bool {
    for &(va, data, len) in writes {
        match data {
            Some(bytes) => apply(reference, va, bytes),
            None => apply_zero(reference, va, len),
        }
    }
    let packed = pack(wave, writes);
    if packed {
        let arena = wave.arena.as_ref().expect("the pack allocated an arena");
        for &(va, offset, len) in &wave.copies {
            apply(arena_image, va, arena.get(offset, len));
        }
    }
    packed
}

/// The arena batch must put exactly the pageable bytes on the device:
/// contiguous writes merge, a gap and a later overlap stay separate, and a
/// later zero write cannot inherit the previous round's arena contents.
#[test]
fn the_wave_arena_stages_the_pageable_bytes() {
    if !arena_available() {
        return;
    }
    let mut wave = WaveUpload::default();
    let mut reference = DeviceImage::new();
    let mut arena_image = DeviceImage::new();

    // Round one: two contiguous writes (merge), a gap (no merge), a later
    // overlapping write (lands last), and a zero-length write (no copy).
    let first = b"ABCDEFGH".to_vec();
    let second = b"1234".to_vec();
    let gap = b"gap!".to_vec();
    let overlap = b"WXYZ".to_vec();
    let round_one: Vec<(u64, Option<&[u8]>, usize)> = vec![
        (0x1000, Some(&first), first.len()),
        (0x1008, Some(&second), second.len()),
        (0x2000, Some(&gap), gap.len()),
        (0x1004, Some(&overlap), overlap.len()),
        (0x3000, None, 0),
    ];
    assert!(stage_round(
        &mut wave,
        &round_one,
        &mut reference,
        &mut arena_image
    ));
    assert_eq!(
        wave.copies,
        vec![(0x1000, 0, 12), (0x2000, 12, 4), (0x1004, 16, 4)],
        "contiguous writes merge; the gap and the later overlap stay separate"
    );
    assert!(
        wave.copies.len() < round_one.len(),
        "merging must issue fewer copies than the frame has writes"
    );
    assert_eq!(
        arena_image, reference,
        "the arena batch stages the pageable bytes"
    );

    // Round two: a zero write over round one's non-zero bytes (stale arena
    // catches a missing reset), its contiguous neighbour (merges), and a
    // write larger than the initial capacity (the arena must grow).
    let large: Vec<u8> = (0..(WaveUpload::CAPACITY + (64 << 10)))
        .map(|index| index as u8)
        .collect();
    assert!(large.len() > WaveUpload::CAPACITY);
    let after = b"5555".to_vec();
    let round_two: Vec<(u64, Option<&[u8]>, usize)> = vec![
        (0x1000, None, first.len()),
        (0x1008, Some(&after), after.len()),
        (0x4000, Some(&large), large.len()),
    ];
    assert!(stage_round(
        &mut wave,
        &round_two,
        &mut reference,
        &mut arena_image
    ));
    assert_eq!(
        wave.copies,
        vec![(0x1000, 0, 12), (0x4000, 12, large.len())],
        "the zero write merges with its contiguous neighbour; the large write grows the arena"
    );
    assert_eq!(arena_image.get(&0x1000), Some(&0));
    assert_eq!(arena_image.get(&0x1007), Some(&0));
    assert_eq!(
        arena_image, reference,
        "a zero write over an address the previous round staged proves the arena reset"
    );
}

/// A round whose copies were enqueued but whose sync did not run must not
/// reset the arena under them: the next round takes the pageable path until
/// a successful sync clears the flag.
#[test]
fn an_unsynced_arena_is_not_reused() {
    if !arena_available() {
        return;
    }
    let mut wave = WaveUpload::default();
    let data = b"first round".to_vec();
    let round: Vec<(u64, Option<&[u8]>, usize)> = vec![(0x8000, Some(&data), data.len())];
    assert!(pack(&mut wave, &round), "the first round packs");
    // `enqueue_wave_frame` sets this before its first copy; the CPU test
    // cannot issue the copy, so it applies the same transition.
    wave.unsynced = true;
    assert!(
        !pack(&mut wave, &round),
        "an unproven round must take the pageable path"
    );
    wave.synced();
    assert!(
        pack(&mut wave, &round),
        "a successful sync proves the arena reusable"
    );
}

/// `pack_launch` packs only the requested launch's writes, preserves an
/// optional trailing state-word override in frame order, and leaves other
/// launches untouched.
#[test]
fn pack_launch_filters_by_launch_and_appends_extra_override() {
    if !arena_available() {
        return;
    }
    use ember_core::frame::FrameWrite;
    let write = |launch, buffer: &str, addr, data: Option<&[u8]>, len| FrameWrite {
        launch,
        buffer: buffer.into(),
        offset: 0,
        alloc: None,
        data: data.map(<[u8]>::to_vec),
        len,
        addr,
        synchronous: false,
        stream: None,
    };
    let frame = Frame {
        launches: 3,
        writes: vec![
            write(0, "other", 0x1000, Some(b"AAAA"), 4),
            write(1, "tok", 0x2000, Some(b"BBBB"), 4),
            write(1, "zero", 0x2004, None, 4),
            write(2, "later", 0x3000, Some(b"CCCC"), 4),
        ],
        host: Vec::new(),
        launch_streams: Vec::new(),
        unresolved: Vec::new(),
    };
    let mut wave = WaveUpload::default();
    let override_bytes = 1i32.to_le_bytes();
    assert!(wave
        .pack_launch_with(&frame, 1, Some((0x2004, &override_bytes)), |w| Ok(w.addr))
        .expect("pack launch 1"));
    // Launch 1 writes 0x2000..0x2008 (merged) and then overrides 0x2004..0x2008.
    assert_eq!(wave.copies, vec![(0x2000, 0, 8), (0x2004, 8, 4)]);
    let mut image = DeviceImage::new();
    let arena = wave.arena.as_ref().expect("arena");
    for &(va, offset, len) in &wave.copies {
        apply(&mut image, va, arena.get(offset, len));
    }
    assert!(!image.contains_key(&0x1000), "launch 0 must not be packed");
    assert!(!image.contains_key(&0x3000), "launch 2 must not be packed");
    assert_eq!(image.get(&0x2000), Some(&b'B'));
    assert_eq!(image.get(&0x2004), Some(&override_bytes[0]));
    assert_eq!(image.get(&0x2007), Some(&override_bytes[3]));
}

fn make_frame_write(
    buffer: &str,
    addr: u64,
    data: Option<Vec<u8>>,
    len: usize,
) -> ember_core::frame::FrameWrite {
    ember_core::frame::FrameWrite {
        launch: 0,
        buffer: buffer.into(),
        offset: 0,
        alloc: None,
        data,
        len,
        addr,
        synchronous: false,
        stream: None,
    }
}

fn frame_from(writes: Vec<ember_core::frame::FrameWrite>) -> Frame {
    Frame {
        launches: 1,
        writes,
        host: Vec::new(),
        launch_streams: Vec::new(),
        unresolved: Vec::new(),
    }
}

fn apply_reference(image: &mut DeviceImage, frame: &Frame) {
    for w in frame.writes.iter().filter(|w| w.launch == 0) {
        match w.data.as_deref() {
            Some(bytes) => apply(image, w.addr, bytes),
            None => apply_zero(image, w.addr, w.len),
        }
    }
}

fn apply_wave_copies(image: &mut DeviceImage, wave: &WaveUpload) -> usize {
    if wave.copies.is_empty() {
        return 0;
    }
    let arena = wave.arena.as_ref().expect("packed wave has arena");
    let mut total = 0usize;
    for &(va, offset, len) in &wave.copies {
        apply(image, va, arena.get(offset, len));
        total += len;
    }
    total
}

#[test]
fn wave_resident_elides_steady_c16_and_subrange_diffs_page_tables() {
    if !arena_available() {
        return;
    }
    const LANES: usize = 16;
    const MASK_BYTES: usize = 4040 * 4;
    const PAGE_ROW_STRIDE: u64 = 1024 * 4;
    let build_c16 = |seq: i64, frame_idx: i32, lane5_extra_page: Option<i32>| {
        let mut writes = Vec::new();
        for slot in 0..LANES {
            writes.push(make_frame_write(
                "sampling_grammar_mask",
                0x10_0000 + (slot as u64) * (MASK_BYTES as u64),
                Some(vec![0xFFu8; MASK_BYTES]),
                MASK_BYTES,
            ));
            let mut pages = Vec::with_capacity(129 * 4);
            for p in 0..128i32 {
                pages.extend_from_slice(&(slot as i32 * 256 + p).to_le_bytes());
            }
            if slot == 5 {
                if let Some(extra) = lane5_extra_page {
                    pages.extend_from_slice(&extra.to_le_bytes());
                }
            }
            let len = pages.len();
            writes.push(make_frame_write(
                "page_tables",
                0x200_0000 + (slot as u64) * PAGE_ROW_STRIDE,
                Some(pages),
                len,
            ));
        }
        writes.push(make_frame_write(
            "submission_sequence",
            0x900_0000,
            Some(seq.to_le_bytes().to_vec()),
            8,
        ));
        writes.push(make_frame_write(
            "frame_index",
            0x900_0100,
            Some(frame_idx.to_le_bytes().to_vec()),
            4,
        ));
        frame_from(writes)
    };

    let mut resident = WaveResident::new(true);
    let mut wave = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();

    // Round 1: full cold upload.
    let f1 = build_c16(1, 0, None);
    apply_reference(&mut ref_vram, &f1);
    assert!(wave
        .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
        .unwrap());
    let r1_bytes = apply_wave_copies(&mut got_vram, &wave);
    assert!(r1_bytes > 260_000);
    assert_eq!(got_vram, ref_vram);
    let pending = std::mem::take(&mut wave.pending_resident);
    resident.set_in_flight(pending);
    resident.commit_synced();

    // Round 2: steady decode — only submission_sequence (8 B) + frame_index (4 B).
    let f2 = build_c16(2, 1, None);
    apply_reference(&mut ref_vram, &f2);
    assert!(wave
        .pack_frame_resident_with(&f2, &resident, false, |w| Ok(w.addr))
        .unwrap());
    let r2_bytes = apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(wave.copies.len(), 2);
    assert_eq!(r2_bytes, 12);
    assert_eq!(got_vram, ref_vram);
    let pending = std::mem::take(&mut wave.pending_resident);
    resident.set_in_flight(pending);
    resident.commit_synced();

    // Round 3: lane 5 appends 1 KV page — uploads ONLY the 4-byte new page
    // ID at va + 512 plus the 12-byte sequence/frame pair (16 B total).
    let f3 = build_c16(3, 2, Some(7777));
    apply_reference(&mut ref_vram, &f3);
    assert!(wave
        .pack_frame_resident_with(&f3, &resident, false, |w| Ok(w.addr))
        .unwrap());
    let r3_bytes = apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(wave.copies.len(), 3);
    assert_eq!(r3_bytes, 16);
    assert_eq!(wave.copies[0].0, 0x200_0000 + 5 * PAGE_ROW_STRIDE + 128 * 4);
    assert_eq!(wave.copies[0].2, 4);
    assert_eq!(got_vram, ref_vram);
}

/// The `[ batch ] spec round` staging counts: a cold pack uploads every
/// write (adjacent destinations merged into one copy), and the same
/// control bytes against the resident shadow are skipped, not re-staged.
#[test]
fn wave_upload_counts_merges_and_resident_skips() {
    if !arena_available() {
        return;
    }
    let build = |seq: i64| {
        frame_from(vec![
            make_frame_write("sampling_grammar_mask", 0x1000, Some(vec![0xFF; 16]), 16),
            // Contiguous with the mask: one merged copy.
            make_frame_write("page_tables", 0x1010, Some((1u8..=8).collect()), 8),
            make_frame_write("copy_token_count", 0x3000, None, 4),
            make_frame_write(
                "submission_sequence",
                0x4000,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ),
        ])
    };
    let mut resident = WaveResident::new(true);
    let mut wave = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();

    let first = build(1);
    apply_reference(&mut ref_vram, &first);
    assert!(wave
        .pack_frame_resident_with(&first, &resident, false, |w| Ok(w.addr))
        .unwrap());
    let first_bytes = apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(got_vram, ref_vram);
    assert_eq!(
        wave.counts(),
        UploadCounts {
            uploads: 3,
            skipped: 0,
            staged_bytes: 16 + 8 + 4 + 8,
        },
        "a cold pack uploads every write; the adjacent mask and page row merge"
    );
    assert_eq!(wave.counts().staged_bytes, first_bytes);
    assert!(wave.counts().uploads < first.writes.len());
    let pending = std::mem::take(&mut wave.pending_resident);
    resident.set_in_flight(pending);
    resident.commit_synced();

    let second = build(2);
    apply_reference(&mut ref_vram, &second);
    assert!(wave
        .pack_frame_resident_with(&second, &resident, false, |w| Ok(w.addr))
        .unwrap());
    let second_bytes = apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(got_vram, ref_vram);
    assert_eq!(
        wave.counts(),
        UploadCounts {
            uploads: 1,
            skipped: 3,
            staged_bytes: 8,
        },
        "resident mask, page row and zero fill are skipped; only the sequence uploads"
    );
    assert_eq!(wave.counts().staged_bytes, second_bytes);
    assert!(second_bytes < first_bytes);
}

#[test]
fn wave_resident_window_prepack_handles_aba_flip_and_epoch_invalidation() {
    if !arena_available() {
        return;
    }
    let make_limits = |seq: i64, limits: [i32; 2]| {
        let mut bytes = Vec::with_capacity(8);
        for v in limits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        frame_from(vec![
            make_frame_write("speculative_prefix_limits", 0x5000, Some(bytes), 8),
            make_frame_write(
                "submission_sequence",
                0x6000,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ),
        ])
    };

    let mut resident = WaveResident::new(true);
    let mut active = WaveUpload::default();
    let mut window = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();

    // Round k-1 commits [8, 8].
    let f1 = make_limits(1, [8, 8]);
    apply_reference(&mut ref_vram, &f1);
    assert!(active
        .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
        .unwrap());
    apply_wave_copies(&mut got_vram, &active);
    let ops = std::mem::take(&mut active.pending_resident);
    resident.set_in_flight(ops);
    resident.commit_synced();
    assert_eq!(got_vram, ref_vram);

    // Round k enqueues [4, 8] (in flight, NOT yet synced).
    let f2 = make_limits(2, [4, 8]);
    apply_reference(&mut ref_vram, &f2);
    assert!(active
        .pack_frame_resident_with(&f2, &resident, false, |w| Ok(w.addr))
        .unwrap());
    apply_wave_copies(&mut got_vram, &active);
    let ops = std::mem::take(&mut active.pending_resident);
    resident.set_in_flight(ops);

    // During round k's device window, pre-pack round k+1 with [8, 8]
    // (`include_in_flight = true`). Without the in-flight overlay this
    // A->B->A flip would wrongly elide [8, 8] against committed [8, 8].
    let epoch_at_pack = resident.epoch();
    let f3 = make_limits(3, [8, 8]);
    assert!(window
        .pack_frame_resident_with(&f3, &resident, true, |w| Ok(w.addr))
        .unwrap());
    assert!(
        window.copies.iter().any(|&(va, _, _)| va == 0x5000),
        "A->B->A flip must upload the changed limit byte"
    );

    // Round k finishes sync; round k+1 adopts `window` and executes.
    resident.commit_synced();
    assert_eq!(resident.epoch(), epoch_at_pack);
    apply_reference(&mut ref_vram, &f3);
    apply_wave_copies(&mut got_vram, &window);
    let ops = std::mem::take(&mut window.pending_resident);
    resident.set_in_flight(ops);
    resident.commit_synced();
    assert_eq!(got_vram, ref_vram);

    // Intervening invalidation bumps the epoch and clears resident memory.
    resident.invalidate();
    assert_ne!(resident.epoch(), epoch_at_pack);
    assert!(active
        .pack_frame_resident_with(&f3, &resident, false, |w| Ok(w.addr))
        .unwrap());
    assert!(
        active
            .copies
            .iter()
            .any(|&(va, _, len)| va == 0x5000 && len == 8),
        "after invalidation, full write must be re-uploaded"
    );
}

#[test]
fn wave_resident_200_round_randomized_shadow_vram_fuzz() {
    if !arena_available() {
        return;
    }
    let mut seed = 0x5EED_CAFE_BABEu64;
    let mut next = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 16
    };

    let mut resident = WaveResident::new(true);
    let mut active = WaveUpload::default();
    let mut window = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();

    let mut slot_pages: [Vec<i32>; 4] =
        [vec![1, 2, 3], vec![10, 11], vec![20, 21, 22, 23], vec![30]];
    let mut build_round = |seq: i64, rng: &mut dyn FnMut() -> u64| -> Frame {
        let mut writes = Vec::new();
        for (slot, pages) in slot_pages.iter_mut().enumerate() {
            match rng() % 5 {
                0 if pages.len() < 16 => pages.push((seq as i32) * 10 + slot as i32),
                1 => {
                    let new_len = ((rng() % 5) + 1) as usize;
                    pages.clear();
                    for p in 0..new_len {
                        pages.push((rng() % 500) as i32 + p as i32);
                    }
                }
                _ => {}
            }
            let mut page_bytes = Vec::with_capacity(pages.len() * 4);
            for &p in pages.iter() {
                page_bytes.extend_from_slice(&p.to_le_bytes());
            }
            let plen = page_bytes.len();
            writes.push(make_frame_write(
                "page_tables",
                0x10_0000 + (slot as u64) * 256,
                Some(page_bytes),
                plen,
            ));
            let mask_va = 0x20_0000 + (slot as u64) * 64;
            if rng().is_multiple_of(6) {
                let mut m = vec![0xFFu8; 64];
                m[(rng() % 64) as usize] = (rng() & 0xFF) as u8;
                writes.push(make_frame_write(
                    "sampling_grammar_mask",
                    mask_va,
                    Some(m),
                    64,
                ));
            } else {
                writes.push(make_frame_write(
                    "sampling_grammar_mask",
                    mask_va,
                    Some(vec![0xFFu8; 64]),
                    64,
                ));
            }
        }
        // Zero-fill write with varying length.
        let zlen = (((rng() % 4) + 1) * 8) as usize;
        writes.push(make_frame_write("copy_token_count", 0x30_0000, None, zlen));
        // Occasional same-round overlapping write.
        if rng().is_multiple_of(7) {
            let patch = ((rng() & 0xFFFF) as u16).to_le_bytes().to_vec();
            writes.push(make_frame_write("page_tables", 0x10_0002, Some(patch), 2));
        }
        // Occasional non-whitelisted overlapping write.
        if rng().is_multiple_of(11) {
            let patch = ((rng() & 0xFFFF) as u16).to_le_bytes().to_vec();
            writes.push(make_frame_write(
                "custom_non_resident",
                0x20_0004,
                Some(patch),
                2,
            ));
        }
        writes.push(make_frame_write(
            "submission_sequence",
            0x90_0000,
            Some(seq.to_le_bytes().to_vec()),
            8,
        ));
        writes.push(make_frame_write(
            "frame_index",
            0x90_0010,
            Some(((seq % 8) as i32).to_le_bytes().to_vec()),
            4,
        ));
        frame_from(writes)
    };

    let mut prepacked: Option<(Frame, u64)> = None;
    for round in 1..=500i64 {
        let use_prepack = prepacked.take();
        let frame = match use_prepack {
            Some((f, ep)) if ep == resident.epoch() => {
                std::mem::swap(&mut active, &mut window);
                f
            }
            _ => {
                let f = build_round(round, &mut next);
                assert!(active
                    .pack_frame_resident_with(&f, &resident, false, |w| Ok(w.addr))
                    .unwrap());
                f
            }
        };
        apply_reference(&mut ref_vram, &frame);
        apply_wave_copies(&mut got_vram, &active);
        assert_eq!(got_vram, ref_vram, "VRAM mismatch at round {round}");

        let ops = std::mem::take(&mut active.pending_resident);
        resident.set_in_flight(ops);

        // Half the rounds pre-pack round+1 during round's device window.
        if next().is_multiple_of(2) {
            let next_frame = build_round(round + 1, &mut next);
            let ep = resident.epoch();
            assert!(window
                .pack_frame_resident_with(&next_frame, &resident, true, |w| Ok(w.addr))
                .unwrap());
            prepacked = Some((next_frame, ep));
        }

        // Simulate occasional sync failure / intervening non-wave write.
        if next().is_multiple_of(13) {
            resident.invalidate();
        } else {
            resident.commit_synced();
            if next().is_multiple_of(17) {
                resident.invalidate();
            }
        }
    }
}

/// On ABI-6 packed speculative graphs, `PreparedCausalPrefixAllocation`
/// writes the admitted lengths directly into device `query_lengths`. A
/// width-one -> packed -> width-one transition without an intervening
/// prefill must therefore never elide `query_lengths`.
#[test]
fn wave_resident_never_elides_query_lengths_across_packed_device_mutation() {
    assert!(
        !is_resident_eligible("query_lengths"),
        "query_lengths is device-written on packed speculative graphs"
    );
    if !arena_available() {
        return;
    }
    const QUERY_LEN_VA: u64 = 0x7000;
    const PREFIX_LIMIT_VA: u64 = 0x7100;
    const SEQ_VA: u64 = 0x7200;

    let width_one = |seq: i64, qlen: i32| {
        frame_from(vec![
            make_frame_write(
                "query_lengths",
                QUERY_LEN_VA,
                Some(qlen.to_le_bytes().to_vec()),
                4,
            ),
            make_frame_write(
                "submission_sequence",
                SEQ_VA,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ),
        ])
    };
    let packed = |seq: i64, limit: i32| {
        frame_from(vec![
            make_frame_write(
                "speculative_prefix_limits",
                PREFIX_LIMIT_VA,
                Some(limit.to_le_bytes().to_vec()),
                4,
            ),
            make_frame_write(
                "submission_sequence",
                SEQ_VA,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ),
        ])
    };

    let mut resident = WaveResident::new(true);
    let mut wave = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();

    // Round 1: width-one stages query_lengths = [1].
    let r1 = width_one(1, 1);
    apply_reference(&mut ref_vram, &r1);
    assert!(wave
        .pack_frame_resident_with(&r1, &resident, false, |w| Ok(w.addr))
        .unwrap());
    apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(got_vram, ref_vram);
    let ops = std::mem::take(&mut wave.pending_resident);
    resident.set_in_flight(ops);
    resident.commit_synced();

    // Round 2: packed stages speculative_prefix_limits = [4] and the GPU
    // kernel overwrites device query_lengths in place with admitted = [4].
    let r2 = packed(2, 4);
    apply_reference(&mut ref_vram, &r2);
    assert!(wave
        .pack_frame_resident_with(&r2, &resident, false, |w| Ok(w.addr))
        .unwrap());
    apply_wave_copies(&mut got_vram, &wave);
    // Simulate GPU PreparedCausalPrefixAllocation writing query_lengths = 4.
    let device_admitted = 4i32.to_le_bytes();
    apply(&mut ref_vram, QUERY_LEN_VA, &device_admitted);
    apply(&mut got_vram, QUERY_LEN_VA, &device_admitted);
    assert_eq!(got_vram, ref_vram);
    let ops = std::mem::take(&mut wave.pending_resident);
    resident.set_in_flight(ops);
    resident.commit_synced();

    // Round 3: width-one again with query_lengths = [1]. Must upload
    // query_lengths verbatim so VRAM does not keep the packed graph's 4.
    let r3 = width_one(3, 1);
    apply_reference(&mut ref_vram, &r3);
    assert!(wave
        .pack_frame_resident_with(&r3, &resident, false, |w| Ok(w.addr))
        .unwrap());
    assert!(
        wave.copies
            .iter()
            .any(|&(va, _, len)| va == QUERY_LEN_VA && len == 4),
        "query_lengths must be uploaded verbatim on width-1 after packed"
    );
    apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(got_vram, ref_vram);
    let final_qlen = [
        got_vram[&QUERY_LEN_VA],
        got_vram[&(QUERY_LEN_VA + 1)],
        got_vram[&(QUERY_LEN_VA + 2)],
        got_vram[&(QUERY_LEN_VA + 3)],
    ];
    assert_eq!(i32::from_le_bytes(final_qlen), 1);
}

/// When the arena is unsynced or its lazy lock already failed,
/// `pack_frame_resident_with` must bail before resolving any VA or
/// scanning frame writes.
#[test]
fn pack_frame_resident_bails_before_resolve_when_unsynced_or_lock_failed() {
    let resident = WaveResident::new(true);
    let frame = frame_from(vec![
        make_frame_write("sampling_grammar_mask", 0x1000, Some(vec![0xFF; 64]), 64),
        make_frame_write(
            "submission_sequence",
            0x2000,
            Some(1i64.to_le_bytes().to_vec()),
            8,
        ),
    ]);

    let mut unsynced = WaveUpload::default();
    unsynced.unsynced = true;
    let mut calls = 0usize;
    let packed = unsynced
        .pack_frame_resident_with(&frame, &resident, false, |w| {
            calls += 1;
            Ok(w.addr)
        })
        .unwrap();
    assert!(!packed);
    assert_eq!(calls, 0, "unsynced arena must bail before resolving VAs");

    let mut lock_failed = WaveUpload::default();
    lock_failed.lock_failed = true;
    let packed = lock_failed
        .pack_frame_resident_with(&frame, &resident, false, |w| {
            calls += 1;
            Ok(w.addr)
        })
        .unwrap();
    assert!(!packed);
    assert_eq!(calls, 0, "failed lock must bail before resolving VAs");
}

#[test]
fn btree_resident_overlap_and_clear_match_committed_and_in_flight_invariants() {
    let mut resident = WaveResident::new(true);
    // Commit two disjoint spans: [0x1000, 0x1040) and [0x1080, 0x10c0).
    resident.set_in_flight(vec![
        PendingResidentOp::Set(0x1000, ResidentValue::AllOnes(64)),
        PendingResidentOp::Set(0x1080, ResidentValue::AllZeros(64)),
    ]);
    resident.commit_synced();
    assert!(!resident.has_other_va_overlap(0x1040, 64, false));
    assert!(resident.has_other_va_overlap(0x1030, 32, false));
    assert!(resident.has_other_va_overlap(0x1000, 140, false));

    // Shrink [0x1000, 0x1040) to 16 bytes in-flight, then ClearOverlap at 0x1020..0x1090:
    // must tombstone both 0x1000 (hits committed tail) and 0x1080 in-flight, while
    // commit_synced applies ops sequentially (keeping shrunk 0x1000 and removing 0x1080).
    resident.set_in_flight(vec![
        PendingResidentOp::Set(0x1000, ResidentValue::AllOnes(16)),
        PendingResidentOp::ClearOverlap(0x1020, 0x70),
    ]);
    assert!(resident.effective(0x1000, true).is_none());
    assert!(resident.effective(0x1080, true).is_none());
    assert!(!resident.has_other_va_overlap(0x1000, 128, true));

    resident.commit_synced();
    assert_eq!(
        resident.effective(0x1000, false),
        Some(&ResidentValue::AllOnes(16))
    );
    assert!(resident.effective(0x1080, false).is_none());
    assert!(!resident.has_other_va_overlap(0x1010, 128, false));
    assert!(resident.has_other_va_overlap(0x1008, 16, false));
}

#[test]
fn in_flight_page_append_allows_shorter_equal_or_changed_page_prefix() {
    let base = [1, 0, 0, 0, 2, 0, 0, 0];
    let tail = [3, 0, 0, 0];
    assert_eq!(diff_subrange_appended(&base, &tail, &base[..4]), None);
    assert_eq!(
        diff_subrange_appended(&base, &tail, &[7, 0, 0, 0]),
        Some((0, 1))
    );
}

#[test]
fn wide_diff_subrange_matches_byte_oracle_across_alignments() {
    fn oracle_diff(prev: &ResidentValue, new: &[u8]) -> Option<(usize, usize)> {
        if new.is_empty() {
            return None;
        }
        let prev_bytes: Vec<u8> = match prev {
            ResidentValue::AllOnes(n) => vec![0xFF; *n],
            ResidentValue::AllZeros(n) => vec![0x00; *n],
            ResidentValue::LiveStateRow {
                state_slot,
                live_cols,
                len,
            } => {
                let mut out = vec![0u8; *len as usize];
                fill_live_state_row_bytes(&mut out, *state_slot, *live_cols as usize);
                out
            }
            ResidentValue::PaddedOnes { prefix, total_len } => {
                let mut out = vec![0xFFu8; *total_len];
                let n = prefix.len().min(*total_len);
                out[..n].copy_from_slice(&prefix[..n]);
                out
            }
            ResidentValue::Bytes(v) => v.clone(),
        };
        let common = prev_bytes.len().min(new.len());
        let first = prev_bytes[..common]
            .iter()
            .zip(&new[..common])
            .position(|(a, b)| a != b);
        match first {
            None => (new.len() > prev_bytes.len()).then_some((prev_bytes.len(), new.len())),
            Some(lo) => {
                let hi = if new.len() > prev_bytes.len() {
                    new.len()
                } else {
                    prev_bytes[..common]
                        .iter()
                        .zip(&new[..common])
                        .rposition(|(a, b)| a != b)
                        .unwrap()
                        + 1
                };
                Some((lo, hi))
            }
        }
    }

    // Sweep every length 0..=97 (covering 0..32, 32..64, 64..97 + 8-byte tails)
    // with diffs at every single byte position for AllOnes, AllZeros, and Bytes.
    for len in 0..=97usize {
        let ones = vec![0xFFu8; len];
        let zeros = vec![0x00u8; len];
        let pattern: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let rv_ones = ResidentValue::from_slice(&ones);
        let rv_zeros = ResidentValue::from_slice(&zeros);
        let rv_bytes = ResidentValue::from_slice(&pattern);

        assert_eq!(rv_ones.diff_subrange(&ones), oracle_diff(&rv_ones, &ones));
        assert_eq!(
            rv_zeros.diff_subrange(&zeros),
            oracle_diff(&rv_zeros, &zeros)
        );
        assert_eq!(
            rv_bytes.diff_subrange(&pattern),
            oracle_diff(&rv_bytes, &pattern)
        );

        for pos in [
            0,
            1,
            7,
            8,
            15,
            31,
            32,
            33,
            63,
            64,
            65,
            len.saturating_sub(1),
        ] {
            if pos >= len {
                continue;
            }
            let mut m_ones = ones.clone();
            m_ones[pos] ^= 0x01;
            assert_eq!(
                rv_ones.diff_subrange(&m_ones),
                oracle_diff(&rv_ones, &m_ones),
                "AllOnes len={len} pos={pos}"
            );

            let mut m_zeros = zeros.clone();
            m_zeros[pos] ^= 0x80;
            assert_eq!(
                rv_zeros.diff_subrange(&m_zeros),
                oracle_diff(&rv_zeros, &m_zeros),
                "AllZeros len={len} pos={pos}"
            );

            let mut m_pat = pattern.clone();
            m_pat[pos] ^= 0x42;
            assert_eq!(
                rv_bytes.diff_subrange(&m_pat),
                oracle_diff(&rv_bytes, &m_pat),
                "Bytes len={len} pos={pos}"
            );
        }

        // Length-growth and shrink cases.
        let mut longer = pattern.clone();
        longer.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
        assert_eq!(
            rv_bytes.diff_subrange(&longer),
            oracle_diff(&rv_bytes, &longer)
        );
        if len > 3 {
            let mut shorter = ones[..len - 3].to_vec();
            shorter[0] = 0x10;
            assert_eq!(
                rv_ones.diff_subrange(&shorter),
                oracle_diff(&rv_ones, &shorter)
            );
        }
    }
}

#[test]
fn wave_resident_in_place_patch_matches_full_copy_and_uniform_transitions() {
    use ember_core::frame::{Frame, FrameWrite};

    // Exhaustive parity of `diff_subrange_patched` against a materialized patched Vec.
    let base: Vec<u8> = (0..128u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(3))
        .collect();
    for &(patch_off, patch_len) in &[(0, 4), (17, 9), (64, 32), (120, 8)] {
        let patch: Vec<u8> = (0..patch_len as u8)
            .map(|i| i.wrapping_mul(13).wrapping_add(0x5A))
            .collect();
        let mut materialized = base.clone();
        materialized[patch_off..patch_off + patch_len].copy_from_slice(&patch);
        let oracle = ResidentValue::Bytes(materialized.clone());

        // Identical, single-byte flip before/inside/after patch, grow, shrink.
        assert_eq!(
            diff_subrange_patched(&base, patch_off, &patch, &materialized),
            oracle.diff_subrange(&materialized)
        );
        for pos in [0, 3, patch_off, patch_off + patch_len / 2, 100, 127] {
            let mut mutated = materialized.clone();
            mutated[pos] ^= 0xFF;
            assert_eq!(
                diff_subrange_patched(&base, patch_off, &patch, &mutated),
                oracle.diff_subrange(&mutated),
                "patch_off={patch_off} patch_len={patch_len} pos={pos}"
            );
        }
        let mut longer = materialized.clone();
        longer.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(
            diff_subrange_patched(&base, patch_off, &patch, &longer),
            oracle.diff_subrange(&longer)
        );
        let shorter = materialized[..96].to_vec();
        assert_eq!(
            diff_subrange_patched(&base, patch_off, &patch, &shorter),
            oracle.diff_subrange(&shorter)
        );
    }

    // Verify localized Patch + in-flight window pre-pack + uniform upgrade to AllOnes/AllZeros.
    let make_frame = |buf: &str, va: u64, data: Vec<u8>| Frame {
        writes: vec![FrameWrite {
            launch: 0,
            buffer: buf.to_string(),
            offset: va,
            alloc: None,
            len: data.len(),
            data: Some(data),
            addr: va,
            synchronous: false,
            stream: None,
        }],
        host: Vec::new(),
        launch_streams: vec![None],
        launches: 1,
        unresolved: Vec::new(),
    };
    let mut upload = WaveUpload::default();
    let mut resident = WaveResident::new(true);

    // Round 1: seed non-uniform 256-byte grammar mask.
    let mut mask = vec![0xFFu8; 256];
    mask[100] = 0x55;
    assert!(upload
        .pack_frame_resident_with(
            &make_frame("sampling_grammar_mask", 0x10000, mask.clone()),
            &resident,
            false,
            |w| Ok(w.addr),
        )
        .unwrap());
    resident.set_in_flight_drain(&mut upload.pending_resident);
    resident.commit_synced();
    upload.synced();

    // Round 2: localized non-uniform 4-byte edit takes `Patch` path.
    mask[40..44].copy_from_slice(&[1, 2, 3, 4]);
    assert!(upload
        .pack_frame_resident_with(
            &make_frame("sampling_grammar_mask", 0x10000, mask.clone()),
            &resident,
            false,
            |w| Ok(w.addr),
        )
        .unwrap());
    assert!(matches!(
        upload.pending_resident.as_slice(),
        [PendingResidentOp::Patch {
            va: 0x10000,
            offset: 40,
            ..
        }]
    ));
    resident.set_in_flight_drain(&mut upload.pending_resident);
    // While round 2's Patch is in flight, pre-packing an identical frame must elide 100%.
    let mut window_upload = WaveUpload::default();
    assert!(window_upload
        .pack_frame_resident_with(
            &make_frame("sampling_grammar_mask", 0x10000, mask.clone()),
            &resident,
            true,
            |w| Ok(w.addr),
        )
        .unwrap());
    assert!(window_upload.copies.is_empty());
    resident.commit_synced();
    upload.synced();

    // Round 3: restoring mask back to all-0xFF must compact to `ResidentValue::AllOnes(256)`.
    let all_ones = vec![0xFFu8; 256];
    assert!(upload
        .pack_frame_resident_with(
            &make_frame("sampling_grammar_mask", 0x10000, all_ones),
            &resident,
            false,
            |w| Ok(w.addr),
        )
        .unwrap());
    resident.set_in_flight_drain(&mut upload.pending_resident);
    resident.commit_synced();
    upload.synced();
    assert_eq!(
        resident.effective(0x10000, false),
        Some(&ResidentValue::AllOnes(256))
    );
}

#[test]
fn pack_writes_and_launch_coalesce_disjoint_va_and_preserve_overlap_order() {
    use ember_core::frame::FrameWrite;

    // 1. Out-of-VA-order disjoint writes across 3 contiguous device regions
    //    plus a trailing override contiguous with region A must collapse to
    //    3 coalesced copies while reproducing the exact byte image of
    //    uncoalesced frame-order staging.
    let mut writes = Vec::with_capacity(32);
    for i in 0..32usize {
        let slot = (i * 11 + 5) % 32;
        let (va, len, is_zero) = if slot < 16 {
            (0x1000_0000u64 + (slot as u64) * 64, 64usize, slot % 5 == 0)
        } else if slot < 24 {
            let j = slot - 16;
            (0x2000_0000u64 + (j as u64) * 128, 128usize, j == 3)
        } else {
            let j = slot - 24;
            (0x3000_0000u64 + (j as u64) * 256, 256usize, j == 6)
        };
        let data = if is_zero {
            None
        } else {
            Some(
                (0..len)
                    .map(|b| ((slot * 17 + b) & 0xFF) as u8)
                    .collect::<Vec<_>>(),
            )
        };
        writes.push(FrameWrite {
            launch: 2,
            buffer: format!("buf_{slot}"),
            offset: 0,
            alloc: None,
            len,
            data,
            addr: va,
            synchronous: false,
            stream: None,
        });
    }
    // Include a zero-length write and an unrelated launch-0 write to verify
    // both are handled cleanly.
    writes.push(FrameWrite {
        launch: 2,
        buffer: "empty".to_string(),
        offset: 0,
        alloc: None,
        len: 0,
        data: Some(Vec::new()),
        addr: 0x5000_0000,
        synchronous: false,
        stream: None,
    });
    writes.push(FrameWrite {
        launch: 0,
        buffer: "other_launch".to_string(),
        offset: 0,
        alloc: None,
        len: 16,
        data: Some(vec![0xAA; 16]),
        addr: 0x6000_0000,
        synchronous: false,
        stream: None,
    });

    let extra: Option<(u64, &[u8])> = Some((0x1000_0000 + 16 * 64, &[1, 0, 0, 0]));
    let frame = Frame {
        writes,
        host: Vec::new(),
        launch_streams: vec![None; 3],
        launches: 3,
        unresolved: Vec::new(),
    };
    let launch_writes: Vec<&FrameWrite> = frame.writes.iter().filter(|w| w.launch == 2).collect();

    let mut expected = DeviceImage::new();
    for w in &launch_writes {
        match w.data.as_deref() {
            Some(bytes) => apply(&mut expected, w.addr, bytes),
            None => apply_zero(&mut expected, w.addr, w.len),
        }
    }
    if let Some((va, bytes)) = extra {
        apply(&mut expected, va, bytes);
    }

    let mut upload = WaveUpload::default();
    assert!(upload
        .pack_writes_with(&launch_writes, extra, |w| Ok(w.addr))
        .unwrap());
    assert_eq!(
        upload.copies.len(),
        3,
        "32 out-of-order writes + contiguous override across 3 regions must coalesce to 3 copies"
    );
    let mut got_writes = DeviceImage::new();
    {
        let arena = upload.arena.as_ref().unwrap();
        for &(va, off, len) in &upload.copies {
            apply(&mut got_writes, va, arena.get(off, len));
        }
    }
    assert_eq!(got_writes, expected);
    upload.synced();

    assert!(upload
        .pack_launch_with(&frame, 2, extra, |w| Ok(w.addr))
        .unwrap());
    assert_eq!(upload.copies.len(), 3);
    let mut got_launch = DeviceImage::new();
    {
        let arena = upload.arena.as_ref().unwrap();
        for &(va, off, len) in &upload.copies {
            apply(&mut got_launch, va, arena.get(off, len));
        }
    }
    assert_eq!(got_launch, expected);
    upload.synced();

    // 2. Overlapping out-of-VA-order writes (and a trailing override that
    //    overlaps an earlier write) must keep exact last-write-wins order.
    let overlap = [
        make_frame_write("b", 0x4000_0020, Some(vec![0x11; 32]), 32),
        make_frame_write("a", 0x4000_0000, Some(vec![0x22; 48]), 48),
        make_frame_write("c", 0x4000_0010, None, 24),
    ];
    let overlap_extra: Option<(u64, &[u8])> = Some((0x4000_0018, &[0xDE, 0xAD, 0xBE, 0xEF]));
    let overlap_refs: Vec<&FrameWrite> = overlap.iter().collect();
    let mut expected_ov = DeviceImage::new();
    for w in &overlap_refs {
        match w.data.as_deref() {
            Some(bytes) => apply(&mut expected_ov, w.addr, bytes),
            None => apply_zero(&mut expected_ov, w.addr, w.len),
        }
    }
    if let Some((va, bytes)) = overlap_extra {
        apply(&mut expected_ov, va, bytes);
    }
    assert!(upload
        .pack_writes_with(&overlap_refs, overlap_extra, |w| Ok(w.addr))
        .unwrap());
    let mut got_ov = DeviceImage::new();
    {
        let arena = upload.arena.as_ref().unwrap();
        for &(va, off, len) in &upload.copies {
            apply(&mut got_ov, va, arena.get(off, len));
        }
    }
    assert_eq!(got_ov, expected_ov);
    upload.synced();

    // 3. Unsynced / lock-failed guards bail before invoking `resolve`.
    let mut resolve_calls = 0usize;
    upload.unsynced = true;
    assert!(upload.is_unsynced());
    assert!(!upload
        .pack_writes_with(&launch_writes, None, |w| {
            resolve_calls += 1;
            Ok(w.addr)
        })
        .unwrap());
    assert_eq!(resolve_calls, 0);
    // Dropping an unsynced `WaveUpload` leaks its pinned arena safely (#563).
    drop(upload);

    let mut lock_failed = WaveUpload::default();
    lock_failed.lock_failed = true;
    assert!(!lock_failed
        .pack_writes_with(&launch_writes, None, |w| {
            resolve_calls += 1;
            Ok(w.addr)
        })
        .unwrap());
    assert_eq!(resolve_calls, 0);
}

#[test]
fn pageable_upload_owner_owns_nonzero_payloads_across_drop_and_failures() {
    // 1. Nonzero payload (e.g. local `sampling_grammar_mask` Vec) + zero
    //    fill + trailing override are copied into `PageableUploadOwner` so
    //    no submitted slice borrows caller storage, and all bytes stay owned
    //    through either `mark_drained()` or an unproven drop (#563).
    let mut submitted_ptrs: Vec<(usize, usize, u64, Vec<u8>)> = Vec::new();
    let owner = {
        let grammar_mask = vec![0xA5u8; 4096];
        let mask_ptr = grammar_mask.as_ptr() as usize;
        let writes = [
            make_frame_write(
                "sampling_grammar_mask",
                0x2000_0000,
                Some(grammar_mask),
                4096,
            ),
            make_frame_write("zero_pad", 0x2000_1000, None, 128),
        ];
        let refs: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
        let extra = Some((0x3000_0000u64, [1, 0, 0, 0]));
        // `writes` (and `grammar_mask`) drop right here while `owner` lives.
        enqueue_prefill_pageable_with(
            refs,
            extra,
            |w| Ok(w.addr),
            |va, data| {
                // Must NEVER point at the caller's `grammar_mask` Vec!
                assert_ne!(data.as_ptr() as usize, mask_ptr);
                submitted_ptrs.push((data.as_ptr() as usize, data.len(), va, data.to_vec()));
                Ok(())
            },
        )
        .unwrap()
    };
    assert!(owner.is_enqueued());
    // Adjacent 0x2000_0000 (4096 B) + 0x2000_1000 (128 B) coalesced into 1 copy,
    // plus separate 0x3000_0000 override = 2 copies.
    assert_eq!(submitted_ptrs.len(), 2);
    assert_eq!(submitted_ptrs[0].2, 0x2000_0000);
    assert_eq!(submitted_ptrs[0].1, 4096 + 128);
    assert!(submitted_ptrs[0].3[..4096].iter().all(|&b| b == 0xA5));
    assert!(submitted_ptrs[0].3[4096..].iter().all(|&b| b == 0));
    assert_eq!(submitted_ptrs[1].2, 0x3000_0000);
    assert_eq!(submitted_ptrs[1].3, vec![1, 0, 0, 0]);
    // Every submitted pointer lies inside `owner`'s owned buffer.
    let backing = owner.bytes.as_ref().unwrap();
    let base = backing.as_ptr() as usize;
    let end = base + backing.len();
    for &(ptr, len, _, _) in &submitted_ptrs {
        assert!(ptr >= base && ptr + len <= end);
    }

    // Simulate a failing tail drain: `mark_drained()` is NOT called, so
    // dropping `owner` leaves the backing leaked rather than freeing under DMA.
    drop(owner);

    // 2. Clean drain path: `mark_drained()` clears `is_enqueued` and releases
    //    the owned buffer normally.
    let w = [make_frame_write(
        "payload",
        0x4000_0000,
        Some(vec![0x5Au8; 64]),
        64,
    )];
    let mut drained =
        enqueue_prefill_pageable_with(w.iter(), None, |w| Ok(w.addr), |_, _| Ok(())).unwrap();
    assert!(drained.is_enqueued());
    assert!(drained.bytes.is_some());
    drained.mark_drained();
    assert!(!drained.is_enqueued());
    assert!(drained.bytes.is_none());

    // 3. Partial mid-loop copy failure returns the armed owner alongside
    //    the error so a successful recovery drain reclaims it cleanly, while
    //    a failed drain leaves it armed to leak safely via `Drop` (#563).
    let w2 = [
        make_frame_write("first_nonzero", 0x5000_0000, Some(vec![0x33u8; 512]), 512),
        make_frame_write("second_nonzero", 0x6000_0000, Some(vec![0x44u8; 512]), 512),
    ];
    let mut seen = 0usize;
    let (mut failed_owner, err) = enqueue_prefill_pageable_with(
        w2.iter(),
        None,
        |w| Ok(w.addr),
        |_, _| {
            seen += 1;
            if seen == 2 {
                anyhow::bail!("injected second copy failure");
            }
            Ok(())
        },
    )
    .expect_err("second copy failure must return Err");
    assert!(err.to_string().contains("injected second copy failure"));
    assert_eq!(seen, 2);
    assert!(failed_owner.is_enqueued());
    assert!(failed_owner.bytes.is_some());
    // Recovery drain succeeds -> caller reclaims the allocation cleanly.
    failed_owner.mark_drained();
    assert!(!failed_owner.is_enqueued());
    assert!(failed_owner.bytes.is_none());

    // 4. `settle_pageable_prefill_with_drain` (`enqueue_prefill_frame`
    //    pageable fallback for `mtp.rs` and `reply_continue.rs`):
    //    (a) Successful enqueue + successful drain proves consumption before
    //        returning, so a subsequent caller `ensure_built`/launch error
    //        cannot drop any unproven host buffer.
    let mut drained_callbacks = 0usize;
    let ok_staged = enqueue_prefill_pageable_with(w.iter(), None, |w| Ok(w.addr), |_, _| Ok(()));
    settle_pageable_prefill_with_drain(ok_staged, || Ok(()), || drained_callbacks += 1).unwrap();
    assert_eq!(drained_callbacks, 1);

    //    (b) Successful enqueue + failing drain does not invoke `on_drained`
    //        and leaks the armed owner safely on drop.
    let ok_staged = enqueue_prefill_pageable_with(w.iter(), None, |w| Ok(w.addr), |_, _| Ok(()));
    let drain_err = settle_pageable_prefill_with_drain(
        ok_staged,
        || anyhow::bail!("injected pageable drain failure"),
        || drained_callbacks += 1,
    )
    .unwrap_err();
    assert!(drain_err
        .to_string()
        .contains("injected pageable drain failure"));
    assert_eq!(drained_callbacks, 1);

    //    (c) Partial enqueue error + successful recovery drain reclaims the
    //        owner (`on_drained` runs) and preserves the original copy error.
    let mut seen_c = 0usize;
    let partial_ok_drain = enqueue_prefill_pageable_with(
        w2.iter(),
        None,
        |w| Ok(w.addr),
        |_, _| {
            seen_c += 1;
            if seen_c == 2 {
                anyhow::bail!("partial copy err C");
            }
            Ok(())
        },
    );
    let err_c =
        settle_pageable_prefill_with_drain(partial_ok_drain, || Ok(()), || drained_callbacks += 1)
            .unwrap_err();
    assert!(err_c.to_string().contains("partial copy err C"));
    assert_eq!(drained_callbacks, 2);

    //    (d) Partial enqueue error + failing recovery drain skips
    //        `on_drained`, leaks the armed owner, and preserves copy error.
    let mut seen_d = 0usize;
    let partial_fail_drain = enqueue_prefill_pageable_with(
        w2.iter(),
        None,
        |w| Ok(w.addr),
        |_, _| {
            seen_d += 1;
            if seen_d == 2 {
                anyhow::bail!("partial copy err D");
            }
            Ok(())
        },
    );
    let err_d = settle_pageable_prefill_with_drain(
        partial_fail_drain,
        || anyhow::bail!("recovery drain failed"),
        || drained_callbacks += 1,
    )
    .unwrap_err();
    assert!(err_d.to_string().contains("partial copy err D"));
    assert_eq!(drained_callbacks, 2);
}

#[test]
fn gb202_prefill4096_indexed_packer_and_pageable_match_frame_order_reference() {
    use ember_core::{LoadPlan, Metadata};

    const GB202: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("gb202"),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let ids: Vec<u32> = (0..4096).collect();
    let names = ["prefill4096"];
    let (frame, reports) = crate::contract_stage::ladder(
        &pkg,
        &plan,
        &names,
        &ids,
        None,
        8,
        &ember_core::stage::Sampling::default(),
        &[],
        &[Some((0, 4096))],
        crate::contract_stage::Placement::default(),
    )
    .expect("real gb202 prefill4096 ladder stages");
    assert_eq!(reports.len(), 1);

    // Reference device image in exact frame order via `staging_va`.
    let mut expected = DeviceImage::new();
    let block = frame.block(0);
    assert_eq!(block.len(), 17);
    for w in &block {
        let va = staging_va(w, &plan, &dir).expect("frame write resolves");
        match w.data.as_deref() {
            Some(bytes) => apply(&mut expected, va, bytes),
            None => apply_zero(&mut expected, va, w.len),
        }
    }
    assert_eq!(expected.len(), 179_436);

    // Production `StagingIndex` + `LaunchIndex` + `pack_writes_indexed`.
    let staging = crate::session::StagingIndex::new(&plan, &dir);
    let launch_index = frame.launch_index();
    let indexed_writes: Vec<&ember_core::frame::FrameWrite> = launch_index
        .indices(0)
        .iter()
        .map(|&i| &frame.writes[i])
        .collect();
    let mut upload = WaveUpload::default();
    assert!(upload
        .pack_writes_indexed(&indexed_writes, None, &staging)
        .unwrap());
    let mut got_indexed = DeviceImage::new();
    {
        let arena = upload.arena.as_ref().unwrap();
        for &(va, off, len) in &upload.copies {
            apply(&mut got_indexed, va, arena.get(off, len));
        }
    }
    assert_eq!(got_indexed, expected);
    assert!(upload.copies.len() <= block.len());
    upload.synced();

    // Production `StagingIndex` + `pack_launch_indexed`.
    assert!(upload
        .pack_launch_indexed(&frame, 0, None, &staging)
        .unwrap());
    let mut got_launch = DeviceImage::new();
    {
        let arena = upload.arena.as_ref().unwrap();
        for &(va, off, len) in &upload.copies {
            apply(&mut got_launch, va, arena.get(off, len));
        }
    }
    assert_eq!(got_launch, expected);
    upload.synced();

    // Production `StagingIndex` + `enqueue_prefill_pageable_with` owning all bytes.
    let mut got_pageable = DeviceImage::new();
    let mut owner = enqueue_prefill_pageable_with(
        indexed_writes,
        None,
        |w| staging.staging_va(w),
        |va, data| {
            apply(&mut got_pageable, va, data);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(got_pageable, expected);
    owner.mark_drained();
}

#[test]
fn wave_upload_growth_refusal_falls_back_to_pageable_and_keeps_arena() {
    let mut upload = WaveUpload::default();
    // Initial lock succeeds (256 KiB).
    assert!(upload.begin_round(1024).unwrap());
    assert!(upload.has_arena());
    upload.synced();

    // Simulated OOM on an oversized growth request returns `Ok(false)`
    // (pageable fallback) rather than erroring, and retains the existing
    // arena for subsequent smaller rounds.
    assert!(!upload
        .begin_round_with(1 << 24, |_, _| anyhow::bail!("cuMemHostAlloc OOM"))
        .unwrap());
    assert!(upload.has_arena());
    assert!(!upload.lock_failed);
    assert!(upload.begin_round(4096).unwrap());
}

#[test]
fn coalesce_pack_order_checks_last_interval_wrap_and_restores_frame_order() {
    // Out-of-VA-order writes where the highest-VA (last after sort) interval
    // wraps `u64`: `coalesce_pack_order` must detect the wrap on the last
    // element and restore exact original frame order (`tag`).
    let mut upload = WaveUpload::default();
    upload.pack_order = vec![(u64::MAX - 4, 16, 0), (0x1000, 32, 1), (0x1020, 32, 2)];
    upload.coalesce_pack_order();
    let tags: Vec<usize> = upload.pack_order.iter().map(|&(_, _, tag)| tag).collect();
    assert_eq!(
        tags,
        vec![0, 1, 2],
        "a wrapping last interval must fall back to exact original frame order"
    );
}

#[test]
fn coalesced_pageable_upload_merges_disjoint_vas_preserves_overlap_and_returns_enqueued_buf_on_error(
) {
    let mk = |buf: &str, va: u64, len: usize, data: Option<Vec<u8>>| ember_core::FrameWrite {
        launch: 0,
        buffer: buf.to_string(),
        offset: 0,
        alloc: None,
        data,
        len,
        addr: va,
        synchronous: false,
        stream: None,
    };
    // Out-of-order adjacent scalars (0x1008, 0x1000) + adjacent zero fills
    // (0x2000, 0x2040) + isolated large payload (0x10000, 4096 B).
    let writes = [
        mk("b1", 0x1008, 8, Some(vec![2u8; 8])),
        mk("b0", 0x1000, 8, Some(vec![1u8; 8])),
        mk("z0", 0x2000, 64, None),
        mk("z1", 0x2040, 64, None),
        mk("mask", 0x10000, 4096, Some(vec![0xFFu8; 4096])),
    ];
    let refs: Vec<&ember_core::FrameWrite> = writes.iter().collect();
    let mut copies: Vec<(u64, Vec<u8>)> = Vec::new();
    let (packed, err) = enqueue_writes_coalesced_pageable_with(
        &refs,
        |w| Ok(w.addr),
        |va, data| {
            copies.push((va, data.to_vec()));
            Ok(())
        },
    );
    assert!(err.is_none());
    let packed = packed.expect("merged scalars and zeros need one packed buffer");
    // Isolated 4096 B mask streamed zero-copy directly from `writes`, so
    // `packed` holds only 16 B scalars + 128 B zeros = 144 B.
    assert_eq!(packed.len(), 16 + 128);
    assert_eq!(
        copies.len(),
        3,
        "5 writes must merge into 3 coalesced copies"
    );
    assert_eq!(copies[0].0, 0x1000);
    assert_eq!(copies[0].1, [&[1u8; 8][..], &[2u8; 8][..]].concat());
    assert_eq!(copies[1].0, 0x2000);
    assert_eq!(copies[1].1, vec![0u8; 128]);
    assert_eq!(copies[2].0, 0x10000);
    assert_eq!(copies[2].1, vec![0xFFu8; 4096]);

    // Overlapping writes must preserve exact last-write-wins order.
    let overlap = [
        mk("a", 0x3004, 4, Some(vec![0xAA; 4])),
        mk("b", 0x3000, 8, Some(vec![0xBB; 8])),
    ];
    let orefs: Vec<&ember_core::FrameWrite> = overlap.iter().collect();
    let mut mem = [0u8; 16];
    let (_, err) = enqueue_writes_coalesced_pageable_with(
        &orefs,
        |w| Ok(w.addr),
        |va, data| {
            let off = (va - 0x3000) as usize;
            mem[off..off + data.len()].copy_from_slice(data);
            Ok(())
        },
    );
    assert!(err.is_none());
    assert_eq!(&mem[..8], &[0xBB; 8]);

    // Mid-loop error after a packed copy was enqueued must return `Some(buf)`
    // so callers can drain or leak it per #563.
    let mut calls = 0usize;
    let (buf, err) = enqueue_writes_coalesced_pageable_with(
        &refs,
        |w| Ok(w.addr),
        |_, _| {
            calls += 1;
            if calls == 2 {
                anyhow::bail!("injected copy failure");
            }
            Ok(())
        },
    );
    assert!(err.is_some());
    assert!(
        buf.is_some(),
        "enqueued packed buffer must be returned for #563 drain"
    );

    // Up-front VA resolution failure returns `(None, Some(err))` with 0 copies.
    let mut va_calls = 0usize;
    let (buf, err) = enqueue_writes_coalesced_pageable_with(
        &refs,
        |_| anyhow::bail!("bad VA"),
        |_, _| {
            va_calls += 1;
            Ok(())
        },
    );
    assert!(err.is_some());
    assert!(buf.is_none());
    assert_eq!(va_calls, 0);
}

#[test]
fn pack_frame_resident_sorts_disjoint_va_coalesces_shuffled_slots_and_preserves_overlap_order() {
    if !arena_available() {
        return;
    }
    const SLOTS: [u64; 8] = [5, 1, 7, 0, 4, 2, 6, 3];
    let mut writes = Vec::new();
    for &s in &SLOTS {
        writes.push(make_frame_write(
            "request_state_rows",
            0x10_0000 + s * 4,
            Some((s as i32 + 10).to_le_bytes().to_vec()),
            4,
        ));
        writes.push(make_frame_write(
            "copy_token_count",
            0x20_0000 + s * 4,
            None,
            4,
        ));
    }
    // Adjacent non-whitelisted scalars emitted in reverse VA order.
    writes.push(make_frame_write(
        "frame_index",
        0x30_0008,
        Some(9i32.to_le_bytes().to_vec()),
        4,
    ));
    writes.push(make_frame_write(
        "submission_sequence",
        0x30_0000,
        Some(42i64.to_le_bytes().to_vec()),
        8,
    ));
    let frame = frame_from(writes);

    let mut resident = WaveResident::new(true);
    let mut wave = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();
    apply_reference(&mut ref_vram, &frame);

    assert!(wave
        .pack_frame_resident_with(&frame, &resident, false, |w| Ok(w.addr))
        .unwrap());
    // 18 out-of-order disjoint writes coalesce into exactly 3 contiguous DMA runs:
    // 0x10_0000 (32 B), 0x20_0000 (32 B), and 0x30_0000 (12 B).
    assert_eq!(wave.copies.len(), 3, "copies={:?}", wave.copies);
    apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(got_vram, ref_vram);
    resident.set_in_flight_drain(&mut wave.pending_resident);
    resident.commit_synced();
    wave.synced();

    // Same-round overlapping writes MUST fall back to exact frame order (last write wins).
    let overlap_frame = frame_from(vec![
        make_frame_write("request_state_rows", 0x10_0000, Some(vec![0x11; 8]), 8),
        make_frame_write("request_state_rows", 0x10_0004, Some(vec![0x22; 8]), 8),
    ]);
    apply_reference(&mut ref_vram, &overlap_frame);
    assert!(wave
        .pack_frame_resident_with(&overlap_frame, &resident, false, |w| Ok(w.addr))
        .unwrap());
    apply_wave_copies(&mut got_vram, &wave);
    assert_eq!(got_vram, ref_vram);
}

#[test]
fn wave_resident_invalidate_spans_preserves_untouched_lanes_and_fails_closed() {
    if !arena_available() {
        return;
    }
    const LANES: usize = 8;
    const MASK_BYTES: usize = 256;
    let build_wave = |seq: i64| {
        let mut writes = Vec::new();
        for s in 0..LANES as u64 {
            writes.push(make_frame_write(
                "sampling_grammar_mask",
                0x10_0000 + s * MASK_BYTES as u64,
                Some(vec![0xFF; MASK_BYTES]),
                MASK_BYTES,
            ));
            writes.push(make_frame_write(
                "request_state_rows",
                0x20_0000 + s * 4,
                Some((s as i32 + 1).to_le_bytes().to_vec()),
                4,
            ));
        }
        writes.push(make_frame_write(
            "submission_sequence",
            0x30_0000,
            Some(seq.to_le_bytes().to_vec()),
            8,
        ));
        writes.push(make_frame_write(
            "live_rows",
            0x30_0008,
            Some((LANES as i32).to_le_bytes().to_vec()),
            4,
        ));
        frame_from(writes)
    };

    let mut resident = WaveResident::new(true);
    let mut wave = WaveUpload::default();
    let f0 = build_wave(1);
    assert!(wave
        .pack_frame_resident_with(&f0, &resident, false, |w| Ok(w.addr))
        .unwrap());
    resident.set_in_flight_drain(&mut wave.pending_resident);
    resident.commit_synced();
    wave.synced();

    let epoch_before = resident.epoch();
    let non_dense_before = resident.non_dense_epoch();
    // Prefill overwrites only slot 3's mask + state row and shared `live_rows`.
    let prefill_spans = vec![
        (0x10_0000 + 3 * MASK_BYTES as u64, 0, MASK_BYTES),
        (0x20_0000 + 3 * 4, 0, 4),
        (0x30_0008, 0, 4),
    ];
    resident.invalidate_spans(&prefill_spans);
    assert_eq!(resident.epoch(), epoch_before.wrapping_add(1));
    assert_eq!(
        resident.non_dense_epoch(),
        non_dense_before.wrapping_add(1),
        "prefill span invalidation must still bump non_dense_epoch for DenseResident"
    );
    // Slot 3 and `live_rows` cleared; the other 7 lanes remain resident.
    assert!(resident
        .effective(0x10_0000 + 3 * MASK_BYTES as u64, false)
        .is_none());
    assert!(resident.effective(0x20_0000 + 3 * 4, false).is_none());
    assert!(resident.effective(0x30_0008, false).is_none());
    for s in 0..LANES as u64 {
        if s == 3 {
            continue;
        }
        assert!(resident
            .effective(0x10_0000 + s * MASK_BYTES as u64, false)
            .is_some());
        assert!(resident.effective(0x20_0000 + s * 4, false).is_some());
    }

    // Next wave only re-uploads slot 3's mask + state row + submission_sequence + live_rows.
    let f1 = build_wave(2);
    assert!(wave
        .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
        .unwrap());
    let bytes: usize = wave.copies.iter().map(|&(_, _, l)| l).sum();
    assert_eq!(bytes, MASK_BYTES + 4 + 8 + 4);
    resident.set_in_flight_drain(&mut wave.pending_resident);

    // Fail-closed #1: calling `invalidate_spans` while `in_flight` is non-empty clears all.
    resident.invalidate_spans(&[(0x30_0000, 0, 8)]);
    assert!(resident.committed.is_empty() && resident.in_flight.is_empty());

    // Fail-closed #2: overflowing span `u64::MAX + 8` clears all.
    wave.synced();
    assert!(wave
        .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
        .unwrap());
    resident.set_in_flight_drain(&mut wave.pending_resident);
    resident.commit_synced();
    assert!(!resident.committed.is_empty());
    resident.invalidate_spans(&[(u64::MAX - 2, 0, 8)]);
    assert!(resident.committed.is_empty());
}

#[test]
fn wave_resident_in_place_append_and_pipelined_chained_append_match_vram() {
    if !arena_available() {
        return;
    }
    let make_pages = |vals: &[i32]| -> Frame {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let len = bytes.len();
        frame_from(vec![make_frame_write(
            "page_tables",
            0x50_0000,
            Some(bytes),
            len,
        )])
    };

    let mut resident = WaveResident::new(true);
    let mut active = WaveUpload::default();
    let mut next = WaveUpload::default();
    let mut ref_vram = DeviceImage::new();
    let mut got_vram = DeviceImage::new();

    // Round 0: base non-uniform page table (4 pages = 16 B).
    let f0 = make_pages(&[10, 20, 30, 40]);
    apply_reference(&mut ref_vram, &f0);
    assert!(active
        .pack_frame_resident_with(&f0, &resident, false, |w| Ok(w.addr))
        .unwrap());
    apply_wave_copies(&mut got_vram, &active);
    resident.set_in_flight_drain(&mut active.pending_resident);
    resident.commit_synced();
    active.synced();

    // Round 1: pure +4 B append -> must emit PendingResidentOp::Append!
    let f1 = make_pages(&[10, 20, 30, 40, 50]);
    apply_reference(&mut ref_vram, &f1);
    assert!(active
        .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
        .unwrap());
    assert!(matches!(
        active.pending_resident.as_slice(),
        [PendingResidentOp::Append { prev_len: 16, tail, .. }] if tail.len() == 4
    ));
    assert_eq!(active.copies, vec![(0x50_0010, 0, 4)]);
    apply_wave_copies(&mut got_vram, &active);
    assert_eq!(got_vram, ref_vram);
    resident.set_in_flight_drain(&mut active.pending_resident);

    // Round 2 pre-packed while Round 1's Append is still in flight (`include_in_flight = true`):
    // chained +4 B append diffs against EffectiveRef::Appended and uploads ONLY 4 B at +20!
    let f2 = make_pages(&[10, 20, 30, 40, 50, 60]);
    apply_reference(&mut ref_vram, &f2);
    assert!(next
        .pack_frame_resident_with(&f2, &resident, true, |w| Ok(w.addr))
        .unwrap());
    assert!(matches!(
        next.pending_resident.as_slice(),
        [PendingResidentOp::Append { prev_len: 20, tail, .. }] if tail.len() == 4
    ));
    assert_eq!(next.copies, vec![(0x50_0014, 0, 4)]);
    resident.commit_synced();
    active.synced();
    std::mem::swap(&mut active, &mut next);
    apply_wave_copies(&mut got_vram, &active);
    assert_eq!(got_vram, ref_vram);
    resident.set_in_flight_drain(&mut active.pending_resident);

    // Round 3 pre-packed while Round 2's Append is in flight: edit inside base + tail.
    let f3 = make_pages(&[10, 99, 30, 40, 50, 77]);
    apply_reference(&mut ref_vram, &f3);
    assert!(next
        .pack_frame_resident_with(&f3, &resident, true, |w| Ok(w.addr))
        .unwrap());
    resident.commit_synced();
    active.synced();
    std::mem::swap(&mut active, &mut next);
    apply_wave_copies(&mut got_vram, &active);
    assert_eq!(got_vram, ref_vram);
    resident.set_in_flight_drain(&mut active.pending_resident);
    resident.commit_synced();
    assert_eq!(
        resident.effective(0x50_0000, false),
        Some(&ResidentValue::Bytes(
            f3.writes[0].data.as_ref().unwrap().clone()
        ))
    );
}

#[test]
fn first_not_byte_and_first_diff_bytes_memcmp_fast_path_match_scalar() {
    for len in [
        0usize, 1, 31, 32, 63, 64, 65, 16_383, 16_384, 16_385, 33_000,
    ] {
        for fill in [0x00u8, 0xFFu8, 0xAAu8] {
            let mut buf = vec![fill; len];
            assert_eq!(first_not_byte(&buf, fill), None);
            assert_eq!(first_diff_bytes(&buf, &buf), None);
            if len > 0 {
                let mut positions = vec![0usize, len - 1];
                for p in [63usize, 64, 16_383, 16_384] {
                    if p < len {
                        positions.push(p);
                    }
                }
                for pos in positions {
                    let mut mutated = buf.clone();
                    mutated[pos] ^= 0x01;
                    assert_eq!(
                        first_not_byte(&mutated, fill),
                        first_not_byte_scalar(&mutated, fill),
                        "len={len} fill={fill:#x} pos={pos}"
                    );
                    assert_eq!(first_not_byte(&mutated, fill), Some(pos));
                    assert_eq!(first_diff_bytes(&buf, &mutated), Some(pos));
                    buf[pos] = fill;
                }
            }
        }
    }
}
