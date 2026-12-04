use super::*;

#[test]
fn a_length_only_write_is_zero_filled_on_both_paths() {
    fn length_only(len: usize, addr: u64) -> ember_core::frame::FrameWrite {
        ember_core::frame::FrameWrite {
            launch: 0,
            buffer: "length_only".to_string(),
            offset: 0,
            alloc: None,
            data: None,
            len,
            addr,
            synchronous: false,
            stream: None,
        }
    }

    let writes = [length_only(16, 0x1000), length_only(4, 0x2000)];
    for mut stage in [
        staging::PrefillStage::default(),
        staging::PrefillStage::pageable(),
    ] {
        let block: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
        let mut copies = Vec::new();
        let counts = staging::stage_prefill_block(
            &mut stage,
            &block,
            |w| Ok(w.addr),
            |va, data, _label| {
                copies.push((va, data.to_vec()));
                Ok(())
            },
            || Ok(()),
        )
        .expect("a length-only block stages");
        assert_eq!(
            copies,
            vec![(0x1000, vec![0u8; 16]), (0x2000, vec![0u8; 4])]
        );
        assert_eq!(counts.calls(), 2);
        assert_eq!(counts.bytes(), 20);
    }
}

#[test]
fn disabled_admission_mask_write_matches_admission_mask_write() {
    for (launch, lane, words) in [
        (0usize, 0usize, 0usize),
        (0, 0, 1),
        (1, 3, 17),
        (2, 0, 4096),
    ] {
        let disabled = crate::grammar_serve::disabled_mask(words);
        let expected = crate::grammar_serve::admission_mask_write(launch, lane, words, &disabled);
        let got = crate::serve::prefill::disabled_admission_mask_write(launch, lane, words);
        assert_eq!(got.launch, expected.launch);
        assert_eq!(got.buffer, expected.buffer);
        assert_eq!(got.offset, expected.offset);
        assert_eq!(got.alloc, expected.alloc);
        assert_eq!(got.data, expected.data);
        assert_eq!(got.len, expected.len);
        assert_eq!(got.addr, expected.addr);
        assert_eq!(got.synchronous, expected.synchronous);
        assert_eq!(got.stream, expected.stream);
    }
}

#[test]
fn stage_launch_block_pinned_matches_stage_launch_block_pending_zero_and_errors() {
    let make_write =
        |buffer: &str, data: Option<Vec<u8>>, len: usize, addr: u64| ember_core::FrameWrite {
            launch: 0,
            buffer: buffer.to_string(),
            offset: 0,
            alloc: None,
            data,
            len,
            addr,
            synchronous: false,
            stream: None,
        };
    for (pinned, mut stage) in [
        (false, crate::serve::staging::PrefillStage::pageable()),
        (true, crate::serve::staging::PrefillStage::default()),
    ] {
        // Verify 8-byte and 4-byte `pending_token_ids` substitution (with both
        // `last_sample >= 0` and `< 0`), borrowed data, and growing zero-fill
        // writes (past 256 KiB on the final round) across repeated launches.
        for (last_sample, pending_len, zero_len) in [
            (42i64, 8usize, 32usize),
            (17i64, 4usize, 128usize),
            (-1i64, 8usize, 300 << 10),
        ] {
            let writes = [
                make_write(
                    "pending_token_ids",
                    Some(vec![0xAA; pending_len]),
                    pending_len,
                    0x1000,
                ),
                make_write("ctrl", Some(vec![1, 2, 3, 4]), 4, 0x2000),
                make_write("zero_pad", None, zero_len, 0x3000),
            ];
            let refs: Vec<&ember_core::FrameWrite> = writes.iter().collect();

            let mut expected_copies: Vec<(u64, Vec<u8>, String)> = Vec::new();
            let mut expected_syncs = 0usize;
            let expected_counts = crate::serve::staging::stage_launch_block(
                &refs,
                0,
                "decode1",
                last_sample,
                false,
                |w| Ok(w.addr),
                |va, data, label| {
                    expected_copies.push((va, data.to_vec(), label.to_string()));
                    Ok(())
                },
                || {
                    expected_syncs += 1;
                    Ok(())
                },
            )
            .unwrap();

            let mut got_copies: Vec<(u64, Vec<u8>, String)> = Vec::new();
            let mut got_syncs = 0usize;
            let got_counts = crate::serve::staging::stage_launch_block_pinned(
                &mut stage,
                &refs,
                0,
                "decode1",
                last_sample,
                false,
                |w| Ok(w.addr),
                |va, data, label| {
                    got_copies.push((va, data.to_vec(), label.to_string()));
                    Ok(())
                },
                || {
                    got_syncs += 1;
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(got_copies, expected_copies);
            assert_eq!(got_syncs, expected_syncs);
            assert_eq!(got_counts.calls(), expected_counts.calls());
            assert_eq!(got_counts.bytes(), expected_counts.bytes());
            assert_eq!(stage.has_arena(), pinned);
        }

        // Empty block still invokes `sync` once and issues zero copies.
        let mut empty_syncs = 0usize;
        let empty_counts = crate::serve::staging::stage_launch_block_pinned(
            &mut stage,
            &[],
            0,
            "decode1",
            -1,
            false,
            |w| Ok(w.addr),
            |_, _, _| panic!("empty block must not copy"),
            || {
                empty_syncs += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(empty_syncs, 1);
        assert_eq!(empty_counts.calls(), 0);
        assert_eq!(empty_counts.bytes(), 0);

        // Mid-block copy failure + Ok sync keeps the arena reusable.
        let writes = [
            make_write("first", Some(vec![1, 2]), 2, 0x1000),
            make_write("second", Some(vec![3, 4]), 2, 0x2000),
        ];
        let refs: Vec<&ember_core::FrameWrite> = writes.iter().collect();
        let mut err_syncs = 0usize;
        let err = crate::serve::staging::stage_launch_block_pinned(
            &mut stage,
            &refs,
            0,
            "decode1",
            -1,
            false,
            |w| Ok(w.addr),
            |va, _, _| {
                if va == 0x2000 {
                    anyhow::bail!("injected copy error");
                }
                Ok(())
            },
            || {
                err_syncs += 1;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected copy error"));
        assert_eq!(err_syncs, 1);
        assert_eq!(stage.has_arena(), pinned);

        let err = crate::serve::staging::stage_launch_block_pinned(
            &mut stage,
            &refs,
            0,
            "decode1",
            -1,
            false,
            |w| Ok(w.addr),
            |va, _, _| {
                if va == 0x2000 {
                    anyhow::bail!("injected copy error 2");
                }
                Ok(())
            },
            || anyhow::bail!("injected sync error"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected copy error 2"));
        assert!(!stage.has_arena());

        if pinned {
            let mut stage_final = crate::serve::staging::PrefillStage::default();
            let err = crate::serve::staging::stage_launch_block_pinned(
                &mut stage_final,
                &refs,
                0,
                "decode1",
                -1,
                false,
                |w| Ok(w.addr),
                |_, _, _| Ok(()),
                || anyhow::bail!("injected final sync error"),
            )
            .unwrap_err();
            assert!(err.to_string().contains("injected final sync error"));
            assert!(!stage_final.has_arena());
        }
    }
}

#[test]
fn dense_staged_arena_and_read_ahead_recopy_failure_enforce_buffer_ownership() {
    // 1. Both `DenseStaged::Arena` and `DenseStaged::Frame` retain and leak
    //    their backing on unproven drop (drop counter == 0), and release cleanly
    //    via `release_proven` once completion is proven (drop counter == 1).
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct DropProbe(Arc<AtomicUsize>);
    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let arena_unproven_drops = Arc::new(AtomicUsize::new(0));
    let arena_proven_drops = Arc::new(AtomicUsize::new(0));
    let frame_unproven_drops = Arc::new(AtomicUsize::new(0));
    let frame_proven_drops = Arc::new(AtomicUsize::new(0));

    let unproven_arena = crate::serve::lanes::DenseStaged::<DropProbe, DropProbe>::arena(
        DropProbe(Arc::clone(&arena_unproven_drops)),
        3,
    );
    assert_eq!(unproven_arena.writes(), 3);
    drop(unproven_arena);
    assert_eq!(
        arena_unproven_drops.load(Ordering::SeqCst),
        0,
        "unproven Arena drop must leak instead of freeing"
    );

    let proven_arena = crate::serve::lanes::DenseStaged::<DropProbe, DropProbe>::arena(
        DropProbe(Arc::clone(&arena_proven_drops)),
        7,
    );
    assert_eq!(proven_arena.writes(), 7);
    let taken = proven_arena.release_proven();
    assert!(taken.is_some());
    assert_eq!(arena_proven_drops.load(Ordering::SeqCst), 0);
    drop(taken);
    assert_eq!(
        arena_proven_drops.load(Ordering::SeqCst),
        1,
        "proven Arena release must drop cleanly when returned/dropped"
    );

    let unproven_frame = crate::serve::lanes::DenseStaged::<DropProbe, DropProbe>::frame_raw(
        DropProbe(Arc::clone(&frame_unproven_drops)),
        5,
    );
    assert_eq!(unproven_frame.writes(), 5);
    drop(unproven_frame);
    assert_eq!(
        frame_unproven_drops.load(Ordering::SeqCst),
        0,
        "unproven Frame drop must leak instead of freeing"
    );

    let proven_frame = crate::serve::lanes::DenseStaged::<DropProbe, DropProbe>::frame_raw(
        DropProbe(Arc::clone(&frame_proven_drops)),
        9,
    );
    assert_eq!(proven_frame.writes(), 9);
    assert!(proven_frame.release_proven().is_none());
    assert_eq!(
        frame_proven_drops.load(Ordering::SeqCst),
        1,
        "proven Frame release must drop its frame cleanly"
    );

    // Concrete production types also compile and round-trip cleanly.
    let arena = crate::session::RoundUploadArena::new(4096).unwrap();
    let staged: crate::serve::lanes::DenseStaged =
        crate::serve::lanes::DenseStaged::arena(arena, 7);
    assert_eq!(staged.writes(), 7);
    assert!(staged.release_proven().is_some());

    let mut slot = Some(ember_cuda::Pinned::new(4096).unwrap());
    slot.as_mut().unwrap().as_mut_slice()[..8].copy_from_slice(&[1, 2, 3, 4, 1, 2, 3, 4]);
    let accepted = crate::session::readback::settle_ahead_slot(
        crate::session::readback::Site::FeedbackFrame,
        &mut slot,
        4,
        |_| panic!("already-settled copies must not recopy"),
    )
    .unwrap();
    assert_eq!(
        &slot.as_ref().unwrap().as_slice()[accepted..accepted + 4],
        &[1, 2, 3, 4]
    );

    // Disagreement followed by a successful recopy settles and retains the slot.
    slot.as_mut().unwrap().as_mut_slice()[..8].copy_from_slice(&[1, 2, 3, 4, 9, 9, 9, 9]);
    let mut recopies = 0usize;
    let accepted = crate::session::readback::settle_ahead_slot(
        crate::session::readback::Site::FeedbackFrame,
        &mut slot,
        4,
        |dst| {
            recopies += 1;
            dst.copy_from_slice(&[9, 9, 9, 9]);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(recopies, 1);
    assert_eq!(
        &slot.as_ref().unwrap().as_slice()[accepted..accepted + 4],
        &[9, 9, 9, 9]
    );

    // Disagreement followed by a failing recopy detaches + forgets the `Pinned`
    // buffer (`None`) so the caller cannot free or reuse the unproven target.
    slot.as_mut().unwrap().as_mut_slice()[..8].copy_from_slice(&[1, 2, 3, 4, 9, 9, 9, 9]);
    let err = crate::session::readback::settle_ahead_slot(
        crate::session::readback::Site::FeedbackFrame,
        &mut slot,
        4,
        |_| anyhow::bail!("injected recopy sync failure"),
    )
    .unwrap_err();
    assert!(err.to_string().contains("injected recopy sync failure"));
    assert!(slot.is_none());
}

#[test]
fn c1_feedback_matrix_and_dense_staged_preserve_parity() {
    let cap = 7usize;
    let slots = 16usize;
    let mut raw_conf = Vec::with_capacity(slots * cap * 4);
    let mut raw_surv = Vec::with_capacity(slots * cap * 4);
    for s in 0..slots {
        for d in 0..cap {
            let c = ((s * 7 + d) % 100) as f32 / 100.0;
            raw_conf.extend_from_slice(&c.to_ne_bytes());
            raw_surv.extend_from_slice(&(1.0f32 - (d as f32) * 0.1).to_ne_bytes());
        }
    }
    let mut cm = crate::session::FeedbackMatrix::default();
    let mut sm = crate::session::FeedbackMatrix::default();
    for _ in 0..3 {
        crate::session::decode_proposal_confidence_into(cap, cap, &raw_conf, &mut cm).unwrap();
        crate::session::decode_speculative_survival_into(cap, &raw_surv, &mut sm);
        let legacy_c = cm.to_rows();
        let legacy_s = sm.to_rows();
        assert_eq!(
            crate::serve::round_trace::frame_confidence_matrix_row(Some(&cm), Some(0)),
            crate::serve::round_trace::frame_confidence_row(Some(&legacy_c), Some(0))
        );
        assert_eq!(sm.row(0), legacy_s.first().map(Vec::as_slice));
    }

    // Invalid confidence clears the reused matrix and rejects the frame.
    let mut bad_conf = raw_conf.clone();
    bad_conf[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
    assert!(crate::session::decode_proposal_confidence_into(cap, cap, &bad_conf, &mut cm).is_err());
    assert_eq!(cm.row(0), None);

    // `DenseStaged::writes` preserves exact frame write counts for abandonment logging.
    let frame = ember_core::Frame {
        writes: vec![crate::grammar_serve::disabled_mask_write(0, 0, 4)],
        ..ember_core::Frame::default()
    };
    let staged = crate::serve::lanes::DenseStaged::frame(frame);
    assert_eq!(staged.writes(), 1);
    assert!(staged.release_proven().is_none());
}
