use super::*;

#[test]
fn midpoint_coalesces_adjacent_mask_uploads_without_bridging_gaps() {
    let mut staging = PinnedMaskStaging::new(4096);
    staging.queue_copy(4100, 4, 8);
    staging.queue_copy(4108, 12, 4);
    staging.queue_copy(4116, 16, 4); // device gap only
    staging.queue_copy(4120, 24, 8); // host gap only
    assert_eq!(
        staging.batch_copies,
        [(4100, 4, 12), (4116, 16, 4), (4120, 24, 8)]
    );
}

#[test]
fn forced_prefill_overlays_active_admission_and_persistent_sampler_slot() {
    let mut padded = crate::grammar_serve::admission_enabled_write(0, 0, false);
    padded.len = 128;
    padded.data = Some(vec![0; 128]);
    let mut writes = vec![
        padded,
        crate::grammar_serve::mask_write(1, 19, 1, &[u32::MAX]),
    ];
    let row = [0xffff_ffdf];
    overlay_prefill_row(&mut writes, 0, 19, &row, true, false);
    overlay_prefill_row(&mut writes, 1, 19, &row, false, true);
    assert_eq!(writes.len(), 4);
    assert_eq!(writes[0].len, 128);
    assert_eq!(
        (writes[1].buffer.as_str(), writes[1].offset),
        ("sampling_grammar_mask", 19 * 4)
    );
    assert_eq!(
        writes[1].data.as_deref(),
        Some(row[0].to_le_bytes().as_slice())
    );
    assert_eq!(
        (writes[2].buffer.as_str(), writes[2].offset),
        ("admission_grammar_mask", 0)
    );
    assert_eq!(writes[2].data.as_deref(), writes[1].data.as_deref());
    assert_eq!(
        (writes[3].buffer.as_str(), writes[3].offset),
        ("admission_grammar_enabled", 0)
    );
    assert_eq!(
        writes[3].data.as_deref(),
        Some(1i32.to_le_bytes().as_slice())
    );
}

#[test]
fn midpoint_uses_submission_row_actual_drafts_and_committed_generation() {
    let tokenizer = ember_core::Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
    ).unwrap();
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.starts_in_tool_calls = true;
    config.declared_tools = Some(vec!["run".into()]);
    let tokenizer = Arc::new(tokenizer);
    for batch in [1, 8, 32, 64] {
        let mut lane = MaskLane::new(&config, false, &[5], &[vec![3], vec![0, 4]]).unwrap();
        let layout = Layout {
            batch,
            depth: 3,
            width: 4,
            words: 1,
            drafts_va: 1024,
            mask_va: 2048,
        };
        let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
        let row = batch - 1;
        for plain in 0..row {
            masks
                .publish_with(
                    plain,
                    4,
                    (plain as i64, 3),
                    &[],
                    None,
                    |_, _, _| panic!("plain lane needs no proposal read"),
                    |va, words| {
                        assert_eq!(va, 2048 + 16 * plain as u64);
                        assert_eq!(words, &[u32::MAX; 4]);
                        Ok(())
                    },
                )
                .unwrap();
        }
        // Slot 42's committed frame ends at `</｜DSML｜`. A draft containing
        // ` calls>` closes it only for the following (bonus) distribution.
        let committed = [0, 6, 1, 2, 6, 3, 2, 6];
        let only_calls_close = 1 << 4;
        let base = 2048 + 16 * row as u64;
        masks
            .publish_with(
                row,
                2,
                (42, 9),
                &committed,
                Some(&mut lane),
                |va, n, ids| {
                    assert_eq!((va, n), (1024 + 12 * row as u64, 1));
                    ids.push(4);
                    Ok(())
                },
                |va, words| {
                    assert_eq!(va, base);
                    assert_eq!(words, &[only_calls_close, u32::MAX, u32::MAX, u32::MAX]);
                    Ok(())
                },
            )
            .unwrap();
        assert!(lane.dsml().parser.dsml_frame_open());
        // Retrying from the same committed prefix neither replays it nor feeds
        // the preceding trial's close. A width-one step reads no draft words.
        masks
            .publish_with(
                row,
                1,
                (42, 9),
                &committed,
                Some(&mut lane),
                |_, _, _| panic!("no draft at width one"),
                |_, _| panic!("identical rows are resident"),
            )
            .unwrap();
        assert!(masks
            .publish_with(
                row,
                1,
                (42, 10),
                &committed,
                Some(&mut lane),
                |_, _, _| unreachable!(),
                |_, _| unreachable!()
            )
            .is_err());
        masks
            .publish_with(
                row,
                4,
                (42, 10),
                &[],
                None,
                |_, _, _| unreachable!(),
                |va, words| {
                    assert_eq!((va, words), (base, &[u32::MAX][..]));
                    Ok(())
                },
            )
            .unwrap();
        masks
            .publish_with(
                row,
                4,
                (11, 11),
                &[],
                None,
                |_, _, _| unreachable!(),
                |_, _| panic!("unconstrained row has already been reset"),
            )
            .unwrap();
    }
}

#[test]
fn dp_ep_split_midpoint_vetoes_duplicate_command_on_its_owner_only() {
    use crate::serve::tests::{mtp_seam_lane, pair, test_live};

    let bytes = include_bytes!("../../../../../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(&zstd::stream::decode_all(&bytes[..]).unwrap()).unwrap(),
    );
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["bash".into()]);
    config.reject_duplicate_parameters = true;
    let eos = tokenizer.special_id("<｜end▁of▁sentence｜>").unwrap();
    let [quote]: [u32; 1] = tokenizer.encode("\"").unwrap().try_into().unwrap();
    let [er]: [u32; 1] = tokenizer.encode("er").unwrap().try_into().unwrap();
    let mut drafts = tokenizer.encode("mand").unwrap();
    let quote_position = drafts.len();
    drafts.push(quote);
    let layout = Layout {
        batch: 4,
        depth: 7,
        width: 8,
        words: 4040,
        drafts_va: 1024,
        mask_va: 4096,
    };
    assert!(quote_position > 0 && drafts.len() <= layout.depth);
    let stride = layout.width * layout.words;
    let mut rank_masks = [(); 2].map(|()| PackedMasks::new(layout, tokenizer.clone()).unwrap());
    for (rank, masks) in rank_masks.iter_mut().enumerate() {
        // Both ranks submit a plain lane followed by a masked lane. Their
        // local indices and KV slots differ, but the proposal row is 1.
        let owner = 2 + rank;
        let mut group: Vec<_> = (0..4)
            .map(|idx| {
                let mut live = test_live(pair().0);
                live.slot = (4 + 4 * rank + idx) as i64;
                live
            })
            .collect();
        let mut lanes: Vec<_> = group
            .iter()
            .map(|live| mtp_seam_lane(live.slot + 10, 8, 1, 256, 1024).0)
            .collect();
        let prior = if rank == 0 { "command" } else { "other" };
        let prefix = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
             <｜DSML｜ parameter name=\"{prior}\" string=\"true\">pwd</｜DSML｜ parameter>\
             <｜DSML｜ parameter name=\"com"
        );
        lanes[owner].lane.text = tokenizer.encode(&prefix).unwrap();
        let mut native = crate::serve::native::NativeStream::new(config.clone(), "call_");
        native.mask = MaskLane::new(&config, false, &[eos], &[]);
        group[owner].native = Some(native);

        // The actual proposal bytes live at the compact row, not the
        // request index or KV slot. Poison padding to catch stray writes.
        let mut draft_plane = vec![u32::MAX; layout.batch * layout.depth];
        draft_plane[layout.depth..layout.depth + drafts.len()].copy_from_slice(&drafts);
        let mut plane = vec![0; layout.batch * stride];
        let mut publish = |submitted: &[usize], plane: &mut [u32]| {
            let mut lengths = [None; 4];
            for &idx in submitted {
                lengths[idx] = Some(drafts.len() + 1);
            }
            let mut reads = 0;
            Serving::with_split_mask_rows(
                submitted,
                &lengths,
                &lanes,
                &mut group,
                layout.width,
                |rows| {
                    masks.publish_batch_with(
                        rows,
                        |va, n, ids| {
                            let start = ((va - layout.drafts_va) / 4) as usize;
                            assert_eq!((start, n), (layout.depth, drafts.len()));
                            reads += 1;
                            ids.extend_from_slice(&draft_plane[start..start + n]);
                            Ok(())
                        },
                        |off, va, words| {
                            assert_eq!(va, layout.mask_va + off as u64);
                            plane[off / 4..off / 4 + words.len()].copy_from_slice(words);
                            Ok(())
                        },
                        || Ok(()),
                    )
                },
            )
            .unwrap();
            assert_eq!(reads, usize::from(submitted.contains(&owner)));
        };
        publish(&[0, owner], &mut plane);
        assert!(plane[..stride].iter().all(|&w| w == u32::MAX));
        let allowed = |pos: usize, id: u32| {
            plane[stride + pos * layout.words + id as usize / 32] & (1 << (id % 32)) != 0
        };
        assert!(allowed(0, quote), "closing the shorter name 'com' is legal");
        for (pos, &id) in drafts[..quote_position].iter().enumerate() {
            assert!(allowed(pos, id), "rank {rank}: legal draft {pos}");
        }
        assert_eq!(allowed(quote_position, quote), rank != 0);
        assert!(allowed(quote_position, er), "commander is a different key");
        assert!(!allowed(quote_position, eos));
        if rank == 0 {
            let after_veto = stride + (quote_position + 1) * layout.words;
            assert!(plane[after_veto..2 * stride].iter().all(|&w| w == u32::MAX));
        }

        // The next plain request inherits compact row 1, not its prior
        // owner's mask. Neither wave touches the two inactive rows.
        publish(&[0, 1], &mut plane);
        assert!(plane[..2 * stride].iter().all(|&w| w == u32::MAX));
        assert!(plane[2 * stride..].iter().all(|&w| w == 0));
        let lane = group[owner].native.as_ref().unwrap().mask.as_ref().unwrap();
        assert_eq!(
            lane.identity,
            Some((group[owner].slot, lanes[owner].lane.generation))
        );
        assert_eq!(lane.committed, lanes[owner].lane.text.len());
    }
}

#[test]
fn packed_mask_boot_requires_matching_rank_geometry() {
    let shape = Some([32, 7, 8, 4040]);
    for (right, accepted) in [(shape, true), (None, false), (Some([8, 7, 8, 4040]), false)] {
        let world = crate::rank_group::RankWorld::new(vec![0, 1]).unwrap();
        std::thread::scope(|scope| {
            let left = scope.spawn(|| world.agree_packed_mask_boot(0, shape));
            assert_eq!(world.agree_packed_mask_boot(1, right).is_ok(), accepted);
            assert_eq!(left.join().unwrap().is_ok(), accepted);
        });
    }
}

#[test]
fn unconstrained_prose_skips_uploads_and_keeps_neutral_flag_world_invariant() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"hello":0," world":1,"<":2,"x":3}},"added_tokens":[{"id":4,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
        )
        .unwrap(),
    );
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["run".into()]);
    let mut lane = MaskLane::new(&config, true, &[3], &[]).unwrap();
    let layout = Layout {
        batch: 2,
        depth: 3,
        width: 4,
        words: 128,
        drafts_va: 1024,
        mask_va: 4096,
    };
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    assert!(!masks.is_row_neutral(0));

    // First prose step on a tool-calling lane initializes physical row 0 to AllOnes,
    // but leaves `is_row_neutral(0)` false because the lane itself is masked.
    let mut uploads = 0usize;
    masks
        .publish_with(
            0,
            4,
            (0, 1),
            &[0, 1],
            Some(&mut lane),
            |_, n, ids| {
                ids.extend(std::iter::repeat_n(1u32, n));
                Ok(())
            },
            |va, words| {
                uploads += 1;
                assert_eq!(va, 4096);
                assert_eq!(words.len(), 4 * 128);
                assert!(words.iter().all(|&w| w == u32::MAX));
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(uploads, 1);
    assert!(matches!(masks.state.resident[0], ResidentRow::AllOnes));
    assert!(!masks.is_row_neutral(0));

    // Second prose step hits ResidentRow::AllOnes fast path: zero uploads.
    masks
        .publish_with(
            0,
            4,
            (0, 1),
            &[0, 1, 0],
            Some(&mut lane),
            |_, n, ids| {
                ids.extend(std::iter::repeat_n(0u32, n));
                Ok(())
            },
            |_, _| panic!("already AllOnes prose row must not re-upload"),
        )
        .unwrap();
    assert!(!masks.is_row_neutral(0));

    // Next unmasked request on row 0 confirms `is_row_neutral(0)` with zero upload
    // because physical row 0 is already AllOnes.
    masks
        .publish_with(
            0,
            4,
            (0, 2),
            &[],
            None,
            |_, _, _| panic!("neutral lane reads no drafts"),
            |_, _| panic!("already AllOnes row needs no reset upload"),
        )
        .unwrap();
    assert!(masks.is_row_neutral(0));
}

/// A zero-live split participant publishes no row, so the verifier's
/// target-mask plane would keep its boot zeros. The padded rows must be a
/// defined unconstrained row instead: one full-stride `u32::MAX` upload per
/// row, resident `AllOnes`, and never the world-agreed `neutral` flag.
#[test]
fn zero_live_rows_are_published_all_ones_and_never_world_neutral() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            br#"{"model":{"type":"BPE","vocab":{"hello":0," world":1,"<":2,"x":3}}}"#,
        )
        .unwrap(),
    );
    let layout = Layout {
        batch: 4,
        depth: 3,
        width: 4,
        words: 128,
        mask_va: 4096,
        drafts_va: 0,
    };
    let stride = layout.width * layout.words;
    let mut masks = PackedMasks::new(layout, tokenizer).unwrap();
    let mut uploads = Vec::new();
    masks
        .state
        .neutralize_rows_with(3, |offset, va, words| {
            uploads.push((offset, va, words.to_vec()));
            Ok(())
        })
        .unwrap();
    let expected: Vec<(usize, u64)> = (0..3)
        .map(|row| (row * stride * 4, 4096 + (row * stride * 4) as u64))
        .collect();
    assert_eq!(
        uploads
            .iter()
            .map(|(o, va, _)| (*o, *va))
            .collect::<Vec<_>>(),
        expected
    );
    for (_, _, words) in &uploads {
        assert_eq!(words.len(), stride);
        assert!(words.iter().all(|&w| w == u32::MAX));
    }
    for row in 0..3 {
        assert!(matches!(masks.state.resident[row], ResidentRow::AllOnes));
        assert!(
            !masks.is_row_neutral(row),
            "a rank-local clear must not open the world-agreed C1 pipeline gate"
        );
    }
    assert!(matches!(masks.state.resident[3], ResidentRow::Unknown));

    masks
        .state
        .neutralize_rows_with(3, |_, _, _| panic!("an all-ones row must not re-upload"))
        .unwrap();
    assert!(masks
        .state
        .neutralize_rows_with(5, |_, _, _| Ok(()))
        .is_err());
}

#[test]
fn resident_value_window_depends_on_stop_ids_and_reachable_positions() {
    let tokenizer = ember_core::Tokenizer::from_json(
        br#"{"model":{"type":"BPE","vocab":{"word":0,"stop":1,"end":32}}}"#,
    )
    .unwrap();
    let layout = Layout {
        batch: 64,
        width: 8,
        depth: 7,
        words: 4040,
        mask_va: 0,
        drafts_va: 0,
    };
    let mut masks = PackedMasks::new(layout, Arc::new(tokenizer)).unwrap();
    let config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    let row = layout.batch - 1;
    let stride = layout.width * layout.words;
    let mut plane = vec![0; stride];
    for (stop, drafts, constrained, expect_upload, fail) in [
        (1, &[0; 7][..], 8, true, false), // Unknown physical row
        (1, &[0, 0, 0, 0, 0, 0, 1][..], 7, true, false),
        (1, &[0; 7][..], 8, true, false),
        (1, &[0, 0, 0][..], 4, true, false),
        (1, &[0, 0, 0][..], 4, false, false),
        (1, &[0, 1, 0][..], 2, true, false), // rejected draft restores the suffix
        (1, &[0][..], 2, false, false),      // same bits at a narrower limit
        (1, &[0, 0, 0][..], 4, true, true),  // failed in-place extension
        (1, &[0, 0, 0][..], 4, true, false), // retry must rebuild from Unknown
        (1, &[0][..], 2, true, false),       // clamped limit restores the suffix
        (32, &[0][..], 2, true, false),      // same count, different stop word
        (1, &[0][..], 2, true, true),        // failed replacement may be partial
        (32, &[0][..], 2, true, false),      // old description cannot be reused
    ] {
        let mut lane = MaskLane::new(&config, false, &[stop], &[]).unwrap();
        lane.dsml_mut()
            .parser
            .feed("<｜DSML｜ calls><｜DSML｜ invoke name='run'><｜DSML｜ parameter name='x' string='true'>")
            .unwrap();
        lane.dsml_mut().parser.feed_kind("seed", false).unwrap();
        masks.state.scratch.fill(0);
        masks.state.scratch_tail_ones_from = masks.state.scratch.len();
        let old_shadow = match &masks.state.resident[row] {
            ResidentRow::Words {
                bits,
                stops_only: Some((_, ids)),
                ..
            } => Some((bits.as_ptr(), ids.as_ref() == [stop].as_slice())),
            _ => None,
        };
        let mut expected = vec![u32::MAX; stride];
        for pos in 0..constrained {
            expected[pos * layout.words + stop as usize / 32] &= !(1 << (stop % 32));
        }
        let expected_upload = if matches!(masks.state.resident[row], ResidentRow::Unknown) {
            Some(0..stride)
        } else {
            changed_words(&plane, &expected)
        };
        let mut uploaded = false;
        let result = masks.publish_with(
            row,
            drafts.len() + 1,
            (0, 1),
            &[],
            Some(&mut lane),
            |_, _, ids| {
                ids.extend_from_slice(drafts);
                Ok(())
            },
            |va, words| {
                uploaded = true;
                let start = va as usize / 4 - row * stride;
                assert_eq!(Some(start..start + words.len()), expected_upload);
                assert_eq!(words, &expected[start..start + words.len()]);
                if fail {
                    plane[start] = words[0];
                    anyhow::bail!("injected mask upload failure");
                }
                plane[start..start + words.len()].copy_from_slice(words);
                Ok(())
            },
        );
        if fail {
            assert!(result.is_err() && uploaded);
            assert!(matches!(masks.state.resident[row], ResidentRow::Unknown));
            assert!(!masks.is_row_neutral(row));
            continue;
        }
        result.unwrap();
        assert_eq!(uploaded, expect_upload);
        let ResidentRow::Words { bits, .. } = &masks.state.resident[row] else {
            panic!("a successful constrained window must have a shadow");
        };
        assert_eq!(&**bits, plane.as_slice());
        let resized_in_place = old_shadow.is_some_and(|(_, same_stops)| same_stops);
        if let Some((old, _)) = old_shadow {
            if resized_in_place {
                assert_eq!(bits.as_ptr(), old);
            } else if uploaded {
                assert_eq!(masks.state.scratch.as_ptr(), old);
            }
        }
        if resized_in_place || !expect_upload {
            assert!(masks.state.scratch.iter().all(|&w| w == 0));
        }
        assert_eq!(plane, expected);
        assert!(!masks.is_row_neutral(row));
    }
}

#[test]
fn chunked_changed_words_matches_exact_scalar_bounds() {
    let len = 4096usize;
    let base = vec![u32::MAX; len];
    assert_eq!(changed_words(&base, &base), None);
    for (lo, hi) in [
        (0, 0),
        (1, 1),
        (63, 64),
        (64, 65),
        (127, 3900),
        (4095, 4095),
    ] {
        let mut next = base.clone();
        next[lo] = 0xdead_beef;
        next[hi] = 0xcafe_babe;
        assert_eq!(changed_words(&base, &next), Some(lo..hi + 1));
    }
}

#[test]
fn wide_window_gate_and_c1_pipeline_gate_honor_packed_mask_neutrality() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    let layout = Layout {
        batch: 4,
        depth: 7,
        width: 8,
        words: serving.tokenizer.id_bound().div_ceil(32),
        drafts_va: 1024,
        mask_va: 4096,
    };
    serving.packed_masks = Some(PackedMasks::new(layout, Arc::clone(&serving.tokenizer)).unwrap());

    // C4 priced non-dense wide cohort stays eligible for wide-window overlap
    // on packed-mask packages (midpoint publish runs inside split verify).
    let plan = CohortPlan {
        lanes: (0..4)
            .map(|slot| CohortLane {
                slot,
                generation: 1,
                speculable: true,
            })
            .collect(),
        groups: vec![CohortGroup {
            kind: CohortKind::Packed,
            lanes: vec![0, 1, 2, 3],
            spec: None,
        }],
        priced: true,
        pricing_trace: None,
        device_window: false,
    };
    assert_eq!(serving.wide_window_gate(&plan), (true, 4));

    // C1 pipelining gate: row 0 starts dirty -> refuses neutral lane until
    // one unmasked round clears row 0; after clear, neutral lane is no longer
    // refused with OutcomeDependent, while a constrained lane still is.
    struct ResetPipelineVote;
    impl Drop for ResetPipelineVote {
        fn drop(&mut self) {
            crate::serve::sim4::set_replay_votes_pipeline(false);
        }
    }
    crate::serve::sim4::set_replay_votes_pipeline(true);
    let _reset = ResetPipelineVote;

    let (conn, _client) = crate::serve::tests::pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.mtp = Some(crate::serve::tests::mtp_seam_lane(1, 8, 1, 16, 1024).0);
    serving.spec_next_step = Some(1);
    assert_eq!(
        serving.spec_pipeline_refusal(std::slice::from_ref(&live)),
        Some(QueueRefusal::OutcomeDependent)
    );
    serving
        .packed_masks
        .as_mut()
        .unwrap()
        .publish_with(0, 8, (0, 1), &[], None, |_, _, _| Ok(()), |_, _| Ok(()))
        .unwrap();
    assert_ne!(
        serving.spec_pipeline_refusal(std::slice::from_ref(&live)),
        Some(QueueRefusal::OutcomeDependent)
    );
    let config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    let mut native = crate::serve::native::NativeStream::new(config.clone(), "call_");
    native.mask = MaskLane::new(&config, false, &[], &[]);
    live.native = Some(native);
    assert_eq!(
        serving.spec_pipeline_refusal(std::slice::from_ref(&live)),
        Some(QueueRefusal::OutcomeDependent)
    );
}

#[test]
fn cached_vocabulary_shares_instance_across_ranks_and_evicts_on_drop() {
    let make_tok = || {
        Arc::new(
            ember_core::Tokenizer::from_json(
                r#"{"model":{"type":"BPE","vocab":{"a":0,"<":1}},"added_tokens":[{"id":2,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
            )
            .unwrap(),
        )
    };
    let layout = Layout {
        batch: 2,
        depth: 3,
        width: 4,
        words: 1,
        drafts_va: 1024,
        mask_va: 2048,
    };
    let tok_a = make_tok();
    let tok_b = make_tok();
    let rank0 = PackedMasks::new(layout, Arc::clone(&tok_a)).unwrap();
    let rank1 = PackedMasks::new(layout, Arc::clone(&tok_a)).unwrap();
    let other = PackedMasks::new(layout, Arc::clone(&tok_b)).unwrap();
    assert!(Arc::ptr_eq(
        &rank0.state.vocabulary,
        &rank1.state.vocabulary
    ));
    assert!(!Arc::ptr_eq(
        &rank0.state.vocabulary,
        &other.state.vocabulary
    ));
    let weak = Arc::downgrade(&rank0.state.vocabulary);
    drop(rank0);
    assert!(weak.upgrade().is_some());
    drop(rank1);
    assert!(weak.upgrade().is_none());
}

#[test]
fn publish_batch_matches_serial_publish_bit_for_bit_across_mixed_waves() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{
                "model":{"type":"BPE","vocab":{
                    "<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,
                    "x":5,"ĠparameterĠname='a'Ġstring='true'>":6,"Vec<u8>":7,
                    "Ġparameter>":8,"ĠparameterĠname='a":9,"'>":10,"b'>":11,"hello":12
                }},
                "added_tokens":[{"id":13,"content":"｜DSML｜","special":false}]
            }"#
            .as_bytes(),
        )
        .unwrap(),
    );
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["run".into()]);
    config.reject_duplicate_parameters = true;

    for batch in [16usize, 64] {
        let depth = 3usize;
        let width = 4usize;
        let words = 4usize;
        let stride = width * words;
        let layout = Layout {
            batch,
            depth,
            width,
            words,
            drafts_va: 4096,
            mask_va: 65536,
        };
        let mut serial = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
        let mut batched = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
        let mut serial_plane = vec![0x5555_5555u32; batch * stride];
        let mut batched_plane = vec![0x5555_5555u32; batch * stride];

        // Build diverse lanes: unmasked, prose (AllOnes), DsmlValue with `<`
        // (StopsOnly fast path), and open duplicate-key headers (FullMask,
        // exercising the inline path at batch=16 and parallel workers at batch=64).
        let open_value: Vec<u32> = vec![0, 13, 4, 0, 13, 1, 0, 13, 6, 5];
        let dup_header: Vec<u32> = vec![0, 13, 4, 0, 13, 1, 0, 13, 6, 5, 2, 13, 8, 0, 13, 9];
        let mut serial_lanes: Vec<Option<Box<MaskLane>>> = (0..batch)
            .map(|r| match r % 4 {
                0 => None,
                _ => MaskLane::new(&config, false, &[5], &[]),
            })
            .collect();
        let mut batched_lanes: Vec<Option<Box<MaskLane>>> = (0..batch)
            .map(|r| match r % 4 {
                0 => None,
                _ => MaskLane::new(&config, false, &[5], &[]),
            })
            .collect();

        // Three rounds: (0) cold Unknown -> mixed wave, (1) steady-state
        // resident wave (zero uploads), (2) state transition + partial limits.
        let rounds: [(Vec<usize>, Vec<Vec<u32>>, Vec<Vec<u32>>); 3] = [
            (
                vec![4; batch],
                (0..batch)
                    .map(|r| match r % 4 {
                        0 => vec![],
                        1 => vec![12],
                        2 => open_value.clone(),
                        _ => dup_header.clone(),
                    })
                    .collect(),
                (0..batch)
                    .map(|r| match r % 4 {
                        0 => vec![],
                        1 => vec![12, 7, 12],
                        2 => vec![7, 0, 7], // plain `<` inside DsmlValue -> StopsOnly!
                        _ => vec![11, 7, 5],
                    })
                    .collect(),
            ),
            (
                vec![4; batch],
                (0..batch)
                    .map(|r| match r % 4 {
                        0 => vec![],
                        1 => vec![12, 7],
                        2 => {
                            let mut t = open_value.clone();
                            t.push(7);
                            t
                        }
                        _ => dup_header.clone(),
                    })
                    .collect(),
                (0..batch)
                    .map(|r| match r % 4 {
                        0 => vec![],
                        1 => vec![7, 12, 7],
                        2 => vec![0, 7, 2], // plain `<` and `</` -> same StopsOnly(4)
                        _ => vec![11, 7, 5],
                    })
                    .collect(),
            ),
            (
                (0..batch).map(|r| 1 + (r % width)).collect(),
                (0..batch)
                    .map(|r| match r % 4 {
                        0 => vec![],
                        1 => vec![12, 7],
                        2 => {
                            let mut t = open_value.clone();
                            t.extend_from_slice(&[7, 0]); // ends with plain `<` held in buf
                            t
                        }
                        _ => dup_header.clone(),
                    })
                    .collect(),
                (0..batch)
                    .map(|r| match r % 4 {
                        0 => vec![],
                        1 => vec![12, 12, 12],
                        2 => vec![7, 5, 7],  // stop at pos 1 -> StopsOnly(2)
                        _ => vec![10, 7, 7], // illegal duplicate quote -> vetoed at pos 0
                    })
                    .collect(),
            ),
        ];

        for (round_idx, (limits, texts, drafts)) in rounds.iter().enumerate() {
            let mut serial_spans = Vec::new();
            for row in 0..batch {
                let draft_row = &drafts[row];
                let limit = limits[row];
                serial
                    .publish_with(
                        row,
                        limit,
                        (row as i64, 1),
                        &texts[row],
                        serial_lanes[row].as_deref_mut(),
                        |va, n, out| {
                            assert_eq!(va, layout.drafts_va + (row * depth * 4) as u64);
                            out.extend_from_slice(&draft_row[..n]);
                            Ok(())
                        },
                        |va, w| {
                            let off = usize::try_from(va - layout.mask_va).unwrap();
                            serial_spans.push((off, va, w.to_vec()));
                            let word_start = off / 4;
                            serial_plane[word_start..word_start + w.len()].copy_from_slice(w);
                            Ok(())
                        },
                    )
                    .unwrap();
            }

            let mut batch_calls = 0usize;
            let mut batched_spans = Vec::new();
            let mut staging = PinnedMaskStaging::new(batch * stride * 4);
            let mut mirror = vec![0xdead_beef; batch * stride];
            let mut publish_rows: Vec<PublishRow<'_>> = batched_lanes
                .iter_mut()
                .enumerate()
                .map(|(row, lane)| PublishRow {
                    row,
                    limit: limits[row],
                    identity: (row as i64, 1),
                    text: &texts[row],
                    lane: lane.as_deref_mut(),
                })
                .collect();
            batched
                .publish_batch_with(
                    &mut publish_rows,
                    |va, n, out| {
                        let row = usize::try_from(va - layout.drafts_va).unwrap() / (depth * 4);
                        out.extend_from_slice(&drafts[row][..n]);
                        Ok(())
                    },
                    |off, va, w| {
                        batched_spans.push((off, va, w.to_vec()));
                        let word_start = off / 4;
                        mirror[word_start..word_start + w.len()].copy_from_slice(w);
                        staging.queue_copy(va, off, std::mem::size_of_val(w));
                        Ok(())
                    },
                    || {
                        batch_calls += 1;
                        Ok(())
                    },
                )
                .unwrap();
            if round_idx == 0 {
                assert_eq!(batched_spans.len(), batch);
                assert_eq!(
                    staging.batch_copies,
                    [(layout.mask_va, 0, batch * stride * 4)]
                );
            }
            for &(va, off, len) in &staging.batch_copies {
                let dst = usize::try_from(va - layout.mask_va).unwrap() / 4;
                batched_plane[dst..dst + len / 4]
                    .copy_from_slice(&mirror[off / 4..(off + len) / 4]);
            }

            assert_eq!(
                batched_plane, serial_plane,
                "batch {batch} round {round_idx}: device plane mismatch"
            );
            assert_eq!(
                batched_spans, serial_spans,
                "batch {batch} round {round_idx}: upload span mismatch"
            );
            if round_idx == 1 {
                assert_eq!(batch_calls, 0, "steady-state round should upload nothing");
            } else {
                assert_eq!(
                    batch_calls, 1,
                    "batch {batch} round {round_idx}: expected single batched HtoD submission"
                );
            }
            for row in 0..batch {
                assert_eq!(
                    batched.is_row_neutral(row),
                    serial.is_row_neutral(row),
                    "batch {batch} round {round_idx} row {row} neutral flag mismatch"
                );
            }
        }
    }
}

#[test]
fn publish_batch_rolls_back_all_submitted_rows_on_error_and_rejects_duplicates() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(br#"{"model":{"type":"BPE","vocab":{"x":0,"y":1}}}"#)
            .unwrap(),
    );
    let layout = Layout {
        batch: 4,
        depth: 1,
        width: 2,
        words: 2,
        drafts_va: 1024,
        mask_va: 4096,
    };
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();

    // Duplicate row must fail before any upload.
    let mut dup = [
        PublishRow {
            row: 1,
            limit: 2,
            identity: (1, 1),
            text: &[],
            lane: None,
        },
        PublishRow {
            row: 1,
            limit: 2,
            identity: (2, 1),
            text: &[],
            lane: None,
        },
    ];
    assert!(masks
        .publish_batch_with(
            &mut dup,
            |_, _, _| Ok(()),
            |_, _, _| panic!("must not stage"),
            || panic!("must not flush")
        )
        .is_err());

    // Clear row 0 first so it stays resident and unsubmitted during the next failure.
    masks
        .publish_with(0, 2, (0, 1), &[], None, |_, _, _| Ok(()), |_, _| Ok(()))
        .unwrap();
    assert!(masks.is_row_neutral(0));

    // Inject upload error across rows 1 and 2 while row 0 is skipped.
    let mut wave = [
        PublishRow {
            row: 0,
            limit: 2,
            identity: (0, 1),
            text: &[],
            lane: None,
        },
        PublishRow {
            row: 1,
            limit: 2,
            identity: (1, 1),
            text: &[],
            lane: None,
        },
        PublishRow {
            row: 2,
            limit: 2,
            identity: (2, 1),
            text: &[],
            lane: None,
        },
    ];
    let mut staged_on_err = 0usize;
    let err = masks.publish_batch_with(
        &mut wave,
        |_, _, _| Ok(()),
        |_, _, _| {
            staged_on_err += 1;
            Ok(())
        },
        || anyhow::bail!("injected batch upload failure"),
    );
    assert!(err.is_err());
    assert_eq!(staged_on_err, 2);
    assert!(masks.is_row_neutral(0));
    assert!(matches!(masks.state.resident[0], ResidentRow::AllOnes));
    assert!(!masks.is_row_neutral(1));
    assert!(matches!(masks.state.resident[1], ResidentRow::Unknown));
    assert!(!masks.is_row_neutral(2));
    assert!(matches!(masks.state.resident[2], ResidentRow::Unknown));

    // Retry succeeds and clears rows 1 and 2 in one batch.
    let mut uploaded_rows = 0usize;
    let mut flushes = 0usize;
    masks
        .publish_batch_with(
            &mut wave,
            |_, _, _| Ok(()),
            |_, _, _| {
                uploaded_rows += 1;
                Ok(())
            },
            || {
                flushes += 1;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!((uploaded_rows, flushes), (2, 1));
    assert!(masks.is_row_neutral(1));
    assert!(masks.is_row_neutral(2));
}

#[test]
fn shadow_prepare_advances_mask_lanes_and_matches_midpoint_publish_bit_for_bit() {
    let tokenizer = Arc::new(crate::recipe_conformance::tokenizer());
    let words = tokenizer.id_bound().div_ceil(32);
    let layout = Layout {
        batch: 4,
        width: 4,
        depth: 3,
        words,
        mask_va: 0x30_0000,
        drafts_va: 0x40_0000,
    };
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(["read_file".into(), "edit_file".into()].into());
    let config = Arc::new(config);
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let case = ember_core::dsml::Case::from_vector(
        &serde_json::json!({
            "context": [{"role": "user", "content": ""}],
            "messages": [{
                "role": "assistant",
                "reasoning_content": "plan the edit step carefully",
                "content": "Checking file.",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"src/lib.rs\"}"
                    }
                }],
                "wo_eos": true
            }],
            "thinking_mode": "thinking",
            "drop_thinking": false
        }),
        " ",
    )
    .unwrap();
    let rendered = encoder.render_case_prompt(&case).unwrap();
    let full_ids = tokenizer
        .encode_prompt(&rendered.text, &rendered.special_ranges)
        .unwrap();
    let split = full_ids.len().saturating_sub(4);
    let committed = &full_ids[..split];
    let draft_ids: Vec<u32> = full_ids[split..split + 3].to_vec();

    let mut cold_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut shadow_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut cold_lane0 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut cold_lane1 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut shadow_lane0 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut shadow_lane1 = MaskLane::new(&config, true, &[1], &[]).unwrap();

    // Advance shadow lanes inside Phase 1 GPU shadow (zero device reads).
    shadow_masks
        .prepare_shadow_batch(
            0,
            [
                ((0, 1), committed, Some(&mut *shadow_lane0)),
                (
                    (1, 2),
                    &committed[..committed.len() / 2],
                    Some(&mut *shadow_lane1),
                ),
            ],
        )
        .unwrap();
    assert_eq!(shadow_lane0.committed, committed.len());
    assert_eq!(shadow_lane1.committed, committed.len() / 2);

    let mut cold_uploads: Vec<(u64, Vec<u32>)> = Vec::new();
    let mut cold_wave = [
        PublishRow {
            row: 0,
            limit: 4,
            identity: (0, 1),
            text: committed,
            lane: Some(&mut *cold_lane0),
        },
        PublishRow {
            row: 1,
            limit: 4,
            identity: (1, 2),
            text: &committed[..committed.len() / 2],
            lane: Some(&mut *cold_lane1),
        },
    ];
    cold_masks
        .publish_batch_with(
            &mut cold_wave,
            |_, count, dst| {
                dst.extend_from_slice(&draft_ids[..count]);
                Ok(())
            },
            |_, va, words| {
                cold_uploads.push((va, words.to_vec()));
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();

    let mut shadow_uploads: Vec<(u64, Vec<u32>)> = Vec::new();
    let mut shadow_wave = [
        PublishRow {
            row: 0,
            limit: 4,
            identity: (0, 1),
            text: committed,
            lane: Some(&mut *shadow_lane0),
        },
        PublishRow {
            row: 1,
            limit: 4,
            identity: (1, 2),
            text: &committed[..committed.len() / 2],
            lane: Some(&mut *shadow_lane1),
        },
    ];
    shadow_masks
        .publish_batch_with(
            &mut shadow_wave,
            |_, count, dst| {
                dst.extend_from_slice(&draft_ids[..count]);
                Ok(())
            },
            |_, va, words| {
                shadow_uploads.push((va, words.to_vec()));
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();

    assert_eq!(shadow_uploads, cold_uploads);
}

#[test]
fn batched_draft_span_collapses_reads_and_ignores_negative_gap_rows() {
    let tokenizer = Arc::new(crate::recipe_conformance::tokenizer());
    let words = tokenizer.id_bound().div_ceil(32);
    let layout = Layout {
        batch: 4,
        width: 4,
        depth: 3,
        words,
        mask_va: 0x30_0000,
        drafts_va: 0x40_0000,
    };
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(["read_file".into()].into());
    let config = Arc::new(config);
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let case = ember_core::dsml::Case::from_vector(
        &serde_json::json!({
            "context": [{"role": "user", "content": ""}],
            "messages": [{
                "role": "assistant",
                "reasoning_content": "checking",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"a.rs\"}"
                    }
                }],
                "wo_eos": true
            }],
            "thinking_mode": "thinking",
            "drop_thinking": false
        }),
        " ",
    )
    .unwrap();
    let rendered = encoder.render_case_prompt(&case).unwrap();
    let full_ids = tokenizer
        .encode_prompt(&rendered.text, &rendered.special_ranges)
        .unwrap();
    let split = full_ids.len().saturating_sub(4);
    let committed = &full_ids[..split];
    let d0: [i32; 3] = [
        full_ids[split] as i32,
        full_ids[split + 1] as i32,
        full_ids[split + 2] as i32,
    ];
    // Row 1 is an unsubmitted gap carrying -1i32 sentinels; must NOT error.
    let plane_i32: Vec<i32> = [
        d0[0], d0[1], d0[2], // row 0
        -1, -1, -1, // row 1 (unsubmitted gap)
        d0[2], d0[1], d0[0], // row 2
        -1, -1, -1, // row 3
    ]
    .to_vec();

    struct CaptureSink(Vec<(u64, Vec<u32>)>, usize);
    impl MaskBatchSink for CaptureSink {
        fn stage_row(&mut self, _off: usize, va: u64, words: &[u32]) -> Result<()> {
            self.0.push((va, words.to_vec()));
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            self.1 += 1;
            Ok(())
        }
    }

    let mut span_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut ref_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut s_lane0 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut s_lane2 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut r_lane0 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut r_lane2 = MaskLane::new(&config, true, &[1], &[]).unwrap();

    let mut span_reads = 0usize;
    let mut fallback_reads = 0usize;
    let mut span_sink = CaptureSink(Vec::new(), 0);
    let mut span_wave = [
        PublishRow {
            row: 0,
            limit: 4,
            identity: (0, 1),
            text: committed,
            lane: Some(&mut *s_lane0),
        },
        PublishRow {
            row: 2,
            limit: 4,
            identity: (2, 1),
            text: committed,
            lane: Some(&mut *s_lane2),
        },
    ];
    span_masks
        .state
        .publish_batch_with_span(
            &mut span_wave,
            |_, _, _| {
                fallback_reads += 1;
                anyhow::bail!("unexpected per-row fallback read")
            },
            |src, count, out| {
                span_reads += 1;
                let start = ((src - layout.drafts_va) / 4) as usize;
                out.extend_from_slice(&plane_i32[start..start + count]);
                Ok(())
            },
            &mut span_sink,
        )
        .unwrap();
    assert_eq!(span_reads, 1);
    assert_eq!(fallback_reads, 0);

    let mut ref_sink = CaptureSink(Vec::new(), 0);
    let mut ref_wave = [
        PublishRow {
            row: 0,
            limit: 4,
            identity: (0, 1),
            text: committed,
            lane: Some(&mut *r_lane0),
        },
        PublishRow {
            row: 2,
            limit: 4,
            identity: (2, 1),
            text: committed,
            lane: Some(&mut *r_lane2),
        },
    ];
    ref_masks
        .state
        .publish_batch_with(
            &mut ref_wave,
            |src, count, dst| {
                let start = ((src - layout.drafts_va) / 4) as usize;
                for &w in &plane_i32[start..start + count] {
                    dst.push(u32::try_from(w)?);
                }
                Ok(())
            },
            &mut ref_sink,
        )
        .unwrap();
    assert_eq!(span_sink.0, ref_sink.0);

    // An active submitted row containing -1i32 must still fail closed.
    let mut bad_sink = CaptureSink(Vec::new(), 0);
    let mut bad_lane = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut bad_lane2 = MaskLane::new(&config, true, &[1], &[]).unwrap();
    let mut bad_wave = [
        PublishRow {
            row: 0,
            limit: 4,
            identity: (0, 1),
            text: committed,
            lane: Some(&mut *bad_lane),
        },
        PublishRow {
            row: 1,
            limit: 4,
            identity: (1, 1),
            text: committed,
            lane: Some(&mut *bad_lane2),
        },
    ];
    let err = span_masks.state.publish_batch_with_span(
        &mut bad_wave,
        |_, _, _| Ok(()),
        |src, count, out| {
            let start = ((src - layout.drafts_va) / 4) as usize;
            out.extend_from_slice(&plane_i32[start..start + count]);
            Ok(())
        },
        &mut bad_sink,
    );
    assert!(err.is_err());
}

#[test]
fn c64_resident_prose_skips_mask_workers_but_still_validates_drafts() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(br#"{"model":{"type":"BPE","vocab":{"x":0,"y":1}}}"#)
            .unwrap(),
    );
    let layout = Layout {
        batch: 64,
        depth: 7,
        width: 8,
        words: 1,
        drafts_va: 4096,
        mask_va: 65536,
    };
    let mut masks = PackedMasks::new(layout, tokenizer).unwrap();
    masks.state.mask_worker_limit = Some(4);
    let config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    let mut lanes: Vec<_> = (0..layout.batch)
        .map(|_| MaskLane::new(&config, false, &[], &[]).unwrap())
        .collect();
    let mut rows: Vec<_> = lanes
        .iter_mut()
        .enumerate()
        .map(|(row, lane)| PublishRow {
            row,
            limit: layout.width,
            identity: (row as i64, 1),
            text: &[0],
            lane: Some(lane.as_mut()),
        })
        .collect();

    // Start with a resident image left by an unmasked wave. All rows
    // must lose world-neutral eligibility even though no bits change.
    masks.state.resident.fill_with(|| ResidentRow::AllOnes);
    masks.state.neutral.fill(true);
    let mut reads = 0;
    masks
        .publish_batch_with(
            &mut rows,
            |_, n, out| {
                reads += 1;
                out.extend(std::iter::repeat_n(1, n));
                Ok(())
            },
            |_, _, _| panic!("unchanged row staged"),
            || panic!("empty batch flushed"),
        )
        .unwrap();
    assert_eq!(reads, 64);
    assert!(masks.state.mask_pool.is_none());
    assert!(masks.state.neutral.iter().all(|&n| !n));

    let err = masks
        .publish_batch_with(
            &mut rows,
            |_, n, out| {
                out.extend(std::iter::repeat_n(42, n));
                Ok(())
            },
            |_, _, _| panic!("invalid row staged"),
            || panic!("invalid batch flushed"),
        )
        .unwrap_err();
    assert!(err.to_string().contains("invalid packed draft row"));
}

#[test]
fn parallel_batch_publish_matches_sequential_across_mixed_dsml_neutral_and_verify_clamp() {
    let tokenizer = Arc::new(crate::recipe_conformance::tokenizer());
    let words = tokenizer.id_bound().div_ceil(32);
    let batch = 12usize;
    let width = 8usize;
    let depth = 7usize;
    let layout = Layout {
        batch,
        width,
        depth,
        words,
        mask_va: 0x50_0000,
        drafts_va: 0x60_0000,
    };
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(["read_file".into()].into());
    let config = Arc::new(config);
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let case = ember_core::dsml::Case::from_vector(
        &serde_json::json!({
            "context": [{"role": "user", "content": ""}],
            "messages": [{
                "role": "assistant",
                "reasoning_content": "checking",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"src/main.rs\"}"
                    }
                }],
                "wo_eos": true
            }],
            "thinking_mode": "thinking",
            "drop_thinking": false
        }),
        " ",
    )
    .unwrap();
    let rendered = encoder.render_case_prompt(&case).unwrap();
    let full_ids = tokenizer
        .encode_prompt(&rendered.text, &rendered.special_ranges)
        .unwrap();
    assert!(full_ids.len() > depth + 8);

    struct CaptureSink(Vec<(usize, u64, Vec<u32>)>, usize);
    impl MaskBatchSink for CaptureSink {
        fn stage_row(&mut self, off: usize, va: u64, words: &[u32]) -> Result<()> {
            self.0.push((off, va, words.to_vec()));
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            self.1 += 1;
            Ok(())
        }
    }

    let mut par_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut seq_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut par_lanes: Vec<Option<Box<MaskLane>>> = (0..batch)
        .map(|row| {
            if row % 3 == 2 {
                None
            } else {
                Some(MaskLane::new(&config, true, &[1], &[]).unwrap())
            }
        })
        .collect();
    let mut seq_lanes: Vec<Option<Box<MaskLane>>> = (0..batch)
        .map(|row| {
            if row % 3 == 2 {
                None
            } else {
                Some(MaskLane::new(&config, true, &[1], &[]).unwrap())
            }
        })
        .collect();

    // Run three waves: full width 8, clamped verify width 3, and width 6
    // with two active lanes retiring to neutral.
    for (wave_idx, &verify_cap) in [8usize, 3, 6].iter().enumerate() {
        if wave_idx == 2 {
            par_lanes[0] = None;
            seq_lanes[0] = None;
            par_lanes[3] = None;
            seq_lanes[3] = None;
        }
        let mut plane_i32 = vec![-1i32; batch * depth];
        let mut texts: Vec<&[u32]> = Vec::with_capacity(batch);
        for row in 0..batch {
            // Monotonically advance each lane's committed prefix across waves.
            let base_split = (full_ids.len() - depth - 4).saturating_sub(row % 5);
            let split = (base_split + wave_idx).min(full_ids.len() - depth);
            texts.push(&full_ids[..split]);
            if par_lanes[row].is_some() {
                for d in 0..depth {
                    plane_i32[row * depth + d] = full_ids[split + d] as i32;
                }
            }
        }
        let mut par_sink = CaptureSink(Vec::new(), 0);
        let mut par_rows: Vec<PublishRow<'_>> = par_lanes
            .iter_mut()
            .enumerate()
            .map(|(row, lane)| PublishRow {
                row,
                limit: verify_cap,
                identity: (row as i64, 1),
                text: texts[row],
                lane: lane.as_deref_mut(),
            })
            .collect();
        par_masks
            .state
            .publish_batch_with_span(
                &mut par_rows,
                |_, _, _| anyhow::bail!("unexpected fallback read"),
                |src, count, out| {
                    let start = ((src - layout.drafts_va) / 4) as usize;
                    out.extend_from_slice(&plane_i32[start..start + count]);
                    Ok(())
                },
                &mut par_sink,
            )
            .unwrap();

        let mut seq_uploads: Vec<(usize, u64, Vec<u32>)> = Vec::new();
        for (row, lane) in seq_lanes.iter_mut().enumerate() {
            seq_masks
                .state
                .publish_with(
                    row,
                    verify_cap,
                    (row as i64, 1),
                    texts[row],
                    lane.as_deref_mut(),
                    |src, count, dst| {
                        let start = ((src - layout.drafts_va) / 4) as usize;
                        for &w in &plane_i32[start..start + count] {
                            dst.push(u32::try_from(w)?);
                        }
                        Ok(())
                    },
                    |off, va, w| {
                        seq_uploads.push((off, va, w.to_vec()));
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(par_sink.0, seq_uploads, "wave={wave_idx} cap={verify_cap}");
        assert_eq!(
            par_masks.state.neutral, seq_masks.state.neutral,
            "neutral mismatch wave={wave_idx}"
        );
        assert_eq!(par_sink.1, usize::from(!seq_uploads.is_empty()));
    }
    assert!(
        par_masks.state.mask_pool.is_some(),
        "persistent parallel mask pool should have been initialized and reused"
    );
}

#[test]
fn parallel_batch_publish_rolls_back_shadow_on_sink_and_draft_error() {
    let tokenizer = Arc::new(crate::recipe_conformance::tokenizer());
    let words = tokenizer.id_bound().div_ceil(32);
    let batch = 6usize;
    let layout = Layout {
        batch,
        width: 4,
        depth: 3,
        words,
        mask_va: 0x70_0000,
        drafts_va: 0x80_0000,
    };
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(["read_file".into()].into());
    let config = Arc::new(config);
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let case = ember_core::dsml::Case::from_vector(
        &serde_json::json!({
            "context": [{"role": "user", "content": ""}],
            "messages": [{
                "role": "assistant",
                "reasoning_content": "ok",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"a.rs\"}"
                    }
                }],
                "wo_eos": true
            }],
            "thinking_mode": "thinking",
            "drop_thinking": false
        }),
        " ",
    )
    .unwrap();
    let rendered = encoder.render_case_prompt(&case).unwrap();
    let full_ids = tokenizer
        .encode_prompt(&rendered.text, &rendered.special_ranges)
        .unwrap();
    let split = full_ids.len().saturating_sub(4);
    let committed = &full_ids[..split];
    let mut plane_i32 = Vec::with_capacity(batch * 3);
    for _ in 0..batch {
        plane_i32.push(full_ids[split] as i32);
        plane_i32.push(full_ids[split + 1] as i32);
        plane_i32.push(full_ids[split + 2] as i32);
    }

    struct FailThirdSink(usize);
    impl MaskBatchSink for FailThirdSink {
        fn stage_row(&mut self, _off: usize, _va: u64, _words: &[u32]) -> Result<()> {
            self.0 += 1;
            if self.0 == 3 {
                anyhow::bail!("injected staging error");
            }
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }

    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut lanes: Vec<Box<MaskLane>> = (0..batch)
        .map(|_| MaskLane::new(&config, true, &[1], &[]).unwrap())
        .collect();
    let mut rows: Vec<PublishRow<'_>> = lanes
        .iter_mut()
        .enumerate()
        .map(|(row, lane)| PublishRow {
            row,
            limit: 4,
            identity: (row as i64, 1),
            text: committed,
            lane: Some(&mut **lane),
        })
        .collect();
    let err = masks.state.publish_batch_with_span(
        &mut rows,
        |_, _, _| Ok(()),
        |src, count, out| {
            let start = ((src - layout.drafts_va) / 4) as usize;
            out.extend_from_slice(&plane_i32[start..start + count]);
            Ok(())
        },
        &mut FailThirdSink(0),
    );
    assert!(err.is_err());
    assert!(
        masks
            .state
            .resident
            .iter()
            .all(|r| matches!(r, ResidentRow::Unknown)),
        "failed staging must leave every active row shadow as Unknown"
    );
    assert!(masks.state.neutral.iter().all(|&n| !n));
}

#[test]
fn pinned_mask_staging_try_preallocate_is_non_poisoning() {
    let mut staging = PinnedMaskStaging::new(4096);
    staging.try_preallocate();
    assert!(
        !staging.failed,
        "try_preallocate must never poison lazy fallback when CUDA is uninitialized"
    );
}

#[test]
fn width_one_arming_and_mask_writes_enforce_dsml_and_fail_closed_on_generation_change() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
        )
        .unwrap(),
    );
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.starts_in_tool_calls = false;
    config.declared_tools = Some(vec!["run".into()]);
    let layout = Layout {
        batch: 4,
        depth: 3,
        width: 4,
        words: 1,
        drafts_va: 1024,
        mask_va: 2048,
    };
    let mut masks = PackedMasks::for_boot_with_width_one(Some(layout), true, true, &tokenizer)
        .unwrap()
        .unwrap();
    assert!(masks.width_one_attested());

    // Arm slot 7 generation 3 via `stage_prefill` on an `init1` rung even
    // when the prompt is plain prose (`!lane.needs_prefill_overlay()`).
    let contracts = PackageContracts {
        path: std::path::PathBuf::from("width-one-test"),
        model: ember_core::ModelContract {
            version: 1,
            vocabulary: 32,
            vision: Default::default(),
            audio: Default::default(),
            graphs: vec![ember_core::GraphContract {
                name: "init1".into(),
                kind: crate::contract_stage::kind::INIT,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: Vec::new(),
            }],
            cache: ember_core::CacheContract::default(),
            frontend: Default::default(),
        },
        frontend: Default::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 16,
        serving_concurrency: 64,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let mut prefill_state = MtpPrefillState {
        frame: ember_core::Frame::default(),
        local_launches: Default::default(),
        reports: vec![crate::contract_stage::Report {
            graph: "init1".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        }],
        next: 0,
        last_prefill: 0,
        resume: crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 0,
            generation: 3,
            page_base: 0,
        },
        slot: 7,
        state_slot: 7,
        execution_rows: 1,
        prompt_len: 1,
        budget: 8,
        eos: EosPolicy::default(),
        host_stop: false,
        cache_boundary: 0,
        admission: None,
        first_token: -1,
        engram_rows: Vec::new(),
        prearmed: None,
        whole_ladder: false,
        cohort: 1,
        hit_refused: false,
        refusal: None,
        media: false,
        published: None,
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    };
    let mask_lane = MaskLane::new(&config, false, &[5], &[]).unwrap();
    assert!(!mask_lane.needs_prefill_overlay());
    assert!(masks
        .stage_prefill(&mut prefill_state, &mask_lane, &contracts)
        .unwrap());
    assert!(masks.is_width_one_armed(7, 3));
    assert!(
        !masks.is_width_one_armed(7, 4),
        "generation bump (e.g. dual-mode widen) must disarm width-1 fail-closed"
    );
    assert!(!masks.is_width_one_armed(8, 3));
    assert!(prefill_state
        .frame
        .writes
        .iter()
        .any(|w| w.buffer == "admission_grammar_enabled"
            && w.data.as_deref() == Some(1i32.to_le_bytes().as_slice())));
    assert!(prefill_state
        .frame
        .writes
        .iter()
        .any(|w| w.buffer == "admission_grammar_mask"
            && w.data.as_deref() == Some(u32::MAX.to_le_bytes().as_slice())));

    // Unconstrained prose stays on the empty fast path.
    let mut tool_config = config.clone();
    tool_config.starts_in_tool_calls = true;
    let constrained_lane = MaskLane::new(&tool_config, false, &[5], &[vec![3]]).unwrap();
    let make_serving_lane = |gen: i64, text: &[u32]| {
        let first = text.first().copied().unwrap_or(5);
        let record = ember_core::mtp::Record {
            generation: gen,
            sequence: 1,
            consumed: 1,
            generated: 1,
            sampled: first as i64,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: 0,
            width: 1,
            tokens: vec![first as i64],
        };
        let mut lane = crate::mtp_serve::ServingLane::from_admission_record(
            &record,
            gen,
            1,
            first,
            16,
            64,
            vec![5],
            EosPolicy::default(),
            32,
            false,
            false,
        )
        .unwrap();
        lane.lane.text = text.to_vec();
        lane
    };
    let make_live = |slot: i64, cfg: &ParserConfig, mask_lane: Box<MaskLane>| {
        let mut live = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        live.slot = slot;
        let mut native = crate::serve::native::NativeStream::new(cfg.clone(), "call_");
        native.mask = Some(mask_lane);
        live.native = Some(native);
        live
    };
    let mut group = [make_live(7, &config, mask_lane)];
    let prose_lanes = [make_serving_lane(3, &[5])];
    assert!(masks
        .build_width_one_mask_writes(&[0], &prose_lanes, &mut group)
        .unwrap()
        .is_empty());

    // Inside an open DSML close (`</｜DSML｜`), only ` calls>` (token 4) is legal.
    let committed = [0, 6, 1, 2, 6, 3, 2, 6];
    let constrained_lanes = [make_serving_lane(3, &committed)];
    let mut constrained_group = [make_live(7, &tool_config, constrained_lane)];
    let writes = masks
        .build_width_one_mask_writes(&[0], &constrained_lanes, &mut constrained_group)
        .unwrap();
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].0, 7);
    assert_eq!(writes[0].1.buffer, "sampling_grammar_mask");
    assert_eq!(writes[0].1.offset, 7 * 4);
    assert_eq!(
        writes[0].1.data.as_deref(),
        Some((1u32 << 4).to_le_bytes().as_slice())
    );

    // Unarmed generation fails closed.
    let bumped_lanes = [make_serving_lane(4, &committed)];
    assert!(masks
        .build_width_one_mask_writes(&[0], &bumped_lanes, &mut constrained_group)
        .is_err());
}

#[test]
fn single_row_narrowed_limit_stages_exact_prefix_positions_for_1214_verify() {
    // Mirrors the 1214 C1024 `packed-verify1x6-drafts5-tokens{2..=6}` layout:
    // `packed_grammar_mask` has shape `[256, 6, 4040]` (row stride `6 * 4040`,
    // col stride `4040`), while non-saturated single-row dense verifiers launch
    // `_target_scores_kernel[(packed, blocks)]` over `pid0 in 0..packed`
    // (`row = 0`, `col = pid0`, `PackedGrammar + col * 4040 + token / 32`).
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
        )
        .unwrap(),
    );
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.starts_in_tool_calls = true;
    config.declared_tools = Some(vec!["run".into()]);

    let words = 4040usize;
    let width = 6usize;
    let layout = Layout {
        batch: 256,
        depth: 5,
        width,
        words,
        drafts_va: 0x10_0000,
        mask_va: 0x20_0000,
    };
    let all_drafts: [u32; 5] = [0, 6, 1, 2, 6]; // `<`, `｜DSML｜`, ` invoke name='run'>`, `</`, `｜DSML｜`

    // First compute full width=6 reference masks for every position 0..6.
    let mut ref_lane = MaskLane::new(&config, false, &[5], &[vec![3], vec![0, 4]]).unwrap();
    let mut ref_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut full_row = vec![0u32; width * words];
    ref_masks
        .publish_with(
            0,
            6,
            (0, 1),
            &[],
            Some(&mut ref_lane),
            |va, n, ids| {
                assert_eq!((va, n), (layout.drafts_va, 5));
                ids.extend_from_slice(&all_drafts);
                Ok(())
            },
            |va, data| {
                assert_eq!(va, layout.mask_va);
                assert_eq!(data.len(), width * words);
                full_row.copy_from_slice(data);
                Ok(())
            },
        )
        .unwrap();
    // Sanity check that each prefix position is genuinely constrained (not all-ones).
    for col in 0..width {
        let word0 = full_row[col * words];
        assert_ne!(
            word0,
            u32::MAX,
            "position {col} must be grammar-constrained"
        );
    }

    // Now test every narrowed single-row verify limit `2..=6` (including the exact
    // 1214 `packed-verify1x6-drafts5-tokens5` case, `limit = 5`).
    for limit in 2usize..=6 {
        let mut lane = MaskLane::new(&config, false, &[5], &[vec![3], vec![0, 4]]).unwrap();
        let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
        let mut device_row = vec![0u32; width * words];
        masks
            .publish_with(
                0,
                limit,
                (0, 1),
                &[],
                Some(&mut lane),
                |va, n, ids| {
                    // Reads the first `limit - 1` drafts starting at `drafts_va`
                    // (matching `st.drafts[:1, :eff_d]` zero-copy VA).
                    assert_eq!((va, n), (layout.drafts_va, limit - 1));
                    ids.extend_from_slice(&all_drafts[..n]);
                    Ok(())
                },
                |va, data| {
                    let byte_off = usize::try_from(va - layout.mask_va).unwrap();
                    assert_eq!(byte_off % 4, 0);
                    let word_off = byte_off / 4;
                    device_row[word_off..word_off + data.len()].copy_from_slice(data);
                    Ok(())
                },
            )
            .unwrap();
        // Every position `col in 0..limit` that `_target_scores_kernel[(limit, blocks)]`
        // reads at `PackedGrammar + col * 4040` matches the full-width reference bit-for-bit.
        for col in 0..limit {
            let lo = col * words;
            let hi = lo + words;
            assert_eq!(
                &device_row[lo..hi],
                &full_row[lo..hi],
                "limit={limit} col={col} mask mismatch"
            );
        }
        // Positions `limit..width` beyond the narrowed grid are filled with `u32::MAX`.
        for col in limit..width {
            let lo = col * words;
            let hi = lo + words;
            assert!(
                device_row[lo..hi].iter().all(|&w| w == u32::MAX),
                "limit={limit} tail col={col} expected all-ones padding"
            );
        }
    }
}
