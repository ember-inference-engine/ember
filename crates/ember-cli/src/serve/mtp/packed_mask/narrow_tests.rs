//! CPU witness for the narrow midpoint. The read/write callbacks stand in for
//! device memory, not sampling: compare the published verifier distributions
//! to serial DSML masks with the reference greedy sampler on identical logits.
use super::*;
use crate::dual_mode::live::NarrowCohortSlot;
use ember_ref::grammar::sample_argmax;

#[test]
fn narrow_successors_match_serial_tokens_and_reused_plain_rows_cost_no_copies() {
    let tokenizer = ember_core::Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
    ).unwrap();
    let tokenizer = Arc::new(tokenizer);
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.starts_in_tool_calls = true;
    config.declared_tools = Some(vec!["run".into()]);
    const STOP: u32 = 5;
    let committed = [0, 6, 1, 2, 6, 3]; // The invoke has closed, the calls block hasn't.
    let drafts = [2, 6, 4]; // </ | ｜DSML｜ | calls>
    let layout = Layout {
        batch: 3,
        depth: 3,
        width: 4,
        words: 1,
        drafts_va: 1024,
        mask_va: 2048,
    };
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut owner = MaskLane::new(&config, false, &[STOP], &[]).unwrap();
    let snapshot = masks
        .narrow_snapshot(37, 9, &committed, &mut owner)
        .unwrap()
        .expect("open calls block");
    // The owner slot (37), narrow slot (12) and compact launch row (1)
    // deliberately differ. Other ranks see the very same snapshot.
    let mut cohort = [
        NarrowCohortSlot {
            lane_id: 11,
            owner_rank: 0,
            narrow_slot: 10,
            desired_tokens: 1,
            width_one: true,
            mask: None,
        },
        NarrowCohortSlot {
            lane_id: 22,
            owner_rank: 2,
            narrow_slot: 12,
            desired_tokens: 4,
            width_one: false,
            mask: Some(snapshot),
        },
    ];
    let mut plane = [0; 12];
    let mut publish = |cohort: &[NarrowCohortSlot], plane: &mut [u32]| {
        let (mut reads, mut writes) = (0, 0);
        masks
            .state
            .publish_narrow_with(
                cohort,
                layout.batch,
                layout.width,
                |va, count, ids| {
                    assert_eq!((va, count), (layout.drafts_va + 12, drafts.len()));
                    ids.extend_from_slice(&drafts);
                    reads += count * 4;
                    Ok(())
                },
                |offset, va, words| {
                    assert_eq!(va, layout.mask_va + offset as u64);
                    plane[offset / 4..offset / 4 + words.len()].copy_from_slice(words);
                    writes += words.len() * 4;
                    Ok(())
                },
            )
            .unwrap();
        (reads, writes)
    };
    assert_eq!(publish(&cohort, &mut plane), (12, 48));
    assert_eq!(plane[..4], [u32::MAX; 4]); // plain
    assert_eq!(plane[8..], [u32::MAX; 4]); // padding

    let vocab = DsmlMaskVocabulary::new(&*tokenizer);
    let mut serial = NativeParser::new(config);
    let mut tail = Vec::new();
    for id in committed {
        vocab.advance_token(&mut serial, &mut tail, id).unwrap();
    }
    for (position, id) in drafts.into_iter().chain([STOP]).enumerate() {
        let mut expected = [u32::MAX];
        vocab.write_mask(&serial, &tail, &[STOP], &mut expected);
        let published = &plane[4 + position..=4 + position];
        let mut logits = [0.0; 7];
        logits[id as usize] = 8.0;
        logits[STOP as usize] = 10.0;
        if position == 2 {
            // Reusing the committed-prefix mask would accept a second `</`
            // after `</｜DSML｜` instead of the only legal ` calls>` token.
            logits[2] = 12.0;
            assert_eq!(sample_argmax(&logits, &plane[4..5], logits.len()), Ok(2));
        }
        let greedy = |row: &[u32]| sample_argmax(&logits, row, logits.len()).unwrap();
        assert_eq!(greedy(&expected), id);
        assert_eq!(published, expected, "conditional target {position}");
        assert_eq!(greedy(published), id);
        if id != STOP {
            vocab.advance_token(&mut serial, &mut tail, id).unwrap();
        }
    }
    assert_ne!(plane[4] & (1 << STOP), plane[7] & (1 << STOP));
    // Width one needs the current row but no draft ids. The temporary close
    // did not advance the owner or its shared snapshot.
    cohort[1].desired_tokens = 1;
    cohort[1].width_one = true;
    let first_mask = plane[4];
    assert_eq!(publish(&cohort, &mut plane).0, 0);
    assert_eq!(plane[4], first_mask);
    assert_eq!(plane[5..8], [u32::MAX; 3]);
    // Clearing a stale row costs one word; the repeat costs no transfer at all.
    cohort[1].mask = None;
    assert_eq!(publish(&cohort, &mut plane), (0, 4));
    assert_eq!(plane, [u32::MAX; 12]);
    assert_eq!(publish(&cohort, &mut plane), (0, 0));
}

#[test]
fn narrow_batch_span_and_parallel_match_row_by_row_and_coalesce_uploads() {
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
    const STOP: u32 = 5;
    let committed = [0, 6, 1, 2, 6, 3];
    let layout = Layout {
        batch: 8,
        depth: 3,
        width: 4,
        words: 1,
        drafts_va: 4096,
        mask_va: 8192,
    };

    let mut serial = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut batched = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut owner = MaskLane::new(&config, false, &[STOP], &[]).unwrap();
    let snapshot = serial
        .narrow_snapshot(7, 11, &committed, &mut owner)
        .unwrap()
        .expect("open calls block");

    // 5 active masked rows (>= PARALLEL_MASK_MIN_LANES = 4) + 1 plain row + 2 padded rows.
    let mut cohort: Vec<NarrowCohortSlot> = (0..6)
        .map(|row| NarrowCohortSlot {
            lane_id: 100 + row as u64,
            owner_rank: row % 4,
            narrow_slot: row,
            desired_tokens: if row == 2 { 1 } else { 4 },
            width_one: row == 2,
            mask: if row == 2 {
                None
            } else {
                Some(Arc::clone(&snapshot))
            },
        })
        .collect();

    let draft_rows: [[u32; 3]; 8] = [
        [2, 6, 4],
        [0, 6, 1],
        [5, 5, 5],
        [2, 6, 4],
        [0, 6, 1],
        [2, 6, 4],
        [0, 0, 0],
        [0, 0, 0],
    ];
    let mut serial_plane = vec![0u32; layout.batch * layout.width * layout.words];
    let mut batched_plane = vec![0u32; layout.batch * layout.width * layout.words];

    struct RecordingSink<'a> {
        plane: &'a mut [u32],
        mask_va: u64,
        staged: usize,
        flushes: usize,
        fail_on_flush: bool,
    }
    impl MaskBatchSink for RecordingSink<'_> {
        fn stage_row(&mut self, plane_byte_offset: usize, va: u64, words: &[u32]) -> Result<()> {
            assert_eq!(va, self.mask_va + plane_byte_offset as u64);
            let lo = plane_byte_offset / 4;
            self.plane[lo..lo + words.len()].copy_from_slice(words);
            self.staged += 1;
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            self.flushes += 1;
            if self.fail_on_flush {
                anyhow::bail!("injected narrow flush failure");
            }
            Ok(())
        }
    }

    let run_pair = |serial: &mut PackedMasks,
                    batched: &mut PackedMasks,
                    cohort: &[NarrowCohortSlot],
                    max_width: usize,
                    serial_plane: &mut [u32],
                    batched_plane: &mut [u32]|
     -> (usize, usize, usize, usize) {
        serial
            .state
            .publish_narrow_with(
                cohort,
                layout.batch,
                max_width,
                |va, count, ids| {
                    let row = ((va - layout.drafts_va) as usize) / (layout.depth * 4);
                    ids.extend_from_slice(&draft_rows[row][..count]);
                    Ok(())
                },
                |offset, va, words| {
                    assert_eq!(va, layout.mask_va + offset as u64);
                    let lo = offset / 4;
                    serial_plane[lo..lo + words.len()].copy_from_slice(words);
                    Ok(())
                },
            )
            .unwrap();

        let (mut row_reads, mut span_reads) = (0usize, 0usize);
        let mut sink = RecordingSink {
            plane: batched_plane,
            mask_va: layout.mask_va,
            staged: 0,
            flushes: 0,
            fail_on_flush: false,
        };
        batched
            .state
            .publish_narrow_batch_with_span(
                cohort,
                layout.batch,
                max_width,
                |va, count, ids| {
                    row_reads += 1;
                    let row = ((va - layout.drafts_va) as usize) / (layout.depth * 4);
                    ids.extend_from_slice(&draft_rows[row][..count]);
                    Ok(())
                },
                |va, words, raw| {
                    span_reads += 1;
                    let start_row = ((va - layout.drafts_va) as usize) / (layout.depth * 4);
                    let flat: Vec<i32> = draft_rows[start_row..]
                        .iter()
                        .flatten()
                        .take(words)
                        .map(|&id| id as i32)
                        .collect();
                    raw.extend_from_slice(&flat);
                    Ok(())
                },
                &mut sink,
            )
            .unwrap();
        let (staged, flushes) = (sink.staged, sink.flushes);
        assert_eq!(
            serial_plane, batched_plane,
            "batched narrow mask plane diverged from row-by-row reference"
        );
        (row_reads, span_reads, staged, flushes)
    };

    // Round 1: full width=4 across 5 parallel active rows -> 1 span read, 0 fallback row reads, 1 flush.
    let (row_reads, span_reads, staged, flushes) = run_pair(
        &mut serial,
        &mut batched,
        &cohort,
        layout.width,
        &mut serial_plane,
        &mut batched_plane,
    );
    assert_eq!(row_reads, 0);
    assert_eq!(span_reads, 1);
    assert!(staged > 0);
    assert_eq!(flushes, 1);

    // Round 2: clamped midpoint verifier (`max_width = 2`) updates active tails identically in 1 flush.
    let (row_reads, span_reads, _, flushes) = run_pair(
        &mut serial,
        &mut batched,
        &cohort,
        2,
        &mut serial_plane,
        &mut batched_plane,
    );
    assert_eq!(row_reads, 0);
    assert_eq!(span_reads, 1);
    assert_eq!(flushes, 1);

    // Round 3: neutralize entire batch -> 0 reads, 1 coalesced flush; repeat costs 0 stages & 0 flushes.
    for item in &mut cohort {
        item.mask = None;
    }
    let (row_reads, span_reads, _, flushes) = run_pair(
        &mut serial,
        &mut batched,
        &cohort,
        1,
        &mut serial_plane,
        &mut batched_plane,
    );
    assert_eq!((row_reads, span_reads, flushes), (0, 0, 1));
    assert!(batched_plane.iter().all(|&w| w == u32::MAX));
    let (row_reads, span_reads, staged, flushes) = run_pair(
        &mut serial,
        &mut batched,
        &cohort,
        1,
        &mut serial_plane,
        &mut batched_plane,
    );
    assert_eq!((row_reads, span_reads, staged, flushes), (0, 0, 0, 0));

    // Round 4: flush failure invalidates resident shadows of every submitted row so retry re-uploads cleanly.
    cohort[0].mask = Some(Arc::clone(&snapshot));
    let mut failing_sink = RecordingSink {
        plane: &mut batched_plane,
        mask_va: layout.mask_va,
        staged: 0,
        flushes: 0,
        fail_on_flush: true,
    };
    assert!(batched
        .state
        .publish_narrow_batch_with_span(
            &cohort,
            layout.batch,
            layout.width,
            |va, count, ids| {
                let row = ((va - layout.drafts_va) as usize) / (layout.depth * 4);
                ids.extend_from_slice(&draft_rows[row][..count]);
                Ok(())
            },
            |_, _, _| Ok(()),
            &mut failing_sink,
        )
        .is_err());
    assert!(
        matches!(batched.state.resident[0], ResidentRow::Unknown) && !batched.state.neutral[0],
        "failed narrow flush must invalidate submitted row shadow"
    );
}

#[test]
fn wide_and_narrow_stops_only_waves_skip_mask_pool_and_match_serial() {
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

    let open_value: Vec<u32> = vec![0, 13, 4, 0, 13, 1, 0, 13, 6, 5];
    let dup_header: Vec<u32> = vec![0, 13, 4, 0, 13, 1, 0, 13, 6, 5, 2, 13, 8, 0, 13, 9];
    let batch = 8usize;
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

    // --- Wide publish_batch_with: warm into StopsOnly, then verify steady & resized StopsOnly skip MaskWorkerPool ---
    let mut wide_seq = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut wide_par = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut seq_lanes: Vec<Box<MaskLane>> = (0..batch)
        .map(|_| MaskLane::new(&config, false, &[5], &[]).unwrap())
        .collect();
    let mut par_lanes: Vec<Box<MaskLane>> = (0..batch)
        .map(|_| MaskLane::new(&config, false, &[5], &[]).unwrap())
        .collect();
    let mut seq_plane = vec![0xAAAA_AAAAu32; batch * stride];
    let mut par_plane = vec![0xAAAA_AAAAu32; batch * stride];

    // Warm all 8 rows into ResidentRow::Words { stops_only: Some((4, ...)) }.
    let warm_drafts = [7u32, 0, 7];
    for r in 0..batch {
        wide_seq
            .state
            .publish_with(
                r,
                4,
                (r as i64, 1),
                &open_value,
                Some(&mut seq_lanes[r]),
                |_, _, out| {
                    out.extend_from_slice(&warm_drafts);
                    Ok(())
                },
                |off, _, w| {
                    seq_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    Ok(())
                },
            )
            .unwrap();
        wide_par
            .state
            .publish_with(
                r,
                4,
                (r as i64, 1),
                &open_value,
                Some(&mut par_lanes[r]),
                |_, _, out| {
                    out.extend_from_slice(&warm_drafts);
                    Ok(())
                },
                |off, _, w| {
                    par_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    Ok(())
                },
            )
            .unwrap();
    }
    assert!(wide_par.state.mask_pool.is_none());

    // Round A: steady StopsOnly(4) -> 0 uploads and mask_pool stays None.
    // Round B: resized StopsOnly(2) (stop at draft pos 1) -> exact inline resize parity and mask_pool stays None.
    // Round C: resized back to StopsOnly(4) -> exact inline resize parity and mask_pool stays None.
    for round_drafts in [[7u32, 0, 7], [7u32, 5, 7], [7u32, 0, 7]] {
        let mut seq_uploads = Vec::new();
        for (r, lane) in seq_lanes.iter_mut().enumerate() {
            wide_seq
                .state
                .publish_with(
                    r,
                    4,
                    (r as i64, 1),
                    &open_value,
                    Some(&mut **lane),
                    |_, _, out| {
                        out.extend_from_slice(&round_drafts);
                        Ok(())
                    },
                    |off, va, w| {
                        seq_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                        seq_uploads.push((off, va, w.to_vec()));
                        Ok(())
                    },
                )
                .unwrap();
        }
        let mut par_uploads = Vec::new();
        let mut flushes = 0usize;
        let mut rows: Vec<PublishRow<'_>> = par_lanes
            .iter_mut()
            .enumerate()
            .map(|(row, lane)| PublishRow {
                row,
                limit: 4,
                identity: (row as i64, 1),
                text: &open_value,
                lane: Some(&mut **lane),
            })
            .collect();
        wide_par
            .publish_batch_with(
                &mut rows,
                |_, _, out| {
                    out.extend_from_slice(&round_drafts);
                    Ok(())
                },
                |off, va, w| {
                    par_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    par_uploads.push((off, va, w.to_vec()));
                    Ok(())
                },
                || {
                    flushes += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(par_uploads, seq_uploads);
        assert_eq!(par_plane, seq_plane);
        assert_eq!(flushes, usize::from(!seq_uploads.is_empty()));
        assert!(
            wide_par.state.mask_pool.is_none(),
            "steady and resized StopsOnly waves must not wake MaskWorkerPool"
        );
    }

    // --- Narrow publish_narrow_batch_with_span: steady & resized StopsOnly skip MaskWorkerPool,
    //     while a 2-lane heavy DSML wave initializes MaskWorkerPool and matches serial ---
    let mut nar_seq = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut nar_par = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut owner_val = MaskLane::new(&config, false, &[5], &[]).unwrap();
    let val_snap = nar_seq
        .narrow_snapshot(0, 1, &open_value, &mut owner_val)
        .unwrap()
        .unwrap();
    let mut owner_dup = MaskLane::new(&config, false, &[5], &[]).unwrap();
    let dup_snap = nar_seq
        .narrow_snapshot(1, 1, &dup_header, &mut owner_dup)
        .unwrap()
        .unwrap();
    let cohort_stops: Vec<NarrowCohortSlot> = (0..batch)
        .map(|row| NarrowCohortSlot {
            lane_id: row as u64 + 1,
            owner_rank: row % 4,
            narrow_slot: row,
            desired_tokens: 4,
            width_one: false,
            mask: Some(Arc::clone(&val_snap)),
        })
        .collect();
    let mut nar_seq_plane = vec![0xBBBB_BBBBu32; batch * stride];
    let mut nar_par_plane = vec![0xBBBB_BBBBu32; batch * stride];
    // Warm both narrow states via single-row publish so mask_pool starts as None.
    for row in 0..batch {
        nar_seq
            .state
            .publish_ready_with(
                row,
                4,
                Some(ActiveLane::Shared(&val_snap)),
                |_, _, out| {
                    out.extend_from_slice(&warm_drafts);
                    Ok(())
                },
                |off, _, w| {
                    nar_seq_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    Ok(())
                },
            )
            .unwrap();
        nar_par
            .state
            .publish_ready_with(
                row,
                4,
                Some(ActiveLane::Shared(&val_snap)),
                |_, _, out| {
                    out.extend_from_slice(&warm_drafts);
                    Ok(())
                },
                |off, _, w| {
                    nar_par_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    Ok(())
                },
            )
            .unwrap();
    }
    struct PlaneSink<'a>(&'a mut [u32], Vec<(usize, u64, Vec<u32>)>, usize);
    impl MaskBatchSink for PlaneSink<'_> {
        fn stage_row(&mut self, off: usize, va: u64, words: &[u32]) -> Result<()> {
            self.0[off / 4..off / 4 + words.len()].copy_from_slice(words);
            self.1.push((off, va, words.to_vec()));
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            self.2 += 1;
            Ok(())
        }
    }
    for round_drafts in [[7u32, 0, 7], [7u32, 5, 7], [7u32, 0, 7]] {
        let mut seq_uploads = Vec::new();
        nar_seq
            .state
            .publish_narrow_with(
                &cohort_stops,
                batch,
                4,
                |_, _, out| {
                    out.extend_from_slice(&round_drafts);
                    Ok(())
                },
                |off, va, w| {
                    nar_seq_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    seq_uploads.push((off, va, w.to_vec()));
                    Ok(())
                },
            )
            .unwrap();
        let mut sink = PlaneSink(&mut nar_par_plane, Vec::new(), 0);
        nar_par
            .state
            .publish_narrow_batch_with_span(
                &cohort_stops,
                batch,
                4,
                |_, _, out| {
                    out.extend_from_slice(&round_drafts);
                    Ok(())
                },
                |_, words, raw| {
                    for i in 0..words {
                        raw.push(round_drafts[i % depth] as i32);
                    }
                    Ok(())
                },
                &mut sink,
            )
            .unwrap();
        assert_eq!(sink.1, seq_uploads);
        assert_eq!(nar_par_plane, nar_seq_plane);
        assert!(
            nar_par.state.mask_pool.is_none(),
            "narrow steady and resized StopsOnly waves must not wake MaskWorkerPool"
        );
    }

    // Mixed wave A: 6 StopsOnly resize rows + 2 heavy Written rows -> exact parity and
    // below PARALLEL_MASK_POOL_MIN_WORK so MaskWorkerPool stays None (inline execution).
    let mut mixed_cohort = cohort_stops.clone();
    mixed_cohort[2].mask = Some(Arc::clone(&dup_snap));
    mixed_cohort[5].mask = Some(Arc::clone(&dup_snap));
    let mixed_drafts = [7u32, 5, 7];
    let mut seq_uploads = Vec::new();
    nar_seq
        .state
        .publish_narrow_with(
            &mixed_cohort,
            batch,
            4,
            |_, _, out| {
                out.extend_from_slice(&mixed_drafts);
                Ok(())
            },
            |off, va, w| {
                nar_seq_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                seq_uploads.push((off, va, w.to_vec()));
                Ok(())
            },
        )
        .unwrap();
    let mut sink = PlaneSink(&mut nar_par_plane, Vec::new(), 0);
    nar_par
        .state
        .publish_narrow_batch_with_span(
            &mixed_cohort,
            batch,
            4,
            |_, _, out| {
                out.extend_from_slice(&mixed_drafts);
                Ok(())
            },
            |_, words, raw| {
                for i in 0..words {
                    raw.push(mixed_drafts[i % depth] as i32);
                }
                Ok(())
            },
            &mut sink,
        )
        .unwrap();
    assert_eq!(sink.1, seq_uploads);
    assert_eq!(nar_par_plane, nar_seq_plane);
    assert!(
        nar_par.state.mask_pool.is_none(),
        "mixed wave with <=4 heavy rows must run inline without waking MaskWorkerPool"
    );

    // Mixed wave B: 2 StopsOnly rows + 6 heavy Written rows (>= PARALLEL_MASK_POOL_MIN_WORK)
    // -> exact parity and MaskWorkerPool initialized for the 6 heavy rows.
    let mut heavy_cohort = cohort_stops.clone();
    for idx in [0, 1, 2, 4, 5, 7] {
        heavy_cohort[idx].mask = Some(Arc::clone(&dup_snap));
    }
    let heavy_drafts = [7u32, 0, 7];
    let mut seq_uploads = Vec::new();
    nar_seq
        .state
        .publish_narrow_with(
            &heavy_cohort,
            batch,
            4,
            |_, _, out| {
                out.extend_from_slice(&heavy_drafts);
                Ok(())
            },
            |off, va, w| {
                nar_seq_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                seq_uploads.push((off, va, w.to_vec()));
                Ok(())
            },
        )
        .unwrap();
    let mut sink = PlaneSink(&mut nar_par_plane, Vec::new(), 0);
    nar_par
        .state
        .publish_narrow_batch_with_span(
            &heavy_cohort,
            batch,
            4,
            |_, _, out| {
                out.extend_from_slice(&heavy_drafts);
                Ok(())
            },
            |_, words, raw| {
                for i in 0..words {
                    raw.push(heavy_drafts[i % depth] as i32);
                }
                Ok(())
            },
            &mut sink,
        )
        .unwrap();
    assert_eq!(sink.1, seq_uploads);
    assert_eq!(nar_par_plane, nar_seq_plane);
    assert!(
        nar_par.state.mask_pool.is_some(),
        "mixed wave with >=5 heavy rows must dispatch MaskWorkerPool"
    );
}

#[test]
fn inline_stop_resize_rolls_back_resident_shadow_on_stage_error() {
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
    let open_value: Vec<u32> = vec![0, 13, 4, 0, 13, 1, 0, 13, 6, 5];
    let layout = Layout {
        batch: 4,
        depth: 3,
        width: 4,
        words: 4,
        drafts_va: 4096,
        mask_va: 65536,
    };
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut lanes: Vec<Box<MaskLane>> = (0..4)
        .map(|_| MaskLane::new(&config, false, &[5], &[]).unwrap())
        .collect();
    for (r, lane) in lanes.iter_mut().enumerate() {
        masks
            .state
            .publish_with(
                r,
                4,
                (r as i64, 1),
                &open_value,
                Some(&mut **lane),
                |_, _, out| {
                    out.extend_from_slice(&[7, 0, 7]);
                    Ok(())
                },
                |_, _, _| Ok(()),
            )
            .unwrap();
    }
    let mut rows: Vec<PublishRow<'_>> = lanes
        .iter_mut()
        .enumerate()
        .map(|(row, lane)| PublishRow {
            row,
            limit: 4,
            identity: (row as i64, 1),
            text: &open_value,
            lane: Some(&mut **lane),
        })
        .collect();
    let mut staged = 0usize;
    let err = masks.publish_batch_with(
        &mut rows,
        |_, _, out| {
            out.extend_from_slice(&[7, 5, 7]);
            Ok(())
        },
        |_, _, _| {
            staged += 1;
            if staged == 2 {
                anyhow::bail!("injected stage error on second inline resize");
            }
            Ok(())
        },
        || Ok(()),
    );
    assert!(err.is_err());
    assert!(
        matches!(masks.state.resident[0], ResidentRow::Unknown)
            && matches!(masks.state.resident[1], ResidentRow::Unknown),
        "already-staged and failing inline-resized rows must roll back to Unknown"
    );
}

#[test]
fn dual_mode_width_one_admission_mask_arms_plain_and_relocated_lanes_without_weakening_forced_opener(
) {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    );
    let mut plain_cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    plain_cfg.declared_tools = Some(vec!["run".into()]);
    let mut open_cfg = plain_cfg.clone();
    open_cfg.starts_in_tool_calls = true;

    let layout = Layout {
        batch: 4,
        depth: 3,
        width: 4,
        words: 2,
        drafts_va: 4096,
        mask_va: 8192,
    };
    let mut attested = PackedMasks::for_boot_with_width_one(Some(layout), true, true, &tokenizer)
        .unwrap()
        .unwrap();
    let mut unattested =
        PackedMasks::for_boot_with_width_one(Some(layout), false, true, &tokenizer)
            .unwrap()
            .unwrap();

    let make_live = |slot: i64, cfg: Option<&ParserConfig>, has_mtp: bool, gen: i64| {
        let mut live = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        live.slot = slot;
        if let Some(cfg) = cfg {
            let mut native = crate::serve::native::NativeStream::new(cfg.clone(), "call_");
            native.mask = Some(MaskLane::new(cfg, false, &[5], &[]).unwrap());
            live.native = Some(native);
        }
        if has_mtp {
            let record = ember_core::mtp::Record {
                generation: gen,
                sequence: 1,
                consumed: 1,
                generated: 1,
                sampled: 5,
                status: 1,
                error: 0,
                emitted: 1,
                offered: 0,
                accepted: 0,
                copy_mask: 0,
                draft_cursor: 0,
                width: 1,
                tokens: vec![5],
            };
            live.mtp = Some(
                crate::mtp_serve::ServingLane::from_admission_record(
                    &record,
                    gen,
                    1,
                    5,
                    16,
                    64,
                    vec![5],
                    EosPolicy::default(),
                    32,
                    false,
                    false,
                )
                .unwrap(),
            );
        }
        live
    };

    // 1. Plain un-prefilled DSML lane (`NarrowJoin`): arms with AllOnes.
    let plain_join = make_live(3, Some(&plain_cfg), false, 11);
    assert_eq!(
        attested.dual_mode_width_one_admission_mask(&plain_join),
        Some(vec![u32::MAX; layout.words])
    );
    assert_eq!(
        unattested.dual_mode_width_one_admission_mask(&plain_join),
        None
    );

    // 2. Un-prefilled forced-opener DSML lane must NOT be armed with AllOnes
    // (stays in Wide mode via `mask_requires_wide` for `stage_prefill` overlay).
    let forced_opener = make_live(4, Some(&open_cfg), false, 12);
    assert_eq!(
        attested.dual_mode_width_one_admission_mask(&forced_opener),
        None
    );

    // 3. Mid-generation DSML lane relocated Wide -> Narrow (`CommitMirror`)
    // even while inside an open DSML frame MUST receive AllOnes (never a stale
    // constrained mask baked into `state.sampling_grammar_mask[slot]`).
    let mid_frame_relocated = make_live(5, Some(&open_cfg), true, 13);
    assert_eq!(
        attested.dual_mode_width_one_admission_mask(&mid_frame_relocated),
        Some(vec![u32::MAX; layout.words])
    );

    // 4. Non-DSML lane returns None.
    let non_dsml = make_live(6, None, true, 14);
    assert_eq!(attested.dual_mode_width_one_admission_mask(&non_dsml), None);

    // 5. `note_width_one_armed` records `(slot, generation)` only when attested,
    // making `width_one_ready_for` immediately true for that generation and false on bump.
    let ready_lane = make_live(3, Some(&plain_cfg), true, 11);
    assert!(!attested.width_one_ready_for(std::slice::from_ref(&ready_lane)));
    attested.note_width_one_armed(3, 11);
    assert!(attested.width_one_ready_for(std::slice::from_ref(&ready_lane)));
    let bumped_lane = make_live(3, Some(&plain_cfg), true, 12);
    assert!(!attested.width_one_ready_for(std::slice::from_ref(&bumped_lane)));

    unattested.note_width_one_armed(3, 11);
    assert!(!unattested.is_width_one_armed(3, 11));
}

#[test]
fn narrow_batch_parallel_skips_draft_reads_for_unconstrained_lanes_and_matches_serial() {
    let tokenizer = Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5,"hello":7}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false},{"id":8,"content":"</think>","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    );
    let mut auto_cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    auto_cfg.declared_tools = Some(vec!["run".into()]);
    let mut open_cfg = auto_cfg.clone();
    open_cfg.starts_in_tool_calls = true;
    const STOP: u32 = 5;

    let batch = PARALLEL_MASK_MIN_LANES.max(8);
    let layout = Layout {
        batch,
        depth: 3,
        width: 4,
        words: 1,
        drafts_va: 4096,
        mask_va: 8192,
    };
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();

    // Case 1: All `batch` narrow lanes are provably draft-independent (`limit == 2`
    // in prompt-opened reasoning without `<`, or `limit == 1` after `</think>`).
    // Both `read_span` prefetch and per-row `read` MUST be completely skipped in
    // `publish_narrow_batch_with_span` -> `publish_narrow_batch_parallel`.
    let mut all_unconstrained = Vec::with_capacity(batch);
    for row in 0..batch {
        let mut owner = MaskLane::new(&auto_cfg, true, &[STOP], &[]).unwrap();
        let (committed, desired_tokens): (&[u32], usize) = if row % 2 == 0 {
            (&[7u32], 2) // reasoning preamble, lt=false -> limit 2 unconstrained
        } else {
            (&[7u32, 8, 7], 1) // after </think>, limit 1 unconstrained
        };
        let snap = masks
            .narrow_snapshot(row as i64, 1, committed, &mut owner)
            .unwrap()
            .expect("active narrow mask");
        assert!(snap.is_unconditionally_unconstrained(desired_tokens));
        all_unconstrained.push(NarrowCohortSlot {
            lane_id: row as u64,
            owner_rank: 0,
            narrow_slot: row,
            desired_tokens,
            width_one: desired_tokens == 1,
            mask: Some(snap),
        });
    }

    struct CaptureSink {
        plane: Vec<u32>,
        mask_va: u64,
        staged: usize,
        flushes: usize,
    }
    impl MaskBatchSink for CaptureSink {
        fn stage_row(&mut self, offset: usize, va: u64, words: &[u32]) -> Result<()> {
            assert_eq!(va, self.mask_va + offset as u64);
            self.plane[offset / 4..offset / 4 + words.len()].copy_from_slice(words);
            self.staged += 1;
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }

    let mut sink = CaptureSink {
        plane: vec![0; batch * layout.width * layout.words],
        mask_va: layout.mask_va,
        staged: 0,
        flushes: 0,
    };
    masks
        .state
        .publish_narrow_batch_with_span(
            &all_unconstrained,
            batch,
            layout.width,
            |_, _, _| panic!("unconstrained narrow parallel batch must never read per-row drafts"),
            |_, _, _| panic!("unconstrained narrow parallel batch must never prefetch draft span"),
            &mut sink,
        )
        .unwrap();
    assert_eq!(sink.staged, batch);
    assert_eq!(sink.flushes, 1);
    assert!(sink.plane.iter().all(|&w| w == u32::MAX));

    // Repeat wave: already resident `AllOnes` -> 0 draft reads, 0 staged uploads, 0 flushes.
    sink.staged = 0;
    sink.flushes = 0;
    masks
        .state
        .publish_narrow_batch_with_span(
            &all_unconstrained,
            batch,
            layout.width,
            |_, _, _| panic!("repeat unconstrained narrow batch must never read drafts"),
            |_, _, _| panic!("repeat unconstrained narrow batch must never prefetch span"),
            &mut sink,
        )
        .unwrap();
    assert_eq!(sink.staged, 0);
    assert_eq!(sink.flushes, 0);

    // Case 2: Mixed parallel narrow cohort — rows 0..batch-2 are unconstrained
    // reasoning (`limit=2`), while rows batch-2..batch are open DSML calls (`limit=4`).
    // Prefetch span must start at `batch - 2` (only 2 rows, never reading rows 0..batch-2),
    // per-row `read` must never run, and output must match serial `publish_narrow_with`
    // bit-for-bit.
    let mut mixed = all_unconstrained;
    let committed_open = [0u32, 6, 1, 2, 6, 3];
    let drafts_open = [2i32, 6, 4];
    for (row, slot) in mixed.iter_mut().enumerate().skip(batch - 2) {
        let mut owner = MaskLane::new(&open_cfg, false, &[STOP], &[]).unwrap();
        let snap = masks
            .narrow_snapshot(row as i64, 2, &committed_open, &mut owner)
            .unwrap()
            .expect("open DSML narrow mask");
        assert!(!snap.is_unconditionally_unconstrained(4));
        slot.desired_tokens = 4;
        slot.width_one = false;
        slot.mask = Some(snap);
    }

    let mut parallel_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut serial_masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut parallel_sink = CaptureSink {
        plane: vec![0; batch * layout.width * layout.words],
        mask_va: layout.mask_va,
        staged: 0,
        flushes: 0,
    };
    let mut span_calls = Vec::new();
    parallel_masks
        .state
        .publish_narrow_batch_with_span(
            &mixed,
            batch,
            layout.width,
            |_, _, _| panic!("constrained rows covered by span must not issue per-row reads"),
            |va, words, out| {
                span_calls.push((va, words));
                assert_eq!(
                    va,
                    layout.drafts_va + ((batch - 2) * layout.depth * 4) as u64,
                    "draft span prefetch must exclude unconstrained leading rows"
                );
                assert_eq!(words, 2 * layout.depth);
                out.extend_from_slice(&drafts_open);
                out.extend_from_slice(&drafts_open);
                Ok(())
            },
            &mut parallel_sink,
        )
        .unwrap();
    assert_eq!(span_calls.len(), 1);

    let mut serial_plane = vec![0u32; batch * layout.width * layout.words];
    serial_masks
        .state
        .publish_narrow_with(
            &mixed,
            batch,
            layout.width,
            |va, count, ids| {
                assert!(
                    va >= layout.drafts_va + ((batch - 2) * layout.depth * 4) as u64,
                    "serial narrow path must also skip unconstrained rows"
                );
                assert_eq!(count, drafts_open.len());
                ids.extend(drafts_open.iter().map(|&d| d as u32));
                Ok(())
            },
            |offset, _, words| {
                serial_plane[offset / 4..offset / 4 + words.len()].copy_from_slice(words);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(parallel_sink.plane, serial_plane);
}
