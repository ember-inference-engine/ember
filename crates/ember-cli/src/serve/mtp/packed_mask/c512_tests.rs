//! C512 (128-lane) steady-state fast-exit, reusable scratch, and lock-free
//! work-stealing `MaskWorkerPool` parity tests for [`PackedMasks`].
use super::*;
use crate::dual_mode::live::NarrowCohortSlot;

fn test_dsml_tokenizer() -> Arc<ember_core::Tokenizer> {
    Arc::new(
        ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5,"y":7}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#
                .as_bytes(),
        )
        .unwrap(),
    )
}

fn test_dsml_config(starts_in_tool_calls: bool) -> ParserConfig {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.starts_in_tool_calls = starts_in_tool_calls;
    config.declared_tools = Some(vec!["run".into()]);
    config
}

struct PlaneSink<'a> {
    plane: &'a mut [u32],
    mask_va: u64,
    staged_words: usize,
    flushes: usize,
}

impl MaskBatchSink for PlaneSink<'_> {
    fn stage_row(&mut self, offset: usize, va: u64, words: &[u32]) -> Result<()> {
        assert_eq!(va, self.mask_va + offset as u64);
        let lo = offset / 4;
        self.plane[lo..lo + words.len()].copy_from_slice(words);
        self.staged_words += words.len();
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.flushes += 1;
        Ok(())
    }
}

#[test]
fn c512_128_lane_steady_noop_and_mixed_batches_match_serial() {
    let tokenizer = test_dsml_tokenizer();
    let prose_cfg = test_dsml_config(false);
    let tool_cfg = test_dsml_config(true);
    const BATCH: usize = 128;
    const DEPTH: usize = 7;
    const WIDTH: usize = 8;
    const STOP: u32 = 5;
    let layout = Layout {
        batch: BATCH,
        depth: DEPTH,
        width: WIDTH,
        words: 1,
        drafts_va: 0x1000,
        mask_va: 0x1_0000,
    };

    let mut serial = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    serial.state.mask_worker_limit = Some(1);
    let mut parallel = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    parallel.state.mask_worker_limit = Some(4);

    let mut serial_plane = vec![0u32; BATCH * WIDTH];
    let mut parallel_plane = vec![0u32; BATCH * WIDTH];

    let committed_prose: Vec<u32> = vec![7, 7];
    let committed_tool: Vec<u32> = vec![0, 6, 1, 2, 6, 3]; // inside open calls block
    let draft_prose = [7u32; DEPTH];
    let draft_tool = [2u32, 6, 4, 7, 7, 7, 7];

    let make_lanes = || -> Vec<Option<Box<MaskLane>>> {
        (0..BATCH)
            .map(|row| {
                // Cluster heavy tool-call rows at 0..24 and 96..112; rest prose.
                let cfg = if row < 24 || (96..112).contains(&row) {
                    &tool_cfg
                } else {
                    &prose_cfg
                };
                Some(MaskLane::new(cfg, false, &[STOP], &[]).unwrap())
            })
            .collect()
    };
    let mut serial_lanes = make_lanes();
    let mut parallel_lanes = make_lanes();

    let run_round = |masks: &mut PackedMasks,
                     lanes: &mut [Option<Box<MaskLane>>],
                     plane: &mut [u32],
                     limits: &[usize]|
     -> (usize, usize) {
        let mut rows: Vec<PublishRow<'_>> = lanes
            .iter_mut()
            .enumerate()
            .map(|(row, lane)| {
                let is_tool = row < 24 || (96..112).contains(&row);
                PublishRow {
                    row,
                    limit: limits[row],
                    identity: (row as i64, 1),
                    text: if is_tool {
                        &committed_tool
                    } else {
                        &committed_prose
                    },
                    lane: lane.as_deref_mut(),
                }
            })
            .collect();
        let mut sink = PlaneSink {
            plane,
            mask_va: layout.mask_va,
            staged_words: 0,
            flushes: 0,
        };
        let mut drafts_span = vec![0i32; BATCH * DEPTH];
        for row in 0..BATCH {
            let src = if row < 24 || (96..112).contains(&row) {
                &draft_tool
            } else {
                &draft_prose
            };
            for (d, &tok) in src.iter().enumerate() {
                drafts_span[row * DEPTH + d] = tok as i32;
            }
        }
        masks
            .state
            .publish_batch_with_span(
                &mut rows,
                |va, count, out| {
                    let row = ((va - layout.drafts_va) as usize) / (DEPTH * 4);
                    let lo = row * DEPTH;
                    for &w in &drafts_span[lo..lo + count] {
                        out.push(w as u32);
                    }
                    Ok(())
                },
                |va, count, out| {
                    let lo = ((va - layout.drafts_va) as usize) / 4;
                    out.extend_from_slice(&drafts_span[lo..lo + count]);
                    Ok(())
                },
                &mut sink,
            )
            .unwrap();
        (sink.staged_words, sink.flushes)
    };

    // Round 1: cold Unknown -> populated (clustered heavy rows exercise work-stealing).
    let limits_full = vec![WIDTH; BATCH];
    let s1 = run_round(
        &mut serial,
        &mut serial_lanes,
        &mut serial_plane,
        &limits_full,
    );
    let p1 = run_round(
        &mut parallel,
        &mut parallel_lanes,
        &mut parallel_plane,
        &limits_full,
    );
    assert_eq!(parallel_plane, serial_plane);
    assert_eq!(p1, s1);
    assert!(p1.0 > 0 && p1.1 == 1);

    // Round 2: identical 128-lane steady round (all prose rows NoOp; tool rows
    // recompute bit-identically with zero changes -> 0 staged words).
    let s2 = run_round(
        &mut serial,
        &mut serial_lanes,
        &mut serial_plane,
        &limits_full,
    );
    let p2 = run_round(
        &mut parallel,
        &mut parallel_lanes,
        &mut parallel_plane,
        &limits_full,
    );
    assert_eq!(parallel_plane, serial_plane);
    assert_eq!(p2, (0, 0));
    assert_eq!(s2, (0, 0));

    // Round 3: pure all-prose 128-lane wave hits the zero-work NoOp fast exit.
    let mut prose_only_serial: Vec<Option<Box<MaskLane>>> = (0..BATCH)
        .map(|_| Some(MaskLane::new(&prose_cfg, false, &[STOP], &[]).unwrap()))
        .collect();
    let mut prose_only_parallel: Vec<Option<Box<MaskLane>>> = (0..BATCH)
        .map(|_| Some(MaskLane::new(&prose_cfg, false, &[STOP], &[]).unwrap()))
        .collect();
    let mut prose_s_plane = vec![0u32; BATCH * WIDTH];
    let mut prose_p_plane = vec![0u32; BATCH * WIDTH];
    let mut prose_s = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    prose_s.state.mask_worker_limit = Some(1);
    let mut prose_p = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    prose_p.state.mask_worker_limit = Some(4);
    let run_prose = |masks: &mut PackedMasks,
                     lanes: &mut [Option<Box<MaskLane>>],
                     plane: &mut [u32],
                     limit: usize|
     -> (usize, usize) {
        let mut rows: Vec<PublishRow<'_>> = lanes
            .iter_mut()
            .enumerate()
            .map(|(row, lane)| PublishRow {
                row,
                limit,
                identity: (row as i64, 1),
                text: &committed_prose,
                lane: lane.as_deref_mut(),
            })
            .collect();
        let mut sink = PlaneSink {
            plane,
            mask_va: layout.mask_va,
            staged_words: 0,
            flushes: 0,
        };
        masks
            .state
            .publish_batch_with_span(
                &mut rows,
                |_, count, out| {
                    out.extend(std::iter::repeat_n(7u32, count));
                    Ok(())
                },
                |_, count, out| {
                    out.extend(std::iter::repeat_n(7i32, count));
                    Ok(())
                },
                &mut sink,
            )
            .unwrap();
        (sink.staged_words, sink.flushes)
    };
    let _ = run_prose(
        &mut prose_s,
        &mut prose_only_serial,
        &mut prose_s_plane,
        WIDTH,
    );
    let _ = run_prose(
        &mut prose_p,
        &mut prose_only_parallel,
        &mut prose_p_plane,
        WIDTH,
    );
    assert_eq!(prose_p_plane, prose_s_plane);
    // Steady second round: zero uploads, zero flushes, all neutral cleared.
    assert_eq!(
        run_prose(
            &mut prose_p,
            &mut prose_only_parallel,
            &mut prose_p_plane,
            WIDTH
        ),
        (0, 0)
    );
    assert!(prose_p.state.neutral.iter().all(|&n| !n));
    assert!(prose_p.state.parallel_active.capacity() >= BATCH);

    // Round 4: mixed limits (inline stop resize + work-stealing heavy rows + neutral).
    let limits_mixed: Vec<usize> = (0..BATCH).map(|r| 2 + (r % 7)).collect();
    serial_lanes[50] = None;
    parallel_lanes[50] = None;
    let s4 = run_round(
        &mut serial,
        &mut serial_lanes,
        &mut serial_plane,
        &limits_mixed,
    );
    let p4 = run_round(
        &mut parallel,
        &mut parallel_lanes,
        &mut parallel_plane,
        &limits_mixed,
    );
    assert_eq!(parallel_plane, serial_plane);
    assert_eq!(p4, s4);
}

#[test]
fn narrow_batch_parallel_work_stealing_and_noop_fast_exit_match_serial() {
    let tokenizer = test_dsml_tokenizer();
    let prose_cfg = test_dsml_config(false);
    let tool_cfg = test_dsml_config(true);
    const BATCH: usize = 32;
    const DEPTH: usize = 7;
    const WIDTH: usize = 8;
    const STOP: u32 = 5;
    let layout = Layout {
        batch: BATCH,
        depth: DEPTH,
        width: WIDTH,
        words: 1,
        drafts_va: 0x2000,
        mask_va: 0x2_0000,
    };

    let mut serial = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    serial.state.mask_worker_limit = Some(1);
    let mut parallel = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    parallel.state.mask_worker_limit = Some(4);

    let mut prose_owner = MaskLane::new(&prose_cfg, false, &[STOP], &[]).unwrap();
    let prose_snap = serial
        .narrow_snapshot(0, 1, &[7], &mut prose_owner)
        .unwrap()
        .unwrap();
    let mut tool_owner = MaskLane::new(&tool_cfg, false, &[STOP], &[]).unwrap();
    let tool_snap = serial
        .narrow_snapshot(1, 1, &[0, 6, 1, 2, 6, 3], &mut tool_owner)
        .unwrap()
        .unwrap();

    // All-prose cohort first -> warm then hit all-NoOp fast exit.
    let prose_cohort: Vec<NarrowCohortSlot> = (0..BATCH)
        .map(|row| NarrowCohortSlot {
            lane_id: row as u64,
            owner_rank: 0,
            narrow_slot: row,
            desired_tokens: WIDTH,
            width_one: false,
            mask: Some(Arc::clone(&prose_snap)),
        })
        .collect();
    let mut s_plane = vec![0u32; BATCH * WIDTH];
    let mut p_plane = vec![0u32; BATCH * WIDTH];
    for round in 0..2 {
        let mut s_sink = PlaneSink {
            plane: &mut s_plane,
            mask_va: layout.mask_va,
            staged_words: 0,
            flushes: 0,
        };
        let mut p_sink = PlaneSink {
            plane: &mut p_plane,
            mask_va: layout.mask_va,
            staged_words: 0,
            flushes: 0,
        };
        for (m, sink) in [(&mut serial, &mut s_sink), (&mut parallel, &mut p_sink)] {
            m.state
                .publish_narrow_batch_with_span(
                    &prose_cohort,
                    BATCH,
                    WIDTH,
                    |_, count, out| {
                        out.extend(std::iter::repeat_n(7u32, count));
                        Ok(())
                    },
                    |_, count, out| {
                        out.extend(std::iter::repeat_n(7i32, count));
                        Ok(())
                    },
                    sink,
                )
                .unwrap();
        }
        let p_stats = (p_sink.staged_words, p_sink.flushes);
        let _ = s_sink;
        assert_eq!(p_plane, s_plane);
        if round == 1 {
            assert_eq!(p_stats, (0, 0));
        }
    }

    // Mixed cohort: clustered heavy tool rows at 0..10, prose at 10..28, plain/padded tail 28..32.
    let mixed_cohort: Vec<NarrowCohortSlot> = (0..30)
        .map(|row| NarrowCohortSlot {
            lane_id: row as u64,
            owner_rank: 0,
            narrow_slot: row,
            desired_tokens: if row < 10 { WIDTH } else { 4 },
            width_one: false,
            mask: if row < 10 {
                Some(Arc::clone(&tool_snap))
            } else if row < 28 {
                Some(Arc::clone(&prose_snap))
            } else {
                None
            },
        })
        .collect();
    let draft_tool = [2i32, 6, 4, 7, 7, 7, 7];
    let mut span = vec![7i32; BATCH * DEPTH];
    for row in 0..10 {
        span[row * DEPTH..(row + 1) * DEPTH].copy_from_slice(&draft_tool);
    }
    let mut s_sink = PlaneSink {
        plane: &mut s_plane,
        mask_va: layout.mask_va,
        staged_words: 0,
        flushes: 0,
    };
    let mut p_sink = PlaneSink {
        plane: &mut p_plane,
        mask_va: layout.mask_va,
        staged_words: 0,
        flushes: 0,
    };
    for (m, sink) in [(&mut serial, &mut s_sink), (&mut parallel, &mut p_sink)] {
        m.state
            .publish_narrow_batch_with_span(
                &mixed_cohort,
                BATCH,
                WIDTH,
                |va, count, out| {
                    let lo = ((va - layout.drafts_va) as usize) / 4;
                    out.extend(span[lo..lo + count].iter().map(|&w| w as u32));
                    Ok(())
                },
                |va, count, out| {
                    let lo = ((va - layout.drafts_va) as usize) / 4;
                    out.extend_from_slice(&span[lo..lo + count]);
                    Ok(())
                },
                sink,
            )
            .unwrap();
    }
    let p_stats = (p_sink.staged_words, p_sink.flushes);
    let s_stats = (s_sink.staged_words, s_sink.flushes);
    assert_eq!(p_plane, s_plane);
    assert_eq!(p_stats, s_stats);
}
