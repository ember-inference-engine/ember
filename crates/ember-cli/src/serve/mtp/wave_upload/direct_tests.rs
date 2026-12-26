use super::*;
#[cfg(not(feature = "cuda"))]
use crate::contract_stage::speculative_state_slot;
#[cfg(not(feature = "cuda"))]
use ember_core::stage::Sampling;
#[cfg(not(feature = "cuda"))]
use std::collections::BTreeMap;

#[test]
fn eq_le_i32s_matches_scalar_across_all_lengths_and_positions() {
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
        let vals: Vec<i32> = (0..len).map(|i| (i as i32) * 17 - 12345).collect();
        let mut bytes = Vec::with_capacity(len * 4);
        append_le_i32s(&mut bytes, &vals);
        assert!(eq_le_i32s(&bytes, &vals), "len={len}");
        assert!(!eq_le_i32s(&bytes, &vals[..len.saturating_sub(1)]) || len == 0);
        for idx in [0usize, len / 2, 7, 8, len.saturating_sub(1)] {
            if idx >= len {
                continue;
            }
            let mut mutated = bytes.clone();
            mutated[idx * 4] ^= 0x01;
            assert!(!eq_le_i32s(&mutated, &vals), "len={len} idx={idx}");
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn pack_speculative_wave_compiled_matches_frame_vram_across_growth_inflight_and_holes() {
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = ember_core::Metadata::parse(
        include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .directory()
    .unwrap();
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let sampling = Sampling::default();

    let slots = [5i64, 1, 7, 2];
    let mut pages: Vec<Vec<i32>> = vec![
        vec![10, 11, 12, 13, 14, 15, 16, 17, 18],
        vec![20, 21, 22],
        vec![30],
        vec![40, 41, 42, 43, 44, 45, 46, 47],
    ];

    let apply_frame = |img: &mut BTreeMap<u64, u8>, frame: &ember_core::Frame| {
        for w in frame.writes.iter().filter(|w| w.launch == 0) {
            let va = crate::session::staging_va(w, &plan, &dir).unwrap();
            match w.data.as_deref() {
                Some(bytes) => {
                    for (i, &b) in bytes.iter().enumerate() {
                        img.insert(va + i as u64, b);
                    }
                }
                None => {
                    for i in 0..w.len {
                        img.insert(va + i as u64, 0);
                    }
                }
            }
        }
    };
    let apply_wave = |img: &mut BTreeMap<u64, u8>, wave: &WaveUpload| {
        let arena = wave.arena.as_ref().unwrap();
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
        }
    };

    let mut ref_vram = BTreeMap::new();
    let mut got_vram = BTreeMap::new();
    let mut resident = WaveResident::new(true);
    let mut active = WaveUpload::default();
    let mut spare = WaveUpload::default();

    // Rounds:
    // 0: cold boundary pack (permuted slots with holes)
    // 1: steady window pre-pack (`include_in_flight = true`, CommittedCursor)
    // 2: page-table append on lanes 0 & 2 -> queues PendingResidentOp::Append
    // 3: steady window pre-pack WHILE Append is still in flight (EffectiveSpanCursor)
    // 4: second consecutive page append on lane 0 WHILE Append is in flight
    // 5: interior page mutation on lane 1 (general diff fallback -> Patch)
    for round in 0..6i64 {
        match round {
            2 => {
                pages[0].push(19);
                pages[2].push(31);
            }
            4 => {
                pages[0].push(20);
            }
            5 => {
                pages[1][1] = 999;
            }
            _ => {}
        }
        let lanes: Vec<crate::contract_stage::SpecStageLane<'_>> = (0..slots.len())
            .map(|row| crate::contract_stage::SpecStageLane {
                row,
                slot: slots[row],
                state_slot: speculative_state_slot(slots[row], 8),
                generation: 1,
                consumed: round * 4,
                length: 8,
                pending: -1,
                pages: &pages[row],
                seed: row as u64,
                top_k: -1,
                eos_count: 0,
            })
            .collect();
        let seq = 100 + round;
        let wave = SpecWaveInputs {
            graph: GRAPH,
            lanes: &lanes,
            seq,
            budget: 64,
            sampling: &sampling,
            execution_rows: 8,
        };
        let (ref_frame, ref_report) = crate::contract_stage::speculative_batch(
            &pkg,
            &plan,
            GRAPH,
            &lanes,
            seq,
            64,
            &sampling,
            &[],
            8,
        )
        .unwrap();
        apply_frame(&mut ref_vram, &ref_frame);

        let include_in_flight = round > 0;
        let uploader = if include_in_flight {
            &mut spare
        } else {
            &mut active
        };
        let got_report = uploader
            .pack_speculative_wave_compiled(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                &wave,
                &[],
                &resident,
                include_in_flight,
            )
            .unwrap()
            .expect("direct compiled pack must succeed");
        assert_eq!(got_report.graph, ref_report.graph);
        assert_eq!(got_report.frame, ref_report.frame);
        assert_eq!(got_report.sequence, ref_report.sequence);
        assert_eq!(got_report.pending_input, ref_report.pending_input);
        assert_eq!(got_report.bytes, ref_report.bytes);
        assert!(got_report.skipped.is_empty());

        if round == 2 {
            assert!(
                uploader.pending_resident.iter().any(
                    |op| matches!(op, PendingResidentOp::Append { tail, .. } if tail.len() == 4)
                ),
                "page-table +1 growth must emit PendingResidentOp::Append"
            );
        }

        if include_in_flight {
            resident.commit_synced();
            active.synced();
            std::mem::swap(&mut active, &mut spare);
        }
        apply_wave(&mut got_vram, &active);
        assert_eq!(got_vram, ref_vram, "VRAM diverged at round {round}");
        resident.set_in_flight_drain(&mut active.pending_resident);
        active.unsynced = true;
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn direct_compiled_single_round_matches_speculative_round_across_pipelined_ring_and_fence() {
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = ember_core::Metadata::parse(
        include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .directory()
    .unwrap();
    let contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == GRAPH)
        .expect("graph contract");
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    assert!(compiled.direct_single_round_exact());

    let apply_frame = |img: &mut BTreeMap<u64, u8>, frame: &ember_core::Frame| {
        for w in frame.writes.iter().filter(|w| w.launch == 0) {
            let va = crate::session::staging_va(w, &plan, &dir).unwrap();
            match w.data.as_deref() {
                Some(bytes) => {
                    for (i, &b) in bytes.iter().enumerate() {
                        img.insert(va + i as u64, b);
                    }
                }
                None => {
                    for i in 0..w.len {
                        img.insert(va + i as u64, 0);
                    }
                }
            }
        }
    };
    let apply_wave = |img: &mut BTreeMap<u64, u8>, wave: &WaveUpload| {
        let arena = wave.arena.as_ref().unwrap();
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
        }
    };

    let sampling = Sampling::default();
    let mut active = WaveUpload::default();
    let mut ring = [WaveUpload::default(), WaveUpload::default()];
    let mut resident = WaveResident::new(true);
    let mut ref_vram: BTreeMap<u64, u8> = BTreeMap::new();
    let mut got_vram: BTreeMap<u64, u8> = BTreeMap::new();
    let mut pages = vec![10i32, 11, 12, 13];
    let slot = 2i64;

    // Round 0 (`during_flight = false`): cold active upload populates masks & page table.
    let lane0 = crate::contract_stage::SpecStageLane {
        row: 0,
        slot,
        state_slot: speculative_state_slot(slot, 8),
        generation: 1,
        consumed: 0,
        length: 8,
        pending: -1,
        pages: &pages,
        seed: sampling.seed,
        top_k: sampling.top_k,
        eos_count: 0,
    };
    let (ref0, rep0) = crate::contract_stage::speculative_round(
        &pkg,
        &plan,
        GRAPH,
        lane0,
        100,
        64,
        &sampling,
        &[],
        8,
    )
    .unwrap();
    apply_frame(&mut ref_vram, &ref0);
    let got0 = active
        .pack_speculative_round_compiled(
            &compiled,
            contract,
            spec,
            &pkg,
            &plan,
            GRAPH,
            lane0,
            100,
            64,
            &sampling,
            &[],
            8,
            &resident,
            false,
        )
        .unwrap()
        .expect("round 0 direct pack");
    assert_eq!(got0.frame, rep0.frame);
    assert_eq!(got0.sequence, rep0.sequence);
    assert_eq!(got0.bytes, rep0.bytes);
    let cold_bytes = active.counts().staged_bytes;
    assert!(
        cold_bytes > 10_000,
        "cold round uploads full grammar mask ({cold_bytes} B)"
    );
    apply_wave(&mut got_vram, &active);
    assert_eq!(got_vram, ref_vram, "round 0 VRAM mismatch");
    resident.set_in_flight_drain(&mut active.pending_resident);
    active.unsynced = true;

    // Rounds 1..=6 (`during_flight = true`): alternate across the 2-slot ring,
    // including steady rounds, back-to-back page-table growth (+1 page on rounds 2 & 3),
    // and a fenced invalidation between rounds 4 & 5.
    let mut ring_idx = 0usize;
    for round in 1..=6i64 {
        if round == 2 || round == 3 {
            pages.push(100 + round as i32);
        }
        if round == 5 {
            // Simulate a fenced/abandoned successor invalidating resident state
            // followed by a fresh cold `during_flight = false` round.
            resident.invalidate();
            active.synced();
        }
        let during_flight = round != 5;
        let seq = 100 + round;
        let lane = crate::contract_stage::SpecStageLane {
            row: 0,
            slot,
            state_slot: speculative_state_slot(slot, 8),
            generation: 1,
            consumed: round * 4,
            length: 8,
            pending: -1,
            pages: &pages,
            seed: sampling.seed,
            top_k: sampling.top_k,
            eos_count: 0,
        };
        let (ref_frame, ref_report) = crate::contract_stage::speculative_round(
            &pkg,
            &plan,
            GRAPH,
            lane,
            seq,
            64,
            &sampling,
            &[],
            8,
        )
        .unwrap();
        apply_frame(&mut ref_vram, &ref_frame);

        if during_flight {
            let uploader = &mut ring[ring_idx];
            uploader.synced();
            let got = uploader
                .pack_speculative_round_compiled(
                    &compiled,
                    contract,
                    spec,
                    &pkg,
                    &plan,
                    GRAPH,
                    lane,
                    seq,
                    64,
                    &sampling,
                    &[],
                    8,
                    &resident,
                    true,
                )
                .unwrap()
                .expect("pipelined direct pack");
            assert_eq!(got.bytes, ref_report.bytes);
            assert_eq!(got.frame, ref_report.frame);
            assert_eq!(got.sequence, ref_report.sequence);
            let delta_bytes = uploader.counts().staged_bytes;
            assert!(
                delta_bytes < 512,
                "steady/append pipelined C1 round {round} staged {delta_bytes} B, expected < 512 B"
            );
            if round == 2 || round == 3 {
                assert!(
                    uploader.pending_resident.iter().any(|op| {
                        matches!(op, PendingResidentOp::Append { tail, .. } if tail.len() == 4)
                    }),
                    "chained page append on round {round} must emit 4-byte Append"
                );
            }
            let mut staged_ops = uploader.take_pending_resident();
            uploader.unsynced = true;
            // Previous round finishes on GPU -> commit previous, then apply & promote successor.
            resident.commit_synced();
            if round == 1 {
                active.synced();
            }
            apply_wave(&mut got_vram, uploader);
            assert_eq!(got_vram, ref_vram, "pipelined round {round} VRAM mismatch");
            resident.set_in_flight_drain(&mut staged_ops);
            ring_idx = 1 - ring_idx;
        } else {
            let got = active
                .pack_speculative_round_compiled(
                    &compiled,
                    contract,
                    spec,
                    &pkg,
                    &plan,
                    GRAPH,
                    lane,
                    seq,
                    64,
                    &sampling,
                    &[],
                    8,
                    &resident,
                    false,
                )
                .unwrap()
                .expect("post-fence cold direct pack");
            assert_eq!(got.bytes, ref_report.bytes);
            assert!(active.counts().staged_bytes > 10_000);
            apply_wave(&mut got_vram, &active);
            assert_eq!(got_vram, ref_vram, "post-fence round {round} VRAM mismatch");
            resident.set_in_flight_drain(&mut active.pending_resident);
            active.unsynced = true;
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn direct_compiled_single_round_returns_none_when_contract_is_not_single_round_exact() {
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, mut plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    // Oversized scalar `live_rows` (capacity > width) diverges between single-request
    // and batched staging -> `direct_single_round_exact` must return false and
    // `pack_speculative_round_compiled` must return `Ok(None)`.
    plan.buffers
        .iter_mut()
        .find(|b| b.name == "live_rows")
        .unwrap()
        .capacity = 16;
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    assert!(!compiled.direct_single_round_exact());

    let sampling = Sampling::default();
    let pages = [1i32, 2];
    let lane = crate::contract_stage::SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: speculative_state_slot(0, 8),
        generation: 1,
        consumed: 0,
        length: 8,
        pending: -1,
        pages: &pages,
        seed: sampling.seed,
        top_k: sampling.top_k,
        eos_count: 0,
    };
    let mut upload = WaveUpload::default();
    let resident = WaveResident::new(true);
    let res = upload
        .pack_speculative_round_compiled(
            &compiled,
            contract,
            spec,
            &pkg,
            &plan,
            GRAPH,
            lane,
            1,
            64,
            &sampling,
            &[],
            8,
            &resident,
            false,
        )
        .unwrap();
    assert!(res.is_none());
}

#[cfg(not(feature = "cuda"))]
#[test]
fn pack_speculative_wave_compiled_stages_split_proposal_matching_frame() {
    for (graph, slots) in [
        ("packed-proposal1x8-drafts7", &[0i64][..]),
        ("packed-proposal4x8-drafts7", &[2i64, 0, 3, 1][..]),
    ] {
        let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[graph]);
        let dir = ember_core::Metadata::parse(
            include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
            u64::MAX,
        )
        .unwrap()
        .directory()
        .unwrap();
        let contract = pkg.model.graphs.iter().find(|g| g.name == graph).unwrap();
        let (_, spec) = ember_core::mtp::SpecGraph::from_any_name(graph)
            .expect("split proposal parses via SpecGraph::from_any_name");
        let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
        assert!(compiled.device_prefix());
        let sampling = Sampling::default();

        let mut pages: Vec<Vec<i32>> = slots
            .iter()
            .enumerate()
            .map(|(i, _)| vec![10 + i as i32 * 4, 11 + i as i32 * 4])
            .collect();
        let mut ref_vram = BTreeMap::new();
        let mut got_vram = BTreeMap::new();
        let mut resident = WaveResident::new(true);
        let mut active = WaveUpload::default();

        for round in 0..3i64 {
            if round == 2 {
                pages[0].push(99);
            }
            let lanes: Vec<crate::contract_stage::SpecStageLane<'_>> = slots
                .iter()
                .enumerate()
                .map(|(row, &slot)| crate::contract_stage::SpecStageLane {
                    row,
                    slot,
                    state_slot: speculative_state_slot(slot, 8),
                    generation: 1,
                    consumed: round * 4,
                    length: 8,
                    pending: -1,
                    pages: &pages[row],
                    seed: row as u64,
                    top_k: -1,
                    eos_count: 0,
                })
                .collect();
            let seq = 50 + round;
            let wave = SpecWaveInputs {
                graph,
                lanes: &lanes,
                seq,
                budget: 64,
                sampling: &sampling,
                execution_rows: 8,
            };
            let (ref_frame, ref_report) = crate::contract_stage::speculative_batch(
                &pkg,
                &plan,
                graph,
                &lanes,
                seq,
                64,
                &sampling,
                &[],
                8,
            )
            .unwrap_or_else(|err| panic!("{graph} round {round}: {err:#}"));
            for w in ref_frame.writes.iter().filter(|w| w.launch == 0) {
                let va = crate::session::staging_va(w, &plan, &dir).unwrap();
                match w.data.as_deref() {
                    Some(bytes) => {
                        for (i, &b) in bytes.iter().enumerate() {
                            ref_vram.insert(va + i as u64, b);
                        }
                    }
                    None => {
                        for i in 0..w.len {
                            ref_vram.insert(va + i as u64, 0);
                        }
                    }
                }
            }
            let got_report = active
                .pack_speculative_wave_compiled(
                    &compiled,
                    contract,
                    spec,
                    &pkg,
                    &plan,
                    &wave,
                    &[],
                    &resident,
                    false,
                )
                .unwrap_or_else(|err| panic!("{graph} direct pack round {round}: {err:#}"))
                .expect("split proposal must take direct compiled pack");
            assert_eq!(got_report.graph, ref_report.graph);
            assert_eq!(got_report.bytes, ref_report.bytes);
            assert_eq!(got_report.frame, ref_report.frame);
            let arena = active.arena.as_ref().unwrap();
            for &(va, off, len) in &active.copies {
                for (i, &b) in arena.get(off, len).iter().enumerate() {
                    got_vram.insert(va + i as u64, b);
                }
            }
            assert_eq!(
                got_vram, ref_vram,
                "{graph} round {round} direct-packed VRAM must match speculative_batch"
            );
            resident.set_in_flight_drain(&mut active.pending_resident);
            active.unsynced = true;
            active.synced();
            resident.commit_synced();
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn single_pass_direct_pack_handles_mid_round_arena_spill_and_inline_deltas() {
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = ember_core::Metadata::parse(
        include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .directory()
    .unwrap();
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let sampling = Sampling::default();

    // Pre-seed `WaveUpload` with a tiny 256 B arena so round 1 starts in
    // single-pass direct mode, writes a prefix directly into the arena,
    // and spills mid-round into `direct_bytes` / `direct_pieces` before
    // growing the arena.
    let mut active = WaveUpload::default();
    active.arena = Some(RoundUploadArena::new(256).unwrap());
    let mut resident = WaveResident::new(true);
    let mut ref_vram = BTreeMap::<u64, u8>::new();
    let mut got_vram = BTreeMap::<u64, u8>::new();

    let mut pages = [vec![1, 2, 3, 4], vec![10, 11, 12, 13]];
    for round in 0..3i64 {
        if round == 1 {
            // +2 pages (8 B) -> inline DeltaBytes::Inline
            pages[0].extend_from_slice(&[5, 6]);
        } else if round == 2 {
            // +10 pages (40 B > 32 B) -> heap DeltaBytes::Heap
            pages[1].extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]);
        }
        let lanes: Vec<crate::contract_stage::SpecStageLane<'_>> = [0i64, 3]
            .iter()
            .enumerate()
            .map(|(row, &slot)| crate::contract_stage::SpecStageLane {
                row,
                slot,
                state_slot: speculative_state_slot(slot, 8),
                generation: 1,
                consumed: 32 + round * 4,
                length: 8,
                pending: -1,
                pages: &pages[row],
                seed: row as u64,
                top_k: -1,
                eos_count: 0,
            })
            .collect();
        let seq = 100 + round;
        let wave = SpecWaveInputs {
            graph: GRAPH,
            lanes: &lanes,
            seq,
            budget: 64,
            sampling: &sampling,
            execution_rows: 8,
        };
        let (ref_frame, _) = crate::contract_stage::speculative_batch(
            &pkg,
            &plan,
            GRAPH,
            &lanes,
            seq,
            64,
            &sampling,
            &[],
            8,
        )
        .unwrap();
        for w in ref_frame.writes.iter().filter(|w| w.launch == 0) {
            let va = crate::session::staging_va(w, &plan, &dir).unwrap();
            match w.data.as_deref() {
                Some(bytes) => {
                    for (i, &b) in bytes.iter().enumerate() {
                        ref_vram.insert(va + i as u64, b);
                    }
                }
                None => {
                    for i in 0..w.len {
                        ref_vram.insert(va + i as u64, 0);
                    }
                }
            }
        }
        let got = active
            .pack_speculative_wave_compiled(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                &wave,
                &[],
                &resident,
                false,
            )
            .unwrap()
            .expect("must take direct path");
        assert!(got.bytes > 0);
        if round == 1 {
            assert!(active.pending_resident.iter().any(|op| matches!(
                op,
                PendingResidentOp::Append {
                    tail: DeltaBytes::Inline { len: 8, .. },
                    ..
                }
            )));
        } else if round == 2 {
            assert!(active.pending_resident.iter().any(|op| matches!(
                op,
                PendingResidentOp::Append {
                    tail: DeltaBytes::Heap(v),
                    ..
                } if v.len() == 40
            )));
        }
        let arena = active.arena.as_ref().unwrap();
        for &(va, off, len) in &active.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                got_vram.insert(va + i as u64, b);
            }
        }
        assert_eq!(got_vram, ref_vram, "round {round} VRAM mismatch");
        resident.set_in_flight_drain(&mut active.pending_resident);
        active.unsynced = true;
        active.synced();
        resident.commit_synced();
    }
}

#[test]
fn committed_mask_cache_tracks_commits_invalidations_and_in_flight_overlays() {
    let base_va = 0x7f00_0000_0000u64;
    let row_bytes = 16_160usize; // DSV41 vocab=129,280 -> 16,160 B/slot
    let rb = row_bytes as u64;

    for slots in [64u64, 512u64] {
        let brute_force =
            |res: &WaveResident, include_in_flight: bool| -> ember_core::stage_contract::SlotMask {
                let mut m = ember_core::stage_contract::SlotMask::EMPTY;
                for s in 0..slots {
                    if matches!(
                        res.effective_view(base_va + s * rb, include_in_flight),
                        Some(EffectiveRef::Value(ResidentValue::AllOnes(len))) if *len >= row_bytes
                    ) {
                        m.set(s as usize);
                    }
                }
                m
            };
        let check = |res: &WaveResident, label: &str| {
            for inc in [false, true] {
                assert_eq!(
                    res.all_ones_mask_for_table(base_va, row_bytes, slots, inc),
                    brute_force(res, inc),
                    "{label} slots={slots} include_in_flight={inc}"
                );
            }
        };

        let mut res = WaveResident::new(true);
        check(&res, "empty");

        // Commit even slots as AllOnes(row_bytes) and odd slots as Bytes or short AllOnes.
        let mut ops = Vec::new();
        for s in 0..slots {
            let va = base_va + s * rb;
            if s % 2 == 0 {
                ops.push(PendingResidentOp::Set(
                    va,
                    ResidentValue::AllOnes(row_bytes),
                ));
            } else if s % 4 == 1 {
                ops.push(PendingResidentOp::Set(
                    va,
                    ResidentValue::Bytes(vec![0xff; row_bytes]),
                ));
            } else {
                ops.push(PendingResidentOp::Set(
                    va,
                    ResidentValue::AllOnes(row_bytes - 1),
                ));
            }
        }
        res.set_in_flight_drain(&mut ops);
        check(&res, "first_in_flight");
        res.commit_synced();
        check(&res, "after_first_commit");
        // Second call hits the populated `committed_mask_cache`.
        check(&res, "after_first_commit_cached");

        // In-flight overlay: promote odd slot -> AllOnes, clear slot 0, overwrite slot 2 -> Bytes,
        // plus an out-of-table VA beyond `slots`.
        ops.push(PendingResidentOp::Set(
            base_va + rb,
            ResidentValue::AllOnes(row_bytes),
        ));
        ops.push(PendingResidentOp::ClearOverlap(base_va, row_bytes));
        ops.push(PendingResidentOp::Set(
            base_va + 2 * rb,
            ResidentValue::Bytes(vec![1u8; row_bytes]),
        ));
        if slots > 64 {
            ops.push(PendingResidentOp::Set(
                base_va + 511 * rb,
                ResidentValue::AllOnes(row_bytes),
            ));
            ops.push(PendingResidentOp::ClearOverlap(
                base_va + 256 * rb,
                row_bytes,
            ));
        }
        ops.push(PendingResidentOp::Set(
            base_va + (slots + 36) * rb,
            ResidentValue::AllOnes(row_bytes),
        ));
        res.set_in_flight_drain(&mut ops);
        check(&res, "second_in_flight");
        res.commit_synced();
        check(&res, "after_second_commit");

        // Surgical `invalidate_spans` removes slots 4..8 (and 258..262 on wide tables).
        res.invalidate_spans(&[(base_va + 4 * rb, 0, row_bytes * 4)]);
        if slots > 64 {
            res.invalidate_spans(&[(base_va + 258 * rb, 0, row_bytes * 4)]);
        }
        check(&res, "after_invalidate_spans");

        // Full invalidation clears cache and entries.
        res.invalidate_for_dense();
        check(&res, "after_invalidate_for_dense");
    }
}

#[test]
fn effective_span_cursor_matches_lookup_disjoint_view_across_in_flight_overlays() {
    let mut res = WaveResident::new(true);
    let mut ops = vec![
        PendingResidentOp::Set(0x1000, ResidentValue::AllOnes(64)),
        PendingResidentOp::Set(0x2000, ResidentValue::Bytes(vec![1, 2, 3, 4, 5, 6, 7, 8])),
        PendingResidentOp::Set(0x3000, ResidentValue::Bytes(vec![10, 20, 30, 40])),
        PendingResidentOp::Set(0x4000, ResidentValue::Bytes(vec![7; 32])),
    ];
    res.set_in_flight_drain(&mut ops);
    res.commit_synced();

    // Overlay Patch (0x2000), Append (0x3000), Clear (0x4000), and new Full (0x5000).
    let mut ops2 = vec![
        PendingResidentOp::Patch {
            va: 0x2000,
            full_len: 8,
            offset: 2,
            bytes: DeltaBytes::from_slice(&[99, 100]),
        },
        PendingResidentOp::Append {
            va: 0x3000,
            prev_len: 4,
            tail: DeltaBytes::from_slice(&[50, 60, 70, 80]),
        },
        PendingResidentOp::ClearOverlap(0x4000, 32),
        PendingResidentOp::Set(0x5000, ResidentValue::AllOnes(128)),
    ];
    res.set_in_flight_drain(&mut ops2);

    let queries = [
        (0x0800u64, 16usize),
        (0x1000, 64),
        (0x1020, 16),
        (0x2000, 8),
        (0x3000, 8),
        (0x4000, 32),
        (0x5000, 128),
        (0x6000, 32),
    ];
    let summarize = |view: LookupView<'_>| -> String {
        match view {
            LookupView::Absent => "Absent".to_string(),
            LookupView::OtherOverlap => "OtherOverlap".to_string(),
            LookupView::Present(EffectiveRef::Value(v)) => format!("Val({v:?})"),
            LookupView::Present(EffectiveRef::Patched {
                base,
                offset,
                patch,
            }) => format!("Patched({base:?},{offset},{patch:?})"),
            LookupView::Present(EffectiveRef::PatchedPaddedOnes {
                prefix,
                total_len,
                offset,
                patch,
            }) => format!("PatchedPaddedOnes({prefix:?},{total_len},{offset},{patch:?})"),
            LookupView::Present(EffectiveRef::Appended { base, tail }) => {
                format!("Appended({base:?},{tail:?})")
            }
        }
    };
    let mut cursor = EffectiveSpanCursor::new(&res);
    for &(va, len) in &queries {
        let got = summarize(cursor.lookup(va, len));
        let want = summarize(res.lookup_disjoint_view(va, len, true));
        assert_eq!(got, want, "va={va:#x} len={len}");
    }
}

#[test]
fn le_i32_fast_paths_match_scalar_bytes_across_sizes() {
    for len in [0usize, 1, 3, 7, 8, 9, 31, 32, 64, 65, 257, 1024] {
        let vals: Vec<i32> = (0..len)
            .map(|i| (i as i32).wrapping_mul(1_103_515_245) ^ -0x1234_5678)
            .collect();
        let expected: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut scratch = Vec::new();
        let data = page_table_bytes(&vals, &mut scratch);
        assert_eq!(data, expected);
        #[cfg(target_endian = "little")]
        {
            assert_eq!(data.as_ptr(), vals.as_ptr().cast::<u8>());
            assert_eq!(scratch.capacity(), 0);
        }
        assert!(eq_le_i32s(&expected, &vals));
        let delta = DeltaBytes::from_le_i32s(&vals);
        assert_eq!(delta.as_slice(), expected.as_slice());

        let mut appended = vec![0xabu8; 5];
        append_le_i32s(&mut appended, &vals);
        assert_eq!(&appended[..5], &[0xabu8; 5]);
        assert_eq!(&appended[5..], expected.as_slice());

        let mut copies = Vec::new();
        let mut direct_bytes = Vec::new();
        let mut direct_pieces = Vec::new();
        let mut arena = RoundUploadArena::new(4096).expect("arena");
        let mut sink = DirectPackSink::new(
            Some(&mut arena),
            &mut copies,
            &mut direct_bytes,
            &mut direct_pieces,
        );
        sink.emit_le_i32s(0x8000_0000, &vals);
        if len == 0 {
            assert!(copies.is_empty() && direct_pieces.is_empty());
        } else if expected.len() <= 4096 {
            assert!(!sink.spilled);
            assert_eq!(copies.len(), 1);
            let (va, off, n) = copies[0];
            assert_eq!(va, 0x8000_0000);
            assert_eq!(n, expected.len());
            assert_eq!(arena.get(off, n), expected.as_slice());
        } else {
            assert!(sink.spilled);
            assert_eq!(direct_bytes, expected);
        }
    }
}

#[test]
fn direct_packed_and_single_prefill_match_frame_pack_bit_for_bit_on_real_dsv41_contract() {
    use ember_core::stage_contract::SlotMask;
    use std::collections::{BTreeMap, HashSet};

    if RoundUploadArena::new(64).is_err() {
        return;
    }

    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin"))
        .expect("read fixtures/gb202-manifest.bin");
    let man = ember_core::Manifest::parse(&raw).expect("parse gb202 manifest");
    let mut dir = man.directory().expect("gb202 directory");
    let mut plan = ember_core::LoadPlan::build(&dir).expect("build gb202 LoadPlan");
    let mut model = crate::contract_stage::terminal_39dbfb93_contract();
    model.cache.page_tokens = 128;

    let concurrency = 64u64;
    let packed_cap = 8192u64;
    let page_cols = 512u64;
    let state_cols = 8u64;
    plan.concurrency = concurrency;

    let state_alloc = plan.allocations[0].name.clone();
    let mut next_offset = plan
        .buffers
        .iter()
        .filter(|b| b.device.as_deref() == Some(state_alloc.as_str()))
        .filter_map(|b| b.offset.map(|o| o.saturating_add(b.capacity)))
        .max()
        .unwrap_or(0);
    next_offset = (next_offset + 255) & !255;

    let upsert = |buffers: &mut Vec<ember_core::plan::BufferBinding>,
                  next_offset: &mut u64,
                  name: &str,
                  dtype: &str,
                  shape: Vec<u64>| {
        let width: u64 = match dtype {
            "int64" => 8,
            "int32" | "float32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>().saturating_mul(width);
        if let Some(existing) = buffers.iter_mut().find(|b| b.name == name) {
            existing.dtype = dtype.to_string();
            existing.shape = shape;
            existing.capacity = cap;
            existing.device = Some(state_alloc.clone());
            existing.offset = Some(*next_offset);
            *next_offset += (cap + 255) & !255;
        } else {
            let cur = *next_offset;
            *next_offset += (cap + 255) & !255;
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some(state_alloc.clone()),
                offset: Some(cur),
                arena_selector: None,
            });
        }
    };

    for (name, dtype, shape) in [
        ("token_ids", "int64", vec![packed_cap]),
        ("positions", "int64", vec![packed_cap, 3]),
        ("vision_token_indices", "int32", vec![packed_cap]),
        ("vision_feature_slot", "int32", vec![concurrency]),
        ("row_slot_ids", "int32", vec![concurrency]),
        ("row_generations", "int64", vec![concurrency]),
        ("query_lengths", "int32", vec![concurrency]),
        ("consumed_tokens", "int32", vec![concurrency]),
        ("sample_enabled", "int32", vec![concurrency]),
        ("live_rows", "int32", vec![1]),
        ("page_tables", "int32", vec![concurrency, page_cols]),
        ("request_state_rows", "int64", vec![concurrency, state_cols]),
        ("request_pending_token", "int64", vec![concurrency]),
        ("sampling_grammar_mask", "int32", vec![concurrency, 4096]),
        ("frame_index", "int32", vec![1]),
        ("submission_sequence", "int64", vec![1]),
        ("completion_records", "int64", vec![2, concurrency, 16]),
    ] {
        upsert(&mut plan.buffers, &mut next_offset, name, dtype, shape);
    }

    // Re-pack buffers monotonically with zero overlap so `StagingIndex` and
    // `CompiledGraphStage` share the exact real DSV4.1 buffer layout.
    let mut cursor = 0x1000u64;
    for b in &mut plan.buffers {
        if b.device.as_deref() == Some(state_alloc.as_str()) {
            b.offset = Some(cursor);
            cursor += (b.capacity.max(64) + 255) & !255;
        }
    }
    plan.allocations[0].size = plan.allocations[0].size.max(cursor + 4096);
    plan.allocations[0].declared = plan.allocations[0].declared.max(plan.allocations[0].size);

    // Synchronize `dir.scheduler` offsets with `plan.buffers` so
    // `StagingIndex::pending_page` matches `request_pending_token`.
    let sched = dir.scheduler.as_mut().expect("gb202 manifest scheduler");
    for sync_name in ["request_pending_token", "sampling_grammar_mask"] {
        let buf = plan
            .buffers
            .iter()
            .find(|b| b.name == sync_name)
            .unwrap_or_else(|| panic!("missing {sync_name}"));
        let dev = buf.device.clone().expect("device");
        let off = buf.offset.expect("offset");
        if let Some(sb) = sched.buffers.iter_mut().find(|b| b.name == sync_name) {
            sb.capacity = buf.capacity;
            sb.shape = buf.shape.clone();
            sb.backing = ember_core::manifest::Backing::Device {
                device: dev,
                offset: off,
            };
        } else {
            sched.buffers.push(ember_core::manifest::SchedulerBuffer {
                name: sync_name.to_string(),
                capacity: buf.capacity,
                dtype: buf.dtype.clone(),
                shape: buf.shape.clone(),
                layout: Vec::new(),
                backing: ember_core::manifest::Backing::Device {
                    device: dev,
                    offset: off,
                },
            });
        }
    }

    // Verify no duplicate buffer names exist before building `StagingIndex`.
    let mut seen = HashSet::new();
    plan.buffers.retain(|b| seen.insert(b.name.clone()));
    let staging = StagingIndex::new(&plan, &dir);

    let pkg = PackageContracts {
        path: std::path::PathBuf::new(),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 131_072,
        serving_page_tokens: 128,
        serving_concurrency: concurrency,
        serving_model_id: "dsv41".to_string(),
        serving_snapshots: 0,
        prefill_chunk_size: 4096,
    };

    let sampling = ember_core::stage::Sampling::default();
    let eos = [1u32, 2];
    let token_pool: Vec<Vec<u32>> = (0..36)
        .map(|i| (0..128u32).map(|t| 1000 + (i as u32) * 200 + t).collect())
        .collect();
    let page_pool: Vec<Vec<i32>> = (0..36i32)
        .map(|i| (0..8).map(|p| i * 16 + p).collect())
        .collect();

    let extract_image = |wave: &WaveUpload| -> BTreeMap<u64, u8> {
        let mut img = BTreeMap::new();
        let arena = wave.arena.as_ref().expect("packed arena");
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
        }
        img
    };

    let mut cache = CompiledContractCache::default();
    let mut ref_wave = WaveUpload::default();
    let mut dir_wave = WaveUpload::default();

    // 1. Multi-lane packed prefill: cold arena spill + hot steady-state,
    //    C16 terminal (sampling), C16 encoder (non-sampling), C36 (> 32 heap lanes).
    for (lane_count, graph, sample_all, seq) in [
        (16usize, "terminal_prefill4096", true, 11i64),
        (16, "prefill4096", false, 12),
        (36, "terminal_prefill8192", true, 13),
    ] {
        let lanes: Vec<PrefillBatchLaneRef<'_>> = (0..lane_count)
            .map(|i| {
                let slot = ((i * 7 + 3) % 60) as i64;
                PrefillBatchLaneRef {
                    slot,
                    state_slot: slot * 8,
                    generation: 10 + i as i64,
                    consumed: (i as i64) * 128,
                    tokens: &token_pool[i],
                    pages: &page_pool[i],
                    sample: sample_all && (i % 2 == 0 || lane_count == 36),
                    sampling: &sampling,
                    budget: 256,
                    eos_count: eos.len(),
                }
            })
            .collect();

        let (ref_frame, ref_rep) = crate::contract_stage::prefill_batch_compiled(
            &mut cache,
            &pkg,
            &plan,
            graph,
            &lanes,
            &eos,
            seq,
            8,
            SlotMask::EMPTY,
        )
        .expect("reference prefill_batch_compiled");
        let refs: Vec<&ember_core::frame::FrameWrite> = ref_frame.writes.iter().collect();
        assert!(ref_wave
            .pack_writes_indexed(&refs, None, &staging)
            .expect("ref pack"));

        let dir_rep = dir_wave
            .pack_packed_prefill_compiled(
                &mut cache, &pkg, &plan, &staging, graph, &lanes, &eos, seq, 8,
            )
            .expect("direct pack ok")
            .expect("direct packed prefill must take fast path");

        assert_eq!(dir_rep.graph, ref_rep.graph);
        assert_eq!(dir_rep.bytes, ref_rep.bytes);
        assert_eq!(dir_rep.skipped, ref_rep.skipped);
        assert_eq!(dir_rep.sample, ref_rep.sample);
        assert_eq!(dir_rep.pending_input, ref_rep.pending_input);
        assert_eq!(dir_rep.prompt_start, ref_rep.prompt_start);
        assert_eq!(dir_rep.prompt_end, ref_rep.prompt_end);
        assert_eq!(dir_rep.frame, ref_rep.frame);
        assert_eq!(dir_rep.sequence, ref_rep.sequence);
        assert_eq!(dir_rep.boundary, ref_rep.boundary);

        let ref_spans: Vec<(u64, usize)> = ref_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        let dir_spans: Vec<(u64, usize)> = dir_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        assert_eq!(
            dir_spans, ref_spans,
            "coalesced spans for {graph} C{lane_count}"
        );
        assert_eq!(
            extract_image(&dir_wave),
            extract_image(&ref_wave),
            "device image for {graph} C{lane_count}"
        );
    }

    // 2. Single-lane upcast prefill: terminal (sampling) + encoder (non-sampling).
    for (graph, sample, slot, seq) in [
        ("terminal_prefill4096", true, 7i64, 21i64),
        ("prefill4096", false, 0, 22),
    ] {
        let lane = PrefillBatchLaneRef {
            slot,
            state_slot: slot * 8,
            generation: 99,
            consumed: 256,
            tokens: &token_pool[0],
            pages: &page_pool[0],
            sample,
            sampling: &sampling,
            budget: 128,
            eos_count: eos.len(),
        };
        let (ref_frame, ref_rep) = crate::contract_stage::prefill_single_rung_compiled(
            &mut cache,
            &pkg,
            &plan,
            graph,
            &lane,
            &token_pool[0],
            &eos,
            seq,
            8,
        )
        .expect("reference single rung");
        let refs: Vec<&ember_core::frame::FrameWrite> = ref_frame.writes.iter().collect();
        assert!(ref_wave
            .pack_writes_indexed(&refs, None, &staging)
            .expect("ref pack single"));

        let dir_rep = dir_wave
            .pack_single_prefill_rung_compiled_with_grammar(
                &mut cache,
                &pkg,
                &plan,
                &staging,
                graph,
                &lane,
                &token_pool[0],
                &eos,
                seq,
                8,
                None,
                None,
            )
            .expect("direct single pack ok")
            .expect("direct single prefill must take fast path");

        assert_eq!(dir_rep.graph, ref_rep.graph);
        assert_eq!(dir_rep.bytes, ref_rep.bytes);
        assert_eq!(dir_rep.sample, ref_rep.sample);
        assert_eq!(dir_rep.prompt_start, ref_rep.prompt_start);
        assert_eq!(dir_rep.prompt_end, ref_rep.prompt_end);
        assert_eq!(dir_rep.frame, ref_rep.frame);
        assert_eq!(dir_rep.sequence, ref_rep.sequence);
        let ref_spans: Vec<(u64, usize)> = ref_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        let dir_spans: Vec<(u64, usize)> = dir_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        assert_eq!(dir_spans, ref_spans, "single spans for {graph}");
        assert_eq!(
            extract_image(&dir_wave),
            extract_image(&ref_wave),
            "single image for {graph}"
        );
    }

    // 3. Fallback / refusal cases: duplicate slot, capacity overflow, unsynced arena,
    //    and mismatched `staging.pending_page`.
    let dup_lanes = [
        PrefillBatchLaneRef {
            slot: 3,
            state_slot: 24,
            generation: 1,
            consumed: 0,
            tokens: &token_pool[0],
            pages: &page_pool[0],
            sample: false,
            sampling: &sampling,
            budget: 32,
            eos_count: 0,
        },
        PrefillBatchLaneRef {
            slot: 3,
            state_slot: 24,
            generation: 2,
            consumed: 0,
            tokens: &token_pool[1],
            pages: &page_pool[1],
            sample: false,
            sampling: &sampling,
            budget: 32,
            eos_count: 0,
        },
    ];
    assert!(dir_wave
        .pack_packed_prefill_compiled(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            "prefill4096",
            &dup_lanes,
            &eos,
            30,
            8,
        )
        .expect("dup slot falls back cleanly")
        .is_none());

    let huge_tokens = vec![42u32; (packed_cap as usize) + 1];
    let huge_lane = [PrefillBatchLaneRef {
        slot: 1,
        state_slot: 8,
        generation: 1,
        consumed: 0,
        tokens: &huge_tokens,
        pages: &page_pool[0],
        sample: false,
        sampling: &sampling,
        budget: 32,
        eos_count: 0,
    }];
    assert!(dir_wave
        .pack_packed_prefill_compiled(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            "prefill4096",
            &huge_lane,
            &eos,
            31,
            8,
        )
        .expect("overflow falls back cleanly")
        .is_none());

    let mut bad_staging = StagingIndex::new(&plan, &dir);
    bad_staging.pending_page = None;
    let sample_lane = [PrefillBatchLaneRef {
        slot: 1,
        state_slot: 8,
        generation: 1,
        consumed: 0,
        tokens: &token_pool[0],
        pages: &page_pool[0],
        sample: true,
        sampling: &sampling,
        budget: 32,
        eos_count: 0,
    }];
    assert!(dir_wave
        .pack_packed_prefill_compiled(
            &mut cache,
            &pkg,
            &plan,
            &bad_staging,
            "terminal_prefill4096",
            &sample_lane,
            &eos,
            32,
            8,
        )
        .expect("missing pending_page falls back cleanly")
        .is_none());

    dir_wave.unsynced = true;
    assert!(dir_wave
        .pack_packed_prefill_compiled(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            "prefill4096",
            &sample_lane,
            &eos,
            33,
            8,
        )
        .expect("unsynced falls back cleanly")
        .is_none());

    // 4. Mirror narrow single-rung direct staging (`pack_single_prefill_ctx_compiled`,
    //    `emit_pending_sentinel = false`, `consumed != snapshot_consumed`) matches
    //    `compiled.plan_graph_skip_resident_masks` + `pack_writes_indexed` byte-for-byte
    //    and falls back cleanly on active grammar masks or token capacity overflow.
    dir_wave.unsynced = false;
    for (graph, sample, start, end, seq) in [
        ("prefill4096", false, 4096usize, 8192usize, 41i64),
        ("terminal_prefill4096", true, 8192, 8320, 42),
    ] {
        let (_, _, entry) = cache
            .get_or_compile_named_with_meta(&pkg, &plan, graph)
            .expect("compile mirror graph");
        let contract = &pkg.model.graphs[entry.contract_idx];
        let ctx = ember_core::stage_contract::StageCtx {
            slot: 5,
            generation: 77,
            seq,
            tokens: &token_pool[0],
            prompt: &token_pool[0],
            positions_start: start,
            consumed: start as i64,
            snapshot_consumed: end as i64,
            pending: -1,
            pages: &page_pool[0],
            state_slot: 40,
            execution_rows: 8,
            snapshot_slot: 40,
            prefix_slot: -1,
            concurrency: plan.concurrency.max(1),
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: Some(&pkg.model.cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 128,
            eos_ids: &eos,
            eos_count: eos.len(),
            sample,
            grammar: None,
        };
        let planned = entry.compiled.plan_graph_skip_resident_masks(
            contract,
            &plan,
            &ctx,
            0,
            SlotMask::EMPTY,
        );
        assert!(planned.capacity_refused().is_none());
        let refs: Vec<&ember_core::frame::FrameWrite> = planned.writes.iter().collect();
        assert!(ref_wave
            .pack_writes_indexed(&refs, None, &staging)
            .expect("ref mirror pack"));
        assert!(dir_wave
            .pack_single_prefill_ctx_compiled_with_grammar(
                &entry.compiled,
                contract,
                &ctx,
                false,
                None,
                None,
            )
            .expect("direct mirror pack ok")
            .is_some());
        let ref_spans: Vec<(u64, usize)> = ref_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        let dir_spans: Vec<(u64, usize)> = dir_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        assert_eq!(dir_spans, ref_spans, "mirror spans for {graph}");
        assert_eq!(
            extract_image(&dir_wave),
            extract_image(&ref_wave),
            "mirror device image for {graph}"
        );

        // Wrong-width active grammar mask and token overflow must return `Ok(None)` fallback.
        let mask = [0xFFFF_FFFFu32; 4];
        let mut grammar_ctx = ctx.clone();
        grammar_ctx.grammar = Some((&mask, true));
        assert!(dir_wave
            .pack_single_prefill_ctx_compiled_with_grammar(
                &entry.compiled,
                contract,
                &grammar_ctx,
                false,
                None,
                None,
            )
            .expect("grammar fallback ok")
            .is_none());

        let mut overflow_ctx = ctx;
        overflow_ctx.tokens = &huge_tokens;
        assert!(dir_wave
            .pack_single_prefill_ctx_compiled_with_grammar(
                &entry.compiled,
                contract,
                &overflow_ctx,
                false,
                None,
                None,
            )
            .expect("overflow fallback ok")
            .is_none());
    }
}

#[test]
fn direct_resume_batch_and_terminal_packed_prefill_grammar_match_frame_path() {
    use ember_core::stage_contract::{
        indexing, DirectGrammarOverride, DirectGrammarReportBytes, DirectGrammarRow, SlotMask,
    };
    use std::collections::BTreeMap;

    if RoundUploadArena::new(64).is_err() {
        return;
    }

    // DSV4.1-shaped C32 narrow package: 4,040-word grammar mask (16,160 B/row = 517 KiB/wave).
    let concurrency = 32u64;
    let words = 4040usize;
    let mut off = 0u64;
    let mut buffers = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: Vec<u64>| {
        let w: u64 = match dtype {
            "int64" => 8,
            "int32" | "float32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>() * w;
        let cur = off;
        off += (cap + 255) & !255;
        buffers.push(ember_core::plan::BufferBinding {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
            capacity: cap,
            device: Some("state".to_string()),
            offset: Some(cur),
            arena_selector: None,
        });
    };
    add("prefill_row", "int32", vec![1]);
    add("live_rows", "int32", vec![1]);
    add("row_slot_ids", "int32", vec![concurrency]);
    add("row_generations", "int64", vec![concurrency]);
    add("row_consumed", "int64", vec![concurrency]);
    add("row_sample_enabled", "int32", vec![concurrency]);
    add("request_state_rows", "int64", vec![concurrency, 1]);
    add("page_tables", "int32", vec![concurrency, 64]);
    add(
        "sampling_grammar_mask",
        "int32",
        vec![concurrency, words as u64],
    );
    add("token_ids", "int32", vec![2048]);
    add("positions", "int32", vec![2048, 3]);
    add("submission_sequence", "int64", vec![1]);
    add("frame_index", "int32", vec![1]);
    add("request_pending_token", "int64", vec![concurrency]);
    add("completion_records", "int64", vec![2, concurrency, 24]);

    let mk_in = |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
        name: name.to_string(),
        tensor: None,
        source,
        indexing: idx,
        padding,
        value_offset: 0,
    };
    let resume_contract = ember_core::GraphContract {
        name: "narrow-resume32".to_string(),
        kind: kind::RESUME,
        pending_token: None,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0),
            mk_in("row_consumed", 19, indexing::SUBMISSION_ROW, 0),
            mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0),
            mk_in("page_tables", 14, indexing::REQUEST_ROW, 0),
            mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
        ],
    };
    let term_prefill_contract = ember_core::GraphContract {
        name: "narrow-terminal_packed_prefill32".to_string(),
        kind: ember_core::contract::TERMINAL_PREFILL,
        pending_token: None,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0),
            mk_in("row_consumed", 19, indexing::SUBMISSION_ROW, 0),
            mk_in("row_sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
            mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0),
            mk_in("page_tables", 14, indexing::REQUEST_ROW, 0),
            mk_in("token_ids", 7, indexing::PACKED_TOKEN, 0),
            mk_in("positions", 10, indexing::PACKED_TOKEN, 0),
        ],
    };
    let base_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base_dir}/gb202-manifest.bin"))
        .expect("read fixtures/gb202-manifest.bin");
    let man = ember_core::Manifest::parse(&raw).expect("parse gb202 manifest");
    let mut dir = man.directory().expect("gb202 directory");
    let sched_buffers: Vec<ember_core::manifest::SchedulerBuffer> = buffers
        .iter()
        .map(|b| ember_core::manifest::SchedulerBuffer {
            name: b.name.clone(),
            capacity: b.capacity,
            dtype: b.dtype.clone(),
            shape: b.shape.clone(),
            layout: Vec::new(),
            backing: ember_core::manifest::Backing::Device {
                device: "state".to_string(),
                offset: b.offset.unwrap(),
            },
        })
        .collect();
    dir.scheduler.as_mut().expect("scheduler").buffers = sched_buffers;
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: vec![ember_core::plan::Allocation {
            name: "state".to_string(),
            va: 0x1000_0000,
            size: off,
            declared: off,
            storage: "state".to_string(),
            extents: 1,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 1,
        kernels: 1,
        graphs: 2,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let pkg = PackageContracts {
        path: "dsv41-narrow-resume-test.safetensors".into(),
        model: ember_core::ModelContract {
            version: 6,
            vocabulary: 129_280,
            vision: Default::default(),
            audio: Default::default(),
            cache: ember_core::contract::CacheContract {
                page_tokens: 128,
                ..Default::default()
            },
            graphs: vec![resume_contract, term_prefill_contract],
            frontend: Default::default(),
        },
        frontend: Default::default(),
        max_sequence_tokens: 8192,
        serving_page_tokens: 128,
        serving_concurrency: concurrency,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 2048,
    };
    let staging = StagingIndex::new(&plan, &dir);
    let mut cache = CompiledContractCache::default();
    let sampling = ember_core::stage::Sampling::default();
    let eos = [2u32];
    let pages: Vec<Vec<i32>> = (0..32i32)
        .map(|i| (0..16i32).map(|p| i * 16 + p).collect())
        .collect();
    let tokens: Vec<Vec<u32>> = (0..32)
        .map(|i| (0..32).map(|k| (i * 37 + k + 10) as u32).collect())
        .collect();
    let custom_mask: Vec<u32> = (0..words)
        .map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x55aa_55aa)
        .collect();

    let extract_image = |wave: &WaveUpload| -> BTreeMap<u64, u8> {
        let mut img = BTreeMap::new();
        let arena = wave.arena.as_ref().expect("allocated upload arena");
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
        }
        img
    };
    let assert_report_eq = |got: &Report, exp: &Report| {
        assert_eq!(got.graph, exp.graph);
        assert_eq!(got.bytes, exp.bytes);
        assert_eq!(got.skipped, exp.skipped);
        assert_eq!(got.sample, exp.sample);
        assert_eq!(got.pending_input, exp.pending_input);
        assert_eq!(got.prompt_start, exp.prompt_start);
        assert_eq!(got.prompt_end, exp.prompt_end);
        assert_eq!(got.frame, exp.frame);
        assert_eq!(got.sequence, exp.sequence);
        assert_eq!(got.boundary, exp.boundary);
    };

    let resume_lanes: Vec<ResumeBatchLaneRef<'_>> = (0..32)
        .map(|i| ResumeBatchLaneRef {
            slot: i as i64,
            state_slot: (i * 2) as i64,
            generation: 100 + i as i64,
            consumed: 2048 + (i * 64) as i64,
            pages: &pages[i],
            sampling: &sampling,
            budget: 256,
            eos_count: 1,
        })
        .collect();
    let resume_gram_rows: Vec<(usize, DirectGrammarRow<'_>)> = (0..32)
        .map(|i| {
            if i % 7 == 2 {
                (i, DirectGrammarRow::Mask(&custom_mask))
            } else {
                (i, DirectGrammarRow::Disabled)
            }
        })
        .collect();
    let resume_ov = DirectGrammarOverride {
        words,
        rows: &resume_gram_rows,
        report_bytes: DirectGrammarReportBytes::Exclude,
    };

    let mut ref_wave = WaveUpload::default();
    let mut dir_wave = WaveUpload::default();
    let (mut ref_frame, ref_report) = crate::contract_stage::resume_batch_compiled(
        &mut cache,
        &pkg,
        &plan,
        "narrow-resume32",
        &resume_lanes,
        &eos,
        41,
        1,
        SlotMask::ALL,
    )
    .expect("ref resume");
    append_grammar_override_writes(&mut ref_frame, resume_ov);
    let refs: Vec<&ember_core::frame::FrameWrite> = ref_frame.writes.iter().collect();
    assert!(ref_wave
        .pack_writes_indexed(&refs, None, &staging)
        .expect("ref pack"));
    let dir_report = dir_wave
        .pack_resume_batch_compiled(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            "narrow-resume32",
            &resume_lanes,
            &eos,
            41,
            1,
            SlotMask::ALL,
            Some(resume_ov),
            None,
        )
        .expect("dir resume ok")
        .expect("dir resume staged");
    assert_report_eq(&dir_report, &ref_report);
    assert_eq!(extract_image(&dir_wave), extract_image(&ref_wave));

    // Terminal packed prefill with external `sampling_grammar_mask` disabled override.
    let pref_lanes: Vec<PrefillBatchLaneRef<'_>> = (0..32)
        .map(|i| PrefillBatchLaneRef {
            slot: i as i64,
            state_slot: (i * 2) as i64,
            generation: 200 + i as i64,
            consumed: 1024 + (i * 32) as i64,
            tokens: &tokens[i],
            pages: &pages[i],
            sample: true,
            sampling: &sampling,
            budget: 256,
            eos_count: 1,
        })
        .collect();
    let disabled_rows: Vec<(usize, DirectGrammarRow<'_>)> =
        (0..32).map(|i| (i, DirectGrammarRow::Disabled)).collect();
    let pref_ov = DirectGrammarOverride {
        words,
        rows: &disabled_rows,
        report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
    };
    let (mut ref_pframe, ref_preport) = crate::contract_stage::prefill_batch_compiled(
        &mut cache,
        &pkg,
        &plan,
        "narrow-terminal_packed_prefill32",
        &pref_lanes,
        &eos,
        42,
        1,
        SlotMask::EMPTY,
    )
    .expect("ref term packed prefill");
    append_grammar_override_writes(&mut ref_pframe, pref_ov);
    let prefs: Vec<&ember_core::frame::FrameWrite> = ref_pframe.writes.iter().collect();
    assert!(ref_wave
        .pack_writes_indexed(&prefs, None, &staging)
        .expect("ref pref pack"));
    let dir_preport = dir_wave
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &pref_lanes,
            &eos,
            42,
            1,
            Some(pref_ov),
            None,
        )
        .expect("dir term packed prefill ok")
        .expect("dir term packed prefill staged");
    assert_report_eq(&dir_preport, &ref_preport);
    assert_eq!(extract_image(&dir_wave), extract_image(&ref_wave));
}

fn build_dsv41_direct_test_fixture(
    grammar_words: usize,
) -> (PackageContracts, ember_core::LoadPlan, StagingIndex) {
    use std::collections::HashSet;

    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin"))
        .expect("read fixtures/gb202-manifest.bin");
    let man = ember_core::Manifest::parse(&raw).expect("parse gb202 manifest");
    let mut dir = man.directory().expect("gb202 directory");
    let mut plan = ember_core::LoadPlan::build(&dir).expect("build gb202 LoadPlan");
    let mut model = crate::contract_stage::terminal_39dbfb93_contract();
    model.cache.page_tokens = 128;

    let concurrency = 64u64;
    let packed_cap = 8192u64;
    let page_cols = 512u64;
    let state_cols = 8u64;
    plan.concurrency = concurrency;

    let state_alloc = plan.allocations[0].name.clone();
    let mut next_offset = plan
        .buffers
        .iter()
        .filter(|b| b.device.as_deref() == Some(state_alloc.as_str()))
        .filter_map(|b| b.offset.map(|o| o.saturating_add(b.capacity)))
        .max()
        .unwrap_or(0);
    next_offset = (next_offset + 255) & !255;

    let upsert = |buffers: &mut Vec<ember_core::plan::BufferBinding>,
                  next_offset: &mut u64,
                  name: &str,
                  dtype: &str,
                  shape: Vec<u64>| {
        let width: u64 = match dtype {
            "int64" => 8,
            "int32" | "float32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>().saturating_mul(width);
        if let Some(existing) = buffers.iter_mut().find(|b| b.name == name) {
            existing.dtype = dtype.to_string();
            existing.shape = shape;
            existing.capacity = cap;
            existing.device = Some(state_alloc.clone());
            existing.offset = Some(*next_offset);
            *next_offset += (cap + 255) & !255;
        } else {
            let cur = *next_offset;
            *next_offset += (cap + 255) & !255;
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some(state_alloc.clone()),
                offset: Some(cur),
                arena_selector: None,
            });
        }
    };

    for (name, dtype, shape) in [
        ("token_ids", "int64", vec![packed_cap]),
        ("positions", "int64", vec![packed_cap, 3]),
        ("vision_token_indices", "int32", vec![packed_cap]),
        ("vision_feature_slot", "int32", vec![concurrency]),
        ("row_slot_ids", "int32", vec![concurrency]),
        ("row_generations", "int64", vec![concurrency]),
        ("query_lengths", "int32", vec![concurrency]),
        ("consumed_tokens", "int32", vec![concurrency]),
        ("sample_enabled", "int32", vec![concurrency]),
        ("speculative_prefix_limits", "int32", vec![concurrency]),
        ("live_rows", "int32", vec![1]),
        ("page_tables", "int32", vec![concurrency, page_cols]),
        ("request_state_rows", "int64", vec![concurrency, state_cols]),
        ("request_pending_token", "int64", vec![concurrency]),
        (
            "sampling_grammar_mask",
            "int32",
            vec![concurrency, grammar_words as u64],
        ),
        ("frame_index", "int32", vec![1]),
        ("submission_sequence", "int64", vec![1]),
        ("completion_records", "int64", vec![2, concurrency, 16]),
    ] {
        upsert(&mut plan.buffers, &mut next_offset, name, dtype, shape);
    }

    let mut cursor = 0x1000u64;
    for b in &mut plan.buffers {
        if b.device.as_deref() == Some(state_alloc.as_str()) {
            b.offset = Some(cursor);
            cursor += (b.capacity.max(64) + 255) & !255;
        }
    }
    plan.allocations[0].size = plan.allocations[0].size.max(cursor + 4096);

    let sched = dir.scheduler.as_mut().expect("gb202 manifest scheduler");
    for sync_name in ["request_pending_token", "sampling_grammar_mask"] {
        let buf = plan
            .buffers
            .iter()
            .find(|b| b.name == sync_name)
            .unwrap_or_else(|| panic!("missing {sync_name}"));
        let dev = buf.device.clone().expect("device");
        let off = buf.offset.expect("offset");
        if let Some(sb) = sched.buffers.iter_mut().find(|b| b.name == sync_name) {
            sb.capacity = buf.capacity;
            sb.shape = buf.shape.clone();
            sb.backing = ember_core::manifest::Backing::Device {
                device: dev,
                offset: off,
            };
        } else {
            sched.buffers.push(ember_core::manifest::SchedulerBuffer {
                name: sync_name.to_string(),
                capacity: buf.capacity,
                dtype: buf.dtype.clone(),
                shape: buf.shape.clone(),
                layout: Vec::new(),
                backing: ember_core::manifest::Backing::Device {
                    device: dev,
                    offset: off,
                },
            });
        }
    }

    let mut seen = HashSet::new();
    plan.buffers.retain(|b| seen.insert(b.name.clone()));
    let staging = StagingIndex::new(&plan, &dir);
    let pkg = PackageContracts {
        path: std::path::PathBuf::new(),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 131_072,
        serving_page_tokens: 128,
        serving_concurrency: concurrency,
        serving_model_id: "dsv41".to_string(),
        serving_snapshots: 0,
        prefill_chunk_size: 4096,
    };
    (pkg, plan, staging)
}

#[test]
fn direct_single_terminal_prefill_with_grammar_and_zero_live_match_frame_path() {
    use ember_core::stage_contract::{
        DirectGrammarOverride, DirectGrammarReportBytes, DirectGrammarRow, SlotMask,
    };
    use std::collections::BTreeMap;

    if RoundUploadArena::new(64).is_err() {
        return;
    }

    let words = 4040usize;
    let (pkg, plan, staging) = build_dsv41_direct_test_fixture(words);
    let sampling = ember_core::stage::Sampling::default();
    let eos = [1u32, 2];
    let prompt: Vec<u32> = (0..4096u32).map(|i| 100 + (i * 13) % 120_000).collect();
    let pages: Vec<i32> = (0..32i32).map(|i| i * 2 + 1).collect();
    let custom_mask: Vec<u32> = (0..words)
        .map(|i| 0xA5A5_0001u32 ^ ((i as u32).wrapping_mul(0x0101_0001)))
        .collect();

    let extract_image = |wave: &WaveUpload| -> BTreeMap<u64, u8> {
        let mut img = BTreeMap::new();
        let arena = wave.arena.as_ref().expect("packed arena");
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
        }
        img
    };

    let mut cache = CompiledContractCache::default();
    let mut ref_wave = WaveUpload::default();
    let mut dir_wave = WaveUpload::default();

    // 1. Owner terminal single-lane prefill (`terminal_prefill4096`) with
    //    both unconstrained (`Disabled`) and constrained (`Mask`) overrides.
    let slot = 9i64;
    let lane = PrefillBatchLaneRef {
        slot,
        state_slot: slot * 8,
        generation: 42,
        consumed: 4096,
        tokens: &prompt,
        pages: &pages,
        sample: true,
        sampling: &sampling,
        budget: 256,
        eos_count: eos.len(),
    };
    for (seq, row_entry) in [
        (101i64, DirectGrammarRow::Disabled),
        (102i64, DirectGrammarRow::Mask(&custom_mask)),
    ] {
        let gram_rows = [(slot as usize, row_entry)];
        let ov = DirectGrammarOverride {
            words,
            rows: &gram_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let (mut ref_frame, ref_rep) = crate::contract_stage::prefill_single_rung_compiled(
            &mut cache,
            &pkg,
            &plan,
            "terminal_prefill4096",
            &lane,
            &prompt,
            &eos,
            seq,
            8,
        )
        .expect("ref owner terminal");
        append_grammar_override_writes(&mut ref_frame, ov);
        let refs: Vec<&ember_core::frame::FrameWrite> = ref_frame.writes.iter().collect();
        assert!(ref_wave
            .pack_writes_indexed(&refs, None, &staging)
            .expect("ref owner pack"));

        let dir_rep = dir_wave
            .pack_single_prefill_rung_compiled_with_grammar(
                &mut cache,
                &pkg,
                &plan,
                &staging,
                "terminal_prefill4096",
                &lane,
                &prompt,
                &eos,
                seq,
                8,
                Some(ov),
                None,
            )
            .expect("dir owner ok")
            .expect("dir owner staged");
        assert_eq!(dir_rep.graph, ref_rep.graph);
        assert_eq!(dir_rep.bytes, ref_rep.bytes);
        assert_eq!(dir_rep.frame, ref_rep.frame);
        assert_eq!(dir_rep.sequence, ref_rep.sequence);
        assert_eq!(extract_image(&dir_wave), extract_image(&ref_wave));
    }

    // 2. Mirror single-lane terminal & non-terminal prefill (`pack_single_prefill_ctx_compiled_with_grammar`):
    //    unconstrained terminal, constrained terminal, and constrained non-terminal.
    for (graph, sample, grammar_opt, seq) in [
        ("terminal_prefill4096", true, None, 201i64),
        (
            "terminal_prefill4096",
            true,
            Some(custom_mask.as_slice()),
            202,
        ),
        ("prefill4096", false, Some(custom_mask.as_slice()), 203),
    ] {
        let (_, _, entry) = cache
            .get_or_compile_named_with_meta(&pkg, &plan, graph)
            .expect("compile mirror graph");
        let contract = &pkg.model.graphs[entry.contract_idx];
        let ctx = ember_core::stage_contract::StageCtx {
            slot,
            generation: 42,
            seq,
            tokens: &prompt,
            prompt: &prompt,
            positions_start: 4096,
            consumed: 4096,
            snapshot_consumed: 8192,
            pending: -1,
            pages: &pages,
            state_slot: slot * 8,
            execution_rows: 8,
            snapshot_slot: slot * 8,
            prefix_slot: -1,
            concurrency: plan.concurrency.max(1),
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: Some(&pkg.model.cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 256,
            eos_ids: &eos,
            eos_count: eos.len(),
            sample,
            grammar: grammar_opt.map(|m| (m, true)),
        };
        let planned = entry.compiled.plan_graph_skip_resident_masks(
            contract,
            &plan,
            &ctx,
            0,
            SlotMask::EMPTY,
        );
        assert!(planned.capacity_refused().is_none());
        let mut ref_writes = planned.writes;
        if sample && !planned.grammar_mask {
            if let Some(m) = grammar_opt {
                ref_writes.push(crate::grammar_serve::mask_write(0, slot as usize, words, m));
            } else {
                ref_writes.push(crate::grammar_serve::disabled_mask_write(
                    0,
                    slot as usize,
                    words,
                ));
            }
        }
        let refs: Vec<&ember_core::frame::FrameWrite> = ref_writes.iter().collect();
        assert!(ref_wave
            .pack_writes_indexed(&refs, None, &staging)
            .expect("ref mirror pack"));

        let mut gram_row = [(slot as usize, DirectGrammarRow::Disabled)];
        let ov = sample.then(|| {
            gram_row[0] = (
                slot as usize,
                match grammar_opt {
                    Some(m) => DirectGrammarRow::Mask(m),
                    None => DirectGrammarRow::Disabled,
                },
            );
            DirectGrammarOverride {
                words,
                rows: &gram_row[..],
                report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
            }
        });
        assert!(dir_wave
            .pack_single_prefill_ctx_compiled_with_grammar(
                &entry.compiled,
                contract,
                &ctx,
                false,
                ov,
                None,
            )
            .expect("dir mirror ok")
            .is_some());
        assert_eq!(
            extract_image(&dir_wave),
            extract_image(&ref_wave),
            "mirror {graph} sample={sample} constrained={}",
            grammar_opt.is_some()
        );
    }

    // 3. Zero-live DP-EP participant packing across real DSV4.1 graphs
    //    (prefill, terminal_prefill, decode, speculative, resume).
    let mut checked_zero_live = 0usize;
    for contract in &pkg.model.graphs {
        if !matches!(contract.kind, 4 | 5 | 6 | 8 | 9 | 10 | 11 | 12 | 14) {
            continue;
        }
        let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
            contract,
            &plan,
            Some(&pkg.model.cache),
        );
        let ctx = ember_core::stage_contract::StageCtx {
            slot: -1,
            generation: 0,
            seq: 300 + checked_zero_live as i64,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: 0,
            pages: &[],
            state_slot: 0,
            execution_rows: contract.state_rows_per_request.max(1),
            snapshot_slot: 0,
            prefix_slot: 0,
            concurrency: plan.concurrency,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: Some(&pkg.model.cache),
            image: None,
            images: &[],
            feature_slot: 0,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: 0,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 1,
            eos_ids: &eos,
            eos_count: 0,
            sample: false,
            grammar: None,
        };
        let planned =
            compiled.plan_graph_skip_resident_masks(contract, &plan, &ctx, 0, SlotMask::EMPTY);
        if planned.capacity_refused().is_some() || !planned.skipped.is_empty() {
            continue;
        }
        let refs: Vec<&ember_core::frame::FrameWrite> = planned.writes.iter().collect();
        assert!(ref_wave
            .pack_writes_indexed(&refs, None, &staging)
            .expect("ref zero-live pack"));
        assert!(dir_wave
            .pack_zero_live_compiled(&compiled, contract, plan.concurrency, ctx.seq, None)
            .expect("dir zero-live ok")
            .is_some());
        let ref_spans: Vec<(u64, usize)> = ref_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        let dir_spans: Vec<(u64, usize)> = dir_wave
            .copies
            .iter()
            .map(|&(va, _, len)| (va, len))
            .collect();
        assert_eq!(
            dir_spans, ref_spans,
            "zero-live spans for {}",
            contract.name
        );
        assert_eq!(
            extract_image(&dir_wave),
            extract_image(&ref_wave),
            "zero-live image for {}",
            contract.name
        );
        checked_zero_live += 1;
    }
    assert!(
        checked_zero_live >= 100,
        "expected >= 100 DSV4.1 zero-live participant graphs verified, got {checked_zero_live}"
    );
}

#[test]
#[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_dsv41_terminal_single_prefill_and_zero_live_direct_ab() {
    use ember_core::stage_contract::{
        DirectGrammarOverride, DirectGrammarReportBytes, DirectGrammarRow, SlotMask,
    };
    use std::collections::BTreeMap;
    use std::hint::black_box;
    use std::time::Instant;

    if RoundUploadArena::new(64).is_err() {
        eprintln!("skipping: RoundUploadArena unavailable");
        return;
    }

    let words = 4040usize;
    let (pkg, plan, staging) = build_dsv41_direct_test_fixture(words);
    let sampling = ember_core::stage::Sampling::default();
    let eos = [1u32, 2];
    let prompt_4096: Vec<u32> = (0..4096u32).map(|i| 100 + (i * 13) % 120_000).collect();
    let prompt_128: Vec<u32> = (0..128u32).map(|i| 500 + (i * 17) % 120_000).collect();
    let pages: Vec<i32> = (0..32i32).map(|i| i * 2 + 1).collect();
    let custom_mask: Vec<u32> = (0..words)
        .map(|i| 0xA5A5_0001u32 ^ ((i as u32).wrapping_mul(0x0101_0001)))
        .collect();

    let extract_image = |wave: &WaveUpload| -> BTreeMap<u64, u8> {
        let mut img = BTreeMap::new();
        let arena = wave.arena.as_ref().expect("packed arena");
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
        }
        img
    };

    let mut cache = CompiledContractCache::default();
    let mut ref_wave = WaveUpload::default();
    let mut dir_wave = WaveUpload::default();

    fn run_ab<B, D>(label: &str, mut baseline: B, mut direct: D)
    where
        B: FnMut(i64) -> usize,
        D: FnMut(i64) -> usize,
    {
        const ROUNDS: usize = 5;
        const ITERS: usize = 1000;
        for w in 0..50i64 {
            black_box(baseline(w + 1));
            black_box(direct(w + 1));
        }
        let mut base_us = Vec::with_capacity(ROUNDS);
        let mut dir_us = Vec::with_capacity(ROUNDS);
        for r in 0..ROUNDS {
            let base_seq = (r as i64) * (ITERS as i64) + 1000;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..ITERS {
                acc = acc.wrapping_add(baseline(base_seq + i as i64));
            }
            black_box(acc);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64);

            let t1 = Instant::now();
            let mut acc = 0usize;
            for i in 0..ITERS {
                acc = acc.wrapping_add(direct(base_seq + i as i64));
            }
            black_box(acc);
            dir_us.push(t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64);
        }
        base_us.sort_by(|a, b| a.total_cmp(b));
        dir_us.sort_by(|a, b| a.total_cmp(b));
        let b_med = base_us[ROUNDS / 2];
        let d_med = dir_us[ROUNDS / 2];
        eprintln!(
            "[dsv41_direct_ab] {label}: legacy={b_med:.2}us/launch direct={d_med:.2}us/launch speedup={:.2}x",
            b_med / d_med.max(1e-9)
        );
    }

    // 1. Owner terminal single-lane narrow prefill (unconstrained, 4096 tok + 16 KiB mask).
    {
        let slot = 5i64;
        let lane = PrefillBatchLaneRef {
            slot,
            state_slot: slot * 8,
            generation: 11,
            consumed: 4096,
            tokens: &prompt_4096,
            pages: &pages,
            sample: true,
            sampling: &sampling,
            budget: 256,
            eos_count: eos.len(),
        };
        let rows = [(slot as usize, DirectGrammarRow::Disabled)];
        let ov = DirectGrammarOverride {
            words,
            rows: &rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let (mut rf, _) = crate::contract_stage::prefill_single_rung_compiled(
            &mut cache,
            &pkg,
            &plan,
            "terminal_prefill4096",
            &lane,
            &prompt_4096,
            &eos,
            1,
            8,
        )
        .unwrap();
        append_grammar_override_writes(&mut rf, ov);
        let refs: Vec<&ember_core::frame::FrameWrite> = rf.writes.iter().collect();
        assert!(ref_wave.pack_writes_indexed(&refs, None, &staging).unwrap());
        assert!(dir_wave
            .pack_single_prefill_rung_compiled_with_grammar(
                &mut cache,
                &pkg,
                &plan,
                &staging,
                "terminal_prefill4096",
                &lane,
                &prompt_4096,
                &eos,
                1,
                8,
                Some(ov),
                None,
            )
            .unwrap()
            .is_some());
        assert_eq!(extract_image(&dir_wave), extract_image(&ref_wave));

        let mut c1 = CompiledContractCache::default();
        let mut c2 = CompiledContractCache::default();
        let mut w1 = WaveUpload::default();
        let mut w2 = WaveUpload::default();
        run_ab(
            "owner_terminal_prefill4096_unconstrained_grammar",
            |seq| {
                let (mut frame, _) = crate::contract_stage::prefill_single_rung_compiled(
                    &mut c1,
                    &pkg,
                    &plan,
                    "terminal_prefill4096",
                    &lane,
                    &prompt_4096,
                    &eos,
                    seq,
                    8,
                )
                .unwrap();
                append_grammar_override_writes(&mut frame, ov);
                let refs: Vec<&ember_core::frame::FrameWrite> = frame.writes.iter().collect();
                w1.pack_writes_indexed(&refs, None, &staging).unwrap();
                w1.copies.len()
            },
            |seq| {
                let rep = w2
                    .pack_single_prefill_rung_compiled_with_grammar(
                        &mut c2,
                        &pkg,
                        &plan,
                        &staging,
                        "terminal_prefill4096",
                        &lane,
                        &prompt_4096,
                        &eos,
                        seq,
                        8,
                        Some(ov),
                        None,
                    )
                    .unwrap()
                    .unwrap();
                rep.bytes + w2.copies.len()
            },
        );
    }

    // 2. Owner terminal single-lane narrow prefill (short 128-tok constrained grammar).
    {
        let slot = 5i64;
        let lane = PrefillBatchLaneRef {
            slot,
            state_slot: slot * 8,
            generation: 11,
            consumed: 0,
            tokens: &prompt_128,
            pages: &pages,
            sample: true,
            sampling: &sampling,
            budget: 256,
            eos_count: eos.len(),
        };
        let rows = [(slot as usize, DirectGrammarRow::Mask(&custom_mask))];
        let ov = DirectGrammarOverride {
            words,
            rows: &rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let mut c1 = CompiledContractCache::default();
        let mut c2 = CompiledContractCache::default();
        let mut w1 = WaveUpload::default();
        let mut w2 = WaveUpload::default();
        run_ab(
            "owner_terminal_prefill128_constrained_grammar",
            |seq| {
                let (mut frame, _) = crate::contract_stage::prefill_single_rung_compiled(
                    &mut c1,
                    &pkg,
                    &plan,
                    "terminal_prefill4096",
                    &lane,
                    &prompt_128,
                    &eos,
                    seq,
                    8,
                )
                .unwrap();
                append_grammar_override_writes(&mut frame, ov);
                let refs: Vec<&ember_core::frame::FrameWrite> = frame.writes.iter().collect();
                w1.pack_writes_indexed(&refs, None, &staging).unwrap();
                w1.copies.len()
            },
            |seq| {
                let rep = w2
                    .pack_single_prefill_rung_compiled_with_grammar(
                        &mut c2,
                        &pkg,
                        &plan,
                        &staging,
                        "terminal_prefill4096",
                        &lane,
                        &prompt_128,
                        &eos,
                        seq,
                        8,
                        Some(ov),
                        None,
                    )
                    .unwrap()
                    .unwrap();
                rep.bytes + w2.copies.len()
            },
        );
    }

    // 3. Mirror terminal single-lane narrow prefill (128-tok constrained grammar, runs on all 3 mirror ranks).
    {
        let (_, _, entry) = cache
            .get_or_compile_named_with_meta(&pkg, &plan, "terminal_prefill4096")
            .unwrap();
        let contract = &pkg.model.graphs[entry.contract_idx];
        let compiled = entry.compiled.clone();
        let slot = 5usize;
        let rows = [(slot, DirectGrammarRow::Mask(&custom_mask))];
        let ov = DirectGrammarOverride {
            words,
            rows: &rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let make_ctx = |seq: i64| ember_core::stage_contract::StageCtx {
            slot: slot as i64,
            generation: 11,
            seq,
            tokens: &prompt_128,
            prompt: &prompt_128,
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 128,
            pending: -1,
            pages: &pages,
            state_slot: (slot as i64) * 8,
            execution_rows: 8,
            snapshot_slot: (slot as i64) * 8,
            prefix_slot: -1,
            concurrency: plan.concurrency,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: Some(&pkg.model.cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 256,
            eos_ids: &eos,
            eos_count: eos.len(),
            sample: true,
            grammar: Some((&custom_mask, true)),
        };
        let mut w1 = WaveUpload::default();
        let mut w2 = WaveUpload::default();
        run_ab(
            "mirror_terminal_prefill128_constrained_grammar",
            |seq| {
                let ctx = make_ctx(seq);
                let planned = compiled.plan_graph_skip_resident_masks(
                    contract,
                    &plan,
                    &ctx,
                    0,
                    SlotMask::EMPTY,
                );
                let mut writes = planned.writes;
                if !planned.grammar_mask {
                    writes.push(crate::grammar_serve::mask_write(
                        0,
                        slot,
                        words,
                        &custom_mask,
                    ));
                }
                let refs: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
                w1.pack_writes_indexed(&refs, None, &staging).unwrap();
                w1.copies.len()
            },
            |seq| {
                let ctx = make_ctx(seq);
                let sum = w2
                    .pack_single_prefill_ctx_compiled_with_grammar(
                        &compiled,
                        contract,
                        &ctx,
                        false,
                        Some(ov),
                        None,
                    )
                    .unwrap()
                    .unwrap();
                sum.total_bytes + w2.copies.len()
            },
        );
    }

    // 4. Wide DP-EP zero-live idle-rank staging (`decode64` and `prefill4096`).
    for gname in ["decode64", "prefill4096"] {
        let Some(contract) = pkg.model.graphs.iter().find(|g| g.name == gname) else {
            continue;
        };
        let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
            contract,
            &plan,
            Some(&pkg.model.cache),
        );
        let mut w1 = WaveUpload::default();
        let mut w2 = WaveUpload::default();
        let conc = plan.concurrency;
        run_ab(
            &format!("dp_ep_zero_live_{gname}_c{conc}"),
            |seq| {
                let ctx = ember_core::stage_contract::StageCtx {
                    slot: -1,
                    generation: 0,
                    seq,
                    tokens: &[],
                    prompt: &[],
                    positions_start: 0,
                    consumed: 0,
                    snapshot_consumed: 0,
                    pending: 0,
                    pages: &[],
                    state_slot: 0,
                    execution_rows: contract.state_rows_per_request.max(1),
                    snapshot_slot: 0,
                    prefix_slot: 0,
                    concurrency: conc,
                    lanes: &[],
                    compact_request_rows: false,
                    padded_submission_rows: true,
                    cache: Some(&pkg.model.cache),
                    image: None,
                    images: &[],
                    feature_slot: 0,
                    feature_offset: 0,
                    image_token: ember_core::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: 0,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &sampling,
                    max_new_tokens: 1,
                    eos_ids: &eos,
                    eos_count: 0,
                    sample: false,
                    grammar: None,
                };
                let planned = compiled.plan_graph_skip_resident_masks(
                    contract,
                    &plan,
                    &ctx,
                    0,
                    SlotMask::EMPTY,
                );
                let refs: Vec<&ember_core::frame::FrameWrite> = planned.writes.iter().collect();
                w1.pack_writes_indexed(&refs, None, &staging).unwrap();
                w1.copies.len()
            },
            |seq| {
                let sum = w2
                    .pack_zero_live_compiled(&compiled, contract, conc, seq, None)
                    .unwrap()
                    .unwrap();
                sum.total_bytes + w2.copies.len()
            },
        );
    }
}
