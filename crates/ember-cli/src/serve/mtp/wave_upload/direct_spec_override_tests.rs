//! Bit-exact VRAM, `WaveResident`, and `Report` parity tests plus release A/B
//! microbenchmarks for [`WaveUpload::pack_speculative_wave_compiled_with_overrides`]
//! on real DSV4.1 `gb202` speculative graphs with `16 KiB` (`4,096 u32`)
//! `sampling_grammar_mask` overrides and one-shot `request_pending_token` seeds.

use std::collections::BTreeMap;

use ember_core::stage::Sampling;
use ember_core::stage_contract::{CompiledGraphStage, DirectSpecOverrides, SlotMask};

use super::direct::mask_le_bytes;
use super::{is_all_byte, WaveResident, WaveUpload};
use crate::contract_spec::SpecWaveInputs;
use crate::contract_stage::{speculative_batch_compiled_with_resident_masks, SpecStageLane};

fn apply_frame_vram(
    img: &mut BTreeMap<u64, u8>,
    frame: &ember_core::Frame,
    plan: &ember_core::LoadPlan,
    dir: &ember_core::Directory,
) {
    for w in frame.writes.iter().filter(|w| w.launch == 0) {
        let va = crate::session::staging_va(w, plan, dir).unwrap();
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
}

fn apply_wave_vram(img: &mut BTreeMap<u64, u8>, wave: &WaveUpload) {
    let arena = wave.arena.as_ref().unwrap();
    for &(va, off, len) in &wave.copies {
        for (i, &b) in arena.get(off, len).iter().enumerate() {
            img.insert(va + i as u64, b);
        }
    }
}

fn gb202_directory() -> ember_core::Directory {
    ember_core::Metadata::parse(
        include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .directory()
    .unwrap()
}

fn gb202_grammar_words(plan: &ember_core::LoadPlan) -> usize {
    let buf = plan
        .buffers
        .iter()
        .find(|b| b.name == "sampling_grammar_mask")
        .expect("gb202 fixture declares sampling_grammar_mask");
    let elems = buf
        .shape
        .get(1..)
        .map_or(1, |s| s.iter().product::<u64>())
        .max(1);
    elems as usize
}

#[test]
fn mask_le_bytes_matches_word_to_le_bytes_across_lengths_and_mutations() {
    let mut scratch = Vec::new();
    for len in [0usize, 1, 7, 8, 9, 15, 16, 33, 7760] {
        let ones = vec![u32::MAX; len];
        let mut expected = Vec::with_capacity(len * 4);
        for &w in &ones {
            expected.extend_from_slice(&w.to_le_bytes());
        }
        let got = mask_le_bytes(&ones, &mut scratch);
        assert_eq!(got, expected.as_slice(), "len={len}");
        assert!(is_all_byte(got, 0xFF), "len={len}");
        if len > 0 {
            let mut probe_positions = vec![0, len / 2, len - 1];
            probe_positions.dedup();
            for pos in probe_positions {
                let mut mutated = ones.clone();
                mutated[pos] ^= 1u32 << (pos % 32);
                let mgot = mask_le_bytes(&mutated, &mut scratch);
                assert!(!is_all_byte(mgot, 0xFF), "len={len} pos={pos}");
                let mut mexp = expected.clone();
                mexp[pos * 4..pos * 4 + 4].copy_from_slice(&mutated[pos].to_le_bytes());
                assert_eq!(mgot, mexp.as_slice(), "len={len} pos={pos}");
            }
        }
    }
}

#[test]
fn pack_speculative_wave_with_grammar_and_pending_overrides_matches_frame_vram_on_gb202() {
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = gb202_directory();
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let words = gb202_grammar_words(&plan);
    let sampling = Sampling::default();

    let slots = [9i64, 2, 13, 5];
    let mut pages: Vec<Vec<i32>> = vec![
        vec![10, 11, 12, 13],
        vec![20, 21],
        vec![30, 31, 32],
        vec![40, 41, 42, 43, 44],
    ];

    let mut mask_slot9 = vec![u32::MAX; words];
    mask_slot9[0] = 0x0000_FFFF;
    mask_slot9[words / 2] = 0x1234_5678;
    let mut mask_slot2 = vec![0xAAAA_5555u32; words];
    let mask_all_ones = vec![u32::MAX; words];

    let mut ref_vram = BTreeMap::new();
    let mut got_vram = BTreeMap::new();
    let mut ref_resident = WaveResident::new(true);
    let mut got_resident = WaveResident::new(true);
    let mut ref_upload = WaveUpload::default();
    let mut got_upload = WaveUpload::default();
    let mut spare_upload = WaveUpload::default();

    // Multi-round parity covering:
    // 0: Cold launch with constrained masks (slots 9, 2), AllOnes override (slot 13),
    //    unoverridden live lane (slot 5), and one-shot request_pending_token seeds.
    // 1: Steady repeat with identical constrained masks -> must elide 100% of masks.
    // 2: Partial byte mutation inside slot 9's constrained mask + page append.
    // 3: Slot 9 returns to AllOnes while slot 2 stays constrained.
    // 4: In-flight window pre-pack (`include_in_flight = true`) with mask change.
    for round in 0..5i64 {
        match round {
            2 => {
                mask_slot9[words / 2] ^= 0x00FF_0000;
                pages[0].push(14);
            }
            3 => {
                mask_slot9.fill(u32::MAX);
            }
            4 => {
                mask_slot2[words - 1] ^= 0x0000_0001;
            }
            _ => {}
        }

        let spec_lanes: Vec<SpecStageLane<'_>> = (0..4)
            .map(|i| SpecStageLane {
                row: i,
                slot: slots[i],
                state_slot: 1 + slots[i],
                generation: 10 + i as i64,
                consumed: 100 + round * 4 + i as i64,
                length: 4,
                pending: 700 + round + i as i64,
                pages: &pages[i],
                seed: 100 + i as u64,
                top_k: 20,
                eos_count: 1,
            })
            .collect();
        let wave = SpecWaveInputs {
            graph: GRAPH,
            lanes: &spec_lanes,
            seq: round + 1,
            budget: 64,
            sampling: &sampling,
            execution_rows: 1,
        };
        let grammar_masks: Vec<(usize, &[u32])> = vec![
            (slots[0] as usize, mask_slot9.as_slice()),
            (slots[1] as usize, mask_slot2.as_slice()),
            (slots[2] as usize, mask_all_ones.as_slice()),
        ];
        let pending_seeds: &[(usize, u32)] = if round == 0 {
            &[(slots[2] as usize, 12345), (slots[0] as usize, 67890)]
        } else {
            &[]
        };
        let overrides = DirectSpecOverrides {
            grammar_words: words,
            grammar_masks: &grammar_masks,
            pending_seeds,
        };

        // Reference path: legacy Frame + mask_write + forced_pending_token_write + pack_frame.
        let mut skip = SlotMask::EMPTY;
        for &(s, _) in &grammar_masks {
            skip.set(s);
        }
        let (mut ref_frame, _) = speculative_batch_compiled_with_resident_masks(
            &compiled,
            contract,
            spec,
            &pkg,
            &plan,
            GRAPH,
            &spec_lanes,
            round + 1,
            64,
            &sampling,
            &[2],
            1,
            skip,
        )
        .unwrap();
        for &(s, tok) in pending_seeds {
            if let Some(w) =
                crate::serve::waves::forced_pending_token_write(&plan, 0, s as i64, tok)
            {
                ref_frame.writes.push(w);
            }
        }
        for &(s, m) in &grammar_masks {
            ref_frame
                .writes
                .push(crate::grammar_serve::mask_write(0, s, words, m));
        }

        let include_in_flight = round == 4;
        if include_in_flight {
            assert!(spare_upload
                .pack_speculative_wave_compiled_with_overrides(
                    &compiled,
                    contract,
                    spec,
                    &pkg,
                    &plan,
                    &wave,
                    &[2],
                    &got_resident,
                    true,
                    overrides,
                )
                .unwrap()
                .is_some());
            // Reference pack against full frame (same in-flight resident state).
            let mut ref_spare = WaveUpload::default();
            assert!(ref_spare
                .pack_frame_resident(&ref_frame, &plan, &dir, &ref_resident, true)
                .unwrap());
            apply_frame_vram(&mut ref_vram, &ref_frame, &plan, &dir);
            apply_wave_vram(&mut got_vram, &spare_upload);
            assert_eq!(got_vram, ref_vram, "round {round} in-flight VRAM mismatch");
            assert_eq!(
                spare_upload.copies.len(),
                ref_spare.copies.len(),
                "round {round} copy count parity"
            );
            spare_upload.synced();
            continue;
        }

        let got_report = got_upload
            .pack_speculative_wave_compiled_with_overrides(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                &wave,
                &[2],
                &got_resident,
                false,
                overrides,
            )
            .unwrap()
            .expect("gb202 speculative wave with overrides must use direct pack");
        assert!(ref_upload
            .pack_frame_resident(&ref_frame, &plan, &dir, &ref_resident, false)
            .unwrap());

        if round == 1 {
            // Unchanged constrained masks must produce zero mask upload bytes.
            let total_uploaded: usize = got_upload.copies.iter().map(|&(_, _, l)| l).sum();
            assert!(
                total_uploaded < words * 4,
                "steady round uploaded {total_uploaded} B (>= one grammar mask row)"
            );
        }

        apply_frame_vram(&mut ref_vram, &ref_frame, &plan, &dir);
        apply_wave_vram(&mut got_vram, &got_upload);
        assert_eq!(got_vram, ref_vram, "round {round} VRAM mismatch");
        assert_eq!(got_report.frame, compiled.completion_frame(round + 1));

        ref_resident.set_in_flight_drain(&mut ref_upload.pending_resident);
        got_resident.set_in_flight_drain(&mut got_upload.pending_resident);
        if round != 3 {
            // Leave round 3 in-flight so round 4 exercises EffectiveSpanCursor.
            ref_resident.commit_synced();
            got_resident.commit_synced();
        }
        ref_upload.synced();
        got_upload.synced();
    }
}

#[test]
fn pack_speculative_wave_with_external_grammar_mask_matches_frame_vram() {
    // Strip `sampling_grammar_mask` from a real gb202 speculative contract so
    // it exercises the external `sampling_grammar_mask` + external
    // `request_pending_token` VA-insertion path on a realistic DSV4.1 LoadPlan.
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (mut pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = gb202_directory();
    let contract_mut = pkg
        .model
        .graphs
        .iter_mut()
        .find(|g| g.name == GRAPH)
        .unwrap();
    contract_mut
        .inputs
        .retain(|inp| inp.name != "sampling_grammar_mask");
    let contract = contract_mut.clone();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&pkg.model.cache));
    let words = gb202_grammar_words(&plan);
    let sampling = Sampling::default();

    let pages0 = [10i32, 11];
    let pages1 = [20i32, 21, 22];
    let spec_lanes = [
        SpecStageLane {
            row: 0,
            slot: 6,
            state_slot: 7,
            generation: 5,
            consumed: 40,
            length: 4,
            pending: 99,
            pages: &pages0,
            seed: 1,
            top_k: 20,
            eos_count: 1,
        },
        SpecStageLane {
            row: 1,
            slot: 2,
            state_slot: 3,
            generation: 6,
            consumed: 50,
            length: 4,
            pending: 100,
            pages: &pages1,
            seed: 2,
            top_k: 20,
            eos_count: 1,
        },
    ];
    let wave = SpecWaveInputs {
        graph: GRAPH,
        lanes: &spec_lanes,
        seq: 1,
        budget: 64,
        sampling: &sampling,
        execution_rows: 1,
    };
    let mut mask_a = vec![u32::MAX; words];
    mask_a[3] = 0xDEAD_BEEF;
    let mask_b = vec![0x5555_AAAAu32; words];
    let grammar_masks: &[(usize, &[u32])] = &[(6, &mask_a), (2, &mask_b)];
    let pending_seeds: &[(usize, u32)] = &[(6, 777), (2, 888)];
    let overrides = DirectSpecOverrides {
        grammar_words: words,
        grammar_masks,
        pending_seeds,
    };

    let (mut ref_frame, _) = speculative_batch_compiled_with_resident_masks(
        &compiled,
        &contract,
        spec,
        &pkg,
        &plan,
        GRAPH,
        &spec_lanes,
        1,
        64,
        &sampling,
        &[2],
        1,
        SlotMask::EMPTY,
    )
    .unwrap();
    for &(s, tok) in pending_seeds {
        if let Some(w) = crate::serve::waves::forced_pending_token_write(&plan, 0, s as i64, tok) {
            ref_frame.writes.push(w);
        }
    }
    for &(s, m) in grammar_masks {
        ref_frame
            .writes
            .push(crate::grammar_serve::mask_write(0, s, words, m));
    }

    let mut resident = WaveResident::new(true);
    let mut upload = WaveUpload::default();
    assert!(upload
        .pack_speculative_wave_compiled_with_overrides(
            &compiled,
            &contract,
            spec,
            &pkg,
            &plan,
            &wave,
            &[2],
            &resident,
            false,
            overrides,
        )
        .unwrap()
        .is_some());

    let mut ref_vram = BTreeMap::new();
    let mut got_vram = BTreeMap::new();
    apply_frame_vram(&mut ref_vram, &ref_frame, &plan, &dir);
    apply_wave_vram(&mut got_vram, &upload);
    assert_eq!(got_vram, ref_vram);

    // Second round: unchanged external masks elided cleanly by WaveResident.
    resident.set_in_flight_drain(&mut upload.pending_resident);
    resident.commit_synced();
    upload.synced();
    let wave2 = SpecWaveInputs { seq: 2, ..wave };
    let overrides2 = DirectSpecOverrides {
        grammar_words: words,
        grammar_masks,
        pending_seeds: &[],
    };
    assert!(upload
        .pack_speculative_wave_compiled_with_overrides(
            &compiled,
            &contract,
            spec,
            &pkg,
            &plan,
            &wave2,
            &[2],
            &resident,
            false,
            overrides2,
        )
        .unwrap()
        .is_some());
    let uploaded_bytes: usize = upload.copies.iter().map(|&(_, _, l)| l).sum();
    assert!(
        uploaded_bytes < words * 4,
        "external masks should be resident-elided on repeat round ({uploaded_bytes} B)"
    );
}

#[test]
#[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_dsv41_spec_wave_with_grammar_overrides_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = gb202_directory();
    let staging = crate::session::StagingIndex::new(&plan, &dir);
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let words = gb202_grammar_words(&plan);
    let sampling = Sampling::default();

    struct Workload {
        name: &'static str,
        lanes: usize,
        constrained: usize,
        mutating_per_round: usize,
        with_pending_seed: bool,
        iters: usize,
    }
    let workloads = [
        Workload {
            name: "DSV4.1 Narrow C4 tool-calling (steady constrained masks)",
            lanes: 4,
            constrained: 4,
            mutating_per_round: 0,
            with_pending_seed: false,
            iters: 2_000,
        },
        Workload {
            name: "DSV4.1 Narrow C8 tool-calling (steady constrained masks)",
            lanes: 8,
            constrained: 8,
            mutating_per_round: 0,
            with_pending_seed: false,
            iters: 1_500,
        },
        Workload {
            name: "DSV4.1 Narrow C16 tool-calling (4/16 masks changing)",
            lanes: 16,
            constrained: 16,
            mutating_per_round: 4,
            with_pending_seed: false,
            iters: 1_000,
        },
        Workload {
            name: "DSV4.1 Narrow C16 post-restore (16/16 changing + 4 pending seeds)",
            lanes: 16,
            constrained: 16,
            mutating_per_round: 16,
            with_pending_seed: true,
            iters: 800,
        },
        Workload {
            name: "DSV4.1 Wide HeteroMain C16/rank DSML (8 constrained, 4 changing)",
            lanes: 16,
            constrained: 8,
            mutating_per_round: 4,
            with_pending_seed: false,
            iters: 1_000,
        },
    ];

    eprintln!(
        "\n=== DSV4.1 Speculative Grammar+Pending Override Staging A/B ({GRAPH}, mask={} B/lane) ===",
        words * 4
    );
    for w in workloads {
        let pages: Vec<Vec<i32>> = (0..w.lanes)
            .map(|i| (0..24).map(|p| (i * 32 + p) as i32).collect())
            .collect();
        let mut masks_a: Vec<Vec<u32>> = (0..w.constrained)
            .map(|i| {
                let mut m = vec![u32::MAX; words];
                m[i % words] = 0x00FF_00FF ^ (i as u32);
                m
            })
            .collect();
        let mut masks_b = masks_a.clone();
        for (i, m) in masks_b.iter_mut().enumerate().take(w.mutating_per_round) {
            m[(i + 7) % words] ^= 0x0F0F_0000;
        }
        let pending_seeds: Vec<(usize, u32)> = if w.with_pending_seed {
            (0..4).map(|i| (i * 3, 5000 + i as u32)).collect()
        } else {
            Vec::new()
        };

        let make_lanes = |round: i64| -> Vec<SpecStageLane<'_>> {
            (0..w.lanes)
                .map(|i| SpecStageLane {
                    row: i,
                    slot: i as i64,
                    state_slot: 1 + i as i64,
                    generation: 10 + i as i64,
                    consumed: 512 + round,
                    length: 4,
                    pending: 42 + round,
                    pages: &pages[i],
                    seed: i as u64,
                    top_k: 20,
                    eos_count: 1,
                })
                .collect()
        };

        // Warm both arms so pinned arenas & WaveResident reach steady state.
        let mut ref_res = WaveResident::new(true);
        let mut ref_up = WaveUpload::default();
        let mut got_res = WaveResident::new(true);
        let mut got_up = WaveUpload::default();
        {
            let lanes = make_lanes(0);
            let gm: Vec<(usize, &[u32])> = (0..w.constrained)
                .map(|i| (i, masks_a[i].as_slice()))
                .collect();
            let mut skip = SlotMask::EMPTY;
            for &(s, _) in &gm {
                skip.set(s);
            }
            let (mut f, _) = speculative_batch_compiled_with_resident_masks(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                GRAPH,
                &lanes,
                1,
                64,
                &sampling,
                &[2],
                1,
                skip,
            )
            .unwrap();
            for &(s, m) in &gm {
                f.writes
                    .push(crate::grammar_serve::mask_write(0, s, words, m));
            }
            assert!(ref_up
                .pack_frame_resident_indexed(&f, &staging, &ref_res, false)
                .unwrap());
            ref_res.set_in_flight_drain(&mut ref_up.pending_resident);
            ref_res.commit_synced();
            ref_up.synced();

            let wave = SpecWaveInputs {
                graph: GRAPH,
                lanes: &lanes,
                seq: 1,
                budget: 64,
                sampling: &sampling,
                execution_rows: 1,
            };
            assert!(got_up
                .pack_speculative_wave_compiled_with_overrides(
                    &compiled,
                    contract,
                    spec,
                    &pkg,
                    &plan,
                    &wave,
                    &[2],
                    &got_res,
                    false,
                    DirectSpecOverrides {
                        grammar_words: words,
                        grammar_masks: &gm,
                        pending_seeds: &pending_seeds,
                    },
                )
                .unwrap()
                .is_some());
            got_res.set_in_flight_drain(&mut got_up.pending_resident);
            got_res.commit_synced();
            got_up.synced();
        }

        // Benchmark Legacy Frame fallback (BEFORE)
        let t_ref = Instant::now();
        let mut ref_bytes_acc = 0usize;
        for it in 0..w.iters {
            let round = (it + 2) as i64;
            let lanes = make_lanes(round);
            let active_masks = if it % 2 == 0 { &masks_b } else { &masks_a };
            let gm: Vec<(usize, &[u32])> = (0..w.constrained)
                .map(|i| (i, active_masks[i].as_slice()))
                .collect();
            let mut skip = ref_res.resident_all_ones_mask_slots_indexed(&staging, false);
            for &(s, _) in &gm {
                skip.set(s);
            }
            let (mut f, _) = speculative_batch_compiled_with_resident_masks(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                GRAPH,
                &lanes,
                round,
                64,
                &sampling,
                &[2],
                1,
                skip,
            )
            .unwrap();
            for &(s, tok) in &pending_seeds {
                if let Some(wr) =
                    crate::serve::waves::forced_pending_token_write(&plan, 0, s as i64, tok)
                {
                    f.writes.push(wr);
                }
            }
            for &(s, m) in &gm {
                f.writes
                    .push(crate::grammar_serve::mask_write(0, s, words, m));
            }
            assert!(ref_up
                .pack_frame_resident_indexed(&f, &staging, &ref_res, false)
                .unwrap());
            ref_bytes_acc += ref_up.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
            ref_res.set_in_flight_drain(&mut ref_up.pending_resident);
            ref_res.commit_synced();
            ref_up.synced();
        }
        let dt_ref_us = t_ref.elapsed().as_secs_f64() * 1e6 / w.iters as f64;
        black_box(ref_bytes_acc);

        // Benchmark Direct VA-ordered Pinned Upload (AFTER)
        let t_got = Instant::now();
        let mut got_bytes_acc = 0usize;
        for it in 0..w.iters {
            let round = (it + 2) as i64;
            let lanes = make_lanes(round);
            let active_masks = if it % 2 == 0 { &masks_b } else { &masks_a };
            let gm: Vec<(usize, &[u32])> = (0..w.constrained)
                .map(|i| (i, active_masks[i].as_slice()))
                .collect();
            let wave = SpecWaveInputs {
                graph: GRAPH,
                lanes: &lanes,
                seq: round,
                budget: 64,
                sampling: &sampling,
                execution_rows: 1,
            };
            assert!(got_up
                .pack_speculative_wave_compiled_with_overrides(
                    &compiled,
                    contract,
                    spec,
                    &pkg,
                    &plan,
                    &wave,
                    &[2],
                    &got_res,
                    false,
                    DirectSpecOverrides {
                        grammar_words: words,
                        grammar_masks: &gm,
                        pending_seeds: &pending_seeds,
                    },
                )
                .unwrap()
                .is_some());
            got_bytes_acc += got_up.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
            got_res.set_in_flight_drain(&mut got_up.pending_resident);
            got_res.commit_synced();
            got_up.synced();
        }
        let dt_got_us = t_got.elapsed().as_secs_f64() * 1e6 / w.iters as f64;
        black_box(got_bytes_acc);
        assert_eq!(
            got_bytes_acc, ref_bytes_acc,
            "uploaded H2D bytes must match"
        );

        // Keep masks_a mutable borrow alive until end (satisfy unused_mut cleanly).
        masks_a[0][0] ^= 0;

        eprintln!(
            "  {:<74} | before={:7.2} us | after={:6.2} us | speedup={:5.2}x | h2d_bytes/rd={}",
            w.name,
            dt_ref_us,
            dt_got_us,
            dt_ref_us / dt_got_us,
            got_bytes_acc / w.iters
        );
    }
}
