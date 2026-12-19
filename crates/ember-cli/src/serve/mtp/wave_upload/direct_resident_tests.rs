//! Differential oracle tests and scale microbenchmarks for `WaveResident`'s
//! sorted `in_flight` overlay, multi-table `UniformTableCache` /
//! `LiveStateTableCache` skip paths, `ResidentValue::LiveStateRow`, and
//! `EffectiveSpanCursor` BTree re-seeking.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use ember_core::plan::{BufferBinding, LoadPlan};
use ember_core::stage::Sampling;
use ember_core::stage_contract::{
    CompiledGraphStage, DirectSpecOverrides, DirectSpecSink, StagedWrite,
};
use ember_core::{ContractInput, GraphContract};

use super::resident_cache::{decode_canonical_live_state_row, fill_live_state_row_bytes};
use super::{LookupView, PendingResidentOp, ResidentValue, WaveResident, WaveUpload};
use crate::contract_spec::SpecWaveInputs;
use crate::contract_stage::{speculative_state_slot, PackageContracts, SpecStageLane};

fn apply_frame_vram(img: &mut BTreeMap<u64, u8>, frame: &ember_core::Frame, plan: &LoadPlan) {
    for w in frame.writes.iter().filter(|w| w.launch == 0) {
        let va = match w.alloc.as_deref() {
            Some(name) => {
                let alloc = plan
                    .allocations
                    .iter()
                    .find(|a| a.name == name)
                    .expect("frame write allocation exists");
                alloc.va + w.offset
            }
            None => {
                let buf = plan
                    .buffers
                    .iter()
                    .find(|b| b.name == w.buffer)
                    .expect("frame write buffer exists");
                let dev = buf.device.as_deref().expect("buffer device");
                let alloc = plan
                    .allocations
                    .iter()
                    .find(|a| a.name == dev)
                    .expect("buffer allocation");
                alloc.va + buf.offset.expect("buffer offset") + w.offset
            }
        };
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
    let arena = wave.arena.as_ref().expect("pinned arena allocated");
    for &(va, off, len) in &wave.copies {
        for (i, &b) in arena.get(off, len).iter().enumerate() {
            img.insert(va + i as u64, b);
        }
    }
}

/// Construct a clean, non-overlapping DSV4.1-shaped `PackageContracts` +
/// `LoadPlan` scaled up to `conc = 256` slots and `max_pages` KV pages per
/// slot, optionally including all 6 legacy `copy_*` uniform tables and
/// `draft_page_tables`.
fn make_wide_spec_fixture(
    graph_name: &str,
    conc: u64,
    max_pages: u64,
    grammar_words: u64,
    full_copy_tables: bool,
) -> (PackageContracts, LoadPlan) {
    let (mut pkg, mut plan) = crate::contract_spec::measured_packed_gb202(&[graph_name]);
    let mut base_alloc = plan.allocations[0].clone();
    plan.concurrency = conc;
    plan.buffers.clear();
    plan.allocations.clear();

    let mut cur_off = 0u64;
    let mut add_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
        let off = cur_off;
        plan.buffers.push(BufferBinding {
            name: name.to_string(),
            capacity: cap,
            dtype: dtype.to_string(),
            shape,
            device: Some("wide_stage".to_string()),
            offset: Some(off),
            arena_selector: None,
        });
        cur_off = (cur_off + cap.max(64) + 63) & !63;
    };

    add_buf("submission_sequence", "int64", vec![1], 8);
    add_buf("frame_index", "int32", vec![1], 4);
    add_buf("row_slot_ids", "int32", vec![conc], conc * 4);
    add_buf("row_generations", "int64", vec![conc], conc * 8);
    add_buf("live_rows", "int32", vec![1], 4);
    add_buf("sample_enabled", "int32", vec![conc], conc * 4);
    add_buf(
        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
        "int32",
        vec![conc],
        conc * 4,
    );
    add_buf("request_state_rows", "int64", vec![conc, 8], conc * 64);
    add_buf(
        "sampling_grammar_mask",
        "int32",
        vec![conc, grammar_words],
        conc * grammar_words * 4,
    );
    if full_copy_tables {
        add_buf("copy_token_ids", "int32", vec![conc, 4], conc * 16);
        add_buf("copy_token_count", "int32", vec![conc, 1], conc * 4);
        add_buf("copy_expected_consumed", "int64", vec![conc, 4], conc * 32);
        add_buf("copy_generation", "int64", vec![conc, 1], conc * 8);
        add_buf("copy_grammar_mask", "int32", vec![conc, 16], conc * 64);
        add_buf("copy_grammar_mask_count", "int32", vec![conc, 1], conc * 4);
        add_buf(
            "draft_page_tables",
            "int32",
            vec![conc, max_pages],
            conc * max_pages * 4,
        );
    }
    add_buf(
        "page_tables",
        "int32",
        vec![conc, max_pages],
        conc * max_pages * 4,
    );
    add_buf(
        "completion_records",
        "int64",
        vec![2, conc, 32],
        2 * conc * 32 * 8,
    );

    base_alloc.name = "wide_stage".to_string();
    base_alloc.size = cur_off + 4096;
    base_alloc.declared = cur_off + 4096;
    base_alloc.va = 0x7000_0000_0000;
    plan.allocations.push(base_alloc);

    let mut inputs = vec![
        ContractInput {
            name: "row_slot_ids".into(),
            source: 2,
            indexing: ember_core::stage_contract::indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        },
        ContractInput {
            name: "row_generations".into(),
            source: 3,
            indexing: ember_core::stage_contract::indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "live_rows".into(),
            source: 4,
            indexing: ember_core::stage_contract::indexing::SCALAR,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "sample_enabled".into(),
            source: 6,
            indexing: ember_core::stage_contract::indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.into(),
            source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
            indexing: ember_core::stage_contract::indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "request_state_rows".into(),
            source: 15,
            indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "sampling_grammar_mask".into(),
            source: 29,
            indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        },
        ContractInput {
            name: "page_tables".into(),
            source: 14,
            indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        },
    ];
    if full_copy_tables {
        inputs.extend([
            ContractInput {
                name: "copy_token_ids".into(),
                source: 31,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "copy_token_count".into(),
                source: 32,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "copy_expected_consumed".into(),
                source: 33,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "copy_generation".into(),
                source: 34,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "copy_grammar_mask".into(),
                source: 35,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "copy_grammar_mask_count".into(),
                source: 36,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "draft_page_tables".into(),
                source: 14,
                indexing: ember_core::stage_contract::indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
        ]);
    }

    let graph: &mut GraphContract = pkg
        .model
        .graphs
        .iter_mut()
        .find(|g| g.name == graph_name)
        .expect("graph added");
    graph.inputs = inputs;
    graph.state_rows_per_request = 8;

    pkg.model.cache.page_tables.clear();
    pkg.model
        .cache
        .page_tables
        .push(ember_core::contract::PageTableView {
            buffer: "page_tables".into(),
            page_offset: 0,
        });
    if full_copy_tables {
        pkg.model
            .cache
            .page_tables
            .push(ember_core::contract::PageTableView {
                buffer: "draft_page_tables".into(),
                page_offset: 0,
            });
    }

    (pkg, plan)
}

#[test]
fn live_state_row_codec_and_diff_match_byte_oracle() {
    for len in [8usize, 64, 128, 320] {
        let max_cols = len / 8;
        for state_slot in [0i64, 1, 7, 1024] {
            for live_cols in 1..=max_cols.min(8) {
                let mut bytes = vec![0u8; len];
                fill_live_state_row_bytes(&mut bytes, state_slot, live_cols);
                let decoded = decode_canonical_live_state_row(&bytes)
                    .expect("canonical non-negative live state row must decode");
                assert_eq!(decoded, (state_slot, live_cols as u32, len as u32));
                let rv = ResidentValue::from_live_state_slice(&bytes);
                assert!(matches!(rv, ResidentValue::LiveStateRow { .. }));
                assert_eq!(rv.diff_subrange(&bytes), None);

                // Mutating any single byte must match the brute-force oracle.
                for pos in [0, 7, live_cols * 8 - 1, len - 1] {
                    let mut mutated = bytes.clone();
                    mutated[pos] ^= 0x5A;
                    assert_eq!(
                        rv.diff_subrange(&mutated),
                        Some((pos, pos + 1)),
                        "len={len} state_slot={state_slot} live_cols={live_cols} pos={pos}"
                    );
                }
            }
        }
    }

    // Negative state_slot and trailing non-zero words must decline canonical encoding.
    let mut neg = vec![0u8; 64];
    fill_live_state_row_bytes(&mut neg, -1, 4);
    assert_eq!(decode_canonical_live_state_row(&neg), None);
    assert!(matches!(
        ResidentValue::from_live_state_slice(&neg),
        ResidentValue::Bytes(_)
    ));

    let mut dirty_tail = vec![0u8; 64];
    fill_live_state_row_bytes(&mut dirty_tail, 5, 2);
    dirty_tail[56] = 1;
    assert_eq!(decode_canonical_live_state_row(&dirty_tail), None);
}

#[test]
fn sorted_in_flight_effective_views_and_table_masks_match_oracle() {
    // Deterministic PRNG verifying `WaveResident` with sorted `in_flight` +
    // `UniformTableCache` + `LiveStateTableCache` against a brute-force map
    // oracle across Set, Patch, Append, ClearOverlap (including shrunk-span
    // TombstonedForPrepack), invalidate_spans, and commit_synced.
    let mut seed = 0xD5A1_4200_1234_5678u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    const TABLE_BASE: u64 = 0x10_0000;
    const ROW_BYTES: usize = 64;
    const SLOTS: u64 = 32;

    let mut resident = WaveResident::new(true);
    let mut oracle_committed: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut oracle_in_flight: BTreeMap<u64, Option<Vec<u8>>> = BTreeMap::new();
    // Tracks spans visible to prepacks (tombstones hide committed).
    let mut oracle_prepack: BTreeMap<u64, Option<Vec<u8>>> = BTreeMap::new();

    for step in 0..160usize {
        let mut ops = Vec::new();
        oracle_in_flight.clear();
        oracle_prepack.clear();

        let op_count = (next_u64() % 6) as usize;
        for _ in 0..op_count {
            let slot = (next_u64() % SLOTS) as usize;
            let va = TABLE_BASE + (slot as u64) * ROW_BYTES as u64;
            match next_u64() % 5 {
                0 => {
                    // Uniform 0xFF
                    ops.push(PendingResidentOp::Set(
                        va,
                        ResidentValue::AllOnes(ROW_BYTES),
                    ));
                    oracle_in_flight.insert(va, Some(vec![0xFF; ROW_BYTES]));
                    oracle_prepack.insert(va, Some(vec![0xFF; ROW_BYTES]));
                }
                1 => {
                    // Uniform 0x00
                    ops.push(PendingResidentOp::Set(
                        va,
                        ResidentValue::AllZeros(ROW_BYTES),
                    ));
                    oracle_in_flight.insert(va, Some(vec![0x00; ROW_BYTES]));
                    oracle_prepack.insert(va, Some(vec![0x00; ROW_BYTES]));
                }
                2 => {
                    // Canonical LiveStateRow
                    let mut bytes = vec![0u8; ROW_BYTES];
                    fill_live_state_row_bytes(&mut bytes, (slot as i64) * 8 + 1, 4);
                    ops.push(PendingResidentOp::Set(
                        va,
                        ResidentValue::from_live_state_slice(&bytes),
                    ));
                    oracle_in_flight.insert(va, Some(bytes.clone()));
                    oracle_prepack.insert(va, Some(bytes));
                }
                3 => {
                    // Non-uniform Bytes or Patch/Append when committed is Bytes
                    let mut bytes = vec![0x42u8; ROW_BYTES];
                    bytes[0] = (step & 0xFF) as u8;
                    bytes[ROW_BYTES - 1] = (slot & 0xFF) as u8;
                    ops.push(PendingResidentOp::Set(
                        va,
                        ResidentValue::Bytes(bytes.clone()),
                    ));
                    oracle_in_flight.insert(va, Some(bytes.clone()));
                    oracle_prepack.insert(va, Some(bytes));
                }
                _ => {
                    // ClearOverlap across 1-2 slots (aligned or unaligned)
                    let off = next_u64() % 32;
                    let cva = va + off;
                    let clen = 48usize;
                    let cend = cva + clen as u64;
                    ops.push(PendingResidentOp::ClearOverlap(cva, clen));
                    // Mirror ClearOverlap on oracle_prepack & oracle_in_flight
                    let mut keys: Vec<u64> = oracle_committed
                        .keys()
                        .chain(oracle_in_flight.keys())
                        .copied()
                        .collect();
                    keys.sort_unstable();
                    keys.dedup();
                    for k in keys {
                        let cur_eff =
                            oracle_prepack.get(&k).and_then(|o| o.as_ref()).or_else(|| {
                                if oracle_prepack.contains_key(&k) {
                                    None
                                } else {
                                    oracle_committed.get(&k)
                                }
                            });
                        let eff_overlaps =
                            cur_eff.is_some_and(|v| k < cend && k + (v.len() as u64) > cva);
                        if eff_overlaps {
                            oracle_prepack.insert(k, None);
                            oracle_in_flight.insert(k, None);
                        } else if oracle_committed
                            .get(&k)
                            .is_some_and(|v| k < cend && k + (v.len() as u64) > cva)
                        {
                            oracle_prepack.insert(k, None);
                            oracle_in_flight.entry(k).or_insert(None);
                        }
                    }
                }
            }
        }

        resident.set_in_flight(ops);

        // Verify uniform masks (both 0xFF and 0x00) and live-state table
        // against the brute-force oracle for both `include_in_flight = false`
        // and `include_in_flight = true`.
        for include_in_flight in [false, true] {
            let ff_mask =
                resident.uniform_table_mask(TABLE_BASE, ROW_BYTES, SLOTS, 0xFF, include_in_flight);
            let zz_mask =
                resident.uniform_table_mask(TABLE_BASE, ROW_BYTES, SLOTS, 0x00, include_in_flight);
            let (ls_guard, ls_dirty) = resident
                .prepare_live_state_table(TABLE_BASE, ROW_BYTES, SLOTS, include_in_flight)
                .expect("valid table");

            for slot in 0..SLOTS as usize {
                let va = TABLE_BASE + (slot as u64) * ROW_BYTES as u64;
                let expected_bytes: Option<&Vec<u8>> = if include_in_flight {
                    match oracle_prepack.get(&va) {
                        Some(opt) => opt.as_ref(),
                        None => oracle_committed.get(&va),
                    }
                } else {
                    oracle_committed.get(&va)
                };

                let exp_ff = expected_bytes
                    .is_some_and(|b| b.len() >= ROW_BYTES && b.iter().all(|&x| x == 0xFF));
                let exp_zz = expected_bytes
                    .is_some_and(|b| b.len() >= ROW_BYTES && b.iter().all(|&x| x == 0x00));
                assert_eq!(
                    ff_mask.contains(slot),
                    exp_ff,
                    "step={step} slot={slot} include_in_flight={include_in_flight} 0xFF mismatch"
                );
                assert_eq!(
                    zz_mask.contains(slot),
                    exp_zz,
                    "step={step} slot={slot} include_in_flight={include_in_flight} 0x00 mismatch"
                );

                // Live-state cache check: if not marked dirty and cache reports a hit,
                // it MUST equal the exact oracle bytes.
                let mut probe_row = vec![0u8; ROW_BYTES];
                fill_live_state_row_bytes(&mut probe_row, (slot as i64) * 8 + 1, 4);
                let is_dirty = ls_dirty.is_some_and(|d| d.contains(slot));
                let cache_hit = !is_dirty
                    && ls_guard
                        .as_ref()
                        .is_some_and(|c| c.matches_slot(slot, (slot as i64) * 8 + 1, 4));
                if cache_hit {
                    assert_eq!(
                        expected_bytes.map(Vec::as_slice),
                        Some(probe_row.as_slice()),
                        "step={step} slot={slot} include_in_flight={include_in_flight} live_state false hit"
                    );
                }

                // Point lookup check via `lookup_disjoint_view`.
                match (
                    resident.lookup_disjoint_view(va, ROW_BYTES, include_in_flight),
                    expected_bytes,
                ) {
                    (LookupView::Present(view), Some(exp)) => {
                        assert_eq!(view.diff_subrange(exp), None);
                    }
                    (LookupView::Absent, None) => {}
                    (got, exp) => panic!(
                        "step={step} slot={slot} include_in_flight={include_in_flight}: view mismatch (present={}, exp={})",
                        matches!(got, LookupView::Present(_)),
                        exp.is_some()
                    ),
                }
            }
        }
        if step == 0 {
            for cut in [0usize, 1, 4, 63, 64, 65, 127, 128, 255, 256, 511, 512, 600] {
                let trunc = ember_core::stage_contract::SlotMask::ALL.truncate(cut);
                for s in 0..ember_core::stage_contract::SlotMask::CAPACITY {
                    assert_eq!(trunc.contains(s), s < cut, "truncate({cut}) bit {s}");
                }
            }
        }

        // Commit into committed on 75% of steps; drop uncommitted on 25%.
        if step % 4 != 3 {
            resident.commit_synced();
            for (k, opt) in std::mem::take(&mut oracle_in_flight) {
                match opt {
                    Some(v) => {
                        oracle_committed.insert(k, v);
                    }
                    None => {
                        oracle_committed.remove(&k);
                    }
                }
            }
            // Periodically exercise `invalidate_spans`.
            if step % 7 == 0 {
                let s0 = next_u64() % SLOTS;
                let span_va = TABLE_BASE + s0 * ROW_BYTES as u64;
                let span_len = ROW_BYTES * 2;
                resident.invalidate_spans(&[(span_va, 0, span_len)]);
                let span_end = span_va + span_len as u64;
                oracle_committed.retain(|&k, v| !(k < span_end && k + (v.len() as u64) > span_va));
            }
        }
    }
}

#[test]
fn wide_256_direct_pack_table_skip_live_state_and_page0_append_match_reference() {
    const GRAPH: &str = "packed-speculative256x8-drafts5-tokens1024";
    const CONC: usize = 256;
    const GRAMMAR_WORDS: usize = 16;

    let (pkg, plan) = make_wide_spec_fixture(GRAPH, CONC as u64, 64, GRAMMAR_WORDS as u64, true);
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let sampling = Sampling::default();

    // Start with 255 lanes; lane 0 starts with single page `[0]` to exercise
    // the page-0 `AllZeros(4)` append trap fix.
    let mut pages: Vec<Vec<i32>> = (0..CONC)
        .map(|slot| {
            if slot == 0 {
                vec![0i32]
            } else {
                (0..12).map(|p| (slot * 16 + p) as i32 + 1).collect()
            }
        })
        .collect();
    let mut state_slots: Vec<i64> = (0..CONC)
        .map(|s| speculative_state_slot(s as i64, 8))
        .collect();

    let mut ref_vram = BTreeMap::new();
    let mut got_vram = BTreeMap::new();
    let mut resident = WaveResident::new(true);
    let mut active = WaveUpload::default();
    let mut spare = WaveUpload::default();

    let mut constrained_masks: Vec<Vec<u32>> = (0..16)
        .map(|i| {
            let mut m = vec![u32::MAX; GRAMMAR_WORDS];
            m[i % GRAMMAR_WORDS] = 0x00FF_00FF ^ (i as u32);
            m
        })
        .collect();

    for round in 0..7i64 {
        let lane_count = if round < 3 { 255 } else { 256 };
        let execution_rows = if round >= 4 { 6u64 } else { 8u64 };
        match round {
            2 => {
                // Page-0 single-page lane appends page 1 -> must emit `Append`!
                pages[0].push(1);
                pages[10].push(900);
            }
            3 => {
                // Lane 5 reuses a parked state_slot; lane 255 joins for the first time.
                state_slots[5] = 4096;
            }
            4 => {
                // Interior mutation on lane 7 with unchanged generation must be caught.
                pages[7][0] = 9999;
                constrained_masks[0][0] ^= 0x0000_00F0;
            }
            5 => {
                // Surgical `invalidate_spans` on lane 12's grammar mask & state row
                // after committing in-flight.
                resident.commit_synced();
                active.synced();
                let gm_buf = plan
                    .buffers
                    .iter()
                    .find(|b| b.name == "sampling_grammar_mask")
                    .unwrap();
                let sr_buf = plan
                    .buffers
                    .iter()
                    .find(|b| b.name == "request_state_rows")
                    .unwrap();
                let alloc_va = plan.allocations[0].va;
                let gm_va = alloc_va + gm_buf.offset.unwrap() + 12 * (GRAMMAR_WORDS as u64 * 4);
                let sr_va = alloc_va + sr_buf.offset.unwrap() + 12 * 64;
                resident.invalidate_spans(&[(gm_va, 0, GRAMMAR_WORDS * 4), (sr_va, 0, 64)]);
            }
            _ => {}
        }

        let lanes: Vec<SpecStageLane<'_>> = (0..lane_count)
            .map(|slot| SpecStageLane {
                row: slot,
                slot: slot as i64,
                state_slot: state_slots[slot],
                generation: 100 + slot as i64,
                consumed: 64 + round * 4,
                length: 6,
                pending: -1,
                pages: &pages[slot],
                seed: slot as u64,
                top_k: 20,
                eos_count: 1,
            })
            .collect();

        let gm_overrides: Vec<(usize, &[u32])> = if round == 3 || round == 4 {
            (0..16)
                .map(|i| (i * 8 + 1, constrained_masks[i].as_slice()))
                .collect()
        } else {
            Vec::new()
        };

        let seq = 500 + round;
        let (mut ref_frame, ref_report) = crate::contract_stage::speculative_batch(
            &pkg,
            &plan,
            GRAPH,
            &lanes,
            seq,
            64,
            &sampling,
            &[2],
            execution_rows,
        )
        .unwrap();
        for &(slot, mask) in &gm_overrides {
            ref_frame.writes.push(crate::grammar_serve::mask_write(
                0,
                slot,
                GRAMMAR_WORDS,
                mask,
            ));
        }
        apply_frame_vram(&mut ref_vram, &ref_frame, &plan);

        let include_in_flight = round > 0 && round != 5;
        let uploader = if include_in_flight {
            &mut spare
        } else {
            &mut active
        };
        let wave = SpecWaveInputs {
            graph: GRAPH,
            lanes: &lanes,
            seq,
            budget: 64,
            sampling: &sampling,
            execution_rows,
        };
        let got_report = uploader
            .pack_speculative_wave_compiled_with_overrides(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                &wave,
                &[2],
                &resident,
                include_in_flight,
                DirectSpecOverrides {
                    grammar_words: GRAMMAR_WORDS,
                    grammar_masks: &gm_overrides,
                    pending_seeds: &[],
                },
            )
            .unwrap()
            .expect("direct compiled pack must succeed");

        assert_eq!(got_report.bytes, ref_report.bytes, "round {round} bytes");
        assert_eq!(got_report.frame, ref_report.frame, "round {round} frame");

        if round == 2 {
            let pt_buf = plan
                .buffers
                .iter()
                .find(|b| b.name == "page_tables")
                .unwrap();
            let slot0_pt_va = plan.allocations[0].va + pt_buf.offset.unwrap();
            assert!(
                uploader.pending_resident.iter().any(|op| matches!(
                    op,
                    PendingResidentOp::Append { va, prev_len: 4, tail }
                        if *va == slot0_pt_va && tail.len() == 4
                )),
                "page-0 [0] -> [0, 1] must use PendingResidentOp::Append"
            );
        }

        if include_in_flight {
            resident.commit_synced();
            active.synced();
            std::mem::swap(&mut active, &mut spare);
        }
        apply_wave_vram(&mut got_vram, &active);
        assert_eq!(got_vram, ref_vram, "VRAM image diverged at round {round}");
        resident.set_in_flight_drain(&mut active.pending_resident);
        active.unsynced = true;
    }
}

#[test]
fn table_skip_preserves_alloc_size_bounds_refusal() {
    const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";
    let (pkg, mut plan) = make_wide_spec_fixture(GRAPH, 16, 16, 16, false);
    // Warm slot 0 into resident first on a valid plan.
    let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
    let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
    let compiled_ok = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let sampling = Sampling::default();
    let pages = [1i32, 2, 3, 4];
    let lanes = [SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: 1,
        generation: 1,
        consumed: 8,
        length: 4,
        pending: -1,
        pages: &pages,
        seed: 0,
        top_k: 20,
        eos_count: 1,
    }];
    let wave = SpecWaveInputs {
        graph: GRAPH,
        lanes: &lanes,
        seq: 1,
        budget: 64,
        sampling: &sampling,
        execution_rows: 8,
    };
    let mut resident = WaveResident::new(true);
    let mut upload = WaveUpload::default();
    assert!(upload
        .pack_speculative_wave_compiled(
            &compiled_ok,
            contract,
            spec,
            &pkg,
            &plan,
            &wave,
            &[2],
            &resident,
            false,
        )
        .unwrap()
        .is_some());
    resident.set_in_flight_drain(&mut upload.pending_resident);
    resident.commit_synced();
    upload.synced();

    // Now shrink allocation size below `sampling_grammar_mask` end; table-level
    // skip MUST NOT bypass the typed `alloc_size` bounds refusal.
    let gm_off = plan
        .buffers
        .iter()
        .find(|b| b.name == "sampling_grammar_mask")
        .unwrap()
        .offset
        .unwrap();
    plan.allocations[0].size = gm_off + 4;
    let compiled_bad = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let err = upload
        .pack_speculative_wave_compiled(
            &compiled_bad,
            contract,
            spec,
            &pkg,
            &plan,
            &wave,
            &[2],
            &resident,
            false,
        )
        .expect_err("truncated alloc_size must still error even when slot is resident");
    assert!(
        err.to_string().contains("exceeds its"),
        "unexpected error: {err:#}"
    );
}

/// CPU `--release` microbenchmark across C1..C1024 (`B=1, 32, 64, 256`,
/// `P=24, 512, 1536`) comparing `NoSkip` (simulating per-lane full emission)
/// vs full table-level `UniformTableCache` + `LiveStateTableCache` + sorted
/// `in_flight` direct packing.
///
/// Run:
/// `cargo test --release --locked -p ember-cli --bin ember bench_wave_upload_wide_resident_scale -- --ignored --nocapture`
#[test]
#[ignore = "opt-in CPU wave_upload resident-scale microbenchmark"]
fn bench_wave_upload_wide_resident_scale() {
    struct Case {
        label: &'static str,
        lanes: usize,
        pages: usize,
        full_copy: bool,
        pipelined: bool,
        append_lanes: usize,
        iters: usize,
    }
    let cases = [
        Case {
            label: "B=1   P=64   ABI6 pipelined steady",
            lanes: 1,
            pages: 64,
            full_copy: false,
            pipelined: true,
            append_lanes: 0,
            iters: 10_000,
        },
        Case {
            label: "B=32  P=512  full-copy pipelined steady",
            lanes: 32,
            pages: 512,
            full_copy: true,
            pipelined: true,
            append_lanes: 0,
            iters: 2_000,
        },
        Case {
            label: "B=64  P=1536 ABI6 pipelined steady",
            lanes: 64,
            pages: 1536,
            full_copy: false,
            pipelined: true,
            append_lanes: 0,
            iters: 1_000,
        },
        Case {
            label: "B=256 P=24   full-copy pipelined steady",
            lanes: 256,
            pages: 24,
            full_copy: true,
            pipelined: true,
            append_lanes: 0,
            iters: 1_500,
        },
        Case {
            label: "B=256 P=24   ABI6 pipelined steady",
            lanes: 256,
            pages: 24,
            full_copy: false,
            pipelined: true,
            append_lanes: 0,
            iters: 1_500,
        },
        Case {
            label: "B=256 P=512  full-copy pipelined steady",
            lanes: 256,
            pages: 512,
            full_copy: true,
            pipelined: true,
            append_lanes: 0,
            iters: 500,
        },
        Case {
            label: "B=256 P=1536 ABI6 pipelined steady",
            lanes: 256,
            pages: 1536,
            full_copy: false,
            pipelined: true,
            append_lanes: 0,
            iters: 400,
        },
        Case {
            label: "B=256 P=512  ABI6 pipelined 26/256 +1 page",
            lanes: 256,
            pages: 512,
            full_copy: false,
            pipelined: true,
            append_lanes: 26,
            iters: 500,
        },
    ];

    const GRAPH: &str = "packed-speculative256x8-drafts5-tokens1024";
    let sampling = Sampling::default();

    eprintln!("\n=== WaveUpload Direct Compiled Resident-Scale Benchmark ===");
    for c in cases {
        let max_pages = (c.pages + 32) as u64;
        let (pkg, plan) = make_wide_spec_fixture(GRAPH, 256, max_pages, 64, c.full_copy);
        let contract = pkg.model.graphs.iter().find(|g| g.name == GRAPH).unwrap();
        let spec = ember_core::mtp::SpecGraph::from_name(GRAPH).unwrap();
        let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));

        let pages_base: Vec<Vec<i32>> = (0..c.lanes)
            .map(|s| (0..c.pages).map(|p| (s * 4096 + p) as i32 + 1).collect())
            .collect();
        let mut pages_grown = pages_base.clone();
        for (i, row) in pages_grown.iter_mut().enumerate().take(c.append_lanes) {
            row.push(9_000_000 + i as i32);
        }

        let mut resident = WaveResident::new(true);
        let mut active = WaveUpload::default();
        let mut spare = WaveUpload::default();

        // Warm 2 rounds to enter steady state (committed + 1 in_flight round).
        for warm in 0..2i64 {
            let lanes: Vec<SpecStageLane<'_>> = (0..c.lanes)
                .map(|s| SpecStageLane {
                    row: s,
                    slot: s as i64,
                    state_slot: speculative_state_slot(s as i64, 8),
                    generation: 10 + s as i64,
                    consumed: 100 + warm,
                    length: 6,
                    pending: -1,
                    pages: &pages_base[s],
                    seed: s as u64,
                    top_k: 20,
                    eos_count: 1,
                })
                .collect();
            let wave = SpecWaveInputs {
                graph: GRAPH,
                lanes: &lanes,
                seq: warm + 1,
                budget: 64,
                sampling: &sampling,
                execution_rows: 8,
            };
            let up = if warm == 0 { &mut active } else { &mut spare };
            up.pack_speculative_wave_compiled(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                &wave,
                &[2],
                &resident,
                warm > 0,
            )
            .unwrap()
            .unwrap();
            if warm > 0 {
                resident.commit_synced();
                active.synced();
                std::mem::swap(&mut active, &mut spare);
            }
            resident.set_in_flight_drain(&mut active.pending_resident);
            active.unsynced = true;
        }
        if !c.pipelined {
            resident.commit_synced();
            active.synced();
        }

        let mut acc_copies = 0usize;
        let t0 = Instant::now();
        for it in 0..c.iters {
            let round = (it + 10) as i64;
            let use_grown = c.append_lanes > 0 && (it & 1) == 1;
            let pages_ref = if use_grown { &pages_grown } else { &pages_base };
            let lanes: Vec<SpecStageLane<'_>> = (0..c.lanes)
                .map(|s| SpecStageLane {
                    row: s,
                    slot: s as i64,
                    state_slot: speculative_state_slot(s as i64, 8),
                    generation: 10 + s as i64,
                    consumed: 100 + round,
                    length: 6,
                    pending: -1,
                    pages: &pages_ref[s],
                    seed: s as u64,
                    top_k: 20,
                    eos_count: 1,
                })
                .collect();
            let wave = SpecWaveInputs {
                graph: GRAPH,
                lanes: &lanes,
                seq: round,
                budget: 64,
                sampling: &sampling,
                execution_rows: 8,
            };
            let up = if c.pipelined { &mut spare } else { &mut active };
            up.pack_speculative_wave_compiled(
                &compiled,
                contract,
                spec,
                &pkg,
                &plan,
                &wave,
                &[2],
                &resident,
                c.pipelined,
            )
            .unwrap()
            .unwrap();
            acc_copies += up.copies.len();
            if c.pipelined {
                resident.commit_synced();
                active.synced();
                std::mem::swap(&mut active, &mut spare);
                resident.set_in_flight_drain(&mut active.pending_resident);
                active.unsynced = true;
            } else {
                resident.set_in_flight_drain(&mut active.pending_resident);
                resident.commit_synced();
                active.synced();
            }
        }
        let us_per_round = t0.elapsed().as_secs_f64() * 1e6 / c.iters as f64;
        black_box(acc_copies);
        eprintln!(
            "  {:<44} | {:7.2} us/round | copies/rd={:.1}",
            c.label,
            us_per_round,
            acc_copies as f64 / c.iters as f64
        );
    }

    // Verify DirectSpecSink default methods compile and are exercised cleanly.
    struct CountingSink(usize);
    impl DirectSpecSink<()> for CountingSink {
        fn emit(&mut self, _write: StagedWrite<'_>) -> Result<(), ()> {
            self.0 += 1;
            Ok(())
        }
    }
    let mut s = CountingSink(0);
    assert!(s.uniform_table_mask("", 0, 0, 0, 0).is_empty());
    assert!(!s.prepare_live_state_table("", 0, 0, 0));
    assert!(!s.live_state_row_resident(0, 0, 0));
    s.note_skipped(0);
}
