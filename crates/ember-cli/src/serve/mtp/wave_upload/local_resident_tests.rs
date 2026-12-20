//! Unit tests, randomized VRAM-oracle differential parity tests, and `--release`
//! A/B lifecycle benchmarks for `LocalStateBurstShadow`, `PageTableUploadSlice`,
//! `fill_page_table_row_subrange`, shorter-prefix `Patch` preservation, and
//! `invalidate_sampling_grammar_mask_slot` pending-shadow preservation.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use ember_core::stage::Sampling;
use ember_core::stage_contract::{
    indexing, CompiledGraphStage, DirectSpecOverrides, LocalStageWrite, LocalWritePayload,
};

use super::{PageTableDiff, PageTableUploadSlice, WaveResident};
use crate::contract_spec::SpecWaveInputs;
use crate::contract_stage::{
    kind, CompiledContractCache, PackageContracts, PrefillBatchLaneRef, SpecStageLane,
};
use crate::serve::dp_ep_wave::local_rungs::{BurstPayload, LocalStateBurstArena};
use crate::serve::mtp::wave_read::ReplySnapshotBurstArena;
use crate::serve::mtp::wave_upload::{ResidentValue, WaveUpload};
use crate::session::{
    fill_page_table_row_bytes, fill_page_table_row_subrange, page_table_row_bytes, StagingIndex,
};

fn apply_vram_slice(vram: &mut BTreeMap<u64, u8>, va: u64, bytes: &[u8]) {
    for (i, &b) in bytes.iter().enumerate() {
        vram.insert(va + i as u64, b);
    }
}

fn apply_upload_to_vram(vram: &mut BTreeMap<u64, u8>, upload: &WaveUpload) -> usize {
    let mut bytes = 0usize;
    let Some(arena) = upload.arena.as_ref() else {
        return 0;
    };
    for &(va, off, len) in &upload.copies {
        apply_vram_slice(vram, va, arena.get(off, len));
        bytes += len;
    }
    bytes
}

fn apply_burst_arena_to_vram(
    vram: &mut BTreeMap<u64, u8>,
    arena: &LocalStateBurstArena,
    lanes: usize,
) -> (usize, usize) {
    let src = arena.upload_bytes();
    let mut bytes = 0usize;
    let mut copies = 0usize;
    for i in 0..lanes {
        for &(va, off, len) in arena.lane_copies(i) {
            apply_vram_slice(vram, va, &src[off..off + len]);
            bytes += len;
            copies += 1;
        }
    }
    (bytes, copies)
}

fn apply_reply_arena_to_vram(
    vram: &mut BTreeMap<u64, u8>,
    arena: &ReplySnapshotBurstArena,
    lanes: usize,
) -> (usize, usize) {
    let src = arena.upload_bytes();
    let mut bytes = 0usize;
    let mut copies = 0usize;
    for i in 0..lanes {
        for &(va, off, len) in arena.lane_copies(i) {
            apply_vram_slice(vram, va, &src[off..off + len]);
            bytes += len;
            copies += 1;
        }
    }
    (bytes, copies)
}

fn simulate_direct_enqueue(upload: &mut WaveUpload, resident: &mut WaveResident) {
    let tracked = upload.resident_tracked && upload.resident_epoch == resident.epoch();
    if tracked {
        resident.record_prefill_in_flight(&mut upload.pending_resident, &upload.copies);
        upload.resident_tracked = false;
        upload.resident_epoch = 0;
    } else {
        upload.clear_resident_tracking();
        resident.invalidate_spans(&upload.copies);
    }
}

fn make_local_write(
    buffer: &'static str,
    addr: u64,
    payload: LocalWritePayload,
) -> LocalStageWrite {
    LocalStageWrite {
        alloc: None,
        buffer: Arc::from(buffer),
        offset: 0,
        addr,
        payload,
    }
}

fn live_state_row_bytes(state_slot: i64, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cols * 8);
    for c in 0..cols {
        out.extend_from_slice(&(state_slot + c as i64).to_le_bytes());
    }
    out
}

fn build_lifecycle_fixture(
    concurrency: u64,
    page_cols: u64,
    state_cols: u64,
    grammar_words: usize,
) -> (PackageContracts, ember_core::LoadPlan, StagingIndex) {
    let mut off = 0x1000u64;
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

    let packed_cap = 4096u64;
    add("live_rows", "int32", vec![1]);
    add("row_slot_ids", "int32", vec![concurrency]);
    add("row_generations", "int64", vec![concurrency]);
    add("row_consumed", "int64", vec![concurrency]);
    add("row_sample_enabled", "int32", vec![concurrency]);
    add("query_lengths", "int32", vec![concurrency]);
    add("speculative_prefix_limits", "int32", vec![concurrency]);
    add("request_state_rows", "int64", vec![concurrency, state_cols]);
    add("page_tables", "int32", vec![concurrency, page_cols]);
    add(
        "sampling_grammar_mask",
        "int32",
        vec![concurrency, grammar_words as u64],
    );
    add("admission_histogram", "int32", vec![129_280]);
    add(
        "admission_grammar_mask",
        "int32",
        vec![grammar_words as u64],
    );
    add("token_ids", "int32", vec![packed_cap]);
    add("positions", "int32", vec![packed_cap, 3]);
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

    let packed_prefill_contract = ember_core::GraphContract {
        name: format!("packed_prefill{concurrency}"),
        kind: kind::PREFILL,
        pending_token: None,
        state_rows_per_request: state_cols,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0),
            mk_in("row_consumed", 19, indexing::SUBMISSION_ROW, 0),
            mk_in("row_sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
            mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0),
            mk_in("page_tables", 14, indexing::REQUEST_ROW, -1),
            mk_in("token_ids", 7, indexing::PACKED_TOKEN, 0),
            mk_in("positions", 10, indexing::PACKED_TOKEN, 0),
        ],
    };
    let spec_contract = ember_core::GraphContract {
        name: format!("speculative{concurrency}x4"),
        kind: kind::SPECULATIVE,
        pending_token: None,
        state_rows_per_request: state_cols,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0),
            mk_in("query_lengths", 5, indexing::SUBMISSION_ROW, 0),
            mk_in("speculative_prefix_limits", 40, indexing::SUBMISSION_ROW, 0),
            mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0),
            mk_in("page_tables", 14, indexing::REQUEST_ROW, 0),
            mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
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
                offset: b.offset.expect("offset"),
            },
        })
        .collect();
    if let Some(sched) = dir.scheduler.as_mut() {
        sched.buffers = sched_buffers;
    }

    let mut plan = ember_core::LoadPlan::build(&dir).expect("build plan");
    plan.concurrency = concurrency;
    plan.allocations = vec![ember_core::plan::Allocation {
        name: "state".to_string(),
        va: 0x2000_0000,
        size: off + 4096,
        declared: off + 4096,
        storage: "state".to_string(),
        extents: 1,
        stored: 0,
        arena: 0,
        memory: ember_core::manifest::Memory::Device,
    }];
    plan.buffers = buffers;

    let mut model = crate::contract_stage::terminal_39dbfb93_contract();
    model.cache.page_tokens = 128;
    model.graphs = vec![packed_prefill_contract, spec_contract];

    let staging = StagingIndex::new(&plan, &dir);
    let pkg = PackageContracts {
        path: std::path::PathBuf::new(),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 131_072,
        serving_page_tokens: 128,
        serving_concurrency: concurrency,
        serving_model_id: "dsv41-lifecycle".to_string(),
        serving_snapshots: 0,
        prefill_chunk_size: 4096,
    };
    (pkg, plan, staging)
}

#[test]
fn fill_page_table_row_subrange_matches_full_row_across_all_alignments_and_bounds() {
    let page_sets: &[Vec<i32>] = &[
        vec![],
        vec![0],
        vec![-1],
        vec![1, 2, 3, 4],
        vec![0, -1, 0x0102_0304, i32::MAX, i32::MIN, 42, -77, 1024],
        (0..20i32).map(|i| i * 37 - 11).collect(),
    ];
    for pages in page_sets {
        for entries in [0usize, 1, 2, 4, 8, 13, 32] {
            let full = page_table_row_bytes(pages, entries);
            assert_eq!(full.len(), entries * 4);
            let mut check_full = vec![0xA5u8; full.len()];
            fill_page_table_row_bytes(pages, entries, &mut check_full);
            assert_eq!(check_full, full);

            for lo in 0..=full.len() {
                let max_len = full.len() - lo;
                for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 11, 16, 29, max_len] {
                    if len > max_len {
                        continue;
                    }
                    let mut got = vec![0x5Au8; len];
                    fill_page_table_row_subrange(pages, entries, lo, &mut got);
                    assert_eq!(
                        got.as_slice(),
                        &full[lo..lo + len],
                        "mismatch for pages.len()={} entries={entries} lo={lo} len={len}",
                        pages.len()
                    );
                }
            }
        }
    }
}

#[test]
fn diff_page_table_row_matches_byte_oracle_across_bytes_all_ones_overlays_and_fuzz() {
    const PT_VA: u64 = 0x3000_0000;
    const ENTRIES: usize = 64; // 256 B padded row
    const TOTAL: usize = ENTRIES * 4;

    let mut resident = WaveResident::new(true);
    let mut vram: BTreeMap<u64, u8> = BTreeMap::new();

    let apply_pt_op = |res: &mut WaveResident,
                       vram: &mut BTreeMap<u64, u8>,
                       pages: &[i32],
                       entries: usize|
     -> (PageTableDiff, usize) {
        let mut shadow = res.begin_local_state_burst();
        assert!(shadow.is_enabled());
        let diff = shadow.diff_page_table_row(res, PT_VA, pages, entries);
        let mut uploaded = 0usize;
        if let Some(slice) = PageTableUploadSlice::from_diff(PT_VA, pages, entries, diff) {
            let mut buf = vec![0u8; slice.len()];
            slice.fill_into(&mut buf);
            apply_vram_slice(vram, slice.device_va(), &buf);
            uploaded = slice.len();
            res.invalidate_spans(&[(slice.device_va(), 0, slice.len())]);
        }
        res.commit_local_state_burst(shadow);
        let expected = page_table_row_bytes(pages, entries);
        for (i, &b) in expected.iter().enumerate() {
            assert_eq!(
                vram.get(&(PT_VA + i as u64)).copied(),
                Some(b),
                "VRAM byte mismatch at offset {i} after diff={diff:?}"
            );
        }
        (diff, uploaded)
    };

    // 1. Cold row -> Full (256 B).
    let turn1: Vec<i32> = (10..26).collect();
    let (d1, b1) = apply_pt_op(&mut resident, &mut vram, &turn1, ENTRIES);
    assert_eq!(d1, PageTableDiff::Full);
    assert_eq!(b1, TOTAL);

    // 2. Identical row -> Skip (0 B).
    let (d2, b2) = apply_pt_op(&mut resident, &mut vram, &turn1, ENTRIES);
    assert_eq!(d2, PageTableDiff::Skip);
    assert_eq!(b2, 0);

    // 3. Shared prefix + 2 appended pages -> minimal 8 B subrange at [64..72).
    let mut turn1_grown = turn1.clone();
    turn1_grown.extend_from_slice(&[99, 100]);
    let (d3, b3) = apply_pt_op(&mut resident, &mut vram, &turn1_grown, ENTRIES);
    assert_eq!(d3, PageTableDiff::Subrange { lo: 64, hi: 72 });
    assert_eq!(b3, 8);

    // 4. Slot reuse with shorter prompt (4 pages) -> overwrites ONLY [0..72),
    // keeping 0xFF tail [72..256) untouched on device!
    let turn2_short = vec![500, 501, 502, 503];
    let (d4, b4) = apply_pt_op(&mut resident, &mut vram, &turn2_short, ENTRIES);
    assert_eq!(d4, PageTableDiff::Subrange { lo: 0, hi: 72 });
    assert_eq!(b4, 72);

    // 5. AllOnes committed row -> uploads ONLY active non-(-1) bytes!
    let mut resident_ones = WaveResident::new(true);
    let mut vram_ones = BTreeMap::new();
    apply_vram_slice(&mut vram_ones, PT_VA, &vec![0xFFu8; TOTAL]);
    resident_ones
        .committed
        .insert(PT_VA, ResidentValue::AllOnes(TOTAL));
    let (d5, b5) = apply_pt_op(&mut resident_ones, &mut vram_ones, &[10, 20, 30], ENTRIES);
    assert_eq!(d5, PageTableDiff::Subrange { lo: 0, hi: 12 });
    assert_eq!(b5, 12);

    // 6. Shorter AllOnes committed row (prev_len < TOTAL) -> uploads tail to TOTAL!
    let mut resident_short_ones = WaveResident::new(true);
    let mut vram_short_ones = BTreeMap::new();
    apply_vram_slice(&mut vram_short_ones, PT_VA, &[0xFFu8; 32]);
    resident_short_ones
        .committed
        .insert(PT_VA, ResidentValue::AllOnes(32));
    let (d6, b6) = apply_pt_op(&mut resident_short_ones, &mut vram_short_ones, &[], ENTRIES);
    assert_eq!(d6, PageTableDiff::Subrange { lo: 32, hi: TOTAL });
    assert_eq!(b6, TOTAL - 32);

    // 7. Shorter Bytes committed row (prev_len < active_bytes) -> uploads suffix to TOTAL!
    let mut resident_short_bytes = WaveResident::new(true);
    let mut vram_short_bytes = BTreeMap::new();
    let short_seed = page_table_row_bytes(&[7, 8], 2);
    apply_vram_slice(&mut vram_short_bytes, PT_VA, &short_seed);
    resident_short_bytes
        .committed
        .insert(PT_VA, ResidentValue::Bytes(short_seed));
    let (d7, b7) = apply_pt_op(
        &mut resident_short_bytes,
        &mut vram_short_bytes,
        &[7, 8, 9, 10],
        ENTRIES,
    );
    assert_eq!(d7, PageTableDiff::Subrange { lo: 8, hi: TOTAL });
    assert_eq!(b7, TOTAL - 8);

    // 8. Unaligned committed Bytes (len % 4 != 0) fails closed to Full.
    let mut resident_unaligned = WaveResident::new(true);
    let mut vram_unaligned = BTreeMap::new();
    resident_unaligned
        .committed
        .insert(PT_VA, ResidentValue::Bytes(vec![0xFFu8; 15]));
    let (d8, b8) = apply_pt_op(
        &mut resident_unaligned,
        &mut vram_unaligned,
        &[1, 2],
        ENTRIES,
    );
    assert_eq!(d8, PageTableDiff::Full);
    assert_eq!(b8, TOTAL);

    // 9. Foreign overlapping committed entry fails closed to Full.
    let mut resident_overlap = WaveResident::new(true);
    let mut vram_overlap = BTreeMap::new();
    resident_overlap
        .committed
        .insert(PT_VA + 16, ResidentValue::Bytes(vec![0xABu8; 32]));
    let (d9, b9) = apply_pt_op(&mut resident_overlap, &mut vram_overlap, &[1, 2], ENTRIES);
    assert_eq!(d9, PageTableDiff::Full);
    assert_eq!(b9, TOTAL);

    // 10. Randomized 200-step multi-op burst differential fuzz across
    // `diff_page_table_row`, `filter_local_write`, `filter_frame_write`, and
    // `invalidate_range` against a raw VRAM oracle.
    let mut raw_vram: BTreeMap<u64, u8> = BTreeMap::new();
    let mut res_vram: BTreeMap<u64, u8> = BTreeMap::new();
    let mut fuzz_res = WaveResident::new(true);
    let mut rng = 0xD15E_A5E5_BEEF_CAFEu64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };
    let pt_vas = [0x4000_0000u64, 0x4000_0400, 0x4000_0800];
    let rsr_vas = [0x5000_0000u64, 0x5000_0040, 0x5000_0080];
    let misc_va = 0x6000_0000u64;

    for step in 0..200usize {
        let mut shadow = fuzz_res.begin_local_state_burst();
        let mut copies: Vec<(u64, usize, usize)> = Vec::new();
        let ops_in_burst = ((next_u64() >> 32) as usize % 5) + 1;
        for _ in 0..ops_in_burst {
            let kind_sel = (next_u64() >> 32) % 6;
            let slot = ((next_u64() >> 24) as usize) % 3;
            match kind_sel {
                0 | 1 => {
                    // Page-table row op
                    let active = ((next_u64() >> 16) as usize) % 16;
                    let pages: Vec<i32> = (0..active)
                        .map(|i| {
                            if (next_u64() & 7) == 0 {
                                -1
                            } else {
                                (((next_u64() >> 40) as i32) & 0x3FF) + (i as i32)
                            }
                        })
                        .collect();
                    let full = page_table_row_bytes(&pages, ENTRIES);
                    apply_vram_slice(&mut raw_vram, pt_vas[slot], &full);

                    let diff = shadow.diff_page_table_row(&fuzz_res, pt_vas[slot], &pages, ENTRIES);
                    if let Some(slice) =
                        PageTableUploadSlice::from_diff(pt_vas[slot], &pages, ENTRIES, diff)
                    {
                        let mut buf = vec![0u8; slice.len()];
                        slice.fill_into(&mut buf);
                        apply_vram_slice(&mut res_vram, slice.device_va(), &buf);
                        copies.push((slice.device_va(), 0, slice.len()));
                    }
                }
                2 => {
                    // Canonical request_state_rows LocalWrite
                    let state_slot = ((next_u64() >> 40) % 4) as i64;
                    let bytes = live_state_row_bytes(state_slot, 8);
                    apply_vram_slice(&mut raw_vram, rsr_vas[slot], &bytes);
                    let payload = LocalWritePayload::Bytes(bytes.clone());
                    if shadow.filter_local_write(
                        &fuzz_res,
                        "request_state_rows",
                        rsr_vas[slot],
                        &payload,
                    ) {
                        apply_vram_slice(&mut res_vram, rsr_vas[slot], &bytes);
                        copies.push((rsr_vas[slot], 0, bytes.len()));
                    }
                }
                3 => {
                    // FrameWrite on page_tables (sub-prefix or full) or request_state_rows
                    let is_rsr = (next_u64() & 1) == 0;
                    if is_rsr {
                        let bytes = live_state_row_bytes(((next_u64() >> 40) % 4) as i64, 8);
                        apply_vram_slice(&mut raw_vram, rsr_vas[slot], &bytes);
                        if shadow.filter_frame_write(
                            &fuzz_res,
                            "request_state_rows",
                            rsr_vas[slot],
                            Some(&bytes),
                            bytes.len(),
                        ) {
                            apply_vram_slice(&mut res_vram, rsr_vas[slot], &bytes);
                            copies.push((rsr_vas[slot], 0, bytes.len()));
                        }
                    } else {
                        let sub_words = (((next_u64() >> 20) as usize) % 6) + 1;
                        let pages: Vec<i32> = (0..sub_words).map(|i| i as i32 + 10).collect();
                        let bytes = page_table_row_bytes(&pages, sub_words);
                        apply_vram_slice(&mut raw_vram, pt_vas[slot], &bytes);
                        if shadow.filter_frame_write(
                            &fuzz_res,
                            "page_tables",
                            pt_vas[slot],
                            Some(&bytes),
                            bytes.len(),
                        ) {
                            apply_vram_slice(&mut res_vram, pt_vas[slot], &bytes);
                            copies.push((pt_vas[slot], 0, bytes.len()));
                        }
                    }
                }
                4 => {
                    // Non-tracked foreign write overlapping page_tables[slot] + 8
                    let raw_bytes = [0xDE, 0xAD, 0xBE, 0xEF];
                    let target_va = pt_vas[slot] + 8;
                    apply_vram_slice(&mut raw_vram, target_va, &raw_bytes);
                    shadow.invalidate_range(target_va, raw_bytes.len());
                    apply_vram_slice(&mut res_vram, target_va, &raw_bytes);
                    copies.push((target_va, 0, raw_bytes.len()));
                }
                _ => {
                    // Disjoint non-eligible buffer write
                    let payload = LocalWritePayload::Uniform {
                        byte: 0x33,
                        len: 16,
                    };
                    apply_vram_slice(&mut raw_vram, misc_va, &[0x33u8; 16]);
                    assert!(shadow.filter_local_write(
                        &fuzz_res,
                        "submission_sequence",
                        misc_va,
                        &payload
                    ));
                    apply_vram_slice(&mut res_vram, misc_va, &[0x33u8; 16]);
                    copies.push((misc_va, 0, 16));
                }
            }
        }
        fuzz_res.invalidate_spans(&copies);
        if (step % 17) == 0 {
            // Simulate occasional sync failure -> invalidate instead of commit.
            fuzz_res.invalidate();
        } else {
            fuzz_res.commit_local_state_burst(shadow);
        }
        assert_eq!(res_vram, raw_vram, "VRAM diverged at fuzz step {step}");
    }
}

#[test]
fn invalidate_sampling_grammar_mask_slot_preserves_disjoint_pending_local_and_admission() {
    let (_pkg, plan, staging) = build_lifecycle_fixture(8, 64, 8, 128);
    let mut resident = WaveResident::new(true);
    let mut upload = WaveUpload::default();

    let (gm_base, gm_row, _) = staging.grammar_mask.expect("grammar_mask span");
    let pt_va = staging
        .staging_va_parts(None, "page_tables", 0, 64 * 4, 0)
        .expect("pt va");
    let rsr_va = staging
        .staging_va_parts(None, "request_state_rows", 0, 8 * 8, 0)
        .expect("rsr va");
    let hist_va = staging
        .staging_va_parts(None, "admission_histogram", 0, 129_280 * 4, 0)
        .expect("hist va");
    let adm_gm_va = staging
        .staging_va_parts(None, "admission_grammar_mask", 0, 128 * 4, 0)
        .expect("adm gm va");

    // Pre-seed committed sampling_grammar_mask for slots 0 and 1.
    resident
        .committed
        .insert(gm_base, ResidentValue::AllOnes(gm_row));
    resident
        .committed
        .insert(gm_base + gm_row as u64, ResidentValue::AllOnes(gm_row));

    let writes = vec![
        make_local_write(
            "admission_histogram",
            hist_va,
            LocalWritePayload::Uniform {
                byte: 0x00,
                len: 129_280 * 4,
            },
        ),
        make_local_write(
            "admission_grammar_mask",
            adm_gm_va,
            LocalWritePayload::Uniform {
                byte: 0xFF,
                len: 128 * 4,
            },
        ),
        make_local_write(
            "request_state_rows",
            rsr_va,
            LocalWritePayload::Bytes(live_state_row_bytes(0, 8)),
        ),
    ];
    let pages = [10i32, 11, 12, 13];
    let mut adm = resident.begin_admission_burst();
    let mut local = resident.begin_local_state_burst();
    assert!(upload
        .pack_local_writes_indexed_admission(
            &writes,
            Some((pt_va, &pages, 64)),
            None,
            &staging,
            &resident,
            &mut adm,
            &mut local,
        )
        .expect("pack 1"));
    resident.invalidate_spans(&upload.copies);
    resident.set_pending_admission(adm);
    resident.set_pending_local_state(local);

    // Mimic single-lane `init1` / `restore1` calling
    // `invalidate_sampling_grammar_mask_slot(..., slot=0)` BEFORE `stream_sync`!
    resident.invalidate_sampling_grammar_mask_slot(&staging, 0);

    // Slot 0's grammar mask was evicted, slot 1's stayed resident, AND BOTH
    // disjoint `pending_local` and `admission.pending` survived!
    assert!(!resident.committed.contains_key(&gm_base));
    assert!(resident.committed.contains_key(&(gm_base + gm_row as u64)));
    assert!(resident.pending_local.is_some());

    // Stream sync completes -> commit promotes BOTH admission and local shadows!
    upload.synced();
    resident.commit_admission_synced();
    assert!(resident.pending_local.is_none());
    assert!(resident.committed.contains_key(&pt_va));
    assert!(resident.committed.contains_key(&rsr_va));
    assert_eq!(resident.admission_committed_len(), 2);

    // Second identical local launch now elides 100% of admission + pt + rsr (0 copies)!
    let mut adm2 = resident.begin_admission_burst();
    let mut local2 = resident.begin_local_state_burst();
    assert!(upload
        .pack_local_writes_indexed_admission(
            &writes,
            Some((pt_va, &pages, 64)),
            None,
            &staging,
            &resident,
            &mut adm2,
            &mut local2,
        )
        .expect("pack 2"));
    assert!(
        upload.copies.is_empty(),
        "second identical single-lane local launch must emit 0 H2D copies, got {:?}",
        upload.copies
    );
    upload.synced();

    // Verify fail-closed when WaveResident is disabled (--deterministic) or
    // in-flight depth > 0: begin_local_state_burst returns disabled shadow.
    let disabled_res = WaveResident::new(false);
    assert!(!disabled_res.begin_local_state_burst().is_enabled());

    let mut inflight_res = WaveResident::new(true);
    inflight_res.in_flight_depth = 1;
    assert!(!inflight_res.begin_local_state_burst().is_enabled());
    let _ = plan;
}

#[test]
fn full_turn_lifecycle_vram_parity_restore_prefill_snapshot_decode_growth_reply_and_reused_slot() {
    const CONCURRENCY: usize = 8;
    const PAGE_COLS: usize = 128; // 512 B padded row (same mechanics as 8,192 B DSV4.1)
    const STATE_COLS: usize = 8;
    const GRAMMAR_WORDS: usize = 64;

    let (pkg, plan, staging) = build_lifecycle_fixture(
        CONCURRENCY as u64,
        PAGE_COLS as u64,
        STATE_COLS as u64,
        GRAMMAR_WORDS,
    );
    let mut cache = CompiledContractCache::default();
    let sampling = Sampling::default();
    let eos = [1u32];

    let pt_base = staging
        .staging_va_parts(None, "page_tables", 0, PAGE_COLS * 4, 0)
        .expect("pt base");
    let rsr_base = staging
        .staging_va_parts(None, "request_state_rows", 0, STATE_COLS * 8, 0)
        .expect("rsr base");
    let hist_va = staging
        .staging_va_parts(None, "admission_histogram", 0, 129_280 * 4, 0)
        .expect("hist va");
    let adm_gm_va = staging
        .staging_va_parts(None, "admission_grammar_mask", 0, GRAMMAR_WORDS * 4, 0)
        .expect("adm gm va");
    let seq_va = staging
        .staging_va_parts(None, "submission_sequence", 0, 8, 0)
        .expect("seq va");

    let mut raw_vram: BTreeMap<u64, u8> = BTreeMap::new();
    let mut res_vram: BTreeMap<u64, u8> = BTreeMap::new();
    let mut resident = WaveResident::new(true);
    let mut prefill_upload = WaveUpload::default();
    let mut raw_prefill_upload = WaveUpload::default();
    let mut raw_burst = LocalStateBurstArena::default();
    let mut res_burst = LocalStateBurstArena::default();
    let mut raw_reply = ReplySnapshotBurstArena::default();
    let mut res_reply = ReplySnapshotBurstArena::default();

    // Helper: run a multi-lane local state burst (`restore1` / `snapshot1`) on
    // both raw baseline and resident-tracked candidate, asserting exact VRAM parity.
    let run_local_burst = |label: &str,
                           seq: i64,
                           include_admission: bool,
                           lane_pages: &[Vec<i32>],
                           resident: &mut WaveResident,
                           raw_vram: &mut BTreeMap<u64, u8>,
                           res_vram: &mut BTreeMap<u64, u8>,
                           raw_burst: &mut LocalStateBurstArena,
                           res_burst: &mut LocalStateBurstArena|
     -> (usize, usize) {
        let mut all_writes: Vec<Vec<LocalStageWrite>> = Vec::with_capacity(CONCURRENCY);
        for slot in 0..CONCURRENCY {
            let mut ws = Vec::new();
            if include_admission {
                ws.push(make_local_write(
                    "admission_histogram",
                    hist_va,
                    LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: 129_280 * 4,
                    },
                ));
                ws.push(make_local_write(
                    "admission_grammar_mask",
                    adm_gm_va,
                    LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: GRAMMAR_WORDS * 4,
                    },
                ));
            }
            ws.push(make_local_write(
                "request_state_rows",
                rsr_base + (slot * STATE_COLS * 8) as u64,
                LocalWritePayload::Bytes(live_state_row_bytes(slot as i64, STATE_COLS)),
            ));
            ws.push(make_local_write(
                "submission_sequence",
                seq_va,
                LocalWritePayload::Bytes((seq + slot as i64).to_le_bytes().to_vec()),
            ));
            all_writes.push(ws);
        }

        // Raw baseline: upload full page_table + all writes.
        let raw_non_uni: usize = CONCURRENCY * (PAGE_COLS * 4 + STATE_COLS * 8 + 8);
        assert!(raw_burst
            .begin_upload_with_uniform(
                raw_non_uni,
                if include_admission { 129_280 * 4 } else { 0 },
                if include_admission {
                    GRAMMAR_WORDS * 4
                } else {
                    0
                },
                CONCURRENCY,
            )
            .expect("raw begin"));
        for slot in 0..CONCURRENCY {
            let pt_va = pt_base + (slot * PAGE_COLS * 4) as u64;
            let entries: Vec<(u64, usize, usize)> = all_writes[slot]
                .iter()
                .enumerate()
                .map(|(i, w)| (w.addr, i, w.len()))
                .collect();
            raw_burst
                .pack_lane_payloads_with_pt_slice(
                    Some(PageTableUploadSlice::full(
                        pt_va,
                        &lane_pages[slot],
                        PAGE_COLS,
                    )),
                    &entries,
                    |i| BurstPayload::from_local_payload(&all_writes[slot][i].payload),
                    None,
                )
                .expect("raw pack");
        }
        let (raw_bytes, _) = apply_burst_arena_to_vram(raw_vram, raw_burst, CONCURRENCY);
        raw_burst.mark_synced();

        // Resident candidate: AdmissionBurstShadow + LocalStateBurstShadow.
        let mut adm = resident.begin_admission_burst();
        let mut local = resident.begin_local_state_burst();
        let mut res_pts: Vec<Option<PageTableUploadSlice<'_>>> = Vec::with_capacity(CONCURRENCY);
        let mut res_entries: Vec<Vec<(u64, usize, usize)>> = Vec::with_capacity(CONCURRENCY);
        let mut non_uni = 0usize;
        let mut max_z = 0usize;
        let mut max_ff = 0usize;
        for slot in 0..CONCURRENCY {
            let pt_va = pt_base + (slot * PAGE_COLS * 4) as u64;
            let diff = local.diff_page_table_row(resident, pt_va, &lane_pages[slot], PAGE_COLS);
            let pt_slice =
                PageTableUploadSlice::from_diff(pt_va, &lane_pages[slot], PAGE_COLS, diff);
            if let Some(s) = pt_slice {
                adm.invalidate_range(s.device_va(), s.len());
                non_uni += s.len();
            }
            res_pts.push(pt_slice);
            let mut lane_e = Vec::new();
            for (idx, w) in all_writes[slot].iter().enumerate() {
                if !adm.filter_local_write(&w.buffer, w.addr, &w.payload) {
                    continue;
                }
                if !local.filter_local_write(resident, &w.buffer, w.addr, &w.payload) {
                    continue;
                }
                match &w.payload {
                    LocalWritePayload::Uniform { byte: 0x00, len } => max_z = max_z.max(*len),
                    LocalWritePayload::Uniform { byte: 0xFF, len } => max_ff = max_ff.max(*len),
                    _ => non_uni += w.len(),
                }
                lane_e.push((w.addr, idx, w.len()));
            }
            res_entries.push(lane_e);
        }
        assert!(res_burst
            .begin_upload_with_uniform(non_uni, max_z, max_ff, CONCURRENCY)
            .expect("res begin"));
        for slot in 0..CONCURRENCY {
            res_burst
                .pack_lane_payloads_with_pt_slice(
                    res_pts[slot],
                    &res_entries[slot],
                    |i| BurstPayload::from_local_payload(&all_writes[slot][i].payload),
                    None,
                )
                .expect("res pack");
        }
        let mut all_copies = Vec::new();
        for slot in 0..CONCURRENCY {
            all_copies.extend_from_slice(res_burst.lane_copies(slot));
        }
        let (res_bytes, _) = apply_burst_arena_to_vram(res_vram, res_burst, CONCURRENCY);
        resident.invalidate_spans(&all_copies);
        if include_admission {
            for slot in 0..CONCURRENCY {
                resident.invalidate_sampling_grammar_mask_slot(&staging, slot as i64);
            }
        }
        res_burst.mark_synced();
        resident.commit_admission_burst(adm);
        resident.commit_local_state_burst(local);

        assert_eq!(*res_vram, *raw_vram, "VRAM diverged at stage {label}");
        (raw_bytes, res_bytes)
    };

    // --- Stage 1: Turn 1 cold `restore1` burst (8 lanes x 12 active pages) ---
    let mut lane_pages: Vec<Vec<i32>> = (0..CONCURRENCY)
        .map(|s| (0..12).map(|p| (s * 100 + p + 1) as i32).collect())
        .collect();
    let (r1_raw, r1_res) = run_local_burst(
        "turn1_restore1",
        10,
        true,
        &lane_pages,
        &mut resident,
        &mut raw_vram,
        &mut res_vram,
        &mut raw_burst,
        &mut res_burst,
    );
    assert!(
        r1_res < r1_raw,
        "admission elision across 8 lanes saves bytes"
    );

    // --- Stage 2: Turn 1 `packed_prefill` (directly after `restore1`!) ---
    let tokens_per_lane: Vec<Vec<u32>> = (0..CONCURRENCY)
        .map(|s| (0..32).map(|t| (s * 1000 + t + 5) as u32).collect())
        .collect();
    let prefill_lanes: Vec<PrefillBatchLaneRef<'_>> = (0..CONCURRENCY)
        .map(|s| PrefillBatchLaneRef {
            slot: s as i64,
            state_slot: s as i64,
            generation: 1,
            consumed: 0,
            tokens: &tokens_per_lane[s],
            pages: &lane_pages[s],
            sample: true,
            sampling: &sampling,
            budget: 64,
            eos_count: eos.len(),
        })
        .collect();
    let pref_graph = format!("packed_prefill{CONCURRENCY}");
    raw_prefill_upload
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            &pref_graph,
            &prefill_lanes,
            &eos,
            20,
            STATE_COLS as u64,
            None,
            None,
        )
        .expect("raw prefill")
        .expect("raw prefill direct");
    let raw_pref_bytes = apply_upload_to_vram(&mut raw_vram, &raw_prefill_upload);
    raw_prefill_upload.synced();

    prefill_upload
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            &pref_graph,
            &prefill_lanes,
            &eos,
            20,
            STATE_COLS as u64,
            None,
            Some(&resident),
        )
        .expect("res prefill")
        .expect("res prefill direct");
    let res_pref_bytes = apply_upload_to_vram(&mut res_vram, &prefill_upload);
    simulate_direct_enqueue(&mut prefill_upload, &mut resident);
    prefill_upload.synced();
    resident.commit_synced();
    assert_eq!(res_vram, raw_vram, "VRAM diverged after packed_prefill");
    // ALL page_tables (8*512 = 4096 B, both active pages AND 0xFF tail!) +
    // request_state_rows (8*64 = 512 B) = 4,608 B elided cleanly while keeping
    // the full 512 B page_tables row resident in `WaveResident::committed`!
    assert!(
        raw_pref_bytes - res_pref_bytes >= CONCURRENCY * (PAGE_COLS * 4 + STATE_COLS * 8),
        "packed_prefill must skip 100% of page_tables (active + 0xFF tail) & request_state_rows seeded by restore1: raw={raw_pref_bytes} res={res_pref_bytes}"
    );
    for s in 0..CONCURRENCY {
        let pt_va = pt_base + (s * PAGE_COLS * 4) as u64;
        assert_eq!(
            resident.committed.get(&pt_va).map(ResidentValue::len),
            Some(PAGE_COLS * 4),
            "packed_prefill must keep full {} B page_tables[{s}] row resident",
            PAGE_COLS * 4
        );
    }

    // --- Stage 3: Turn 1 post-prefill `snapshot1` burst ---
    let (s1_raw, s1_res) = run_local_burst(
        "turn1_snapshot1",
        30,
        false,
        &lane_pages,
        &mut resident,
        &mut raw_vram,
        &mut res_vram,
        &mut raw_burst,
        &mut res_burst,
    );
    assert_eq!(
        s1_res,
        CONCURRENCY * 8,
        "snapshot1 must upload ONLY 8 B submission_sequence per lane (0 B page_tables, 0 B request_state_rows)! raw={s1_raw} res={s1_res}"
    );

    // --- Stage 4: Speculative decode R1 (same pages) + R2 (KV page growth +1 page!) ---
    let spec_graph_name = format!("speculative{CONCURRENCY}x4");
    let spec_contract = pkg.model.graphs[1].clone();
    let spec_compiled = CompiledGraphStage::compile(&spec_contract, &plan, Some(&pkg.model.cache));
    let spec_desc = ember_core::mtp::SpecGraph::from_name(&spec_graph_name).expect("spec desc");
    let mut raw_spec_upload = WaveUpload::default();
    let mut res_spec_upload = WaveUpload::default();

    for round in 0..2usize {
        if round == 1 {
            // Grow every lane's KV page table by +1 page (12 -> 13 pages = 52 B <= 512 B!).
            for (s, pages) in lane_pages.iter_mut().enumerate() {
                pages.push(900 + s as i32);
            }
        }
        let spec_lanes: Vec<SpecStageLane<'_>> = (0..CONCURRENCY)
            .map(|s| SpecStageLane {
                row: s,
                slot: s as i64,
                state_slot: s as i64,
                generation: 1,
                consumed: (32 + round * 4) as i64,
                length: 4,
                pending: 7,
                pages: &lane_pages[s],
                seed: s as u64,
                top_k: 20,
                eos_count: eos.len(),
            })
            .collect();
        let wave = SpecWaveInputs {
            graph: &spec_graph_name,
            lanes: &spec_lanes,
            seq: 40 + round as i64,
            budget: 64,
            sampling: &sampling,
            execution_rows: STATE_COLS as u64,
        };
        let mut fresh_res = WaveResident::new(true);
        raw_spec_upload
            .pack_speculative_wave_compiled_with_overrides(
                &spec_compiled,
                &spec_contract,
                spec_desc,
                &pkg,
                &plan,
                &wave,
                &eos,
                &fresh_res,
                false,
                DirectSpecOverrides::default(),
            )
            .expect("raw spec")
            .expect("raw spec direct");
        let raw_spec_bytes = apply_upload_to_vram(&mut raw_vram, &raw_spec_upload);
        raw_spec_upload.synced();
        fresh_res.invalidate();

        res_spec_upload
            .pack_speculative_wave_compiled_with_overrides(
                &spec_compiled,
                &spec_contract,
                spec_desc,
                &pkg,
                &plan,
                &wave,
                &eos,
                &resident,
                false,
                DirectSpecOverrides::default(),
            )
            .expect("res spec")
            .expect("res spec direct");
        let res_spec_bytes = apply_upload_to_vram(&mut res_vram, &res_spec_upload);
        resident.set_in_flight_drain(&mut res_spec_upload.pending_resident);
        res_spec_upload.synced();
        resident.commit_synced();

        assert_eq!(
            res_vram, raw_vram,
            "VRAM diverged after decode round {round}"
        );
        if round == 1 {
            // Round 2 grew each lane by 1 page (4 B) -> must patch ONLY 4 B per
            // lane while preserving the full 512 B padded row in `resident.committed`!
            for s in 0..CONCURRENCY {
                let pt_va = pt_base + (s * PAGE_COLS * 4) as u64;
                assert_eq!(
                    resident.committed.get(&pt_va).map(ResidentValue::len),
                    Some(PAGE_COLS * 4),
                    "shorter-prefix Patch on decode growth must preserve full {} B row for lane {s}",
                    PAGE_COLS * 4
                );
            }
            assert!(
                res_spec_bytes < raw_spec_bytes,
                "decode growth round must emit minimal 4 B page patches: raw={raw_spec_bytes} res={res_spec_bytes}"
            );
        }
    }

    // --- Stage 5: Decode-end `reply_continue` snapshot burst (`ReplySnapshotBurstArena`) ---
    let mut reply_writes: Vec<Vec<LocalStageWrite>> = Vec::with_capacity(CONCURRENCY);
    for slot in 0..CONCURRENCY {
        reply_writes.push(vec![
            make_local_write(
                "request_state_rows",
                rsr_base + (slot * STATE_COLS * 8) as u64,
                LocalWritePayload::Bytes(live_state_row_bytes(slot as i64, STATE_COLS)),
            ),
            make_local_write(
                "submission_sequence",
                seq_va,
                LocalWritePayload::Bytes((50 + slot as i64).to_le_bytes().to_vec()),
            ),
        ]);
    }
    let raw_reply_total = CONCURRENCY * (PAGE_COLS * 4 + STATE_COLS * 8 + 8);
    assert!(raw_reply
        .begin_upload(raw_reply_total, CONCURRENCY)
        .expect("raw reply begin"));
    for slot in 0..CONCURRENCY {
        let pt_va = pt_base + (slot * PAGE_COLS * 4) as u64;
        let entries: Vec<(u64, usize, usize)> = reply_writes[slot]
            .iter()
            .enumerate()
            .map(|(i, w)| (w.addr, i, w.len()))
            .collect();
        raw_reply
            .pack_lane_payloads_with_pt_slice(
                Some(PageTableUploadSlice::full(
                    pt_va,
                    &lane_pages[slot],
                    PAGE_COLS,
                )),
                &entries,
                |i| BurstPayload::from_local_payload(&reply_writes[slot][i].payload),
                None,
            )
            .expect("raw reply pack");
    }
    let (raw_reply_bytes, _) = apply_reply_arena_to_vram(&mut raw_vram, &raw_reply, CONCURRENCY);
    raw_reply.mark_synced();

    let mut local_reply = resident.begin_local_state_burst();
    let mut res_reply_pts = Vec::with_capacity(CONCURRENCY);
    let mut res_reply_entries = Vec::with_capacity(CONCURRENCY);
    let mut res_reply_total = 0usize;
    for slot in 0..CONCURRENCY {
        let pt_va = pt_base + (slot * PAGE_COLS * 4) as u64;
        let diff = local_reply.diff_page_table_row(&resident, pt_va, &lane_pages[slot], PAGE_COLS);
        assert_eq!(
            diff,
            PageTableDiff::Skip,
            "decode-end reply snapshot must skip 100% of page_tables[slot={slot}] after decode Patch!"
        );
        let pt_slice = PageTableUploadSlice::from_diff(pt_va, &lane_pages[slot], PAGE_COLS, diff);
        res_reply_pts.push(pt_slice);
        let mut lane_e = Vec::new();
        for (idx, w) in reply_writes[slot].iter().enumerate() {
            if !local_reply.filter_local_write(&resident, &w.buffer, w.addr, &w.payload) {
                continue;
            }
            res_reply_total += w.len();
            lane_e.push((w.addr, idx, w.len()));
        }
        res_reply_entries.push(lane_e);
    }
    assert!(res_reply
        .begin_upload(res_reply_total, CONCURRENCY)
        .expect("res reply begin"));
    for slot in 0..CONCURRENCY {
        res_reply
            .pack_lane_payloads_with_pt_slice(
                res_reply_pts[slot],
                &res_reply_entries[slot],
                |i| BurstPayload::from_local_payload(&reply_writes[slot][i].payload),
                None,
            )
            .expect("res reply pack");
    }
    let mut reply_copies = Vec::new();
    for slot in 0..CONCURRENCY {
        reply_copies.extend_from_slice(res_reply.lane_copies(slot));
    }
    let (res_reply_bytes, _) = apply_reply_arena_to_vram(&mut res_vram, &res_reply, CONCURRENCY);
    resident.invalidate_spans(&reply_copies);
    res_reply.mark_synced();
    resident.commit_local_state_burst(local_reply);
    assert_eq!(
        res_vram, raw_vram,
        "VRAM diverged after reply snapshot burst"
    );
    assert_eq!(
        res_reply_bytes,
        CONCURRENCY * 8,
        "reply snapshot burst must upload ONLY 8 B sequence/lane (raw={raw_reply_bytes}, res={res_reply_bytes})"
    );

    // --- Stage 6: Turn 2 reused-slot `restore1` burst (16 active pages vs 128-entry row) ---
    let turn2_pages: Vec<Vec<i32>> = (0..CONCURRENCY)
        .map(|s| {
            // Share first 8 prefix pages + 8 new suffix pages -> only [32..64) = 32 B/lane!
            let mut p = lane_pages[s][..8].to_vec();
            for j in 0..8 {
                p.push((2000 + s * 50 + j) as i32);
            }
            p
        })
        .collect();
    let (r2_raw, r2_res) = run_local_burst(
        "turn2_reused_slot_restore1",
        60,
        true,
        &turn2_pages,
        &mut resident,
        &mut raw_vram,
        &mut res_vram,
        &mut raw_burst,
        &mut res_burst,
    );
    // Only 32 B page-table delta + 8 B sequence = 40 B/lane (0 B admission, 0 B rsr)!
    assert_eq!(
        r2_res,
        CONCURRENCY * (32 + 8),
        "Turn 2 reused-slot restore1 must upload ONLY 32 B suffix page delta + 8 B seq/lane! raw={r2_raw} res={r2_res}"
    );
}

#[test]
fn contained_span_is_uniform_handles_committed_patched_appended_cleared_and_shorter_pages() {
    use crate::serve::mtp::wave_upload::{DeltaBytes, InFlightEntry};

    const PT_VA: u64 = 0x7000_0000;
    const ENTRIES: usize = 32; // 128 B
    let mut resident = WaveResident::new(true);

    // Seed 4 active pages [10, 11, 12, 13] + 0xFF padding at [16..128).
    let row = page_table_row_bytes(&[10, 11, 12, 13], ENTRIES);
    resident.committed.insert(PT_VA, ResidentValue::Bytes(row));

    // Exact tail [16..128) is 0xFF; [12..128) includes active page 13 (not 0xFF!).
    assert!(resident.contained_span_is_uniform(PT_VA + 16, 112, 0xFF, false));
    assert!(!resident.contained_span_is_uniform(PT_VA + 16, 112, 0x00, false));
    assert!(!resident.contained_span_is_uniform(PT_VA + 12, 116, 0xFF, false));
    assert!(!resident.contained_span_is_uniform(PT_VA + 16, 113, 0xFF, false));

    // Depth-2 Patched overlay: patching offset 16..20 with page 99 means [16..128)
    // is no longer uniform 0xFF, while [20..128) STILL is!
    resident.in_flight.push((
        PT_VA,
        InFlightEntry::Patch {
            full_len: 128,
            offset: 16,
            bytes: DeltaBytes::from_slice(&99i32.to_le_bytes()),
        },
    ));
    assert!(!resident.contained_span_is_uniform(PT_VA + 16, 112, 0xFF, true));
    assert!(resident.contained_span_is_uniform(PT_VA + 20, 108, 0xFF, true));

    // Depth-2 Patched overlay back to 0xFF makes [12..128) uniform 0xFF!
    resident.in_flight.clear();
    resident.in_flight.push((
        PT_VA,
        InFlightEntry::Patch {
            full_len: 128,
            offset: 12,
            bytes: DeltaBytes::from_slice(&[0xFF; 4]),
        },
    ));
    assert!(resident.contained_span_is_uniform(PT_VA + 12, 116, 0xFF, true));

    // Depth-2 Appended overlay: committed 16 B + appended 16 B of 0xFF -> [16..32) uniform!
    let mut app_res = WaveResident::new(true);
    app_res.committed.insert(
        PT_VA,
        ResidentValue::Bytes(page_table_row_bytes(&[1, 2, 3, 4], 4)),
    );
    app_res.in_flight.push((
        PT_VA,
        InFlightEntry::Append {
            prev_len: 16,
            tail: DeltaBytes::from_slice(&[0xFF; 16]),
        },
    ));
    assert!(app_res.contained_span_is_uniform(PT_VA + 16, 16, 0xFF, true));
    assert!(!app_res.contained_span_is_uniform(PT_VA + 12, 20, 0xFF, true));

    // Depth-2 Cleared in_flight entry MUST fail closed (false)!
    resident.in_flight.clear();
    resident.in_flight.push((PT_VA, InFlightEntry::Cleared));
    assert!(!resident.contained_span_is_uniform(PT_VA + 16, 112, 0xFF, true));

    // Intervening foreign committed entry inside (PT_VA, end) MUST fail closed!
    resident.in_flight.clear();
    resident
        .committed
        .insert(PT_VA + 64, ResidentValue::AllOnes(16));
    assert!(!resident.contained_span_is_uniform(PT_VA + 16, 112, 0xFF, false));

    // Compact `PaddedOnes` + `PatchedPaddedOnes` oracle parity for both
    // `diff_subrange` and `contained_span_is_uniform`:
    let mut pad_res = WaveResident::new(true);
    let prefix = page_table_row_bytes(&[10, 11, 12, 13], 4);
    pad_res.committed.insert(
        PT_VA,
        ResidentValue::PaddedOnes {
            prefix: prefix.clone(),
            total_len: 128,
        },
    );
    assert!(pad_res.contained_span_is_uniform(PT_VA + 16, 112, 0xFF, false));
    assert!(!pad_res.contained_span_is_uniform(PT_VA + 12, 116, 0xFF, false));
    assert!(!pad_res.contained_span_is_uniform(PT_VA + 16, 112, 0x00, false));

    // Patch at offset 16..20 -> [16..128) is no longer uniform 0xFF, [20..128) still is!
    pad_res.in_flight.push((
        PT_VA,
        InFlightEntry::Patch {
            full_len: 128,
            offset: 16,
            bytes: DeltaBytes::from_slice(&99i32.to_le_bytes()),
        },
    ));
    assert!(!pad_res.contained_span_is_uniform(PT_VA + 16, 112, 0xFF, true));
    assert!(pad_res.contained_span_is_uniform(PT_VA + 20, 108, 0xFF, true));

    // Verify `diff_padded_ones` & `diff_subrange_patched_padded_ones` against full-byte oracle!
    let mut full_base = vec![0xFFu8; 128];
    full_base[..prefix.len()].copy_from_slice(&prefix);
    let mut full_patched = full_base.clone();
    full_patched[16..20].copy_from_slice(&99i32.to_le_bytes());
    let oracle = |a: &[u8], b: &[u8]| -> Option<(usize, usize)> {
        if b.is_empty() {
            return None;
        }
        let common = a.len().min(b.len());
        let first = a[..common]
            .iter()
            .zip(&b[..common])
            .position(|(x, y)| x != y);
        match first {
            None => (b.len() > a.len()).then_some((a.len(), b.len())),
            Some(lo) => {
                let hi = if b.len() > a.len() {
                    b.len()
                } else {
                    a[lo..common]
                        .iter()
                        .zip(&b[lo..common])
                        .rposition(|(x, y)| x != y)
                        .map_or(lo + 1, |p| lo + p + 1)
                };
                Some((lo, hi))
            }
        }
    };
    let probes: &[Vec<u8>] = &[
        vec![],
        page_table_row_bytes(&[10, 11, 12, 13], 4),
        page_table_row_bytes(&[10, 11, 12, 13, 99], 5),
        page_table_row_bytes(&[10, 11, 12, 13, 99, 100], 6),
        page_table_row_bytes(&[10, 77, 12, 13, 99, -1, 55], 8),
        page_table_row_bytes(&[10, 11, 12, 13, 99], 32),
        page_table_row_bytes(&[10, 11, 12, 13, 99], 40),
    ];
    for p in probes {
        assert_eq!(
            super::diff_padded_ones(&prefix, 128, p),
            oracle(&full_base, p),
            "diff_padded_ones mismatch for len={}",
            p.len()
        );
        assert_eq!(
            super::diff_subrange_patched_padded_ones(&prefix, 128, 16, &99i32.to_le_bytes(), p),
            oracle(&full_patched, p),
            "diff_subrange_patched_padded_ones mismatch for len={}",
            p.len()
        );
    }
}

#[test]
#[ignore = "CPU release A/B benchmark: local-state WaveResident continuity across C32/C64/C256 DSV4.1 bursts"]
fn bench_local_state_wave_resident_continuity_ab() {
    const PAGE_COLS: usize = 2048; // 8,192 B per lane on DSV4.1 (262K ctx / 128 tok/page)
    const STATE_COLS: usize = 8; // 64 B per lane on DSV4.1 row8
    const GRAMMAR_WORDS: usize = 4_040; // 16,160 B on DSV4.1

    eprintln!(
        "\n=== Local-State WaveResident Continuity A/B (DSV4.1: pt={} B, rsr={} B) ===",
        PAGE_COLS * 4,
        STATE_COLS * 8
    );
    for &lanes in &[32usize, 64, 256] {
        let pt_base = 0x2000_0000u64;
        let rsr_base = 0x3000_0000u64;
        let seq_va = 0x4000_0000u64;
        let pt_row_bytes = PAGE_COLS * 4;
        let rsr_row_bytes = STATE_COLS * 8;

        let turn1_pages: Vec<Vec<i32>> = (0..lanes)
            .map(|s| (0..16).map(|p| (s * 64 + p + 1) as i32).collect())
            .collect();
        let turn2_disjoint_pages: Vec<Vec<i32>> = (0..lanes)
            .map(|s| (0..16).map(|p| (50_000 + s * 64 + p) as i32).collect())
            .collect();
        let turn2_prefix_pages: Vec<Vec<i32>> = (0..lanes)
            .map(|s| {
                let mut v = turn1_pages[s][..14].to_vec();
                v.push((80_000 + s * 2) as i32);
                v.push((80_000 + s * 2 + 1) as i32);
                v
            })
            .collect();

        let writes: Vec<Vec<LocalStageWrite>> = (0..lanes)
            .map(|s| {
                vec![
                    make_local_write(
                        "request_state_rows",
                        rsr_base + (s * rsr_row_bytes) as u64,
                        LocalWritePayload::Bytes(live_state_row_bytes(s as i64, STATE_COLS)),
                    ),
                    make_local_write(
                        "submission_sequence",
                        seq_va,
                        LocalWritePayload::Bytes((100 + s as i64).to_le_bytes().to_vec()),
                    ),
                ]
            })
            .collect();

        let mut base_arena = LocalStateBurstArena::default();
        let mut cand_arena = LocalStateBurstArena::default();

        // Warm resident state from Turn 1 `restore1`.
        let mut resident = WaveResident::new(true);
        {
            let mut sh = resident.begin_local_state_burst();
            for s in 0..lanes {
                let pt_va = pt_base + (s * pt_row_bytes) as u64;
                let _ = sh.diff_page_table_row(&resident, pt_va, &turn1_pages[s], PAGE_COLS);
                let _ = sh.filter_local_write(
                    &resident,
                    "request_state_rows",
                    writes[s][0].addr,
                    &writes[s][0].payload,
                );
            }
            resident.commit_local_state_burst(sh);
        }

        let scenarios: [(&str, &[Vec<i32>]); 3] = [
            ("snapshot_or_reply_warm", &turn1_pages),
            ("turn2_reuse_disjoint_16p", &turn2_disjoint_pages),
            ("turn2_reuse_shared_prefix_14p_plus_2p", &turn2_prefix_pages),
        ];

        for (name, pages_set) in scenarios {
            let iters = if lanes >= 256 { 400usize } else { 1000usize };

            // --- Baseline: full 8,192 B page_tables + 64 B rsr + 8 B seq per lane ---
            let mut base_bytes = 0usize;
            let mut base_copies = 0usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let total = lanes * (pt_row_bytes + rsr_row_bytes + 8);
                assert!(base_arena.begin_upload(total, lanes).unwrap());
                for s in 0..lanes {
                    let pt_va = pt_base + (s * pt_row_bytes) as u64;
                    let entries = [
                        (writes[s][0].addr, 0usize, rsr_row_bytes),
                        (writes[s][1].addr, 1usize, 8),
                    ];
                    base_arena
                        .pack_lane_payloads_with_pt_slice(
                            Some(PageTableUploadSlice::full(pt_va, &pages_set[s], PAGE_COLS)),
                            &entries,
                            |i| BurstPayload::from_local_payload(&writes[s][i].payload),
                            None,
                        )
                        .unwrap();
                }
                base_bytes = (0..lanes)
                    .map(|s| base_arena.lane_copies(s).iter().map(|c| c.2).sum::<usize>())
                    .sum();
                base_copies = (0..lanes).map(|s| base_arena.lane_copies(s).len()).sum();
                black_box(base_arena.upload_bytes().len());
                base_arena.mark_synced();
            }
            let base_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // --- Candidate: LocalStateBurstShadow diff + subrange pack (steady state) ---
            let mut cand_bytes = 0usize;
            let mut cand_copies = 0usize;
            let mut pt_slices: Vec<Option<PageTableUploadSlice<'_>>> = Vec::with_capacity(lanes);
            let mut lane_entries: Vec<Vec<(u64, usize, usize)>> = Vec::with_capacity(lanes);
            let t1 = Instant::now();
            for _ in 0..iters {
                let mut sh = resident.begin_local_state_burst();
                pt_slices.clear();
                lane_entries.clear();
                let mut total = 0usize;
                for s in 0..lanes {
                    let pt_va = pt_base + (s * pt_row_bytes) as u64;
                    let diff = sh.diff_page_table_row(&resident, pt_va, &pages_set[s], PAGE_COLS);
                    let slice =
                        PageTableUploadSlice::from_diff(pt_va, &pages_set[s], PAGE_COLS, diff);
                    if let Some(sl) = slice {
                        total += sl.len();
                    }
                    pt_slices.push(slice);
                    let mut es = Vec::with_capacity(2);
                    for (idx, w) in writes[s].iter().enumerate() {
                        if sh.filter_local_write(&resident, &w.buffer, w.addr, &w.payload) {
                            total += w.len();
                            es.push((w.addr, idx, w.len()));
                        }
                    }
                    lane_entries.push(es);
                }
                assert!(cand_arena.begin_upload(total, lanes).unwrap());
                for s in 0..lanes {
                    cand_arena
                        .pack_lane_payloads_with_pt_slice(
                            pt_slices[s],
                            &lane_entries[s],
                            |i| BurstPayload::from_local_payload(&writes[s][i].payload),
                            None,
                        )
                        .unwrap();
                }
                cand_bytes = (0..lanes)
                    .map(|s| cand_arena.lane_copies(s).iter().map(|c| c.2).sum::<usize>())
                    .sum();
                cand_copies = (0..lanes).map(|s| cand_arena.lane_copies(s).len()).sum();
                black_box(cand_arena.upload_bytes().len());
                cand_arena.mark_synced();
            }
            let cand_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let h2d_pct = 100.0 * (1.0 - cand_bytes as f64 / base_bytes.max(1) as f64);
            eprintln!(
                "C{lanes:<3} {name:<38} H2D {base_bytes:>9} -> {cand_bytes:>7} B (-{h2d_pct:5.2}%) | copies {base_copies:>4} -> {cand_copies:>4} | CPU {base_us:>7.2} -> {cand_us:>6.2} us ({:.2}x)",
                base_us / cand_us.max(1e-9)
            );
        }
        let _ = GRAMMAR_WORDS;
    }
}

#[test]
fn burst_partial_overwrite_preserves_cleared_holes_against_stale_committed() {
    const VA: u64 = 0x5000_0000;

    // Both evicted sides hold 0x22 on device but have stale 0x11 `committed`
    // entries starting exactly at the hole; each side must independently force
    // an upload rather than eliding.
    for &(hole_va, hole_len) in &[(VA, 16usize), (VA + 32, 32usize)] {
        let mut resident = WaveResident::new(true);
        resident
            .committed
            .insert(VA, ResidentValue::Bytes(vec![0x11; 16]));
        resident
            .committed
            .insert(VA + 32, ResidentValue::Bytes(vec![0x11; 32]));
        let mut shadow = resident.begin_local_state_burst();

        // Device becomes 0x22 across [VA, VA + 64).
        assert!(shadow.filter_frame_write(&resident, "page_tables", VA, Some(&[0x22; 64]), 64,));
        // Narrow middle overwrite evicts the wider 64 B overlay.
        assert!(shadow.filter_frame_write(
            &resident,
            "page_tables",
            VA + 16,
            Some(&[0x33; 16]),
            16,
        ));

        let stale = vec![0x11u8; hole_len];
        assert!(
            shadow.filter_frame_write(&resident, "page_tables", hole_va, Some(&stale), hole_len,),
            "evicted hole at {hole_va:#x} must not elide against stale committed bytes"
        );
    }
}

#[test]
fn page_table_diff_evicting_wider_overlay_preserves_cleared_holes() {
    const BASE: u64 = 0x6000_0000;
    const ROW: u64 = BASE + 4;

    // The evicted leading and trailing holes each have a stale `committed` entry
    // at their own start, so either missing hole would independently elide.
    for &(hole_va, hole_len) in &[(BASE, 4usize), (BASE + 12, 20usize)] {
        let mut resident = WaveResident::new(true);
        resident
            .committed
            .insert(BASE, ResidentValue::Bytes(vec![0x11; 4]));
        resident
            .committed
            .insert(BASE + 12, ResidentValue::Bytes(vec![0x11; 20]));
        let mut shadow = resident.begin_local_state_burst();

        // A wider raw page_tables overlay starts before the page-table row.
        assert!(shadow.filter_frame_write(&resident, "page_tables", BASE, Some(&[0x22; 32]), 32,));
        // Diffing the 8 B row at ROW evicts the wider overlay.
        assert_eq!(
            shadow.diff_page_table_row(&resident, ROW, &[1, 2], 2),
            PageTableDiff::Full
        );

        let stale = vec![0x11u8; hole_len];
        assert!(
            shadow.filter_frame_write(&resident, "page_tables", hole_va, Some(&stale), hole_len,),
            "page-table diff must not expose stale committed bytes at {hole_va:#x}"
        );
    }
}
