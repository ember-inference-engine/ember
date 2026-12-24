//! Parity tests and A/B benchmarks for `WaveResident` elision across all direct
//! prefill, packed prefill, resume batch, and zero-live upload packers,
//! including depth-2 pipelined `in_flight` / `next_in_flight` tracking and
//! prefill -> decode round-1 resident continuity.

use std::collections::{BTreeMap, HashSet};
use std::hint::black_box;
use std::time::Instant;

use ember_core::stage::Sampling;
use ember_core::stage_contract::{
    indexing, CompiledGraphStage, DirectGrammarOverride, DirectGrammarReportBytes,
    DirectGrammarRow, DirectSpecOverrides, SlotMask, StagedPayload, StagedWrite,
};

use super::{PendingResidentOp, ResidentValue, WaveResident, WaveUpload};
use crate::contract_spec::SpecWaveInputs;
use crate::contract_stage::{
    kind, CompiledContractCache, PackageContracts, PrefillBatchLaneRef, ResumeBatchLaneRef,
    SpecStageLane,
};
use crate::session::{RoundUploadArena, StagingIndex};

fn apply_upload_to_vram(vram: &mut BTreeMap<u64, u8>, upload: &WaveUpload) -> usize {
    let mut bytes = 0usize;
    let Some(arena) = upload.arena.as_ref() else {
        return 0;
    };
    for &(va, off, len) in &upload.copies {
        let slice = arena.get(off, len);
        for (i, &b) in slice.iter().enumerate() {
            vram.insert(va + i as u64, b);
        }
        bytes += len;
    }
    bytes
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

fn build_dsv41_prefill_fixture(
    grammar_words: usize,
) -> (PackageContracts, ember_core::LoadPlan, StagingIndex) {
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
    let page_cols = 2048u64;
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

fn build_c32_narrow_fixture(
    grammar_words: usize,
) -> (PackageContracts, ember_core::LoadPlan, StagingIndex) {
    let concurrency = 32u64;
    let page_cols = 2048u64;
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
    add("prefill_row", "int32", vec![1]);
    add("live_rows", "int32", vec![1]);
    add("row_slot_ids", "int32", vec![concurrency]);
    add("row_generations", "int64", vec![concurrency]);
    add("row_consumed", "int64", vec![concurrency]);
    add("row_sample_enabled", "int32", vec![concurrency]);
    add("request_state_rows", "int64", vec![concurrency, 1]);
    add("page_tables", "int32", vec![concurrency, page_cols]);
    add(
        "sampling_grammar_mask",
        "int32",
        vec![concurrency, grammar_words as u64],
    );
    add("token_ids", "int32", vec![4096]);
    add("positions", "int32", vec![4096, 3]);
    add("query_lengths", "int32", vec![concurrency]);
    add("speculative_prefix_limits", "int32", vec![concurrency]);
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
    let spec_contract = ember_core::GraphContract {
        name: "speculative32x4".to_string(),
        kind: kind::SPECULATIVE,
        pending_token: None,
        state_rows_per_request: 1,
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
                offset: b.offset.unwrap(),
            },
        })
        .collect();
    dir.scheduler.as_mut().expect("scheduler").buffers = sched_buffers;
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: vec![ember_core::plan::Allocation {
            name: "state".to_string(),
            va: 0x10_0000_0000,
            size: off + 4096,
            declared: off + 4096,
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
        graphs: 3,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let staging = StagingIndex::new(&plan, &dir);
    let model = ember_core::ModelContract {
        version: 6,
        vocabulary: 129_280,
        vision: Default::default(),
        audio: Default::default(),
        cache: ember_core::contract::CacheContract {
            page_tokens: 128,
            ..Default::default()
        },
        graphs: vec![resume_contract, term_prefill_contract, spec_contract],
        frontend: Default::default(),
    };
    let pkg = PackageContracts {
        path: std::path::PathBuf::new(),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 131_072,
        serving_page_tokens: 128,
        serving_concurrency: concurrency,
        serving_model_id: "dsv41-narrow32".to_string(),
        serving_snapshots: 0,
        prefill_chunk_size: 4096,
    };
    (pkg, plan, staging)
}

#[test]
fn single_lane_prefill_depth2_pipelined_matches_oracle_vram_and_elides_control_and_pages() {
    if RoundUploadArena::new(64).is_err() {
        return;
    }
    let words = 4040usize;
    let (pkg, plan, staging) = build_dsv41_prefill_fixture(words);
    let mut cache_ref = CompiledContractCache::default();
    let mut cache_opt = CompiledContractCache::default();
    let mut upload_ref = WaveUpload::default();
    let mut upload_a = WaveUpload::default();
    let mut upload_b = WaveUpload::default();
    let mut resident = WaveResident::new(true);

    let mut vram_ref = BTreeMap::new();
    let mut vram_opt = BTreeMap::new();
    let sampling = Sampling::default();
    let eos = [1u32, 2u32];
    let slot = 3i64;
    let prompt: Vec<u32> = (0..(32 * 4096)).map(|i| 100 + (i as u32 % 5000)).collect();
    let mut pages: Vec<i32> = Vec::new();
    let mut total_ref_bytes = 0usize;
    let mut total_opt_bytes = 0usize;
    let mut total_skipped = 0usize;

    // 32-chunk (128k-token) depth-2 pipelined single-lane prefill:
    // chunks 0..30 run `prefill4096`, chunk 31 runs `terminal_prefill4096` with
    // an unconstrained `DirectGrammarRow::Disabled` mask.
    let mut has_prev_in_flight = false;
    for chunk in 0..32usize {
        let start = chunk * 4096;
        let end = start + 4096;
        let target_pages = (end / 128).min(1024);
        while pages.len() < target_pages {
            pages.push(500 + pages.len() as i32);
        }
        let is_terminal = chunk == 31;
        let graph = if is_terminal {
            "terminal_prefill4096"
        } else {
            "prefill4096"
        };
        let seq = (chunk + 1) as i64;
        let lane = PrefillBatchLaneRef {
            slot,
            state_slot: slot * 8,
            generation: 77,
            consumed: start as i64,
            tokens: &prompt[start..end],
            pages: &pages,
            sample: is_terminal,
            sampling: &sampling,
            budget: 256,
            eos_count: eos.len(),
        };
        let gram_rows = [(slot as usize, DirectGrammarRow::Disabled)];
        let ov = is_terminal.then_some(DirectGrammarOverride {
            words,
            rows: &gram_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        });

        // Oracle: un-elided pack (`resident = None`).
        let ref_rep = upload_ref
            .pack_single_prefill_rung_compiled_with_grammar(
                &mut cache_ref,
                &pkg,
                &plan,
                &staging,
                graph,
                &lane,
                &prompt,
                &eos,
                seq,
                8,
                ov,
                None,
            )
            .expect("oracle pack ok")
            .expect("oracle pack staged");
        let ref_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);
        total_ref_bytes += ref_bytes;

        // Resident-tracked depth-2 pack into `upload_a` (while `upload_b` holds chunk-1).
        let opt_rep = upload_a
            .pack_single_prefill_rung_compiled_with_grammar(
                &mut cache_opt,
                &pkg,
                &plan,
                &staging,
                graph,
                &lane,
                &prompt,
                &eos,
                seq,
                8,
                ov,
                Some(&resident),
            )
            .expect("resident pack ok")
            .expect("resident pack staged");
        assert_eq!(opt_rep.graph, ref_rep.graph);
        assert_eq!(opt_rep.bytes, ref_rep.bytes);
        assert_eq!(opt_rep.sequence, ref_rep.sequence);
        assert!(upload_a.resident_tracked);
        if chunk > 0 {
            assert!(
                upload_a.skipped > 0,
                "chunk {chunk} must elide resident control/state buffers"
            );
            total_skipped += upload_a.skipped;
        }
        let opt_bytes = apply_upload_to_vram(&mut vram_opt, &upload_a);
        total_opt_bytes += opt_bytes;
        assert_eq!(
            vram_opt, vram_ref,
            "cumulative VRAM image must be bit-exact after depth-2 chunk {chunk}"
        );

        simulate_direct_enqueue(&mut upload_a, &mut resident);
        if has_prev_in_flight {
            assert_eq!(resident.in_flight_depth, 2);
            // Retire chunk-1 on its CUDA event (FIFO slot 0 -> committed; slot 1 -> in_flight).
            upload_b.synced();
            resident.commit_one_in_flight();
            assert_eq!(resident.in_flight_depth, 1);
        } else {
            assert_eq!(resident.in_flight_depth, 1);
        }
        if !is_terminal {
            std::mem::swap(&mut upload_a, &mut upload_b);
            has_prev_in_flight = true;
        } else {
            // Terminal stream_sync drains all remaining in-flight overlays.
            upload_a.synced();
            resident.commit_synced();
            assert_eq!(resident.in_flight_depth, 0);
        }
    }

    assert!(
        total_skipped >= 31,
        "expected >=31 skipped writes, got {total_skipped}"
    );
    assert!(
        total_opt_bytes < total_ref_bytes,
        "expected H2D byte savings across 128k prefill ({total_opt_bytes} vs {total_ref_bytes})"
    );
}

#[test]
fn packed_prefill_and_resume_batch_to_decode_round1_matches_oracle_vram() {
    if RoundUploadArena::new(64).is_err() {
        return;
    }
    let words = 4040usize;
    let (pkg, plan, staging) = build_c32_narrow_fixture(words);
    let mut cache_ref = CompiledContractCache::default();
    let mut cache_opt = CompiledContractCache::default();
    let mut upload_ref = WaveUpload::default();
    let mut upload_opt = WaveUpload::default();
    let mut resident = WaveResident::new(true);

    let mut vram_ref = BTreeMap::new();
    let mut vram_opt = BTreeMap::new();
    let sampling = Sampling::default();
    let eos = [1u32];

    let tokens: Vec<Vec<u32>> = (0..32)
        .map(|i| (0..64).map(|k| 1000 + (i * 64 + k) as u32).collect())
        .collect();
    let mut pages: Vec<Vec<i32>> = (0..32i32)
        .map(|i| (0..32i32).map(|k| i * 32 + k).collect())
        .collect();
    let disabled_rows: Vec<(usize, DirectGrammarRow<'_>)> =
        (0..32).map(|i| (i, DirectGrammarRow::Disabled)).collect();
    let custom_mask: Vec<u32> = (0..words)
        .map(|i| if i % 7 == 0 { 0xAAAA_5555 } else { !0 })
        .collect();

    // 1. Wave 1: C32 `narrow-terminal_packed_prefill32` (populates resident shadow).
    let pref_lanes_w1: Vec<PrefillBatchLaneRef<'_>> = (0..32)
        .map(|i| PrefillBatchLaneRef {
            slot: i as i64,
            state_slot: (i + 1) as i64,
            generation: 100 + i as i64,
            consumed: 4096,
            tokens: &tokens[i],
            pages: &pages[i],
            sample: true,
            sampling: &sampling,
            budget: 256,
            eos_count: 1,
        })
        .collect();
    let pref_ov = DirectGrammarOverride {
        words,
        rows: &disabled_rows,
        report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
    };

    upload_ref
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache_ref,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &pref_lanes_w1,
            &eos,
            1,
            1,
            Some(pref_ov),
            None,
        )
        .unwrap()
        .unwrap();
    let w1_ref_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);

    upload_opt
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache_opt,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &pref_lanes_w1,
            &eos,
            1,
            1,
            Some(pref_ov),
            Some(&resident),
        )
        .unwrap()
        .unwrap();
    let w1_opt_bytes = apply_upload_to_vram(&mut vram_opt, &upload_opt);
    assert_eq!(w1_opt_bytes, w1_ref_bytes);
    assert_eq!(vram_opt, vram_ref);
    simulate_direct_enqueue(&mut upload_opt, &mut resident);
    upload_opt.synced();
    resident.commit_synced();

    // 2. Wave 2: C32 `narrow-terminal_packed_prefill32` with same slots/pages (next chunk),
    //    plus slot 5 flipping to constrained grammar mask and slot 7 growing by 1 page
    //    (exercising `OtherOverlap` safely against the prior `[LeI32s, Uniform(0xFF)]` split).
    pages[7].push(9999);
    let mut mixed_rows = disabled_rows.clone();
    mixed_rows[5] = (5, DirectGrammarRow::Mask(&custom_mask));
    let mixed_ov = DirectGrammarOverride {
        words,
        rows: &mixed_rows,
        report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
    };
    let pref_lanes_w2: Vec<PrefillBatchLaneRef<'_>> = (0..32)
        .map(|i| PrefillBatchLaneRef {
            slot: i as i64,
            state_slot: (i + 1) as i64,
            generation: 100 + i as i64,
            consumed: 4160,
            tokens: &tokens[i],
            pages: &pages[i],
            sample: true,
            sampling: &sampling,
            budget: 256,
            eos_count: 1,
        })
        .collect();

    upload_ref
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache_ref,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &pref_lanes_w2,
            &eos,
            2,
            1,
            Some(mixed_ov),
            None,
        )
        .unwrap()
        .unwrap();
    let w2_ref_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);

    upload_opt
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache_opt,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &pref_lanes_w2,
            &eos,
            2,
            1,
            Some(mixed_ov),
            Some(&resident),
        )
        .unwrap()
        .unwrap();
    let w2_opt_bytes = apply_upload_to_vram(&mut vram_opt, &upload_opt);
    assert_eq!(vram_opt, vram_ref, "packed prefill wave 2 VRAM parity");
    // 31×16 KiB grammar masks + 31×8 KiB page tables = ~744 KiB elided!
    assert!(
        w2_opt_bytes * 5 < w2_ref_bytes,
        "expected >80% H2D elision on packed prefill wave 2 ({w2_opt_bytes} vs {w2_ref_bytes})"
    );
    simulate_direct_enqueue(&mut upload_opt, &mut resident);
    upload_opt.synced();
    resident.commit_synced();

    // 3. Wave 3: C32 `narrow-resume32` -> Decode Round 1 (`speculative32x4`) continuity!
    let resume_lanes: Vec<ResumeBatchLaneRef<'_>> = (0..32)
        .map(|i| ResumeBatchLaneRef {
            slot: i as i64,
            state_slot: (i + 1) as i64,
            generation: 100 + i as i64,
            consumed: 4224,
            pages: &pages[i],
            sampling: &sampling,
            budget: 256,
            eos_count: 1,
        })
        .collect();
    let resume_ov = DirectGrammarOverride {
        words,
        rows: &disabled_rows,
        report_bytes: DirectGrammarReportBytes::Exclude,
    };
    upload_ref
        .pack_resume_batch_compiled(
            &mut cache_ref,
            &pkg,
            &plan,
            &staging,
            "narrow-resume32",
            &resume_lanes,
            &eos,
            3,
            1,
            SlotMask::ALL,
            Some(resume_ov),
            None,
        )
        .unwrap()
        .unwrap();
    let w3_ref_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);

    upload_opt
        .pack_resume_batch_compiled(
            &mut cache_opt,
            &pkg,
            &plan,
            &staging,
            "narrow-resume32",
            &resume_lanes,
            &eos,
            3,
            1,
            SlotMask::ALL,
            Some(resume_ov),
            Some(&resident),
        )
        .unwrap()
        .unwrap();
    let w3_opt_bytes = apply_upload_to_vram(&mut vram_opt, &upload_opt);
    assert_eq!(vram_opt, vram_ref, "narrow-resume32 VRAM parity");
    assert!(
        w3_opt_bytes * 10 < w3_ref_bytes,
        "expected >90% H2D elision on narrow-resume32 ({w3_opt_bytes} vs {w3_ref_bytes})"
    );
    simulate_direct_enqueue(&mut upload_opt, &mut resident);
    upload_opt.synced();
    resident.commit_synced();

    // 3b. Wide batched resume (`SlotMask::EMPTY`, `grammar_override = None`, matching `local_rungs.rs`):
    upload_ref
        .pack_resume_batch_compiled(
            &mut cache_ref,
            &pkg,
            &plan,
            &staging,
            "narrow-resume32",
            &resume_lanes,
            &eos,
            4,
            1,
            SlotMask::EMPTY,
            None,
            None,
        )
        .unwrap()
        .unwrap();
    let w3b_ref_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);

    upload_opt
        .pack_resume_batch_compiled(
            &mut cache_opt,
            &pkg,
            &plan,
            &staging,
            "narrow-resume32",
            &resume_lanes,
            &eos,
            4,
            1,
            SlotMask::EMPTY,
            None,
            Some(&resident),
        )
        .unwrap()
        .unwrap();
    let w3b_opt_bytes = apply_upload_to_vram(&mut vram_opt, &upload_opt);
    assert_eq!(vram_opt, vram_ref, "wide batched resume VRAM parity");
    assert!(
        w3b_opt_bytes * 100 < w3b_ref_bytes,
        "expected >99% H2D elision on repeat batched resume ({w3b_opt_bytes} vs {w3b_ref_bytes})"
    );
    simulate_direct_enqueue(&mut upload_opt, &mut resident);
    upload_opt.synced();
    resident.commit_synced();

    // 4. Decode Round 1 (`speculative32x4`) inherits ALL 32 lanes' `page_tables`,
    //    `sampling_grammar_mask`, `request_state_rows`, `row_slot_ids`,
    //    `row_generations`, and `live_rows` from `narrow-resume32`!
    let spec_contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "speculative32x4")
        .unwrap();
    let spec_compiled = CompiledGraphStage::compile(spec_contract, &plan, Some(&pkg.model.cache));
    let spec = ember_core::mtp::SpecGraph::from_name("speculative32x4").unwrap();
    let spec_lanes: Vec<SpecStageLane<'_>> = (0..32)
        .map(|i| SpecStageLane {
            row: i,
            slot: i as i64,
            state_slot: (i + 1) as i64,
            generation: 100 + i as i64,
            consumed: 4224,
            length: 4,
            pending: -1,
            pages: &pages[i],
            seed: i as u64,
            top_k: 20,
            eos_count: 1,
        })
        .collect();
    let wave_inputs = SpecWaveInputs {
        graph: "speculative32x4",
        lanes: &spec_lanes,
        seq: 4,
        budget: 256,
        sampling: &sampling,
        execution_rows: 1,
    };

    let cold_resident = WaveResident::new(true);
    upload_ref
        .pack_speculative_wave_compiled_with_overrides(
            &spec_compiled,
            spec_contract,
            spec,
            &pkg,
            &plan,
            &wave_inputs,
            &eos,
            &cold_resident,
            false,
            DirectSpecOverrides::default(),
        )
        .unwrap()
        .unwrap();
    let dec_cold_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);

    upload_opt
        .pack_speculative_wave_compiled_with_overrides(
            &spec_compiled,
            spec_contract,
            spec,
            &pkg,
            &plan,
            &wave_inputs,
            &eos,
            &resident,
            false,
            DirectSpecOverrides::default(),
        )
        .unwrap()
        .unwrap();
    let dec_warm_bytes = apply_upload_to_vram(&mut vram_opt, &upload_opt);
    assert_eq!(
        vram_opt, vram_ref,
        "decode round 1 after narrow-resume32 VRAM parity"
    );
    // Decode round 1 must skip all 32×16 KiB masks + 32×128 B page tables + state rows!
    assert!(
        dec_warm_bytes * 50 < dec_cold_bytes,
        "decode round 1 should elide >98% of bytes inherited from resume ({dec_warm_bytes} vs {dec_cold_bytes})"
    );
}

#[test]
fn zero_live_dp_ep_resident_elision_matches_oracle_vram() {
    if RoundUploadArena::new(64).is_err() {
        return;
    }
    let (pkg, plan, _staging) = build_dsv41_prefill_fixture(4040);
    let mut upload_ref = WaveUpload::default();
    let mut upload_opt = WaveUpload::default();
    let mut resident = WaveResident::new(true);

    for gname in ["decode64", "prefill4096"] {
        let Some(contract) = pkg.model.graphs.iter().find(|g| g.name == gname) else {
            continue;
        };
        let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
        let mut vram_ref = BTreeMap::new();
        let mut vram_opt = BTreeMap::new();
        resident.invalidate();

        for step in 0..4i64 {
            let seq = 100 + step;
            upload_ref
                .pack_zero_live_compiled(&compiled, contract, plan.concurrency, seq, None)
                .unwrap()
                .unwrap();
            let ref_bytes = apply_upload_to_vram(&mut vram_ref, &upload_ref);

            upload_opt
                .pack_zero_live_compiled(
                    &compiled,
                    contract,
                    plan.concurrency,
                    seq,
                    Some(&resident),
                )
                .unwrap()
                .unwrap();
            let opt_bytes = apply_upload_to_vram(&mut vram_opt, &upload_opt);
            assert_eq!(
                vram_opt, vram_ref,
                "zero-live {gname} step {step} VRAM parity"
            );
            if step > 0 {
                assert!(
                    opt_bytes < ref_bytes,
                    "zero-live {gname} step {step} must elide static control buffers ({opt_bytes} vs {ref_bytes})"
                );
                assert!(upload_opt.skipped > 0);
            }
            simulate_direct_enqueue(&mut upload_opt, &mut resident);
            upload_opt.synced();
            resident.commit_synced();
        }
    }
}

#[test]
fn depth2_empty_op_slot_fail_closed_deterministic_and_uniform_non_ff_bytes() {
    if RoundUploadArena::new(64).is_err() {
        return;
    }
    // 1. Depth-2 empty-op rung occupies FIFO slot 0 so `commit_one_in_flight`
    //    never prematurely commits rung 2 (`next_in_flight`).
    let mut resident = WaveResident::new(true);
    let mut ops1 = Vec::new();
    resident.record_prefill_in_flight(&mut ops1, &[]);
    assert_eq!(resident.in_flight_depth, 1);
    assert!(resident.can_diff_prefill_in_flight());

    let mut ops2 = vec![PendingResidentOp::Set(0x2000, ResidentValue::AllOnes(64))];
    resident.record_prefill_in_flight(&mut ops2, &[(0x2000, 0, 64)]);
    assert_eq!(resident.in_flight_depth, 2);
    assert!(!resident.can_diff_prefill_in_flight());
    assert!(!resident.committed.contains_key(&0x2000));

    // Retire rung 1 (empty ops) -> rung 2 shifts into `in_flight` (still uncommitted!).
    resident.commit_one_in_flight();
    assert_eq!(resident.in_flight_depth, 1);
    assert!(resident.can_diff_prefill_in_flight());
    assert!(
        !resident.committed.contains_key(&0x2000),
        "rung 2 must stay in_flight, not committed, when rung 1 retires"
    );
    assert!(resident.in_flight_get(0x2000).is_some());

    // Retire rung 2 -> promoted to `committed`.
    resident.commit_one_in_flight();
    assert_eq!(resident.in_flight_depth, 0);
    assert_eq!(
        resident.committed.get(&0x2000),
        Some(&ResidentValue::AllOnes(64))
    );

    // 2. Depth overflow (3rd `record_prefill_in_flight`) and `invalidate_spans`
    //    while in_flight_depth > 0 both fail closed via full `invalidate()`.
    let mut r_a = vec![PendingResidentOp::Set(0x3000, ResidentValue::AllZeros(32))];
    resident.record_prefill_in_flight(&mut r_a, &[(0x3000, 0, 32)]);
    let mut r_b = vec![PendingResidentOp::Set(0x4000, ResidentValue::AllZeros(32))];
    resident.record_prefill_in_flight(&mut r_b, &[(0x4000, 0, 32)]);
    let mut r_c = vec![PendingResidentOp::Set(0x5000, ResidentValue::AllZeros(32))];
    resident.record_prefill_in_flight(&mut r_c, &[(0x5000, 0, 32)]);
    assert_eq!(resident.in_flight_depth, 0);
    assert!(resident.committed.is_empty());

    // 3. `--deterministic` (`WaveResident::new(false)`) stays on the raw direct path.
    let (pkg, plan, _staging) = build_dsv41_prefill_fixture(64);
    let contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "prefill4096")
        .unwrap();
    let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
    let det_resident = WaveResident::new(false);
    let mut upload = WaveUpload::default();
    assert!(upload
        .pack_zero_live_compiled(
            &compiled,
            contract,
            plan.concurrency,
            1,
            Some(&det_resident)
        )
        .unwrap()
        .is_some());
    assert!(!upload.resident_tracked);
    assert_eq!(upload.skipped, 0);

    // 4. `DirectWavePacker::emit` handles non-0x00/0xFF `StagedPayload::Uniform`
    //    and `StagedPayload::LeU32sAsI64` accurately without corruption or panic.
    let mut res = WaveResident::new(true);
    let mut up = WaveUpload::default();
    let mut vram = BTreeMap::new();
    let run_synthetic = |up: &mut WaveUpload,
                         res: &mut WaveResident,
                         vram: &mut BTreeMap<u64, u8>,
                         payload: StagedPayload<'_>| {
        up.run_direct_prefill_stage(Some(res), |_scratch, sink| {
            sink.emit(StagedWrite {
                alloc: "state",
                alloc_va: 0x10_0000,
                alloc_size: 4096,
                buffer: "sample_enabled",
                offset: 0,
                addr: 0x10_0000,
                payload,
            })?;
            Ok(ember_core::stage_contract::DirectStageOutcome::Staged(
                ember_core::stage_contract::DirectStageSummary {
                    total_bytes: 16,
                    completion_frame: 0,
                },
            ))
        })
        .unwrap()
        .unwrap();
        let written = apply_upload_to_vram(vram, up);
        simulate_direct_enqueue(up, res);
        up.synced();
        res.commit_synced();
        written
    };

    // First write Uniform(0x01, 16) -> must record Bytes([1; 16]), NOT AllZeros(16)!
    assert_eq!(
        run_synthetic(
            &mut up,
            &mut res,
            &mut vram,
            StagedPayload::Uniform {
                byte: 0x01,
                len: 16
            }
        ),
        16
    );
    assert_eq!(
        (0..16u64)
            .map(|o| vram[&(0x10_0000 + o)])
            .collect::<Vec<_>>(),
        vec![0x01u8; 16]
    );
    // Second write Uniform(0x01, 16) -> 100% elided (0 bytes written)!
    assert_eq!(
        run_synthetic(
            &mut up,
            &mut res,
            &mut vram,
            StagedPayload::Uniform {
                byte: 0x01,
                len: 16
            }
        ),
        0
    );
    // Third write Uniform(0x00, 16) -> MUST NOT be falsely elided against 0x01!
    assert_eq!(
        run_synthetic(
            &mut up,
            &mut res,
            &mut vram,
            StagedPayload::Uniform {
                byte: 0x00,
                len: 16
            }
        ),
        16
    );
    assert_eq!(
        (0..16u64)
            .map(|o| vram[&(0x10_0000 + o)])
            .collect::<Vec<_>>(),
        vec![0x00u8; 16]
    );
    // Fourth write LeU32sAsI64([7, 9]) -> safe fallback with subrange diffing
    // against prior AllZeros(16) (only bytes 0..9 differ, trailing 7 bytes are 0),
    // zero panic, exact 16-byte VRAM image!
    let ids = [7u32, 9u32];
    assert_eq!(
        run_synthetic(
            &mut up,
            &mut res,
            &mut vram,
            StagedPayload::LeU32sAsI64(&ids)
        ),
        9
    );
    let mut expected_i64 = Vec::new();
    expected_i64.extend_from_slice(&7u64.to_le_bytes());
    expected_i64.extend_from_slice(&9u64.to_le_bytes());
    assert_eq!(
        (0..16u64)
            .map(|o| vram[&(0x10_0000 + o)])
            .collect::<Vec<_>>(),
        expected_i64
    );
}

#[test]
fn mixed_fallback_direct_depth2_fifo_and_epoch_drift_fail_closed() {
    if RoundUploadArena::new(64).is_err() {
        return;
    }
    fn pack_synthetic(up: &mut WaveUpload, resident: Option<&WaveResident>, va: u64, byte: u8) {
        up.run_direct_prefill_stage(resident, |_scratch, sink| {
            sink.emit(ember_core::stage_contract::StagedWrite {
                alloc: "staging",
                alloc_va: va,
                alloc_size: 4096,
                buffer: "sample_enabled",
                offset: 0,
                addr: va,
                payload: StagedPayload::Uniform { byte, len: 16 },
            })?;
            Ok(ember_core::stage_contract::DirectStageOutcome::Staged(
                ember_core::stage_contract::DirectStageSummary {
                    total_bytes: 16,
                    completion_frame: 0,
                },
            ))
        })
        .expect("synthetic stage")
        .expect("synthetic staged");
    }

    fn enqueue_stub(serving: &mut crate::serve::Serving, label: &'static str) -> usize {
        let mut submitted = 0usize;
        crate::serve::Serving::enqueue_packed_prefill_upload_inner(
            &mut serving.prefill_upload,
            &mut serving.wave_resident,
            label,
            |up| {
                if !up.copies.is_empty() {
                    up.unsynced = true;
                    submitted += 1;
                }
                Ok(())
            },
        )
        .expect(label);
        submitted
    }

    let mut serving = crate::serve::tests::session_store_serving(128);
    assert!(serving.wave_resident.is_enabled());

    // Part A: non-direct rung 0 -> direct rung 1 -> fallback rung 2 while rung 1 is still in flight.
    // Rung 0: non-direct upload (does not push onto WaveResident's FIFO).
    pack_synthetic(&mut serving.prefill_upload, None, 0x20_0000, 0x00);
    assert_eq!(enqueue_stub(&mut serving, "non-direct rung 0"), 1);
    assert_eq!(serving.prefill_upload.resident_in_flight_epoch, None);
    assert!(!serving.wave_resident.has_in_flight());
    assert_eq!(serving.wave_resident.in_flight_depth, 0);

    // Pipeline rung 0 into `prefill_upload_alt`.
    std::mem::swap(&mut serving.prefill_upload, &mut serving.prefill_upload_alt);

    // Rung 1: direct resident-tracked upload on `prefill_upload`.
    let inv_r1 = serving.wave_resident.invalidation_epoch();
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x01,
    );
    assert_eq!(enqueue_stub(&mut serving, "direct rung 1"), 1);
    assert_eq!(
        serving.prefill_upload.resident_in_flight_epoch,
        Some(inv_r1)
    );
    assert!(serving.wave_resident.has_in_flight());
    assert_eq!(serving.wave_resident.in_flight_depth, 1);
    assert!(serving.wave_resident.committed.is_empty());

    // Retire non-direct rung 0 (`prefill_upload_alt`): MUST NOT pop rung 1!
    serving.prefill_upload_alt_synced_one();
    assert!(
        serving.wave_resident.has_in_flight(),
        "retiring non-direct rung 0 must not prematurely commit direct rung 1"
    );
    assert_eq!(serving.wave_resident.in_flight_depth, 1);
    assert!(serving.wave_resident.committed.is_empty());

    // Swap rung 1 into `prefill_upload_alt`, then rung 2 takes a Frame fallback
    // (`invalidate_spans`) on a disjoint address while rung 1 is still executing.
    std::mem::swap(&mut serving.prefill_upload, &mut serving.prefill_upload_alt);
    serving
        .wave_resident
        .invalidate_spans(&[(0x30_0000, 0, 16)]);
    assert!(
        !serving.wave_resident.has_in_flight(),
        "invalidate_spans during active direct rung 1 must fail closed to full invalidate()"
    );
    assert_eq!(serving.wave_resident.in_flight_depth, 0);
    assert!(serving.wave_resident.committed.is_empty());
    let inv_r3 = serving.wave_resident.invalidation_epoch();
    assert_ne!(inv_r3, inv_r1);

    // Even if rung 3 enqueues at the new invalidation epoch before stale rung 1 retires,
    // retiring rung 1 (`Some(inv_r1) != Some(inv_r3)`) must not pop rung 3.
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x02,
    );
    assert_eq!(enqueue_stub(&mut serving, "direct rung 3"), 1);
    assert_eq!(serving.wave_resident.in_flight_depth, 1);
    serving.prefill_upload_alt_synced_one();
    assert_eq!(
        serving.wave_resident.in_flight_depth, 1,
        "retiring stale-epoch alt bank must not pop newer-epoch rung 3"
    );
    assert!(serving.wave_resident.committed.is_empty());
    serving.prefill_upload_synced();
    assert_eq!(serving.wave_resident.in_flight_depth, 0);
    assert_eq!(
        serving.wave_resident.committed.get(&0x10_0000),
        Some(&ResidentValue::Bytes(vec![0x02; 16]))
    );

    // Part B: healthy non-direct -> direct -> direct (and 0-op elided direct) depth-2 FIFO progression.
    serving.wave_resident.invalidate();
    pack_synthetic(&mut serving.prefill_upload, None, 0x20_0000, 0x00);
    assert_eq!(enqueue_stub(&mut serving, "partB non-direct"), 1);
    std::mem::swap(&mut serving.prefill_upload, &mut serving.prefill_upload_alt);
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x03,
    );
    assert_eq!(enqueue_stub(&mut serving, "partB direct 1"), 1);
    serving.prefill_upload_alt_synced_one();
    assert_eq!(serving.wave_resident.in_flight_depth, 1);
    assert!(serving.wave_resident.committed.is_empty());

    std::mem::swap(&mut serving.prefill_upload, &mut serving.prefill_upload_alt);
    // 100%-elided rung 2 (same byte 0x03 as in-flight rung 1 -> 0 copies, 0 pending ops)
    // must still carry `Some(invalidation_epoch)` and occupy depth slot 2.
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x03,
    );
    assert_eq!(enqueue_stub(&mut serving, "partB direct 2 elided"), 0);
    assert_eq!(serving.wave_resident.in_flight_depth, 2);
    assert_eq!(
        serving.prefill_upload.resident_in_flight_epoch,
        Some(serving.wave_resident.invalidation_epoch())
    );
    serving.prefill_upload_alt_synced_one();
    assert_eq!(serving.wave_resident.in_flight_depth, 1);
    assert_eq!(
        serving.wave_resident.committed.get(&0x10_0000),
        Some(&ResidentValue::Bytes(vec![0x03; 16]))
    );
    std::mem::swap(&mut serving.prefill_upload, &mut serving.prefill_upload_alt);
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x04,
    );
    assert_eq!(enqueue_stub(&mut serving, "partB direct 3"), 1);
    assert_eq!(serving.wave_resident.in_flight_depth, 2);
    // Retiring the 0-op elided rung 2 MUST decrement depth 2 -> 1 without prematurely
    // committing rung 3 (0x04) into committed!
    serving.prefill_upload_alt_synced_one();
    assert_eq!(serving.wave_resident.in_flight_depth, 1);
    assert_eq!(
        serving.wave_resident.committed.get(&0x10_0000),
        Some(&ResidentValue::Bytes(vec![0x03; 16]))
    );
    serving.prefill_upload_synced();
    assert_eq!(serving.wave_resident.in_flight_depth, 0);
    assert_eq!(
        serving.wave_resident.committed.get(&0x10_0000),
        Some(&ResidentValue::Bytes(vec![0x04; 16]))
    );

    // Part C: epoch drift between pack and enqueue MUST fail closed BEFORE GPU submission.
    // Calling the real `Serving::enqueue_packed_prefill_upload` on a sessionless `Serving`
    // would panic if it ever reached `&self.s.cuda`, proving zero GPU submission occurs.
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x05,
    );
    assert!(serving.prefill_upload.resident_tracked);
    let drifted_epoch_before = serving.wave_resident.epoch();
    serving.wave_resident.invalidate();
    let drifted_epoch = serving.wave_resident.epoch();
    assert_ne!(drifted_epoch, drifted_epoch_before);

    let err = serving
        .enqueue_packed_prefill_upload("stale epoch direct")
        .expect_err("epoch drift must fail closed before submitting partial differential upload");
    assert!(
        err.1.to_string().contains("epoch drifted"),
        "unexpected error: {}",
        err.1
    );
    assert!(
        !serving.prefill_upload.is_unsynced(),
        "stale differential upload must never reach enqueue_copies_on / GPU submission"
    );
    assert!(!serving.prefill_upload.resident_tracked);
    assert_eq!(serving.prefill_upload.resident_in_flight_epoch, None);
    assert!(!serving.wave_resident.has_in_flight());
    assert_ne!(serving.wave_resident.epoch(), drifted_epoch);

    // Part D: `set_in_flight_drain` while depth-2 `next_in_flight` is active MUST fail closed.
    serving.prefill_upload.synced();
    serving.prefill_upload_alt.synced();
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x06,
    );
    assert_eq!(enqueue_stub(&mut serving, "partD direct 1"), 1);
    std::mem::swap(&mut serving.prefill_upload, &mut serving.prefill_upload_alt);
    pack_synthetic(
        &mut serving.prefill_upload,
        Some(&serving.wave_resident),
        0x10_0000,
        0x07,
    );
    assert_eq!(enqueue_stub(&mut serving, "partD direct 2"), 1);
    assert_eq!(serving.wave_resident.in_flight_depth, 2);
    let epoch_before_drain = serving.wave_resident.epoch();
    let mut stray_ops = vec![PendingResidentOp::Set(
        0x40_0000,
        ResidentValue::AllOnes(16),
    )];
    serving.wave_resident.set_in_flight_drain(&mut stray_ops);
    assert!(stray_ops.is_empty());
    assert!(!serving.wave_resident.has_in_flight());
    assert_eq!(serving.wave_resident.in_flight_depth, 0);
    assert!(serving.wave_resident.committed.is_empty());
    assert_ne!(serving.wave_resident.epoch(), epoch_before_drain);
    serving.prefill_upload.synced();
    serving.prefill_upload_alt.synced();
}

#[test]
#[ignore]
fn bench_direct_prefill_wave_resident_elision() {
    if RoundUploadArena::new(64).is_err() {
        eprintln!("skipped: RoundUploadArena unavailable");
        return;
    }
    let words = 4040usize;
    let sampling = Sampling::default();
    let eos = [1u32, 2u32];

    let report = |label: &str,
                  iters: usize,
                  raw_bytes: usize,
                  opt_bytes: usize,
                  raw_copies: usize,
                  opt_copies: usize,
                  raw_ns: u128,
                  opt_ns: u128| {
        let raw_us = raw_ns as f64 / iters as f64 / 1000.0;
        let opt_us = opt_ns as f64 / iters as f64 / 1000.0;
        let byte_drop = 100.0 * (1.0 - (opt_bytes as f64 / raw_bytes.max(1) as f64));
        let speedup = raw_us / opt_us.max(1e-9);
        eprintln!(
            "[bench] {label:42} | H2D: {raw_bytes:8} B -> {opt_bytes:8} B (-{byte_drop:5.1}%) | \
             copies: {raw_copies:3} -> {opt_copies:3} | CPU: {raw_us:7.2} us -> {opt_us:7.2} us ({speedup:.2}x)"
        );
    };

    // 1. 32-chunk (128k) single-lane prefill (`prefill4096` x 31 + `terminal_prefill4096`).
    {
        let (pkg, plan, staging) = build_dsv41_prefill_fixture(words);
        let prompt: Vec<u32> = (0..(32 * 4096)).map(|i| 100 + (i as u32 % 5000)).collect();
        let all_pages: Vec<i32> = (0..1024).map(|i| 500 + i).collect();
        let gram_rows = [(3usize, DirectGrammarRow::Disabled)];
        let ov_term = DirectGrammarOverride {
            words,
            rows: &gram_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let iters = 40usize;

        let mut c1 = CompiledContractCache::default();
        let mut u1 = WaveUpload::default();
        let mut raw_bytes = 0usize;
        let mut raw_copies = 0usize;
        let t0 = Instant::now();
        for it in 0..iters {
            for chunk in 0..32usize {
                let start = chunk * 4096;
                let end = start + 4096;
                let is_term = chunk == 31;
                let graph = if is_term {
                    "terminal_prefill4096"
                } else {
                    "prefill4096"
                };
                let lane = PrefillBatchLaneRef {
                    slot: 3,
                    state_slot: 24,
                    generation: 77,
                    consumed: start as i64,
                    tokens: &prompt[start..end],
                    pages: &all_pages[..(end / 128)],
                    sample: is_term,
                    sampling: &sampling,
                    budget: 256,
                    eos_count: eos.len(),
                };
                let _ = black_box(
                    u1.pack_single_prefill_rung_compiled_with_grammar(
                        &mut c1,
                        &pkg,
                        &plan,
                        &staging,
                        graph,
                        &lane,
                        &prompt,
                        &eos,
                        (it * 32 + chunk + 1) as i64,
                        8,
                        is_term.then_some(ov_term),
                        None,
                    )
                    .unwrap(),
                );
                if it == 0 {
                    raw_bytes += u1.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
                    raw_copies += u1.copies.len();
                }
            }
        }
        let raw_ns = t0.elapsed().as_nanos();

        let mut c2 = CompiledContractCache::default();
        let mut ua = WaveUpload::default();
        let mut ub = WaveUpload::default();
        let mut res = WaveResident::new(true);
        let mut opt_bytes = 0usize;
        let mut opt_copies = 0usize;
        let t1 = Instant::now();
        for it in 0..iters {
            res.invalidate();
            let mut has_prev = false;
            for chunk in 0..32usize {
                let start = chunk * 4096;
                let end = start + 4096;
                let is_term = chunk == 31;
                let graph = if is_term {
                    "terminal_prefill4096"
                } else {
                    "prefill4096"
                };
                let lane = PrefillBatchLaneRef {
                    slot: 3,
                    state_slot: 24,
                    generation: 77,
                    consumed: start as i64,
                    tokens: &prompt[start..end],
                    pages: &all_pages[..(end / 128)],
                    sample: is_term,
                    sampling: &sampling,
                    budget: 256,
                    eos_count: eos.len(),
                };
                let _ = black_box(
                    ua.pack_single_prefill_rung_compiled_with_grammar(
                        &mut c2,
                        &pkg,
                        &plan,
                        &staging,
                        graph,
                        &lane,
                        &prompt,
                        &eos,
                        (it * 32 + chunk + 1) as i64,
                        8,
                        is_term.then_some(ov_term),
                        Some(&res),
                    )
                    .unwrap(),
                );
                if it == 0 {
                    opt_bytes += ua.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
                    opt_copies += ua.copies.len();
                }
                simulate_direct_enqueue(&mut ua, &mut res);
                if has_prev {
                    ub.synced();
                    res.commit_one_in_flight();
                }
                if !is_term {
                    std::mem::swap(&mut ua, &mut ub);
                    has_prev = true;
                } else {
                    ua.synced();
                    res.commit_synced();
                }
            }
        }
        let opt_ns = t1.elapsed().as_nanos();
        report(
            "single_prefill_128k_32chunks_depth2",
            iters,
            raw_bytes,
            opt_bytes,
            raw_copies,
            opt_copies,
            raw_ns,
            opt_ns,
        );
    }

    // 2. C32 `narrow-terminal_packed_prefill32` steady-state wave.
    {
        let (pkg, plan, staging) = build_c32_narrow_fixture(words);
        let tokens: Vec<Vec<u32>> = (0..32)
            .map(|i| (0..64).map(|k| 1000 + (i * 64 + k) as u32).collect())
            .collect();
        let pages: Vec<Vec<i32>> = (0..32i32)
            .map(|i| (0..32i32).map(|k| i * 32 + k).collect())
            .collect();
        let disabled_rows: Vec<(usize, DirectGrammarRow<'_>)> =
            (0..32).map(|i| (i, DirectGrammarRow::Disabled)).collect();
        let ov = DirectGrammarOverride {
            words,
            rows: &disabled_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let lanes: Vec<PrefillBatchLaneRef<'_>> = (0..32)
            .map(|i| PrefillBatchLaneRef {
                slot: i as i64,
                state_slot: (i + 1) as i64,
                generation: 100 + i as i64,
                consumed: 4096,
                tokens: &tokens[i],
                pages: &pages[i],
                sample: true,
                sampling: &sampling,
                budget: 256,
                eos_count: 1,
            })
            .collect();
        let iters = 500usize;

        let mut c1 = CompiledContractCache::default();
        let mut u1 = WaveUpload::default();
        // Warmup.
        u1.pack_packed_prefill_compiled_with_grammar(
            &mut c1,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &lanes,
            &eos,
            1,
            1,
            Some(ov),
            None,
        )
        .unwrap();
        let raw_bytes = u1.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
        let raw_copies = u1.copies.len();
        let t0 = Instant::now();
        for it in 0..iters {
            let _ = black_box(
                u1.pack_packed_prefill_compiled_with_grammar(
                    &mut c1,
                    &pkg,
                    &plan,
                    &staging,
                    "narrow-terminal_packed_prefill32",
                    &lanes,
                    &eos,
                    (it + 2) as i64,
                    1,
                    Some(ov),
                    None,
                )
                .unwrap(),
            );
        }
        let raw_ns = t0.elapsed().as_nanos();

        let mut c2 = CompiledContractCache::default();
        let mut u2 = WaveUpload::default();
        let mut res = WaveResident::new(true);
        // Warmup populates resident shadow.
        u2.pack_packed_prefill_compiled_with_grammar(
            &mut c2,
            &pkg,
            &plan,
            &staging,
            "narrow-terminal_packed_prefill32",
            &lanes,
            &eos,
            1,
            1,
            Some(ov),
            Some(&res),
        )
        .unwrap();
        simulate_direct_enqueue(&mut u2, &mut res);
        u2.synced();
        res.commit_synced();
        let mut opt_bytes = 0usize;
        let mut opt_copies = 0usize;
        let t1 = Instant::now();
        for it in 0..iters {
            let _ = black_box(
                u2.pack_packed_prefill_compiled_with_grammar(
                    &mut c2,
                    &pkg,
                    &plan,
                    &staging,
                    "narrow-terminal_packed_prefill32",
                    &lanes,
                    &eos,
                    (it + 2) as i64,
                    1,
                    Some(ov),
                    Some(&res),
                )
                .unwrap(),
            );
            if it == 0 {
                opt_bytes = u2.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
                opt_copies = u2.copies.len();
            }
            simulate_direct_enqueue(&mut u2, &mut res);
            u2.synced();
            res.commit_synced();
        }
        let opt_ns = t1.elapsed().as_nanos();
        report(
            "packed_prefill32_steady_wave",
            iters,
            raw_bytes,
            opt_bytes,
            raw_copies,
            opt_copies,
            raw_ns,
            opt_ns,
        );

        // 3. C32 `narrow-resume32` steady-state wave.
        let rlanes: Vec<ResumeBatchLaneRef<'_>> = (0..32)
            .map(|i| ResumeBatchLaneRef {
                slot: i as i64,
                state_slot: (i + 1) as i64,
                generation: 100 + i as i64,
                consumed: 4224,
                pages: &pages[i],
                sampling: &sampling,
                budget: 256,
                eos_count: 1,
            })
            .collect();
        let rov = DirectGrammarOverride {
            words,
            rows: &disabled_rows,
            report_bytes: DirectGrammarReportBytes::Exclude,
        };
        u1.pack_resume_batch_compiled(
            &mut c1,
            &pkg,
            &plan,
            &staging,
            "narrow-resume32",
            &rlanes,
            &eos,
            1,
            1,
            SlotMask::ALL,
            Some(rov),
            None,
        )
        .unwrap();
        let r_raw_bytes = u1.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
        let r_raw_copies = u1.copies.len();
        let t0 = Instant::now();
        for it in 0..iters {
            let _ = black_box(
                u1.pack_resume_batch_compiled(
                    &mut c1,
                    &pkg,
                    &plan,
                    &staging,
                    "narrow-resume32",
                    &rlanes,
                    &eos,
                    (it + 2) as i64,
                    1,
                    SlotMask::ALL,
                    Some(rov),
                    None,
                )
                .unwrap(),
            );
        }
        let r_raw_ns = t0.elapsed().as_nanos();

        let mut r_opt_bytes = 0usize;
        let mut r_opt_copies = 0usize;
        let t1 = Instant::now();
        for it in 0..iters {
            let _ = black_box(
                u2.pack_resume_batch_compiled(
                    &mut c2,
                    &pkg,
                    &plan,
                    &staging,
                    "narrow-resume32",
                    &rlanes,
                    &eos,
                    (it + 2) as i64,
                    1,
                    SlotMask::ALL,
                    Some(rov),
                    Some(&res),
                )
                .unwrap(),
            );
            if it == 0 {
                r_opt_bytes = u2.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
                r_opt_copies = u2.copies.len();
            }
            simulate_direct_enqueue(&mut u2, &mut res);
            u2.synced();
            res.commit_synced();
        }
        let r_opt_ns = t1.elapsed().as_nanos();
        report(
            "narrow_resume32_steady_wave",
            iters,
            r_raw_bytes,
            r_opt_bytes,
            r_raw_copies,
            r_opt_copies,
            r_raw_ns,
            r_opt_ns,
        );
    }

    // 4. Zero-live DP-EP `prefill4096` steady-state wave.
    {
        let (pkg, plan, _staging) = build_dsv41_prefill_fixture(words);
        let contract = pkg
            .model
            .graphs
            .iter()
            .find(|g| g.name == "prefill4096")
            .unwrap();
        let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
        let iters = 20_000usize;
        let mut u1 = WaveUpload::default();
        u1.pack_zero_live_compiled(&compiled, contract, plan.concurrency, 1, None)
            .unwrap();
        let raw_bytes = u1.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
        let raw_copies = u1.copies.len();
        let t0 = Instant::now();
        for it in 0..iters {
            let _ = black_box(
                u1.pack_zero_live_compiled(
                    &compiled,
                    contract,
                    plan.concurrency,
                    (it + 2) as i64,
                    None,
                )
                .unwrap(),
            );
        }
        let raw_ns = t0.elapsed().as_nanos();

        let mut u2 = WaveUpload::default();
        let mut res = WaveResident::new(true);
        u2.pack_zero_live_compiled(&compiled, contract, plan.concurrency, 1, Some(&res))
            .unwrap();
        simulate_direct_enqueue(&mut u2, &mut res);
        u2.synced();
        res.commit_synced();
        let mut opt_bytes = 0usize;
        let mut opt_copies = 0usize;
        let t1 = Instant::now();
        for it in 0..iters {
            let _ = black_box(
                u2.pack_zero_live_compiled(
                    &compiled,
                    contract,
                    plan.concurrency,
                    (it + 2) as i64,
                    Some(&res),
                )
                .unwrap(),
            );
            if it == 0 {
                opt_bytes = u2.copies.iter().map(|&(_, _, l)| l).sum::<usize>();
                opt_copies = u2.copies.len();
            }
            simulate_direct_enqueue(&mut u2, &mut res);
            u2.synced();
            res.commit_synced();
        }
        let opt_ns = t1.elapsed().as_nanos();
        report(
            "dp_ep_zero_live_prefill4096_c64",
            iters,
            raw_bytes,
            opt_bytes,
            raw_copies,
            opt_copies,
            raw_ns,
            opt_ns,
        );
    }
}

/// Helper fixture with configurable concurrency (`C32`/`C64`/`C256`), `row8`
/// `request_state_rows`, external + contract-bound `sampling_grammar_mask`,
/// and all read-only vision/lookahead prefill inputs (`vision_token_indices`,
/// `vision_feature_slot`, `vision_left`, `vision_right`,
/// `lookahead_token_ids`, `lookahead_query_lengths`).
fn build_wide_prefill_table_skip_fixture(
    concurrency: u64,
    packed_cap: u64,
    grammar_words: usize,
    state_cols: u64,
) -> (PackageContracts, ember_core::LoadPlan, StagingIndex) {
    let page_cols = 2048u64;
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
    add("live_rows", "int32", vec![1]);
    add("row_slot_ids", "int32", vec![concurrency]);
    add("row_generations", "int64", vec![concurrency]);
    add("row_consumed", "int64", vec![concurrency]);
    add("row_sample_enabled", "int32", vec![concurrency]);
    add("request_state_rows", "int64", vec![concurrency, state_cols]);
    add("page_tables", "int32", vec![concurrency, page_cols]);
    add(
        "sampling_grammar_mask",
        "int32",
        vec![concurrency, grammar_words as u64],
    );
    add("token_ids", "int64", vec![packed_cap]);
    add("positions", "int64", vec![packed_cap, 3]);
    add("vision_token_indices", "int32", vec![packed_cap]);
    add("vision_feature_slot", "int32", vec![concurrency]);
    add("vision_left", "int32", vec![packed_cap]);
    add("vision_right", "int32", vec![packed_cap]);
    add("lookahead_token_ids", "int64", vec![packed_cap]);
    add("lookahead_query_lengths", "int32", vec![concurrency]);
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
    let packed_contract = ember_core::GraphContract {
        name: "packed_prefill_wide".to_string(),
        kind: ember_core::contract::TERMINAL_PREFILL,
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
            mk_in("page_tables", 14, indexing::REQUEST_ROW, 0),
            mk_in("token_ids", 7, indexing::PACKED_TOKEN, 0),
            mk_in("positions", 10, indexing::PACKED_TOKEN, 0),
            mk_in("vision_token_indices", 11, indexing::PACKED_TOKEN, -1),
            mk_in("vision_feature_slot", 38, indexing::SUBMISSION_ROW, -1),
            mk_in("vision_left", 12, indexing::PACKED_TOKEN, 0),
            mk_in("vision_right", 13, indexing::PACKED_TOKEN, 0),
            mk_in("lookahead_token_ids", 41, indexing::PACKED_TOKEN, 0),
            mk_in("lookahead_query_lengths", 42, indexing::SUBMISSION_ROW, 0),
        ],
    };
    let resume_contract = ember_core::GraphContract {
        name: "resume_wide".to_string(),
        kind: kind::RESUME,
        pending_token: None,
        state_rows_per_request: state_cols,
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
    let single_contract = ember_core::GraphContract {
        name: "single_prefill_wide".to_string(),
        kind: ember_core::contract::TERMINAL_PREFILL,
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
            mk_in("page_tables", 14, indexing::REQUEST_ROW, 0),
            mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
            mk_in("token_ids", 7, indexing::PACKED_TOKEN, 0),
            mk_in("positions", 10, indexing::PACKED_TOKEN, 0),
            mk_in("vision_token_indices", 11, indexing::PACKED_TOKEN, -1),
            mk_in("vision_feature_slot", 38, indexing::SUBMISSION_ROW, -1),
            mk_in("lookahead_token_ids", 41, indexing::PACKED_TOKEN, 0),
            mk_in("lookahead_query_lengths", 42, indexing::SUBMISSION_ROW, 0),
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
    if let Some(sched) = dir.scheduler.as_mut() {
        sched.buffers = sched_buffers;
    }
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: vec![ember_core::plan::Allocation {
            name: "state".to_string(),
            va: 0x10_0000_0000,
            size: off + 4096,
            declared: off + 4096,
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
        graphs: 3,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let staging = StagingIndex::new(&plan, &dir);
    let model = ember_core::ModelContract {
        version: 6,
        vocabulary: 129_280,
        vision: Default::default(),
        audio: Default::default(),
        cache: ember_core::contract::CacheContract {
            page_tokens: 128,
            ..Default::default()
        },
        graphs: vec![packed_contract, resume_contract, single_contract],
        frontend: Default::default(),
    };
    let pkg = PackageContracts {
        path: std::path::PathBuf::new(),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 131_072,
        serving_page_tokens: 128,
        serving_concurrency: concurrency,
        serving_model_id: "dsv41-wide".to_string(),
        serving_snapshots: 0,
        prefill_chunk_size: packed_cap,
    };
    (pkg, plan, staging)
}

/// Counting `DirectSpecSink` wrapper verifying O(1) table-skip eliminates
/// per-row `emit()` calls on resident `sampling_grammar_mask` (contract-bound
/// and external) and `request_state_rows` while preserving exact `alloc_size`
/// bounds refusals and bit-exact VRAM parity across partial flips and depth-2
/// `in_flight` overlays.
#[test]
fn direct_prefill_table_skip_parity_grammar_live_state_and_bounds() {
    use ember_core::stage_contract::{DirectSpecSink, Lane, StageCtx};

    struct CountingSink<'a> {
        resident: &'a WaveResident,
        include_in_flight: bool,
        live_guard: Option<std::cell::Ref<'a, Option<super::resident_cache::LiveStateTableCache>>>,
        live_dirty: Option<SlotMask>,
        emitted_grammar: usize,
        emitted_live_state: usize,
        skipped: usize,
        emitted_spans: Vec<(u64, Vec<u8>)>,
    }

    impl<'a> CountingSink<'a> {
        fn new(resident: &'a WaveResident, include_in_flight: bool) -> Self {
            Self {
                resident,
                include_in_flight,
                live_guard: None,
                live_dirty: None,
                emitted_grammar: 0,
                emitted_live_state: 0,
                skipped: 0,
                emitted_spans: Vec::new(),
            }
        }
    }

    impl DirectSpecSink<anyhow::Error> for CountingSink<'_> {
        fn uniform_table_mask(
            &mut self,
            buffer: &str,
            base_va: u64,
            row_bytes: usize,
            slots: u64,
            byte: u8,
        ) -> SlotMask {
            if !super::is_resident_eligible(buffer) {
                return SlotMask::EMPTY;
            }
            self.resident.uniform_table_mask(
                base_va,
                row_bytes,
                slots,
                byte,
                self.include_in_flight,
            )
        }

        fn prepare_live_state_table(
            &mut self,
            buffer: &str,
            base_va: u64,
            row_bytes: usize,
            slots: u64,
        ) -> bool {
            if buffer != "request_state_rows" {
                return false;
            }
            self.live_guard = None;
            if let Some((g, dirty)) = self.resident.prepare_live_state_table(
                base_va,
                row_bytes,
                slots,
                self.include_in_flight,
            ) {
                self.live_guard = Some(g);
                self.live_dirty = dirty;
                true
            } else {
                false
            }
        }

        fn live_state_row_resident(
            &mut self,
            slot: usize,
            state_slot: i64,
            live_cols: usize,
        ) -> bool {
            if self.live_dirty.as_ref().is_some_and(|d| d.contains(slot)) {
                return false;
            }
            self.live_guard
                .as_ref()
                .and_then(|g| g.as_ref())
                .is_some_and(|c| c.matches_slot(slot, state_slot, live_cols))
        }

        fn note_skipped(&mut self, count: usize) {
            self.skipped += count;
        }

        fn emit(&mut self, w: StagedWrite<'_>) -> anyhow::Result<()> {
            let len = w.payload.byte_len();
            if len == 0 {
                return Ok(());
            }
            if w.alloc_size != 0 && w.offset.saturating_add(len as u64) > w.alloc_size {
                anyhow::bail!("bounds refusal at {} + {len} > {}", w.offset, w.alloc_size);
            }
            if w.buffer == "sampling_grammar_mask" {
                self.emitted_grammar += 1;
            } else if w.buffer == "request_state_rows" {
                self.emitted_live_state += 1;
            }
            let mut bytes = Vec::with_capacity(len);
            match w.payload {
                StagedPayload::Uniform { byte, len } => bytes.resize(len, byte),
                StagedPayload::Bytes(b) => bytes.extend_from_slice(b),
                StagedPayload::LeI32s(v) => {
                    for &x in v {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StagedPayload::LeU32s(v) => {
                    for &x in v {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StagedPayload::LeU32sAsI64(v) => {
                    for &x in v {
                        bytes.extend_from_slice(&(x as i64).to_le_bytes());
                    }
                }
            }
            self.emitted_spans.push((w.addr, bytes));
            Ok(())
        }
    }

    let words = 64usize;
    let (pkg, plan, staging) = build_wide_prefill_table_skip_fixture(32, 4096, words, 8);
    let sampling = Sampling::default();
    let eos = [1u32, 2u32];
    let tokens: Vec<Vec<u32>> = (0..32)
        .map(|i| (0..16).map(|k| 100 + (i * 16 + k) as u32).collect())
        .collect();
    let pages: Vec<Vec<i32>> = (0..32i32)
        .map(|i| (0..4i32).map(|k| i * 4 + k).collect())
        .collect();
    let disabled_rows: Vec<(usize, DirectGrammarRow<'_>)> =
        (0..32).map(|i| (i, DirectGrammarRow::Disabled)).collect();
    let ov_all_disabled = DirectGrammarOverride {
        words,
        rows: &disabled_rows,
        report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
    };

    // Prime `WaveResident` through the real `WaveUpload` path for all 32 slots
    // (row8 `request_state_rows`, external `sampling_grammar_mask`).
    let mut cache = CompiledContractCache::default();
    let mut upload = WaveUpload::default();
    let mut resident = WaveResident::new(true);
    let prefill_lanes: Vec<PrefillBatchLaneRef<'_>> = (0..32)
        .map(|i| PrefillBatchLaneRef {
            slot: i as i64,
            state_slot: (i * 8 + 1) as i64,
            generation: 10 + i as i64,
            consumed: 256,
            tokens: &tokens[i],
            pages: &pages[i],
            sample: true,
            sampling: &sampling,
            budget: 128,
            eos_count: eos.len(),
        })
        .collect();
    let mut oracle_vram = BTreeMap::new();
    let mut tracked_vram = BTreeMap::new();
    let mut raw_upload = WaveUpload::default();
    let mut raw_cache = CompiledContractCache::default();
    raw_upload
        .pack_packed_prefill_compiled_with_grammar(
            &mut raw_cache,
            &pkg,
            &plan,
            &staging,
            "packed_prefill_wide",
            &prefill_lanes,
            &eos,
            1,
            8,
            Some(ov_all_disabled),
            None,
        )
        .unwrap()
        .expect("raw prime");
    apply_upload_to_vram(&mut oracle_vram, &raw_upload);

    upload
        .pack_packed_prefill_compiled_with_grammar(
            &mut cache,
            &pkg,
            &plan,
            &staging,
            "packed_prefill_wide",
            &prefill_lanes,
            &eos,
            1,
            8,
            Some(ov_all_disabled),
            Some(&resident),
        )
        .unwrap()
        .expect("resident prime");
    apply_upload_to_vram(&mut tracked_vram, &upload);
    assert_eq!(tracked_vram, oracle_vram);
    simulate_direct_enqueue(&mut upload, &mut resident);
    upload.synced();
    resident.commit_synced();

    // 1. Steady-state external `sampling_grammar_mask` + row8 `request_state_rows`:
    //    ZERO `emit()` calls for both tables!
    let packed_contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "packed_prefill_wide")
        .unwrap();
    let packed_compiled =
        CompiledGraphStage::compile(packed_contract, &plan, Some(&pkg.model.cache));
    let core_lanes: Vec<Lane<'_>> = (0..32)
        .map(|i| Lane {
            slot: i as i64,
            generation: 10 + i as i64,
            consumed: 256,
            pending: -1,
            tokens: &tokens[i],
            pages: &pages[i],
            state_slot: (i * 8 + 1) as i64,
            seed: 0,
            top_k: -1,
            sample: true,
            eos_count: eos.len(),
        })
        .collect();
    let ctx = StageCtx {
        lanes: &core_lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: 0,
        generation: 1,
        seq: 2,
        tokens: &[],
        prompt: &[],
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages: &[],
        state_slot: 1,
        execution_rows: 8,
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency,
        cache: Some(&pkg.model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: 0,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: &sampling,
        max_new_tokens: 128,
        eos_ids: &eos,
        eos_count: eos.len(),
        sample: true,
        grammar: None,
    };
    let mut scratch = Vec::new();
    let mut spy = CountingSink::new(&resident, false);
    let outcome = packed_compiled
        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            packed_contract,
            &ctx,
            false,
            SlotMask::EMPTY,
            Some(ov_all_disabled),
            &mut scratch,
            &mut spy,
        )
        .unwrap();
    assert!(matches!(
        outcome,
        ember_core::stage_contract::DirectStageOutcome::Staged(_)
    ));
    assert_eq!(
        spy.emitted_grammar, 0,
        "all-Disabled external grammar table must skip in O(1) with 0 emit() calls"
    );
    assert_eq!(
        spy.emitted_live_state, 0,
        "resident row8 request_state_rows must skip all 32 rows with 0 emit() calls"
    );
    assert_eq!(spy.skipped, 64, "32 grammar + 32 live_state rows skipped");
    drop(spy);

    // 2. Partial flip: slot 7 flips to an active grammar mask, slot 5 changes
    //    `state_slot`, AND slot 9 is dirty in `in_flight` -> only those rows emit.
    let active_mask = vec![0x00FF_00AAu32; words];
    let mut mixed_rows = disabled_rows.clone();
    mixed_rows[7] = (7, DirectGrammarRow::Mask(&active_mask));
    let ov_mixed = DirectGrammarOverride {
        words,
        rows: &mixed_rows,
        report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
    };
    let mut core_lanes_flip = core_lanes.clone();
    core_lanes_flip[5].state_slot = 999;
    let rsr_buf = plan
        .buffers
        .iter()
        .find(|b| b.name == "request_state_rows")
        .unwrap();
    let rsr_va = plan.allocations[0].va + rsr_buf.offset.unwrap();
    let slot9_va = rsr_va + 9 * 64;
    let mut dirty_ops = vec![PendingResidentOp::Set(
        slot9_va,
        ResidentValue::LiveStateRow {
            state_slot: 777,
            live_cols: 8,
            len: 64,
        },
    )];
    resident.record_prefill_in_flight(&mut dirty_ops, &[(slot9_va, 0, 64)]);

    let ctx_flip = StageCtx {
        lanes: &core_lanes_flip,
        ..ctx
    };
    let mut spy_flip = CountingSink::new(&resident, true);
    packed_compiled
        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            packed_contract,
            &ctx_flip,
            false,
            SlotMask::EMPTY,
            Some(ov_mixed),
            &mut scratch,
            &mut spy_flip,
        )
        .unwrap();
    assert_eq!(
        spy_flip.emitted_grammar, 1,
        "only the 1 active-Mask row emits; 31 Disabled rows skip via uniform_table_mask"
    );
    assert_eq!(
        spy_flip.emitted_live_state, 2,
        "only changed slot 5 and in_flight-dirty slot 9 emit; 30 resident rows skip"
    );
    assert_eq!(spy_flip.skipped, 61);
    drop(spy_flip);

    // 3. Depth-2 `next_in_flight` fail-closed guard on table-skip queries:
    let mut next_ops = vec![PendingResidentOp::Set(rsr_va, ResidentValue::AllZeros(64))];
    resident.record_prefill_in_flight(&mut next_ops, &[(rsr_va, 0, 64)]);
    let gram_buf = plan
        .buffers
        .iter()
        .find(|b| b.name == "sampling_grammar_mask")
        .unwrap();
    let gram_va = plan.allocations[0].va + gram_buf.offset.unwrap();
    assert!(
        !resident
            .uniform_table_mask(gram_va, words * 4, 32, 0xFF, true)
            .any(),
        "next_in_flight present must fail closed for include_in_flight=true uniform_table_mask"
    );
    assert!(
        resident
            .prepare_live_state_table(rsr_va, 64, 32, true)
            .is_none(),
        "next_in_flight present must fail closed for include_in_flight=true prepare_live_state_table"
    );
    resident.commit_synced();

    // 4. Contract-bound `sampling_grammar_mask` on `resume_wide` (with and without
    //    `skip_grammar_slots`) + `single_prefill_wide` table-skip parity.
    let resume_contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "resume_wide")
        .unwrap();
    let resume_compiled =
        CompiledGraphStage::compile(resume_contract, &plan, Some(&pkg.model.cache));
    let mut partial_skip = SlotMask::EMPTY;
    partial_skip.set(0);
    partial_skip.set(3);
    let mut spy_resume = CountingSink::new(&resident, false);
    let mut spy_resume_bytes = 0usize;
    let res_out = resume_compiled
        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            resume_contract,
            &ctx,
            false,
            partial_skip,
            None,
            &mut scratch,
            &mut spy_resume,
        )
        .unwrap();
    if let ember_core::stage_contract::DirectStageOutcome::Staged(s) = res_out {
        spy_resume_bytes = s.total_bytes;
    }
    let mut closure_bytes = 0usize;
    let mut closure_gram_emits = 0usize;
    let res_closure = resume_compiled
        .stage_direct_packed_prefill_va_ordered_with_grammar(
            resume_contract,
            &ctx,
            false,
            partial_skip,
            None,
            &mut scratch,
            |w| -> anyhow::Result<()> {
                if w.buffer == "sampling_grammar_mask" {
                    closure_gram_emits += 1;
                }
                Ok(())
            },
        )
        .unwrap();
    if let ember_core::stage_contract::DirectStageOutcome::Staged(s) = res_closure {
        closure_bytes = s.total_bytes;
    }
    assert_eq!(closure_gram_emits, 30, "closure emits 32 - 2 skipped slots");
    assert_eq!(
        spy_resume.emitted_grammar, 0,
        "table-skip elides all 30 non-skipped contract-bound grammar rows"
    );
    assert_eq!(
        spy_resume_bytes, closure_bytes,
        "reported byte count must match closure oracle identically under partial skip_grammar_slots"
    );
    drop(spy_resume);

    // Single-lane contract-bound grammar + row8 live_state skip.
    let single_contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "single_prefill_wide")
        .unwrap();
    let single_compiled =
        CompiledGraphStage::compile(single_contract, &plan, Some(&pkg.model.cache));
    let single_ov_rows = [(3usize, DirectGrammarRow::Disabled)];
    let single_ov = DirectGrammarOverride {
        words,
        rows: &single_ov_rows,
        report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
    };
    let single_ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: 3,
        generation: 13,
        seq: 3,
        tokens: &tokens[3],
        prompt: &tokens[3],
        positions_start: 256,
        consumed: 256,
        snapshot_consumed: 0,
        pending: -1,
        pages: &pages[3],
        state_slot: 25,
        execution_rows: 8,
        snapshot_slot: 0,
        prefix_slot: 0,
        concurrency: plan.concurrency,
        cache: Some(&pkg.model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: 0,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: &sampling,
        max_new_tokens: 128,
        eos_ids: &eos,
        eos_count: eos.len(),
        sample: true,
        grammar: None,
    };
    let mut spy_single = CountingSink::new(&resident, false);
    single_compiled
        .stage_direct_single_prefill_va_ordered_with_grammar_and_sink(
            single_contract,
            &single_ctx,
            false,
            Some(single_ov),
            &mut scratch,
            &mut spy_single,
        )
        .unwrap();
    assert_eq!(spy_single.emitted_grammar, 0);
    assert_eq!(spy_single.emitted_live_state, 0);
    assert_eq!(spy_single.skipped, 2);
    drop(spy_single);

    // 5. `alloc_size` bounds-refusal preservation: moving `sampling_grammar_mask`
    //    into an allocation whose `size` is smaller than 32 rows (at the exact same
    //    device VA already cached in `WaveResident`!) MUST STILL fail closed with
    //    a bounds refusal on BOTH non-override `GrammarMask` and `DirectGrammarOverride`!
    let mut tiny_plan = plan.clone();
    let gram_row_bytes = (words as u64) * 4;
    tiny_plan.allocations.push(ember_core::plan::Allocation {
        name: "tiny_gram".to_string(),
        va: gram_va,
        size: gram_row_bytes,
        declared: gram_row_bytes,
        storage: "tiny_gram".to_string(),
        extents: 1,
        stored: 0,
        arena: 0,
        memory: ember_core::manifest::Memory::Device,
    });
    if let Some(b) = tiny_plan
        .buffers
        .iter_mut()
        .find(|b| b.name == "sampling_grammar_mask")
    {
        b.device = Some("tiny_gram".to_string());
        b.offset = Some(0);
    }
    let tiny_resume =
        CompiledGraphStage::compile(resume_contract, &tiny_plan, Some(&pkg.model.cache));
    // 5a. Non-override `GrammarMask` table-skip path.
    let mut spy_bounds_non_ov = CountingSink::new(&resident, false);
    let err_non_ov = tiny_resume
        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            resume_contract,
            &ctx,
            false,
            SlotMask::EMPTY,
            None,
            &mut scratch,
            &mut spy_bounds_non_ov,
        )
        .expect_err("non-override GrammarMask table-skip must never mask alloc_size refusal");
    assert!(
        err_non_ov.to_string().contains("bounds refusal"),
        "unexpected error: {err_non_ov:#}"
    );
    drop(spy_bounds_non_ov);
    // 5b. Contract-bound `DirectGrammarOverride` refuses direct staging fail-closed
    //     (`Fallback` -> generic path checks bounds) instead of skipping OOB rows.
    let mut spy_bounds_ov = CountingSink::new(&resident, false);
    let out_ov = tiny_resume
        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            resume_contract,
            &ctx,
            false,
            SlotMask::EMPTY,
            Some(ov_all_disabled),
            &mut scratch,
            &mut spy_bounds_ov,
        )
        .unwrap();
    assert!(
        matches!(out_ov, ember_core::stage_contract::DirectStageOutcome::Fallback),
        "DirectGrammarOverride must fail closed to Fallback on undersized alloc_size, got {out_ov:?}"
    );
    drop(spy_bounds_ov);
    // 5c. `LiveStateRows` (`request_state_rows`) table-skip path.
    let mut tiny_rsr_plan = plan.clone();
    tiny_rsr_plan
        .allocations
        .push(ember_core::plan::Allocation {
            name: "tiny_rsr".to_string(),
            va: rsr_va,
            size: 64,
            declared: 64,
            storage: "tiny_rsr".to_string(),
            extents: 1,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        });
    if let Some(b) = tiny_rsr_plan
        .buffers
        .iter_mut()
        .find(|b| b.name == "request_state_rows")
    {
        b.device = Some("tiny_rsr".to_string());
        b.offset = Some(0);
    }
    let tiny_rsr_resume =
        CompiledGraphStage::compile(resume_contract, &tiny_rsr_plan, Some(&pkg.model.cache));
    let mut spy_bounds_rsr = CountingSink::new(&resident, false);
    let err_rsr = tiny_rsr_resume
        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            resume_contract,
            &ctx,
            false,
            SlotMask::EMPTY,
            None,
            &mut scratch,
            &mut spy_bounds_rsr,
        )
        .expect_err("LiveStateRows table-skip must never mask alloc_size refusal");
    assert!(
        err_rsr.to_string().contains("bounds refusal"),
        "unexpected error: {err_rsr:#}"
    );
    drop(spy_bounds_rsr);
}

/// Verifies (A) zero-copy `StagedPayload::LeI32s` shorter-prefix skip across
/// both `ResidentValue::Bytes` and depth-2 `EffectiveRef::Appended` without
/// truncating the resident span, and (B) `WaveResident` elision of read-only
/// vision & lookahead prefill buffers (`vision_token_indices`,
/// `vision_feature_slot`, `vision_left`, `vision_right`, `lookahead_token_ids`,
/// `lookahead_query_lengths`) across shrink, grow, multimodal span invalidation,
/// and zero-live DP-EP rungs.
#[test]
fn le_i32s_shorter_prefix_and_vision_lookahead_elision_parity() {
    let words = 32usize;
    let (pkg, plan, staging) = build_wide_prefill_table_skip_fixture(8, 2048, words, 8);
    let sampling = Sampling::default();
    let eos = [1u32];

    // Part A: `StagedPayload::LeI32s` shorter-prefix skip (`Bytes` & `Appended`).
    {
        let mut resident = WaveResident::new(true);
        let mut raw_vram = BTreeMap::new();
        let mut res_vram = BTreeMap::new();
        let pt_va = 0x5001_0000u64;
        let mut upload = WaveUpload::default();
        let mut run_le_i32 = |res: &WaveResident,
                              vals: &[i32]|
         -> (Vec<(u64, Vec<u8>)>, Vec<PendingResidentOp>, usize) {
            upload
                .run_direct_prefill_stage(Some(res), |_scratch, sink| {
                    sink.emit(StagedWrite {
                        buffer: "page_tables",
                        alloc: "state",
                        alloc_va: pt_va,
                        alloc_size: 8192,
                        offset: 0,
                        addr: pt_va,
                        payload: StagedPayload::LeI32s(vals),
                    })?;
                    Ok(ember_core::stage_contract::DirectStageOutcome::Staged(
                        ember_core::stage_contract::DirectStageSummary {
                            total_bytes: vals.len() * 4,
                            completion_frame: 0,
                        },
                    ))
                })
                .unwrap()
                .expect("staged");
            let arena = upload.arena.as_ref().expect("arena");
            let out: Vec<(u64, Vec<u8>)> = upload
                .copies
                .iter()
                .map(|&(va, off, len)| (va, arena.get(off, len).to_vec()))
                .collect();
            let pending = std::mem::take(&mut upload.pending_resident);
            let skipped = upload.skipped;
            (out, pending, skipped)
        };
        let apply_raw = |vram: &mut BTreeMap<u64, u8>, vals: &[i32]| {
            for (i, &v) in vals.iter().enumerate() {
                for (j, &b) in v.to_le_bytes().iter().enumerate() {
                    vram.insert(pt_va + (i * 4 + j) as u64, b);
                }
            }
        };
        let apply_spans = |vram: &mut BTreeMap<u64, u8>, spans: &[(u64, Vec<u8>)]| {
            for (va, data) in spans {
                for (j, &b) in data.iter().enumerate() {
                    vram.insert(*va + j as u64, b);
                }
            }
        };

        // 1. Prime 16 pages (`ResidentValue::Bytes(64 B)`).
        let pages16: Vec<i32> = (100..116).collect();
        let (spans, mut ops, skipped) = run_le_i32(&resident, &pages16);
        assert_eq!(skipped, 0);
        apply_raw(&mut raw_vram, &pages16);
        apply_spans(&mut res_vram, &spans);
        assert_eq!(res_vram, raw_vram);
        resident.record_prefill_in_flight(&mut ops, &[(pt_va, 0, 64)]);
        resident.commit_synced();

        // 2. Shorter matching prefix (6 pages = 24 B) -> 0 H2D bytes, span intact!
        let (spans, ops, skipped) = run_le_i32(&resident, &pages16[..6]);
        assert!(spans.is_empty(), "matching shorter prefix must emit 0 B");
        assert!(ops.is_empty(), "resident 64 B span must stay intact");
        assert_eq!(skipped, 1);

        // 3. Re-emit full 16 pages -> STILL 0 H2D bytes (proving no truncation!).
        let (spans, ops, skipped) = run_le_i32(&resident, &pages16);
        assert!(spans.is_empty() && ops.is_empty() && skipped == 1);

        // 4. Append 4 pages in-flight (`EffectiveRef::Appended { base: 64, tail: 16 }`).
        let pages20: Vec<i32> = (100..120).collect();
        let (spans, mut ops, skipped) = run_le_i32(&resident, &pages20);
        assert_eq!(skipped, 0);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].0, pt_va + 64);
        assert_eq!(spans[0].1.len(), 16);
        apply_raw(&mut raw_vram, &pages20);
        apply_spans(&mut res_vram, &spans);
        assert_eq!(res_vram, raw_vram);
        resident.record_prefill_in_flight(&mut ops, &[(pt_va + 64, 0, 16)]);

        // 4a. Shorter matching prefix inside `base` (8 pages = 32 B) while in-flight.
        let (spans, ops, skipped) = run_le_i32(&resident, &pages20[..8]);
        assert!(spans.is_empty() && ops.is_empty() && skipped == 1);

        // 4b. Shorter matching prefix spanning `base + partial tail` (18 pages = 72 B).
        let (spans, ops, skipped) = run_le_i32(&resident, &pages20[..18]);
        assert!(spans.is_empty() && ops.is_empty() && skipped == 1);

        // 4c. Differing shorter prefix (10 pages, page 4 changed) -> minimal diff!
        let mut mutated10 = pages20[..10].to_vec();
        mutated10[4] = 0x1234_5678;
        let (spans, mut ops, skipped) = run_le_i32(&resident, &mutated10);
        assert_eq!(skipped, 0);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].0, pt_va + 16);
        assert_eq!(spans[0].1, 0x1234_5678i32.to_le_bytes());
        apply_raw(&mut raw_vram, &mutated10);
        apply_spans(&mut res_vram, &spans);
        assert_eq!(res_vram, raw_vram);
        resident.record_prefill_in_flight(&mut ops, &[(pt_va + 16, 0, 4)]);
        resident.commit_synced();
    }

    // Part B: Read-only vision & lookahead buffers elide across shrink, grow,
    // multimodal invalidation, and zero-live rungs with bit-exact VRAM parity.
    {
        let mut raw_cache = CompiledContractCache::default();
        let mut res_cache = CompiledContractCache::default();
        let mut raw_u = WaveUpload::default();
        let mut res_u = WaveUpload::default();
        let mut resident = WaveResident::new(true);
        let mut raw_vram = BTreeMap::new();
        let mut res_vram = BTreeMap::new();

        let pages = vec![10i32, 11, 12, 13, 14, 15, 16, 17];
        let tok_1024: Vec<u32> = (0..1024).map(|i| 500 + i).collect();
        let tok_512: Vec<u32> = (0..512).map(|i| 2000 + i).collect();
        let tok_2048: Vec<u32> = (0..2048).map(|i| 4000 + i).collect();
        let gram_rows = [(0usize, DirectGrammarRow::Disabled)];
        let ov = DirectGrammarOverride {
            words,
            rows: &gram_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };

        let mut step_packed = |seq: i64,
                               toks: &[u32],
                               raw_vram: &mut BTreeMap<u64, u8>,
                               res_vram: &mut BTreeMap<u64, u8>,
                               resident: &mut WaveResident|
         -> (usize, usize) {
            let lane = [PrefillBatchLaneRef {
                slot: 0,
                state_slot: 1,
                generation: 42,
                consumed: 0,
                tokens: toks,
                pages: &pages,
                sample: true,
                sampling: &sampling,
                budget: 64,
                eos_count: eos.len(),
            }];
            raw_u
                .pack_packed_prefill_compiled_with_grammar(
                    &mut raw_cache,
                    &pkg,
                    &plan,
                    &staging,
                    "packed_prefill_wide",
                    &lane,
                    &eos,
                    seq,
                    8,
                    Some(ov),
                    None,
                )
                .unwrap()
                .expect("raw");
            let rb = apply_upload_to_vram(raw_vram, &raw_u);
            res_u
                .pack_packed_prefill_compiled_with_grammar(
                    &mut res_cache,
                    &pkg,
                    &plan,
                    &staging,
                    "packed_prefill_wide",
                    &lane,
                    &eos,
                    seq,
                    8,
                    Some(ov),
                    Some(resident),
                )
                .unwrap()
                .expect("res");
            let ob = apply_upload_to_vram(res_vram, &res_u);
            assert_eq!(res_vram, raw_vram, "VRAM mismatch on seq={seq}");
            simulate_direct_enqueue(&mut res_u, resident);
            res_u.synced();
            resident.commit_synced();
            (rb, ob)
        };

        // Rung 1 (1,024 tokens): cold upload includes all 6 vision/lookahead buffers.
        let (r1, o1) = step_packed(1, &tok_1024, &mut raw_vram, &mut res_vram, &mut resident);
        assert_eq!(r1, o1);

        // Rung 2 (512 tokens — shorter!): all 6 vision/lookahead buffers elided!
        // Only token_ids (4,096 B) + positions (12,288 B) + scalars (~24 B) upload.
        let (r2, o2) = step_packed(2, &tok_512, &mut raw_vram, &mut res_vram, &mut resident);
        let expected_vla_saved = 512 * (4 + 4 + 4 + 8) + 8 * 4 + 32; // vti + vl + vr + la_tok + vfs + la_ql
        assert!(
            r2 - o2 >= expected_vla_saved,
            "shorter rung must elide all 6 vision/lookahead buffers (raw={r2}, opt={o2})"
        );

        // Rung 3 (2,048 tokens — longer!): emits only incremental suffix [1024..2048).
        let (r3, o3) = step_packed(3, &tok_2048, &mut raw_vram, &mut res_vram, &mut resident);
        let expected_prefix_saved = 1024 * (4 + 4 + 4 + 8) + 8 * 4 + 32;
        assert!(
            r3 - o3 >= expected_prefix_saved,
            "growing rung must elide already-resident [0..1024) vision/lookahead prefix (raw={r3}, opt={o3})"
        );

        // Rung 4: simulate multimodal fallback overwriting `vision_token_indices`
        // and `vision_feature_slot` via `invalidate_spans`; next text rung must
        // re-upload both while keeping `lookahead_token_ids` resident!
        let vti_buf = plan
            .buffers
            .iter()
            .find(|b| b.name == "vision_token_indices")
            .unwrap();
        let vfs_buf = plan
            .buffers
            .iter()
            .find(|b| b.name == "vision_feature_slot")
            .unwrap();
        let vti_va = plan.allocations[0].va + vti_buf.offset.unwrap();
        let vfs_va = plan.allocations[0].va + vfs_buf.offset.unwrap();
        for i in 0..(512 * 4) {
            raw_vram.insert(vti_va + i as u64, 0x01);
            res_vram.insert(vti_va + i as u64, 0x01);
        }
        for i in 0..(8 * 4) {
            raw_vram.insert(vfs_va + i as u64, 0x02);
            res_vram.insert(vfs_va + i as u64, 0x02);
        }
        resident.invalidate_spans(&[(vti_va, 0, 512 * 4), (vfs_va, 0, 8 * 4)]);
        let (r4, o4) = step_packed(4, &tok_512, &mut raw_vram, &mut res_vram, &mut resident);
        assert!(
            o4 >= o2 + 512 * 4 + 8 * 4,
            "invalidated vision_token_indices + vision_feature_slot must be re-uploaded"
        );
        assert!(
            r4 - o4 >= 512 * (4 + 4 + 8) + 32,
            "untouched vision_left/vision_right/lookahead_* must remain elided"
        );

        // Rung 5: zero-live on `packed_prefill_wide` elides `lookahead_query_lengths`
        // (32 B) + `vision_feature_slot` (32 B) + resident row/scalar controls.
        let packed_contract = pkg
            .model
            .graphs
            .iter()
            .find(|g| g.name == "packed_prefill_wide")
            .unwrap();
        let compiled = CompiledGraphStage::compile(packed_contract, &plan, Some(&pkg.model.cache));
        raw_u
            .pack_zero_live_compiled(&compiled, packed_contract, plan.concurrency, 5, None)
            .unwrap()
            .expect("raw zero_live");
        let zr_raw = apply_upload_to_vram(&mut raw_vram, &raw_u);
        res_u
            .pack_zero_live_compiled(
                &compiled,
                packed_contract,
                plan.concurrency,
                5,
                Some(&resident),
            )
            .unwrap()
            .expect("res zero_live");
        let zr_opt = apply_upload_to_vram(&mut res_vram, &res_u);
        assert_eq!(res_vram, raw_vram, "zero-live VRAM must match raw oracle");
        assert!(
            zr_raw.saturating_sub(zr_opt) >= 64,
            "zero-live must elide lookahead_query_lengths (32 B) + vision_feature_slot (32 B) (raw={zr_raw}, opt={zr_opt})"
        );
    }
}

#[test]
#[ignore]
fn bench_direct_prefill_table_skip_ab() {
    use ember_core::stage_contract::{Lane, StageCtx};

    if RoundUploadArena::new(64).is_err() {
        eprintln!("skipped: RoundUploadArena unavailable");
        return;
    }
    let words = 4040usize;
    let sampling = Sampling::default();
    let eos = [1u32, 2u32];

    for concurrency in [32usize, 64, 256] {
        let packed_cap = 8192u64;
        let (pkg, plan, staging) =
            build_wide_prefill_table_skip_fixture(concurrency as u64, packed_cap, words, 8);
        let tok_per_lane = (4096 / concurrency).max(16);
        let tokens: Vec<Vec<u32>> = (0..concurrency)
            .map(|i| {
                (0..tok_per_lane)
                    .map(|k| 1000 + (i * tok_per_lane + k) as u32)
                    .collect()
            })
            .collect();
        let pages: Vec<Vec<i32>> = (0..concurrency as i32)
            .map(|i| (0..16i32).map(|k| i * 16 + k).collect())
            .collect();
        let disabled_rows: Vec<(usize, DirectGrammarRow<'_>)> = (0..concurrency)
            .map(|i| (i, DirectGrammarRow::Disabled))
            .collect();
        let ov = DirectGrammarOverride {
            words,
            rows: &disabled_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        };
        let core_lanes: Vec<Lane<'_>> = (0..concurrency)
            .map(|i| Lane {
                slot: i as i64,
                generation: 100 + i as i64,
                consumed: 4096,
                pending: -1,
                tokens: &tokens[i],
                pages: &pages[i],
                state_slot: (i * 8 + 1) as i64,
                seed: 0,
                top_k: -1,
                sample: true,
                eos_count: eos.len(),
            })
            .collect();
        let pref_lanes: Vec<PrefillBatchLaneRef<'_>> = (0..concurrency)
            .map(|i| PrefillBatchLaneRef {
                slot: i as i64,
                state_slot: (i * 8 + 1) as i64,
                generation: 100 + i as i64,
                consumed: 4096,
                tokens: &tokens[i],
                pages: &pages[i],
                sample: true,
                sampling: &sampling,
                budget: 256,
                eos_count: eos.len(),
            })
            .collect();

        for graph_name in ["packed_prefill_wide", "resume_wide"] {
            let contract = pkg
                .model
                .graphs
                .iter()
                .find(|g| g.name == graph_name)
                .unwrap();
            let compiled = CompiledGraphStage::compile(contract, &plan, Some(&pkg.model.cache));
            let ctx = StageCtx {
                lanes: &core_lanes,
                compact_request_rows: false,
                padded_submission_rows: true,
                slot: 0,
                generation: 1,
                seq: 1,
                tokens: &[],
                prompt: &[],
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: -1,
                pages: &[],
                state_slot: 1,
                execution_rows: 8,
                snapshot_slot: 2,
                prefix_slot: 1,
                concurrency: plan.concurrency,
                cache: Some(&pkg.model.cache),
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token: 0,
                audio: None,
                audio_feature_slot: -1,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling: &sampling,
                max_new_tokens: 256,
                eos_ids: &eos,
                eos_count: eos.len(),
                sample: true,
                grammar: None,
            };

            // Prime resident shadow.
            let mut cache = CompiledContractCache::default();
            let mut u = WaveUpload::default();
            let mut res = WaveResident::new(true);
            u.pack_packed_prefill_compiled_with_grammar(
                &mut cache,
                &pkg,
                &plan,
                &staging,
                "packed_prefill_wide",
                &pref_lanes,
                &eos,
                1,
                8,
                Some(ov),
                Some(&res),
            )
            .unwrap();
            simulate_direct_enqueue(&mut u, &mut res);
            u.synced();
            res.commit_synced();

            let iters = if concurrency == 256 {
                300usize
            } else {
                800usize
            };

            // A. Raw (no WaveResident).
            let mut u_raw = WaveUpload::default();
            let mut raw_bytes = 0usize;
            let t0 = Instant::now();
            for it in 0..iters {
                let c_it = StageCtx {
                    seq: (it + 2) as i64,
                    ..ctx
                };
                let _ = black_box(
                    u_raw
                        .run_direct_prefill_stage(None, |stage_scratch, sink| {
                            compiled.stage_direct_packed_prefill_va_ordered_with_grammar(
                                contract,
                                &c_it,
                                false,
                                SlotMask::EMPTY,
                                Some(ov),
                                stage_scratch,
                                |w| sink.emit(w),
                            )
                        })
                        .unwrap(),
                );
                if it == 0 {
                    raw_bytes = u_raw.copies.iter().map(|&(_, _, l)| l).sum();
                }
            }
            let raw_ns = t0.elapsed().as_nanos();

            // B. Per-lane resident WITHOUT table-skip (closure sink).
            let mut u_no_ts = WaveUpload::default();
            let mut no_ts_bytes = 0usize;
            let t1 = Instant::now();
            for it in 0..iters {
                let c_it = StageCtx {
                    seq: (it + 2) as i64,
                    ..ctx
                };
                let _ = black_box(
                    u_no_ts
                        .run_direct_prefill_stage(Some(&res), |stage_scratch, sink| {
                            compiled.stage_direct_packed_prefill_va_ordered_with_grammar(
                                contract,
                                &c_it,
                                false,
                                SlotMask::EMPTY,
                                Some(ov),
                                stage_scratch,
                                |w| sink.emit(w),
                            )
                        })
                        .unwrap(),
                );
                if it == 0 {
                    no_ts_bytes = u_no_ts.copies.iter().map(|&(_, _, l)| l).sum();
                }
            }
            let no_ts_ns = t1.elapsed().as_nanos();

            // C. Table-skip DirectSpecSink + vision/lookahead elision.
            let mut u_ts = WaveUpload::default();
            let mut ts_bytes = 0usize;
            let t2 = Instant::now();
            for it in 0..iters {
                let c_it = StageCtx {
                    seq: (it + 2) as i64,
                    ..ctx
                };
                let _ = black_box(
                    u_ts.run_direct_prefill_stage(Some(&res), |stage_scratch, sink| {
                        compiled.stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
                            contract,
                            &c_it,
                            false,
                            SlotMask::EMPTY,
                            Some(ov),
                            stage_scratch,
                            sink,
                        )
                    })
                    .unwrap(),
                );
                if it == 0 {
                    ts_bytes = u_ts.copies.iter().map(|&(_, _, l)| l).sum();
                }
            }
            let ts_ns = t2.elapsed().as_nanos();

            let raw_us = raw_ns as f64 / iters as f64 / 1000.0;
            let no_ts_us = no_ts_ns as f64 / iters as f64 / 1000.0;
            let ts_us = ts_ns as f64 / iters as f64 / 1000.0;
            eprintln!(
                "[table-skip] C{concurrency:<3} {graph_name:20} | H2D: {raw_bytes:8} B -> {ts_bytes:6} B (no_ts={no_ts_bytes:6} B) | \
                 CPU raw={raw_us:7.2} us | per-lane-res={no_ts_us:6.2} us | table-skip={ts_us:6.2} us ({:.2}x vs per-lane, {:.2}x vs raw)",
                no_ts_us / ts_us.max(1e-9),
                raw_us / ts_us.max(1e-9),
            );
        }
    }
}

#[test]
fn narrow_decode_span_invalidation_only_drops_copied_spans() {
    // NarrowDecode no longer calls `WaveResident::invalidate()`; it relies on
    // `enqueue_prefill_writes` invalidating only the exact VA spans it copied.
    // Pin that boundary here: an idle slot's resident span must survive a
    // disjoint decode-round copy while the copied span is evicted and the
    // invalidation epoch advances.
    let mut resident = WaveResident::new(true);
    resident
        .committed
        .insert(0x1000, ResidentValue::Bytes(vec![0x11; 32]));
    resident
        .committed
        .insert(0x2000, ResidentValue::Bytes(vec![0x22; 32]));
    let before = resident.epoch();

    resident.invalidate_spans(&[(0x2000, 0, 32)]);

    assert!(
        resident.committed.contains_key(&0x1000),
        "untouched idle-slot resident span must remain cached across decode"
    );
    assert!(
        !resident.committed.contains_key(&0x2000),
        "copied decode-round span must be invalidated before the next diff"
    );
    assert!(
        resident.epoch() > before,
        "span invalidation must bump epoch"
    );
}
