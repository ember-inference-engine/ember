use super::*;
use crate::plan::{Allocation, BufferBinding, LoadPlan};
use crate::stage::Sampling;
use crate::stage_contract::{
    CompiledGraphStage, ContractInput, GraphContract, Lane, SlotMask, StageCtx,
};
use std::collections::BTreeMap;

#[test]
fn direct_single_prefill_uses_snapshot_consumed_distinct_from_consumed() {
    let mk_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64, off: u64| BufferBinding {
        name: name.to_string(),
        device: Some("device-0".to_string()),
        offset: Some(off),
        capacity: cap,
        dtype: dtype.to_string(),
        shape,
        arena_selector: None,
    };
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-0".into(),
            va: 0x10_0000,
            size: 4096,
            declared: 4096,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: crate::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 1,
        kernels: 1,
        graphs: 1,
        concurrency: 4,
        state_pool_bytes: 0,
        scheduler_buffers: 3,
        buffers: vec![
            mk_buf("consumed_tokens", "int64", vec![4], 32, 0),
            mk_buf("snapshot_consumed_tokens", "int64", vec![4], 32, 64),
            mk_buf("prompt_tokens", "int32", vec![16], 64, 128),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let contract = GraphContract {
        name: "narrow-prefill16".to_string(),
        kind: 4,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            ContractInput {
                name: "consumed_tokens".to_string(),
                tensor: None,
                source: ValueSource::ConsumedTokens as u64,
                indexing: indexing::SUBMISSION_ROW,
                padding: 0,
                value_offset: 0,
            },
            ContractInput {
                name: "snapshot_consumed_tokens".to_string(),
                tensor: None,
                source: ValueSource::SnapshotConsumedTokens as u64,
                indexing: indexing::SUBMISSION_ROW,
                padding: 0,
                value_offset: 0,
            },
            ContractInput {
                name: "prompt_tokens".to_string(),
                tensor: None,
                source: ValueSource::PromptToken as u64,
                indexing: indexing::PACKED_TOKEN,
                padding: 0,
                value_offset: 0,
            },
        ],
    };
    let compiled = CompiledGraphStage::compile(&contract, &plan, None);
    let tokens = [11u32, 22, 33, 44];
    let pages = [0i32];
    let sampling = Sampling::default();
    let ctx = StageCtx {
        slot: 2,
        generation: 7,
        seq: 19,
        tokens: &tokens,
        prompt: &tokens,
        positions_start: 4096,
        consumed: 4096,
        snapshot_consumed: 8192,
        pending: -1,
        pages: &pages,
        state_slot: 16,
        execution_rows: 1,
        snapshot_slot: 16,
        prefix_slot: -1,
        concurrency: 4,
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: None,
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
        max_new_tokens: 16,
        eos_ids: &[],
        eos_count: 0,
        sample: false,
        grammar: None,
    };
    let planned =
        compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
    let mut ref_img = BTreeMap::new();
    for w in &planned.writes {
        let base = plan
            .allocations
            .iter()
            .find(|a| w.alloc.as_deref() == Some(a.name.as_str()))
            .unwrap()
            .va;
        if let Some(ref data) = w.data {
            for (i, &b) in data.iter().enumerate() {
                ref_img.insert(base + w.offset + i as u64, b);
            }
        }
    }
    let mut dir_img = BTreeMap::new();
    let mut scratch = Vec::new();
    let outcome = compiled
        .stage_direct_single_prefill_va_ordered(
            &contract,
            &ctx,
            false,
            &mut scratch,
            |w| -> Result<(), ()> {
                let mut tmp = Vec::new();
                match w.payload {
                    StagedPayload::Bytes(b) => tmp.extend_from_slice(b),
                    StagedPayload::Uniform { byte, len } => tmp.resize(len, byte),
                    StagedPayload::LeI32s(xs) => {
                        for &x in xs {
                            tmp.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    StagedPayload::LeU32s(xs) => {
                        for &x in xs {
                            tmp.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    StagedPayload::LeU32sAsI64(xs) => {
                        for &x in xs {
                            tmp.extend_from_slice(&i64::from(x).to_le_bytes());
                        }
                    }
                }
                for (i, &b) in tmp.iter().enumerate() {
                    dir_img.insert(w.addr + i as u64, b);
                }
                Ok(())
            },
        )
        .expect("single direct ok");
    assert!(matches!(outcome, DirectStageOutcome::Staged(_)));
    assert_eq!(dir_img, ref_img);
    let snap_word = i64::from_le_bytes(
        (0..8u64)
            .map(|i| dir_img[&(0x10_0000 + 64 + i)])
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
    );
    assert_eq!(snap_word, 8192);

    // Batched mode continues to write `lane.consumed` for `SnapshotConsumedTokens`.
    let lane = [Lane {
        slot: 2,
        generation: 7,
        consumed: 4096,
        pending: -1,
        tokens: &tokens,
        pages: &pages,
        state_slot: 16,
        seed: 0,
        top_k: 0,
        sample: false,
        eos_count: 0,
    }];
    let mut batch_ctx = ctx;
    batch_ctx.lanes = &lane;
    let mut batch_img = BTreeMap::new();
    let batch_out = compiled
        .stage_direct_packed_prefill_va_ordered(
            &contract,
            &batch_ctx,
            false,
            &mut scratch,
            |w| -> Result<(), ()> {
                if let StagedPayload::Bytes(b) = w.payload {
                    for (i, &byte) in b.iter().enumerate() {
                        batch_img.insert(w.addr + i as u64, byte);
                    }
                }
                Ok(())
            },
        )
        .expect("batched direct ok");
    assert!(matches!(batch_out, DirectStageOutcome::Staged(_)));
    let batch_snap_word = i64::from_le_bytes(
        (0..8u64)
            .map(|i| batch_img[&(0x10_0000 + 64 + i)])
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
    );
    assert_eq!(batch_snap_word, 4096);
}

#[test]
fn resume_and_external_grammar_override_match_reference_in_ascending_va_order() {
    use crate::contract::{CacheContract, ContractInput, GraphContract};
    use crate::plan::{Allocation, BufferBinding, LoadPlan};
    use crate::stage::Sampling;
    use crate::stage_contract::CompiledGraphStage;
    use std::collections::BTreeMap;

    let concurrency = 8u64;
    let words = 4usize;
    let row_bytes = (words * 4) as u64;
    let mut off = 0u64;
    let mut buffers = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: Vec<u64>| -> u64 {
        let w: u64 = match dtype {
            "int64" => 8,
            "int32" | "float32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>() * w;
        let cur = off;
        off += (cap + 63) & !63;
        buffers.push(BufferBinding {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
            capacity: cap,
            device: Some("state".to_string()),
            offset: Some(cur),
            arena_selector: None,
        });
        cur
    };

    let _prefill_row_off = add("prefill_row", "int32", vec![1]);
    add("live_rows", "int32", vec![1]);
    add("row_slot_ids", "int32", vec![concurrency]);
    add("row_generations", "int64", vec![concurrency]);
    add("request_state_rows", "int64", vec![concurrency, 1]);
    let grammar_off = add(
        "sampling_grammar_mask",
        "int32",
        vec![concurrency, words as u64],
    );
    add("token_ids", "int32", vec![32]);
    add("submission_sequence", "int64", vec![1]);
    add("frame_index", "int32", vec![1]);
    add("request_pending_token", "int64", vec![concurrency]);
    add("completion_records", "int64", vec![2, concurrency, 24]);

    let base_va = 0x20_0000u64;
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "state".to_string(),
            va: base_va,
            size: off,
            declared: off,
            storage: "state".to_string(),
            extents: 1,
            stored: 0,
            arena: 0,
            memory: crate::manifest::Memory::Device,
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
    let cache = CacheContract {
        page_tokens: 16,
        ..Default::default()
    };
    let mk_in = |name: &str, source: u64, idx: u64, padding: i64| ContractInput {
        name: name.to_string(),
        tensor: None,
        source,
        indexing: idx,
        padding,
        value_offset: 0,
    };

    let materialize = |w: &StagedWrite<'_>, img: &mut BTreeMap<u64, u8>| {
        let mut tmp = Vec::new();
        match w.payload {
            StagedPayload::Bytes(b) => tmp.extend_from_slice(b),
            StagedPayload::Uniform { byte, len } => tmp.resize(len, byte),
            StagedPayload::LeI32s(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&x.to_le_bytes());
                }
            }
            StagedPayload::LeU32s(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&x.to_le_bytes());
                }
            }
            StagedPayload::LeU32sAsI64(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&i64::from(x).to_le_bytes());
                }
            }
        }
        for (i, &b) in tmp.iter().enumerate() {
            img.insert(w.addr + i as u64, b);
        }
    };

    // 1. RESUME (kind = 6) with contract-bound `sampling_grammar_mask`, unsorted lanes,
    //    `SlotMask::ALL` + mixed `Mask`/`Disabled` override, and pending-token sentinels.
    let resume_contract = GraphContract {
        name: "narrow-resume4".to_string(),
        kind: crate::contract::RESUME_OPERATION,
        pending_token: None,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0),
            mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0),
            mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
        ],
    };
    let compiled_resume = CompiledGraphStage::compile(&resume_contract, &plan, Some(&cache));
    let empty_u32: [u32; 0] = [];
    let pages0 = [0i32, 1];
    let pages1 = [2i32, 3, 4];
    let lanes = [
        Lane {
            slot: 5,
            generation: 22,
            consumed: 48,
            pending: -1,
            tokens: &empty_u32,
            pages: &pages1,
            state_slot: 6,
            seed: 7,
            top_k: 0,
            sample: true,
            eos_count: 1,
        },
        Lane {
            slot: 1,
            generation: 11,
            consumed: 32,
            pending: -1,
            tokens: &empty_u32,
            pages: &pages0,
            state_slot: 2,
            seed: 3,
            top_k: 0,
            sample: true,
            eos_count: 1,
        },
    ];
    let sampling = Sampling::default();
    let ctx = StageCtx {
        lanes: &lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: 5,
        generation: 22,
        seq: 9,
        tokens: &empty_u32,
        prompt: &empty_u32,
        positions_start: 48,
        consumed: 48,
        snapshot_consumed: 48,
        pending: -1,
        pages: &pages1,
        state_slot: 6,
        execution_rows: 1,
        snapshot_slot: 6,
        prefix_slot: -1,
        concurrency,
        cache: Some(&cache),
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
        max_new_tokens: 32,
        eos_ids: &[2],
        eos_count: 1,
        sample: true,
        grammar: None,
    };
    let mask_slot5 = [0x1234_5678u32, 0x9abc_def0, 0x00ff_00ff, 0x55aa_55aa];
    let gram_rows = [
        (5usize, DirectGrammarRow::Mask(&mask_slot5)),
        (1usize, DirectGrammarRow::Disabled),
    ];
    let ref_planned = compiled_resume.plan_graph_skip_resident_masks(
        &resume_contract,
        &plan,
        &ctx,
        0,
        SlotMask::ALL,
    );
    let mut ref_img = BTreeMap::new();
    for w in &ref_planned.writes {
        if let Some(data) = w.data.as_ref() {
            for (i, &b) in data.iter().enumerate() {
                ref_img.insert(w.addr + i as u64, b);
            }
        }
    }
    // Add pending-token sentinels and explicit grammar rows to reference image.
    let pending_off = plan
        .buffers
        .iter()
        .find(|b| b.name == "request_pending_token")
        .unwrap()
        .offset
        .unwrap();
    for lane in &lanes {
        for i in 0..8u64 {
            ref_img.insert(base_va + pending_off + (lane.slot as u64) * 8 + i, 0xFF);
        }
    }
    for (i, &w) in mask_slot5.iter().enumerate() {
        for (j, &b) in w.to_le_bytes().iter().enumerate() {
            ref_img.insert(
                base_va + grammar_off + 5 * row_bytes + (i * 4 + j) as u64,
                b,
            );
        }
    }
    for i in 0..row_bytes {
        ref_img.insert(base_va + grammar_off + row_bytes + i, 0xFF);
    }

    let mut dir_img = BTreeMap::new();
    let mut prev_end = 0u64;
    let mut scratch = Vec::new();
    let outcome = compiled_resume
        .stage_direct_packed_prefill_va_ordered_with_grammar(
            &resume_contract,
            &ctx,
            true,
            SlotMask::ALL,
            Some(DirectGrammarOverride {
                words,
                rows: &gram_rows,
                report_bytes: DirectGrammarReportBytes::Exclude,
            }),
            &mut scratch,
            |w| -> Result<(), ()> {
                assert_ne!(
                    w.buffer, "prefill_row",
                    "RESUME must never emit prefill_row"
                );
                assert!(
                    w.addr >= prev_end,
                    "non-ascending VA: {:#x} < {:#x}",
                    w.addr,
                    prev_end
                );
                prev_end = w.addr + w.payload.byte_len() as u64;
                materialize(&w, &mut dir_img);
                Ok(())
            },
        )
        .expect("resume direct ok");
    let DirectStageOutcome::Staged(summary) = outcome else {
        panic!("expected DirectStageOutcome::Staged for RESUME");
    };
    assert_eq!(summary.total_bytes, ref_planned.total_bytes());
    assert_eq!(dir_img, ref_img);

    // 2. TERMINAL_PREFILL (kind = 14) with EXTERNAL `sampling_grammar_mask` (omitted from
    //    contract.inputs) + `DirectGrammarOverride` (`IncludeIfContractBound`).
    let pref_contract = GraphContract {
        name: "narrow-terminal_packed_prefill2".to_string(),
        kind: crate::contract::TERMINAL_PREFILL,
        pending_token: None,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in("live_rows", 4, indexing::SCALAR, 0),
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            mk_in("token_ids", 7, indexing::PACKED_TOKEN, 0),
        ],
    };
    let compiled_pref = CompiledGraphStage::compile(&pref_contract, &plan, Some(&cache));
    let t0 = [10u32, 11];
    let t1 = [12u32, 13, 14];
    let pref_lanes = [
        Lane {
            tokens: &t0,
            ..lanes[1]
        },
        Lane {
            tokens: &t1,
            ..lanes[0]
        },
    ];
    let pref_ctx = StageCtx {
        lanes: &pref_lanes,
        ..ctx
    };
    let ext_rows = [
        (1usize, DirectGrammarRow::Disabled),
        (5usize, DirectGrammarRow::Disabled),
    ];
    let ref_pref = compiled_pref.plan_graph_skip_resident_masks(
        &pref_contract,
        &plan,
        &pref_ctx,
        0,
        SlotMask::EMPTY,
    );
    let mut ref_pref_img = BTreeMap::new();
    for w in &ref_pref.writes {
        if let Some(data) = w.data.as_ref() {
            for (i, &b) in data.iter().enumerate() {
                ref_pref_img.insert(w.addr + i as u64, b);
            }
        }
    }
    for &(row, _) in &ext_rows {
        for i in 0..row_bytes {
            ref_pref_img.insert(base_va + grammar_off + (row as u64) * row_bytes + i, 0xFF);
        }
    }
    let mut dir_pref_img = BTreeMap::new();
    let mut prev_pref_end = 0u64;
    let pref_out = compiled_pref
        .stage_direct_packed_prefill_va_ordered_with_grammar(
            &pref_contract,
            &pref_ctx,
            false,
            SlotMask::EMPTY,
            Some(DirectGrammarOverride {
                words,
                rows: &ext_rows,
                report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
            }),
            &mut scratch,
            |w| -> Result<(), ()> {
                assert!(
                    w.addr >= prev_pref_end,
                    "external grammar must be VA-ordered: {:#x} < {:#x}",
                    w.addr,
                    prev_pref_end
                );
                prev_pref_end = w.addr + w.payload.byte_len() as u64;
                materialize(&w, &mut dir_pref_img);
                Ok(())
            },
        )
        .expect("prefill ext grammar direct ok");
    let DirectStageOutcome::Staged(pref_summary) = pref_out else {
        panic!("expected Staged for external grammar TERMINAL_PREFILL");
    };
    assert_eq!(pref_summary.total_bytes, ref_pref.total_bytes());
    assert_eq!(dir_pref_img, ref_pref_img);
}

#[test]
fn single_prefill_grammar_override_and_ctx_grammar_match_reference_in_ascending_va_order() {
    let concurrency = 8u64;
    let words = 4usize;
    let row_bytes = (words * 4) as u64;
    let base_va = 0x4000_0000u64;

    let mut off = 0u64;
    let mut buffers = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: Vec<u64>| {
        let w: u64 = match dtype {
            "int64" => 8,
            "int32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>() * w;
        let cur = off;
        off += (cap + 63) & !63;
        buffers.push(BufferBinding {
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
    add("grammar_enabled_sub", "int32", vec![concurrency]);
    add("grammar_enabled_scalar", "int32", vec![1]);
    add("request_state_rows", "int64", vec![concurrency, 1]);
    add(
        "sampling_grammar_mask",
        "int32",
        vec![concurrency, words as u64],
    );
    add("token_ids", "int32", vec![32]);
    add("positions", "int32", vec![32, 3]);
    add("submission_sequence", "int64", vec![1]);
    add("frame_index", "int32", vec![1]);
    add("request_pending_token", "int64", vec![concurrency]);

    let grammar_off = buffers
        .iter()
        .find(|b| b.name == "sampling_grammar_mask")
        .unwrap()
        .offset
        .unwrap();
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "state".to_string(),
            va: base_va,
            size: off,
            declared: off,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: crate::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 1,
        kernels: 1,
        graphs: 1,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let cache = crate::contract::CacheContract::default();
    let mk_in = |name: &str, source: u64, idx: u64, padding: i64| ContractInput {
        name: name.to_string(),
        tensor: None,
        source,
        indexing: idx,
        padding,
        value_offset: 0,
    };
    let materialize = |w: &StagedWrite<'_>, img: &mut BTreeMap<u64, u8>| {
        let mut tmp = Vec::with_capacity(w.payload.byte_len());
        match w.payload {
            StagedPayload::Bytes(b) => tmp.extend_from_slice(b),
            StagedPayload::Uniform { byte, len } => tmp.resize(len, byte),
            StagedPayload::LeI32s(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&x.to_le_bytes());
                }
            }
            StagedPayload::LeU32s(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&x.to_le_bytes());
                }
            }
            StagedPayload::LeU32sAsI64(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&i64::from(x).to_le_bytes());
                }
            }
        }
        for (i, &b) in tmp.iter().enumerate() {
            img.insert(w.addr + i as u64, b);
        }
    };

    let tokens = [11u32, 22, 33, 44];
    let pages = [0i32, 1];
    let sampling = Sampling::default();
    let mask_ok = [0x1122_3344u32, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff01];
    let mask_zero = [0u32; 4];
    let mask_short = [0xFFFF_FFFFu32; 2];
    let base_ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: 3,
        generation: 17,
        seq: 12,
        tokens: &tokens,
        prompt: &tokens,
        positions_start: 64,
        consumed: 64,
        snapshot_consumed: 68,
        pending: -1,
        pages: &pages,
        state_slot: 4,
        execution_rows: 1,
        snapshot_slot: 4,
        prefix_slot: -1,
        concurrency,
        cache: Some(&cache),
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
        max_new_tokens: 32,
        eos_ids: &[2],
        eos_count: 1,
        sample: true,
        grammar: None,
    };

    // 1. Contract-bound `GrammarMask` + `GrammarEnabled` (SUBMISSION_ROW & SCALAR).
    let bound_contract = GraphContract {
        name: "narrow-terminal_prefill4096-bound".to_string(),
        kind: crate::contract::TERMINAL_PREFILL,
        pending_token: None,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in(
                "live_rows",
                ValueSource::LiveRows as u64,
                indexing::SCALAR,
                0,
            ),
            mk_in(
                "row_slot_ids",
                ValueSource::RequestSlot as u64,
                indexing::SUBMISSION_ROW,
                -1,
            ),
            mk_in(
                "row_generations",
                ValueSource::RequestGeneration as u64,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in(
                "row_consumed",
                ValueSource::ConsumedTokens as u64,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in(
                "row_sample_enabled",
                ValueSource::SampleEnabled as u64,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in(
                "grammar_enabled_sub",
                ValueSource::GrammarEnabled as u64,
                indexing::SUBMISSION_ROW,
                -1,
            ),
            mk_in(
                "grammar_enabled_scalar",
                ValueSource::GrammarEnabled as u64,
                indexing::SCALAR,
                0,
            ),
            mk_in(
                "request_state_rows",
                ValueSource::LiveStateRows as u64,
                indexing::REQUEST_ROW,
                0,
            ),
            mk_in(
                "sampling_grammar_mask",
                ValueSource::GrammarMask as u64,
                indexing::REQUEST_ROW,
                0,
            ),
            mk_in(
                "token_ids",
                ValueSource::PromptToken as u64,
                indexing::PACKED_TOKEN,
                0,
            ),
            mk_in(
                "positions",
                ValueSource::PromptPosition as u64,
                indexing::PACKED_TOKEN,
                0,
            ),
        ],
    };
    let compiled_bound = CompiledGraphStage::compile(&bound_contract, &plan, Some(&cache));
    let mut scratch = Vec::new();

    // 1a. Owner unconstrained (`ctx.grammar = None`, `DirectGrammarRow::Disabled`)
    //     and owner constrained (`ctx.grammar = None`, `DirectGrammarRow::Mask`).
    for row_entry in [DirectGrammarRow::Disabled, DirectGrammarRow::Mask(&mask_ok)] {
        let ref_planned = compiled_bound.plan_graph_skip_resident_masks(
            &bound_contract,
            &plan,
            &base_ctx,
            0,
            SlotMask::EMPTY,
        );
        let mut ref_img = BTreeMap::new();
        for w in &ref_planned.writes {
            if let Some(data) = w.data.as_ref() {
                for (i, &b) in data.iter().enumerate() {
                    ref_img.insert(w.addr + i as u64, b);
                }
            }
        }
        match row_entry {
            DirectGrammarRow::Disabled => {
                for i in 0..row_bytes {
                    ref_img.insert(base_va + grammar_off + 3 * row_bytes + i, 0xFF);
                }
            }
            DirectGrammarRow::Mask(m) => {
                for (i, &w) in m.iter().enumerate() {
                    for (j, &b) in w.to_le_bytes().iter().enumerate() {
                        ref_img.insert(
                            base_va + grammar_off + 3 * row_bytes + (i * 4 + j) as u64,
                            b,
                        );
                    }
                }
            }
        }
        let rows = [(3usize, row_entry)];
        let mut dir_img = BTreeMap::new();
        let mut prev_end = 0u64;
        let outcome = compiled_bound
            .stage_direct_single_prefill_va_ordered_with_grammar(
                &bound_contract,
                &base_ctx,
                false,
                Some(DirectGrammarOverride {
                    words,
                    rows: &rows,
                    report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
                }),
                &mut scratch,
                |w| -> Result<(), ()> {
                    assert!(w.addr >= prev_end);
                    prev_end = w.addr + w.payload.byte_len() as u64;
                    materialize(&w, &mut dir_img);
                    Ok(())
                },
            )
            .expect("bound owner ok");
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!("expected Staged for bound owner");
        };
        assert_eq!(summary.total_bytes, ref_planned.total_bytes());
        assert_eq!(dir_img, ref_img);
    }

    // 1b. Mirror active `ctx.grammar = Some((mask_ok, true))`, both with
    //     `grammar_override = None` (non-terminal) and `Some(Mask)` (terminal).
    let mirror_ctx = StageCtx {
        grammar: Some((&mask_ok, true)),
        ..base_ctx
    };
    let ref_mirror = compiled_bound.plan_graph_skip_resident_masks(
        &bound_contract,
        &plan,
        &mirror_ctx,
        0,
        SlotMask::EMPTY,
    );
    assert!(ref_mirror.grammar_mask && ref_mirror.grammar_flag);
    let mut ref_mirror_img = BTreeMap::new();
    for w in &ref_mirror.writes {
        if let Some(data) = w.data.as_ref() {
            for (i, &b) in data.iter().enumerate() {
                ref_mirror_img.insert(w.addr + i as u64, b);
            }
        }
    }
    let mirror_rows = [(3usize, DirectGrammarRow::Mask(&mask_ok))];
    for ov in [
        None,
        Some(DirectGrammarOverride {
            words,
            rows: &mirror_rows,
            report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
        }),
    ] {
        let mut dir_img = BTreeMap::new();
        let mut prev_end = 0u64;
        let outcome = compiled_bound
            .stage_direct_single_prefill_va_ordered_with_grammar(
                &bound_contract,
                &mirror_ctx,
                false,
                ov,
                &mut scratch,
                |w| -> Result<(), ()> {
                    assert!(w.addr >= prev_end);
                    prev_end = w.addr + w.payload.byte_len() as u64;
                    materialize(&w, &mut dir_img);
                    Ok(())
                },
            )
            .expect("bound mirror ok");
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!("expected Staged for bound mirror");
        };
        assert_eq!(summary.total_bytes, ref_mirror.total_bytes());
        assert_eq!(dir_img, ref_mirror_img);
    }

    // 1c. All-zero mask, wrong-width mask, and wrong-slot override fall back cleanly.
    for bad_ctx in [
        StageCtx {
            grammar: Some((&mask_zero, true)),
            ..base_ctx
        },
        StageCtx {
            grammar: Some((&mask_short, true)),
            ..base_ctx
        },
    ] {
        let out = compiled_bound
            .stage_direct_single_prefill_va_ordered_with_grammar(
                &bound_contract,
                &bad_ctx,
                false,
                None,
                &mut scratch,
                |_| -> Result<(), ()> { panic!("must not emit on invalid ctx.grammar") },
            )
            .expect("bad grammar fallback ok");
        assert!(matches!(out, DirectStageOutcome::Fallback));
    }
    let wrong_slot_rows = [(4usize, DirectGrammarRow::Disabled)];
    let wrong_slot_out = compiled_bound
        .stage_direct_single_prefill_va_ordered_with_grammar(
            &bound_contract,
            &base_ctx,
            false,
            Some(DirectGrammarOverride {
                words,
                rows: &wrong_slot_rows,
                report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
            }),
            &mut scratch,
            |_| -> Result<(), ()> { panic!("must not emit on slot mismatch") },
        )
        .expect("wrong slot ok");
    assert!(matches!(wrong_slot_out, DirectStageOutcome::Fallback));

    // 2. External `sampling_grammar_mask` (omitted from contract.inputs,
    //    matching DSV4.1 `narrow-terminal_prefill*`).
    let ext_contract = GraphContract {
        name: "narrow-terminal_prefill4096-ext".to_string(),
        kind: crate::contract::TERMINAL_PREFILL,
        pending_token: None,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            mk_in(
                "live_rows",
                ValueSource::LiveRows as u64,
                indexing::SCALAR,
                0,
            ),
            mk_in(
                "row_slot_ids",
                ValueSource::RequestSlot as u64,
                indexing::SUBMISSION_ROW,
                -1,
            ),
            mk_in(
                "row_generations",
                ValueSource::RequestGeneration as u64,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in(
                "grammar_enabled_scalar",
                ValueSource::GrammarEnabled as u64,
                indexing::SCALAR,
                0,
            ),
            mk_in(
                "token_ids",
                ValueSource::PromptToken as u64,
                indexing::PACKED_TOKEN,
                0,
            ),
            mk_in(
                "positions",
                ValueSource::PromptPosition as u64,
                indexing::PACKED_TOKEN,
                0,
            ),
        ],
    };
    let compiled_ext = CompiledGraphStage::compile(&ext_contract, &plan, Some(&cache));
    for (ctx_case, row_entry) in [
        (base_ctx.clone(), DirectGrammarRow::Disabled),
        (base_ctx.clone(), DirectGrammarRow::Mask(&mask_ok)),
        (mirror_ctx.clone(), DirectGrammarRow::Mask(&mask_ok)),
    ] {
        let ref_ext = compiled_ext.plan_graph_skip_resident_masks(
            &ext_contract,
            &plan,
            &ctx_case,
            0,
            SlotMask::EMPTY,
        );
        assert!(!ref_ext.grammar_mask);
        let mut ref_img = BTreeMap::new();
        for w in &ref_ext.writes {
            if let Some(data) = w.data.as_ref() {
                for (i, &b) in data.iter().enumerate() {
                    ref_img.insert(w.addr + i as u64, b);
                }
            }
        }
        match row_entry {
            DirectGrammarRow::Disabled => {
                for i in 0..row_bytes {
                    ref_img.insert(base_va + grammar_off + 3 * row_bytes + i, 0xFF);
                }
            }
            DirectGrammarRow::Mask(m) => {
                for (i, &w) in m.iter().enumerate() {
                    for (j, &b) in w.to_le_bytes().iter().enumerate() {
                        ref_img.insert(
                            base_va + grammar_off + 3 * row_bytes + (i * 4 + j) as u64,
                            b,
                        );
                    }
                }
            }
        }
        let rows = [(3usize, row_entry)];
        let mut dir_img = BTreeMap::new();
        let mut prev_end = 0u64;
        let outcome = compiled_ext
            .stage_direct_single_prefill_va_ordered_with_grammar(
                &ext_contract,
                &ctx_case,
                false,
                Some(DirectGrammarOverride {
                    words,
                    rows: &rows,
                    report_bytes: DirectGrammarReportBytes::IncludeIfContractBound,
                }),
                &mut scratch,
                |w| -> Result<(), ()> {
                    assert!(w.addr >= prev_end);
                    prev_end = w.addr + w.payload.byte_len() as u64;
                    materialize(&w, &mut dir_img);
                    Ok(())
                },
            )
            .expect("ext direct ok");
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!("expected Staged for external single terminal prefill");
        };
        assert_eq!(summary.total_bytes, ref_ext.total_bytes());
        assert_eq!(dir_img, ref_img);
    }
}

#[test]
fn prompt_position_avx2_matches_scalar_across_widths_axes_and_counts() {
    let mut scratch = Vec::new();
    let bases = [-1024i64, -3, 0, 1, 4096, 1_000_000_000_000];
    let counts = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 131];
    for width in [4u64, 8u64] {
        for axes in [1usize, 2, 3, 4] {
            for &base in &bases {
                for &count in &counts {
                    let toks = vec![1u32; count];
                    let lane = [Lane {
                        slot: 0,
                        generation: 1,
                        consumed: base,
                        pending: -1,
                        tokens: &toks,
                        pages: &[],
                        state_slot: 0,
                        seed: 0,
                        top_k: 0,
                        sample: false,
                        eos_count: 0,
                    }];
                    let nbytes =
                        fill_prompt_positions(&mut scratch, width, axes, &lane, true, 0, count);
                    let mut expected = Vec::with_capacity(nbytes);
                    if width == 8 {
                        for k in 0..count {
                            let le = base.wrapping_add(k as i64).to_le_bytes();
                            for _ in 0..axes {
                                expected.extend_from_slice(&le);
                            }
                        }
                    } else {
                        for k in 0..count {
                            let le = (base as i32).wrapping_add(k as i32).to_le_bytes();
                            for _ in 0..axes {
                                expected.extend_from_slice(&le);
                            }
                        }
                    }
                    assert_eq!(
                        &scratch[..nbytes],
                        expected.as_slice(),
                        "mismatch for width={width} axes={axes} base={base} count={count}"
                    );
                }
            }
        }
    }
}

#[test]
fn any_nonzero_u32_matches_scalar_across_lengths_and_positions() {
    for len in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 64, 4040] {
        let mut buf = vec![0u32; len];
        assert!(!any_nonzero_u32(&buf), "all-zero len={len}");
        if len > 0 {
            for pos in [0, len / 2, len - 1] {
                buf[pos] = 1u32 << (pos % 32);
                assert!(any_nonzero_u32(&buf), "nonzero at {pos} len={len}");
                buf[pos] = 0;
            }
        }
    }
}

#[test]
fn batched_c512_unsorted_slots_and_uniform_feature_slot_match_reference() {
    use crate::contract::{ContractInput, GraphContract};
    use crate::plan::{Allocation, BufferBinding, LoadPlan};
    use crate::stage::Sampling;
    use crate::stage_contract::CompiledGraphStage;

    for num_lanes in [64usize, 512, 513] {
        let concurrency = (num_lanes as u64).max(516);
        let max_tokens = (num_lanes * 8) as u64;
        let mut off = 0u64;
        let mut buffers = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<u64>| {
            let w: u64 = match dtype {
                "int64" => 8,
                "int32" => 4,
                _ => 1,
            };
            let cap = shape.iter().product::<u64>() * w;
            let cur = off;
            off += (cap + 63) & !63;
            buffers.push(BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
        };
        add("row_slot_ids", "int32", vec![concurrency]);
        add("row_generations", "int64", vec![concurrency]);
        add("image_feature_slot", "int64", vec![concurrency]);
        add("request_state_rows", "int64", vec![concurrency, 1]);
        add("page_table", "int32", vec![concurrency, 4]);
        add("token_ids", "int32", vec![max_tokens]);
        add("positions", "int64", vec![max_tokens, 3]);

        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "state".to_string(),
                va: 0x40_0000,
                size: off,
                declared: off,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let mk_in = |name: &str, source: ValueSource, idx: u64, padding: i64| ContractInput {
            name: name.to_string(),
            tensor: None,
            source: source as u64,
            indexing: idx,
            padding,
            value_offset: 0,
        };
        let contract = GraphContract {
            name: "packed_prefill_c512".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                mk_in(
                    "row_slot_ids",
                    ValueSource::RequestSlot,
                    indexing::SUBMISSION_ROW,
                    -1,
                ),
                mk_in(
                    "row_generations",
                    ValueSource::RequestGeneration,
                    indexing::SUBMISSION_ROW,
                    0,
                ),
                mk_in(
                    "image_feature_slot",
                    ValueSource::ImageFeatureSlot,
                    indexing::SUBMISSION_ROW,
                    -1,
                ),
                mk_in(
                    "request_state_rows",
                    ValueSource::LiveStateRows,
                    indexing::REQUEST_ROW,
                    0,
                ),
                mk_in(
                    "page_table",
                    ValueSource::PageTable,
                    indexing::REQUEST_ROW,
                    7,
                ),
                mk_in(
                    "token_ids",
                    ValueSource::PromptToken,
                    indexing::PACKED_TOKEN,
                    0,
                ),
                mk_in(
                    "positions",
                    ValueSource::PromptPosition,
                    indexing::PACKED_TOKEN,
                    0,
                ),
            ],
        };
        let compiled = CompiledGraphStage::compile(&contract, &plan, None);
        let tok_storage: Vec<Vec<u32>> = (0..num_lanes)
            .map(|i| vec![(i as u32) + 10; (i % 7) + 1])
            .collect();
        let page_storage: Vec<Vec<i32>> = (0..num_lanes)
            .map(|i| vec![i as i32, (i + 1) as i32])
            .collect();
        // Intentionally reverse/interleave slots so `!slots_ascending` exercises both
        // the inline C512 packed-u64 Schwartzian sort (64, 512) and heap fallback (513).
        let lanes: Vec<Lane<'_>> = (0..num_lanes)
            .map(|i| {
                let slot = ((num_lanes - 1 - i) ^ 1).min(num_lanes - 1) as i64;
                Lane {
                    slot,
                    generation: (i as i64) * 3 + 1,
                    consumed: (i as i64) * 16,
                    pending: -1,
                    tokens: &tok_storage[i],
                    pages: &page_storage[i],
                    state_slot: (slot * 2) + 5,
                    seed: i as u64,
                    top_k: 0,
                    sample: (i & 1) == 0,
                    eos_count: 0,
                }
            })
            .collect();
        // Ensure unique slots after xor twist for odd num_lanes.
        let mut lanes = lanes;
        for (i, lane) in lanes.iter_mut().enumerate() {
            lane.slot = (num_lanes - 1 - i) as i64;
            lane.state_slot = lane.slot * 2 + 5;
        }
        let sampling = Sampling::default();
        let ctx = StageCtx {
            slot: 0,
            generation: 1,
            seq: 99,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: &[],
            state_slot: 0,
            execution_rows: 1,
            snapshot_slot: 0,
            prefix_slot: -1,
            concurrency,
            lanes: &lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: None,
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
            max_new_tokens: 16,
            eos_ids: &[],
            eos_count: 0,
            sample: false,
            grammar: None,
        };

        let planned =
            compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
        let mut ref_img = vec![0u8; off as usize];
        for w in &planned.writes {
            if let Some(ref data) = w.data {
                let start = (w.addr - 0x40_0000) as usize;
                ref_img[start..start + data.len()].copy_from_slice(data);
            }
        }
        let mut dir_img = vec![0u8; off as usize];
        let mut prev_end = 0u64;
        let mut scratch = Vec::new();
        let mut saw_uniform_feature = false;
        let outcome = compiled
            .stage_direct_packed_prefill_va_ordered(
                &contract,
                &ctx,
                false,
                &mut scratch,
                |w| -> Result<(), ()> {
                    assert!(w.addr >= prev_end, "VA order violated");
                    let start = (w.addr - 0x40_0000) as usize;
                    let len = w.payload.byte_len();
                    prev_end = w.addr + len as u64;
                    if w.buffer == "image_feature_slot"
                        && matches!(w.payload, StagedPayload::Uniform { byte: 0xFF, .. })
                    {
                        saw_uniform_feature = true;
                    }
                    match w.payload {
                        StagedPayload::Bytes(b) => {
                            dir_img[start..start + b.len()].copy_from_slice(b);
                        }
                        StagedPayload::Uniform { byte, len } => {
                            dir_img[start..start + len].fill(byte);
                        }
                        StagedPayload::LeI32s(xs) => {
                            for (k, &x) in xs.iter().enumerate() {
                                dir_img[start + k * 4..start + (k + 1) * 4]
                                    .copy_from_slice(&x.to_le_bytes());
                            }
                        }
                        StagedPayload::LeU32s(xs) => {
                            for (k, &x) in xs.iter().enumerate() {
                                dir_img[start + k * 4..start + (k + 1) * 4]
                                    .copy_from_slice(&x.to_le_bytes());
                            }
                        }
                        StagedPayload::LeU32sAsI64(xs) => {
                            for (k, &x) in xs.iter().enumerate() {
                                dir_img[start + k * 8..start + (k + 1) * 8]
                                    .copy_from_slice(&i64::from(x).to_le_bytes());
                            }
                        }
                    }
                    Ok(())
                },
            )
            .expect("batched direct ok");
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!("expected Staged for num_lanes={num_lanes}");
        };
        assert!(
            saw_uniform_feature,
            "expected Uniform fast path for image_feature_slot"
        );
        assert_eq!(summary.total_bytes, planned.total_bytes());
        assert_eq!(dir_img, ref_img, "byte mismatch for num_lanes={num_lanes}");
    }
}

#[test]
#[ignore = "CPU microbenchmark; run in release mode with --ignored --nocapture"]
fn bench_prefill_direct_avx2_positions_c512_sort_and_mask_scan() {
    use std::hint::black_box;
    use std::time::Instant;

    // 1. PromptPosition ramp: 8,192 tokens x 3 axes x i64 (196 KiB) and 32,768 x 1 axis x i64 (256 KiB)
    for &(tokens_n, axes, width, iters) in &[
        (8192usize, 3usize, 8u64, 4000usize),
        (32768usize, 1usize, 8u64, 4000usize),
        (8192usize, 3usize, 4u64, 4000usize),
    ] {
        let toks = vec![42u32; tokens_n];
        let lane = [Lane {
            slot: 0,
            generation: 1,
            consumed: 1024,
            pending: -1,
            tokens: &toks,
            pages: &[],
            state_slot: 0,
            seed: 0,
            top_k: 0,
            sample: false,
            eos_count: 0,
        }];
        let mut scratch_old = Vec::with_capacity(tokens_n * axes * width as usize);
        let mut scratch_new = Vec::with_capacity(tokens_n * axes * width as usize);

        // Warmup & parity
        let nbytes = fill_prompt_positions(&mut scratch_new, width, axes, &lane, true, 0, tokens_n);
        scratch_old.clear();
        if width == 8 {
            for k in 0..tokens_n {
                let le = (1024i64 + k as i64).to_le_bytes();
                for _ in 0..axes {
                    scratch_old.extend_from_slice(&le);
                }
            }
        } else {
            for k in 0..tokens_n {
                let le = ((1024i64 + k as i64) as i32).to_le_bytes();
                for _ in 0..axes {
                    scratch_old.extend_from_slice(&le);
                }
            }
        }
        assert_eq!(&scratch_old[..nbytes], &scratch_new[..nbytes]);

        let t0 = Instant::now();
        for i in 0..iters {
            let base = 1024i64 + (i as i64);
            scratch_old.clear();
            scratch_old.reserve(nbytes);
            if width == 8 {
                for k in 0..tokens_n {
                    let le = (base + k as i64).to_le_bytes();
                    for _ in 0..axes {
                        scratch_old.extend_from_slice(&le);
                    }
                }
            } else {
                for k in 0..tokens_n {
                    let le = ((base + k as i64) as i32).to_le_bytes();
                    for _ in 0..axes {
                        scratch_old.extend_from_slice(&le);
                    }
                }
            }
            black_box(scratch_old.as_ptr());
        }
        let old_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        for i in 0..iters {
            let mut l = lane;
            l[0].consumed = 1024i64 + (i as i64);
            let n = fill_prompt_positions(
                &mut scratch_new,
                width,
                axes,
                black_box(&l),
                true,
                0,
                tokens_n,
            );
            black_box(n);
            black_box(scratch_new.as_ptr());
        }
        let new_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "PromptPosition T={tokens_n} axes={axes} w={width}: old={old_ns:.0}ns new={new_ns:.0}ns ({:.2}x)",
            old_ns / new_ns
        );
    }

    // 2. C512 unsorted lane order sort: old (heap Vec<usize> + indirect sort) vs new (stack packed u64 Schwartzian)
    {
        let slots: Vec<i64> = (0..512i64).map(|i| (i * 265 + 73) & 511).collect();
        let iters = 20_000usize;

        let t0 = Instant::now();
        for _ in 0..iters {
            let mut heap: Vec<usize> = (0..slots.len()).collect();
            heap.sort_unstable_by_key(|&i| slots[i]);
            let dup = heap.windows(2).any(|w| slots[w[0]] == slots[w[1]]);
            black_box((heap.len(), dup));
        }
        let old_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let mut buf = [MaybeUninit::<u64>::uninit(); INLINE_LANES];
            let n = slots.len();
            for (i, s) in buf[..n].iter_mut().enumerate() {
                s.write(((slots[i] as u64) << 16) | (i as u64));
            }
            // SAFETY: `buf[..n]` was just initialized above.
            let keys = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u64>(), n) };
            keys.sort_unstable();
            let dup = keys.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16));
            black_box((keys.len(), dup));
        }
        let new_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "C512 unsorted slot sort: old={old_ns:.0}ns new={new_ns:.0}ns ({:.2}x)",
            old_ns / new_ns
        );
    }

    // 3. Full-vocab 4040-u32 (16.2 KiB) grammar mask all-zero / tail-nonzero scan
    {
        let mut mask = vec![0u32; 4040];
        mask[4039] = 1;
        let iters = 100_000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(black_box(mask.as_slice()).iter().any(|&w| w != 0));
        }
        let old_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(any_nonzero_u32(black_box(mask.as_slice())));
        }
        let new_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "GrammarMask 4040x u32 scan: old={old_ns:.0}ns new={new_ns:.0}ns ({:.2}x)",
            old_ns / new_ns
        );
    }

    // 4. End-to-end C512 batched packed prefill staging (4096 tokens, 3-axis i64 positions, 12 inputs)
    {
        use crate::contract::{ContractInput, GraphContract};
        use crate::plan::{Allocation, BufferBinding, LoadPlan};
        use crate::stage::Sampling;
        use crate::stage_contract::CompiledGraphStage;

        let num_lanes = 512usize;
        let concurrency = 512u64;
        let max_tokens = 8192u64;
        let mut off = 0u64;
        let mut buffers = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<u64>| {
            let w: u64 = if dtype == "int64" { 8 } else { 4 };
            let cap = shape.iter().product::<u64>() * w;
            let cur = off;
            off += (cap + 63) & !63;
            buffers.push(BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
        };
        add("row_slot_ids", "int32", vec![concurrency]);
        add("row_generations", "int64", vec![concurrency]);
        add("consumed_tokens", "int64", vec![concurrency]);
        add("query_lengths", "int32", vec![concurrency]);
        add("image_feature_slot", "int64", vec![concurrency]);
        add("request_state_rows", "int64", vec![concurrency, 1]);
        add("page_table", "int32", vec![concurrency, 8]);
        add("token_ids", "int32", vec![max_tokens]);
        add("positions", "int64", vec![max_tokens, 3]);
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "state".to_string(),
                va: 0x40_0000,
                size: off,
                declared: off,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let mk_in = |name: &str, source: ValueSource, idx: u64, padding: i64| ContractInput {
            name: name.to_string(),
            tensor: None,
            source: source as u64,
            indexing: idx,
            padding,
            value_offset: 0,
        };
        let contract = GraphContract {
            name: "packed_prefill_c512_bench".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                mk_in(
                    "row_slot_ids",
                    ValueSource::RequestSlot,
                    indexing::SUBMISSION_ROW,
                    -1,
                ),
                mk_in(
                    "row_generations",
                    ValueSource::RequestGeneration,
                    indexing::SUBMISSION_ROW,
                    0,
                ),
                mk_in(
                    "consumed_tokens",
                    ValueSource::ConsumedTokens,
                    indexing::SUBMISSION_ROW,
                    0,
                ),
                mk_in(
                    "query_lengths",
                    ValueSource::QueryLength,
                    indexing::SUBMISSION_ROW,
                    0,
                ),
                mk_in(
                    "image_feature_slot",
                    ValueSource::ImageFeatureSlot,
                    indexing::SUBMISSION_ROW,
                    -1,
                ),
                mk_in(
                    "request_state_rows",
                    ValueSource::LiveStateRows,
                    indexing::REQUEST_ROW,
                    0,
                ),
                mk_in(
                    "page_table",
                    ValueSource::PageTable,
                    indexing::REQUEST_ROW,
                    0,
                ),
                mk_in(
                    "token_ids",
                    ValueSource::PromptToken,
                    indexing::PACKED_TOKEN,
                    0,
                ),
                mk_in(
                    "positions",
                    ValueSource::PromptPosition,
                    indexing::PACKED_TOKEN,
                    0,
                ),
            ],
        };
        let compiled = CompiledGraphStage::compile(&contract, &plan, None);
        let toks = vec![7u32; 16];
        let pages = vec![1i32, 2, 3, 4];
        let lanes: Vec<Lane<'_>> = (0..num_lanes)
            .map(|i| {
                let slot = ((i as i64) * 265 + 73) & 511;
                Lane {
                    slot,
                    generation: 1,
                    consumed: 1024,
                    pending: -1,
                    tokens: &toks,
                    pages: &pages,
                    state_slot: slot,
                    seed: i as u64,
                    top_k: 0,
                    sample: true,
                    eos_count: 0,
                }
            })
            .collect();
        let sampling = Sampling::default();
        let ctx = StageCtx {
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
            state_slot: 0,
            execution_rows: 1,
            snapshot_slot: 0,
            prefix_slot: -1,
            concurrency,
            lanes: &lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: None,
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
            max_new_tokens: 16,
            eos_ids: &[],
            eos_count: 0,
            sample: false,
            grammar: None,
        };
        let mut scratch = Vec::with_capacity(262_144);
        let iters = 2000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut bytes = 0usize;
            let out = compiled
                .stage_direct_packed_prefill_va_ordered(
                    &contract,
                    &ctx,
                    false,
                    &mut scratch,
                    |w| -> Result<(), ()> {
                        bytes += w.payload.byte_len();
                        Ok(())
                    },
                )
                .unwrap();
            black_box((out, bytes));
        }
        let e2e_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "End-to-end C512 (8192 tok, 3-axis i64, unsorted slots) stage_batched: {e2e_ns:.0}ns"
        );
    }
}

#[test]
fn direct_prefill_prompt_lookahead_matches_reference_single_batched_and_clamped() {
    let mk_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64, off: u64| BufferBinding {
        name: name.to_string(),
        device: Some("device-0".to_string()),
        offset: Some(off),
        capacity: cap,
        dtype: dtype.to_string(),
        shape,
        arena_selector: None,
    };
    let mk_in = |name: &str, source: ValueSource, indexing: u64, padding: i64| ContractInput {
        name: name.to_string(),
        tensor: None,
        source: source as u64,
        indexing,
        padding,
        value_offset: 0,
    };
    // `token_ids` holds 16 int64 tokens (128 B), while `lookahead_token_ids`
    // intentionally holds only 8 int64 tokens (64 B) to exercise clamping
    // (`cp4_prefill16384`-style) without truncating `max_packed_tokens`.
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-0".into(),
            va: 0x20_0000,
            size: 8192,
            declared: 8192,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: crate::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 1,
        kernels: 1,
        graphs: 1,
        concurrency: 4,
        state_pool_bytes: 0,
        scheduler_buffers: 8,
        buffers: vec![
            mk_buf("row_slot_ids", "int32", vec![4], 16, 0),
            mk_buf("query_lengths", "int32", vec![4], 16, 64),
            mk_buf("live_rows", "int32", vec![1], 4, 128),
            mk_buf("page_tables", "int32", vec![4, 8], 128, 192),
            mk_buf("token_ids", "int64", vec![16], 128, 384),
            mk_buf("lookahead_token_ids", "int64", vec![8], 64, 576),
            mk_buf("lookahead_query_lengths", "int32", vec![4], 16, 704),
            mk_buf("lookahead_scalar", "int32", vec![2], 8, 768),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let contract = GraphContract {
        name: "coexec_prefill16".to_string(),
        kind: 4,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            mk_in(
                "row_slot_ids",
                ValueSource::RequestSlot,
                indexing::SUBMISSION_ROW,
                -1,
            ),
            mk_in(
                "query_lengths",
                ValueSource::QueryLength,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in("live_rows", ValueSource::LiveRows, indexing::SCALAR, 0),
            mk_in(
                "page_tables",
                ValueSource::PageTable,
                indexing::REQUEST_ROW,
                -1,
            ),
            mk_in(
                "token_ids",
                ValueSource::PromptToken,
                indexing::PACKED_TOKEN,
                0,
            ),
            mk_in(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                indexing::PACKED_TOKEN,
                0,
            ),
            mk_in(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                indexing::SUBMISSION_ROW,
                0,
            ),
            mk_in(
                "lookahead_scalar",
                ValueSource::PromptLookaheadLength,
                indexing::SCALAR,
                0,
            ),
        ],
    };
    let compiled = CompiledGraphStage::compile(&contract, &plan, None);
    let materialize_ref = |planned: &crate::stage_contract::Planned| -> BTreeMap<u64, u8> {
        let mut img = BTreeMap::new();
        for w in &planned.writes {
            let base = plan
                .allocations
                .iter()
                .find(|a| w.alloc.as_deref() == Some(a.name.as_str()))
                .unwrap()
                .va;
            if let Some(ref data) = w.data {
                for (i, &b) in data.iter().enumerate() {
                    img.insert(base + w.offset + i as u64, b);
                }
            }
        }
        img
    };
    let collect_write = |img: &mut BTreeMap<u64, u8>, last_end: &mut u64, w: StagedWrite<'_>| {
        let len = w.payload.byte_len();
        assert!(
            w.addr >= *last_end,
            "VA not strictly non-overlapping: {:#x} < {:#x}",
            w.addr,
            *last_end
        );
        *last_end = w.addr + len as u64;
        let mut tmp = Vec::with_capacity(len);
        match w.payload {
            StagedPayload::Bytes(b) => tmp.extend_from_slice(b),
            StagedPayload::Uniform { byte, len } => tmp.resize(len, byte),
            StagedPayload::LeI32s(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&x.to_le_bytes());
                }
            }
            StagedPayload::LeU32s(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&x.to_le_bytes());
                }
            }
            StagedPayload::LeU32sAsI64(xs) => {
                for &x in xs {
                    tmp.extend_from_slice(&i64::from(x).to_le_bytes());
                }
            }
        }
        for (i, &b) in tmp.iter().enumerate() {
            img.insert(w.addr + i as u64, b);
        }
    };

    let pages = [10i32, 11, 12];
    let sampling = Sampling::default();
    let make_ctx = |tokens: &'static [u32], pages: &'static [i32]| StageCtx {
        slot: 1,
        generation: 3,
        seq: 9,
        tokens,
        prompt: tokens,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages,
        state_slot: 9,
        execution_rows: 1,
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: 4,
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: None,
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
        max_new_tokens: 16,
        eos_ids: &[],
        eos_count: 0,
        sample: false,
        grammar: None,
    };

    // 1. Single-lane un-clamped (4 <= 8) AND clamped (12 > 8, <= 16) match reference bit-for-bit.
    static TOK4: [u32; 4] = [1, 2, 3, 4];
    static TOK12: [u32; 12] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
    static PAGES_OK: [i32; 3] = [10, 11, 12];
    let mut scratch = Vec::new();
    for toks in [&TOK4[..], &TOK12[..]] {
        let ctx = make_ctx(toks, &PAGES_OK);
        assert!(compiled.can_stage_single_prefill_infallibly(&ctx, false));
        let planned =
            compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
        assert!(planned.skipped.is_empty());
        assert!(planned.capacity_refused().is_none());
        let mut dir_img = BTreeMap::new();
        let mut last_end = 0u64;
        let outcome = compiled
            .stage_direct_single_prefill_va_ordered(
                &contract,
                &ctx,
                false,
                &mut scratch,
                |w| -> Result<(), ()> {
                    collect_write(&mut dir_img, &mut last_end, w);
                    Ok(())
                },
            )
            .expect("direct single ok");
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!(
                "expected DirectStageOutcome::Staged for {} tokens",
                toks.len()
            );
        };
        assert_eq!(summary.total_bytes, planned.total_bytes());
        assert_eq!(dir_img, materialize_ref(&planned));
    }

    // 2. Batched padded and unpadded with clamping (`total_tokens = 12 > lookahead 8`).
    let lane_a_toks = [101u32, 102, 103, 104, 105];
    let lane_b_toks = [201u32, 202, 203, 204, 205, 206, 207];
    let lanes = [
        Lane {
            slot: 3,
            generation: 1,
            consumed: 0,
            pending: -1,
            tokens: &lane_a_toks,
            pages: &pages,
            state_slot: 25,
            seed: 1,
            top_k: 0,
            sample: false,
            eos_count: 0,
        },
        Lane {
            slot: 1,
            generation: 2,
            consumed: 64,
            pending: -1,
            tokens: &lane_b_toks,
            pages: &pages,
            state_slot: 9,
            seed: 2,
            top_k: 0,
            sample: false,
            eos_count: 0,
        },
    ];
    for padded in [false, true] {
        let mut bctx = make_ctx(&TOK4, &PAGES_OK);
        bctx.lanes = &lanes;
        bctx.padded_submission_rows = padded;
        let planned =
            compiled.plan_graph_skip_resident_masks(&contract, &plan, &bctx, 0, SlotMask::EMPTY);
        assert!(planned.skipped.is_empty());
        assert!(planned.capacity_refused().is_none());
        let mut dir_img = BTreeMap::new();
        let mut last_end = 0u64;
        let outcome = compiled
            .stage_direct_packed_prefill_va_ordered(
                &contract,
                &bctx,
                false,
                &mut scratch,
                |w| -> Result<(), ()> {
                    collect_write(&mut dir_img, &mut last_end, w);
                    Ok(())
                },
            )
            .expect("direct batched ok");
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!("expected DirectStageOutcome::Staged for batched padded={padded}");
        };
        assert_eq!(summary.total_bytes, planned.total_bytes());
        assert_eq!(dir_img, materialize_ref(&planned));
    }

    // 3. `can_stage_single_prefill_infallibly` fails closed on every refusal / bounds case.
    static TOK17: [u32; 17] = [7u32; 17];
    static EMPTY_PAGES: [i32; 0] = [];
    let overflow_ctx = make_ctx(&TOK17, &PAGES_OK);
    assert!(
        !compiled.can_stage_single_prefill_infallibly(&overflow_ctx, false),
        "token_ids capacity overflow must fail closed to eager check"
    );
    let empty_pages_ctx = make_ctx(&TOK4, &EMPTY_PAGES);
    assert!(
        !compiled.can_stage_single_prefill_infallibly(&empty_pages_ctx, false),
        "missing pages must fail closed to eager check"
    );
    let mut bad_slot_ctx = make_ctx(&TOK4, &PAGES_OK);
    bad_slot_ctx.slot = -1;
    assert!(!compiled.can_stage_single_prefill_infallibly(&bad_slot_ctx, false));
    let mut big_conc_ctx = make_ctx(&TOK4, &PAGES_OK);
    big_conc_ctx.concurrency = 8;
    assert!(!compiled.can_stage_single_prefill_infallibly(&big_conc_ctx, false));
    let mut gram_ctx = make_ctx(&TOK4, &PAGES_OK);
    let mask = [1u32; 4];
    gram_ctx.grammar = Some((&mask, true));
    assert!(!compiled.can_stage_single_prefill_infallibly(&gram_ctx, false));
}
