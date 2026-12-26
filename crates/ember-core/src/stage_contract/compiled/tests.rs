use super::*;
use crate::contract::{CacheContract, PageTableView};
use crate::stage::Sampling;
use crate::stage_contract::{plan_graph_skip_resident_masks, Lane};
use std::collections::BTreeMap;

fn make_spec_fixture(abi6: bool, overlapping: bool) -> (GraphContract, LoadPlan, CacheContract) {
    let mut buffers = Vec::new();
    let mut off = 0x1000u64;
    let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
        let cur = off;
        buffers.push(BufferBinding {
            name: name.to_string(),
            capacity: cap,
            dtype: dtype.to_string(),
            shape,
            device: Some("device-0".to_string()),
            offset: Some(cur),
            arena_selector: None,
        });
        off = if overlapping && name == "row_generations" {
            cur + 8
        } else {
            (cur + cap.max(64) + 63) & !63
        };
    };
    let conc = 8u64;
    add("row_slot_ids", "int32", vec![conc], conc * 4);
    add("row_generations", "int64", vec![conc], conc * 8);
    add("live_rows", "int32", vec![1], 4);
    add("sample_enabled", "int32", vec![conc], conc * 4);
    if abi6 {
        add(
            crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
            "int32",
            vec![conc],
            conc * 4,
        );
    } else {
        add("query_lengths", "int32", vec![conc], conc * 4);
        add("sampling_grammar_enabled", "int32", vec![conc], conc * 4);
        add("copy_token_ids", "int32", vec![conc, 4], conc * 16);
        add("copy_token_count", "int32", vec![conc, 1], conc * 4);
        add("copy_expected_consumed", "int64", vec![conc, 4], conc * 32);
        add("copy_generation", "int64", vec![conc, 1], conc * 8);
        add("copy_grammar_mask", "int32", vec![conc, 16], conc * 64);
        add("copy_grammar_mask_count", "int32", vec![conc, 1], conc * 4);
        add("draft_page_tables", "int32", vec![conc, 16], conc * 64);
    }
    add("request_state_rows", "int64", vec![conc, 8], conc * 64);
    add("page_tables", "int32", vec![conc, 16], conc * 64);
    add("sampling_grammar_mask", "int32", vec![conc, 16], conc * 64);
    add(
        "completion_records",
        "int64",
        vec![2, conc, 32],
        2 * conc * 32 * 8,
    );
    add("submission_sequence", "int64", vec![1], 8);
    add("frame_index", "int32", vec![1], 4);

    let mut inputs = vec![
        ContractInput {
            name: "row_slot_ids".into(),
            source: 2,
            indexing: indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        },
        ContractInput {
            name: "row_generations".into(),
            source: 3,
            indexing: indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "live_rows".into(),
            source: 4,
            indexing: indexing::SCALAR,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "sample_enabled".into(),
            source: 6,
            indexing: indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "request_state_rows".into(),
            source: 15,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        },
        ContractInput {
            name: "page_tables".into(),
            source: 14,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        },
        ContractInput {
            name: "sampling_grammar_mask".into(),
            source: 29,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        },
    ];
    if abi6 {
        inputs.push(ContractInput {
            name: crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.into(),
            source: crate::contract::SPECULATIVE_PREFIX_LIMIT,
            indexing: indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    } else {
        inputs.push(ContractInput {
            name: "query_lengths".into(),
            source: 5,
            indexing: indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "sampling_grammar_enabled".into(),
            source: 30,
            indexing: indexing::SUBMISSION_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "draft_page_tables".into(),
            source: 14,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "copy_token_ids".into(),
            source: 31,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "copy_token_count".into(),
            source: 32,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "copy_expected_consumed".into(),
            source: 33,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "copy_generation".into(),
            source: 34,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "copy_grammar_mask".into(),
            source: 35,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: -1,
            tensor: None,
        });
        inputs.push(ContractInput {
            name: "copy_grammar_mask_count".into(),
            source: 36,
            indexing: indexing::REQUEST_ROW,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    }

    let contract = GraphContract {
        name: if abi6 {
            "packed-speculative8x8-drafts7-tokens32".into()
        } else {
            "speculative8x4".into()
        },
        kind: SPECULATIVE_KIND,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: if abi6 {
            Some("request_pending_token".into())
        } else {
            None
        },
        inputs,
    };
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-0".into(),
            va: 0x10_0000_0000,
            size: (off + 4096) & !4095,
            declared: (off + 4096) & !4095,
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
        concurrency: conc,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let cache = CacheContract {
        page_tokens: 16,
        regions: if abi6 { 1 } else { 2 },
        page_tables: vec![
            PageTableView {
                buffer: "page_tables".into(),
                page_offset: 0,
            },
            PageTableView {
                buffer: "draft_page_tables".into(),
                page_offset: 1,
            },
        ],
    };
    (contract, plan, cache)
}

fn make_ctx<'a>(
    lanes: &'a [Lane<'a>],
    cache: &'a CacheContract,
    sampling: &'a Sampling,
    concurrency: u64,
    seq: i64,
) -> StageCtx<'a> {
    StageCtx {
        slot: 0,
        generation: 1,
        seq,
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
        concurrency,
        lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        cache: Some(cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: 0,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: 64,
        eos_ids: &[],
        eos_count: 0,
        sample: true,
        grammar: None,
    }
}

#[test]
fn compiled_plan_and_direct_stream_match_uncompiled_on_abi6_abi4_and_permuted_slots() {
    let sampling = Sampling::default();
    let toks4 = [0u32; 4];
    let toks8 = [0u32; 8];
    let p0 = [11i32]; // 1 page -> draft_page_tables has 0-byte slice (must not fail!)
    let p1 = [21i32, 22, 23];
    let p2 = [31i32, 32];
    let p3 = [41i32, 42, 43, 44];
    let lanes = [
        Lane {
            slot: 5,
            generation: 10,
            consumed: 16,
            pending: -1,
            tokens: &toks8,
            pages: &p0,
            state_slot: 41,
            seed: 1,
            top_k: -1,
            sample: true,
            eos_count: 0,
        },
        Lane {
            slot: 1,
            generation: 20,
            consumed: 32,
            pending: -1,
            tokens: &toks4,
            pages: &p1,
            state_slot: 9,
            seed: 2,
            top_k: 40,
            sample: true,
            eos_count: 0,
        },
        Lane {
            slot: 7,
            generation: 30,
            consumed: 48,
            pending: -1,
            tokens: &toks8,
            pages: &p2,
            state_slot: 57,
            seed: 3,
            top_k: -1,
            sample: true,
            eos_count: 0,
        },
        Lane {
            slot: 2,
            generation: 40,
            consumed: 64,
            pending: -1,
            tokens: &toks4,
            pages: &p3,
            state_slot: 17,
            seed: 4,
            top_k: 10,
            sample: true,
            eos_count: 0,
        },
    ];

    for abi6 in [true, false] {
        let (contract, plan, cache) = make_spec_fixture(abi6, false);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        assert_eq!(compiled.device_prefix(), abi6);
        assert_eq!(compiled.consumes_pending(), abi6);
        let ctx = make_ctx(&lanes, &cache, &sampling, plan.concurrency, 17);

        for skip_mask in [
            SlotMask::EMPTY,
            SlotMask::from_u64((1u64 << 1) | (1u64 << 7)),
            SlotMask::all(8),
        ] {
            let ref_planned = plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, skip_mask);
            let got_planned =
                compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, skip_mask);
            assert_eq!(got_planned.writes, ref_planned.writes);
            assert_eq!(got_planned.skipped, ref_planned.skipped);
            assert_eq!(got_planned.capacity_refused, ref_planned.capacity_refused);
        }

        // Direct VA-ordered stream must produce exact same device byte map
        // and strictly ascending disjoint non-wrapping VAs.
        let ref_planned =
            plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
        let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
        for w in &ref_planned.writes {
            for (i, &b) in w.data.as_ref().unwrap().iter().enumerate() {
                assert!(ref_img.insert(w.addr + i as u64, b).is_none());
            }
        }
        let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
        let mut prev_end = 0u64;
        let mut scratch = Vec::new();
        let outcome = compiled
            .stage_direct_speculative_va_ordered(&contract, &ctx, &mut scratch, |w| {
                let len = w.payload.byte_len();
                if len == 0 {
                    return Ok::<(), ()>(());
                }
                assert!(w.addr >= prev_end, "writes must be ascending and disjoint");
                prev_end = w.addr + len as u64;
                match w.payload {
                    StagedPayload::Bytes(b) => {
                        for (i, &byte) in b.iter().enumerate() {
                            got_img.insert(w.addr + i as u64, byte);
                        }
                    }
                    StagedPayload::Uniform { byte, len } => {
                        for i in 0..len {
                            got_img.insert(w.addr + i as u64, byte);
                        }
                    }
                    StagedPayload::LeI32s(vals) => {
                        for (idx, &v) in vals.iter().enumerate() {
                            for (k, &byte) in v.to_le_bytes().iter().enumerate() {
                                got_img.insert(w.addr + (idx * 4 + k) as u64, byte);
                            }
                        }
                    }
                    StagedPayload::LeU32s(_) | StagedPayload::LeU32sAsI64(_) => {
                        unreachable!("speculative wave does not emit token payloads")
                    }
                }
                Ok(())
            })
            .unwrap();
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!("expected direct staging to succeed for abi6={abi6}");
        };
        assert_eq!(summary.total_bytes, ref_planned.total_bytes());
        assert_eq!(
            summary.completion_frame,
            crate::stage_contract::completion_frame(&plan, 17)
        );
        assert_eq!(got_img, ref_img);
    }
}

#[test]
fn direct_stream_falls_back_safely_on_overlap_empty_pages_and_invalid_lanes() {
    let sampling = Sampling::default();
    let toks = [0u32; 4];
    let pages = [1i32, 2];
    let mut scratch = Vec::new();

    // Overlapping buffers must fall back without invoking sink.
    let (contract_ov, plan_ov, cache_ov) = make_spec_fixture(true, true);
    let compiled_ov = CompiledGraphStage::compile(&contract_ov, &plan_ov, Some(&cache_ov));
    let lane = [Lane {
        slot: 0,
        generation: 1,
        consumed: 0,
        pending: -1,
        tokens: &toks,
        pages: &pages,
        state_slot: 1,
        seed: 0,
        top_k: -1,
        sample: true,
        eos_count: 0,
    }];
    let ctx_ov = make_ctx(&lane, &cache_ov, &sampling, plan_ov.concurrency, 5);
    let mut called = false;
    let out = compiled_ov
        .stage_direct_speculative_va_ordered(&contract_ov, &ctx_ov, &mut scratch, |_| {
            called = true;
            Ok::<(), ()>(())
        })
        .unwrap();
    assert_eq!(out, DirectStageOutcome::Fallback);
    assert!(!called);

    // Empty pages, negative slot, duplicate slot, active grammar, compact rows -> Fallback.
    let (contract, plan, cache) = make_spec_fixture(true, false);
    let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
    let empty_lane = [Lane {
        pages: &[],
        ..lane[0]
    }];
    let neg_lane = [Lane {
        slot: -1,
        ..lane[0]
    }];
    let dup_lanes = [lane[0], lane[0]];
    for bad_lanes in [&empty_lane[..], &neg_lane[..], &dup_lanes[..]] {
        let ctx = make_ctx(bad_lanes, &cache, &sampling, plan.concurrency, 5);
        let mut called = false;
        let out = compiled
            .stage_direct_speculative_va_ordered(&contract, &ctx, &mut scratch, |_| {
                called = true;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(out, DirectStageOutcome::Fallback);
        assert!(!called);
    }

    let mask = [u32::MAX; 16];
    let mut grammar_ctx = make_ctx(&lane, &cache, &sampling, plan.concurrency, 5);
    grammar_ctx.grammar = Some((&mask, true));
    assert_eq!(
        compiled
            .stage_direct_speculative_va_ordered(&contract, &grammar_ctx, &mut scratch, |_| {
                Ok::<(), ()>(())
            })
            .unwrap(),
        DirectStageOutcome::Fallback
    );
}

#[test]
fn direct_single_round_exact_matches_single_request_plan_graph_and_rejects_divergent_contracts() {
    let sampling = Sampling::default();
    let toks = [0u32; 4];
    let pages = [11i32, 12, 13, 14];
    let empty: [u32; 0] = [];
    let mut scratch = Vec::new();

    for abi6 in [false, true] {
        let (contract, plan, cache) = make_spec_fixture(abi6, false);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        assert!(
            compiled.direct_single_round_exact(),
            "standard spec contract (abi6={abi6}) must be single-round exact"
        );

        for slot in [0i64, 3, 7] {
            let state_slot = 1 + slot * 8;
            let single_ctx = StageCtx {
                lanes: &[],
                compact_request_rows: false,
                padded_submission_rows: false,
                slot,
                generation: 5,
                seq: 42 + slot,
                tokens: &toks,
                prompt: &empty,
                positions_start: 99,
                consumed: 99,
                snapshot_consumed: 99,
                pending: 777,
                pages: &pages,
                state_slot,
                execution_rows: 8,
                snapshot_slot: 2,
                prefix_slot: 1,
                concurrency: plan.concurrency,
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
                max_new_tokens: 64,
                eos_ids: &empty,
                eos_count: 0,
                sample: true,
                grammar: None,
            };
            let ref_planned =
                plan_graph_skip_resident_masks(&contract, &plan, &single_ctx, 0, SlotMask::EMPTY);
            assert!(ref_planned.skipped.is_empty());
            assert!(ref_planned.capacity_refused().is_none());
            let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
            for w in &ref_planned.writes {
                let data = w.data.as_deref().unwrap();
                for (i, &b) in data.iter().enumerate() {
                    ref_img.insert(w.addr + i as u64, b);
                }
            }

            let lane = [Lane {
                slot,
                generation: 5,
                consumed: 99,
                pending: 777,
                tokens: &toks,
                pages: &pages,
                state_slot,
                seed: sampling.seed,
                top_k: sampling.top_k,
                sample: true,
                eos_count: 0,
            }];
            let batch_ctx = make_ctx(&lane, &cache, &sampling, plan.concurrency, 42 + slot);
            let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
            let outcome = compiled
                .stage_direct_speculative_va_ordered(&contract, &batch_ctx, &mut scratch, |w| {
                    match w.payload {
                        StagedPayload::Bytes(b) => {
                            for (i, &v) in b.iter().enumerate() {
                                got_img.insert(w.addr + i as u64, v);
                            }
                        }
                        StagedPayload::Uniform { byte, len } => {
                            for i in 0..len {
                                got_img.insert(w.addr + i as u64, byte);
                            }
                        }
                        StagedPayload::LeI32s(vals) => {
                            for (k, &v) in vals.iter().enumerate() {
                                for (j, &b) in v.to_le_bytes().iter().enumerate() {
                                    got_img.insert(w.addr + (k * 4 + j) as u64, b);
                                }
                            }
                        }
                        StagedPayload::LeU32s(_) | StagedPayload::LeU32sAsI64(_) => {
                            unreachable!("speculative wave does not emit token payloads")
                        }
                    }
                    Ok::<(), ()>(())
                })
                .unwrap();
            let DirectStageOutcome::Staged(summary) = outcome else {
                panic!("expected Staged outcome");
            };
            assert_eq!(summary.total_bytes, ref_planned.total_bytes());
            assert_eq!(
                got_img, ref_img,
                "byte mismatch for abi6={abi6} slot={slot}"
            );
        }
    }

    // Nonzero copy_token_count padding diverges between single-request ([0, -1..])
    // and batched ([-1..]) staging -> direct_single_round_exact must be false.
    let (mut bad_pad, plan, cache) = make_spec_fixture(false, false);
    bad_pad
        .inputs
        .iter_mut()
        .find(|i| i.name == "copy_token_count")
        .unwrap()
        .padding = -1;
    let compiled_bad_pad = CompiledGraphStage::compile(&bad_pad, &plan, Some(&cache));
    assert!(!compiled_bad_pad.direct_single_round_exact());

    // Oversized scalar live_rows (capacity > width) diverges -> false.
    let (contract, mut bad_live, cache) = make_spec_fixture(true, false);
    bad_live
        .buffers
        .iter_mut()
        .find(|b| b.name == "live_rows")
        .unwrap()
        .capacity = 16;
    let compiled_bad_live = CompiledGraphStage::compile(&contract, &bad_live, Some(&cache));
    assert!(!compiled_bad_live.direct_single_round_exact());
}

#[test]
fn compile_time_direct_va_caps_reject_overflow_and_empty_pages() {
    let (contract, plan, cache) = make_spec_fixture(true, false);
    let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
    assert!(compiled.direct_static_valid);
    assert!(compiled.direct_max_slots > 0);
    assert!(compiled.direct_max_submission_rows > 0);
    assert!(compiled.direct_has_page_table);

    let sampling = Sampling::default();
    let mut scratch = Vec::new();
    let empty_u32: [u32; 0] = [];
    let empty_i32: [i32; 0] = [];
    fn build_ctx<'a>(
        lanes: &'a [Lane<'a>],
        concurrency: u64,
        cache: &'a CacheContract,
        sampling: &'a Sampling,
        empty_u32: &'a [u32],
        empty_i32: &'a [i32],
    ) -> StageCtx<'a> {
        StageCtx {
            lanes,
            concurrency,
            padded_submission_rows: true,
            compact_request_rows: false,
            slot: 0,
            generation: 1,
            seq: 1,
            tokens: empty_u32,
            prompt: empty_u32,
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: empty_i32,
            state_slot: 0,
            execution_rows: 8,
            snapshot_slot: 0,
            prefix_slot: 0,
            cache: Some(cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: 0,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling,
            max_new_tokens: 64,
            eos_ids: empty_u32,
            eos_count: 0,
            sample: true,
            grammar: None,
        }
    }

    // Empty pages must return Fallback without invoking sink.
    let empty_lane = [Lane {
        slot: 0,
        state_slot: 0,
        generation: 1,
        consumed: 4,
        tokens: &[1, 2],
        pending: -1,
        pages: &[],
        sample: true,
        seed: 0,
        top_k: -1,
        eos_count: 0,
    }];
    let mut calls = 0usize;
    let out = compiled
        .stage_direct_speculative_va_ordered(
            &contract,
            &build_ctx(&empty_lane, 4, &cache, &sampling, &empty_u32, &empty_i32),
            &mut scratch,
            |_| {
                calls += 1;
                Ok::<(), ()>(())
            },
        )
        .unwrap();
    assert_eq!(out, DirectStageOutcome::Fallback);
    assert_eq!(calls, 0);

    // Slot past `direct_max_slots` must return Fallback without invoking sink.
    let pages = [0i32, 1];
    let oob_slot_lane = [Lane {
        slot: compiled.direct_max_slots as i64,
        state_slot: 0,
        generation: 1,
        consumed: 4,
        tokens: &[1, 2],
        pending: -1,
        pages: &pages,
        sample: true,
        seed: 0,
        top_k: -1,
        eos_count: 0,
    }];
    let out = compiled
        .stage_direct_speculative_va_ordered(
            &contract,
            &build_ctx(&oob_slot_lane, 4, &cache, &sampling, &empty_u32, &empty_i32),
            &mut scratch,
            |_| {
                calls += 1;
                Ok::<(), ()>(())
            },
        )
        .unwrap();
    assert_eq!(out, DirectStageOutcome::Fallback);
    assert_eq!(calls, 0);

    // Concurrency past `direct_max_submission_rows` must return Fallback without invoking sink.
    let ok_lane = [Lane {
        slot: 0,
        state_slot: 0,
        generation: 1,
        consumed: 4,
        tokens: &[1, 2],
        pending: -1,
        pages: &pages,
        sample: true,
        seed: 0,
        top_k: -1,
        eos_count: 0,
    }];
    let out = compiled
        .stage_direct_speculative_va_ordered(
            &contract,
            &build_ctx(
                &ok_lane,
                compiled.direct_max_submission_rows as u64 + 1,
                &cache,
                &sampling,
                &empty_u32,
                &empty_i32,
            ),
            &mut scratch,
            |_| {
                calls += 1;
                Ok::<(), ()>(())
            },
        )
        .unwrap();
    assert_eq!(out, DirectStageOutcome::Fallback);
    assert_eq!(calls, 0);
}

fn with_zero_live_fixture(
    run: impl FnOnce(&GraphContract, &LoadPlan, &CompiledGraphStage, StageCtx<'_>),
) {
    let (contract, plan, cache) = make_spec_fixture(true, false);
    let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
    let sampling = Sampling::default();
    let empty_u32: [u32; 0] = [];
    let empty_i32: [i32; 0] = [];
    let ctx = StageCtx {
        lanes: &[],
        concurrency: 4,
        padded_submission_rows: true,
        compact_request_rows: false,
        slot: -1,
        generation: 0,
        seq: 1,
        tokens: &empty_u32,
        prompt: &empty_u32,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: 0,
        pages: &empty_i32,
        state_slot: 0,
        execution_rows: 1,
        snapshot_slot: 0,
        prefix_slot: 0,
        cache: Some(&cache),
        image: None,
        images: &[],
        feature_slot: 0,
        feature_offset: 0,
        image_token: 0,
        audio: None,
        audio_feature_slot: 0,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: &sampling,
        max_new_tokens: 1,
        eos_ids: &empty_u32,
        eos_count: 0,
        sample: false,
        grammar: None,
    };
    run(&contract, &plan, &compiled, ctx);
}

#[test]
fn compiled_plan_matches_plan_graph_for_zero_live_dp_ep_submission() {
    with_zero_live_fixture(check_zero_live_plan);
}

#[test]
fn compiled_non_request_and_dense_page_table_parity() {
    let sampling = Sampling::default();
    let toks2 = [10u32, 20];
    let toks5 = [30u32, 40, 50, 60, 70];
    let p0 = [11i32, 12, 13];
    let p1 = [21i32, 22, 23, 24, 25];
    let lanes = [
        Lane {
            slot: 3,
            generation: 11,
            consumed: 100,
            pending: 501,
            tokens: &toks2,
            pages: &p0,
            state_slot: 25,
            seed: 12345,
            top_k: -1,
            sample: true,
            eos_count: 2,
        },
        Lane {
            slot: 1,
            generation: 22,
            consumed: 200,
            pending: 502,
            tokens: &toks5,
            pages: &p1,
            state_slot: 9,
            seed: 67890,
            top_k: 40,
            sample: false,
            eos_count: 3,
        },
    ];

    // Dense decode contract exercising every compiled SUBMISSION_ROW scalar,
    // SCALAR LiveRows/GrammarEnabled, non-speculative PageTable with
    // page_offset > 0, custom padding, and non-zero value_offset fallback.
    let conc = 8u64;
    let mut buffers = Vec::new();
    let mut off = 0x1000u64;
    let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
        let cur = off;
        buffers.push(BufferBinding {
            name: name.to_string(),
            capacity: cap,
            dtype: dtype.to_string(),
            shape,
            device: Some("device-0".to_string()),
            offset: Some(cur),
            arena_selector: None,
        });
        off = (cur + cap.max(64) + 63) & !63;
    };
    add("row_slot_ids", "int32", vec![conc], conc * 4);
    add("row_generations", "int64", vec![conc], conc * 8);
    add("live_state_row", "int64", vec![conc], conc * 8);
    add("sample_enabled", "int32", vec![conc], conc * 4);
    add("consumed_tokens", "int64", vec![conc], conc * 8);
    add("snapshot_consumed", "int64", vec![conc], conc * 8);
    add("query_lengths", "int32", vec![conc], conc * 4);
    add("pending_token", "int32", vec![conc], conc * 4);
    add("prompt_pending_decode", "int32", vec![conc], conc * 4);
    add("sampling_seed", "int64", vec![conc], conc * 8);
    add("sampling_top_k", "int32", vec![conc], conc * 4);
    add("image_feature_slot", "int32", vec![conc], conc * 4);
    add("eos_count", "int32", vec![conc], conc * 4);
    add("offset_slot_ids", "int32", vec![conc], conc * 4);
    add("live_rows_i64", "int64", vec![1], 8);
    add("grammar_enabled_sub_neg", "int32", vec![conc], conc * 4);
    add("grammar_enabled_sub_custom", "int8", vec![conc], conc);
    add("grammar_enabled_scalar_multi", "int32", vec![4], 16);
    add("page_tables_zero", "int32", vec![conc, 8], conc * 32);
    add("page_tables_neg", "int32", vec![conc, 8], conc * 32);
    add("page_tables_custom", "int32", vec![conc, 8], conc * 32);
    add("sampling_grammar_mask", "int32", vec![conc, 8], conc * 32);
    add(
        "completion_records",
        "int64",
        vec![2, conc, 32],
        2 * conc * 32 * 8,
    );
    add("submission_sequence", "int64", vec![1], 8);
    add("frame_index", "int32", vec![1], 4);

    let mk_in = |name: &str, source: u64, idx: u64, vo: i64, pad: i64| ContractInput {
        name: name.into(),
        source,
        indexing: idx,
        value_offset: vo,
        padding: pad,
        tensor: None,
    };
    let contract = GraphContract {
        name: "decode8".into(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: Some("pending_token".into()),
        inputs: vec![
            mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, 0, -1),
            mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0, 0),
            mk_in("live_state_row", 16, indexing::SUBMISSION_ROW, 0, 42),
            mk_in("sample_enabled", 6, indexing::SUBMISSION_ROW, 0, 0),
            mk_in("consumed_tokens", 19, indexing::SUBMISSION_ROW, 0, -1),
            mk_in("snapshot_consumed", 20, indexing::SUBMISSION_ROW, 0, 7),
            mk_in("query_lengths", 5, indexing::SUBMISSION_ROW, 0, 0),
            mk_in("pending_token", 8, indexing::SUBMISSION_ROW, 0, -1),
            mk_in("prompt_pending_decode", 9, indexing::SUBMISSION_ROW, 0, 99),
            mk_in("sampling_seed", 22, indexing::SUBMISSION_ROW, 0, 0),
            mk_in("sampling_top_k", 24, indexing::SUBMISSION_ROW, 0, -1),
            mk_in("image_feature_slot", 38, indexing::SUBMISSION_ROW, 0, -1),
            mk_in("eos_count", 27, indexing::SUBMISSION_ROW, 0, 0),
            mk_in("offset_slot_ids", 2, indexing::SUBMISSION_ROW, 1, -1),
            mk_in("live_rows_i64", 4, indexing::SCALAR, 0, 0),
            mk_in(
                "grammar_enabled_sub_neg",
                30,
                indexing::SUBMISSION_ROW,
                0,
                -1,
            ),
            mk_in(
                "grammar_enabled_sub_custom",
                30,
                indexing::SUBMISSION_ROW,
                0,
                7,
            ),
            mk_in("grammar_enabled_scalar_multi", 30, indexing::SCALAR, 0, -1),
            mk_in("page_tables_zero", 14, indexing::REQUEST_ROW, 0, 0),
            mk_in("page_tables_neg", 14, indexing::REQUEST_ROW, 0, -1),
            mk_in("page_tables_custom", 14, indexing::REQUEST_ROW, 0, 77),
            mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0, -1),
        ],
    };
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-0".into(),
            va: 0x20_0000_0000,
            size: (off + 4096) & !4095,
            declared: (off + 4096) & !4095,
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
        concurrency: conc,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let cache = CacheContract {
        page_tokens: 16,
        regions: 3,
        page_tables: vec![
            PageTableView {
                buffer: "page_tables_zero".into(),
                page_offset: 0,
            },
            PageTableView {
                buffer: "page_tables_neg".into(),
                page_offset: 2,
            },
            PageTableView {
                buffer: "page_tables_custom".into(),
                page_offset: 1,
            },
        ],
    };
    let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
    let mask_words = [u32::MAX; 8];

    // 1) Batched dense decode: padded vs unpadded, compact vs physical slot,
    //    unconstrained vs active grammar, resident skip masks.
    for padded in [true, false] {
        for compact in [false, true] {
            for grammar in [
                None,
                Some((&mask_words[..], false)),
                Some((&mask_words[..], true)),
            ] {
                let mut ctx = make_ctx(&lanes, &cache, &sampling, conc, 9);
                ctx.padded_submission_rows = padded;
                ctx.compact_request_rows = compact;
                ctx.feature_slot = -1;
                ctx.grammar = grammar;
                let skip = if compact {
                    SlotMask::EMPTY
                } else {
                    SlotMask::bit(3)
                };
                let expected = plan_graph_skip_resident_masks(&contract, &plan, &ctx, 2, skip);
                let actual =
                    compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 2, skip);
                assert_eq!(actual.writes, expected.writes);
                assert_eq!(actual.skipped, expected.skipped);
                assert_eq!(actual.grammar_skipped, expected.grammar_skipped);
                assert_eq!(actual.grammar_mask, expected.grammar_mask);
                assert_eq!(actual.grammar_flag, expected.grammar_flag);
                assert_eq!(actual.capacity_refused, expected.capacity_refused);
            }
        }
    }

    // 2) Zero-live dense decode (including custom padding and SCALAR/SUBMISSION_ROW grammar).
    let mut zero_ctx = make_ctx(&[], &cache, &sampling, conc, 11);
    zero_ctx.slot = -1;
    zero_ctx.padded_submission_rows = true;
    let expected_zero =
        plan_graph_skip_resident_masks(&contract, &plan, &zero_ctx, 0, SlotMask::EMPTY);
    let actual_zero =
        compiled.plan_graph_skip_resident_masks(&contract, &plan, &zero_ctx, 0, SlotMask::EMPTY);
    assert_eq!(actual_zero.writes, expected_zero.writes);
    assert_eq!(actual_zero.skipped, expected_zero.skipped);

    // 3) Single-request (non-batched) parity.
    let mut single_ctx = make_ctx(&[], &cache, &sampling, conc, 12);
    single_ctx.slot = 2;
    single_ctx.pages = &p0;
    single_ctx.padded_submission_rows = false;
    let expected_single =
        plan_graph_skip_resident_masks(&contract, &plan, &single_ctx, 0, SlotMask::EMPTY);
    let actual_single =
        compiled.plan_graph_skip_resident_masks(&contract, &plan, &single_ctx, 0, SlotMask::EMPTY);
    assert_eq!(actual_single.writes, expected_single.writes);
    assert_eq!(actual_single.skipped, expected_single.skipped);

    // 4) Capacity refusals: EosCount falls back when unpadded, skips when padded;
    //    per-lane RequestSlot skips on overflow; PageTable skips on empty pages or tiny cap.
    let mut tight_plan = plan.clone();
    for b in &mut tight_plan.buffers {
        if matches!(
            b.name.as_str(),
            "row_slot_ids" | "eos_count" | "grammar_enabled_sub_neg" | "page_tables_zero"
        ) {
            b.capacity = 4; // fits 1 int32, overflows 2 lanes and 8-col page table
        }
    }
    let tight_compiled = CompiledGraphStage::compile(&contract, &tight_plan, Some(&cache));
    for padded in [true, false] {
        let mut ctx = make_ctx(&lanes, &cache, &sampling, conc, 13);
        ctx.padded_submission_rows = padded;
        let expected =
            plan_graph_skip_resident_masks(&contract, &tight_plan, &ctx, 0, SlotMask::EMPTY);
        let actual = tight_compiled.plan_graph_skip_resident_masks(
            &contract,
            &tight_plan,
            &ctx,
            0,
            SlotMask::EMPTY,
        );
        assert_eq!(actual.writes, expected.writes);
        assert_eq!(actual.skipped, expected.skipped);
    }

    // Zero-live with undersized REQUEST_ROW buffer must match plan_graph
    // (0 writes for REQUEST_ROW, NOT skipped).
    let expected_tight_zero =
        plan_graph_skip_resident_masks(&contract, &tight_plan, &zero_ctx, 0, SlotMask::EMPTY);
    let actual_tight_zero = tight_compiled.plan_graph_skip_resident_masks(
        &contract,
        &tight_plan,
        &zero_ctx,
        0,
        SlotMask::EMPTY,
    );
    assert_eq!(actual_tight_zero.writes, expected_tight_zero.writes);
    assert_eq!(actual_tight_zero.skipped, expected_tight_zero.skipped);

    // Empty pages on a live dense lane must skip PageTable identically.
    let empty_page_lanes = [Lane {
        pages: &[],
        ..lanes[0]
    }];
    let empty_page_ctx = make_ctx(&empty_page_lanes, &cache, &sampling, conc, 14);
    let expected_empty =
        plan_graph_skip_resident_masks(&contract, &plan, &empty_page_ctx, 0, SlotMask::EMPTY);
    let actual_empty = compiled.plan_graph_skip_resident_masks(
        &contract,
        &plan,
        &empty_page_ctx,
        0,
        SlotMask::EMPTY,
    );
    assert_eq!(actual_empty.writes, expected_empty.writes);
    assert_eq!(actual_empty.skipped, expected_empty.skipped);
}

#[test]
fn compiled_zero_live_prefill_packed_token_and_abi4_grammar_parity() {
    let sampling = Sampling::default();
    let (abi4_contract, abi4_plan, abi4_cache) = make_spec_fixture(false, false);
    let abi4_compiled = CompiledGraphStage::compile(&abi4_contract, &abi4_plan, Some(&abi4_cache));
    let mut zctx = make_ctx(&[], &abi4_cache, &sampling, 4, 3);
    zctx.slot = -1;
    zctx.padded_submission_rows = true;
    let expected =
        plan_graph_skip_resident_masks(&abi4_contract, &abi4_plan, &zctx, 0, SlotMask::EMPTY);
    let actual = abi4_compiled.plan_graph_skip_resident_masks(
        &abi4_contract,
        &abi4_plan,
        &zctx,
        0,
        SlotMask::EMPTY,
    );
    assert_eq!(actual.writes, expected.writes);
    assert_eq!(actual.skipped, expected.skipped);

    // Zero-live prefill graph with PACKED_TOKEN + prefill_row.
    let buffers = vec![
        BufferBinding {
            name: "input_ids".into(),
            capacity: 64 * 4,
            dtype: "int32".into(),
            shape: vec![64],
            device: Some("device-0".into()),
            offset: Some(0x1000),
            arena_selector: None,
        },
        BufferBinding {
            name: "row_slot_ids".into(),
            capacity: 16,
            dtype: "int32".into(),
            shape: vec![4],
            device: Some("device-0".into()),
            offset: Some(0x1200),
            arena_selector: None,
        },
        BufferBinding {
            name: "live_rows".into(),
            capacity: 4,
            dtype: "int32".into(),
            shape: vec![1],
            device: Some("device-0".into()),
            offset: Some(0x1240),
            arena_selector: None,
        },
        BufferBinding {
            name: "prefill_row".into(),
            capacity: 4,
            dtype: "int32".into(),
            shape: vec![1],
            device: Some("device-0".into()),
            offset: Some(0x1280),
            arena_selector: None,
        },
        BufferBinding {
            name: "submission_sequence".into(),
            capacity: 8,
            dtype: "int64".into(),
            shape: vec![1],
            device: Some("device-0".into()),
            offset: Some(0x12c0),
            arena_selector: None,
        },
        BufferBinding {
            name: "frame_index".into(),
            capacity: 4,
            dtype: "int32".into(),
            shape: vec![1],
            device: Some("device-0".into()),
            offset: Some(0x1300),
            arena_selector: None,
        },
    ];
    let contract = GraphContract {
        name: "prefill64".into(),
        kind: 3,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            ContractInput {
                name: "input_ids".into(),
                source: 7,
                indexing: indexing::PACKED_TOKEN,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "row_slot_ids".into(),
                source: 2,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "live_rows".into(),
                source: 4,
                indexing: indexing::SCALAR,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
        ],
    };
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-0".into(),
            va: 0x30_0000_0000,
            size: 0x4000,
            declared: 0x4000,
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
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&abi4_cache));
    let expected = plan_graph_skip_resident_masks(&contract, &plan, &zctx, 0, SlotMask::EMPTY);
    let actual =
        compiled.plan_graph_skip_resident_masks(&contract, &plan, &zctx, 0, SlotMask::EMPTY);
    assert_eq!(actual.writes, expected.writes);
    assert_eq!(actual.skipped, expected.skipped);
    assert_eq!(actual.capacity_refused, expected.capacity_refused);
}

fn check_zero_live_plan(
    contract: &GraphContract,
    plan: &LoadPlan,
    compiled: &CompiledGraphStage,
    mut ctx: StageCtx<'_>,
) {
    for seq in 1..=4 {
        ctx.seq = seq;
        let expected = crate::stage_contract::plan_graph(contract, plan, &ctx, 7);
        let actual =
            compiled.plan_graph_skip_resident_masks(contract, plan, &ctx, 7, SlotMask::EMPTY);
        assert_eq!(actual.skipped, expected.skipped);
        assert_eq!(actual.writes.len(), expected.writes.len());
        for (a, e) in actual.writes.iter().zip(&expected.writes) {
            assert_eq!(a.buffer, e.buffer);
            assert_eq!(a.offset, e.offset);
            assert_eq!(a.addr, e.addr);
            assert_eq!(a.data, e.data);
        }
        assert!(
            !actual.writes.iter().any(|w| w.buffer == "page_table"),
            "zero-live compiled plan must leave REQUEST_ROW buffers untouched"
        );
    }
}

#[test]
#[ignore = "CPU microbenchmark; run in release mode with --ignored --nocapture"]
fn zero_live_warm_frame_planning_bench() {
    use std::{hint::black_box, time::Instant};

    with_zero_live_fixture(|contract, plan, compiled, mut ctx| {
        let stages = HashMap::from([(contract.name.clone(), compiled)]);
        let name = black_box(contract.name.as_str());
        let mut spans = [Vec::new(), Vec::new()];
        for arm in [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1] {
            let at = Instant::now();
            for seq in 1..=8192 {
                ctx.seq = seq;
                let writes = if arm == 0 {
                    let owned = black_box(contract).clone();
                    crate::stage_contract::plan_graph(&owned, plan, &ctx, 0)
                } else {
                    stages[black_box(name)].plan_graph_skip_resident_masks(
                        contract,
                        plan,
                        &ctx,
                        0,
                        SlotMask::EMPTY,
                    )
                };
                black_box(writes);
            }
            spans[arm].push(at.elapsed().as_nanos() / 8192);
        }
        println!("ns/warm frame plan (clone+plan, cached): {spans:?}");
    });
}

#[test]
fn prompt_histogram_zero_fault_matches_reference_across_fills_and_prompts() {
    let vocab = 1024u64;
    let hist_bytes = vocab * 4;
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "state".to_string(),
            va: 0x2000_0000,
            size: hist_bytes,
            declared: hist_bytes,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: crate::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 16,
        state_pool_bytes: 0,
        scheduler_buffers: 1,
        buffers: vec![BufferBinding {
            name: "admission_histogram".to_string(),
            dtype: "int32".to_string(),
            shape: vec![1, vocab],
            capacity: hist_bytes,
            device: Some("state".to_string()),
            offset: Some(0),
            arena_selector: None,
        }],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let sampling = Sampling::default();
    let prompts: [&[u32]; 3] = [
        &[],
        &[0, 17, 17, 1023, 1024, 999_999],
        &[5, 5, 5, 5, 512, 1023, 0],
    ];
    for fill in [0i64, -1, 7, 1i64 << 32, i64::from(i32::MAX)] {
        let contract = GraphContract {
            name: "init1".to_string(),
            kind: 1,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![ContractInput {
                name: "admission_histogram".to_string(),
                source: 28,
                indexing: indexing::ACTIVE_ROW,
                value_offset: 0,
                padding: fill,
                tensor: None,
            }],
        };
        for prompt in prompts {
            let mut expected_counts = vec![fill as i32; vocab as usize];
            for &t in prompt {
                if let Some(c) = expected_counts.get_mut(t as usize) {
                    *c = c.wrapping_add(1);
                }
            }
            let expected_bytes: Vec<u8> = expected_counts
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let ctx = StageCtx {
                slot: 0,
                generation: 1,
                seq: 1,
                tokens: &[],
                prompt,
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: -1,
                pages: &[],
                state_slot: 1,
                execution_rows: 1,
                snapshot_slot: 1,
                prefix_slot: -1,
                concurrency: 16,
                lanes: &[],
                compact_request_rows: false,
                padded_submission_rows: false,
                cache: None,
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token: crate::stage::IMAGE_TOKEN,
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
            let planned = crate::stage_contract::plan_graph(&contract, &plan, &ctx, 0);
            assert_eq!(planned.writes.len(), 1);
            assert_eq!(
                planned.writes[0].data.as_deref(),
                Some(expected_bytes.as_slice()),
                "fill={fill} prompt_len={}",
                prompt.len()
            );
        }
    }
}

#[test]
fn plan_local_state_matches_plan_graph_bit_exact_and_marks_uniform_payloads() {
    let vocab = 129_280u64;
    let mask_words = 4_040u64;
    let concurrency = 32u64;
    let hist_bytes = vocab * 4;
    let mask_bytes = mask_words * 4;
    let mut buffers = Vec::new();
    let mut off = 0u64;
    let mut push_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
        buffers.push(BufferBinding {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
            capacity: cap,
            device: Some("state".to_string()),
            offset: Some(off),
            arena_selector: None,
        });
        off += cap;
    };
    push_buf("admission_histogram", "int32", vec![1, vocab], hist_bytes);
    push_buf(
        "admission_grammar_mask",
        "int32",
        vec![concurrency, mask_words],
        mask_bytes * concurrency,
    );
    push_buf(
        "admission_grammar_enabled",
        "int32",
        vec![concurrency],
        concurrency * 4,
    );
    push_buf("admission_parameters", "float32", vec![1, 6], 24);
    push_buf(
        "state_source_slots",
        "int64",
        vec![concurrency],
        concurrency * 8,
    );
    push_buf(
        "state_destination_slots",
        "int64",
        vec![concurrency],
        concurrency * 8,
    );
    push_buf(
        "state_operation",
        "int32",
        vec![concurrency],
        concurrency * 4,
    );
    push_buf(
        "state_expected_consumed",
        "int64",
        vec![concurrency],
        concurrency * 8,
    );
    push_buf("request_slots", "int64", vec![concurrency], concurrency * 8);
    push_buf(
        "request_generations",
        "int64",
        vec![concurrency],
        concurrency * 8,
    );
    push_buf("live_rows", "int32", vec![1], 4);
    push_buf(
        "copy_token_ids",
        "int32",
        vec![concurrency, 8],
        concurrency * 32,
    );
    push_buf(
        "copy_token_count",
        "int32",
        vec![concurrency],
        concurrency * 4,
    );
    push_buf(
        "copy_generation",
        "int64",
        vec![concurrency],
        concurrency * 8,
    );
    push_buf("submission_sequence", "int64", vec![1], 8);
    push_buf("frame_index", "int32", vec![1], 4);
    push_buf(
        "completion_records",
        "int64",
        vec![2, concurrency, 8],
        2 * concurrency * 64,
    );
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "state".to_string(),
            va: 0x3000_0000,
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
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let contract = GraphContract {
        name: "init1".to_string(),
        kind: 1,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            ContractInput {
                name: "admission_histogram".to_string(),
                source: 28,
                indexing: indexing::ACTIVE_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "admission_grammar_mask".to_string(),
                source: 29,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "admission_grammar_enabled".to_string(),
                source: 30,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "admission_parameters".to_string(),
                source: 23,
                indexing: indexing::ACTIVE_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "state_source_slots".to_string(),
                source: 1,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: -1,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "state_destination_slots".to_string(),
                source: 16,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "state_operation".to_string(),
                source: 1,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 1,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "request_slots".to_string(),
                source: 2,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "request_generations".to_string(),
                source: 3,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "live_rows".to_string(),
                source: 4,
                indexing: indexing::SCALAR,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "copy_token_ids".to_string(),
                source: 31,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "copy_token_count".to_string(),
                source: 32,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "copy_generation".to_string(),
                source: 34,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "missing_optional_input".to_string(),
                source: 1,
                indexing: indexing::SCALAR,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
        ],
    };
    let compiled = CompiledGraphStage::compile(&contract, &plan, None);
    let sampling = Sampling::default();
    let valid_mask = vec![0xA5A5_5A5Au32; mask_words as usize];
    let zero_mask = vec![0u32; mask_words as usize];
    let penalized_prompt = vec![0u32, 42, 42, 129_279, 999_999];

    type LocalScenario<'a> = (&'a str, i64, bool, &'a [u32], Option<(&'a [u32], bool)>);
    let scenarios: [LocalScenario<'_>; 5] = [
        ("default_unconstrained", 5, false, &[], None),
        ("compact_slot_7", 7, true, &[], None),
        ("penalized_prompt", 3, false, &penalized_prompt, None),
        (
            "constrained_grammar",
            2,
            false,
            &[],
            Some((&valid_mask, true)),
        ),
        (
            "broken_zero_grammar",
            2,
            false,
            &[],
            Some((&zero_mask, true)),
        ),
    ];
    for (label, slot, compact, prompt, grammar) in scenarios {
        let ctx = StageCtx {
            slot,
            generation: 11,
            seq: 17,
            tokens: &[],
            prompt,
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: &[],
            state_slot: slot + 1,
            execution_rows: 1,
            snapshot_slot: slot + 1,
            prefix_slot: -1,
            concurrency,
            lanes: &[],
            compact_request_rows: compact,
            padded_submission_rows: false,
            cache: None,
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: crate::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 64,
            eos_ids: &[],
            eos_count: 0,
            sample: false,
            grammar,
        };
        let expected = crate::stage_contract::plan_graph(&contract, &plan, &ctx, 0);
        let local = compiled.plan_local_state(&contract, &plan, &ctx);
        let materialized = local.to_planned(0);
        assert_eq!(
            materialized.writes, expected.writes,
            "scenario {label}: materialized writes must match plan_graph bit-for-bit"
        );
        assert_eq!(materialized.skipped, expected.skipped, "scenario {label}");
        assert_eq!(
            materialized.grammar_skipped, expected.grammar_skipped,
            "scenario {label}"
        );
        assert_eq!(
            materialized.grammar_mask, expected.grammar_mask,
            "scenario {label}"
        );
        assert_eq!(
            materialized.grammar_flag, expected.grammar_flag,
            "scenario {label}"
        );
        assert_eq!(
            materialized.capacity_refused, expected.capacity_refused,
            "scenario {label}"
        );
        assert_eq!(local.total_bytes(), expected.total_bytes());
        if label == "default_unconstrained" {
            let hist = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "admission_histogram")
                .expect("histogram write");
            assert_eq!(
                hist.payload,
                LocalWritePayload::Uniform {
                    byte: 0x00,
                    len: hist_bytes as usize,
                }
            );
            let gmask = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "admission_grammar_mask")
                .expect("grammar mask write");
            assert_eq!(
                gmask.payload,
                LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: mask_bytes as usize,
                }
            );
            let copy_cnt = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "copy_token_count")
                .expect("copy_token_count write");
            assert_eq!(
                copy_cnt.payload,
                LocalWritePayload::Uniform { byte: 0x00, len: 4 }
            );
            let copy_gen = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "copy_generation")
                .expect("copy_generation write");
            assert!(
                matches!(copy_gen.payload, LocalWritePayload::Inline { len: 8, .. }),
                "nonzero padding on single-lane CopyGeneration must emit exact inline bytes rather than Uniform"
            );
            assert_eq!(copy_gen.payload.to_bytes(), 0i64.to_le_bytes());
            let req_slots = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "request_slots")
                .expect("request_slots write");
            assert!(
                matches!(
                    req_slots.payload,
                    LocalWritePayload::PrefixUniform {
                        head_len: 8,
                        pad_byte: 0xFF,
                        ..
                    }
                ),
                "SUBMISSION_ROW request_slots should emit PrefixUniform without heap alloc, got {:?}",
                req_slots.payload
            );
            let adm_params = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "admission_parameters")
                .expect("admission_parameters write");
            assert!(
                matches!(
                    adm_params.payload,
                    LocalWritePayload::Inline { len: 24, .. }
                ),
                "admission_parameters should emit 24-B Inline payload"
            );
        }
    }
}

#[test]
fn direct_prefill_va_ordered_matches_reference_batched_and_single_and_falls_back_on_overlap() {
    use crate::contract::{ContractInput, GraphContract};
    use crate::plan::{Allocation, BufferBinding, LoadPlan};

    fn build_prefill_fixture(
        token_dtype: &str,
        page_pad: i64,
        page_offset: u64,
        overlap: bool,
    ) -> (GraphContract, LoadPlan, CacheContract) {
        let mut buffers = Vec::new();
        let mut off = 0x1000u64;
        let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
            let cur = off;
            buffers.push(BufferBinding {
                name: name.to_string(),
                capacity: cap,
                dtype: dtype.to_string(),
                shape,
                device: Some("device-0".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
            off = if overlap && name == "row_generations" {
                cur + 8
            } else {
                (cur + cap.max(64) + 63) & !63
            };
        };
        let conc = 16u64;
        let packed = 512u64;
        let page_cols = 32u64;
        let state_cols = 8u64;
        let tok_w: u64 = if token_dtype == "int64" { 8 } else { 4 };
        add(
            "request_state_rows",
            "int64",
            vec![conc, state_cols],
            conc * state_cols * 8,
        );
        add("row_slot_ids", "int32", vec![conc], conc * 4);
        add("row_generations", "int64", vec![conc], conc * 8);
        add("live_rows", "int32", vec![1], 4);
        add("query_lengths", "int32", vec![conc], conc * 4);
        add("token_ids", token_dtype, vec![packed], packed * tok_w);
        add("positions", "int64", vec![packed, 3], packed * 3 * 8);
        add(
            "page_tables",
            "int32",
            vec![conc, page_cols],
            conc * page_cols * 4,
        );
        add("sample_enabled", "int32", vec![conc], conc * 4);
        add(
            "sampling_grammar_mask",
            "int32",
            vec![conc, 64],
            conc * 64 * 4,
        );
        add("vision_token_indices", "int32", vec![packed], packed * 4);
        add("vision_left_ctx", "int32", vec![packed], packed * 4);
        add("vision_right_ctx", "int32", vec![packed], packed * 4);
        add("vision_feature_slot", "int32", vec![conc], conc * 4);
        add("admission_eos_count", "int32", vec![conc], conc * 4);
        add("prefill_row", "int32", vec![1], 4);
        add("request_pending_token", "int64", vec![conc], conc * 8);
        add("submission_sequence", "int64", vec![1], 8);
        add("frame_index", "int32", vec![1], 4);
        add(
            "completion_records",
            "int64",
            vec![2, conc, 16],
            2 * conc * 16 * 8,
        );

        let input = |name: &str, source: u64, idx: u64, padding: i64| ContractInput {
            name: name.to_string(),
            source,
            indexing: idx,
            value_offset: 0,
            padding,
            tensor: None,
        };
        let contract = GraphContract {
            name: "terminal_packed_prefill4x128".to_string(),
            kind: 14,
            state_rows_per_request: state_cols,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW, 0),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
                input("row_generations", 3, indexing::SUBMISSION_ROW, 0),
                input("live_rows", 4, indexing::SCALAR, 0),
                input("query_lengths", 5, indexing::SUBMISSION_ROW, 0),
                input("token_ids", 7, indexing::PACKED_TOKEN, 0),
                input("positions", 10, indexing::PACKED_TOKEN, 0),
                input("page_tables", 14, indexing::REQUEST_ROW, page_pad),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
                input("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
                input("vision_token_indices", 11, indexing::PACKED_TOKEN, 0),
                input("vision_left_ctx", 12, indexing::PACKED_TOKEN, 0),
                input("vision_right_ctx", 13, indexing::PACKED_TOKEN, 0),
                input("vision_feature_slot", 38, indexing::SCALAR, -1),
                input("admission_eos_count", 27, indexing::SUBMISSION_ROW, 0),
            ],
        };
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".to_string(),
                va: 0x4000_0000,
                size: off + 4096,
                declared: off + 4096,
                storage: "device-0".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            buffers,
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 1,
            concurrency: conc,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            notes: Vec::new(),
            violations: Vec::new(),
        };
        let cache = CacheContract {
            page_tokens: 128,
            page_tables: vec![PageTableView {
                buffer: "page_tables".to_string(),
                page_offset,
            }],
            ..Default::default()
        };
        (contract, plan, cache)
    }

    fn apply_payload(img: &mut BTreeMap<u64, u8>, addr: u64, payload: StagedPayload<'_>) {
        match payload {
            StagedPayload::Bytes(b) => {
                for (i, &byte) in b.iter().enumerate() {
                    img.insert(addr + i as u64, byte);
                }
            }
            StagedPayload::Uniform { byte, len } => {
                for i in 0..len {
                    img.insert(addr + i as u64, byte);
                }
            }
            StagedPayload::LeI32s(vals) => {
                for (k, &v) in vals.iter().enumerate() {
                    for (j, &b) in v.to_le_bytes().iter().enumerate() {
                        img.insert(addr + (k * 4 + j) as u64, b);
                    }
                }
            }
            StagedPayload::LeU32s(vals) => {
                for (k, &v) in vals.iter().enumerate() {
                    for (j, &b) in v.to_le_bytes().iter().enumerate() {
                        img.insert(addr + (k * 4 + j) as u64, b);
                    }
                }
            }
            StagedPayload::LeU32sAsI64(vals) => {
                for (k, &v) in vals.iter().enumerate() {
                    for (j, &b) in u64::from(v).to_le_bytes().iter().enumerate() {
                        img.insert(addr + (k * 8 + j) as u64, b);
                    }
                }
            }
        }
    }

    let sampling = Sampling::default();
    let toks_a: Vec<u32> = (100..132).collect();
    let toks_b: Vec<u32> = (500..548).collect();
    let toks_c: Vec<u32> = (900..916).collect();
    let pages_a = [3i32, 7, 11, 15];
    let pages_b = [20i32, 21, 22];
    let pages_c = [40i32, 41, 42, 43, 44];

    for &(token_dtype, page_pad, page_offset) in
        &[("int64", 0i64, 0u64), ("int32", -1, 1), ("int64", 7, 0)]
    {
        let (contract, plan, cache) =
            build_prefill_fixture(token_dtype, page_pad, page_offset, false);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let sentinel_base = compiled
            .pending_token_sentinel_va()
            .expect("pending_token_sentinel_va resolved");

        // 1. Multi-lane batched packed prefill with permuted slots & mixed sampling.
        let lanes = [
            Lane {
                slot: 9,
                generation: 11,
                consumed: 256,
                pending: -1,
                tokens: &toks_a,
                pages: &pages_a,
                state_slot: 72,
                seed: 1,
                top_k: 0,
                sample: true,
                eos_count: 2,
            },
            Lane {
                slot: 2,
                generation: 12,
                consumed: 0,
                pending: -1,
                tokens: &toks_b,
                pages: &pages_b,
                state_slot: 16,
                seed: 2,
                top_k: 40,
                sample: false,
                eos_count: 0,
            },
            Lane {
                slot: 5,
                generation: 13,
                consumed: 512,
                pending: -1,
                tokens: &toks_c,
                pages: &pages_c,
                state_slot: 40,
                seed: 3,
                top_k: 1,
                sample: true,
                eos_count: 2,
            },
        ];
        let ctx = StageCtx {
            lanes: &lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            slot: 0,
            generation: 1,
            seq: 37,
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
            max_new_tokens: 64,
            eos_ids: &[1, 2],
            eos_count: 2,
            sample: true,
            grammar: None,
        };
        let ref_planned =
            plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
        let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
        for w in &ref_planned.writes {
            let data = w.data.as_deref().unwrap();
            for (i, &b) in data.iter().enumerate() {
                ref_img.insert(w.addr + i as u64, b);
            }
        }
        for l in lanes.iter().filter(|l| l.sample) {
            let va = sentinel_base + (l.slot as u64) * 8;
            for i in 0..8u64 {
                ref_img.insert(va + i, 0xFF);
            }
        }

        let mut scratch = Vec::new();
        let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
        let mut prev_end = 0u64;
        let outcome = compiled
            .stage_direct_packed_prefill_va_ordered(&contract, &ctx, true, &mut scratch, |w| {
                let len = w.payload.byte_len();
                if len == 0 {
                    return Ok::<(), ()>(());
                }
                assert!(
                    w.addr >= prev_end,
                    "packed prefill writes must be ascending & disjoint ({:#x} < {:#x})",
                    w.addr,
                    prev_end
                );
                prev_end = w.addr + len as u64;
                apply_payload(&mut got_img, w.addr, w.payload);
                Ok(())
            })
            .unwrap();
        let DirectStageOutcome::Staged(summary) = outcome else {
            panic!(
                "expected Staged for batched ({token_dtype}, pad={page_pad}, off={page_offset})"
            );
        };
        assert_eq!(summary.total_bytes, ref_planned.total_bytes());
        assert_eq!(got_img, ref_img);

        // 2. Single-request prefill (`lanes = &[]`) when `page_offset == 0`.
        if page_offset == 0 {
            let single_ctx = StageCtx {
                lanes: &[],
                padded_submission_rows: false,
                slot: 4,
                generation: 29,
                seq: 40,
                tokens: &toks_b,
                prompt: &toks_b,
                positions_start: 128,
                consumed: 128,
                snapshot_consumed: 128,
                pages: &pages_c,
                state_slot: 32,
                sample: true,
                ..ctx
            };
            let ref_single =
                plan_graph_skip_resident_masks(&contract, &plan, &single_ctx, 0, SlotMask::EMPTY);
            let mut ref_single_img: BTreeMap<u64, u8> = BTreeMap::new();
            for w in &ref_single.writes {
                let data = w.data.as_deref().unwrap();
                for (i, &b) in data.iter().enumerate() {
                    ref_single_img.insert(w.addr + i as u64, b);
                }
            }
            for i in 0..8u64 {
                ref_single_img.insert(sentinel_base + 4 * 8 + i, 0xFF);
            }

            let mut got_single_img: BTreeMap<u64, u8> = BTreeMap::new();
            let mut prev_end = 0u64;
            let single_out = compiled
                .stage_direct_single_prefill_va_ordered(
                    &contract,
                    &single_ctx,
                    true,
                    &mut scratch,
                    |w| {
                        let len = w.payload.byte_len();
                        if len == 0 {
                            return Ok::<(), ()>(());
                        }
                        assert!(w.addr >= prev_end);
                        prev_end = w.addr + len as u64;
                        apply_payload(&mut got_single_img, w.addr, w.payload);
                        Ok(())
                    },
                )
                .unwrap();
            let DirectStageOutcome::Staged(single_sum) = single_out else {
                panic!("expected Staged for single prefill");
            };
            assert_eq!(single_sum.total_bytes, ref_single.total_bytes());
            assert_eq!(got_single_img, ref_single_img);
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&single_ctx, true),
                Some(single_sum.total_bytes),
                "O(1) direct_single_prefill_bytes_infallibly must match stage_single total_bytes"
            );
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&single_ctx, false),
                Some(single_sum.total_bytes),
                "pending sentinel does not alter report total_bytes"
            );
            // Fail-closed edge cases for direct_single_prefill_bytes_infallibly:
            let mut empty_toks = single_ctx.clone();
            empty_toks.tokens = &[];
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&empty_toks, true),
                None
            );
            let mut neg_slot = single_ctx.clone();
            neg_slot.slot = -1;
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&neg_slot, true),
                None
            );
            let mut oob_slot = single_ctx.clone();
            oob_slot.slot = 10_000;
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&oob_slot, true),
                None
            );
            let mut empty_pages = single_ctx.clone();
            empty_pages.pages = &[];
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&empty_pages, true),
                if compiled.direct_prefill_has_page_table() {
                    None
                } else {
                    Some(single_sum.total_bytes)
                }
            );
            let mask = [u32::MAX; 4];
            let mut with_gram = single_ctx.clone();
            with_gram.grammar = Some((&mask, true));
            assert_eq!(
                compiled.direct_single_prefill_bytes_infallibly(&with_gram, true),
                None
            );

            // The same 512-row buffers can back a smaller, signed 256-row
            // co-execution capture. Do not touch the sink on overflow.
            let mut terminal = contract.clone();
            terminal.name = "coexec_terminal_prefill256".into();
            terminal.pending_token = Some("request_pending_token".into());
            let direct = CompiledGraphStage::compile(&terminal, &plan, Some(&cache));
            let prompt: Vec<u32> = (100..485).collect();
            let mut closing = StageCtx {
                prompt: &prompt,
                tokens: &prompt[128..],
                ..single_ctx
            };
            assert_eq!(
                direct.direct_single_prefill_bytes_infallibly(&closing, true),
                None
            );
            assert_eq!(
                direct
                    .stage_direct_single_prefill_va_ordered::<()>(
                        &terminal,
                        &closing,
                        true,
                        &mut scratch,
                        |_| panic!("oversize terminal launch wrote to the sink"),
                    )
                    .unwrap(),
                DirectStageOutcome::Fallback
            );
            closing.prompt = &prompt[..384];
            closing.tokens = &prompt[128..384];
            let mut image = BTreeMap::new();
            let result = direct
                .stage_direct_single_prefill_va_ordered(
                    &terminal,
                    &closing,
                    true,
                    &mut scratch,
                    |w| {
                        apply_payload(&mut image, w.addr, w.payload);
                        Ok::<(), ()>(())
                    },
                )
                .unwrap();
            let DirectStageOutcome::Staged(summary) = result else {
                panic!("full terminal capture must stage directly");
            };
            let reference =
                plan_graph_skip_resident_masks(&contract, &plan, &closing, 0, SlotMask::EMPTY);
            assert_eq!(summary.total_bytes, reference.total_bytes());
            let mut expected = BTreeMap::new();
            for w in &reference.writes {
                apply_payload(
                    &mut expected,
                    w.addr,
                    StagedPayload::Bytes(w.data.as_deref().unwrap()),
                );
            }
            apply_payload(
                &mut expected,
                sentinel_base + 4 * 8,
                StagedPayload::Uniform { byte: 0xff, len: 8 },
            );
            assert_eq!(image, expected);
        }
    }

    // 3. Overlapping buffer layout must safely return Fallback before
    //    invoking the sink (just like speculative VA-cap validation).
    let (ov_contract, ov_plan, ov_cache) = build_prefill_fixture("int64", 0, 0, true);
    let ov_compiled = CompiledGraphStage::compile(&ov_contract, &ov_plan, Some(&ov_cache));
    let ov_lanes = [Lane {
        slot: 0,
        generation: 1,
        consumed: 0,
        pending: -1,
        tokens: &toks_a,
        pages: &pages_a,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: false,
        eos_count: 0,
    }];
    let ov_ctx = StageCtx {
        lanes: &ov_lanes,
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
        state_slot: 0,
        execution_rows: 8,
        snapshot_slot: 0,
        prefix_slot: 0,
        concurrency: ov_plan.concurrency,
        cache: Some(&ov_cache),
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
    let mut scratch = Vec::new();
    let res = ov_compiled
        .stage_direct_packed_prefill_va_ordered(
            &ov_contract,
            &ov_ctx,
            false,
            &mut scratch,
            |_| -> Result<(), ()> {
                panic!("overlapping prefill must fall back before invoking sink")
            },
        )
        .unwrap();
    assert_eq!(res, DirectStageOutcome::Fallback);
}
