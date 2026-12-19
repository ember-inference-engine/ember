//! Direct non-scripted staging tests for [`super::prefill_single_rung`].
//!
//! `dp_ep_run_upcast_prefill_rung` short-circuits under `self.scripted` in SIM4
//! harness tests, so this module drives `contract_stage::prefill_single_rung`
//! directly against real `PackageContracts` + `LoadPlan` bindings and verifies
//! byte-for-byte parity with the canonical single-lane `contract_stage::ladder`
//! stager, non-sampling intermediate rungs, and every pre-launch refusal path.
use super::speculative_batch_tests::{staged_buffer, staged_i32s_in, staged_i64s_in};
use super::*;
use ember_core::stage_contract::indexing;

fn upcast_fixture() -> (PackageContracts, LoadPlan) {
    let concurrency = 8u64;
    let packed_cap = 1024u64;
    let page_cols = 8u64;
    let state_cols = 8u64;

    let mut offset = 0u64;
    let mut buffers = Vec::new();
    let mut add_buf = |name: &str, dtype: &str, shape: Vec<u64>| {
        let width: u64 = match dtype {
            "int64" => 8,
            "int32" | "float32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>() * width;
        let cur = offset;
        offset += (cap + 255) & !255;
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
    add_buf("token_ids", "int64", vec![packed_cap]);
    add_buf("positions", "int64", vec![packed_cap, 3]);
    add_buf("vision_token_indices", "int32", vec![packed_cap]);
    add_buf("vision_feature_slot", "int32", vec![concurrency]);
    add_buf("row_slot_ids", "int32", vec![concurrency]);
    add_buf("row_generations", "int64", vec![concurrency]);
    add_buf("query_lengths", "int32", vec![concurrency]);
    add_buf("consumed_tokens", "int32", vec![concurrency]);
    add_buf("sample_enabled", "int32", vec![concurrency]);
    add_buf("live_rows", "int32", vec![1]);
    add_buf("page_tables", "int32", vec![concurrency, page_cols]);
    add_buf("request_state_rows", "int64", vec![concurrency, state_cols]);
    add_buf("request_pending_token", "int64", vec![concurrency]);
    add_buf("frame_index", "int32", vec![1]);
    add_buf("submission_sequence", "int64", vec![1]);
    add_buf("completion_records", "int64", vec![2, concurrency, 16]);
    add_buf("sampling_parameters", "float32", vec![6]);

    let make_input = |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
        name: name.to_string(),
        source,
        indexing: idx,
        value_offset: 0,
        padding,
        tensor: None,
    };
    let base_inputs = vec![
        make_input("token_ids", 7, indexing::PACKED_TOKEN, 0),
        make_input("positions", 10, indexing::PACKED_TOKEN, 0),
        make_input("vision_token_indices", 11, indexing::PACKED_TOKEN, -1),
        make_input("vision_feature_slot", 38, indexing::SUBMISSION_ROW, -1),
        make_input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
        make_input("row_generations", 3, indexing::SUBMISSION_ROW, 0),
        make_input("query_lengths", 5, indexing::SUBMISSION_ROW, 0),
        make_input("consumed_tokens", 19, indexing::SUBMISSION_ROW, 0),
        make_input("sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
        make_input("live_rows", 4, indexing::SCALAR, 0),
        make_input("page_tables", 14, indexing::REQUEST_ROW, -1),
        make_input("request_state_rows", 15, indexing::REQUEST_ROW, 0),
        make_input("frame_index", 1, indexing::SCALAR, 0),
        make_input("submission_sequence", 1, indexing::SCALAR, 0),
    ];
    let mut term_inputs = base_inputs.clone();
    term_inputs.push(make_input("sampling_parameters", 23, indexing::SCALAR, 0));

    let make_graph = |name: &str, gkind: u64, inputs: Vec<ember_core::ContractInput>| {
        ember_core::GraphContract {
            name: name.to_string(),
            kind: gkind,
            state_rows_per_request: state_cols,
            draft_cursor_lag: None,
            pending_token: None,
            inputs,
        }
    };
    let graphs = vec![
        make_graph("prefill128", kind::PREFILL, term_inputs.clone()),
        make_graph("prefill1024", kind::PREFILL, base_inputs.clone()),
        make_graph("terminal_prefill1024", kind::TERMINAL_PREFILL, term_inputs),
        make_graph("decode1", kind::DECODE, base_inputs),
    ];

    let mut pkg = crate::contract_stage::prefill_chunk_tests::package(graphs, packed_cap);
    pkg.model.cache.page_tokens = 128;
    pkg.serving_page_tokens = 128;
    pkg.model
        .cache
        .page_tables
        .push(ember_core::contract::PageTableView {
            buffer: "page_tables".to_string(),
            page_offset: 0,
        });
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![ember_core::plan::Allocation {
            name: "state".to_string(),
            va: 0x1000_0000,
            size: offset,
            declared: offset,
            storage: "state".to_string(),
            extents: 1,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 4,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };
    (pkg, plan)
}

#[test]
fn prefill_single_rung_matches_canonical_ladder_staging_on_upcast_terminal_graph() {
    let (pkg, plan) = upcast_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let slot = 5i64;
    let state_slot = speculative_state_slot(slot, 8);
    let generation = 17i64;
    let consumed = 512usize;
    let rung_tokens = 96usize;
    let prompt: Vec<u32> = (0..(consumed + rung_tokens))
        .map(|i| 100 + i as u32)
        .collect();
    let pages = [10i32, 11, 12, 13, 14];
    let lane = PrefillBatchLaneRef {
        slot,
        state_slot,
        generation,
        consumed: consumed as i64,
        tokens: &prompt[consumed..consumed + rung_tokens],
        pages: &pages,
        sample: true,
        sampling: &sampling,
        budget: 256,
        eos_count: 1,
    };

    let (upcast_frame, upcast_report) = prefill_single_rung(
        &pkg,
        &plan,
        "terminal_prefill1024",
        &lane,
        &prompt,
        &[2],
        1,
        8,
    )
    .expect("up-cast 96-token rung onto terminal_prefill1024 must stage");

    assert_eq!(upcast_report.graph, "terminal_prefill1024");
    assert!(upcast_report.sample);
    assert!(!upcast_report.pending_input);
    assert_eq!(upcast_report.prompt_start, consumed);
    assert_eq!(upcast_report.prompt_end, consumed + rung_tokens);
    assert_eq!(upcast_report.sequence, 1);
    assert_eq!(upcast_report.frame, 1);
    assert!(upcast_report.skipped.is_empty());
    assert!(
        upcast_frame.writes.iter().all(|w| w.launch == 0),
        "single-rung up-cast writes must target launch 0"
    );

    // Compare byte-for-byte against the canonical single-lane `ladder` planner
    // staging the exact same window onto `terminal_prefill1024`.
    let (canon_frame, canon_reports) = ladder(
        &pkg,
        &plan,
        &["terminal_prefill1024"],
        &prompt,
        Some(Resume {
            prefix_len: consumed,
            prefix_slot: 1,
            snapshot_slot: 2,
            generation,
            page_base: 0,
        }),
        256,
        &sampling,
        &[],
        &[Some((consumed, consumed + rung_tokens))],
        Placement {
            slot,
            state_slot,
            execution_rows: 8,
            page_base: 0,
            pages: &pages,
            backed_pages: None,
            feature_slot: -1,
            audio_feature_slot: -1,
            eos_count: Some(1),
        },
    )
    .expect("canonical ladder must stage");
    assert_eq!(canon_reports.len(), 1);
    assert_eq!(upcast_report.frame, canon_reports[0].frame);
    assert_eq!(upcast_report.sequence, canon_reports[0].sequence);
    assert_eq!(upcast_report.prompt_start, canon_reports[0].prompt_start);
    assert_eq!(upcast_report.prompt_end, canon_reports[0].prompt_end);

    for name in [
        "token_ids",
        "positions",
        "vision_token_indices",
        "vision_feature_slot",
        "row_slot_ids",
        "row_generations",
        "query_lengths",
        "consumed_tokens",
        "sample_enabled",
        "live_rows",
        "page_tables",
        "request_state_rows",
        "sampling_parameters",
    ] {
        assert_eq!(
            staged_buffer(&upcast_frame, &plan, name),
            staged_buffer(&canon_frame, &plan, name),
            "staged buffer {name} diverged between prefill_single_rung and canonical ladder"
        );
    }

    assert_eq!(staged_i32s_in(&upcast_frame, &plan, "live_rows"), vec![1]);
    assert_eq!(
        staged_i32s_in(&upcast_frame, &plan, "row_slot_ids")[0],
        slot as i32
    );
    assert_eq!(
        staged_i64s_in(&upcast_frame, &plan, "row_generations")[0],
        generation
    );
    assert_eq!(
        staged_i32s_in(&upcast_frame, &plan, "query_lengths")[0],
        rung_tokens as i32
    );
    assert_eq!(
        staged_i32s_in(&upcast_frame, &plan, "consumed_tokens")[0],
        consumed as i32
    );
    assert_eq!(staged_i32s_in(&upcast_frame, &plan, "sample_enabled")[0], 1);
    let tok_ids = staged_i64s_in(&upcast_frame, &plan, "token_ids");
    assert_eq!(tok_ids[0], i64::from(prompt[consumed]));
    assert_eq!(
        tok_ids[rung_tokens - 1],
        i64::from(prompt[consumed + rung_tokens - 1])
    );

    // Fail-closed `-1` sampler sentinel is written at physical `slot = 5`.
    let sentinels: Vec<_> = upcast_frame
        .writes
        .iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert_eq!(sentinels.len(), 1);
    assert_eq!(sentinels[0].offset, (slot as u64) * 8);
    assert_eq!(
        i64::from_le_bytes(
            sentinels[0]
                .data
                .as_deref()
                .expect("sentinel payload")
                .try_into()
                .expect("8-byte i64"),
        ),
        -1
    );
}

#[test]
fn prefill_single_rung_non_sampling_omits_pending_sentinel() {
    let (pkg, plan) = upcast_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let prompt: Vec<u32> = (0..128).map(|i| 50 + i).collect();
    let pages = [4i32, 5];
    let lane = PrefillBatchLaneRef {
        slot: 2,
        state_slot: speculative_state_slot(2, 8),
        generation: 9,
        consumed: 0,
        tokens: &prompt,
        pages: &pages,
        sample: false,
        sampling: &sampling,
        budget: 64,
        eos_count: 1,
    };

    let (frame, report) =
        prefill_single_rung(&pkg, &plan, "prefill1024", &lane, &prompt, &[2], 4, 8)
            .expect("encoder-only up-cast rung must stage");

    assert!(!report.sample);
    assert_eq!(report.prompt_start, 0);
    assert_eq!(report.prompt_end, 128);
    assert_eq!(report.sequence, 4);
    assert_eq!(report.frame, 0);
    assert_eq!(staged_i32s_in(&frame, &plan, "sample_enabled")[0], 0);
    assert!(
        frame
            .writes
            .iter()
            .all(|w| w.buffer != "request_pending_token"),
        "non-sampling up-cast rung must not write request_pending_token"
    );
}

#[test]
fn prefill_single_rung_refuses_invalid_inputs_and_capacity_overflow() {
    let (pkg, plan) = upcast_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let prompt: Vec<u32> = (0..1025).map(|i| 10 + i).collect();
    let pages = [1i32, 2, 3, 4, 5, 6, 7, 8];
    let base_lane = PrefillBatchLaneRef {
        slot: 1,
        state_slot: speculative_state_slot(1, 8),
        generation: 3,
        consumed: 0,
        tokens: &prompt[..64],
        pages: &pages,
        sample: true,
        sampling: &sampling,
        budget: 64,
        eos_count: 1,
    };

    // 1. Unknown graph name.
    let err = prefill_single_rung(
        &pkg,
        &plan,
        "terminal_prefill4096",
        &base_lane,
        &prompt[..64],
        &[2],
        1,
        8,
    )
    .expect_err("unknown graph must refuse");
    assert!(err.to_string().contains("no graph named"), "{err:#}");

    // 2. Non-prefill graph kind.
    let err = prefill_single_rung(
        &pkg,
        &plan,
        "decode1",
        &base_lane,
        &prompt[..64],
        &[2],
        1,
        8,
    )
    .expect_err("non-prefill graph must refuse");
    assert!(
        err.to_string()
            .contains("expected a prefill graph contract"),
        "{err:#}"
    );

    // 3. Zero-token rung.
    let empty_lane = PrefillBatchLaneRef {
        tokens: &[],
        ..base_lane
    };
    let err = prefill_single_rung(
        &pkg,
        &plan,
        "terminal_prefill1024",
        &empty_lane,
        &prompt[..64],
        &[2],
        1,
        8,
    )
    .expect_err("zero-token rung must refuse");
    assert!(err.to_string().contains("zero tokens"), "{err:#}");

    // 4. Token count exceeding target graph's packed capacity (1025 > 1024).
    let oversized_lane = PrefillBatchLaneRef {
        tokens: &prompt[..1025],
        ..base_lane
    };
    let err = prefill_single_rung(
        &pkg,
        &plan,
        "terminal_prefill1024",
        &oversized_lane,
        &prompt,
        &[2],
        1,
        8,
    )
    .expect_err("oversized rung must refuse pre-launch");
    assert!(!err.to_string().is_empty(), "{err:#}");

    // 5. Missing required PACKED_TOKEN buffer refuses cleanly instead of partial staging.
    let mut missing_plan = plan.clone();
    missing_plan.buffers.retain(|b| b.name != "token_ids");
    let err = prefill_single_rung(
        &pkg,
        &missing_plan,
        "terminal_prefill1024",
        &base_lane,
        &prompt[..64],
        &[2],
        1,
        8,
    )
    .expect_err("missing required token_ids buffer must refuse");
    assert!(err.to_string().contains("could not be staged"), "{err:#}");
}
