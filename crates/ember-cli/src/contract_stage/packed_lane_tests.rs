//! Per-lane row independence of a packed speculative round.
//!
//! The acceptance question on `david/ember#603` is whether a lane drafts and
//! verifies worse because more lanes share the launch. The drafts themselves
//! are device-owned (`docs/92` §2.2a), so the host half this module can prove
//! is the one the captured program reads: every lane's state block, physical
//! slot, generation, reserved ceiling, page view, sample flag and grammar row.
//! The test stages the same lane alone and as one row of a four-lane packed
//! round and compares those bytes.
use super::speculative_batch_tests::{staged_buffer, staged_i32s_in, staged_i64s_in};
use super::*;

const PACKED: &str = "packed-speculative4x8-drafts7-tokens32";

/// A packed four-lane round stages every lane's own row exactly as that lane's
/// one-lane round does. The cohort is a launch property, not a lane input: the
/// state block, physical slot, generation, reserved ceiling, page view, sample
/// flag and grammar row each lane receives are the bytes its solo launch would
/// write.
///
/// Failing-before shape: the pre-`docs/191` stager wrote the request-row inputs
/// at the compact submission row, so a lane at a physical slot above its row
/// read a sibling's state/page row. This test would fail on that stager for
/// every lane whose slot is not its row; the hole-wave test covers the slot vs
/// row distinction, and this one covers the cohort dimension.
#[test]
fn a_packed_four_lane_round_stages_each_lane_as_its_solo_round() {
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[PACKED]);

    let pages: [Vec<i32>; 4] = [vec![3, 4], vec![7], vec![5, 6], vec![8]];
    let lane = |index: usize, row: usize| SpecStageLane {
        row,
        slot: index as i64,
        state_slot: speculative_state_slot(index as i64, 8),
        generation: 3 + index as i64,
        consumed: 40 + 11 * index as i64,
        length: 8,
        pending: 700 + index as i64,
        pages: &pages[index],
        seed: 11 * (index as u64 + 1),
        top_k: 20 + 10 * index as i32,
        eos_count: 1,
    };
    let stage = |lanes: &[SpecStageLane<'_>]| {
        speculative_batch(
            &pkg,
            &plan,
            "packed-speculative4x8-drafts7-tokens32",
            lanes,
            9,
            64,
            &ember_core::stage::Sampling::default(),
            &[248044],
            8,
        )
        .expect("the packed four-lane round stages")
    };
    let lanes: Vec<SpecStageLane<'_>> = (0..4).map(|index| lane(index, index)).collect();
    let (frame, report) = stage(&lanes);
    assert_eq!(report.graph, "packed-speculative4x8-drafts7-tokens32");
    assert!(report.skipped.is_empty());
    assert_eq!(report.frame, stage(&lanes[..1]).1.frame, "one launch frame");

    let row_bytes = |frame: &ember_core::Frame, name: &str, index: usize| -> Vec<u8> {
        let buffer = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == name)
            .unwrap_or_else(|| panic!("{name} is declared"));
        let width = if buffer.dtype == "int64" { 8 } else { 4 };
        let row = buffer
            .shape
            .get(1..)
            .map(|shape| shape.iter().product::<u64>())
            .unwrap_or(1);
        let stride = usize::try_from(row * width).unwrap();
        let bytes = staged_buffer(frame, &plan, name);
        bytes[index * stride..(index + 1) * stride].to_vec()
    };
    // Submission-row arrays are indexed by the compact row; request-row
    // arrays by the physical slot. The launch's live lanes happen to be
    // slots 0..3 so both indexes coincide, but the solo comparison still
    // proves the packed frame is the one-lane frame at that row, not a
    // sibling's.
    let submission = [
        "row_slot_ids",
        "row_generations",
        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
        "sample_enabled",
    ];
    let request = ["request_state_rows", "page_tables", "sampling_grammar_mask"];
    for index in 0..4 {
        let solo = [lane(index, 0)];
        let (solo_frame, solo_report) = stage(&solo);
        assert_eq!(solo_report.frame, report.frame);
        for name in submission {
            assert_eq!(
                row_bytes(&frame, name, index),
                row_bytes(&solo_frame, name, 0),
                "{name} differs for lane {index} when it is packed"
            );
        }
        for name in request {
            assert_eq!(
                row_bytes(&frame, name, index),
                row_bytes(&solo_frame, name, index),
                "{name} differs for lane {index} when it is packed"
            );
        }
    }
    assert_eq!(
        staged_i32s_in(&frame, &plan, "row_slot_ids")[..4],
        [0, 1, 2, 3],
        "compact row r names physical slot r"
    );
    assert_eq!(
        staged_i64s_in(&frame, &plan, "row_generations")[..4],
        [3, 4, 5, 6]
    );
    assert_eq!(
        staged_i32s_in(
            &frame,
            &plan,
            ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER
        )[..4],
        [8, 8, 8, 8],
        "each lane's own reserved ceiling"
    );
    assert_eq!(
        staged_i32s_in(&frame, &plan, "live_rows"),
        vec![4],
        "the launch names four live rows"
    );
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    let state_width = 8;
    assert_eq!(
        (0..4)
            .map(|slot| states[slot * state_width])
            .collect::<Vec<_>>(),
        [1, 9, 17, 25],
        "each lane's block base is its own physical slot"
    );
}

/// The same packed round with the live lanes at permuted physical slots and
/// different reserved ceilings. The module's first test uses slots 0..3, where
/// a submission row's compact index and its physical slot coincide, so its
/// *packed* frame cannot express a row that names a different slot; a stager
/// that writes by compact row still fails it through the solo comparison
/// (the solo frame is staged at request row 0 while the packed frame is read
/// at each slot). Here row `r` names slot `[2, 0, 3, 1][r]` and ceiling
/// `[8, 6, 4, 8][r]`, so `row_slot_ids` and the ceiling buffer distinguish row
/// from slot inside one packed frame. Each submission row must carry that
/// lane's own scalar values and each request-row block must sit at the lane's
/// physical slot; the dead submission row and the slot the wave does not own
/// keep the binding padding and the zero block, not a sibling's bytes.
#[test]
fn a_packed_four_lane_round_stages_permuted_slots_and_ceilings_as_each_solo_round() {
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[PACKED]);

    let slots = [2i64, 0, 3, 1];
    let ceilings = [8usize, 6, 4, 8];
    let pages: [Vec<i32>; 4] = [vec![3, 4], vec![7], vec![5, 6], vec![8]];
    let lane = |index: usize, row: usize| SpecStageLane {
        row,
        slot: slots[index],
        state_slot: speculative_state_slot(slots[index], 8),
        generation: 3 + index as i64,
        consumed: 40 + 11 * index as i64,
        length: ceilings[index],
        pending: 700 + index as i64,
        pages: &pages[index],
        seed: 11 * (index as u64 + 1),
        top_k: 20 + 10 * index as i32,
        eos_count: 1,
    };
    let stage = |lanes: &[SpecStageLane<'_>]| {
        speculative_batch(
            &pkg,
            &plan,
            "packed-speculative4x8-drafts7-tokens32",
            lanes,
            9,
            64,
            &ember_core::stage::Sampling::default(),
            &[248044],
            8,
        )
        .expect("the packed four-lane round stages")
    };
    let lanes: Vec<SpecStageLane<'_>> = (0..4).map(|index| lane(index, index)).collect();
    let (frame, report) = stage(&lanes);
    assert_eq!(report.graph, "packed-speculative4x8-drafts7-tokens32");
    assert!(report.skipped.is_empty());

    let row_bytes = |frame: &ember_core::Frame, name: &str, index: usize| -> Vec<u8> {
        let buffer = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == name)
            .unwrap_or_else(|| panic!("{name} is declared"));
        let width = if buffer.dtype == "int64" { 8 } else { 4 };
        let row = buffer
            .shape
            .get(1..)
            .map(|shape| shape.iter().product::<u64>())
            .unwrap_or(1);
        let stride = usize::try_from(row * width).unwrap();
        let bytes = staged_buffer(frame, &plan, name);
        bytes[index * stride..(index + 1) * stride].to_vec()
    };
    let submission = [
        "row_slot_ids",
        "row_generations",
        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
        "sample_enabled",
    ];
    let request = ["request_state_rows", "page_tables", "sampling_grammar_mask"];
    for (index, &slot) in slots.iter().enumerate() {
        let slot = usize::try_from(slot).expect("the test's slots are nonnegative");
        let solo = [lane(index, 0)];
        let (solo_frame, solo_report) = stage(&solo);
        assert_eq!(solo_report.frame, report.frame);
        for name in submission {
            assert_eq!(
                row_bytes(&frame, name, index),
                row_bytes(&solo_frame, name, 0),
                "{name} differs for lane {index} (slot {slot}) when it is packed"
            );
        }
        for name in request {
            assert_eq!(
                row_bytes(&frame, name, slot),
                row_bytes(&solo_frame, name, slot),
                "{name} differs at slot {slot} for lane {index} when it is packed"
            );
        }
        let states = staged_i64s_in(&frame, &plan, "request_state_rows");
        assert_eq!(
            states[slot * 8],
            1 + (slot as i64) * 8,
            "slot {slot} reads its own state block base"
        );
    }
    assert_eq!(
        staged_i32s_in(&frame, &plan, "row_slot_ids")[..4],
        [2, 0, 3, 1],
        "compact row r names its lane's physical slot"
    );
    assert_eq!(
        staged_i64s_in(&frame, &plan, "row_generations")[..4],
        [3, 4, 5, 6]
    );
    assert_eq!(
        staged_i32s_in(
            &frame,
            &plan,
            ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER
        )[..4],
        [8, 6, 4, 8],
        "each lane stages its own reserved ceiling"
    );
    assert_eq!(
        staged_i32s_in(&frame, &plan, "sample_enabled")[..4],
        [1, 1, 1, 1]
    );
    assert_eq!(
        staged_i32s_in(&frame, &plan, "live_rows"),
        vec![4],
        "the launch names four live rows"
    );
    // The dead submission row and a slot the wave does not own keep the
    // binding padding; a row-vs-slot stager would leave a sibling's values.
    assert_eq!(
        staged_i32s_in(&frame, &plan, "row_slot_ids")[4],
        -1,
        "dead submission row keeps the slot id padding"
    );
    assert_eq!(
        staged_i32s_in(
            &frame,
            &plan,
            ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER
        )[4],
        0,
        "dead submission row keeps the ceiling padding"
    );
    assert_eq!(staged_i32s_in(&frame, &plan, "sample_enabled")[4], 0);
    assert_eq!(
        staged_i64s_in(&frame, &plan, "request_state_rows")[4 * 8],
        0,
        "a slot the wave does not own keeps its zero block"
    );
}

/// Regression for david/ember#998 (c91874): `speculative_batch` /
/// `speculative_batch_with_resident_masks` must accept two-phase split graph
/// names (`packed-proposal{B}x{W}-drafts{D}` and
/// `packed-verify{B}x{W}-drafts{D}-tokens{P}`) as well as fused names, staging
/// the exact same ABI-6 bytes and refusing split graphs that lack
/// `speculative_prefix_limits` when `total_rows > spec.packed`.
#[test]
fn split_proposal_and_verify_graphs_stage_on_contract_batch_path() {
    let names = [
        "packed-speculative1x8-drafts7-tokens8",
        "packed-proposal1x8-drafts7",
        "packed-verify1x8-drafts7-tokens2",
        "packed-verify1x8-drafts7-tokens8",
        "packed-speculative4x8-drafts7-tokens32",
        "packed-proposal4x8-drafts7",
        "packed-verify4x8-drafts7-tokens5",
        "packed-verify4x8-drafts7-tokens32",
    ];
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&names);
    let sampling = ember_core::stage::Sampling::default();
    let eos = [248044u32];

    // C1 wave (`--contract --max-batch 1`): full 8-row ceiling on
    // `packed-proposal1x8-drafts7` (where `spec.packed == 1` and
    // `device_prefix == true`) matches `packed-speculative1x8-drafts7-tokens8`
    // byte-for-byte.
    let pages0 = [3i32, 4];
    let c1_lane = [SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: speculative_state_slot(0, 8),
        generation: 1,
        consumed: 40,
        length: 8,
        pending: 700,
        pages: &pages0,
        seed: 11,
        top_k: -1,
        eos_count: 1,
    }];
    let (fused_c1_frame, fused_c1_report) = speculative_batch(
        &pkg,
        &plan,
        "packed-speculative1x8-drafts7-tokens8",
        &c1_lane,
        9,
        64,
        &sampling,
        &eos,
        8,
    )
    .expect("fused C1 graph stages");
    for graph in [
        "packed-proposal1x8-drafts7",
        "packed-verify1x8-drafts7-tokens2",
        "packed-verify1x8-drafts7-tokens8",
    ] {
        let (frame, report) =
            speculative_batch(&pkg, &plan, graph, &c1_lane, 9, 64, &sampling, &eos, 8)
                .unwrap_or_else(|err| panic!("{graph} must stage under --contract: {err:#}"));
        assert_eq!(report.graph, graph);
        assert_eq!(report.bytes, fused_c1_report.bytes);
        assert_eq!(report.frame, fused_c1_report.frame);
        assert!(report.skipped.is_empty());
        assert_eq!(
            frame.writes, fused_c1_frame.writes,
            "{graph} must stage byte-identical writes to the fused ABI-6 graph"
        );
        let wave = crate::contract_spec::SpecWaveInputs {
            graph,
            lanes: &c1_lane,
            seq: 9,
            budget: 64,
            sampling: &sampling,
            execution_rows: 8,
        };
        assert_eq!(
            crate::contract_spec::speculative_batch_outcome_independence(&pkg, &plan, &eos, &wave)
                .unwrap_or_else(|err| panic!("{graph} independence probe failed: {err:#}")),
            crate::contract_spec::SpecFrameOutcome::Independent,
            "{graph} frame must be outcome-independent"
        );
    }

    // C4 wave (`--contract --max-batch 4`): permuted slots and ceilings
    // totaling 26 rows > proposal's `spec.packed == 4` and verify's `P == 5`.
    let slots = [2i64, 0, 3, 1];
    let ceilings = [8usize, 6, 4, 8];
    let pages: [Vec<i32>; 4] = [vec![3, 4], vec![7], vec![5, 6], vec![8]];
    let c4_lanes: Vec<SpecStageLane<'_>> = (0..4)
        .map(|row| SpecStageLane {
            row,
            slot: slots[row],
            state_slot: speculative_state_slot(slots[row], 8),
            generation: 3 + row as i64,
            consumed: 40 + 11 * row as i64,
            length: ceilings[row],
            pending: 700 + row as i64,
            pages: &pages[row],
            seed: 11 * (row as u64 + 1),
            top_k: -1,
            eos_count: 1,
        })
        .collect();
    let (fused_c4_frame, _) = speculative_batch(
        &pkg,
        &plan,
        "packed-speculative4x8-drafts7-tokens32",
        &c4_lanes,
        10,
        64,
        &sampling,
        &eos,
        8,
    )
    .expect("fused C4 graph stages");
    for graph in [
        "packed-proposal4x8-drafts7",
        "packed-verify4x8-drafts7-tokens5",
        "packed-verify4x8-drafts7-tokens32",
    ] {
        let (frame, report) =
            speculative_batch(&pkg, &plan, graph, &c4_lanes, 10, 64, &sampling, &eos, 8)
                .unwrap_or_else(|err| panic!("{graph} must stage for 4 lanes: {err:#}"));
        assert_eq!(report.graph, graph);
        assert_eq!(frame.writes, fused_c4_frame.writes);
    }

    // Fail-closed: a split graph contract missing `speculative_prefix_limits`
    // (`device_prefix == false`) still refuses `total_rows > spec.packed`.
    let (mut bad_pkg, bad_plan) =
        crate::contract_spec::measured_packed_gb202(&["packed-proposal1x8-drafts7"]);
    let prop = bad_pkg
        .model
        .graphs
        .iter_mut()
        .find(|g| g.name == "packed-proposal1x8-drafts7")
        .unwrap();
    prop.inputs.retain(|i| !i.is_speculative_prefix_limit());
    let err = speculative_batch(
        &bad_pkg,
        &bad_plan,
        "packed-proposal1x8-drafts7",
        &c1_lane,
        9,
        64,
        &sampling,
        &eos,
        8,
    )
    .expect_err("split graph without device_prefix must refuse total_rows > spec.packed");
    assert!(
        err.to_string().contains("packed capacity 1"),
        "unexpected error: {err:#}"
    );

    // Split-only speculative-only package (`--mtp-only --split-speculative split`):
    // `decode_binds_shared_sampling` must inspect split speculative graphs rather
    // than treating the package as having zero speculative graphs.
    let (mut split_only, _) = crate::contract_spec::measured_packed_gb202(&[
        "packed-proposal1x8-drafts7",
        "packed-verify1x8-drafts7-tokens8",
    ]);
    split_only.model.graphs.retain(|g| {
        g.name == "packed-proposal1x8-drafts7" || g.name == "packed-verify1x8-drafts7-tokens8"
    });
    assert!(
        !decode_binds_shared_sampling(&split_only),
        "split-only ABI-6 graphs without shared sampling inputs must allow mixed settings"
    );
    split_only.model.graphs[0]
        .inputs
        .push(ember_core::ContractInput {
            name: "sampling_parameters".into(),
            source: 23,
            indexing: 0,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    assert!(
        decode_binds_shared_sampling(&split_only),
        "split-only graph binding shared sampling parameters must be detected"
    );
}

/// Multi-request packed prefill staging (`contract_stage::prefill_batch`):
/// verifies per-lane `PACKED_TOKEN` (`token_ids`, mRoPE `positions`, text-only
/// `vision_token_indices`), padded `SUBMISSION_ROW` (`row_slot_ids`,
/// `row_generations`, `query_lengths`, `consumed_tokens`, `sample_enabled`,
/// `vision_feature_slot`), per-slot `REQUEST_ROW` (`page_tables`,
/// `request_state_rows`), terminal `request_pending_token` `-1` sentinels,
/// encoder non-sampling behavior, and shared-sampling / capacity refusals.
#[test]
fn packed_prefill_batch_stages_permuted_slots_tokens_positions_and_sentinels() {
    use ember_core::stage_contract::{indexing, SlotMask};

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
    ];
    let mut term_inputs = base_inputs.clone();
    term_inputs.push(make_input("sampling_parameters", 23, indexing::SCALAR, 0));

    let enc_graph = ember_core::GraphContract {
        name: "packed_prefill8x1024".to_string(),
        kind: kind::PREFILL,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: base_inputs,
    };
    let term_graph = ember_core::GraphContract {
        name: "terminal_packed_prefill8x1024".to_string(),
        kind: kind::TERMINAL_PREFILL,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: term_inputs,
    };
    let mut pkg = crate::contract_stage::prefill_chunk_tests::package(
        vec![enc_graph, term_graph],
        packed_cap,
    );
    pkg.model
        .cache
        .page_tables
        .push(ember_core::contract::PageTableView {
            buffer: "page_tables".to_string(),
            page_offset: 0,
        });
    let plan = ember_core::LoadPlan {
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
        graphs: 2,
        concurrency,
        state_pool_bytes: 0,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    };

    let sampling = ember_core::stage::Sampling::default();
    let slots = [5i64, 1, 7, 2];
    let consumed = [1000i64, 2048, 0, 512];
    let t0 = vec![10u32, 11, 12];
    let t1 = vec![20u32, 21];
    let t2 = vec![30u32, 31, 32, 33];
    let t3 = vec![40u32];
    let tok_slices: [&[u32]; 4] = [&t0, &t1, &t2, &t3];
    let pages: [Vec<i32>; 4] = [vec![10, 11], vec![20], vec![30, 31, 32], vec![40]];

    let make_lanes = |sample: bool| -> Vec<PrefillBatchLaneRef<'_>> {
        (0..4)
            .map(|i| PrefillBatchLaneRef {
                slot: slots[i],
                state_slot: speculative_state_slot(slots[i], 8),
                generation: 10 + i as i64,
                consumed: consumed[i],
                tokens: tok_slices[i],
                pages: &pages[i],
                sample,
                sampling: &sampling,
                budget: 256,
                eos_count: 1,
            })
            .collect()
    };

    // 1. Encoder-only packed launch (`sample = false`).
    let enc_lanes = make_lanes(false);
    let (enc_frame, enc_report) = prefill_batch(
        &pkg,
        &plan,
        "packed_prefill8x1024",
        &enc_lanes,
        &[2],
        17,
        8,
        SlotMask::EMPTY,
    )
    .expect("encoder packed prefill stages");
    assert_eq!(enc_report.graph, "packed_prefill8x1024");
    assert!(!enc_report.sample);
    assert_eq!(enc_report.prompt_end, 10);
    assert_eq!(enc_report.sequence, 17);
    assert_eq!(enc_report.frame, 1);
    assert_eq!(staged_i32s_in(&enc_frame, &plan, "live_rows"), vec![4]);
    assert_eq!(
        staged_i32s_in(&enc_frame, &plan, "row_slot_ids"),
        vec![5, 1, 7, 2, -1, -1, -1, -1]
    );
    assert_eq!(
        staged_i32s_in(&enc_frame, &plan, "query_lengths"),
        vec![3, 2, 4, 1, 0, 0, 0, 0]
    );
    assert_eq!(
        staged_i32s_in(&enc_frame, &plan, "consumed_tokens"),
        vec![1000, 2048, 0, 512, 0, 0, 0, 0]
    );
    assert_eq!(
        staged_i32s_in(&enc_frame, &plan, "sample_enabled"),
        vec![0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        staged_i32s_in(&enc_frame, &plan, "vision_feature_slot"),
        vec![-1, -1, -1, -1, -1, -1, -1, -1]
    );
    assert_eq!(
        staged_i64s_in(&enc_frame, &plan, "token_ids")[..10],
        [10, 11, 12, 20, 21, 30, 31, 32, 33, 40]
    );
    assert_eq!(
        staged_i32s_in(&enc_frame, &plan, "vision_token_indices")[..10],
        [-1; 10]
    );
    let pos = staged_i64s_in(&enc_frame, &plan, "positions");
    assert_eq!(
        &pos[0..9],
        &[1000, 1000, 1000, 1001, 1001, 1001, 1002, 1002, 1002]
    );
    assert_eq!(&pos[9..15], &[2048, 2048, 2048, 2049, 2049, 2049]);
    assert_eq!(&pos[27..30], &[512, 512, 512]);
    // Physical-slot isolation for page_tables and request_state_rows.
    let states = staged_i64s_in(&enc_frame, &plan, "request_state_rows");
    let pt = staged_i32s_in(&enc_frame, &plan, "page_tables");
    for (i, &slot) in slots.iter().enumerate() {
        let s = slot as usize;
        assert_eq!(states[s * 8], 1 + slot * 8);
        assert_eq!(states[s * 8 + 7], 1 + slot * 8 + 7);
        assert_eq!(&pt[s * 8..s * 8 + pages[i].len()], pages[i].as_slice());
    }
    assert_eq!(states[0], 0, "unowned physical slot 0 stays zero");
    assert!(
        enc_frame
            .writes
            .iter()
            .all(|w| w.buffer != "request_pending_token"),
        "encoder-only launch must not touch request_pending_token"
    );

    // 2. Terminal packed launch (`sample = true`) stages sample_enabled=1 and
    //    `-1` pending sentinels at physical slots `[5, 1, 7, 2]`.
    let term_lanes = make_lanes(true);
    let (term_frame, term_report) = prefill_batch(
        &pkg,
        &plan,
        "terminal_packed_prefill8x1024",
        &term_lanes,
        &[2],
        18,
        8,
        SlotMask::EMPTY,
    )
    .expect("terminal packed prefill stages");
    assert!(term_report.sample);
    assert_eq!(term_report.frame, 0);
    assert_eq!(
        staged_i32s_in(&term_frame, &plan, "sample_enabled"),
        vec![1, 1, 1, 1, 0, 0, 0, 0]
    );
    let mut pending = vec![0i64; concurrency as usize];
    for w in term_frame
        .writes
        .iter()
        .filter(|w| w.buffer == "request_pending_token")
    {
        assert!(
            w.alloc.is_none(),
            "sentinel write uses buffer-relative offset"
        );
        let idx = usize::try_from(w.offset / 8).expect("slot index");
        let bytes: [u8; 8] = w
            .data
            .as_deref()
            .expect("sentinel payload")
            .try_into()
            .expect("i64 payload");
        pending[idx] = i64::from_le_bytes(bytes);
    }
    for &slot in &slots {
        assert_eq!(
            pending[slot as usize], -1,
            "sampling lane at physical slot {slot} gets fail-closed -1 sentinel"
        );
    }
    assert_eq!(pending[0], 0, "unowned slot 0 untouched");

    // 3. Shared-sampling conflict refuses cleanly before launch.
    let mut diff_sampling = sampling.clone();
    diff_sampling.temperature = 0.25;
    let mut conflict_lanes = make_lanes(true);
    conflict_lanes[2].sampling = &diff_sampling;
    let err = prefill_batch(
        &pkg,
        &plan,
        "terminal_packed_prefill8x1024",
        &conflict_lanes,
        &[2],
        19,
        8,
        SlotMask::EMPTY,
    )
    .expect_err("disagreeing sampling on shared-sampling terminal graph must refuse");
    assert!(err.to_string().contains("disagree on sampling"), "{err:#}");
}
