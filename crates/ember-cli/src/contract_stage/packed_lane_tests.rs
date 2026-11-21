//! Per-lane row independence of a packed speculative round.
//!
//! The acceptance question is whether a lane drafts and
//! verifies worse because more lanes share the launch. The drafts themselves
//! are device-owned, so the host half this module can prove
//! is the one the captured program reads: every lane's state block, physical
//! slot, generation, reserved ceiling, page view, sample flag and grammar row.
//! The test stages the same lane alone and as one row of a four-lane packed
//! round and compares those bytes.
use super::speculative_batch_tests::{gb202, staged_buffer, staged_i32s_in, staged_i64s_in};
use super::*;

/// A packed four-lane round stages every lane's own row exactly as that lane's
/// one-lane round does. The cohort is a launch property, not a lane input: the
/// state block, physical slot, generation, reserved ceiling, page view, sample
/// flag and grammar row each lane receives are the bytes its solo launch would
/// write.
///
/// Failing-before shape: the pre- stager wrote the request-row inputs
/// at the compact submission row, so a lane at a physical slot above its row
/// read a sibling's state/page row. This test would fail on that stager for
/// every lane whose slot is not its row; the hole-wave test covers the slot vs
/// row distinction, and this one covers the cohort dimension.
#[test]
fn a_packed_four_lane_round_stages_each_lane_as_its_solo_round() {
    let (mut pkg, mut plan) = gb202();
    {
        let spec = pkg
            .model
            .graphs
            .iter_mut()
            .find(|graph| graph.name == "speculative4x4")
            .expect("the measured four-row graph");
        spec.name = "packed-speculative4x8-drafts7-tokens32".to_string();
        spec.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
        let length = spec
            .inputs
            .iter_mut()
            .find(|input| input.name == "query_lengths")
            .expect("the measured shape carries query_lengths");
        length.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
        length.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
        spec.state_rows_per_request = 8;
    }
    pkg.model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    pkg.model.cache.regions = 1;
    let backing = plan
        .allocations
        .first()
        .map(|allocation| allocation.name.clone())
        .expect("the measured plan has a device allocation");
    let capacity = plan.concurrency.max(1);
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        capacity: capacity * 4,
        dtype: "int32".to_string(),
        shape: vec![capacity],
        device: Some(backing),
        offset: Some(0),
        arena_selector: None,
    });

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
    let (mut pkg, mut plan) = gb202();
    {
        let spec = pkg
            .model
            .graphs
            .iter_mut()
            .find(|graph| graph.name == "speculative4x4")
            .expect("the measured four-row graph");
        spec.name = "packed-speculative4x8-drafts7-tokens32".to_string();
        spec.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
        let length = spec
            .inputs
            .iter_mut()
            .find(|input| input.name == "query_lengths")
            .expect("the measured shape carries query_lengths");
        length.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
        length.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
        spec.state_rows_per_request = 8;
    }
    pkg.model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    pkg.model.cache.regions = 1;
    let backing = plan
        .allocations
        .first()
        .map(|allocation| allocation.name.clone())
        .expect("the measured plan has a device allocation");
    let capacity = plan.concurrency.max(1);
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        capacity: capacity * 4,
        dtype: "int32".to_string(),
        shape: vec![capacity],
        device: Some(backing),
        offset: Some(0),
        arena_selector: None,
    });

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
