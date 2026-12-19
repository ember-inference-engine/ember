//! The wave- and ABI-6 staging tests, moved out of `speculative_batch_tests.rs` unchanged.
use super::*;

/// A pooled/legacy lane's page list is not contiguous. The wave stages the
/// ids in order in that lane's own row, and the draft view applies only its
/// declared page offset; it must not synthesize `base + i` or reuse lane
/// 0's row. Snapshot rows are not page ids: a lane can own a scratch row
/// while its KV pages are the lease's non-contiguous ids.
#[test]
fn non_contiguous_pages_stage_in_order_per_lane() {
    let (pkg, plan) = gb202();
    let pa = [9i32, 2, 14];
    let pb = [5i32, 11];
    let lanes = [
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 19,
            generation: 3,
            consumed: 40,
            length: 2,
            pending: 700,
            pages: &pa,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
        SpecStageLane {
            row: 1,
            slot: 1,
            state_slot: 21,
            generation: 7,
            consumed: 12,
            length: 3,
            pending: 901,
            pages: &pb,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
    ];
    let (frame, _report) = speculative_batch(
        &pkg,
        &plan,
        "speculative2x4",
        &lanes,
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    )
    .expect("the measured package stages a two-lane wave");
    let page_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "page_tables")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("page_tables is [lanes, pages]") as usize;
    let pages = staged_i32s_in(&frame, &plan, "page_tables");
    assert_eq!(&pages[..3], &[9, 2, 14], "lane 0 keeps its own order");
    assert_eq!(
        pages[page_row - 1],
        0,
        "lane 0's row tail is untouched past its three pages"
    );
    assert_eq!(pages[page_row], 5, "lane 1's row starts after lane 0's row");
    assert_eq!(
        &pages[page_row..page_row + 2],
        &[5, 11],
        "lane 1's row is not lane 0's"
    );
    assert_eq!(pages[page_row + 2], 0, "lane 1's row tail is untouched");
    let draft_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "draft_page_tables")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("draft_page_tables is [lanes, pages]") as usize;
    let drafts = staged_i32s_in(&frame, &plan, "draft_page_tables");
    // The draft view skips the source's first page (page_offset = 1) and
    // writes the remainder at column 0; the tail stays untouched.
    assert_eq!(&drafts[..2], &[2, 14]);
    assert_eq!(drafts[draft_row - 1], 0, "lane 0's row tail is untouched");
    assert_eq!(drafts[draft_row], 11);
    assert_eq!(drafts[draft_row + 1], 0, "lane 1's row tail is untouched");
    let state_row_width = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "request_state_rows")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("request_state_rows is [lanes, row]") as usize;
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(states[0], 19, "lane 0's scratch/state row is not compacted");
    assert_eq!(states[state_row_width], 21);
}

#[test]
fn a_lane_outside_the_captured_rows_is_refused_before_staging() {
    let (pkg, plan) = gb202();
    let pages = [1i32];
    let lanes = [
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 3,
            consumed: 4,
            length: 1,
            pending: 2,
            pages: &pages,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
        SpecStageLane {
            row: 1,
            slot: 1,
            state_slot: 2,
            generation: 4,
            consumed: 5,
            length: 1,
            pending: 3,
            pages: &pages,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
    ];
    let err = match speculative_batch(
        &pkg,
        &plan,
        "speculative1x1",
        &lanes,
        9,
        4,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    ) {
        Ok(_) => panic!("one captured row cannot verify two lanes"),
        Err(err) => err,
    };
    assert!(format!("{err}").contains("captures 1 request row"), "{err}");
}

/// Upstream ABI 6's packed form stages immutable ceilings, not exact query
/// lengths: the captured program allocates within `P`. Here two lanes each
/// reserve the full four-row ceiling for a five-row graph, so the host
/// values sum to eight; the launch is still legal and the graph receives
/// the ceilings in its own int32 submission row.
#[test]
fn a_device_prefix_wave_stages_ceilings_above_the_packed_budget() {
    let (mut pkg, mut plan) = gb202();
    let contract = pkg
        .model
        .graphs
        .iter_mut()
        .find(|graph| graph.name == "speculative2x4")
        .expect("the measured two-lane graph");
    contract.name = "packed-speculative2x4-drafts3-tokens5".to_string();
    for input in &mut contract.inputs {
        if input.name == "query_lengths" {
            input.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
            input.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
        }
    }
    let backing = plan
        .allocations
        .first()
        .map(|allocation| allocation.name.clone())
        .expect("the measured plan has a device allocation");
    let prefix_capacity = plan.concurrency.max(1);
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        capacity: prefix_capacity * 4,
        dtype: "int32".to_string(),
        shape: vec![prefix_capacity],
        device: Some(backing),
        offset: Some(0),
        arena_selector: None,
    });
    let pa = [3i32, 4];
    let pb = [7i32];
    let lanes = [
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 3,
            consumed: 40,
            length: 4,
            pending: 700,
            pages: &pa,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
        SpecStageLane {
            row: 1,
            slot: 1,
            state_slot: 5,
            generation: 7,
            consumed: 12,
            length: 4,
            pending: 901,
            pages: &pb,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
    ];
    let (frame, report) = speculative_batch(
        &pkg,
        &plan,
        "packed-speculative2x4-drafts3-tokens5",
        &lanes,
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    )
    .expect("device prefix ceilings may sum above the captured capacity");
    assert!(report.skipped.is_empty());
    let write = frame
        .writes
        .iter()
        .find(|write| write.buffer == ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)
        .expect("the ceiling row is staged");
    let values: Vec<i32> = write
        .data
        .as_ref()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(&values[..2], &[4, 4]);
    assert!(
        values[2..].iter().all(|value| *value == 0),
        "the submission array's dead tail carries binding.padding (0)"
    );
    assert!(
        frame
            .writes
            .iter()
            .all(|write| write.buffer != "query_lengths"),
        "the device-allocated form stages no exact query lengths"
    );
}

/// The single-request round uses the non-batched value path; it must stage
/// the same int32 ceiling row rather than falling into audio staging.
#[test]
fn a_device_prefix_round_stages_the_single_request_ceiling() {
    let (mut pkg, mut plan) = gb202();
    let contract = pkg
        .model
        .graphs
        .iter_mut()
        .find(|graph| graph.name == "speculative2x4")
        .expect("the measured two-lane graph");
    for input in &mut contract.inputs {
        if input.name == "query_lengths" {
            input.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
            input.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
        }
    }
    let backing = plan
        .allocations
        .first()
        .map(|allocation| allocation.name.clone())
        .expect("the measured plan has a device allocation");
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        // The single-request path stages one submission row per configured
        // request slot, matching `query_lengths`; the buffer is sized for
        // that extent, not for the graph's captured batch.
        capacity: plan.concurrency.max(1) * 4,
        dtype: "int32".to_string(),
        shape: vec![plan.concurrency.max(1)],
        device: Some(backing),
        offset: Some(0),
        arena_selector: None,
    });
    let pages = [3i32, 4];
    let (frame, report) = speculative_round(
        &pkg,
        &plan,
        "speculative2x4",
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 3,
            consumed: 40,
            length: 4,
            pending: 700,
            pages: &pages,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        },
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    )
    .expect("the single round stages");
    assert!(report.skipped.is_empty());
    let write = frame
        .writes
        .iter()
        .find(|write| write.buffer == ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)
        .expect("the single ceiling is staged");
    let values: Vec<i32> = write
        .data
        .as_ref()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(values.len(), plan.concurrency.max(1) as usize);
    assert_eq!(values[0], 4);
    assert!(frame
        .writes
        .iter()
        .all(|write| write.buffer != "query_lengths"));
}

/// The DSV41 decode family is an eight-input `speculative{B}x1` graph with
/// no draft view and no copy rows. For a width-one round it must stage the
/// same row, page, length, sample and grammar words as the dense `decode1`
/// graph for the same lane: that is the CPU half of the "same token as the
/// dense path" check. The captured CUDA graph itself needs a GPU.
#[test]
fn eight_input_continuation_stages_the_same_words_as_dense_decode() {
    let (mut pkg, plan) = gb202();
    {
        let spec = pkg
            .model
            .graphs
            .iter_mut()
            .find(|graph| graph.name == "speculative1x1")
            .expect("the measured width-one graph");
        spec.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
    }
    pkg.model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    pkg.model.cache.regions = 1;

    let pages = [3i32, 4];
    let (spec, spec_report) = speculative_batch(
        &pkg,
        &plan,
        "speculative1x1",
        &[SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 3,
            consumed: 40,
            length: 1,
            pending: 700,
            pages: &pages,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        }],
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    )
    .expect("the eight-input round stages");
    assert!(spec_report.skipped.is_empty());

    let (dense, dense_report) = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[BatchLane {
            slot: 0,
            state_slot: 1,
            generation: 3,
            consumed: 40,
            pending: 700,
            tokens: vec![700],
            pages: pages.to_vec(),
            sampling: ember_core::stage::Sampling::default(),
            budget: 16,
        }],
        &ember_core::stage::Sampling::default(),
        16,
        &[248044],
        9,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the dense decode stages");
    assert_eq!(spec_report.frame, dense_report.frame);
    for name in [
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    ] {
        let write_data = |frame: &ember_core::Frame| -> Vec<u8> {
            frame
                .writes
                .iter()
                .find(|write| write.buffer == name)
                .and_then(|write| write.data.clone())
                .unwrap_or_else(|| panic!("{name} is staged"))
        };
        let spec_bytes = write_data(&spec);
        let dense_bytes = write_data(&dense);
        let common = spec_bytes.len().min(dense_bytes.len());
        assert_eq!(
            &spec_bytes[..common],
            &dense_bytes[..common],
            "{name} differs between the speculative continuation and dense decode"
        );
    }
    // The continuation pads every submission array to the request
    // capacity; the dense single-row launch stages one live row. The live
    // prefix is equal, and the tail is the reference's binding.padding.
    let slots = staged_i32s_in(&spec, &plan, "row_slot_ids");
    assert_eq!(slots[0], 0);
    assert!(
        slots[1..].iter().all(|slot| *slot == -1),
        "the dead submission rows carry -1, not a sibling's slot"
    );
    assert!(spec
        .writes
        .iter()
        .all(|write| write.buffer != "draft_page_tables"));
    assert!(spec
        .writes
        .iter()
        .all(|write| !write.buffer.starts_with("copy_")));
}

/// CPU receipt for the per-round host staging: the same eight-input
/// `speculative1x1` frame staged for two consecutive submission sequences
/// copies only the bytes that changed. Before the stager every write was
/// copied every round; after it the static state/page/length/mask words
/// are written once and a steady round copies the 12-byte reserved pair.
///
/// Run with `--nocapture` for the two lines the PR quotes:
/// `cargo test -p ember-cli --bin ember a_speculative_round_stages_only_its_changed_frame_bytes -- --nocapture`.
#[test]
fn a_speculative_round_stages_only_its_changed_frame_bytes() {
    let (mut pkg, plan) = gb202();
    {
        let spec = pkg
            .model
            .graphs
            .iter_mut()
            .find(|graph| graph.name == "speculative1x1")
            .expect("the measured width-one graph");
        spec.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
    }
    pkg.model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    pkg.model.cache.regions = 1;

    let pages = [3i32, 4];
    let stage = |seq: i64| {
        let (frame, report) = speculative_round(
            &pkg,
            &plan,
            "speculative1x1",
            SpecStageLane {
                row: 0,
                slot: 0,
                state_slot: 1,
                generation: 3,
                consumed: 40,
                length: 1,
                pending: 700,
                pages: &pages,
                seed: 0,
                top_k: 20,
                eos_count: 1,
            },
            seq,
            16,
            &ember_core::stage::Sampling::default(),
            &[248044],
            1,
        )
        .expect("the eight-input round stages");
        assert!(report.skipped.is_empty());
        frame.writes
    };
    let first = stage(9);
    let second = stage(10);

    let mut stager = crate::mtp_batch::RoundStager::new();
    let mut round = |writes: &[ember_core::FrameWrite]| {
        stager.begin_round();
        let mut copied = 0usize;
        for (index, write) in writes.iter().enumerate() {
            // The stager is keyed by device address; write order is the
            // contract's order, so the index is a stable test address.
            let va = index as u64;
            let changed = match write.data.as_deref() {
                Some(data) => stager.changed(va, data),
                None => stager.changed_zero(va, write.len),
            };
            if changed {
                copied += 1;
            }
        }
        stager.end_round();
        (copied, stager.bytes, stager.skipped, stager.skipped_bytes)
    };
    let before = round(&first);
    let after = round(&second);
    for write in &first {
        println!(
            "[bench] write {} {} B data={}",
            write.buffer,
            write.len,
            write.data.is_some()
        );
    }
    println!(
        "[bench] round 1 writes={} copies={} bytes={} | round 2 writes={} copies={} \
         bytes={} skipped={} skipped_bytes={}",
        first.len(),
        before.0,
        before.1,
        second.len(),
        after.0,
        after.1,
        after.2,
        after.3
    );
    assert_eq!(
        before.0,
        first.len(),
        "the first round copies every staged write"
    );
    assert!(
        after.0 <= 2,
        "a steady round copies only submission_sequence and frame_index, got {}",
        after.0
    );
    assert!(
        after.1 <= 12,
        "a steady round stages at most 12 B, got {}",
        after.1
    );
    assert!(after.2 >= first.len() - 2, "the static writes were skipped");
}

/// Flare's ABI-6 state layout at two lanes: a request occupies eight
/// contiguous state rows starting at `1 + slot * 8`, and the full eight
/// columns are staged at the lane's request row. The block for lane 1
/// begins at row 9, not row 2, so siblings never share state.
#[test]
fn abi6_two_lane_wave_stages_the_eight_row_blocks_at_the_flare_stride() {
    let (mut pkg, plan) = gb202();
    {
        let spec = pkg
            .model
            .graphs
            .iter_mut()
            .find(|graph| graph.name == "speculative2x1")
            .expect("the measured two-row graph");
        spec.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
        spec.state_rows_per_request = 8;
    }
    // The block is the catalogue's, not a number the test hands the stager:
    // `usable_contract` must accept the eight-row ABI-6 declaration and the
    // catalogue-wide maximum must be what the launch stages.
    let catalog = match crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model) {
        crate::mtp_serve::PackageEligibility::Eligible(catalog) => catalog,
        other => panic!("the modified ABI-6 catalogue must be eligible: {other:?}"),
    };
    assert!(catalog.abi6());
    let named = catalog
        .graphs()
        .iter()
        .find(|graph| graph.name == "speculative2x1")
        .expect("the measured two-row graph");
    let execution_rows = catalog.execution_rows_for(named);
    assert_eq!(execution_rows, 8);
    assert_eq!(catalog.execution_rows(), 8);

    assert_eq!(speculative_state_slot(0, 8), 1);
    assert_eq!(speculative_state_slot(1, 8), 9);
    assert_eq!(speculative_state_slot(31, 8), 249);

    let lane0_pages = [3i32, 4];
    let lane1_pages = [5i32, 6];
    let (frame, report) = speculative_batch(
        &pkg,
        &plan,
        "speculative2x1",
        &[
            SpecStageLane {
                row: 0,
                slot: 0,
                state_slot: speculative_state_slot(0, execution_rows),
                generation: 3,
                consumed: 40,
                length: 1,
                pending: 700,
                pages: &lane0_pages,
                seed: 0,
                top_k: 20,
                eos_count: 1,
            },
            SpecStageLane {
                row: 1,
                slot: 1,
                state_slot: speculative_state_slot(1, execution_rows),
                generation: 4,
                consumed: 41,
                length: 1,
                pending: 701,
                pages: &lane1_pages,
                seed: 0,
                top_k: 20,
                eos_count: 1,
            },
        ],
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        execution_rows,
    )
    .expect("the two-lane ABI-6 wave stages");
    assert!(report.skipped.is_empty());
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(
        &states[..16],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "lane 0 owns rows 1..8 and lane 1 owns 9..16"
    );
    assert!(
        states[..16]
            .windows(8)
            .all(|block| block.iter().all(|row| *row != 0)),
        "every column of the execution block is staged"
    );
}

/// recipes #48 appends the four Helios copy-proposal rows to every packed
/// DSpark graph. Accepting the 12-input shape must not move a byte of the
/// eight ABI-6 forward inputs, and every submitted lane must receive its own
/// "no proposals" row at its physical slot (`-1` ids and expected consumed,
/// `0` count and generation). A lane whose slot is not its compact row must
/// not receive a sibling's row.
#[test]
fn a_twelve_input_copy_wave_stages_no_proposals_in_every_lane() {
    fn build(copy: bool) -> (PackageContracts, LoadPlan) {
        let (mut pkg, mut plan) = gb202();
        {
            let spec = pkg
                .model
                .graphs
                .iter_mut()
                .find(|graph| graph.name == "speculative2x1")
                .expect("the measured two-row graph");
            spec.name = "packed-speculative2x8-drafts7-tokens16".to_string();
            // The eight ABI-6 forward bindings: six request rows, one target
            // page view and the device prefix row.
            spec.inputs.retain(|input| {
                matches!(input.source, 15 | 2 | 3 | 4 | 6 | 29)
                    || (input.source == 14 && input.name == "page_tables")
            });
            spec.inputs.push(ember_core::contract::ContractInput {
                name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
                source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
            if copy {
                for (name, source) in [
                    ("copy_token_ids", 31u64),
                    ("copy_token_count", 32),
                    ("copy_expected_consumed", 33),
                    ("copy_generation", 34),
                ] {
                    spec.inputs.push(ember_core::contract::ContractInput {
                        name: name.to_string(),
                        source,
                        indexing: 3,
                        value_offset: 0,
                        padding: 0,
                        tensor: None,
                    });
                }
            }
            spec.state_rows_per_request = 8;
        }
        // Keep the measured cache as it is: the package's other graphs are the
        // ABI-4 fifteen-input operation and still bind the draft view. The
        // modified graph declares only the target view, so it does not use it.
        // The measured ABI-4 plan already carries the four copy buffers; the
        // 12-input graph reuses them. The prefix-limit row is the ABI-6
        // addition, added the way `packed_lane_tests` adds it.
        let backing = plan
            .allocations
            .first()
            .map(|allocation| allocation.name.clone())
            .expect("the measured plan has a device allocation");
        let slots = plan.concurrency.max(1);
        if !plan
            .buffers
            .iter()
            .any(|buffer| buffer.name == ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)
        {
            plan.buffers.push(ember_core::plan::BufferBinding {
                name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
                capacity: slots * 4,
                dtype: "int32".to_string(),
                shape: vec![slots],
                device: Some(backing),
                offset: Some(0),
                arena_selector: None,
            });
        }
        (pkg, plan)
    }

    let (pkg8, plan8) = build(false);
    let (pkg12, plan12) = build(true);
    for (pkg, _plan) in [(&pkg8, &plan8), (&pkg12, &plan12)] {
        let catalog = match crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model) {
            crate::mtp_serve::PackageEligibility::Eligible(catalog) => catalog,
            other => panic!("the ABI-6 copy catalogue must be eligible: {other:?}"),
        };
        assert!(catalog.abi6());
        assert_eq!(catalog.execution_rows(), 8);
    }

    // Slots 0 and 2: lane 1's compact row (1) is not its physical slot (2),
    // so a stager that writes copy rows by submission row puts the wrong
    // lane's bytes there.
    let pages: [Vec<i32>; 2] = [vec![3, 4], vec![5, 6]];
    let lanes: Vec<SpecStageLane<'_>> = [0usize, 2]
        .iter()
        .enumerate()
        .map(|(row, &slot)| SpecStageLane {
            row,
            slot: slot as i64,
            state_slot: speculative_state_slot(slot as i64, 8),
            generation: 3 + slot as i64,
            consumed: 40 + 11 * slot as i64,
            length: 8,
            pending: 700 + slot as i64,
            pages: &pages[row],
            seed: 11 * (slot as u64 + 1),
            top_k: 20 + 10 * slot as i32,
            eos_count: 1,
        })
        .collect();
    let stage = |pkg: &PackageContracts, plan: &LoadPlan| {
        speculative_batch(
            pkg,
            plan,
            "packed-speculative2x8-drafts7-tokens16",
            &lanes,
            9,
            64,
            &ember_core::stage::Sampling::default(),
            &[248044],
            8,
        )
        .expect("the packed copy wave stages")
    };
    let (frame8, report8) = stage(&pkg8, &plan8);
    let (frame12, report12) = stage(&pkg12, &plan12);
    assert!(report8.skipped.is_empty());
    assert!(report12.skipped.is_empty());
    assert_eq!(report8.frame, report12.frame);

    // The eight forward inputs are byte-identical with and without the copy
    // rows.
    for name in [
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
    ] {
        assert_eq!(
            staged_buffer(&frame12, &plan12, name),
            staged_buffer(&frame8, &plan8, name),
            "{name} differs between an eight- and a twelve-input packed round"
        );
    }
    assert!(frame8
        .writes
        .iter()
        .all(|write| !write.buffer.starts_with("copy_")));

    let copy_row =
        |frame: &ember_core::Frame, plan: &LoadPlan, name: &str, slot: usize| -> Vec<i64> {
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
                .unwrap_or(1)
                .max(1);
            let stride = usize::try_from(row * width).expect("a row stride");
            let bytes = staged_buffer(frame, plan, name);
            let row_bytes = &bytes[slot * stride..(slot + 1) * stride];
            if width == 8 {
                row_bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| i64::from_le_bytes(*chunk))
                    .collect()
            } else {
                row_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| i64::from(i32::from_le_bytes(*chunk)))
                    .collect()
            }
        };

    // Every submitted lane's own row is a "no proposals" row.
    for slot in [0usize, 2] {
        assert!(
            copy_row(&frame12, &plan12, "copy_token_ids", slot)
                .iter()
                .all(|value| *value == -1),
            "lane {slot} stages -1 copy ids"
        );
        assert!(
            copy_row(&frame12, &plan12, "copy_expected_consumed", slot)
                .iter()
                .all(|value| *value == -1),
            "lane {slot} stages -1 expected consumption"
        );
        assert!(
            copy_row(&frame12, &plan12, "copy_token_count", slot)
                .iter()
                .all(|value| *value == 0),
            "lane {slot} stages a zero copy count"
        );
        assert!(
            copy_row(&frame12, &plan12, "copy_generation", slot)
                .iter()
                .all(|value| *value == 0),
            "lane {slot} stages generation zero"
        );
    }
    // Slot 1 was not submitted; its rows keep the previous bytes (zero in
    // this frame), not lane 1's no-proposal row.
    for slot in [1usize, 3] {
        assert!(
            copy_row(&frame12, &plan12, "copy_token_ids", slot)
                .iter()
                .all(|value| *value == 0),
            "unsubmitted slot {slot} was not written by this wave"
        );
    }
    // One write per copy row per submitted lane.
    for name in [
        "copy_token_ids",
        "copy_token_count",
        "copy_expected_consumed",
        "copy_generation",
    ] {
        assert_eq!(
            frame12
                .writes
                .iter()
                .filter(|write| write.buffer == name)
                .count(),
            2,
            "{name} is staged once per submitted lane"
        );
    }
}

/// Flare applies the catalogue's execution block to **every**
/// `LiveStateRows` binding, including the prefill that establishes a lane.
/// A one-column prefill block writes only column 0 and leaves the
/// speculative rows its own round reads unwritten; this test pins the
/// eight-column block and the unchanged dense/ABI-4 row.
#[test]
fn abi6_prefill_stages_the_eight_column_block() {
    let (pkg, plan) = gb202();
    let ids = [7u32, 8, 9, 10];
    let windows = [Some((0, ids.len()))];
    let (frame, reports) = ladder(
        &pkg,
        &plan,
        &["prefill256"],
        &ids,
        None,
        16,
        &ember_core::stage::Sampling::default(),
        &[],
        &windows,
        Placement {
            slot: 1,
            state_slot: speculative_state_slot(1, 8),
            execution_rows: 8,
            ..Placement::default()
        },
    )
    .expect("the ABI-6 prefill builds");
    assert_eq!(reports.len(), 1);
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(
        &states[8..16],
        &[9, 10, 11, 12, 13, 14, 15, 16],
        "the prefill stages lane 1's full block at 9..=16"
    );

    let (dense, _) = ladder(
        &pkg,
        &plan,
        &["prefill256"],
        &ids,
        None,
        16,
        &ember_core::stage::Sampling::default(),
        &[],
        &windows,
        Placement {
            slot: 1,
            state_slot: speculative_state_slot(1, 1),
            ..Placement::default()
        },
    )
    .expect("the dense prefill builds");
    let dense_states = staged_i64s_in(&dense, &plan, "request_state_rows");
    assert_eq!(
        &dense_states[8..16],
        &[2, 0, 0, 0, 0, 0, 0, 0],
        "the dense/ABI-4 path keeps the one-column block"
    );
}

/// A restore launch for an MTP lane stages the **block base** row, not the
/// dense `1 + slot` row: the speculative rounds read rows 1..E of that
/// block, and the publisher-resume ladder writes the entry's state there.
#[test]
fn abi6_restore_stages_the_speculative_block_base() {
    let (pkg, plan) = gb202();
    let restore =
        smallest_twin(&pkg.model.graphs, kind::RESTORE).expect("gb202 declares a restore graph");
    let resume = Resume {
        prefix_len: 128,
        prefix_slot: 7,
        snapshot_slot: 9,
        generation: 5,
        page_base: 3,
    };
    let (frame, reports) = ladder(
        &pkg,
        &plan,
        &[restore.as_str()],
        &[7u32; 4],
        Some(resume),
        16,
        &ember_core::stage::Sampling::default(),
        &[],
        &[None],
        Placement {
            slot: 1,
            state_slot: speculative_state_slot(1, 8),
            execution_rows: 8,
            pages: &[3, 4],
            backed_pages: Some(64),
            ..Placement::default()
        },
    )
    .expect("the ABI-6 restore stages");
    assert_eq!(reports.len(), 1);
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(
        &states[8..16],
        &[9, 10, 11, 12, 13, 14, 15, 16],
        "the restore destination is lane 1's block base at row 9"
    );
}

/// Review 373, the staged half: a speculative lane at slot 0 and a dense
/// joiner at slot 1, numbered by the boot's ABI-6 block (`1 + slot * 8`).
/// The speculative block is rows 1..=8; every dense launch stages row 9,
/// so the joiner's init, prefill, decode and snapshot writes never enter the
/// live speculative block.
#[test]
fn abi6_dense_joiner_rows_stay_out_of_a_speculative_lanes_block() {
    let (mut pkg, plan) = gb202();
    {
        let spec = pkg
            .model
            .graphs
            .iter_mut()
            .find(|graph| graph.name == "speculative2x1")
            .expect("the measured two-row graph");
        spec.inputs.retain(|input| {
            matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
                || (input.source == 14 && input.name == "page_tables")
        });
        spec.state_rows_per_request = 8;
    }
    let catalog = match crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model) {
        crate::mtp_serve::PackageEligibility::Eligible(catalog) => catalog,
        other => panic!("the ABI-6 catalogue must be eligible: {other:?}"),
    };
    assert!(catalog.abi6());
    let execution_rows = catalog.execution_rows();
    assert_eq!(execution_rows, 8);

    let ids = [7u32, 8, 9, 10];
    let columns = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "request_state_rows")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("request_state_rows is [lanes, row]") as usize;

    // The speculative lane at slot 0 owns rows 1..=8.
    let spec_pages = [3i32, 4];
    let (spec_frame, spec_report) = speculative_batch(
        &pkg,
        &plan,
        "speculative2x1",
        &[SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: speculative_state_slot(0, execution_rows),
            generation: 3,
            consumed: 1,
            length: 1,
            pending: 700,
            pages: &spec_pages,
            seed: 0,
            top_k: 20,
            eos_count: 1,
        }],
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        execution_rows,
    )
    .expect("the one-lane ABI-6 block stages");
    assert!(spec_report.skipped.is_empty());
    let spec_states = staged_i64s_in(&spec_frame, &plan, "request_state_rows");
    assert_eq!(&spec_states[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);

    // The dense joiner at slot 1 takes the same stride: base row 9.
    let dense = Placement {
        slot: 1,
        state_slot: speculative_state_slot(1, execution_rows),
        execution_rows: 1,
        pages: &[5],
        backed_pages: Some(64),
        ..Placement::default()
    };
    assert_eq!(dense.state_slot, 9);
    let spec_block = 1..=8i64;
    assert!(!spec_block.contains(&dense.state_slot));

    let snapshot_graph =
        smallest_twin(&pkg.model.graphs, kind::SNAPSHOT).expect("gb202 declares a snapshot graph");
    let dense_stages = [
        ("init1", Some((0, ids.len()))),
        ("prefill256", Some((0, ids.len()))),
        (snapshot_graph.as_str(), Some((ids.len(), ids.len()))),
    ];
    for (graph, window) in dense_stages {
        let (frame, reports) = ladder(
            &pkg,
            &plan,
            &[graph],
            &ids,
            None,
            16,
            &ember_core::stage::Sampling::default(),
            &[],
            &[window],
            dense.clone(),
        )
        .unwrap_or_else(|error| panic!("{graph} stages: {error:#}"));
        assert_eq!(reports.len(), 1, "{graph} ran once");
        let states = staged_i64s_in(&frame, &plan, "request_state_rows");
        assert_eq!(
            states[columns], dense.state_slot,
            "{graph} stages the joiner's block base at its request row"
        );
        assert!(
            states
                .iter()
                .filter(|row| **row != 0)
                .all(|row| !spec_block.contains(row)),
            "{graph} writes inside the slot-0 speculative block: {states:?}"
        );
    }

    // Decode stages the same base row, not the compact submission row.
    let decode_pages = [5i32];
    let (decode_frame, _) = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[BatchLane {
            slot: 1,
            state_slot: dense.state_slot,
            generation: 1,
            consumed: 10,
            pending: 700,
            tokens: vec![700],
            pages: decode_pages.to_vec(),
            sampling: ember_core::stage::Sampling::default(),
            budget: 8,
        }],
        &ember_core::stage::Sampling::default(),
        8,
        &[248044],
        9,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the dense joiner's decode stages");
    let decode_states = staged_i64s_in(&decode_frame, &plan, "request_state_rows");
    assert_eq!(decode_states[columns], 9);
    assert!(
        decode_states
            .iter()
            .filter(|row| **row != 0)
            .all(|row| !spec_block.contains(row)),
        "decode writes inside the slot-0 speculative block: {decode_states:?}"
    );
}

#[test]
fn speculative_round_skip_resident_masks_omits_only_resident_slot_grammar_mask() {
    let (pkg, plan) = gb202();
    let pages = [0i32, 1, 2];
    let sampling = ember_core::stage::Sampling::default();
    let eos = [248044u32];
    let lane = SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: 1,
        generation: 3,
        consumed: 1024,
        length: 4,
        pending: 700,
        pages: &pages,
        seed: 0,
        top_k: 20,
        eos_count: 1,
    };

    let (full, full_report) = speculative_round(
        &pkg,
        &plan,
        "speculative1x4",
        lane,
        100,
        256,
        &sampling,
        &eos,
        1,
    )
    .expect("full single-lane speculative round");
    let (zero_mask, _) = speculative_round_skip_resident_masks(
        &pkg,
        &plan,
        "speculative1x4",
        lane,
        100,
        256,
        &sampling,
        &eos,
        1,
        ember_core::stage_contract::SlotMask::EMPTY,
    )
    .expect("zero skip mask");
    assert_eq!(zero_mask.writes, full.writes);
    assert!(full_report.skipped.is_empty());
    assert_eq!(
        full.writes
            .iter()
            .filter(|w| w.buffer == "sampling_grammar_mask")
            .count(),
        1
    );

    let (skipped, skipped_report) = speculative_round_skip_resident_masks(
        &pkg,
        &plan,
        "speculative1x4",
        lane,
        100,
        256,
        &sampling,
        &eos,
        1,
        ember_core::stage_contract::SlotMask::bit(0),
    )
    .expect("slot 0 skip mask");
    assert!(skipped_report.skipped.is_empty());
    assert!(
        skipped
            .writes
            .iter()
            .all(|w| w.buffer != "sampling_grammar_mask")
    );
    let non_mask_full: Vec<_> = full
        .writes
        .iter()
        .filter(|w| w.buffer != "sampling_grammar_mask")
        .collect();
    let non_mask_skipped: Vec<_> = skipped.writes.iter().collect();
    assert_eq!(non_mask_skipped, non_mask_full);

    // Non-matching slot bit keeps the mask write verbatim.
    let (other_slot, _) = speculative_round_skip_resident_masks(
        &pkg,
        &plan,
        "speculative1x4",
        lane,
        100,
        256,
        &sampling,
        &eos,
        1,
        ember_core::stage_contract::SlotMask::bit(1),
    )
    .expect("other slot bit");
    assert_eq!(other_slot.writes, full.writes);
}
