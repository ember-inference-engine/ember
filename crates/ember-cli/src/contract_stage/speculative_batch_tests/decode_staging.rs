//! The decode-staging tests, moved out of `speculative_batch_tests.rs` unchanged.
use super::*;
/// A per-lane `decode1` launch stages compact row 0 with the lane's
/// physical slot, and the lane's state block at that same physical row.
/// Official Flare's dense arm writes exactly this shape (`row_slot_ids
/// [1, -1, ...]`, `request_state_rows offset 8 [2, 0, ...]`) for its slot-1
/// decode; the per-lane wave depends on the stager preserving it.
#[test]
fn a_one_lane_decode_stages_the_physical_slot_and_state_row() {
    let (pkg, plan) = gb202();
    let pages = [3i32, 4];
    let lane = BatchLane {
        slot: 3,
        state_slot: 4,
        generation: 1,
        consumed: 10,
        pending: 700,
        tokens: vec![700],
        pages: pages.to_vec(),
        sampling: ember_core::stage::Sampling::default(),
        budget: 8,
    };
    let (frame, report) = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane],
        &ember_core::stage::Sampling::default(),
        8,
        &[248044],
        9,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("one lane stages");
    assert!(report.sample);
    let slots = staged_i32s_in(&frame, &plan, "row_slot_ids");
    assert_eq!(slots[0], 3, "compact row 0 carries the physical slot");
    let state_width = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "request_state_rows")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("request_state_rows is [lanes, row]") as usize;
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(
        states[3 * state_width],
        4,
        "the lane's state block is written at its physical row"
    );
    assert_eq!(states[0], 0, "row 0 belongs to no lane in this launch");
    assert_eq!(
        staged_i32s_in(&frame, &plan, "live_rows"),
        vec![1],
        "one row, not the wave width"
    );
}

/// The default dense decode stages the whole page-table row, seeding the
/// columns past the request's pages with `binding.padding`. The
/// source-slice rule is the speculative graph kind's; `--mtp` must not
/// change the default-path device input that the dense boots confirmed.
#[test]
fn dense_decode_stages_the_whole_page_table_row_with_padding() {
    let (pkg, plan) = gb202();
    let input = pkg
        .model
        .graphs
        .iter()
        .find(|graph| graph.name == "decode1")
        .and_then(|graph| {
            graph
                .inputs
                .iter()
                .find(|input| input.name == "page_tables")
        })
        .expect("decode1 binds page_tables");
    let pages = [3i32, 4];
    let lane = BatchLane {
        slot: 0,
        state_slot: 1,
        generation: 3,
        consumed: 40,
        pending: 700,
        tokens: vec![700],
        pages: pages.to_vec(),
        sampling: ember_core::stage::Sampling::default(),
        budget: 16,
    };
    let (frame, _) = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane],
        &ember_core::stage::Sampling::default(),
        16,
        &[248044],
        9,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the dense decode stages");
    let writes: Vec<&ember_core::FrameWrite> = frame
        .writes
        .iter()
        .filter(|write| write.buffer == "page_tables")
        .collect();
    assert_eq!(writes.len(), 1, "one compact request row is staged");
    let row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "page_tables")
        .and_then(|buffer| buffer.shape.get(1..))
        .map(|shape| shape.iter().product::<u64>())
        .expect("page_tables is [requests, pages]");
    let data = writes[0]
        .data
        .as_deref()
        .expect("a staging write carries bytes");
    let values: Vec<i32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(
        values.len() as u64,
        row,
        "the whole row is staged, not only the request's pages"
    );
    assert_eq!(&values[..2], &pages);
    let fill = i32::try_from(input.padding).expect("binding.padding fits int32");
    assert!(
        values[2..].iter().all(|value| *value == fill),
        "the row tail carries binding.padding {fill}"
    );
}

/// The ABI-6 block numbering is the only staged difference a multi-lane
/// dense step has between an `--mtp` boot and a default one.
///
/// A dense `decodeN` launch is the package's graph on both boots: the
/// attention request, the cover, the page tables, the row slots and the
/// sampling are the boot's, not the flag's (`MTPDENSESTEP`). What the
/// flag does move is the dense state row, `Serving::live_state_slot`
/// (serve.rs): an ABI-6 catalogue numbers every lane
/// `1 + slot * execution_rows`, so a dense joiner cannot write inside a
/// live speculative lane's block (docs/185, review 373). The fixture
/// helper [`speculative_state_slot`] shares that formula; the formula
/// itself is already pinned against the dense function by
/// `abi6_speculative_lane_and_dense_joiner_own_disjoint_state_blocks`.
/// This test pins that the state-row column is the whole difference — the
/// two frames are equal buffer for buffer and byte for byte everywhere
/// else — so the flag adds no kernel, copy or launch to the dense step.
/// Scope: two identical eight-lane cohorts that differ only in
/// `state_slot`; it cannot show that a real `--mtp` boot and a default
/// boot move nothing else (page ids, pool geometry and the snapshot ring
/// move with the ABI-6 rows). Equality of a real boot pair is the GPU
/// ticket's inference. Whether the sparse rows cost device time is a
/// latency question for the GPU ticket on david/ember#646: the experiment
/// that staged exactly the `--mtp` numbering on a default boot has since
/// been removed.
#[test]
fn the_abi6_block_numbering_is_the_only_staged_difference_of_a_dense_step() {
    const EXECUTION_ROWS: u64 = 8;
    let (pkg, plan) = gb202();
    let lanes = |block: bool| -> Vec<BatchLane> {
        (0..8i64)
            .map(|slot| BatchLane {
                slot,
                state_slot: if block {
                    speculative_state_slot(slot, EXECUTION_ROWS)
                } else {
                    1 + slot
                },
                generation: 3,
                consumed: 300 + slot,
                pending: 700 + slot,
                tokens: vec![700 + slot as u32],
                pages: vec![3, 4],
                sampling: ember_core::stage::Sampling::default(),
                budget: 16,
            })
            .collect()
    };
    let stage = |lanes: &[BatchLane]| {
        decode_batch(
            &pkg,
            &plan,
            "decode8",
            lanes,
            &ember_core::stage::Sampling::default(),
            16,
            &[248044],
            9,
            DecodeStaging::PhysicalSlot,
            false,
        )
        .expect("eight dense lanes stage")
    };
    let (dense, dense_report) = stage(&lanes(false));
    let (blocked, blocked_report) = stage(&lanes(true));
    assert_eq!(dense_report.frame, blocked_report.frame);
    assert_eq!(dense_report.sample, blocked_report.sample);
    let width = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "request_state_rows")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("request_state_rows is [lanes, row]") as usize;
    let states = |frame: &ember_core::Frame| {
        let values = staged_i64s_in(frame, &plan, "request_state_rows");
        (0..8usize)
            .map(|slot| values[slot * width])
            .collect::<Vec<_>>()
    };
    assert_eq!(states(&dense), (1..=8).collect::<Vec<_>>());
    assert_eq!(
        states(&blocked),
        (0..8)
            .map(|slot| 1 + slot as i64 * EXECUTION_ROWS as i64)
            .collect::<Vec<_>>(),
        "Flare's 1 + slot * execution_rows block base"
    );
    // Every other staged byte is the default boot's — the page-table
    // padding, the row slots, the generations and the sampling — so the
    // flag adds work to no other device input. (The DSV41 decode graph
    // consumes the pending page and binds no pending/token-id input, so
    // those lane values never reach the frame.)
    let staged = |frame: &ember_core::Frame| {
        let mut writes: Vec<_> = frame
            .writes
            .iter()
            .filter(|write| write.buffer != "request_state_rows")
            .map(|write| {
                (
                    write.launch,
                    write.buffer.clone(),
                    write.offset,
                    write.len,
                    write.data.clone(),
                )
            })
            .collect();
        writes.sort();
        writes
    };
    let compared = staged(&dense);
    assert_eq!(
        compared,
        staged(&blocked),
        "the dense frame is the default boot's outside the state-row column"
    );
    let state_rows = |frame: &ember_core::Frame| {
        let mut writes: Vec<_> = frame
            .writes
            .iter()
            .filter(|write| write.buffer == "request_state_rows")
            .map(|write| (write.offset, write.data.clone()))
            .collect();
        writes.sort();
        writes
    };
    assert_ne!(
        state_rows(&dense),
        state_rows(&blocked),
        "the excluded column is the difference, not an absent write"
    );
    for required in ["row_slot_ids", "page_tables", "live_rows"] {
        assert!(
            compared.iter().any(|write| write.1 == required),
            "the comparison covers {required}"
        );
    }
}

/// `--decode-wave padded`: one captured `decode32` covers 27 live lanes and
/// stages the five dead rows exactly as official Flare stages them. The
/// expected slot list and the five buffer images come from the Flare
/// `launch-496-decode32` manifest of the 2026-11-11 trace dump (see
/// `docs/receipts/decode-wave-padded-2026-11-11/`). Flare seeds every
/// `SubmissionRow` array at the whole request capacity with
/// `binding.padding` and overwrites only the live rows
/// (`helios/src/model/packing.rs:470-474`, `:780-799`); `live_rows` stays
/// the lane count (`packing.rs:449`).
#[test]
fn a_padded_decode_stages_flares_capacity_rows_and_dead_tail() {
    use sha2::{Digest, Sha256};
    // The fixture package is a mini capture with 16 request slots; the Flare
    // manifest is a 32-slot package. Give the stager the same graph contract
    // under a `decode32` name and a plan wide enough for the captured rows.
    let (mut pkg, mut plan) = gb202();
    let mut wide = pkg
        .model
        .graphs
        .iter()
        .find(|graph| graph.name == "decode1")
        .expect("the fixture declares the dense decode graph")
        .clone();
    wide.name = "decode32".to_string();
    pkg.model.graphs.push(wide);
    plan.concurrency = 32;
    for buffer in &mut plan.buffers {
        match buffer.name.as_str() {
            "row_slot_ids" | "query_lengths" | "sample_enabled" => {
                buffer.capacity = 32 * 4;
                buffer.shape = vec![32];
            }
            "row_generations" => {
                buffer.capacity = 32 * 8;
                buffer.shape = vec![32];
            }
            "request_state_rows" => {
                buffer.capacity = 32 * 8 * 8;
                buffer.shape = vec![32, 8];
            }
            _ => {}
        }
    }
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../docs/history/receipts/decode-wave-padded-2026-11-11/flare-decode32-27lane.json"
    ))
    .expect("the Flare decode32 manifest fixture parses");
    let width = usize::try_from(fixture["width"].as_u64().unwrap()).unwrap();
    let live = usize::try_from(fixture["live_rows"].as_u64().unwrap()).unwrap();
    let slots: Vec<i64> = fixture["slots"]
        .as_array()
        .expect("the fixture carries the lane slots")
        .iter()
        .map(|slot| slot.as_i64().expect("a slot id"))
        .collect();
    assert_eq!(slots.len(), live);
    assert_eq!(width, 32);
    let lanes: Vec<BatchLane> = slots
        .iter()
        .map(|&slot| BatchLane {
            slot,
            state_slot: slot + 1,
            generation: 1,
            consumed: 10,
            pending: 700,
            tokens: vec![700],
            pages: vec![3, 4],
            sampling: ember_core::stage::Sampling::default(),
            budget: 8,
        })
        .collect();
    let (frame, report) = decode_batch(
        &pkg,
        &plan,
        "decode32",
        &lanes,
        &ember_core::stage::Sampling::default(),
        8,
        &[1],
        9,
        DecodeStaging::PhysicalSlot,
        true,
    )
    .expect("a padded decode32 stages");
    assert_eq!(report.graph, "decode32");

    // Flare's row order is ascending physical slot; dead rows are the
    // capture's capacity tail, not the graph's width.
    let expected_slots: Vec<i32> = slots
        .iter()
        .map(|&slot| slot as i32)
        .chain(std::iter::repeat_n(-1, width - live))
        .collect();
    assert_eq!(
        staged_i32s_in(&frame, &plan, "row_slot_ids"),
        expected_slots,
        "live slots in ascending order, then binding.padding (-1)"
    );
    let ones_then_zeros: Vec<i32> = std::iter::repeat_n(1, live)
        .chain(std::iter::repeat_n(0, width - live))
        .collect();
    assert_eq!(
        staged_i32s_in(&frame, &plan, "query_lengths"),
        ones_then_zeros
    );
    assert_eq!(
        staged_i32s_in(&frame, &plan, "sample_enabled"),
        ones_then_zeros
    );
    let generations: Vec<i64> = std::iter::repeat_n(1, live)
        .chain(std::iter::repeat_n(0, width - live))
        .collect();
    assert_eq!(
        staged_i64s_in(&frame, &plan, "row_generations"),
        generations
    );
    assert_eq!(
        staged_i32s_in(&frame, &plan, "live_rows"),
        vec![live as i32],
        "live_rows counts lanes, not the padded capacity"
    );
    // Every staged image is byte-equal to the Flare launch's manifest hash.
    for name in [
        "row_slot_ids",
        "row_generations",
        "query_lengths",
        "sample_enabled",
        "live_rows",
    ] {
        let image = staged_buffer(&frame, &plan, name);
        let got = format!("{:x}", Sha256::digest(&image));
        let want = fixture["expected_sha256"][name]
            .as_str()
            .unwrap_or_else(|| panic!("{name} has an expected hash"));
        assert_eq!(got, want, "{name} differs from the Flare manifest");
    }
}

/// The cover's padded launch (live rows below the graph width) is the same
/// staging the `padded` policy uses, and its live rows are bit-for-bit the
/// exact launch's rows: only the dead tail differs. That is the host half of
/// "every dead row is masked":
///
/// * sampling: the dead tail carries `row_slot_ids = -1` and
///   `sample_enabled`/`query_lengths`/`row_generations` `0`, while
///   `live_rows` stays the live count;
/// * session cache: `RequestRow` blocks (page tables, state rows) are
///   written once per live lane in both frames and are byte-equal, so a dead
///   row never names a live session's KV page;
/// * completion table: the frame index and sequence are unchanged (the same
///   `completion_frame` call), and the drain only reads live slots;
/// * Engram: the frame stages no Engram row at all; those planes are
///   position-major and staged outside `decode_batch`.
#[test]
fn a_padded_cover_launch_keeps_the_live_rows_byte_identical() {
    let (mut pkg, mut plan) = gb202();
    let mut wide = pkg
        .model
        .graphs
        .iter()
        .find(|graph| graph.name == "decode1")
        .expect("the fixture declares the dense decode graph")
        .clone();
    wide.name = "decode16".to_string();
    pkg.model.graphs.push(wide);
    plan.concurrency = 16;
    for buffer in &mut plan.buffers {
        match buffer.name.as_str() {
            "row_slot_ids" | "query_lengths" | "sample_enabled" => {
                buffer.capacity = 16 * 4;
                buffer.shape = vec![16];
            }
            "row_generations" => {
                buffer.capacity = 16 * 8;
                buffer.shape = vec![16];
            }
            "request_state_rows" => {
                buffer.capacity = 16 * 8 * 8;
                buffer.shape = vec![16, 8];
            }
            _ => {}
        }
    }
    let live = 5usize;
    let lanes: Vec<BatchLane> = (0..live)
        .map(|slot| BatchLane {
            slot: slot as i64,
            state_slot: slot as i64 + 1,
            generation: 3,
            consumed: 10 + slot as i64,
            pending: 700 + slot as i64,
            tokens: vec![700 + slot as u32],
            pages: vec![3, 4],
            sampling: ember_core::stage::Sampling::default(),
            budget: 8,
        })
        .collect();
    let stage = |padded: bool| {
        decode_batch(
            &pkg,
            &plan,
            "decode16",
            &lanes,
            &ember_core::stage::Sampling::default(),
            8,
            &[1],
            9,
            DecodeStaging::PhysicalSlot,
            padded,
        )
        .expect("a decode16 cover launch stages")
    };
    let (padded_frame, padded_report) = stage(true);
    let (exact_frame, exact_report) = stage(false);
    assert_eq!(padded_report.frame, exact_report.frame);

    // Dead tail: masked for the sampler, live_rows still the lane count.
    let slots = staged_i32s_in(&padded_frame, &plan, "row_slot_ids");
    assert_eq!(&slots[..live], &[0, 1, 2, 3, 4]);
    assert!(
        slots[live..].iter().all(|slot| *slot == -1),
        "dead rows carry row_slot_ids = -1"
    );
    for name in ["query_lengths", "sample_enabled"] {
        let values = staged_i32s_in(&padded_frame, &plan, name);
        assert!(
            values[live..].iter().all(|value| *value == 0),
            "{name} dead tail must be zero"
        );
    }
    let generations = staged_i64s_in(&padded_frame, &plan, "row_generations");
    assert!(generations[live..].iter().all(|value| *value == 0));
    assert_eq!(
        staged_i32s_in(&padded_frame, &plan, "live_rows"),
        vec![live as i32],
        "live_rows counts lanes, not the padded capacity"
    );

    // Live rows are the exact launch's rows, not merely equal on the tail.
    for name in ["row_slot_ids", "query_lengths", "sample_enabled"] {
        let wide = staged_i32s_in(&padded_frame, &plan, name);
        let narrow = staged_i32s_in(&exact_frame, &plan, name);
        assert_eq!(&wide[..live], &narrow[..live], "{name} live rows");
    }
    let wide = staged_i64s_in(&padded_frame, &plan, "row_generations");
    let narrow = staged_i64s_in(&exact_frame, &plan, "row_generations");
    assert_eq!(&wide[..live], &narrow[..live], "row_generations live rows");

    // Session cache: RequestRow blocks are per live lane and identical; the
    // padded flag writes no dead row into them.
    for name in ["page_tables", "request_state_rows"] {
        assert_eq!(
            staged_buffer(&padded_frame, &plan, name),
            staged_buffer(&exact_frame, &plan, name),
            "{name} must not gain a dead-row write"
        );
    }

    // Engram rows are not part of a dense decode frame.
    let names: std::collections::BTreeSet<&str> = padded_frame
        .writes
        .iter()
        .map(|write| write.buffer.as_str())
        .collect();
    assert!(
        names
            .iter()
            .all(|name| !name.contains("engram") && !name.starts_with("ple_")),
        "a dense decode frame stages no Engram row: {names:?}"
    );
    assert_eq!(
        names,
        exact_frame
            .writes
            .iter()
            .map(|write| write.buffer.as_str())
            .collect::<std::collections::BTreeSet<_>>(),
        "padding changes row values, not the staged buffer set"
    );
}

/// `--decode-wave padded` with a submission buffer narrower than the plan's
/// request capacity must refuse before launching. Skipping the write and
/// proceeding would run the graph on the previous launch's slots and
/// generations.
#[test]
fn a_padded_decode_whose_submission_buffer_is_smaller_than_capacity_is_refused() {
    let (pkg, mut plan) = gb202();
    plan.concurrency = 4;
    let slots = plan
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "row_slot_ids")
        .expect("row_slot_ids is declared");
    slots.capacity = 2 * 4;
    slots.shape = vec![2];
    let lane = |slot: i64| BatchLane {
        slot,
        state_slot: slot + 1,
        generation: 1,
        consumed: 10,
        pending: 700,
        tokens: vec![700],
        pages: vec![1],
        sampling: ember_core::stage::Sampling::default(),
        budget: 8,
    };
    let error = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane(0), lane(1)],
        &ember_core::stage::Sampling::default(),
        8,
        &[248044],
        9,
        DecodeStaging::PhysicalSlot,
        true,
    )
    .expect_err("a two-row submission buffer cannot take the capacity rows");
    assert!(
        format!("{error:#}").contains("row_slot_ids"),
        "the refusal names the skipped input: {error:#}"
    );
}

#[test]
fn one_launch_stages_each_lane_length_state_and_pages() {
    let (pkg, plan) = gb202();
    let pa = [3i32, 4];
    let pb = [7i32];
    let lanes = [
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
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
            state_slot: 5,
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
    let (frame, report) = speculative_batch(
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
    assert_eq!(report.graph, "speculative2x4");
    assert_eq!(frame.launches, 1, "one launch verifies every lane");
    assert!(report.skipped.is_empty());

    let i64s_of = |name: &str| -> Vec<i64> {
        let write = frame
            .writes
            .iter()
            .find(|write| write.buffer == name)
            .unwrap_or_else(|| panic!("{name} is staged"));
        write
            .data
            .as_ref()
            .unwrap()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| i64::from_le_bytes(*chunk))
            .collect()
    };
    let i32s_of = |name: &str| -> Vec<i32> {
        let write = frame
            .writes
            .iter()
            .find(|write| write.buffer == name)
            .unwrap_or_else(|| panic!("{name} is staged"));
        write
            .data
            .as_ref()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i32::from_le_bytes(*chunk))
            .collect()
    };
    let capacity = plan.concurrency.max(1) as usize;
    let padded_i32 = |mut live: Vec<i32>, fill: i32| {
        live.resize(capacity, fill);
        live
    };
    let padded_i64 = |mut live: Vec<i64>, fill: i64| {
        live.resize(capacity, fill);
        live
    };
    // Submission arrays are the request capacity, seeded with
    // `binding.padding`; only the live lane rows carry values. The
    // official packer does the same (`packing.rs:457-475,784-787`).
    assert_eq!(i32s_of("query_lengths"), padded_i32(vec![2, 3], 0));
    assert_eq!(i32s_of("row_slot_ids"), padded_i32(vec![0, 1], -1));
    // The completion frame is staged with the launch, exactly like the
    // submission sequence: the host reads the frame it wrote, never a
    // mutable device word a later launch may have advanced.
    assert_eq!(i32s_of("frame_index"), vec![report.frame as i32]);
    // The selector alternates with the submission sequence: the next launch
    // writes the other frame, and its report names that frame. A host that
    // read a fixed frame or a mutable device word would commit the previous
    // step's rows.
    let (next_frame, next_report) = speculative_batch(
        &pkg,
        &plan,
        "speculative2x4",
        &lanes,
        10,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    )
    .expect("the next launch stages");
    assert_ne!(next_report.frame, report.frame);
    let next_write = next_frame
        .writes
        .iter()
        .find(|write| write.buffer == "frame_index")
        .expect("the next launch stages frame_index");
    assert_eq!(
        next_write
            .data
            .as_ref()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i32::from_le_bytes(*chunk))
            .collect::<Vec<_>>(),
        vec![next_report.frame as i32]
    );
    assert_eq!(i64s_of("row_generations"), padded_i64(vec![3, 7], 0));
    assert_eq!(i32s_of("live_rows"), vec![2]);
    assert_eq!(i32s_of("sample_enabled"), padded_i32(vec![1, 1], 0));
    let state_row_width = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "request_state_rows")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("request_state_rows is [lanes, row]") as usize;
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(states[0], 1, "lane 0 owns state row 1");
    assert_eq!(states[state_row_width], 5, "lane 1 owns state row 5");
    let page_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "page_tables")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("page_tables is [lanes, pages]") as usize;
    let pages = staged_i32s_in(&frame, &plan, "page_tables");
    assert_eq!(&pages[..2], &[3, 4]);
    assert_eq!(pages[page_row], 7, "lane 1's pages are in its own row");
    let draft_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "draft_page_tables")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("draft_page_tables is [lanes, pages]") as usize;
    let drafts = staged_i32s_in(&frame, &plan, "draft_page_tables");
    // The draft view skips the source's first page (`page_offset = 1`) and
    // writes the remainder at column 0; the row tail is untouched.
    assert_eq!(drafts[0], 4);
    assert_eq!(drafts[draft_row], 0, "lane 1 has no page after the offset");
}

/// The official `ignore_eos` spelling: the request's admission launch stages
/// `admission_eos_count = 0` while the declared stop ids remain staged. The
/// admission launch writes the request state every later speculative round
/// reads; the speculative graphs bind no `EosCount` input of their own.
#[test]
fn an_mtp_admission_stages_the_requests_zero_eos_count() {
    let (mut pkg, plan) = gb202();
    pkg.frontend.eos_token_ids = vec![248044];
    let ids = [7u32; 4];
    let names = super::default_ladder(&pkg, ids.len(), 2).expect("the gb202 ladder plans");
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let windows: Vec<Option<(usize, usize)>> = vec![None; refs.len()];
    let (frame, reports) = super::ladder(
        &pkg,
        &plan,
        &refs,
        &ids,
        None,
        2,
        &ember_core::stage::Sampling::default(),
        &[],
        &windows,
        Placement {
            eos_count: Some(0),
            ..Placement::default()
        },
    )
    .expect("the admission ladder stages");
    assert!(
        reports
            .iter()
            .any(|report| report.graph.starts_with("init")),
        "the ladder must include the init launch"
    );
    assert_eq!(
        staged_i32s_in(&frame, &plan, "admission_eos_count"),
        vec![0; plan.concurrency.max(1) as usize],
        "the admission state carries no active stop id"
    );
    let eos = staged_i64s_in(&frame, &plan, "admission_eos_token_ids");
    assert_eq!(eos[0], 248044, "the declared id list is still staged");
}

/// A package whose submission array is narrower than the request capacity
/// cannot take the padded rows the reference stages. The wave must refuse
/// before writing past the buffer, not silently truncate or overwrite the
/// allocation next to it.
#[test]
fn a_wave_whose_submission_buffer_is_smaller_than_capacity_is_refused() {
    let (pkg, mut plan) = gb202();
    let slots = plan
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "row_slot_ids")
        .expect("row_slot_ids is declared");
    slots.capacity = 2 * 4;
    slots.shape = vec![2];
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
    let error = speculative_batch(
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
    .expect_err("a two-row submission buffer cannot take the capacity rows");
    assert!(
        format!("{error:#}").contains("row_slot_ids"),
        "the refusal names the input: {error:#}"
    );
}

/// A wave whose live lanes sit at physical slots `0` and `2` (slot `1` is a
/// finished sibling's hole) must stage every `REQUEST_ROW` input and the
/// completion key by the lane's physical slot, not by its position in the
/// submission. The official packer writes `row_slot_ids` and each request
/// row at `slot` (`helios/src/model/packing.rs:542,637-643`); submission
/// arrays (`row_generations`, `sample_enabled`, the length row) stay
/// compact and pad to the request capacity.
#[test]
fn hole_wave_stages_request_rows_at_physical_slots() {
    let (pkg, plan) = gb202();
    let pa = [3i32, 4];
    let pb = [5i32];
    let lanes = [
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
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
            slot: 2,
            state_slot: 3,
            generation: 7,
            consumed: 12,
            length: 2,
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
        "speculative2x4",
        &lanes,
        9,
        16,
        &ember_core::stage::Sampling::default(),
        &[248044],
        1,
    )
    .expect("a hole wave stages");
    assert!(report.skipped.is_empty());

    let slots = staged_i32s_in(&frame, &plan, "row_slot_ids");
    assert_eq!(slots[0], 0);
    assert_eq!(slots[1], 2, "the lane's own physical slot, not row 1");
    assert!(slots[2..].iter().all(|slot| *slot == -1));

    let gens = staged_i64s_in(&frame, &plan, "row_generations");
    assert_eq!(gens[0], 3);
    assert_eq!(gens[1], 7);
    assert!(gens[2..].iter().all(|generation| *generation == 0));

    let lengths = staged_i32s_in(&frame, &plan, "query_lengths");
    assert_eq!(&lengths[..2], &[2, 2]);
    assert!(lengths[2..].iter().all(|length| *length == 0));

    let state_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "request_state_rows")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("request_state_rows is [lanes, row]") as usize;
    let states = staged_i64s_in(&frame, &plan, "request_state_rows");
    assert_eq!(states[0], 1, "lane 0's block is at request row 0");
    assert_eq!(
        states[state_row], 0,
        "the hole at request row 1 stays untouched"
    );
    assert_eq!(
        states[2 * state_row],
        3,
        "lane 1's block is at request row 2, not row 1"
    );

    let page_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "page_tables")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("page_tables is [lanes, pages]") as usize;
    let pages = staged_i32s_in(&frame, &plan, "page_tables");
    assert_eq!(&pages[..2], &[3, 4]);
    assert!(pages[page_row..2 * page_row].iter().all(|page| *page == 0));
    assert_eq!(&pages[2 * page_row..2 * page_row + 1], &[5]);

    let mask_row = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "sampling_grammar_mask")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .expect("sampling_grammar_mask is [requests, words]") as usize;
    let mask = staged_i32s_in(&frame, &plan, "sampling_grammar_mask");
    assert!(
        mask[..mask_row].iter().all(|word| *word == -1),
        "lane 0's mask row is the disabled -1 row"
    );
    assert!(
        mask[mask_row..2 * mask_row].iter().all(|word| *word == 0),
        "the hole's mask row stays untouched"
    );
    assert!(
        mask[2 * mask_row..3 * mask_row]
            .iter()
            .all(|word| *word == -1),
        "lane 1's mask row is at physical request row 2"
    );

    let samples = staged_i32s_in(&frame, &plan, "sample_enabled");
    assert_eq!(&samples[..2], &[1, 1]);
    assert!(samples[2..].iter().all(|sample| *sample == 0));
}

#[test]
fn decode_batch_refs_matches_decode_batch_byte_for_byte() {
    let (pkg, plan) = gb202();
    let sampling = ember_core::stage::Sampling::default();
    let owned = vec![
        BatchLane {
            slot: 0,
            state_slot: 1,
            generation: 2,
            consumed: 40,
            pending: 700,
            tokens: vec![700],
            pages: vec![3, 4, 5],
            sampling: sampling.clone(),
            budget: 16,
        },
        BatchLane {
            slot: 2,
            state_slot: 3,
            generation: 5,
            consumed: 96,
            pending: 701,
            tokens: vec![701],
            pages: vec![10, 11, 12, 13],
            sampling: sampling.clone(),
            budget: 16,
        },
    ];
    let refs: Vec<BatchLaneRef<'_>> = owned.iter().map(BatchLane::as_ref).collect();
    let contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "decode1")
        .expect("decode1");
    assert_eq!(
        shared_sampling_conflict_refs(contract, &refs),
        shared_sampling_conflict(contract, &owned)
    );
    for padded in [false, true] {
        let (frame_owned, report_owned) = decode_batch(
            &pkg,
            &plan,
            "decode1",
            &owned,
            &sampling,
            16,
            &[248044],
            11,
            DecodeStaging::PhysicalSlot,
            padded,
        )
        .expect("owned decode_batch");
        let (frame_refs, report_refs) = decode_batch_refs(
            &pkg,
            &plan,
            "decode1",
            &refs,
            &sampling,
            16,
            &[248044],
            11,
            DecodeStaging::PhysicalSlot,
            padded,
        )
        .expect("borrowed decode_batch_refs");
        assert_eq!(report_refs.graph, report_owned.graph);
        assert_eq!(report_refs.bytes, report_owned.bytes);
        assert_eq!(report_refs.skipped, report_owned.skipped);
        assert_eq!(report_refs.frame, report_owned.frame);
        assert_eq!(frame_refs.writes.len(), frame_owned.writes.len());
        for (got, want) in frame_refs.writes.iter().zip(&frame_owned.writes) {
            assert_eq!(got.launch, want.launch);
            assert_eq!(got.buffer, want.buffer);
            assert_eq!(got.offset, want.offset);
            assert_eq!(got.len, want.len);
            assert_eq!(got.data, want.data);
        }
    }
}
