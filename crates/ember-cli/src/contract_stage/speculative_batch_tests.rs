//! Speculative batch staging. Moved out of `contract_stage.rs` unchanged.
use super::*;
use ember_core::{LoadPlan, Metadata};

/// Reassemble the bytes a planned buffer received, by the writes' own
/// offsets. A `REQUEST_ROW` input emits one write per lane at that lane's
/// slot, so finding only the first write would read one row.
pub(super) fn staged_buffer(frame: &ember_core::Frame, plan: &LoadPlan, name: &str) -> Vec<u8> {
    let buffer = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == name)
        .unwrap_or_else(|| panic!("{name} is declared"));
    let base = usize::try_from(buffer.offset.unwrap_or(0)).expect("a buffer offset");
    let mut out = vec![0u8; usize::try_from(buffer.capacity).expect("a buffer capacity")];
    for write in frame.writes.iter().filter(|write| write.buffer == name) {
        let at = usize::try_from(write.offset).expect("a staging offset") - base;
        let data = write
            .data
            .as_deref()
            .expect("a staging write carries its bytes");
        out[at..at + data.len()].copy_from_slice(data);
    }
    out
}

pub(super) fn staged_i32s_in(
    frame: &ember_core::Frame,
    plan: &LoadPlan,
    name: &str,
) -> Vec<i32> {
    staged_buffer(frame, plan, name)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

pub(super) fn staged_i64s_in(
    frame: &ember_core::Frame,
    plan: &LoadPlan,
    name: &str,
) -> Vec<i64> {
    staged_buffer(frame, plan, name)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

/// The measured gb202 contracts and load plan, with `frontend` defaults.
pub(super) fn gb202() -> (PackageContracts, LoadPlan) {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let pkg = PackageContracts {
        path: std::path::PathBuf::from("gb202"),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    (pkg, plan)
}

/// A per-lane `decode1` launch stages compact row 0 with the lane's
/// physical slot, and the lane's state block at that same physical row.
/// Official Flare's dense arm writes exactly this shape (`row_slot_ids
/// [1, -1,...]`, `request_state_rows offset 8 [2, 0,...]` for its slot-1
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
/// live speculative lane's block. The fixture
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
/// earlier inference. Whether the sparse rows cost device time is a
/// latency question for the device run:
/// `EMBER_STATE_BLOCK_ROWS=1` on a default boot stages exactly the `--mtp`
/// numbering.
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
/// `launch-496-decode32` manifest of the 2026-11-11 trace dump
/// . Flare seeds every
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
        "../../../../fixtures/speculative/decode32-27lane.json"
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
///   `completion_frame` call, and the drain only reads live slots;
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
    let restore = smallest_twin(&pkg.model.graphs, kind::RESTORE)
        .expect("gb202 declares a restore graph");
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
            pages: vec![3, 4],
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

/// The staged half: a speculative lane at slot 0 and a dense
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
        pages: vec![5],
        backed_pages: Some(64),
        ..Placement::default()
    };
    assert_eq!(dense.state_slot, 9);
    let spec_block = 1..=8i64;
    assert!(!spec_block.contains(&dense.state_slot));

    let snapshot_graph = smallest_twin(&pkg.model.graphs, kind::SNAPSHOT)
        .expect("gb202 declares a snapshot graph");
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
