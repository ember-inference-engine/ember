//! A C=32 wave of distinct requests must keep every answer on its own lane.
//!
//! This is the CPU reproduction of the after-GSM8K cross-assignment. Each lane
//! owns two unique KV pages and one unique state row; a fake decode kernel
//! answers with the lane that owns the page table row the device reads. The
//! staging under test is the real `ember_core::stage_contract::plan_graph`, and
//! the rows are the real `REQUEST_ROW` buffers from the measured DSV41
//! `decode1` contract (`docs/57-scaling-design.md:127-145`):
//! `page_tables`, `request_state_rows` and `sampling_grammar_mask`.
//!
//! C=1 stages each request alone. C=32 stages sixteen live lanes at physical
//! slots `[0,1,2,4,...]` after a wave has lost its siblings, exactly the shape
//! `decode_dense_groups` produces (`serve.rs:16865-16900`) and continuous
//! admission (`serve.rs:18836-18841`). A stager that writes compact lane
//! positions instead of physical slots hands slot 2 slot 4's pages, so slot 2
//! answers slot 4's prompt: `gsm8k-0004 -> 460` (the answer to 0009).
//!
//! On the base (david/ember `282aa21`) the C=32 arm fails; on the fixed head
//! both arms are 16/16. The receipt for the base failure is
//! `docs/receipts/lane-record-attribution-2026-11-08/gates/wave32-attribution.log`.

use ember_core::contract::{ContractInput, GraphContract};
use ember_core::plan::{Allocation, BufferBinding, LoadPlan};
use ember_core::stage::Sampling;
use ember_core::stage_contract::{indexing, plan_graph, Lane, StageCtx};

/// Request capacity of the simulated package.
const SLOTS: usize = 40;
/// Width of one page-table / state-row block.
const ROW: usize = 8;
/// The physical slots still live after the wave lost its other lanes. The
/// holes (3, 7, 11, 15, 19) are lanes that finished; a group launch must not
/// write them.
const SURVIVORS: [usize; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20];

fn input(name: &str, source: u64, indexing: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

fn buffer(name: &str, dtype: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
    BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape: shape.to_vec(),
        device: Some("device-5".to_string()),
        offset: Some(0),
        arena_selector: None,
    }
}

/// A plan shaped like the measured DSV41 `decode1` scheduler buffers.
fn plan() -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-5".to_string(),
            va: 0x1000_0000,
            size: 1 << 20,
            declared: 1 << 20,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: SLOTS as u64,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            buffer(
                "request_state_rows",
                "int64",
                (SLOTS * ROW * 8) as u64,
                &[SLOTS as u64, ROW as u64],
            ),
            buffer(
                "page_tables",
                "int32",
                (SLOTS * ROW * 4) as u64,
                &[SLOTS as u64, ROW as u64],
            ),
            buffer(
                "sampling_grammar_mask",
                "int32",
                (SLOTS * ROW * 4) as u64,
                &[SLOTS as u64, ROW as u64],
            ),
            buffer("row_slot_ids", "int32", (SLOTS * 4) as u64, &[SLOTS as u64]),
            buffer(
                "row_generations",
                "int64",
                (SLOTS * 8) as u64,
                &[SLOTS as u64],
            ),
            buffer("live_rows", "int32", 4, &[1]),
            buffer(
                "query_lengths",
                "int64",
                (SLOTS * 8) as u64,
                &[SLOTS as u64],
            ),
            buffer(
                "sample_enabled",
                "int32",
                (SLOTS * 4) as u64,
                &[SLOTS as u64],
            ),
            buffer(
                "consumed_tokens",
                "int64",
                (SLOTS * 8) as u64,
                &[SLOTS as u64],
            ),
            buffer(
                "pending_token_ids",
                "int64",
                (SLOTS * 8) as u64,
                &[SLOTS as u64],
            ),
            buffer("state_row", "int64", (SLOTS * 8) as u64, &[SLOTS as u64]),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

/// The measured `decode*` contract's eleven inputs, in its order.
fn contract() -> GraphContract {
    GraphContract {
        pending_token: None,
        name: "decode32".to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            input("request_state_rows", 15, indexing::REQUEST_ROW),
            input("state_row", 16, indexing::SUBMISSION_ROW),
            input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
            input("row_generations", 3, indexing::SUBMISSION_ROW),
            input("live_rows", 4, indexing::SCALAR),
            input("query_lengths", 5, indexing::SUBMISSION_ROW),
            input("page_tables", 14, indexing::REQUEST_ROW),
            input("sample_enabled", 6, indexing::SUBMISSION_ROW),
            input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
            input("consumed_tokens", 19, indexing::SUBMISSION_ROW),
            input("pending_token_ids", 9, indexing::PACKED_TOKEN),
        ],
    }
}

/// One lane's owned memory: pages `[2*slot+1, 2*slot+2]` and state row
/// `slot + 1`. Every lane is unique, so a cross-assigned row names the lane
/// whose pages it holds.
struct LaneData {
    slot: usize,
    pages: Vec<i32>,
    token: [u32; 1],
}

fn lanes(slots: &[usize]) -> Vec<LaneData> {
    slots
        .iter()
        .map(|&slot| LaneData {
            slot,
            pages: vec![(2 * slot + 1) as i32, (2 * slot + 2) as i32],
            token: [slot as u32],
        })
        .collect()
}

fn lane_refs(data: &[LaneData]) -> Vec<Lane<'_>> {
    data.iter()
        .map(|lane| Lane {
            slot: lane.slot as i64,
            generation: 100 + lane.slot as i64,
            consumed: 1,
            pending: lane.slot as i64,
            tokens: &lane.token,
            pages: &lane.pages,
            state_slot: 1 + lane.slot as i64,
            seed: 0,
            top_k: 20,
            sample: true,
            eos_count: 0,
        })
        .collect()
}

fn ctx<'a>(
    single: Option<&Lane<'a>>,
    batch: &'a [Lane<'a>],
    empty: &'a [u32],
    empty_pages: &'a [i32],
    sampling: &'a Sampling,
) -> StageCtx<'a> {
    StageCtx {
        slot: single.map_or(0, |lane| lane.slot),
        generation: single.map_or(1, |lane| lane.generation),
        seq: 1000,
        tokens: single.map_or(empty, |lane| lane.tokens),
        prompt: empty,
        positions_start: 0,
        consumed: single.map_or(0, |lane| lane.consumed),
        snapshot_consumed: 0,
        pending: single.map_or(-1, |lane| lane.pending),
        pages: single.map_or(empty_pages, |lane| lane.pages),
        state_slot: single.map_or(1, |lane| lane.state_slot),
        execution_rows: 1,
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: SLOTS as u64,
        lanes: batch,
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
        sampling,
        max_new_tokens: 8,
        eos_ids: &[],
        eos_count: 0,
        sample: true,
        grammar: None,
    }
}

/// What one launch wrote, reassembled by buffer offset.
#[derive(Default)]
struct Staged {
    tables: Vec<i32>,
    states: Vec<i64>,
    slots: Vec<i32>,
    live_rows: Vec<i32>,
}

fn stage(single: Option<&Lane<'_>>, batch: &[Lane<'_>]) -> Staged {
    let plan = plan();
    let contract = contract();
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let sampling = Sampling::default();
    let c = ctx(single, batch, &empty, &empty_pages, &sampling);
    let planned = plan_graph(&contract, &plan, &c, 0);
    assert!(
        planned.skipped.is_empty(),
        "every measured decode input must stage: {:?}",
        planned.skipped
    );
    let mut staged = Staged {
        tables: vec![0; SLOTS * ROW],
        states: vec![0; SLOTS * ROW],
        slots: Vec::new(),
        live_rows: Vec::new(),
    };
    for write in &planned.writes {
        let data = write
            .data
            .as_deref()
            .expect("a staging write carries bytes");
        let offset = usize::try_from(write.offset).expect("a staging offset");
        match write.buffer.as_str() {
            "page_tables" => {
                let at = offset / 4;
                let values: Vec<i32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| i32::from_le_bytes(*bytes))
                    .collect();
                staged.tables[at..at + values.len()].copy_from_slice(&values);
            }
            "request_state_rows" => {
                let at = offset / 8;
                let values: Vec<i64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|bytes| i64::from_le_bytes(*bytes))
                    .collect();
                staged.states[at..at + values.len()].copy_from_slice(&values);
            }
            "row_slot_ids" => {
                staged.slots.extend(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| i32::from_le_bytes(*bytes)),
                );
            }
            "live_rows" => {
                staged.live_rows.extend(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| i32::from_le_bytes(*bytes)),
                );
            }
            _ => {}
        }
    }
    staged
}

/// The answer a fake decode kernel returns for `slot`: the lane that owns the
/// first page in that slot's page-table row. A zero row has no owner (`-1`).
fn answer(staged: &Staged, slot: usize) -> i64 {
    let first = staged.tables[slot * ROW];
    if first == 0 {
        -1
    } else {
        i64::from((first - 1) / 2)
    }
}

fn row_owns_lane(staged: &Staged, slot: usize) -> bool {
    let row = &staged.tables[slot * ROW..slot * ROW + 2];
    row == [((2 * slot + 1) as i32), ((2 * slot + 2) as i32)]
}

#[test]
fn a_full_32_lane_wave_stages_each_lane_at_its_physical_slot() {
    let slots: Vec<usize> = (0..32).collect();
    let data = lanes(&slots);
    let refs = lane_refs(&data);
    let staged = stage(None, &refs);
    for slot in 0..32 {
        assert!(
            row_owns_lane(&staged, slot),
            "slot {slot}'s page table row is {:?}, not its own pages",
            &staged.tables[slot * ROW..slot * ROW + 2]
        );
        assert_eq!(
            answer(&staged, slot),
            slot as i64,
            "slot {slot} answered another lane's page table"
        );
    }
    assert_eq!(staged.slots, (0..32).collect::<Vec<_>>());
    assert_eq!(staged.live_rows, vec![32]);
}

#[test]
fn a_16_lane_group_after_a_wave_keeps_each_answer_on_its_own_lane() {
    let data = lanes(&SURVIVORS);
    let refs = lane_refs(&data);

    // C=1: each survivor staged alone answers its own prompt.
    let mut c1 = 0usize;
    for (lane, data) in refs.iter().zip(&data) {
        let staged = stage(Some(lane), &[]);
        assert!(
            row_owns_lane(&staged, data.slot),
            "C=1 slot {}'s row is not its own",
            data.slot
        );
        if answer(&staged, data.slot) == data.slot as i64 {
            c1 += 1;
        }
    }
    assert_eq!(c1, SURVIVORS.len(), "C=1 answers");

    // C=32: the exact-width sub-wave's compact positions are not its physical
    // slots. A compact-row stager puts position 2's lane (slot 4) at row 2, so
    // slot 2 answers slot 4. The physical-slot stager writes row 4 for slot 4.
    let staged = stage(None, &refs);
    let mut c32 = 0usize;
    let mut wrong = Vec::new();
    for &slot in &SURVIVORS {
        let got = answer(&staged, slot);
        if got == slot as i64 {
            c32 += 1;
        } else {
            wrong.push((slot, got));
        }
    }
    // Print the whole score before any assertion: the base must leave a
    // durable C=1-versus-C=32 record even though the row assertion below fires.
    println!(
        "C=1 {c1}/{}; C=32 {c32}/{}; wrong lanes {wrong:?}",
        SURVIVORS.len(),
        SURVIVORS.len()
    );
    for &slot in &SURVIVORS {
        println!(
            "slot {slot:>2}: row {:?}, answer {}, expected {slot}",
            &staged.tables[slot * ROW..slot * ROW + 2],
            answer(&staged, slot)
        );
    }
    assert_eq!(c32, SURVIVORS.len(), "C=32 answers: {wrong:?}");
    for &slot in &SURVIVORS {
        assert!(
            row_owns_lane(&staged, slot),
            "C=32 slot {slot}'s page table row is {:?}, not {:?}",
            &staged.tables[slot * ROW..slot * ROW + 2],
            [2 * slot + 1, 2 * slot + 2]
        );
    }
    // A hole is not part of this launch: its row must stay untouched.
    for slot in 0..32 {
        if !SURVIVORS.contains(&slot) {
            assert_eq!(
                answer(&staged, slot),
                -1,
                "hole slot {slot} was written by the sub-wave"
            );
        }
    }
    assert_eq!(
        staged.slots,
        SURVIVORS
            .iter()
            .map(|&slot| slot as i32)
            .collect::<Vec<_>>(),
        "row_slot_ids must map compact positions to these physical slots"
    );
    assert_eq!(staged.live_rows, vec![SURVIVORS.len() as i32]);
}

// --- the real gb202 manifest -------------------------------------------------

/// The checked-in `fixtures/gb202-manifest.bin` is the real Qwen3.8 package
/// manifest used by the format tests: 88 graphs and a real `LoadPlan` with
/// `decode1/2/4/8/16`. It is not a servable weight file and there is no GPU in
/// this cell, but the contract bytes and the scheduler buffer shapes are the
/// package's own. `decode16` declares the same three `REQUEST_ROW` buffers as
/// DSV41 (`request_state_rows`, `page_tables`, `sampling_grammar_mask`).
fn gb202() -> (ember_core::contract::ModelContract, LoadPlan) {
    let raw: &'static [u8] = include_bytes!("../../../fixtures/gb202-manifest.bin");
    let meta = ember_core::Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    (model, plan)
}

fn stage_real(
    model: &ember_core::contract::ModelContract,
    plan: &LoadPlan,
    single: Option<&Lane<'_>>,
    batch: &[Lane<'_>],
) -> (Vec<i32>, usize) {
    let graph = model
        .graphs
        .iter()
        .find(|graph| graph.name == "decode16")
        .expect("the manifest declares decode16");
    let buffer = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "page_tables")
        .expect("page_tables is declared");
    let page_row = buffer
        .shape
        .get(1)
        .copied()
        .expect("page_tables is [slots, row]") as usize;
    let slots = buffer
        .shape
        .first()
        .copied()
        .expect("page_tables has a slot axis") as usize;
    let buffer_offset = buffer.offset.unwrap_or(0);
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let sampling = Sampling::default();
    let mut c = ctx(single, batch, &empty, &empty_pages, &sampling);
    c.cache = Some(&model.cache);
    c.concurrency = plan.concurrency;
    let planned = plan_graph(graph, plan, &c, 0);
    assert!(
        planned.skipped.is_empty(),
        "the real decode16 inputs must all stage: {:?}",
        planned.skipped
    );
    let mut tables = vec![0; slots * page_row];
    for write in planned.writes.iter().filter(|w| w.buffer == "page_tables") {
        let data = write
            .data
            .as_deref()
            .expect("a staging write carries bytes");
        let at = usize::try_from(write.offset - buffer_offset).expect("a staging offset") / 4;
        let values: Vec<i32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect();
        tables[at..at + values.len()].copy_from_slice(&values);
    }
    (tables, page_row)
}

/// A twelve-lane group on the real `decode16` contract, with holes at 3, 7,
/// 11 and 15. The base writes compact rows 0..11; this head writes rows
/// 0,1,2,4,5,6,8,9,10,12,13,14.
#[test]
fn the_real_gb202_decode16_contract_stages_holes_at_their_physical_slots() {
    let (model, plan) = gb202();
    assert_eq!(plan.concurrency, 16);
    let slots = [0usize, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];
    let data = lanes(&slots);
    let refs = lane_refs(&data);

    // C=1 on the same real contract.
    let mut c1 = 0usize;
    for (lane, data) in refs.iter().zip(&data) {
        let (tables, row) = stage_real(&model, &plan, Some(lane), &[]);
        if tables[data.slot * row] == (2 * data.slot + 1) as i32 {
            c1 += 1;
        }
    }
    assert_eq!(c1, slots.len(), "real decode16 C=1");

    let (tables, row) = stage_real(&model, &plan, None, &refs);
    let answers: Vec<(usize, i64)> = slots
        .iter()
        .map(|&slot| {
            let first = tables[slot * row];
            (
                slot,
                if first == 0 {
                    -1
                } else {
                    i64::from((first - 1) / 2)
                },
            )
        })
        .collect();
    println!("real decode16 C=1 {c1}/{}; wave {answers:?}", slots.len());
    let wrong: Vec<(usize, i64)> = answers
        .iter()
        .copied()
        .filter(|(slot, got)| *got != *slot as i64)
        .collect();
    assert!(
        wrong.is_empty(),
        "the real decode16 group cross-assigned: {wrong:?}"
    );
    for hole in [3usize, 7, 11, 15] {
        assert_eq!(
            tables[hole * row],
            0,
            "hole slot {hole} was written by the compact row"
        );
    }
}
