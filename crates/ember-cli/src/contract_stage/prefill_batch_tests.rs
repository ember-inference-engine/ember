//! Batched prefill staging. Moved out of `contract_stage.rs` unchanged.
use super::{prefill_batch, BatchLane, PackageContracts};
use ember_core::contract::{ContractInput, GraphContract, ModelContract};
use ember_core::plan::{Allocation, BufferBinding, LoadPlan};
use ember_core::stage::Sampling;
use ember_core::stage_contract::indexing;
use ember_core::Memory;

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

fn buffer(
    name: &str,
    dtype: &str,
    capacity: u64,
    shape: Vec<u64>,
    offset: u64,
) -> BufferBinding {
    BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape,
        device: Some("device-5".to_string()),
        offset: Some(offset),
        arena_selector: None,
    }
}

fn plan(token_rows: u64) -> LoadPlan {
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
            memory: Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 8,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            buffer("token_ids", "int64", token_rows * 8, vec![token_rows], 0),
            buffer("query_lengths", "int32", 8 * 4, vec![8], 4096),
            buffer("consumed_tokens", "int64", 8 * 8, vec![8], 8192),
            buffer("request_state_rows", "int64", 8 * 8 * 8, vec![8, 8], 16384),
            buffer(
                "prefill_positions",
                "int64",
                token_rows * 3 * 8,
                vec![token_rows, 3],
                32768,
            ),
            buffer("sample_enabled", "int32", 8 * 4, vec![8], 65536),
            buffer("live_rows", "int32", 4, vec![1], 65544),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

fn package() -> PackageContracts {
    PackageContracts {
        path: "prefill-batch-fixture.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![GraphContract {
                pending_token: None,
                name: "prefill32".to_string(),
                kind: 4,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: vec![
                    input("token_ids", 7, indexing::PACKED_TOKEN),
                    input("query_lengths", 5, indexing::SUBMISSION_ROW),
                    input("consumed_tokens", 19, indexing::SUBMISSION_ROW),
                    input("request_state_rows", 15, indexing::SUBMISSION_ROW),
                    input("prefill_positions", 10, indexing::PACKED_TOKEN),
                    input("sample_enabled", 6, indexing::SUBMISSION_ROW),
                    input("live_rows", 4, indexing::SUBMISSION_ROW),
                ],
            }],
        },
        frontend: Default::default(),
        max_sequence_tokens: 4_096,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

fn lane(slot: i64, tokens: Vec<u32>, consumed: i64, budget: u32) -> BatchLane {
    BatchLane {
        slot,
        state_slot: slot + 1,
        generation: 1,
        consumed,
        pending: -1,
        tokens,
        pages: vec![0, 1],
        sampling: Sampling::default(),
        budget,
    }
}

fn i32s(frame: &ember_core::Frame, name: &str) -> Vec<i32> {
    frame
        .writes
        .iter()
        .find(|w| w.buffer == name)
        .and_then(|w| w.data.as_ref())
        .unwrap_or_else(|| panic!("{name} is staged"))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

fn i64s(frame: &ember_core::Frame, name: &str) -> Vec<i64> {
    frame
        .writes
        .iter()
        .find(|w| w.buffer == name)
        .and_then(|w| w.data.as_ref())
        .unwrap_or_else(|| panic!("{name} is staged"))
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn a_cohort_stages_every_lane_in_one_frame() {
    let pkg = package();
    let plan = plan(32);
    let lanes = [lane(0, vec![11, 12, 13], 5, 8), lane(1, vec![21, 22], 7, 8)];
    let (frame, report) = prefill_batch(&pkg, &plan, "prefill32", &lanes, &[true, false], 3)
        .expect("the cohort stages");
    assert_eq!(i64s(&frame, "token_ids"), vec![11, 12, 13, 21, 22]);
    assert_eq!(i32s(&frame, "query_lengths"), vec![3, 2]);
    assert_eq!(i64s(&frame, "consumed_tokens"), vec![5, 7]);
    assert_eq!(
        i64s(&frame, "prefill_positions"),
        vec![5, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8]
    );
    assert_eq!(i32s(&frame, "sample_enabled"), vec![1, 0]);
    assert!(report.sample, "lane 0 samples in this launch");
    assert_eq!((report.prompt_start, report.prompt_end), (5, 9));
    assert_eq!(report.graph, "prefill32");
}

#[test]
fn a_pack_past_the_graphs_capacity_is_refused_by_name() {
    let pkg = package();
    let plan = plan(4);
    let lanes = [lane(0, vec![1, 2, 3], 0, 8), lane(1, vec![4, 5], 0, 8)];
    let err = prefill_batch(&pkg, &plan, "prefill32", &lanes, &[true, true], 3)
        .expect_err("five tokens do not fit a four-row capture");
    let text = format!("{err:#}");
    assert!(
        text.contains("exceed the graph's staged capacity"),
        "{text}"
    );
}

#[test]
fn lanes_that_disagree_on_settings_are_refused_before_staging() {
    let pkg = package();
    let plan = plan(32);
    let lanes = [lane(0, vec![1, 2], 0, 8), lane(1, vec![3, 4], 0, 9)];
    let err = prefill_batch(&pkg, &plan, "prefill32", &lanes, &[true, true], 3)
        .expect_err("the graph stages one budget");
    assert!(format!("{err:#}").contains("disagree on sampling or budget"));
}
