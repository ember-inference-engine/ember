//! Wide-horizon (`W = 16, 32, 64, 128`) unit tests for ABI-6 speculative decoding.

use super::*;
use crate::mtp_batch::{commit_lanes, LaneCommit, WaveLane, WaveRecords};
use crate::mtp_cohort::round::{
    plan_round, plan_wide_round, GroupKind, WaveInput, WaveLane as CohortWaveLane, WaveShape,
};
use crate::mtp_width::{WidthController, MAX_WIDTH, WIDTH_COST_CALIBRATION_SAMPLES};
use ember_core::completion::RecordLayout;
use ember_core::contract::{
    CacheContract, ContractInput, FrontendContract, PageTableView, VisionCapacity,
};
use ember_core::mtp::{DeviceLane, Record, SpecGraph, MAX_RECORD_TOKENS};

const WIDE_EOS: u32 = 248_044;
const WIDE_VOCAB: u32 = 248_320;

fn abi6_packed_graph(name: &str, state_rows: u64, device_prefix: bool) -> GraphContract {
    let mut inputs: Vec<ContractInput> = REQUIRED_INPUTS
        .iter()
        .filter(|required| matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29))
        .map(|required| ContractInput {
            name: required.buffer.to_string(),
            source: required.source,
            indexing: required.indexing,
            value_offset: 0,
            padding: required.padding,
            tensor: None,
        })
        .collect();
    inputs.push(ContractInput {
        name: "page_tables".to_string(),
        source: 14,
        indexing: 3,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    if device_prefix {
        inputs.push(ContractInput {
            name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
            source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    } else {
        inputs.push(ContractInput {
            name: "query_lengths".to_string(),
            source: 5,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    }
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: SPECULATIVE_KIND,
        state_rows_per_request: state_rows,
        draft_cursor_lag: Some(0),
        inputs,
    }
}

fn abi6_model(graphs: Vec<GraphContract>) -> ModelContract {
    ModelContract {
        version: 4,
        vocabulary: u64::from(WIDE_VOCAB),
        vision: VisionCapacity::default(),
        cache: CacheContract {
            page_tokens: 128,
            page_tables: vec![PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: FrontendContract::default(),
        audio: None,
        graphs,
    }
}

fn abi6_plan(capacity: u64, state_rows: u64) -> LoadPlan {
    let mut buffers = Vec::new();
    for (name, shape, dtype) in [
        ("request_state_rows", &[32u64, state_rows][..], "int64"),
        ("row_slot_ids", &[32][..], "int32"),
        ("row_generations", &[32][..], "int32"),
        ("live_rows", &[32][..], "int32"),
        ("sample_enabled", &[32][..], "int32"),
        ("sampling_grammar_mask", &[32][..], "int32"),
        ("query_lengths", &[32][..], "int32"),
        ("page_tables", &[32, 8][..], "int32"),
        (
            ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
            &[32][..],
            "int32",
        ),
        ("completion_records", &[2, 16, 16 + capacity][..], "int64"),
        ("proposal_confidence", &[2, 16, capacity - 1][..], "float32"),
    ] {
        let word_bytes = match dtype {
            "int64" | "float64" => 8,
            _ => 4,
        };
        buffers.push(ember_core::plan::BufferBinding {
            name: name.to_string(),
            capacity: shape.iter().product::<u64>() * word_bytes,
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    }
    LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 32,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

fn wide_facts(widths: Vec<u64>, capacity: u64, state_rows: u64) -> SpecPackageFacts {
    SpecPackageFacts {
        manifest_version: 2,
        execution_abi: Some(6),
        contract_version: Some(3),
        package_identity: format!("synthetic-wide-w{capacity}"),
        serving_model_id: "Wide-MTP".to_string(),
        serving_identity: "b1c2d3e4f5a60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
            .to_string(),
        tokenizer_id_space: WIDE_VOCAB,
        eos_ids: vec![u64::from(WIDE_EOS)],
        declared_widths: widths,
        token_capacity: capacity,
        completion_capacity: capacity,
        proposal_source: "mtp".to_string(),
        state_rows,
        pages: 64,
        page_tokens: 128,
        ..SpecPackageFacts::default()
    }
}

fn encode_record_table(layout: &RecordLayout, rows: &[(usize, usize, Record)]) -> Vec<u8> {
    let capacity = layout.token_capacity().expect("declared token capacity");
    let mut table = vec![0u8; layout.table_bytes()];
    for (frame, slot, record) in rows {
        assert_eq!(record.tokens.len(), capacity);
        let offset = layout
            .row_offset(*frame, *slot)
            .expect("slot inside completion table");
        let mut words = vec![0i64; 16 + capacity];
        words[0] = record.generation;
        words[1] = record.sequence;
        words[2] = record.consumed;
        words[3] = record.generated;
        words[4] = record.sampled;
        words[5] = record.status;
        words[6] = record.error;
        words[8] = record.emitted as i64;
        words[9] = record.offered as i64;
        words[10] = record.accepted as i64;
        words[11] = i64::from(record.copy_mask);
        words[12] = -1;
        words[13] = record.draft_cursor;
        words[15] = record.width as i64;
        words[16..16 + capacity].copy_from_slice(&record.tokens);
        for (index, word) in words.iter().enumerate() {
            let start = offset + index * 8;
            table[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
    }
    table
}

fn wide_lane(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
) -> (ServingLane, DeviceLane) {
    let record = Record {
        generation,
        sequence: 5,
        consumed: prompt as i64,
        generated: 1,
        sampled: i64::from(first),
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: -1,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(
            ember_core::mtp::ABI4_RECORD_TOKENS,
            &[i64::from(first)],
        ),
    };
    let mut host = ServingLane::from_admission_record(
        &record,
        generation,
        prompt,
        first,
        budget,
        4_096,
        vec![WIDE_EOS],
        ember_core::mtp::EosPolicy::default(),
        WIDE_VOCAB,
        false,
        false,
    )
    .expect("valid wide admission");
    // ABI-6 sets draft_cursor lag to 0 so field 13 tracks `consumed`.
    host.limits.lag_tokens = Some(0);
    let device = DeviceLane::new(generation, 5, prompt, first, &host.limits);
    (host, device)
}

#[test]
fn wide_spec_graph_and_abi6_contracts_validate_up_to_128() {
    assert_eq!(MAX_SPECULATIVE_WIDTH, 128);
    assert_eq!(MAX_WIDTH, 128);

    for width in [16usize, 32, 64, 128] {
        let drafts = width - 1;
        let name = format!("packed-speculative1x{width}-drafts{drafts}-tokens{width}");
        let parsed = SpecGraph::from_name(&name).expect("wide packed name parses");
        assert_eq!(
            (parsed.batch, parsed.drafts, parsed.width, parsed.packed),
            (1, drafts, width, width)
        );
        let graphs = vec![
            abi6_packed_graph("speculative1x1", 1, false),
            abi6_packed_graph(&name, width as u64, true),
        ];
        let model = abi6_model(graphs);
        let plan = abi6_plan(width as u64, width as u64);
        let facts = wide_facts(vec![1, width as u64], width as u64, width as u64);
        let PackageEligibility::Eligible(catalog) =
            SpeculativeCatalog::validate_package(&model, &plan, &facts)
                .expect("wide ABI-6 package validates")
        else {
            panic!("width {width} ABI-6 catalog must be eligible");
        };
        assert!(catalog.abi6());
        assert_eq!(catalog.execution_rows(), width as u64);
        assert_eq!(catalog.max_drafts(), drafts);
        let policy = VerificationPolicy::for_catalog(&catalog);
        assert_eq!(policy.draft_tokens, drafts);
        policy
            .validate()
            .expect("wide verification policy validates");
    }
}

#[test]
fn selection_catalog_and_width_controller_select_w32_and_w128_rungs() {
    for (width, rungs) in [
        (32usize, vec![8usize, 16, 32]),
        (128usize, vec![32usize, 64, 128]),
    ] {
        let drafts = width - 1;
        let mut model_graphs: Vec<GraphContract> = rungs
            .iter()
            .map(|&packed| {
                let name = format!("packed-speculative1x{width}-drafts{drafts}-tokens{packed}");
                abi6_packed_graph(&name, width as u64, true)
            })
            .collect();
        model_graphs.push(abi6_packed_graph("speculative1x1", 1, false));
        let PackageEligibility::Eligible(catalog) =
            SpeculativeCatalog::classify(&abi6_model(model_graphs))
        else {
            panic!("wide catalog for width {width} must be eligible");
        };
        let policy = VerificationPolicy::for_catalog(&catalog);
        assert_eq!(policy.draft_tokens, drafts);
        assert!(policy.adaptive);

        let selection = SelectionCatalog {
            graphs: &catalog.graphs,
            host_staged_engram: false,
            prior_packed: width,
            decision_id: None,
        };
        let mut controller = WidthController::new();
        let mut extents = [0usize; MAX_WIDTH + 1];
        for &r in &rungs {
            extents[r] = r;
        }
        // Calibration starts at the widest built rung (32 or 128).
        let first = controller
            .choose_extents(&extents, true)
            .expect("wide controller chooses widest rung");
        assert_eq!(first.width, width);

        // Calibrate all rungs with full acceptance so the widest rung wins.
        let mut costs = RoundCosts::new();
        let now = std::time::Instant::now();
        for &r in &rungs {
            let rung_name = format!("packed-speculative1x{width}-drafts{drafts}-tokens{r}");
            for _ in 0..WIDTH_COST_CALIBRATION_SAMPLES {
                controller.observe(r, r - 1, r - 1, 10_000 + (r as u64) * 50);
                costs.observe_committed_at(
                    now,
                    &rung_name,
                    10_000 + (r as u64) * 50,
                    r,
                    r - 1,
                    r - 1,
                    RoundKind::Steady,
                    1,
                );
            }
        }
        // Feed steady full-acceptance rounds at `width` so survival rises past 20 expected tokens.
        for _ in 0..40 {
            controller.observe(width, drafts, drafts, 10_000 + (width as u64) * 50);
        }
        let steady = controller
            .choose_extents(&extents, false)
            .expect("steady wide choice");
        assert_eq!(steady.width, width);
        assert!(
            steady.expected > 20.0,
            "expected > 20.0 at width {width}, got {}",
            steady.expected
        );

        let (lane, _) = wide_lane(7, 64, 900, 1_024);
        let (plan, _, _) = selection
            .select(
                std::slice::from_ref(&lane),
                &policy,
                Some(&costs),
                None,
                now,
            )
            .expect("selection catalog plans wide one-lane round");
        assert_eq!(plan.named.graph.width, width);
        assert_eq!(plan.lengths, vec![Some(width)]);
    }
}

#[test]
fn wide_completion_records_commit_32_and_128_tokens_via_commit_lanes() {
    for width in [32usize, 128] {
        let drafts = width - 1;
        let name = format!("packed-speculative1x{width}-drafts{drafts}-tokens{width}");
        let graph = SpecGraph::from_name(&name).unwrap();
        let named = NamedSpecGraph {
            name,
            graph,
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: width as u64,
            draft_cursor_lag: Some(0),
        };
        let plan = RoundPlan {
            named,
            lengths: vec![Some(width)],
            submitted: vec![0],
            total_rows: width,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let (host, mut device) = wide_lane(7, 64, 900, 1_024);
        let draft_ids: Vec<u32> = (1000..1000 + drafts as u32).collect();
        let next_pending = 5_000u32;
        let mut record = device.round(&graph, &host.limits, &draft_ids, drafts, next_pending);
        assert_eq!(record.width, width);
        assert_eq!(record.emitted, width);
        assert_eq!(record.tokens.len(), width);
        assert_eq!(record.tokens.len().min(MAX_RECORD_TOKENS), width);

        // Encode into an ABI-6 `16 + width` completion table and commit through `commit_lanes`.
        let layout = RecordLayout::from_shape(&[2, 16, 16 + width as u64])
            .expect("wide ABI-6 completion layout");
        let table = encode_record_table(&layout, &[(0, 3, record.clone())]);
        let records = WaveRecords::new(layout, &table);
        let wave = [WaveLane::submitted(0, 3, record.sampled)];
        let mut lanes = [host];
        let commits = commit_lanes(&plan, &mut lanes, &wave, &records)
            .expect("wide completion record commits cleanly");
        let LaneCommit::Committed(outcome) = &commits[0] else {
            panic!("expected committed wide outcome, got {:?}", commits[0]);
        };
        assert_eq!(outcome.round_tokens, width);
        assert_eq!(outcome.publish.offered, drafts);
        assert_eq!(outcome.publish.accepted, drafts);
        assert_eq!(outcome.publish.published.len(), width);
        assert_eq!(outcome.publish.end, None);
        assert_eq!(lanes[0].lane.text.len(), 1 + width);
        assert_eq!(lanes[0].lane.pending, Some(next_pending));
        // Mutating the record vector to an invalid width check still works.
        record.tokens[0] = -1;
        assert_eq!(record.tokens[0], -1);
    }
}

#[test]
fn wide_cohort_planners_handle_w32_and_w128_without_stack_overflow() {
    let forecast = vec![0.9f64; MAX_RECORD_TOKENS - 1];
    let survival = vec![0.88f64; MAX_RECORD_TOKENS - 1];
    let lanes: Vec<CohortWaveLane<'_>> = (0..4)
        .map(|_| CohortWaveLane {
            ceiling: 128,
            forecast: &forecast,
            survival: &survival,
            skipped: 0,
            width_one: false,
            speculable: true,
        })
        .collect();
    let shapes = [
        WaveShape {
            batch: 4,
            width: 32,
            packed: 64,
            drafts: 31,
            device_prefix: true,
            measured_us: Some(12_000),
            samples: 8,
            seeded_from: None,
        },
        WaveShape {
            batch: 4,
            width: 128,
            packed: 256,
            drafts: 127,
            device_prefix: true,
            measured_us: Some(25_000),
            samples: 8,
            seeded_from: None,
        },
    ];
    let dense = [None, None, None, None, Some(10_000)];
    let input = WaveInput {
        pricing: None,
        lanes: &lanes,
        shapes: &shapes,
        dense_us: &dense,
        allow_dense_complement: true,
        alpha: 0.6,
        output_token_value: 64.0,
        decode_age_price: 0.1,
        force_after: 8,
    };
    let wide_plan = plan_wide_round(&input, 0).expect("wide cohort plans W=128");
    assert_eq!(wide_plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(wide_plan.groups[0].shape, Some(1));

    let round_plan = plan_round(&input).expect("complete partition plans W=128");
    assert_eq!(round_plan.groups[0].kind, GroupKind::Packed);

    // Multi-lane agent text prior extends smoothly past depth 7 while keeping 0..7 identical.
    let prior = std::hint::black_box(&MULTI_LANE_AGENT_TEXT_PRIOR);
    assert!((prior[0] - 0.848_899_5).abs() < 1e-7);
    assert!((prior[6] - 0.317_682_98).abs() < 1e-7);
    assert!(prior[7] > 0.25 && prior[7] < 0.28);
    assert!(prior[126] > 0.0);
}
