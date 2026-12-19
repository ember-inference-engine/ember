//! Wide-horizon (`W = 16, 32, 64, 128`) unit tests for ABI-6 speculative decoding.

use super::*;
use crate::mtp_batch::{commit_lanes, LaneCommit, WaveLane, WaveRecords};
use crate::mtp_cohort::round::{
    plan_c4_round, plan_round, plan_wide_round, GroupKind, WaveInput, WaveLane as CohortWaveLane,
    WaveShape,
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
            sa_extension_depth: catalog.sa_extension_depth(),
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

fn wide_ladder_catalog(width: usize, rungs: &[(usize, &[usize])]) -> SpeculativeCatalog {
    let max_drafts = width - 1;
    let mut graphs = Vec::new();
    for &(batch, packed_list) in rungs {
        graphs.push(abi6_packed_graph(
            &format!("speculative{batch}x1"),
            1,
            false,
        ));
        for &packed in packed_list {
            let drafts = max_drafts.min(packed - 1);
            graphs.push(abi6_packed_graph(
                &format!("packed-speculative{batch}x{width}-drafts{drafts}-tokens{packed}"),
                width as u64,
                true,
            ));
        }
    }
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&abi6_model(graphs))
    else {
        panic!("wide ladder catalog for width {width} must be eligible");
    };
    catalog.with_sampler(SpecSampler::VocabularyUnfiltered)
}

#[test]
fn split_only_registered_geometry_qualifies_for_wide_cohorts() {
    // Same target shapes as the registered TP4 package, exported as split
    // pairs instead of fused graphs. Preserve each (B,W,D) family exactly.
    let mut proposals = std::collections::BTreeSet::new();
    let mut graphs = Vec::new();
    for op in include_str!("../../../../fixtures/mtp-wide-registered.tsv")
        .lines()
        .filter_map(|line| line.strip_prefix("official\t"))
    {
        if let Some(rung) = op.strip_prefix("packed-speculative") {
            let (family, _) = rung.split_once("-tokens").unwrap();
            if proposals.insert(family) {
                graphs.push(abi6_packed_graph(
                    &format!("packed-proposal{family}"),
                    8,
                    true,
                ));
            }
            graphs.push(abi6_packed_graph(&format!("packed-verify{rung}"), 8, true));
        } else {
            graphs.push(abi6_packed_graph(op, 1, false));
        }
    }
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&abi6_model(graphs))
    else {
        panic!("the registered geometry must admit paired split targets")
    };
    let catalog = catalog.with_sampler(SpecSampler::VocabularyUnfiltered);
    let policy = VerificationPolicy::for_catalog(&catalog);
    assert_eq!(policy.max_verification_tokens, 128);
    let (costs, reason) = seeded_dense_fallback(&policy, Some(&catalog));
    assert_eq!(
        (costs.cohort_mask_limit, costs.c4_policy),
        (32, true),
        "{reason}"
    );
    assert!(crowded::Pricing::for_boot(true, true, Some(&catalog)).is_some());
}

#[test]
fn cohort_defaults_admit_wide_w15_and_w16_ladders_past_512_rows() {
    // Exact `ignition.components.capacity.packed_speculative_shapes(64, W, P, 64)`
    // ladders for W=15 (P=256, 512, 1024) and W=16 (P=1024). Note that B=4/8
    // start at P=5/9 where drafts = min(W - 1, P - 1) < W - 1, and B=64 reaches
    // P=960/1024 > 512.
    let cases: &[(usize, usize, &[(usize, &[usize])])] = &[
        (
            15,
            256,
            &[
                (4, &[5, 9, 12, 17, 32, 60]),
                (8, &[9, 17, 24, 33, 46, 63, 87, 120]),
                (16, &[17, 24, 33, 46, 64, 89, 124, 173, 240]),
                (32, &[33, 55, 92, 153, 256]),
                (64, &[65, 92, 129, 182, 256]),
            ],
        ),
        (
            15,
            512,
            &[
                (4, &[5, 9, 17, 32, 60]),
                (8, &[9, 17, 24, 33, 63, 120]),
                (16, &[17, 24, 33, 46, 64, 89, 124, 240]),
                (32, &[33, 46, 64, 90, 126, 176, 246, 344, 480]),
                (64, &[65, 109, 182, 305, 512]),
            ],
        ),
        (
            15,
            1024,
            &[
                (4, &[5, 9, 17, 32, 60]),
                (8, &[9, 17, 24, 33, 63, 120]),
                (16, &[17, 24, 33, 46, 64, 124, 240]),
                (32, &[33, 46, 64, 90, 126, 176, 246, 344, 480]),
                (64, &[65, 91, 127, 178, 250, 350, 490, 686, 960]),
            ],
        ),
        (
            16,
            1024,
            &[
                (4, &[5, 9, 13, 18, 34, 64]),
                (8, &[9, 17, 24, 34, 66, 128]),
                (16, &[17, 33, 47, 66, 130, 256]),
                (32, &[33, 65, 92, 130, 183, 258, 512]),
                (64, &[65, 92, 129, 182, 258, 364, 514, 725, 1024]),
            ],
        ),
    ];

    for &(width, budget, rungs) in cases {
        let catalog = wide_ladder_catalog(width, rungs);
        let policy = VerificationPolicy::for_catalog(&catalog);
        assert_eq!(policy.draft_tokens, width - 1);
        assert!(policy.max_verification_tokens <= budget);
        let (costs, reason) = seeded_dense_fallback(&policy, Some(&catalog));
        assert_eq!(
            (costs.cohort_mask_limit, costs.wide_cohort, costs.c4_policy),
            (64, true, true),
            "W={width} P={budget}: {reason}"
        );
        assert_eq!(
            reason.to_string(),
            format!(
                "graphs: B8/16/32/64 W1 + packed W{width} ladder; vocabulary-parallel verifier"
            )
        );
    }

    // A >2:1 gap in a wide ladder still fails closed to the narrow cap.
    let gapped = wide_ladder_catalog(
        15,
        &[
            (4, &[5, 9, 17, 32, 60]),
            (8, &[9, 17, 24, 33, 63, 120]),
            (16, &[17, 24, 33, 124, 240]),
            (32, &[33, 46, 64, 90, 126, 176, 246, 344, 480]),
            (64, &[65, 109, 182, 305, 512]),
        ],
    );
    let policy = VerificationPolicy::for_catalog(&gapped);
    let (costs, reason) = seeded_dense_fallback(&policy, Some(&gapped));
    assert_eq!(
        costs.cohort_mask_limit,
        crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT
    );
    assert!(!costs.wide_cohort);
    assert_eq!(reason.to_string(), "gap: B16/W15/P33..124 steps over 2:1");

    // Missing B64 keeps the qualified B8/16/32 wide cap at 32.
    let no_b64 = wide_ladder_catalog(
        15,
        &[
            (4, &[5, 9, 17, 32, 60]),
            (8, &[9, 17, 24, 33, 63, 120]),
            (16, &[17, 24, 33, 46, 64, 89, 124, 240]),
            (32, &[33, 46, 64, 90, 126, 176, 246, 344, 480]),
        ],
    );
    let policy32 = VerificationPolicy::for_catalog(&no_b64);
    let (costs32, reason32) = seeded_dense_fallback(&policy32, Some(&no_b64));
    assert_eq!(
        (
            costs32.cohort_mask_limit,
            costs32.wide_cohort,
            costs32.c4_policy
        ),
        (32, true, true)
    );
    assert_eq!(
        reason32.to_string(),
        "graphs: B8/16/32 W1 + packed W15 ladder; vocabulary-parallel verifier"
    );

    // Hybrid catalogue (`B1/W15` + complete `B4..64/W8` ladder) keeps W8 wide admission.
    let mut hybrid_graphs = Vec::new();
    hybrid_graphs.push(abi6_packed_graph("speculative1x1", 1, false));
    hybrid_graphs.push(abi6_packed_graph(
        "packed-speculative1x15-drafts14-tokens15",
        15,
        true,
    ));
    for &(batch, packed_list) in &[
        (4usize, &[5usize, 8, 13, 20, 32][..]),
        (8, &[9, 12, 15, 19, 24, 31, 39, 50, 64]),
        (16, &[17, 22, 28, 36, 47, 61, 78, 100, 128]),
        (32, &[33, 43, 55, 71, 92, 119, 153, 198, 256]),
        (64, &[65, 92, 129, 182, 256]),
    ] {
        hybrid_graphs.push(abi6_packed_graph(
            &format!("speculative{batch}x1"),
            1,
            false,
        ));
        for &packed in packed_list {
            hybrid_graphs.push(abi6_packed_graph(
                &format!("packed-speculative{batch}x8-drafts7-tokens{packed}"),
                8,
                true,
            ));
        }
    }
    let PackageEligibility::Eligible(hybrid) =
        SpeculativeCatalog::classify(&abi6_model(hybrid_graphs))
    else {
        panic!("hybrid catalog must be eligible");
    };
    let hybrid = hybrid.with_sampler(SpecSampler::VocabularyUnfiltered);
    let hybrid_policy = VerificationPolicy::for_catalog(&hybrid);
    let (hybrid_costs, hybrid_reason) = seeded_dense_fallback(&hybrid_policy, Some(&hybrid));
    assert_eq!(
        (
            hybrid_costs.cohort_mask_limit,
            hybrid_costs.wide_cohort,
            hybrid_costs.c4_policy
        ),
        (64, true, true),
        "hybrid: {hybrid_reason}"
    );
    assert_eq!(
        hybrid_reason.to_string(),
        "graphs: B8/16/32/64 W1 + packed W8 ladder; vocabulary-parallel verifier"
    );
}

#[test]
fn cohort_defaults_admit_c128_and_c256_packages_only_with_a_wider_graph_budget() {
    // Exact `ignition.components.capacity.packed_speculative_shapes(N, 8, P, G)`
    // ladders at runtime `5952b3e7` (MAX_CONCURRENCY 512, BATCH_CAPACITIES up
    // to 512). Export 7 signs `--max-concurrency 64`, capacity 256, budget 80.
    // A wide package spends the same budget over more batches, so B8 loses
    // its P19 rung at budget 80 and the whole cohort falls back to narrow
    // (#998: the package `max_active` above 64).
    let c128_budget80: &[(usize, &[usize])] = &[
        (1, &[2, 3, 4, 6, 8]),
        (2, &[3, 4, 5, 7, 11, 16]),
        (4, &[5, 8, 10, 13, 20, 32]),
        (6, &[7, 11, 14, 18, 29, 37, 48]),
        (8, &[9, 12, 15, 24, 31, 39, 50, 64]),
        (12, &[13, 21, 27, 35, 45, 58, 75, 96]),
        (16, &[17, 22, 28, 36, 47, 61, 78, 100, 128]),
        (24, &[25, 32, 42, 54, 69, 89, 115, 149, 192]),
        (32, &[33, 43, 55, 71, 92, 119, 153, 198, 256]),
        (64, &[65, 92, 129, 182, 256]),
        (96, &[97, 124, 158, 201, 256]),
        (128, &[129, 182, 256]),
    ];
    let c128_budget96: &[(usize, &[usize])] = &[
        (1, &[2, 3, 4, 5, 6, 8]),
        (2, &[3, 4, 5, 7, 9, 11, 13, 16]),
        (4, &[5, 6, 8, 10, 13, 16, 20, 25, 32]),
        (6, &[7, 9, 11, 14, 18, 23, 29, 37, 48]),
        (8, &[9, 12, 15, 19, 24, 31, 39, 50, 64]),
        (12, &[13, 17, 21, 27, 35, 45, 58, 75, 96]),
        (16, &[17, 22, 28, 36, 47, 61, 78, 100, 128]),
        (24, &[25, 32, 42, 54, 69, 89, 115, 149, 192]),
        (32, &[33, 43, 55, 71, 92, 119, 153, 198, 256]),
        (64, &[65, 77, 92, 109, 129, 153, 182, 216, 256]),
        (96, &[97, 124, 158, 201, 256]),
        (128, &[129, 153, 182, 216, 256]),
    ];
    // C256 needs capacity above 256: at 256 the B256 tier has no P257 rung.
    let c256_capacity1024_budget128: &[(usize, &[usize])] = &[
        (1, &[2, 3, 4, 5, 6, 7, 8]),
        (2, &[3, 4, 5, 6, 7, 9, 11, 13, 16]),
        (4, &[5, 6, 7, 8, 10, 13, 16, 20, 25, 32]),
        (6, &[7, 9, 11, 14, 18, 23, 29, 37, 48]),
        (8, &[9, 10, 12, 15, 19, 24, 31, 39, 50, 64]),
        (12, &[13, 15, 17, 21, 27, 35, 45, 58, 75, 96]),
        (16, &[17, 22, 28, 36, 47, 61, 78, 100, 128]),
        (24, &[25, 32, 37, 42, 54, 69, 89, 115, 149, 192]),
        (32, &[33, 43, 55, 71, 92, 119, 153, 198, 256]),
        (64, &[65, 84, 109, 141, 182, 236, 305, 395, 512]),
        (96, &[97, 126, 163, 211, 273, 354, 458, 593, 768]),
        (128, &[129, 167, 216, 280, 363, 471, 610, 790, 1024]),
        (192, &[193, 238, 293, 361, 445, 548, 675, 831, 1024]),
        (256, &[257, 305, 363, 432, 513, 610, 725, 862, 1024]),
    ];
    let cases: &[(&str, &[(usize, &[usize])], usize, usize, &str)] = &[
        (
            "C128 P256 G80",
            c128_budget80,
            256,
            crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT,
            "gap: B8/W8/P15..24 steps over 3:2",
        ),
        (
            "C128 P256 G96",
            c128_budget96,
            256,
            128,
            "graphs: B8..128 W1 + packed W8 ladder; vocabulary-parallel verifier",
        ),
        (
            "C256 P1024 G128",
            c256_capacity1024_budget128,
            1024,
            256,
            "graphs: B8..256 W1 + packed W8 ladder; vocabulary-parallel verifier",
        ),
    ];
    for &(label, rungs, tokens, cap, expected) in cases {
        let catalog = wide_ladder_catalog(8, rungs);
        let policy = VerificationPolicy::for_catalog(&catalog);
        assert_eq!(policy.max_verification_tokens, tokens, "{label}");
        let (costs, reason) = seeded_dense_fallback(&policy, Some(&catalog));
        assert_eq!(costs.cohort_mask_limit, cap, "{label}: {reason}");
        assert_eq!(
            costs.wide_cohort,
            cap > crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT,
            "{label}"
        );
        assert_eq!(reason.to_string(), expected, "{label}");
    }
}

#[test]
fn c4_policy_plans_wide_w15_reserving_rung() {
    let forecast = vec![0.75f64; 14];
    let survival = vec![0.70f64; 14];
    let lanes: Vec<CohortWaveLane<'_>> = (0..4)
        .map(|_| CohortWaveLane {
            ceiling: 15,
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
            width: 15,
            packed: 5,
            drafts: 4,
            device_prefix: true,
            measured_us: None,
            samples: 0,
            seeded_from: None,
        },
        WaveShape {
            batch: 4,
            width: 15,
            packed: 9,
            drafts: 8,
            device_prefix: true,
            measured_us: None,
            samples: 0,
            seeded_from: None,
        },
        WaveShape {
            batch: 4,
            width: 15,
            packed: 17,
            drafts: 14,
            device_prefix: true,
            measured_us: Some(13_000),
            samples: 8,
            seeded_from: None,
        },
    ];
    let dense = [None; 5];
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
    let plan = plan_c4_round(&input, 512).expect("W=15 C4 reserving rung plans");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(
        plan.groups[0].shape,
        Some(1),
        "P9 is the smallest >= 8 rung"
    );
    assert_eq!(
        plan.groups[0].lengths,
        [9, 9, 9, 9],
        "device-prefix P9 stages min(ceiling, width, packed) per lane"
    );
}

#[test]
fn cohort_defaults_admit_export2_d5_w6_wide_ladders_and_c4() {
    // Export 2+ `D=5 / W=6` ladders at C64 (P256), C128 (P384), and C256 (P1024),
    // including split-only `packed-proposal*x6-drafts5` + `packed-verify*x6-drafts5-tokens*`.
    let d5_c64: &[(usize, &[usize])] = &[
        (4, &[5, 6, 8, 10, 13, 17, 24]),
        (8, &[9, 12, 16, 22, 32, 48]),
        (16, &[17, 24, 34, 48, 68, 96]),
        (32, &[33, 48, 68, 96, 136, 192]),
        (64, &[65, 96, 136, 192, 256]),
    ];
    let d5_c128: &[(usize, &[usize])] = &[
        (4, &[5, 6, 8, 10, 13, 17, 24]),
        (8, &[9, 12, 16, 22, 32, 48]),
        (16, &[17, 24, 34, 48, 68, 96]),
        (32, &[33, 48, 68, 96, 136, 192]),
        (64, &[65, 96, 136, 192, 272, 384]),
        (128, &[129, 182, 256, 384]),
    ];
    let d5_c256: &[(usize, &[usize])] = &[
        (4, &[5, 6, 8, 10, 13, 17, 24]),
        (8, &[9, 12, 16, 22, 32, 48]),
        (16, &[17, 24, 34, 48, 68, 96]),
        (32, &[33, 48, 68, 96, 136, 192]),
        (64, &[65, 96, 136, 192, 272, 384]),
        (128, &[129, 182, 256, 362, 512, 768]),
        (256, &[257, 362, 512, 724, 1024]),
    ];

    for &(label, rungs, expected_cap, expected_reason) in &[
        (
            "Export2 D=5/W=6 C64",
            d5_c64,
            64usize,
            "graphs: B8/16/32/64 W1 + packed W6 ladder; vocabulary-parallel verifier",
        ),
        (
            "Export2 D=5/W=6 C128",
            d5_c128,
            128usize,
            "graphs: B8..128 W1 + packed W6 ladder; vocabulary-parallel verifier",
        ),
        (
            "Export2 D=5/W=6 C256",
            d5_c256,
            256usize,
            "graphs: B8..256 W1 + packed W6 ladder; vocabulary-parallel verifier",
        ),
    ] {
        let catalog = wide_ladder_catalog(6, rungs);
        let policy = VerificationPolicy::for_catalog(&catalog);
        assert_eq!(policy.draft_tokens, 5, "{label}");
        let (costs, reason) = seeded_dense_fallback(&policy, Some(&catalog));
        assert_eq!(
            (costs.cohort_mask_limit, costs.wide_cohort, costs.c4_policy),
            (expected_cap, true, true),
            "{label}: {reason}"
        );
        assert_eq!(reason.to_string(), expected_reason, "{label}");
    }

    // Split-only Export 2+ `D=5 / W=6` catalog also unlocks wide cohorts and C4.
    let mut split_graphs = Vec::new();
    for &(batch, packed_list) in d5_c64 {
        split_graphs.push(abi6_packed_graph(
            &format!("speculative{batch}x1"),
            1,
            false,
        ));
        split_graphs.push(abi6_packed_graph(
            &format!("packed-proposal{batch}x6-drafts5"),
            6,
            true,
        ));
        for &packed in packed_list {
            let drafts = 5usize.min(packed - 1);
            if drafts == 5 {
                split_graphs.push(abi6_packed_graph(
                    &format!("packed-verify{batch}x6-drafts5-tokens{packed}"),
                    6,
                    true,
                ));
            } else {
                split_graphs.push(abi6_packed_graph(
                    &format!("packed-proposal{batch}x6-drafts{drafts}"),
                    6,
                    true,
                ));
                split_graphs.push(abi6_packed_graph(
                    &format!("packed-verify{batch}x6-drafts{drafts}-tokens{packed}"),
                    6,
                    true,
                ));
            }
        }
    }
    let PackageEligibility::Eligible(split_d5) =
        SpeculativeCatalog::classify(&abi6_model(split_graphs))
    else {
        panic!("split-only D=5/W=6 catalog must be eligible");
    };
    let split_d5 = split_d5.with_sampler(SpecSampler::VocabularyUnfiltered);
    let split_policy = VerificationPolicy::for_catalog(&split_d5);
    assert_eq!(split_policy.draft_tokens, 5);
    let (split_costs, split_reason) = seeded_dense_fallback(&split_policy, Some(&split_d5));
    assert_eq!(
        (
            split_costs.cohort_mask_limit,
            split_costs.wide_cohort,
            split_costs.c4_policy
        ),
        (64, true, true),
        "split-only D=5/W=6: {split_reason}"
    );

    // Narrower budget (`draft_tokens = 4`, i.e. W=5 / W=4) still fails closed.
    let narrow_policy = VerificationPolicy {
        draft_tokens: 4,
        ..split_policy
    };
    let (narrow_costs, narrow_reason) = seeded_dense_fallback(&narrow_policy, Some(&split_d5));
    assert_eq!(
        (
            narrow_costs.cohort_mask_limit,
            narrow_costs.wide_cohort,
            narrow_costs.c4_policy
        ),
        (crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT, false, false)
    );
    assert_eq!(narrow_reason.to_string(), "missing: five-draft budget");

    // A >3:2 gap in a W=6 ladder fails closed with W6 diagnostics.
    let gapped_d5 = wide_ladder_catalog(
        6,
        &[
            (4, &[5, 6, 8, 10, 13, 17, 24]),
            (8, &[9, 12, 32, 48]),
            (16, &[17, 24, 34, 48, 68, 96]),
            (32, &[33, 48, 68, 96, 136, 192]),
        ],
    );
    let gapped_policy = VerificationPolicy::for_catalog(&gapped_d5);
    let (gapped_costs, gapped_reason) = seeded_dense_fallback(&gapped_policy, Some(&gapped_d5));
    assert_eq!(
        (
            gapped_costs.cohort_mask_limit,
            gapped_costs.wide_cohort,
            gapped_costs.c4_policy
        ),
        (crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT, false, true)
    );
    assert_eq!(
        gapped_reason.to_string(),
        "gap: B8/W6/P12..32 steps over 3:2"
    );

    // Missing B8 on a D=5/W=6 boot (with >= 128-row verification budget) reports
    // `missing: B8/W6/P9` (not `W8`), and missing B4 reserving rungs (`P >= 8`)
    // disables only `c4_policy`.
    let no_b8_d5 = wide_ladder_catalog(
        6,
        &[
            (4, &[5, 8, 12, 24]),
            (8, &[]),
            (16, &[17, 24, 34, 48, 96]),
            (32, &[33, 48, 68, 96, 136, 192]),
        ],
    );
    let no_b8_policy = VerificationPolicy::for_catalog(&no_b8_d5);
    let (no_b8_costs, no_b8_reason) = seeded_dense_fallback(&no_b8_policy, Some(&no_b8_d5));
    assert_eq!(
        (no_b8_costs.cohort_mask_limit, no_b8_costs.c4_policy),
        (crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT, true)
    );
    assert_eq!(no_b8_reason.to_string(), "missing: B8/W6/P9");

    let no_c4_d5 = wide_ladder_catalog(
        6,
        &[
            (4, &[5, 6]),
            (8, &[9, 12, 16, 22, 32, 48]),
            (16, &[17, 24, 34, 48, 68, 96]),
            (32, &[33, 48, 68, 96, 136, 192]),
            (64, &[65, 96, 136, 192, 256]),
        ],
    );
    let no_c4_policy = VerificationPolicy::for_catalog(&no_c4_d5);
    let (no_c4_costs, no_c4_reason) = seeded_dense_fallback(&no_c4_policy, Some(&no_c4_d5));
    assert_eq!(
        (
            no_c4_costs.cohort_mask_limit,
            no_c4_costs.wide_cohort,
            no_c4_costs.c4_policy
        ),
        (64, true, false),
        "no B4 P>=8: {no_c4_reason}"
    );
}

#[test]
fn cohort_defaults_admit_intermediate_d6_w7_wide_ladders_and_c4() {
    // Intermediate `D = 6 / W = 7` ladders are wide-cohort and C4 eligible
    // (`draft_tokens >= 5`, `width >= C4_POLICY_MIN_WIDTH`), and pin missing-graph
    // diagnostics to `W7` via the `MIN_WIDE_COHORT_WIDTH..8` fallback.
    let w7 = wide_ladder_catalog(
        7,
        &[
            (4, &[5, 6, 8, 12, 18, 28]),
            (8, &[9, 13, 19, 28, 40, 56]),
            (16, &[17, 25, 37, 55, 80, 112]),
            (32, &[33, 48, 72, 108, 160, 224]),
            (64, &[65, 96, 144, 216, 256]),
        ],
    );
    let w7_policy = VerificationPolicy::for_catalog(&w7);
    assert_eq!(w7_policy.draft_tokens, 6);
    let (w7_costs, w7_reason) = seeded_dense_fallback(&w7_policy, Some(&w7));
    assert_eq!(
        (
            w7_costs.cohort_mask_limit,
            w7_costs.wide_cohort,
            w7_costs.c4_policy
        ),
        (64, true, true),
        "W=7/D=6 wide ladder: {w7_reason}"
    );

    let no_b8_w7 = wide_ladder_catalog(
        7,
        &[
            (4, &[5, 8, 14, 28]),
            (8, &[]),
            (16, &[17, 25, 37, 55, 112]),
            (32, &[33, 48, 72, 108, 160, 224]),
        ],
    );
    let no_b8_w7_policy = VerificationPolicy::for_catalog(&no_b8_w7);
    let (no_b8_w7_costs, no_b8_w7_reason) =
        seeded_dense_fallback(&no_b8_w7_policy, Some(&no_b8_w7));
    assert_eq!(
        (no_b8_w7_costs.cohort_mask_limit, no_b8_w7_costs.c4_policy),
        (crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT, true)
    );
    assert_eq!(no_b8_w7_reason.to_string(), "missing: B8/W7/P9");

    // Exact C4 gate enforcement (`docs/c4-graph-policy.md`):
    // 1. On `W = 8` catalogues, only `(packed, drafts) == (8, 7)` is admitted,
    //    so `B4/W8/P9/D7` alone is refused.
    let w8_p9_only = wide_ladder_catalog(
        8,
        &[
            (4, &[5, 6, 9, 13, 19, 28, 32]),
            (8, &[9, 13, 19, 28, 42, 60, 64]),
            (16, &[17, 25, 37, 55, 82, 120, 128]),
            (32, &[33, 49, 73, 109, 160, 224, 256]),
        ],
    );
    let w8_p9_policy = VerificationPolicy::for_catalog(&w8_p9_only);
    let (w8_p9_costs, w8_p9_reason) = seeded_dense_fallback(&w8_p9_policy, Some(&w8_p9_only));
    assert_eq!(
        (
            w8_p9_costs.cohort_mask_limit,
            w8_p9_costs.wide_cohort,
            w8_p9_costs.c4_policy
        ),
        (32, true, false),
        "W=8 B4/P9/D7 without exact B4/W8/P8/D7 must refuse C4: {w8_p9_reason}"
    );

    // 2. On non-W8 catalogues (`W = 7`), `drafts == (W - 1).min(P - 1)` is exact,
    //    so `B4/W7/P8/D5` (short drafts=5 instead of 6) refuses C4 admission.
    let mut short_draft_graphs = vec![
        abi6_packed_graph("speculative4x1", 1, false),
        abi6_packed_graph("packed-proposal4x7-drafts5", 7, true),
        abi6_packed_graph("packed-verify4x7-drafts5-tokens8", 7, true),
    ];
    for &(batch, packed_list) in &[
        (8usize, &[9usize, 13, 19, 28, 40, 56][..]),
        (16, &[17, 25, 37, 55, 80, 112]),
        (32, &[33, 48, 72, 108, 160, 224]),
    ] {
        short_draft_graphs.push(abi6_packed_graph(
            &format!("speculative{batch}x1"),
            1,
            false,
        ));
        short_draft_graphs.push(abi6_packed_graph(
            &format!("packed-proposal{batch}x7-drafts6"),
            7,
            true,
        ));
        for &packed in packed_list {
            let drafts = 6usize.min(packed - 1);
            short_draft_graphs.push(abi6_packed_graph(
                &format!("packed-verify{batch}x7-drafts{drafts}-tokens{packed}"),
                7,
                true,
            ));
        }
    }
    let PackageEligibility::Eligible(w7_short_drafts) =
        SpeculativeCatalog::classify(&abi6_model(short_draft_graphs))
    else {
        panic!("W=7 ladder with B4/W7/P8/D5 must classify as eligible");
    };
    let w7_short_drafts = w7_short_drafts.with_sampler(SpecSampler::VocabularyUnfiltered);
    let w7_short_policy = VerificationPolicy::for_catalog(&w7_short_drafts);
    assert_eq!(w7_short_policy.draft_tokens, 6);
    let (w7_short_costs, w7_short_reason) =
        seeded_dense_fallback(&w7_short_policy, Some(&w7_short_drafts));
    assert_eq!(
        (
            w7_short_costs.cohort_mask_limit,
            w7_short_costs.wide_cohort,
            w7_short_costs.c4_policy
        ),
        (32, true, false),
        "B4/W7/P8/D5 must fail exact drafts == (W-1).min(P-1) C4 gate: {w7_short_reason}"
    );
    // Regression for `#2390 rev 9393 NOTE 3`: `SelectionCatalog::policy_max_width`
    // must use the exact catalog-validated `sa_extension_depth` (`0` for non-SA
    // `packed-verify4x7-drafts5-tokens8`) rather than inflating by 1.
    assert_eq!(w7_short_drafts.sa_extension_depth(), 0);
    let short_selection = SelectionCatalog {
        graphs: w7_short_drafts.planning_graphs(),
        host_staged_engram: w7_short_drafts.host_staged_engram(),
        prior_packed: ROUND_COST_PRIOR_PACKED,
        decision_id: None,
        sa_extension_depth: w7_short_drafts.sa_extension_depth(),
    };
    let short_d5_policy = VerificationPolicy {
        draft_tokens: 5,
        ..w7_short_policy
    };
    assert_eq!(
        short_selection.policy_max_width(&short_d5_policy, false),
        6,
        "non-SA B4/W7/P8/D5 verifier must not inflate SelectionCatalog::policy_max_width above D+1"
    );

    // 3. Both branches enforce `g.width <= max_width` (`(draft_tokens + 1).min(MAX_SPECULATIVE_WIDTH)`),
    //    so the exact `B4/W9/P9/D8` catalogue admits C4 when `D = 8` (`max_width = 9`, positive
    //    control) and refuses C4 admission when `D = 6` (`max_width = 7`, negative gate).
    let mut over_max_width_graphs = vec![
        abi6_packed_graph("speculative4x1", 1, false),
        abi6_packed_graph("packed-proposal4x9-drafts8", 9, true),
        abi6_packed_graph("packed-verify4x9-drafts8-tokens9", 9, true),
    ];
    for &(batch, packed_list) in &[
        (8usize, &[9usize, 13, 19, 28, 40, 56][..]),
        (16, &[17, 25, 37, 55, 80, 112]),
        (32, &[33, 48, 72, 108, 160, 224]),
    ] {
        over_max_width_graphs.push(abi6_packed_graph(
            &format!("speculative{batch}x1"),
            1,
            false,
        ));
        over_max_width_graphs.push(abi6_packed_graph(
            &format!("packed-proposal{batch}x7-drafts6"),
            7,
            true,
        ));
        for &packed in packed_list {
            let drafts = 6usize.min(packed - 1);
            over_max_width_graphs.push(abi6_packed_graph(
                &format!("packed-verify{batch}x7-drafts{drafts}-tokens{packed}"),
                7,
                true,
            ));
        }
    }
    let PackageEligibility::Eligible(w9_catalogue) =
        SpeculativeCatalog::classify(&abi6_model(over_max_width_graphs))
    else {
        panic!("W=7 ladder with B4/W9/P9/D8 must classify as eligible");
    };
    let w9_catalogue = w9_catalogue.with_sampler(SpecSampler::VocabularyUnfiltered);

    let mut d8_policy = VerificationPolicy::for_catalog(&w9_catalogue);
    d8_policy.draft_tokens = 8;
    let (w9_under_d8_costs, w9_under_d8_reason) =
        seeded_dense_fallback(&d8_policy, Some(&w9_catalogue));
    assert_eq!(
        (
            w9_under_d8_costs.cohort_mask_limit,
            w9_under_d8_costs.wide_cohort,
            w9_under_d8_costs.c4_policy
        ),
        (32, true, true),
        "positive control: B4/W9/P9/D8 must admit C4 when boot draft_tokens=8 sets max_width=9 (wide_cohort: {w9_under_d8_reason})"
    );

    let mut d6_policy = VerificationPolicy::for_catalog(&w9_catalogue);
    d6_policy.draft_tokens = 6;
    let (w9_over_d6_costs, w9_over_d6_reason) =
        seeded_dense_fallback(&d6_policy, Some(&w9_catalogue));
    assert_eq!(
        (
            w9_over_d6_costs.cohort_mask_limit,
            w9_over_d6_costs.wide_cohort,
            w9_over_d6_costs.c4_policy
        ),
        (32, true, false),
        "B4/W9/P9/D8 must be rejected by the C4 `g.width <= max_width` gate when boot draft_tokens=6 caps max_width=7 (wide_cohort: {w9_over_d6_reason})"
    );
}
