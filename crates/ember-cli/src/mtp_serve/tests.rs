//! Unit and device-fixture tests for the speculative serving surface.
//! Moved verbatim from the inline `tests` module (split wave 6).
use super::*;
use crate::mtp_cohort::spec_wave_groups;
use ember_core::contract::{
    CacheContract, ContractInput, FrontendContract, PageTableView, VisionCapacity,
};
use ember_core::mtp::{DeviceLane, End};

const EOS: u32 = 248044;
const VOCAB: u32 = 248320;

/// The measured 15-input operation, exactly as the gb202 contracts declare
/// it. A test that changes one field starts from this and mutates the field
/// under test.
fn speculative(name: &str) -> GraphContract {
    let inputs = REQUIRED_INPUTS
        .iter()
        .map(|required| ContractInput {
            name: required.buffer.to_string(),
            source: required.source,
            indexing: required.indexing,
            value_offset: 0,
            padding: required.padding,
            tensor: None,
        })
        .collect();
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: SPECULATIVE_KIND,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs,
    }
}

fn model(graphs: Vec<GraphContract>) -> ModelContract {
    ModelContract {
        version: 4,
        vocabulary: VOCAB as u64,
        vision: VisionCapacity::default(),
        cache: CacheContract {
            page_tokens: 128,
            page_tables: vec![
                PageTableView {
                    buffer: "page_tables".to_string(),
                    page_offset: 0,
                },
                PageTableView {
                    buffer: "draft_page_tables".to_string(),
                    page_offset: 1,
                },
            ],
            regions: 2,
        },
        frontend: FrontendContract::default(),
        audio: None,
        graphs,
    }
}

/// The upstream ABI-6 packed shape: the same 15 bindings, but the exact
/// `query_lengths` row is replaced by an immutable int32 ceiling row the
/// captured program allocates within.
fn speculative_device(name: &str) -> GraphContract {
    let mut graph = speculative(name);
    for input in &mut graph.inputs {
        if input.name == "query_lengths" {
            input.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
            input.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
        }
    }
    graph
}

fn push_plan_buffer(plan: &mut LoadPlan, name: &str, shape: &[u64], dtype: &str) {
    let width = match dtype {
        "int64" | "float64" => 8,
        _ => 4,
    };
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity: shape.iter().product::<u64>() * width,
        dtype: dtype.to_string(),
        shape: shape.to_vec(),
        device: None,
        offset: None,
        arena_selector: None,
    });
}

/// A load plan that backs the synthetic catalog. Host-allocated catalogs
/// get `query_lengths`; device-prefix catalogs get
/// `speculative_prefix_limits` and (when asked) `proposal_confidence`.
fn synthetic_plan(
    graphs: &[GraphContract],
    with_prefix: bool,
    with_confidence: bool,
    confidence_shape: &[u64],
    prefix_dtype: &str,
) -> LoadPlan {
    let mut plan = LoadPlan {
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
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };
    for required in REQUIRED_INPUTS.iter() {
        if required.source == 14 || required.source == 5 {
            continue;
        }
        if required.buffer == "request_state_rows" {
            // The package declares one int64 block per request; the block
            // width is the catalogue-wide execution extent.
            push_plan_buffer(&mut plan, required.buffer, &[32, 8], "int64");
            continue;
        }
        push_plan_buffer(&mut plan, required.buffer, &[32], "int32");
    }
    let device_prefix = graphs.iter().any(|graph| {
        graph
            .inputs
            .iter()
            .any(ContractInput::is_speculative_prefix_limit)
    });
    let host_prefix = graphs.iter().any(|graph| {
        !graph
            .inputs
            .iter()
            .any(ContractInput::is_speculative_prefix_limit)
    });
    if host_prefix {
        push_plan_buffer(&mut plan, "query_lengths", &[32], "int32");
    }
    if device_prefix && with_prefix {
        push_plan_buffer(
            &mut plan,
            ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
            &[32],
            prefix_dtype,
        );
    }
    push_plan_buffer(&mut plan, "page_tables", &[32, 8], "int32");
    push_plan_buffer(&mut plan, "draft_page_tables", &[32, 8], "int32");
    push_plan_buffer(&mut plan, "completion_records", &[2, 16, 24], "int64");
    if with_confidence {
        push_plan_buffer(
            &mut plan,
            "proposal_confidence",
            confidence_shape,
            "float32",
        );
    }
    plan
}

fn payload2_facts() -> SpecPackageFacts {
    SpecPackageFacts {
        manifest_version: 2,
        execution_abi: Some(6),
        contract_version: Some(3),
        package_identity: "synthetic-dsv41".to_string(),
        serving_model_id: "DeepSeek-V4.1-Flash".to_string(),
        serving_identity: "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
            .to_string(),
        tokenizer_id_space: VOCAB,
        eos_ids: vec![u64::from(EOS)],
        declared_widths: (1..=8).collect(),
        token_capacity: 128,
        proposal_source: "mtp".to_string(),
        state_rows: 16,
        pages: 64,
        page_tokens: 128,
        ..SpecPackageFacts::default()
    }
}

fn words(record: &Record) -> [i64; 24] {
    let mut w = [0i64; 24];
    w[0] = record.generation;
    w[1] = record.sequence;
    w[2] = record.consumed;
    w[3] = record.generated;
    w[4] = record.sampled;
    w[5] = record.status;
    w[6] = record.error;
    w[8] = record.emitted as i64;
    w[9] = record.offered as i64;
    w[10] = record.accepted as i64;
    w[11] = record.copy_mask as i64;
    w[12] = -1;
    w[13] = record.draft_cursor;
    w[15] = record.width as i64;
    w[16..24].copy_from_slice(&record.tokens);
    w
}

fn put_record(
    table: &mut [u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
    record: &Record,
) {
    let offset = layout.row_offset(frame, slot).unwrap();
    let bytes: Vec<u8> = words(record)
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    table[offset..offset + bytes.len()].copy_from_slice(&bytes);
}

fn admission(generation: i64, prompt: usize, first: u32) -> Record {
    let mut tokens = [-1i64; 8];
    tokens[0] = first as i64;
    Record {
        generation,
        sequence: 5,
        consumed: prompt as i64,
        generated: 1,
        sampled: first as i64,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: prompt as i64 - 1,
        width: 1,
        tokens,
    }
}

fn lane(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    context: usize,
) -> Result<(ServingLane, DeviceLane)> {
    let record = admission(generation, prompt, first);
    let host = ServingLane::from_admission_record(
        &record,
        generation,
        prompt,
        first,
        budget,
        context,
        vec![EOS],
        EosPolicy::default(),
        VOCAB,
        false,
        false,
    )?;
    let device = DeviceLane::new(generation, 5, prompt, first, &host.limits);
    Ok((host, device))
}

fn packed_catalog(names: &[&str]) -> SpeculativeCatalog {
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model(
        names.iter().map(|name| speculative(name)).collect(),
    )) else {
        panic!("synthetic packed catalog must be eligible: {names:?}");
    };
    catalog
}

pub(crate) fn packed_device_catalog(names: &[&str]) -> SpeculativeCatalog {
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model(
        names.iter().map(|name| speculative_device(name)).collect(),
    )) else {
        panic!("synthetic device-prefix catalog must be eligible: {names:?}");
    };
    catalog
}

fn full_packed_catalog() -> SpeculativeCatalog {
    packed_catalog(&[
        "packed-speculative32x8-drafts7-tokens128",
        "packed-speculative32x4-drafts3-tokens64",
        "packed-speculative32x1-drafts0-tokens32",
        "packed-speculative16x8-drafts7-tokens128",
        "packed-speculative16x1-drafts0-tokens16",
    ])
}

pub(crate) fn lanes(count: usize, budget: usize, context: usize) -> Vec<ServingLane> {
    (0..count)
        .map(|index| {
            lane(
                index as i64 + 1,
                10 + index,
                700 + index as u32,
                budget,
                context,
            )
            .expect("synthetic lane admits")
            .0
        })
        .collect()
}

/// A lane together with the device transaction state a synthetic round
/// advances. The multi-round policy tests need both halves.
fn lane_pairs(count: usize) -> (Vec<ServingLane>, Vec<DeviceLane>) {
    let mut hosts = Vec::with_capacity(count);
    let mut devices = Vec::with_capacity(count);
    for index in 0..count {
        let (host, device) = lane(index as i64 + 1, 10 + index, 700 + index as u32, 64, 512)
            .expect("synthetic lane admits");
        hosts.push(host);
        devices.push(device);
    }
    (hosts, devices)
}

/// The reference-packed geometry at C32: a width-one continuation exists at
/// the full admission batch, while the draft-bearing graphs stop at batch
/// 16 because a packed graph needs `P > B` rows.
fn c32_catalog() -> SpeculativeCatalog {
    packed_catalog(&[
        "packed-speculative32x1-drafts0-tokens32",
        "packed-speculative16x8-drafts7-tokens61",
        "packed-speculative16x4-drafts3-tokens32",
        "packed-speculative16x1-drafts0-tokens16",
    ])
}

fn c32_policy(catalog: &SpeculativeCatalog) -> VerificationPolicy {
    VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(catalog)
    .expect("the C32 policy is valid")
}

#[test]
fn spec_mtp_declaration_with_zero_graphs_is_not_eligible() {
    let manifest_speculation = "mtp";
    let dense = GraphContract {
        pending_token: None,
        name: "decode1".to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let eligibility = SpeculativeCatalog::classify(&model(vec![dense]));
    assert_eq!(manifest_speculation, "mtp");
    assert_eq!(eligibility, PackageEligibility::NoSpeculativeGraphs);
    assert_eq!(
        SpeculativeCatalog::classify(&model(vec![])),
        PackageEligibility::NoSpeculativeGraphs
    );
}

#[test]
fn incomplete_or_misnamed_speculation_refuses_instead_of_falling_back() {
    let mut missing = speculative("speculative1x3");
    missing
        .inputs
        .retain(|input| input.name != "draft_page_tables");
    assert!(matches!(
        SpeculativeCatalog::classify(&model(vec![missing])),
        PackageEligibility::Unusable(SpecRefusal::MissingDraft { .. })
    ));
    let wrong_kind = GraphContract {
        pending_token: None,
        kind: 5,
        ..speculative("speculative1x3")
    };
    assert!(matches!(
        SpeculativeCatalog::classify(&model(vec![wrong_kind])),
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { .. })
    ));
    assert!(matches!(
        SpeculativeCatalog::classify(&model(vec![speculative("speculative1x9")])),
        PackageEligibility::Unusable(SpecRefusal::WrongWidth { width: 9, .. })
    ));
}

#[test]
fn packed_speculative_names_are_classified() {
    let name = "packed-speculative16x8-drafts7-tokens61";
    let PackageEligibility::Eligible(catalog) =
        SpeculativeCatalog::classify(&model(vec![speculative(name)]))
    else {
        panic!("a packed-speculative name must be eligible");
    };
    assert_eq!(catalog.graphs().len(), 1);
    let graph = &catalog.graphs()[0];
    assert_eq!(graph.name, name);
    assert_eq!(
        (
            graph.graph.batch,
            graph.graph.drafts,
            graph.graph.width,
            graph.graph.packed,
        ),
        (16, 7, 8, 61)
    );
}

#[test]
fn legacy_packed_capacity_selects_the_adaptive_default() {
    let catalog = packed_catalog(&["speculative16x8p61", "speculative16x1"]);
    assert!(catalog.is_packed());
    assert_eq!(
        catalog
            .graphs()
            .iter()
            .find(|graph| graph.name == "speculative16x8p61")
            .expect("the legacy packed graph is in the catalog")
            .graph
            .packed,
        61
    );
    assert_eq!(catalog.wave_batch(&c32_policy(&catalog)), 16);

    let rectangular = packed_catalog(&["speculative16x8"]);
    assert!(!rectangular.is_packed());
    assert_eq!(rectangular.graphs()[0].graph.packed, 128);
}

#[test]
fn host_staged_engram_keeps_multi_lane_waves_on_width_one() {
    let names = [
        "speculative2x1",
        "packed-speculative2x5-drafts4-tokens5",
        "speculative4x1",
        "packed-speculative4x5-drafts4-tokens9",
    ];
    let wide = packed_catalog(&names);
    let policy = c32_policy(&wide);
    let two = lanes(2, 64, 512);
    let wide_plan = wide
        .plan_with_policy(&two, &policy)
        .expect("the package plans a two-lane packed round");
    assert_eq!(wide_plan.named.graph.width, 5, "the control is packed");

    let host = wide.with_host_staged_engram(true);
    let one = host
        .plan_with_policy(&lanes(1, 64, 512), &policy)
        .expect("a single lane may still use the packed graph");
    assert_eq!(one.named.graph.width, 5);
    let two = host
        .plan_with_policy(&two, &policy)
        .expect("a two-lane cohort falls back to width one");
    assert_eq!(two.named.graph.width, 1);
    assert_eq!(two.named.name, "speculative2x1");
    assert_eq!(
        host.wave_batch(&policy),
        4,
        "group at the largest width-one batch"
    );
}

#[test]
fn packed_speculative_with_a_non_speculative_kind_is_corrupt() {
    let name = "packed-speculative16x8-drafts7-tokens61";
    let wrong_kind = GraphContract {
        pending_token: None,
        kind: 5,
        ..speculative(name)
    };
    assert!(matches!(
        SpeculativeCatalog::classify(&model(vec![wrong_kind])),
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { .. })
    ));
}

#[test]
fn real_catalog_geometry_drives_graph_selection() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../fixtures/mtp-catalog-and-rounds.json"
    ))
    .unwrap();
    let names: Vec<String> = fixture["graphs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|graph| graph["name"].as_str().unwrap().to_string())
        .collect();
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model(
        names.iter().map(|name| speculative(name)).collect(),
    )) else {
        panic!("the measured 19-graph catalog must be eligible");
    };
    assert_eq!(catalog.graphs().len(), 19);
    assert_eq!(catalog.max_batch(), 16);
    assert_eq!(
        catalog.graph_for(1, 6, false).unwrap().name,
        "speculative1x6"
    );
    assert_eq!(
        catalog.graph_for(3, 6, false).unwrap().name,
        "speculative4x4"
    );
    assert_eq!(
        catalog.graph_for(5, 6, false).unwrap().name,
        "speculative8x2"
    );
    assert_eq!(
        catalog.graph_for(9, 6, false).unwrap().name,
        "speculative16x1"
    );
    assert_eq!(
        catalog.graph_for(2, 6, true).unwrap().name,
        "speculative2x1"
    );
    assert!(catalog.graph_for(17, 6, false).is_err());
}

#[test]
fn adaptive_policy_resolves_catalog_defaults_and_refuses_invalid_flags() {
    let catalog = full_packed_catalog();
    assert!(catalog.is_packed());
    assert_eq!(catalog.max_drafts(), 7);
    assert_eq!(catalog.max_width(), 8);

    let request = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    };
    request.validate(true).expect("the documented DSV41 policy");
    let policy = request.resolve(&catalog).expect("resolved policy");
    assert_eq!(
        policy,
        VerificationPolicy {
            draft_tokens: 7,
            adaptive: true,
            max_verification_tokens: 128,
            alpha: 0.6,
        }
    );

    assert_eq!(
        VerificationRequest {
            adaptive: Some(false),
            max_verification_tokens: Some(128),
            ..VerificationRequest::default()
        }
        .validate(true),
        Err(PolicyRefusal::BudgetRequiresAdaptive { budget: 128 })
    );
    assert_eq!(
        VerificationRequest {
            draft_tokens: Some(7),
            adaptive: Some(false),
            alpha: Some(0.6),
            ..VerificationRequest::default()
        }
        .resolve(&catalog),
        Err(PolicyRefusal::AlphaRequiresAdaptive)
    );
    assert_eq!(
        VerificationRequest {
            draft_tokens: Some(8),
            ..VerificationRequest::default()
        }
        .validate(true),
        Err(PolicyRefusal::DraftTokensOutOfRange {
            requested: 8,
            max: 7
        })
    );
    assert_eq!(
        VerificationRequest {
            draft_tokens: Some(7),
            adaptive: Some(true),
            alpha: Some(0.0),
            ..VerificationRequest::default()
        }
        .validate(true),
        Err(PolicyRefusal::AlphaInvalid { alpha: 0.0 })
    );
    assert_eq!(
        request.validate(false),
        Err(PolicyRefusal::MtpFlagsRequireMtp)
    );
    assert_eq!(
        VerificationRequest {
            draft_tokens: Some(0),
            adaptive: Some(true),
            ..VerificationRequest::default()
        }
        .validate(true),
        Err(PolicyRefusal::ZeroDepthConflict)
    );

    let dense = VerificationRequest {
        draft_tokens: Some(0),
        ..VerificationRequest::default()
    };
    assert!(dense.is_dense());
    assert!(dense.validate(true).is_ok());
}

#[test]
fn fixed_width_takes_the_widest_captured_packed_graph() {
    let catalog = full_packed_catalog();
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(false),
        ..VerificationRequest::default()
    }
    .resolve(&catalog)
    .unwrap();
    let plan = catalog
        .plan_with_policy(&lanes(16, 64, 512), &policy)
        .expect("the 16-lane packed graph holds the full prefix");
    assert_eq!(plan.named.name, "packed-speculative16x8-drafts7-tokens128");
    assert!(plan.lengths.iter().all(|length| *length == Some(8)));
    assert_eq!(plan.total_rows, 128);
    assert_eq!(plan.submitted.len(), 16);
}

/// A captured batch wider than the cohort is padding. Flare prunes it when
/// a narrower capture already fits; running the padded shape on the real
/// package tripped a device scatter assert. The narrower capture must win
/// even when the wider one has a lower nominal cost.
#[test]
fn a_padded_speculative_batch_is_not_selected_when_a_narrower_capture_fits() {
    let catalog = packed_catalog(&[
        "packed-speculative2x8-drafts7-tokens16",
        "packed-speculative4x8-drafts7-tokens10",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(false),
        ..VerificationRequest::default()
    }
    .resolve(&catalog)
    .unwrap();
    let plan = catalog
        .plan_with_policy(&lanes(2, 64, 512), &policy)
        .expect("the two-lane capture holds the cohort");
    assert_eq!(
        plan.named.name, "packed-speculative2x8-drafts7-tokens16",
        "an exact two-lane capture must beat a padded four-lane capture"
    );
    assert_eq!(plan.named.graph.batch, 2);
    assert_eq!(plan.total_rows, 16);
}

#[test]
fn adaptive_verification_uses_budget_and_alpha_over_packed_graphs() {
    let catalog = full_packed_catalog();
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();

    // No acceptance history: the reference prior is 0.5, 0.25,... at
    // each depth, so the 128-row budget buys one deep draft per lane
    // rather than padding every lane to the captured width.
    let fresh = catalog
        .plan_with_policy(&lanes(32, 64, 512), &policy)
        .expect("the 128-row budget fits 32 lanes");
    assert_eq!(fresh.named.name, "packed-speculative32x4-drafts3-tokens64");
    assert!(fresh.lengths.iter().all(|length| *length == Some(2)));
    assert_eq!(fresh.total_rows, 64);

    // A low-acceptance lane makes the wide tail expensive. alpha=0.6
    // keeps enough tail value to prefer the wide graph; alpha=1.5 trims
    // to the narrower captured capacity.
    let mut observed = lanes(32, 64, 512);
    for lane in &mut observed {
        lane.observe_round(7, 0, true, 0, None);
    }
    let wide = catalog
        .plan_with_policy(
            &observed,
            &VerificationPolicy {
                alpha: 0.1,
                ..policy
            },
        )
        .expect("alpha 0.1 plans the low-acceptance wave");
    assert_eq!(wide.named.name, "packed-speculative32x8-drafts7-tokens128");
    assert_eq!(wide.total_rows, 128);

    let trimmed = catalog
        .plan_with_policy(
            &observed,
            &VerificationPolicy {
                alpha: 1.5,
                ..policy
            },
        )
        .expect("alpha 1.5 trims the same wave");
    assert_eq!(
        trimmed.named.name,
        "packed-speculative32x1-drafts0-tokens32"
    );
    assert!(trimmed.lengths.iter().all(|length| *length == Some(1)));
    assert_eq!(trimmed.total_rows, 32);
}

#[test]
fn adaptive_prefixes_compete_across_requests_under_one_budget() {
    let catalog = full_packed_catalog();
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(64),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let mut observed = lanes(32, 64, 512);
    for (index, lane) in observed.iter_mut().enumerate() {
        if index < 16 {
            lane.observe_round(7, 0, true, 0, None);
        } else {
            lane.observe_round(7, 6, true, 0, None);
        }
    }
    let plan = catalog
        .plan_with_policy(&observed, &policy)
        .expect("the 64-row budget fits 32 lanes");
    assert_eq!(plan.named.name, "packed-speculative32x4-drafts3-tokens64");
    assert_eq!(
        plan.lengths[..16].to_vec(),
        vec![Some(1); 16],
        "a low-acceptance lane yields to a confident lane's deeper prefix"
    );
    assert_eq!(plan.lengths[16..].to_vec(), vec![Some(3); 16]);
    assert_eq!(plan.total_rows, 64);
}

#[test]
fn missing_packed_graph_and_impossible_budget_are_typed_refusals() {
    let catalog = packed_catalog(&[
        "packed-speculative16x8-drafts7-tokens128",
        "packed-speculative16x1-drafts0-tokens16",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        ..VerificationRequest::default()
    }
    .resolve(&catalog)
    .unwrap();
    let error = catalog
        .plan_with_policy(&lanes(17, 64, 512), &policy)
        .expect_err("no captured graph has 17 batch rows");
    assert!(matches!(
        error.downcast_ref::<PolicyRefusal>(),
        Some(PolicyRefusal::NoCapturedGraph {
            lanes: 17,
            live: 17,
            drafts: 7,
            budget: 0
        })
    ));

    let error = catalog
        .plan_with_policy(
            &lanes(32, 64, 512),
            &VerificationPolicy {
                max_verification_tokens: 16,
                ..policy
            },
        )
        .expect_err("16 rows cannot cover 32 pending inputs");
    assert!(matches!(
        error.downcast_ref::<PolicyRefusal>(),
        Some(PolicyRefusal::BudgetTooSmall {
            budget: 16,
            lanes: 32
        })
    ));
}

#[test]
fn wave_batch_finds_the_draft_bearing_batch_below_a_width_one_cap() {
    let catalog = c32_catalog();
    let policy = c32_policy(&catalog);
    assert_eq!(catalog.max_batch(), 32);
    assert_eq!(catalog.max_width(), 8);
    assert_eq!(catalog.wave_batch(&policy), 16);

    // Grouping all 32 lanes under max_batch leaves only the width-one
    // continuation; this is the measured collapse, not a model failure.
    let forced = catalog
        .plan_with_policy(&lanes(32, 64, 512), &policy)
        .expect("the width-one graph covers 32 lanes");
    assert_eq!(forced.named.name, "packed-speculative32x1-drafts0-tokens32");
    assert_eq!(forced.named.graph.width, 1);
    assert_eq!(forced.named.graph.drafts, 0);

    // The batch below it has a draft-bearing graph and fills its packed
    // capacity: 16 pending rows plus 45 draft rows.
    let mut sixteen = lanes(16, 64, 512);
    for lane in &mut sixteen {
        lane.observe_round(7, 7, true, 0, None);
    }
    let wide = catalog
        .plan_with_policy(&sixteen, &policy)
        .expect("the packed graph covers 16 lanes");
    assert_eq!(wide.named.name, "packed-speculative16x8-drafts7-tokens61");
    assert_eq!(wide.named.graph.width, 8);
    assert_eq!(wide.total_rows, 61);
}

#[test]
fn c32_waves_split_at_the_draft_batch_and_isolate_pinned_lanes() {
    let catalog = c32_catalog();
    let policy = c32_policy(&catalog);
    let wide = vec![false; 32];
    assert_eq!(
        spec_wave_groups(&wide, &catalog, &policy),
        vec![(0..16).collect::<Vec<_>>(), (16..32).collect::<Vec<_>>()]
    );

    // One grammar/host-stop lane is width one by contract and must not
    // shrink its wide siblings: it gets its own group after the wide ones.
    let mut mixed = vec![false; 32];
    mixed[0] = true;
    assert_eq!(
        spec_wave_groups(&mixed, &catalog, &policy),
        vec![
            (1..17).collect::<Vec<_>>(),
            (17..32).collect::<Vec<_>>(),
            vec![0],
        ]
    );

    let pinned = vec![true; 32];
    assert_eq!(
        spec_wave_groups(&pinned, &catalog, &policy),
        vec![(0..32).collect::<Vec<_>>()],
        "a pinned-only wave keeps the widest width-one batch"
    );
}

#[test]
fn pinned_groups_use_the_largest_width_one_batch() {
    let catalog = packed_catalog(&[
        "packed-speculative32x8-drafts7-tokens128",
        "packed-speculative16x1-drafts0-tokens16",
    ]);
    assert_eq!(catalog.max_batch(), 32);
    assert_eq!(
        spec_wave_groups(&[true; 32], &catalog, &VerificationPolicy::default()),
        vec![(0..16).collect::<Vec<_>>(), (16..32).collect::<Vec<_>>()],
        "a pinned wave must not outgrow the largest width-one graph"
    );
}

#[test]
fn synthetic_seventy_percent_acceptance_keeps_width_above_one_at_c32() {
    let catalog = c32_catalog();
    let policy = c32_policy(&catalog);
    let (mut hosts, mut devices) = lane_pairs(32);
    for host in &mut hosts {
        for _ in 0..8 {
            host.observe_round(7, 5, true, 0, None);
        }
    }
    let mut widths = Vec::new();
    let mut offered_total = 0usize;
    let mut lanes_total = 0usize;
    for round in 0..12u32 {
        let pinned: Vec<bool> = hosts.iter().map(ServingLane::width_one).collect();
        for positions in spec_wave_groups(&pinned, &catalog, &policy) {
            let group: Vec<ServingLane> = positions
                .iter()
                .map(|&index| hosts[index].clone())
                .collect();
            let plan = catalog
                .plan_with_policy(&group, &policy)
                .expect("each C32 group plans");
            assert!(
                plan.named.graph.width > 1,
                "round {round}: {} collapsed to width {}",
                plan.named.name,
                plan.named.graph.width
            );
            widths.push(plan.named.graph.width);
            for (local, &index) in positions.iter().enumerate() {
                let length = plan.lengths[local].expect("a live lane is submitted");
                let offered = length - 1;
                let accepted = (offered * 7).div_ceil(10);
                let tokens: Vec<u32> = (0..offered).map(|i| 2000 + i as u32).collect();
                let sample = 1000 + index as u32 + round;
                let record = devices[index].round(
                    &plan.named.graph,
                    &hosts[index].limits,
                    &tokens,
                    accepted,
                    sample,
                );
                hosts[index]
                    .commit(&plan.named.graph, length, &record, record.sampled)
                    .expect("the synthetic round commits");
                hosts[index].observe_round(
                    record.offered,
                    record.accepted,
                    record.emitted > record.accepted,
                    record.generated as u32,
                    None,
                );
                offered_total += offered;
                lanes_total += 1;
            }
        }
    }
    let mean_drafts = offered_total as f64 / lanes_total as f64;
    assert!(
        mean_drafts >= 2.0,
        "70% acceptance allocated {mean_drafts:.3} drafts per lane; widths {widths:?}"
    );
}

#[test]
fn a_non_profitable_acceptance_profile_stays_width_one() {
    let catalog = c32_catalog();
    let policy = VerificationPolicy {
        alpha: 4.0,
        ..c32_policy(&catalog)
    };
    let (mut hosts, mut devices) = lane_pairs(16);
    for host in &mut hosts {
        host.acceptance = AcceptanceEstimate::observed(7, 0);
    }
    let mut widths = Vec::new();
    for round in 0..4u32 {
        let pinned: Vec<bool> = hosts.iter().map(ServingLane::width_one).collect();
        for positions in spec_wave_groups(&pinned, &catalog, &policy) {
            let group: Vec<ServingLane> = positions
                .iter()
                .map(|&index| hosts[index].clone())
                .collect();
            let plan = catalog
                .plan_with_policy(&group, &policy)
                .expect("the low-survival group plans");
            assert_eq!(
                plan.named.graph.width, 1,
                "round {round}: a zero-acceptance tail is not worth verifying"
            );
            widths.push(plan.named.graph.width);
            for (local, &index) in positions.iter().enumerate() {
                let length = plan.lengths[local].expect("a live lane is submitted");
                let sample = 3000 + index as u32 + round;
                let record = devices[index].round(
                    &plan.named.graph,
                    &hosts[index].limits,
                    &[],
                    0,
                    sample,
                );
                hosts[index]
                    .commit(&plan.named.graph, length, &record, record.sampled)
                    .expect("the width-one round commits");
            }
        }
    }
    assert_eq!(widths, vec![1; 4]);
}

#[test]
fn acceptance_survival_is_monotone_and_preserves_observed_depth() {
    let rejected = AcceptanceEstimate::observed(7, 0);
    let survival = rejected.survival(7);
    assert_eq!(survival.len(), 7);
    assert!(survival.windows(2).all(|pair| pair[0] >= pair[1]));
    assert!((survival[6] - 0.125).abs() < 1e-5);

    assert_eq!(
        AcceptanceEstimate::default().survival(3),
        vec![1.0, 1.0, 1.0]
    );
    assert!(AcceptanceEstimate::observed(7, 7)
        .survival(3)
        .iter()
        .all(|probability| (*probability - 1.0).abs() < f32::EPSILON));

    let clamped = AcceptanceEstimate::observed(2, 9);
    assert_eq!((clamped.offered, clamped.accepted), (2, 2));
}

/// The arm prices the rung the width chooser would run, not the aggregate
/// window that still holds a retired faster rung.
///
/// The post-merge A/B is the
/// receipt: C1 `ab-ba` ran 127 of 285 rounds on `speculative1x1` (131.5
/// tok/s) while the dense arm served 142.6. The aggregate spec window was
/// faster because it still held wide-rung rounds the chooser had left; the
/// best measured rung is the one the arm must compare.
#[test]
fn the_dense_arm_is_not_beaten_by_a_retired_faster_rung() {
    let mut policy = DenseFallbackPolicy::default();
    // Dense C1: one token per 7.01 ms = 142.7 tok/s.
    policy.observe_dense(1, 7_010, RoundKind::Steady);
    // Eight 5-token wide rounds and one one-token `speculative1x1` round:
    // 41 tokens over 106.81 ms = 383.9 tok/s, so the aggregate window
    // prefers speculation.
    for _ in 0..8 {
        policy.observe_spec(1, 5, 12_400, RoundKind::Steady);
    }
    policy.observe_spec(1, 1, 7_610, RoundKind::Steady);
    let expected = Some(2.0);
    assert!(
        !policy.prefer_dense(1, expected),
        "the aggregate window is faster than dense"
    );
    let slow = DenseFallbackPolicy {
        measured_spec_rate: Some(131.5),
        ..policy
    };
    assert!(
        slow.prefer_dense(1, expected),
        "the best measured rung, 131.5 tok/s, is slower than dense's 142.7"
    );
    assert_eq!(
        slow.arm(1, expected),
        (SpecArm::Dense, ArmReason::MeasuredDense)
    );
    let fast = DenseFallbackPolicy {
        measured_spec_rate: Some(184.5),
        ..policy
    };
    assert_eq!(
        fast.arm(1, expected),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
}

#[test]
fn the_base_policy_abstains_without_both_rates() {
    let default = DenseFallbackPolicy::default();
    assert!(!default.prefer_dense(1, Some(4.0)));
    assert_eq!(
        default.arm(1, Some(4.0)),
        (SpecArm::Dense, ArmReason::CalibrateDense)
    );

    let mut policy = DenseFallbackPolicy::default();
    assert!(!policy.prefer_dense(1, Some(4.0)), "no samples");
    policy.observe_spec(1, 4, 23_000, RoundKind::Steady);
    assert!(!policy.prefer_dense(1, Some(4.0)), "no dense sample");
    policy.observe_dense(1, 6_500, RoundKind::Steady);
    assert!(
        !policy.prefer_dense(1, Some(4.0)),
        "4 tokens in 23 ms beats one token in 6.5 ms"
    );
    assert!(
        !policy.prefer_dense(1, Some(1.0)),
        "the measured windows decide; expected tokens do not re-price them"
    );
    let mut slow = DenseFallbackPolicy::default();
    slow.observe_spec(1, 1, 23_000, RoundKind::Steady);
    slow.observe_dense(1, 6_500, RoundKind::Steady);
    assert!(
        slow.prefer_dense(1, Some(4.0)),
        "one token in 23 ms loses to one token in 6.5 ms"
    );
    assert!(!policy.prefer_dense(1, None), "no acceptance estimate");
    assert!(!policy.prefer_dense(1, Some(0.0)), "no expected tokens");
    assert!(
        !policy.prefer_dense(2, Some(8.0)),
        "a one-lane sample does not price a two-lane cohort"
    );
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Dense, ArmReason::NoAcceptance)
    );
}

#[test]
fn one_lane_calibrates_dense_then_speculative_then_decides() {
    let mut policy = DenseFallbackPolicy::default();
    // Cold boot: the first one-lane request is dense, so the dense sample
    // exists before speculation can be judged. It runs at 6.5 ms/token.
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Dense, ArmReason::CalibrateDense)
    );
    // With both windows empty the first real request is neither overridden
    // nor sampled after its answer: it is simply dense, and that fills the
    // dense window.
    assert_eq!(policy.take_probe(1, SpecArm::Dense), None);
    policy.observe_dense(1, 6_500, RoundKind::Steady);
    // The dense sample now exists but nothing prices a round yet: dense.
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Dense, ArmReason::NoAcceptance)
    );
    // With the official cold-start acceptance the same table takes the
    // probe arm: the request itself fills the missing speculative window.
    let prior =
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a one-lane round");
    assert!((prior - 1.992_187_5).abs() < 1e-5, "{prior}");
    assert_eq!(
        policy.arm(1, Some(prior)),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative)
    );
    // `take_probe` is the re-sampling cadence, not the first entry: with
    // the missing window already selected it asks for nothing new.
    assert_eq!(policy.take_probe(1, SpecArm::Speculative), None);
    assert_eq!(
        policy.take_probe(1, SpecArm::Dense),
        Some(SpecArm::Speculative)
    );
    // The measured 7-draft arm emitted 1.41 tokens per 20 ms: slower than
    // 154 tok/s dense, so every later one-lane request is dense.
    policy.observe_spec(1, 1, 20_000, RoundKind::Steady);
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::observed(4, 1))
            .expect("an acceptance estimate");
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Dense, ArmReason::MeasuredDense)
    );
    // A faster speculative arm is taken instead.
    let mut faster = DenseFallbackPolicy::default();
    faster.observe_spec(1, 3, 11_500, RoundKind::Steady);
    faster.observe_dense(1, 6_500, RoundKind::Steady);
    faster.margin = 1.10;
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::observed(4, 3))
            .expect("an acceptance estimate");
    assert_eq!(
        faster.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
}

#[test]
fn the_first_one_lane_request_is_dense_and_the_next_request_samples_speculation() {
    let mut policy = DenseFallbackPolicy::default();
    // Nothing is measured yet: no arm is overridden and nothing is sampled
    // after an answer. The first real one-lane request is simply dense and
    // its own decode steps fill the dense window.
    assert_eq!(policy.take_probe(1, SpecArm::Dense), None);
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Dense, ArmReason::CalibrateDense)
    );
    policy.observe_dense(1, 6_500, RoundKind::Steady);
    // The dense window now exists, so the NEXT real request is served
    // speculatively: the MTP prefill writes the 8-row state block and its
    // own validated page window, and that request's rounds fill the spec
    // window. Without any acceptance estimate the arm still abstains.
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Dense, ArmReason::NoAcceptance)
    );
    assert_eq!(
        policy.take_probe(1, SpecArm::Dense),
        Some(SpecArm::Speculative)
    );
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Dense, ArmReason::NoAcceptance)
    );
    // A request already served speculatively is not asked for the same arm
    // again.
    assert_eq!(policy.take_probe(1, SpecArm::Speculative), None);
    // Multi-lane cohorts never sample.
    assert_eq!(policy.take_probe(2, SpecArm::Dense), None);
}

#[test]
fn a_speculative_sample_is_only_selected_once_the_dense_window_exists() {
    // Both windows missing: the current request is dense and fills the
    // dense window, so no arm is selected.
    let mut cold = DenseFallbackPolicy::default();
    assert_eq!(cold.take_probe(1, SpecArm::Dense), None);
    assert_eq!(cold.take_probe(1, SpecArm::Speculative), None);
    // Only the speculative window exists: the dense arm is never selected
    // here (the current request is already dense and fills it), and a
    // speculative window alone cannot calibrate the choice.
    let mut spec_only = DenseFallbackPolicy::default();
    spec_only.observe_spec(1, 4, 23_000, RoundKind::Steady);
    assert_eq!(spec_only.take_probe(1, SpecArm::Speculative), None);
    assert_eq!(spec_only.take_probe(1, SpecArm::Dense), None);
    // The dense window exists: the speculative arm is selected for the next
    // real request, and only when the request is not already speculative.
    let mut dense_only = DenseFallbackPolicy::default();
    dense_only.observe_dense(1, 6_500, RoundKind::Steady);
    assert_eq!(dense_only.take_probe(1, SpecArm::Speculative), None);
    assert_eq!(
        dense_only.take_probe(1, SpecArm::Dense),
        Some(SpecArm::Speculative)
    );
}

#[test]
fn a_late_fast_outlier_cannot_flip_the_windowed_rate() {
    // Eight slow speculative rounds and one late fast outlier: the outlier
    // is one sample of nine, so the window's served rate stays on the
    // losing arm. Under sum/sum a slow round would move the rate by its
    // share — only a late *fast* outlier is diluted like this.
    let mut policy = DenseFallbackPolicy::default();
    for _ in 0..8 {
        policy.observe_spec(1, 1, 20_000, RoundKind::Steady);
    }
    policy.observe_dense(1, 6_500, RoundKind::Steady);
    policy.observe_spec(1, 3, 4_000, RoundKind::Steady); // 750 tok/s outlier
    assert_eq!(
        policy.arm(1, Some(2.0)),
        (SpecArm::Dense, ArmReason::MeasuredDense)
    );
    // Once the outlier is the window's majority, the arm moves.
    for _ in 0..5 {
        policy.observe_spec(1, 3, 4_000, RoundKind::Steady);
    }
    assert_eq!(
        policy.arm(1, Some(2.0)),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
    assert_eq!(policy.spec[1].len(), RATE_WINDOW);
    assert!(policy.spec[1].latest().is_some());
}

#[test]
fn a_variable_token_arm_is_priced_by_its_served_rate() {
    // The C1 ladder's 7-draft round: 15,769 us p50, 1 token emitted on 27 %
    // of rounds and 2 on another 27 %. A
    // nine-round window of that shape has a median round of two tokens
    // (126.8 tok/s) while the arm served 25 tokens in 141,921 us =
    // 176.2 tok/s. Pricing the median round would keep the 147.8 tok/s
    // dense step; pricing the served rate takes the 17 % faster arm.
    let mut policy = DenseFallbackPolicy::default();
    for _ in 0..RATE_WINDOW {
        policy.observe_dense(1, 6_767, RoundKind::Steady);
    }
    for tokens in [1, 1, 2, 2, 2, 4, 4, 4, 5] {
        policy.observe_spec(1, tokens, 15_769, RoundKind::Steady);
    }
    let rate = policy.spec[1].rate().expect("a measured window");
    assert!(
        (rate - 176.154).abs() < 0.01,
        "the served rate, not a median: {rate}"
    );
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a one-lane round");
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
}

#[test]
fn a_slower_speculative_arm_stays_dense() {
    // The measured width-one speculative round: one token in 7,385 us
    // (135.4 tok/s) against the 6,767 us dense step (147.8 tok/s). The
    // served rate loses, so the arm stays dense.
    let mut policy = DenseFallbackPolicy::default();
    for _ in 0..RATE_WINDOW {
        policy.observe_dense(1, 6_767, RoundKind::Steady);
        policy.observe_spec(1, 1, 7_385, RoundKind::Steady);
    }
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a one-lane round");
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Dense, ArmReason::MeasuredDense)
    );
}

#[test]
fn a_graph_build_is_not_a_rate_sample() {
    // A cold 16-token request speculates four rounds; each is the first
    // launch of a shape and pays its capture issue,:
    // four `spec round` lines in the 41k cell, then seven `measured-dense`
    // requests;: 185-201 ms with `stage_us` 156-173 ms.
    // Those rounds are one-time, not rates.
    let mut policy = DenseFallbackPolicy::default();
    for micros in [185_000, 191_000, 197_000, 201_000] {
        policy.observe_spec(1, 1, micros, RoundKind::Build);
    }
    assert!(policy.spec[1].is_empty(), "a capture is not a rate sample");
    for _ in 0..RATE_WINDOW {
        policy.observe_dense(1, 6_767, RoundKind::Steady);
    }
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a one-lane round");
    // The speculative window is still missing, so the next one-lane request
    // is the sample that fills it, not a dense verdict.
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative)
    );
    // Steady rounds of the same shape then price the arm on its rate.
    for tokens in [1, 1, 2, 2, 2, 4, 4, 4, 5] {
        policy.observe_spec(1, tokens, 15_769, RoundKind::Steady);
    }
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
}

#[test]
fn a_graph_build_does_not_price_its_shape() {
    // The width chooser reads the median round time of each captured
    // graph. A capture sample would price a shape at 195 ms against its
    // 15.7 ms steady round, so the planner would never choose it again.
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new();
    costs.observe_at(now, "tokens8", 195_000, 3, RoundKind::Build);
    assert_eq!(
        costs.median_at(now, "tokens8"),
        None,
        "a build leaves the shape unmeasured, so the next round measures it"
    );
    costs.observe_at(now, "tokens8", 15_769, 3, RoundKind::Steady);
    assert_eq!(costs.median_at(now, "tokens8"), Some(15_769));
}

#[test]
fn the_losing_arm_is_re_probed_at_the_configured_cadence() {
    let mut policy = DenseFallbackPolicy::seeded(1, 20_000, 1, 6_500);
    policy.observe_spec(1, 1, 20_000, RoundKind::Steady);
    policy.observe_dense(1, 6_500, RoundKind::Steady);
    policy.probe_interval = 2;
    // Dense is winning; two dense requests later the spec arm is due.
    assert_eq!(policy.take_probe(1, SpecArm::Dense), None);
    assert_eq!(
        policy.take_probe(1, SpecArm::Dense),
        Some(SpecArm::Speculative)
    );
    // A speculative request does not re-probe the arm it is already on.
    assert_eq!(policy.take_probe(1, SpecArm::Speculative), None);
    // Multi-lane cohorts and force-dense never probe.
    assert_eq!(policy.take_probe(2, SpecArm::Dense), None);
    policy.force_dense = true;
    assert_eq!(policy.take_probe(1, SpecArm::Dense), None);
}

/// The measured one-lane choice prices a rung by the rate its window
/// served: three tokens per 12 ms round beats two per 9 ms. Every rung
/// needs [`ROUND_COST_MIN_SAMPLES`] fresh rounds first, so the comparison
/// is between windows, never between one round and another rung's median
/// .
#[test]
fn a_measured_cost_width_choice_prices_the_served_rate() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let mut lane = lanes(1, 64, 512).remove(0);
    for _ in 0..32 {
        lane.forecast.observe_confidence(&[0.9; 7], 8, 0);
    }
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new().with_width_controller(false);
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens2",
            7_000,
            1,
            RoundKind::Steady,
        );
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens4",
            9_000,
            2,
            RoundKind::Steady,
        );
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            12_000,
            3,
            RoundKind::Steady,
        );
    }
    let wide = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the wide shape fits");
    assert_eq!(wide.named.name, "packed-speculative1x8-drafts7-tokens8");
    assert_eq!(wide.lengths, vec![Some(8)]);

    // The same acceptance with a 60 ms wide round: four rows now serve more
    // per millisecond than eight.
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            60_000,
            3,
            RoundKind::Steady,
        );
    }
    let narrow = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the narrow shape fits");
    assert_eq!(narrow.named.name, "packed-speculative1x8-drafts7-tokens4");
    assert_eq!(narrow.lengths, vec![Some(4)]);
}

/// The one-lane ladder's recorded rounds from the post-merge A/B
/// B-mtp boots: run 1 (`ab`) and run 2
/// (`ab-ba`), from their `[ batch ] spec round` lines. Each entry is one
/// rung and the `(round µs, emitted tokens)` of the **first three** rounds
/// the trace holds for it (the table is truncated to the fresh window the
/// policy prices). Most rungs the chooser did not take hold one round in
/// both boots — `tokens8` at 15 305 µs in run 1 and 17 054 µs in run 2,
/// 11 % apart — while the rung it took owned 94–202 rounds; run 2's
/// `speculative1x1` held 8 and `tokens2` 5 from the sweep's interleave,
/// and none was ranked before its third round.
const RECORDED_C1_ROUNDS: [[(&str, &[(u32, u32)]); 8]; 2] = [
    [
        ("packed-speculative1x8-drafts7-tokens8", &[(15_305, 3)]),
        ("packed-speculative1x8-drafts7-tokens7", &[(14_985, 2)]),
        ("packed-speculative1x8-drafts7-tokens6", &[(15_646, 2)]),
        (
            "packed-speculative1x8-drafts7-tokens5",
            &[(13_018, 5), (12_690, 4), (13_079, 2)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens4",
            &[(11_799, 2), (11_280, 1), (11_321, 3)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens3",
            &[(11_180, 2), (10_987, 2), (11_258, 1)],
        ),
        ("packed-speculative1x8-drafts7-tokens2", &[(10_091, 1)]),
        ("speculative1x1", &[(6_963, 1)]),
    ],
    [
        ("packed-speculative1x8-drafts7-tokens8", &[(17_054, 3)]),
        (
            "packed-speculative1x8-drafts7-tokens7",
            &[(14_093, 2), (15_672, 1)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens6",
            &[(13_737, 3), (15_555, 2)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens5",
            &[(12_368, 5), (12_395, 3), (12_516, 5)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens4",
            &[(12_100, 1), (11_864, 1), (11_931, 1)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens3",
            &[(11_019, 1), (10_699, 3), (10_469, 3)],
        ),
        (
            "packed-speculative1x8-drafts7-tokens2",
            &[(10_031, 2), (10_899, 1), (11_176, 2)],
        ),
        ("speculative1x1", &[(7_126, 1), (7_994, 1), (8_065, 1)]),
    ],
];

/// The exact first-three-round sample tuples of run `ab` of the
/// rerun, one
/// `(round µs, emitted tokens)` per rung, in the order the three-pass sweep
/// serves them — `tokens8` … `speculative1x1`, highest expected tokens
/// first. Those three-round windows served `tokens5` 242.8 tok/s (9 /
/// 37.061 ms), `tokens7` 178.3, `tokens6` 167.2, `tokens8` 159.4,
/// `speculative1x1` 153.5, `tokens4` 140.7, `tokens2` 135.0 and `tokens3`
/// 122.1 (4 / 32.748 ms).
const RECORDED_RUN_AB_PROBE: [(&str, [(u32, u32); 3]); 8] = [
    (
        "packed-speculative1x8-drafts7-tokens8",
        [(13_546, 5), (14_014, 1), (16_349, 1)],
    ),
    (
        "packed-speculative1x8-drafts7-tokens7",
        [(15_408, 2), (14_636, 4), (14_814, 2)],
    ),
    (
        "packed-speculative1x8-drafts7-tokens6",
        [(13_742, 3), (13_798, 3), (14_335, 1)],
    ),
    (
        "packed-speculative1x8-drafts7-tokens5",
        [(12_032, 4), (12_252, 2), (12_777, 3)],
    ),
    (
        "packed-speculative1x8-drafts7-tokens4",
        [(11_801, 2), (11_525, 2), (12_220, 1)],
    ),
    (
        "packed-speculative1x8-drafts7-tokens3",
        [(11_043, 2), (10_608, 1), (11_097, 1)],
    ),
    (
        "packed-speculative1x8-drafts7-tokens2",
        [(9_855, 1), (9_729, 1), (10_051, 2)],
    ),
    ("speculative1x1", [(6_534, 1), (6_438, 1), (6_570, 1)]),
];

/// The recorded C1 ladder with its measured policy, one lane whose forecast
/// carries the official prior.
fn recorded_c1_choice() -> (SpeculativeCatalog, VerificationPolicy, ServingLane) {
    let names: Vec<&str> = RECORDED_C1_ROUNDS[0]
        .iter()
        .map(|(rung, _)| *rung)
        .collect();
    let catalog = packed_device_catalog(&names);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let mut lane = lanes(1, 64, 512).remove(0);
    for _ in 0..32 {
        lane.forecast.observe_confidence(&[0.9; 7], 8, 0);
    }
    (catalog, policy, lane)
}

/// The recorded C1 ladder **without** the `tokens3` prior rung.
///
/// The two argmax assertions below price the recorded windows with no
/// incumbent. `tokens3` is the default prior ([`ROUND_COST_PRIOR_PACKED`]),
/// so while the catalog captures it the one-lane chooser keeps it until a wider
/// rung's [`ROUND_COST_FULL_SAMPLES`]-round post-probe window clears
/// [`RUNG_SWITCH_MARGIN`], and the recorded windows no longer rank as a
/// plain argmax. Removing it leaves the rule the
/// assertions name.
fn recorded_c1_choice_without_prior() -> (
    SpeculativeCatalog,
    VerificationPolicy,
    ServingLane,
    Vec<&'static str>,
) {
    let names: Vec<&str> = RECORDED_C1_ROUNDS[0]
        .iter()
        .map(|(rung, _)| *rung)
        .filter(|rung| SpecGraph::from_name(rung).is_none_or(|graph| !is_prior_rung(&graph)))
        .collect();
    let catalog = packed_device_catalog(&names);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let mut lane = lanes(1, 64, 512).remove(0);
    for _ in 0..32 {
        lane.forecast.observe_confidence(&[0.9; 7], 8, 0);
    }
    (catalog, policy, lane, names)
}

/// Every rung of a recorded C1 stream is served three times before the
/// chooser can settle on one.
///
/// This is the exploration rule the receipt asks for: run 1 and run 2 took
/// different rungs from the same binary because the winner was ranked on one
/// round per rival, then owned the rest of the cell alone. The probe replays
/// each boot's recorded rounds as that boot's sample source and asserts the
/// first `ROUND_COST_MIN_SAMPLES * 8` picks name every rung exactly
/// `ROUND_COST_MIN_SAMPLES` times — no rung may be ranked before the sweep
/// has priced it.
///
/// Fails before the fix (executed on base `2ef091d1`, the recorded probe
/// below): the chooser repeated its one-round winner **17** times in run 1
/// and **15** in run 2, and left the rivals on one sample.
#[test]
fn the_recorded_c1_stream_samples_every_rung_three_times_before_it_settles() {
    let (catalog, policy, lane) = recorded_c1_choice();
    for (boot, rounds) in RECORDED_C1_ROUNDS.iter().enumerate() {
        let now = std::time::Instant::now();
        let mut costs = RoundCosts::new().with_width_controller(false);
        let mut cursors = [0usize; 8];
        let mut picks: Vec<String> = Vec::new();
        for _ in 0..ROUND_COST_MIN_SAMPLES * rounds.len() {
            let plan = catalog
                .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
                .expect("a captured rung is always a candidate");
            let index = rounds
                .iter()
                .position(|(rung, _)| *rung == plan.named.name)
                .expect("the pick names a recorded rung");
            picks.push(plan.named.name);
            let samples = rounds[index].1;
            let (micros, tokens) = samples[cursors[index].min(samples.len() - 1)];
            cursors[index] += 1;
            costs.observe_at(
                now,
                rounds[index].0,
                u64::from(micros),
                tokens as usize,
                RoundKind::Steady,
            );
        }
        for (rung, _) in rounds {
            assert_eq!(
                picks.iter().filter(|pick| *pick == rung).count(),
                ROUND_COST_MIN_SAMPLES,
                "boot {}: {rung} must be measured three times before any rung \
                 is ranked again; picks: {picks:?}",
                boot + 1
            );
        }
    }
}

/// `EMBER_MTP_WIDTH_CONTROLLER=0` restores the pre-change fixed-prior
/// chooser exactly. The trace is run `ab`'s recorded rounds per rung
/// and the
/// expected widths were recorded on `11823598`, where an unset switch meant
/// off: the three-pass exploration (every rung three times, widest first)
/// followed by `tokens3` holding the cell.
#[test]
fn the_zero_arm_plans_the_pre_change_sequence_on_a_recorded_trace() {
    let (catalog, policy, mut lane) = recorded_c1_choice();
    let mut costs = RoundCosts::new().with_width_controller(false);
    let now = std::time::Instant::now();
    let mut cursors = [0usize; 8];
    let mut widths = Vec::new();
    for _ in 0..32 {
        let plan = catalog
            .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
            .expect("the recorded ladder plans");
        widths.push(plan.lengths[0].expect("a width is planned"));
        let index = RECORDED_C1_ROUNDS[0]
            .iter()
            .position(|(rung, _)| *rung == plan.named.name)
            .expect("the chosen rung is recorded");
        let samples = RECORDED_C1_ROUNDS[0][index].1;
        let (micros, tokens) = samples[cursors[index].min(samples.len() - 1)];
        cursors[index] += 1;
        costs.observe_at(
            now,
            &plan.named.name,
            u64::from(micros),
            tokens as usize,
            RoundKind::Steady,
        );
        lane.lane.generated = lane.lane.generated.saturating_add(tokens as usize);
    }
    assert_eq!(
        widths,
        vec![
            8, 7, 6, 5, 4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1, 3, 3, 3, 3,
            3, 3, 3, 3,
        ],
        "the =0 arm must plan the pre-change sequence"
    );
}

/// Run `ab`'s three-round draw must not decide the cell.
///
/// The draw priced `tokens3` at 122.1 tok/s (4 / 32.748 ms) and `tokens5`
/// at 242.8 (9 / 37.061 ms), but the steady cell serves `tokens5` at 166.8
/// and `tokens3` is the rung run `ab-ba` served for 196 rounds at +20.35 %
/// . The old argmax rule
/// took `tokens5` and then alternated it with `tokens7` for 86/103 rounds
/// while `tokens3`, never re-sampled, froze at its draw. The prior keeps
/// `tokens3` until a wider rung has [`ROUND_COST_FULL_SAMPLES`] post-probe
/// rounds and beats it by [`RUNG_SWITCH_MARGIN`] — the draw is a seed, not
/// a price.
#[test]
fn the_recorded_run_ab_probe_window_starts_on_tokens3() {
    let (catalog, policy, lane) = recorded_c1_choice();
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new().with_width_controller(false);
    let mut cursors = [0usize; RECORDED_RUN_AB_PROBE.len()];
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        for (index, (rung, samples)) in RECORDED_RUN_AB_PROBE.iter().enumerate() {
            let plan = catalog
                .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
                .expect("a captured rung is always a candidate");
            assert_eq!(plan.named.name, *rung, "the sweep serves {rung} next");
            let (micros, tokens) = samples[cursors[index]];
            cursors[index] += 1;
            costs.observe_at(
                now,
                rung,
                u64::from(micros),
                tokens as usize,
                RoundKind::Steady,
            );
        }
    }
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the prior is a captured rung");
    assert_eq!(plan.named.name, "packed-speculative1x8-drafts7-tokens3");
}

/// `EMBER_MTP_RUNG_PRIOR` is a packed width in the captured range, and the
/// predicate it feeds names exactly that rung.
///
/// The knob exists so the rung-policy A/B can start the chooser on
/// `tokens5` without changing the default: `2..=MAX_SPECULATIVE_WIDTH` is
/// accepted, everything else keeps `tokens3`. Packed width 1 is the
/// width-one continuation, never a prior.
#[test]
fn the_rung_prior_override_is_a_bounded_packed_width() {
    assert_eq!(prior_packed_from(None), ROUND_COST_PRIOR_PACKED);
    assert_eq!(prior_packed_from(Some("5")), 5);
    assert_eq!(prior_packed_from(Some(" 6 ")), 6);
    for invalid in ["1", "9", "0", "", "tokens5", "-5"] {
        assert_eq!(
            prior_packed_from(Some(invalid)),
            ROUND_COST_PRIOR_PACKED,
            "{invalid:?} is not a servable packed prior"
        );
    }
    let tokens3 = SpecGraph::from_name("packed-speculative1x8-drafts7-tokens3")
        .expect("the recorded ladder has tokens3");
    let tokens5 = SpecGraph::from_name("packed-speculative1x8-drafts7-tokens5")
        .expect("the recorded ladder has tokens5");
    assert!(is_prior_rung_at(&tokens3, 3));
    assert!(is_prior_rung_at(&tokens5, 5));
    assert!(!is_prior_rung_at(&tokens3, 5));
    assert!(!is_prior_rung_at(&tokens5, 3));
}

/// Unset runs the controller; the boolean off spellings restore the
/// fixed-prior chooser; every other set value is refused. The prior
/// override stays a parse-time pin.
#[test]
fn the_width_controller_defaults_on_and_the_prior_is_a_pin() {
    for on in [None, Some("1"), Some("on"), Some("TRUE"), Some(" yes ")] {
        assert_eq!(
            width_controller_from(on),
            Ok(true),
            "{on:?} runs the controller (unset is the default)"
        );
    }
    for off in [Some("0"), Some("off"), Some("false"), Some(" no ")] {
        assert_eq!(
            width_controller_from(off),
            Ok(false),
            "{off:?} restores the fixed-prior chooser"
        );
    }
    for invalid in [Some(""), Some("2"), Some("perhaps"), Some("enable")] {
        assert_eq!(
            width_controller_from(invalid),
            Err(invalid.unwrap().to_string()),
            "{invalid:?} is refused, not silently resolved"
        );
    }
    assert_eq!(prior_override_from(None), None);
    assert_eq!(prior_override_from(Some("5")), Some(5));
    assert_eq!(prior_override_from(Some(" 8 ")), Some(8));
    for invalid in ["1", "0", "9", "tokens5", ""] {
        assert_eq!(prior_override_from(Some(invalid)), None, "{invalid:?}");
    }
}

/// A set value that is not a boolean refuses the boot instead of silently
/// running one arm.
#[test]
#[should_panic(expected = "EMBER_MTP_WIDTH_CONTROLLER=perhaps is not a boolean")]
fn a_nonsense_width_controller_value_refuses_the_boot() {
    let _ = width_controller_resolved(Some("perhaps"));
}

/// The production constructor reads the unset switch as the controller, so
/// a boot that names no arm runs the acceptance-adaptive one-lane policy.
#[test]
fn the_width_controller_is_the_default_round_cost_policy() {
    assert!(
        RoundCosts::new().width_controller(),
        "an unset EMBER_MTP_WIDTH_CONTROLLER must run the controller"
    );
}

/// The width trace names the chosen rung and the estimate it came from.
#[test]
fn the_width_trace_names_the_choice_and_the_curve() {
    let mut controller = WidthController::new();
    controller.observe(8, 7, 7, 13_143);
    controller.observe(8, 7, 0, 13_143);
    let choice = controller
        .choose(&[2, 3, 4, 5, 6, 7, 8], false)
        .expect("the calibrated controller chooses");
    let line = width_trace_line(
        "packed-speculative1x8-drafts7-tokens2",
        &choice,
        &controller,
    );
    assert!(line.starts_with("[mtp] width "), "{line}");
    assert!(
        line.contains("graph=packed-speculative1x8-drafts7-tokens2"),
        "{line}"
    );
    assert!(line.contains(&format!("chosen={}", choice.width)), "{line}");
    for depth in 1..=7 {
        assert!(line.contains(&format!("p{depth}=")), "{line}");
    }
    assert!(line.contains("reason="), "{line}");
    assert!(!line.contains('\n'), "{line}");
}

/// The planner emits the trace at its real call site, not only when the
/// formatter is called directly.
#[test]
fn the_planner_emits_the_width_trace_at_the_call_site() {
    let catalog = packed_device_catalog(&["packed-speculative1x8-drafts7-tokens8"]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let lane = lanes(1, 64, 512).remove(0);
    let costs = RoundCosts::new().with_width_controller(true);
    FORCE_WIDTH_TRACE.with(|flag| flag.set(true));
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the cold controller plans");
    FORCE_WIDTH_TRACE.with(|flag| flag.set(false));
    let line = take_width_trace().expect("the planner emitted the width trace");
    assert!(line.starts_with("[mtp] width "), "{line}");
    assert!(
        line.contains("graph=packed-speculative1x8-drafts7-tokens8"),
        "{line}"
    );
    assert!(line.contains("chosen=8"), "{line}");
    assert!(line.contains("p7="), "{line}");
    assert_eq!(plan.lengths, vec![Some(8)]);
}

/// A controller round feeds the controller only while the switch is on;
/// with it off the legacy table's rates and tests are untouched.
#[test]
fn acceptance_feeds_the_controller_only_when_it_is_enabled() {
    let mut off = RoundCosts::new().with_width_controller(false);
    off.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_143, 7, 7);
    assert_eq!(off.width_estimate().rounds(), 0);

    let mut on = RoundCosts::new().with_width_controller(true);
    on.observe_acceptance("packed-speculative1x8-drafts7-tokens2", 8_620, 1, 1);
    on.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_143, 7, 7);
    assert_eq!(on.width_estimate().rounds(), 2);
    // Depth 1 was observed by both rounds; depth 7 only by the wide one.
    assert!(on.width_estimate().probability(1) > 0.7);
    assert!(on.width_estimate().probability(7) > 0.5_f32.powi(7));
    // A width-one record prices its own round but observes no draft depth.
    let before = on.width_estimate().rounds();
    on.observe_acceptance("speculative1x1", 4_000, 0, 0);
    assert_eq!(on.width_estimate().rounds(), before);
}

/// The P8 arm's post-sweep round p50 per rung comment
/// 30846), microseconds. The synthetic planner only needs the ordering.
fn agent_cost(width: usize) -> u64 {
    match width {
        2 => 8_620,
        3 => 9_412,
        4 => 9_938,
        5 => 11_024,
        6 => 11_537,
        7 => 12_515,
        _ => 13_143,
    }
}

/// The one-lane chooser starts at the widest built width, then lets the
/// controller's own cost/acceptance table pick. Without the switch the
/// same call keeps the legacy sweep/prior path.
#[test]
fn the_controller_plans_from_its_own_rounds() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens3",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens5",
        "packed-speculative1x8-drafts7-tokens6",
        "packed-speculative1x8-drafts7-tokens7",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let mut lane = lanes(1, 64, 512).remove(0);
    let mut costs = RoundCosts::new().with_width_controller(true);
    let first = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("a cold controller still plans");
    assert_eq!(first.named.name, "packed-speculative1x8-drafts7-tokens8");
    assert_eq!(first.lengths, vec![Some(8)]);
    costs.observe_acceptance(&first.named.name, agent_cost(8), 7, 7);

    // The first wide round is one of the three calibration samples per
    // width. Finish the boot's cost calibration with three rounds on every
    // built width; all of them accept everything, so the estimate is the
    // high-acceptance curve.
    let mut rounds = 1usize;
    while rounds < crate::mtp_width::WIDTH_COST_CALIBRATION_SAMPLES * 7 {
        let plan = catalog
            .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
            .expect("a calibrating controller plans");
        let width = plan.lengths[0].expect("the calibration round plans a width");
        costs.observe_acceptance(&plan.named.name, agent_cost(width), width - 1, width - 1);
        rounds += 1;
    }
    assert_eq!(costs.width_estimate().measured_widths(), 7);
    let settled = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the calibrated controller plans");
    assert_eq!(settled.named.name, "packed-speculative1x8-drafts7-tokens8");

    // A low-acceptance stretch at the wide rung must move the choice down
    // the ladder; the old chooser would need eight post-probe rounds and a
    // 15 % rate margin, this one prices the narrower widths directly.
    for _ in 0..40 {
        costs.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_143, 7, 0);
    }
    lane.lane.generated = 30;
    let third = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the measured ladder plans");
    assert!(
        third.lengths[0].is_some_and(|width| width <= 4),
        "a low-acceptance wide rung should fall narrow, got {} at {:?}",
        third.named.name,
        third.lengths
    );
}

/// `EMBER_MTP_RUNG_PRIOR` is a pin on both choosers: the legacy switch and
/// the width controller both serve the named rung, and the controller's
/// start-wide/calibration choices cannot move it.
#[test]
fn the_prior_override_pins_the_rung_on_both_choosers() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens3",
        "packed-speculative1x8-drafts7-tokens5",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let lane = lanes(1, 64, 512).remove(0);
    let legacy = RoundCosts::new().with_width_controller(false);
    for (pin, expected) in [
        (Some(5), "packed-speculative1x8-drafts7-tokens5"),
        (Some(3), "packed-speculative1x8-drafts7-tokens3"),
    ] {
        let plan = catalog
            .plan_inner_with_prior(std::slice::from_ref(&lane), &policy, Some(&legacy), pin)
            .expect("a pinned legacy cell plans");
        assert_eq!(plan.named.name, expected);
    }
    // The controller would start at the widest built width, but the pin
    // holds it on the named rung.
    let mut controlled = RoundCosts::new().with_width_controller(true);
    let pinned = catalog
        .plan_inner_with_prior(
            std::slice::from_ref(&lane),
            &policy,
            Some(&controlled),
            Some(5),
        )
        .expect("a pinned controller cell plans");
    assert_eq!(pinned.named.name, "packed-speculative1x8-drafts7-tokens5");
    assert_eq!(pinned.lengths, vec![Some(5)]);
    // Without the pin the same fresh lane starts wide.
    let free = catalog
        .plan_inner_with_prior(
            std::slice::from_ref(&lane),
            &policy,
            Some(&controlled),
            None,
        )
        .expect("an unpinned controller cell plans");
    assert_eq!(free.named.name, "packed-speculative1x8-drafts7-tokens8");
    controlled.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_143, 7, 7);
}

fn ml19_costs() -> RoundCosts {
    let mut costs = RoundCosts::new().with_width_controller(true);
    costs.calibrated_one_lane = Some(7);
    costs
}

#[test]
fn calibrated_one_lane_does_not_pin_a_foreign_boot_or_a_cohort() {
    let (one, policy, lane) = recorded_c1_choice();
    let costs = ml19_costs();
    let choose = |c: &RoundCosts, p| {
        one.plan_inner_with_prior(std::slice::from_ref(&lane), &policy, Some(c), p)
            .unwrap()
    };
    assert_eq!(choose(&costs, None).named.graph.packed, 7);
    assert_eq!(choose(&costs, Some(3)).named.graph.packed, 3);
    let foreign = RoundCosts::new().with_width_controller(true);
    assert_eq!(choose(&foreign, None).named.graph.packed, 8);
    let capped = VerificationPolicy {
        max_verification_tokens: 5,
        ..policy
    };
    let capped_plan = |c| {
        one.plan_inner_with_prior(std::slice::from_ref(&lane), &capped, Some(c), None)
            .unwrap()
    };
    assert_eq!(capped_plan(&costs), capped_plan(&foreign));
    let shorter = VerificationPolicy {
        draft_tokens: 3,
        ..policy
    };
    let shorter_plan = |c| {
        one.plan_inner_with_prior(std::slice::from_ref(&lane), &shorter, Some(c), None)
            .unwrap()
    };
    assert_eq!(shorter_plan(&costs), shorter_plan(&foreign));
    let cohort = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens7",
        "packed-speculative1x8-drafts7-tokens8",
        "packed-speculative2x8-drafts7-tokens16",
        "packed-speculative4x8-drafts7-tokens32",
    ]);
    for n in 2..=4 {
        let lanes = lanes(n, 64, 512);
        let plan = |c| {
            cohort
                .plan_inner_with_prior(&lanes, &policy, Some(c), None)
                .unwrap()
        };
        assert_eq!(plan(&costs), plan(&foreign));
    }
}

#[test]
fn a_ranked_wider_rung_takes_the_cell_from_the_prior() {
    let (catalog, policy, lane) = recorded_c1_choice();
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new().with_width_controller(false);
    for pass in 0..ROUND_COST_MIN_SAMPLES {
        for (rung, samples) in RECORDED_RUN_AB_PROBE {
            let (micros, tokens) = samples[pass];
            costs.observe_at(
                now,
                rung,
                u64::from(micros),
                tokens as usize,
                RoundKind::Steady,
            );
        }
    }
    let plan = |costs: &RoundCosts| {
        catalog
            .plan_with_costs(std::slice::from_ref(&lane), &policy, costs)
            .expect("a captured rung is a candidate")
            .named
            .name
    };
    let prior = "packed-speculative1x8-drafts7-tokens3";
    for _ in 0..ROUND_COST_FULL_SAMPLES {
        assert_eq!(
            plan(&costs),
            prior,
            "the prior keeps the cell while it fills its window"
        );
        costs.observe_at(now, prior, 11_000, 1, RoundKind::Steady);
    }
    let rank = costs
        .rank_window(prior)
        .expect("the prior has a post-probe window");
    assert!(
        (rank.rate() - 1_000.0 / 11.0).abs() < 0.1,
        "the prior is priced only by its post-probe rounds"
    );
    // A full post-probe window that does not clear the gate must not
    // switch: 102.0 tok/s is 12.2 % over the incumbent, inside a five-point
    // margin. This is the assertion a missing (or too small) margin fails.
    let below = "packed-speculative1x8-drafts7-tokens4";
    for _ in 0..ROUND_COST_FULL_SAMPLES {
        costs.observe_at(now, below, 9_800, 1, RoundKind::Steady);
    }
    assert!(
        costs.rank_window(below).is_some(),
        "eight post-probe rounds are a full window"
    );
    assert_eq!(
        plan(&costs),
        prior,
        "a full window 12.2 % over the incumbent is below the 15 % gate"
    );
    // Keep the incumbent's window current and step the probe clock off a
    // cadence tick, so the assertions below plan a normal round.
    for _ in 0..2 {
        costs.observe_at(now, prior, 11_000, 1, RoundKind::Steady);
    }
    let challenger = "packed-speculative1x8-drafts7-tokens6";
    for _ in 0..(ROUND_COST_FULL_SAMPLES - 1) {
        costs.observe_at(now, challenger, 9_500, 1, RoundKind::Steady);
    }
    assert!(
        costs.rank_window(challenger).is_none(),
        "ten rounds is not a ranking window"
    );
    assert_eq!(
        plan(&costs),
        prior,
        "a challenger below ROUND_COST_RANK_SAMPLES cannot switch"
    );
    costs.observe_at(now, challenger, 9_500, 1, RoundKind::Steady);
    assert_eq!(
        plan(&costs),
        challenger,
        "eight post-probe rounds at 105.3 tok/s clear the 15 % gate"
    );
}

/// Both recorded boots settle on the rung their own window served the most
/// tokens per microsecond with.
///
/// The served rate is the cell's own objective and the arm policy's rule
/// . On the recorded windows it is `tokens5` in
/// both boots (11 tokens over 38 787 µs = 283.6 tok/s, and 13 over
/// 37 279 µs = 348.7), the rung that served 220.7 and 191.3 tok/s over the
/// cell against the dense arm's 146.4 and 138.0 — while the boot that
/// ranked its rivals on one round settled on `tokens3` and served 154. The
/// assertion names no rung: it reads the winner off the table and requires
/// the plan to match it in both boots, so a rung priced by a forecast over
/// a single round cannot pass.
///
/// The ladder is read without the `tokens3` prior
/// ([`recorded_c1_choice_without_prior`]): with the prior captured, the
/// chooser keeps it until a wider rung's post-probe window clears
/// [`RUNG_SWITCH_MARGIN`] (`a_ranked_wider_rung_takes_the_cell_from_the_prior`),
/// so these recorded windows form the argmax only with no incumbent.
#[test]
fn the_recorded_c1_windows_pick_the_rung_that_served_the_most_in_both_boots() {
    let (catalog, policy, lane, names) = recorded_c1_choice_without_prior();
    let mut picked: Vec<String> = Vec::new();
    for (boot, rounds) in RECORDED_C1_ROUNDS.iter().enumerate() {
        let now = std::time::Instant::now();
        let mut costs = RoundCosts::new().with_width_controller(false);
        for (rung, samples) in rounds.iter() {
            if !names.contains(rung) {
                continue;
            }
            for index in 0..ROUND_COST_MIN_SAMPLES {
                let (micros, tokens) = samples[index.min(samples.len() - 1)];
                costs.observe_at(
                    now,
                    rung,
                    u64::from(micros),
                    tokens as usize,
                    RoundKind::Steady,
                );
            }
        }
        let best = names
            .iter()
            .max_by(|left, right| {
                let rate = |graph: &&str| {
                    costs
                        .fresh_window(graph)
                        .expect("every rung is measured")
                        .rate()
                };
                rate(left).total_cmp(&rate(right))
            })
            .copied()
            .expect("the ladder is not empty");
        let plan = catalog
            .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
            .expect("the measured rung fits one lane");
        assert_eq!(
            plan.named.name,
            best,
            "boot {}: the plan must take the rung whose window served the most",
            boot + 1
        );
        picked.push(plan.named.name);
    }
    assert_eq!(
        picked[0], picked[1],
        "the C1 arm choice is the same in both boot orders"
    );
}

/// A low-acceptance stretch must not price the arm, and the post-probe
/// ranking window must not let a narrower rung steal the cell.
///
/// The post-merge A/B is the
/// receipt: run `ab-ba`'s one-lane chooser spent 127 of 285 C1 rounds on
/// `speculative1x1` (1 token / 7.61 ms = 131.5 tok/s) while `tokens5`
/// served 184.5 tok/s over the cell. Boot 2's recorded first windows are
/// fed first, then nine one-token rounds at each rung's own round time —
/// the low-acceptance stretch that evicts the first window from the
/// nine-round ring. On that ring `tokens5` serves 9 / 115.29 ms = 78.1
/// tok/s, below `speculative1x1`'s 131.5; over the whole fresh window it
/// serves 22 / 152.57 ms = 144.2 tok/s, which is the price the dense arm
/// must see.
///
/// The ladder is read without the `tokens3` prior
/// ([`recorded_c1_choice_without_prior`]), and `tokens5`'s stretch is fed
/// last: it is the rung the recorded cell served (94–202 rounds), so it is
/// the leader — the rung that ran after its post-probe window filled — and
/// its 78.1 tok/s stretch is the incumbent's ranking price. No wider rung's
/// window clears 15 % over it (`tokens4` serves 1 / 11.97 ms = 83.7), and
/// `speculative1x1` and `tokens2` cannot displace the prior at all, so the
/// cell stays on the rung whose whole window served the most.
#[test]
fn a_low_acceptance_run_does_not_outprice_the_rung_that_served_more() {
    let (catalog, policy, lane, names) = recorded_c1_choice_without_prior();
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new().with_width_controller(false);
    let mut served: std::collections::HashMap<&str, (u64, u64)> =
        std::collections::HashMap::new();
    let mut feed = |costs: &mut RoundCosts, rung: &'static str, micros: u64, tokens: usize| {
        costs.observe_at(now, rung, micros, tokens, RoundKind::Steady);
        let entry = served.entry(rung).or_default();
        entry.0 += tokens as u64;
        entry.1 += micros;
    };
    for (rung, samples) in RECORDED_C1_ROUNDS[1] {
        if !names.contains(&rung) {
            continue;
        }
        for index in 0..ROUND_COST_MIN_SAMPLES {
            let (micros, tokens) = samples[index.min(samples.len() - 1)];
            feed(&mut costs, rung, u64::from(micros), tokens as usize);
        }
    }
    for (rung, micros) in [
        ("packed-speculative1x8-drafts7-tokens8", 17_054),
        ("packed-speculative1x8-drafts7-tokens7", 14_882),
        ("packed-speculative1x8-drafts7-tokens6", 14_646),
        ("packed-speculative1x8-drafts7-tokens4", 11_965),
        ("packed-speculative1x8-drafts7-tokens2", 10_702),
        ("speculative1x1", 7_610),
        ("packed-speculative1x8-drafts7-tokens5", 12_810),
    ] {
        for _ in 0..9 {
            feed(&mut costs, rung, micros, 1);
        }
    }
    let best = served
        .iter()
        .max_by(|left, right| {
            let rate = |(tokens, micros): &(u64, u64)| *tokens as f64 / *micros as f64;
            rate(left.1).total_cmp(&rate(right.1))
        })
        .map(|(rung, _)| *rung)
        .expect("every rung has a window");
    assert_ne!(
        best, "speculative1x1",
        "a wider rung served more over the fresh window"
    );
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the measured rungs fit one lane");
    assert_eq!(
        plan.named.name, best,
        "the cell stays on the rung whose whole fresh window served the most"
    );
    assert_ne!(
        plan.named.name, "speculative1x1",
        "the one-token rung cannot displace the prior"
    );
    assert_ne!(
        plan.named.name, "packed-speculative1x8-drafts7-tokens2",
        "a narrower rung cannot displace the prior either"
    );
}

#[test]
fn a_device_prefix_plan_stages_the_measured_width_not_the_captured_envelope() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let lane = lanes(1, 64, 512).remove(0);
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new().with_width_controller(false);
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens2",
            7_000,
            1,
            RoundKind::Steady,
        );
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            60_000,
            3,
            RoundKind::Steady,
        );
    }
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the measured device-prefix width fits");
    assert_eq!(plan.named.name, "packed-speculative1x8-drafts7-tokens2");
    assert_eq!(plan.lengths, vec![Some(2)]);
    assert_eq!(plan.total_rows, 2);
}

/// An under-sampled rung explores before a measured one — including a rung
/// that already has one or two fresh rounds. The reference's exploration
/// pass is `duration == 0`, and Ember's threshold is
/// [`ROUND_COST_MIN_SAMPLES`]: a single round is not yet a price.
#[test]
fn an_unmeasured_shape_is_explored_before_a_measured_one() {
    let catalog = packed_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let lane = lanes(1, 64, 512).remove(0);
    let empty = RoundCosts::new().with_width_controller(false);
    let first = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &empty)
        .expect("an unmeasured width is a candidate");
    // Equal (unmeasured) durations: the shape with the most expected
    // tokens wins.
    assert_eq!(first.named.name, "packed-speculative1x8-drafts7-tokens8");

    let now = std::time::Instant::now();
    let mut measured = RoundCosts::new().with_width_controller(false);
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        measured.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            12_000,
            3,
            RoundKind::Steady,
        );
    }
    let next = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &measured)
        .expect("an unmeasured narrower shape is still a candidate");
    assert_ne!(next.named.name, "packed-speculative1x8-drafts7-tokens8");
    assert_eq!(next.lengths, vec![next.lengths[0]]);
}

#[test]
fn a_round_cost_window_keeps_nine_samples_and_expires() {
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new();
    for micros in [10_000u64, 11_000, 12_000, 13_000, 14_000] {
        costs.observe_at(now, "g", micros, 1, RoundKind::Steady);
    }
    assert_eq!(costs.median_at(now, "g"), Some(12_000));
    // A late outlier cannot move a five-sample median.
    costs.observe_at(now, "g", 100_000, 1, RoundKind::Steady);
    assert_eq!(costs.median_at(now, "g"), Some(12_500));
    // A stale shape is unmeasured again.
    let stale = now - std::time::Duration::from_secs(2);
    let mut expired = RoundCosts::new().with_ttl(std::time::Duration::from_secs(1));
    expired.observe_at(stale, "g", 12_000, 1, RoundKind::Steady);
    assert_eq!(expired.median_at(now, "g"), None);
    assert_eq!(costs.median_at(now, "missing"), None);
}

#[test]
fn a_prefix_forecast_prices_widths_from_the_cumulative_curve() {
    let mut profile = AcceptanceProfile::new(8);
    // The default prior is 0.5, 0.25,...; width 1 is the pending token.
    assert_eq!(profile.expected_tokens(1, 1.0), 1.0);
    assert_eq!(profile.expected_tokens(3, 1.0), 1.75);
    profile.observe_round(7, 7, true, 0, None);
    for _ in 0..8 {
        profile.observe_round(7, 7, true, 0, None);
    }
    assert!(profile.expected_tokens(8, 1.0) > 6.0);
    // alpha < 1 inflates the tail, so the same curve prices a wide round
    // at least as much as it prices a narrow one.
    assert!(profile.expected_tokens(8, 0.6) >= profile.expected_tokens(4, 0.6));
    assert!(profile.curve().windows(2).all(|pair| pair[0] >= pair[1]));
    assert!(PrefixEstimate::new(0.5, 0).upper(0) >= 0.5);
}

#[test]
fn survival_extent_and_row_validation_follow_the_transport_rule() {
    // `transport.rs:194-210`.
    assert_eq!(survival_extent(3, 2, true), 3);
    assert_eq!(survival_extent(3, 2, false), 2);
    assert_eq!(survival_extent(3, 9, false), 3);
    let valid = [0.8f32, 0.4, 0.2, -1.0, -1.0, -1.0, -1.0];
    assert!(validate_survival(&valid, 3).is_ok());
    assert!(validate_survival(&[0.8, 0.9, 0.2, -1.0], 3).is_err());
    assert!(validate_survival(&[0.8, -1.0, 0.2], 3).is_err());
    assert!(validate_survival(&[0.8, 0.4, 0.2, 0.1], 3).is_err());
    assert!(validate_survival(&[f32::NAN, 0.4], 2).is_err());
}

#[test]
fn value_rate_matches_the_official_ordering() {
    // Ported from `utility.rs:94-119` and `utility.rs:168-179`.
    let narrow = ValueRate::new(17_300_000, 3.0 * OUTPUT_TOKEN_VALUE, 0.0);
    let wide = ValueRate::new(30_000_000, 8.0 * OUTPUT_TOKEN_VALUE, 0.0);
    assert!(wide.compare(narrow).is_gt());
    let known = ValueRate::new(1, 100.0, 0.0);
    let unknown_small = ValueRate::new(0, 64.0, 0.0);
    let unknown_large = ValueRate::new(0, 4096.0, 0.0);
    assert!(unknown_small.compare(known).is_gt());
    assert!(unknown_large.compare(unknown_small).is_gt());
    let small = ValueRate::new(8_000_000, 512.0, 4.0 * 0.04);
    let large = ValueRate::new(62_000_000, 4096.0, 0.0);
    assert!(large.compare(small).is_gt());
    let priced_large = ValueRate::new(62_000_000, 4096.0, 4.0 * 0.04);
    assert!(small.compare(priced_large).is_gt());
}

/// The width a plan submits follows the lane's official acceptance — the
/// confidence curve prices the rows — and the shape that runs it is the one
/// whose three-round window **served** the most.
///
/// The two lanes see the same round times and differ only in the tokens the
/// acceptance served, so the contrast is the measured rate: a high frame
/// serves three tokens per eight-row round and wins wide, an inverted frame
/// serves one whatever the width and loses to the narrower round.
#[test]
fn recorded_confidence_frames_pick_the_width_a_measured_window_serves() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let now = std::time::Instant::now();
    // `served` is the tokens each width's round emitted: two rows, four
    // rows, eight rows.
    let costs = |served: [usize; 3]| {
        let mut costs = RoundCosts::new().with_width_controller(false);
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            for ((graph, micros), tokens) in [
                ("packed-speculative1x8-drafts7-tokens2", 7_000u64),
                ("packed-speculative1x8-drafts7-tokens4", 9_000),
                ("packed-speculative1x8-drafts7-tokens8", 12_000),
            ]
            .into_iter()
            .zip(served)
            {
                costs.observe_at(now, graph, micros, tokens, RoundKind::Steady);
            }
        }
        costs
    };

    let mut high = lanes(1, 64, 512).remove(0);
    for _ in 0..32 {
        high.forecast.observe_confidence(&[0.9; 7], 8, 0);
    }
    let wide = catalog
        .plan_with_costs(std::slice::from_ref(&high), &policy, &costs([1, 2, 3]))
        .expect("the high-confidence frame plans");
    assert_eq!(wide.named.name, "packed-speculative1x8-drafts7-tokens8");
    assert_eq!(
        wide.lengths,
        vec![Some(8)],
        "the frame still prices the rows"
    );

    let mut low = lanes(1, 64, 512).remove(0);
    for _ in 0..32 {
        low.forecast.observe_confidence(&[0.1; 7], 8, 0);
    }
    let narrow = catalog
        .plan_with_costs(std::slice::from_ref(&low), &policy, &costs([1, 1, 1]))
        .expect("the inverted frame plans");
    assert_eq!(narrow.named.name, "packed-speculative1x8-drafts7-tokens2");
    assert_eq!(narrow.lengths, vec![Some(2)]);
    assert_ne!(narrow.named.name, wide.named.name);
}

#[test]
fn recorded_survival_rows_pick_the_official_next_width() {
    let catalog = packed_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = VerificationRequest {
        draft_tokens: Some(7),
        adaptive: Some(true),
        max_verification_tokens: Some(128),
        alpha: Some(0.6),
    }
    .resolve(&catalog)
    .unwrap();
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new();
    // Three rounds per shape, and the tokens the survival row implies: a
    // 0.9/0.8/0.7 curve serves three of eight rows, two of four, one of two.
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        for ((graph, micros), tokens) in [
            ("packed-speculative1x8-drafts7-tokens2", 7_000u64),
            ("packed-speculative1x8-drafts7-tokens4", 9_000),
            ("packed-speculative1x8-drafts7-tokens8", 12_000),
        ]
        .into_iter()
        .zip([1usize, 2, 3])
        {
            costs.observe_at(now, graph, micros, tokens, RoundKind::Steady);
        }
    }
    let mut lane = lanes(1, 64, 512).remove(0);
    let survival = [0.9f32, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3];
    for _ in 0..32 {
        lane.observe_round(7, 7, true, 0, Some(&survival));
    }
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the survival profile plans");
    assert_eq!(plan.named.name, "packed-speculative1x8-drafts7-tokens8");
}

#[test]
fn a_forecast_seeded_at_the_current_generation_carries_full_weight() {
    let profile = AcceptanceProfile::from_prior_at(&[0.5, 0.25, 0.125], 128);
    assert_eq!(profile.information(0, 128), 2.0);
    let mut profile = profile;
    profile.observe_confidence(&[0.5; 3], 4, 128);
    // The observation is aged at the same generated count, so the first
    // estimate is exactly the two-observation mean.
    assert!((profile.curve()[0] - 0.5).abs() < 1e-12);
    assert_eq!(profile.information(0, 128), 3.0);
}

#[test]
fn a_slower_speculative_model_makes_every_step_dense() {
    // The acceptance test: after both one-lane rates are measured
    // and speculation is slower, every admission — every step of a stream
    // or of a multi-lane wave — chooses dense.
    let mut policy = DenseFallbackPolicy::default();
    policy.observe_spec(1, 1, 23_000, RoundKind::Steady);
    policy.observe_dense(1, 6_500, RoundKind::Steady);
    // The measured `packed-speculative1x8-drafts7` shape on the distinct
    // corpus: ~1.41 accepted per 4 offers, one round at the dense step's
    // 3.5x cost. The expectation is the same arithmetic the admission
    // uses, so this is the losing arm, not an arbitrarily slow constant.
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::observed(4, 1))
            .expect("an acceptance estimate");
    let mut dense_steps = 0usize;
    for step in 0..1_000 {
        let cohort = step % (MAX_COHORT_LANES + 1);
        let (arm, reason) = policy.arm(cohort, Some(expected));
        assert_eq!(arm, SpecArm::Dense, "step {step} cohort {cohort}");
        if cohort == 1 {
            assert_eq!(reason, ArmReason::MeasuredDense);
        } else {
            assert_eq!(reason, ArmReason::MultiLane);
        }
        dense_steps += 1;
    }
    assert_eq!(dense_steps, 1_000);
}

#[test]
fn arm_reasons_are_distinct_trace_words() {
    let reasons = [
        ArmReason::MultiLane,
        ArmReason::Forced,
        ArmReason::CalibrateDense,
        ArmReason::MeasuredDense,
        ArmReason::MeasuredSpeculative,
        ArmReason::ProbeSpeculative,
        ArmReason::CohortSidecar,
        ArmReason::ProbeDense,
        ArmReason::NoAcceptance,
        ArmReason::NotEligible,
        ArmReason::Prefilled,
    ];
    let mut words: Vec<&str> = reasons.iter().map(|reason| reason.as_str()).collect();
    words.sort_unstable();
    words.dedup();
    assert_eq!(words.len(), reasons.len());
    assert_eq!(
        ArmReason::MeasuredSpeculative.as_str(),
        "measured-speculative"
    );
    assert_eq!(ArmReason::ProbeSpeculative.as_str(), "probe-speculative");
    assert_eq!(ArmReason::ProbeDense.as_str(), "probe-dense");
}

/// The measured gb202 manifest, its load plan and the signed facts. No
/// package payload and no device: the manifest carries the plan, graph
/// contracts and BaseModel/ServingContract records.
fn gb202() -> (ModelContract, LoadPlan, SpecPackageFacts) {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let facts = SpecPackageFacts::from_metadata(&meta, VOCAB);
    (model, plan, facts)
}

fn push_buffer(plan: &mut LoadPlan, name: &str, shape: &[u64], dtype: &str) {
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity: shape.iter().product::<u64>() * 4,
        dtype: dtype.to_string(),
        shape: shape.to_vec(),
        device: Some("device-test".to_string()),
        offset: None,
        arena_selector: None,
    });
}

#[test]
fn the_measured_gb202_package_passes_the_package_matrix() {
    let (model, plan, facts) = gb202();
    assert_eq!(facts.manifest_version, 4);
    assert_eq!(facts.base_vocabulary, VOCAB as u64);
    assert_eq!(facts.base_spec, "mtp");
    assert!(!facts.base_model.is_empty());
    assert!(!facts.base_commit.is_empty());
    assert_eq!(facts.declared_widths, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(facts.eos_ids, vec![248046, 248044]);
    assert_eq!(facts.tokenizer_id_space, VOCAB);

    let eligibility = SpeculativeCatalog::validate_package(&model, &plan, &facts)
        .expect("the measured gb202 surface validates");
    let PackageEligibility::Eligible(catalog) = eligibility else {
        panic!("gb202 must be eligible");
    };
    assert_eq!(catalog.graphs().len(), 19);
    assert_eq!(catalog.max_batch(), 16);
    assert_eq!(catalog.max_width(), 6);
}

#[test]
fn payload2_abi6_contract3_accepts_the_measured_surface() {
    let (model, plan, facts) = gb202();
    let facts = SpecPackageFacts {
        manifest_version: 2,
        execution_abi: Some(6),
        contract_version: Some(3),
        package_identity: "gb202-package".to_string(),
        serving_model_id: "gb202".to_string(),
        serving_identity: "ab".repeat(32),
        pages: 64,
        state_rows: 16,
        page_tokens: 128,
        proposal_source: "mtp".to_string(),
        ..facts
    };
    assert_eq!(facts.declared_widths, vec![1, 2, 3, 4, 5, 6]);
    let eligibility = SpeculativeCatalog::validate_package(&model, &plan, &facts)
        .expect("a payload-2 ABI 6 / contract 3 surface validates");
    let PackageEligibility::Eligible(catalog) = eligibility else {
        panic!("payload-2 ABI 6 with contract 3 must be eligible");
    };
    assert_eq!(catalog.graphs().len(), 19);
    assert_eq!(catalog.max_batch(), 16);
    assert_eq!(catalog.max_width(), 6);
}

#[test]
fn a_dense_package_is_a_fallback_not_a_refusal() {
    let dense = GraphContract {
        pending_token: None,
        name: "decode1".to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let (_, plan, _) = gb202();
    // A format-6 package with no speculative surface still falls back; the
    // refusal is only for a v6 package that claims one.
    let facts = SpecPackageFacts {
        manifest_version: 6,
        ..SpecPackageFacts::default()
    };
    assert_eq!(
        SpeculativeCatalog::validate_package(&model(vec![dense]), &plan, &facts)
            .expect("a dense package is not a refusal"),
        PackageEligibility::NoSpeculativeGraphs
    );
}

#[test]
fn structural_refusals_are_typed() {
    let (model_v4, plan, facts) = gb202();
    let mut missing = speculative("speculative1x3");
    missing
        .inputs
        .retain(|input| input.name != "draft_page_tables");
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model(vec![missing]), &plan, &facts),
        Err(SpecRefusal::MissingDraft { .. })
    ));

    let mut corrupt = speculative("speculative1x3");
    corrupt.inputs[0].indexing = 2;
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model(vec![corrupt]), &plan, &facts),
        Err(SpecRefusal::CorruptGraph { .. })
    ));

    let mut extra = speculative("speculative1x3");
    extra.inputs.push(ContractInput {
        name: "surprise".to_string(),
        source: 99,
        indexing: 1,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model(vec![extra]), &plan, &facts),
        Err(SpecRefusal::CorruptGraph { .. })
    ));

    let mut graphs = model_v4.graphs.clone();
    graphs.push(speculative("speculative1x3"));
    let duplicate = ModelContract {
        graphs,
        ..model_v4.clone()
    };
    assert!(matches!(
        SpeculativeCatalog::validate_package(&duplicate, &plan, &facts),
        Err(SpecRefusal::DuplicateGraph { .. })
    ));

    let mut graphs = model_v4.graphs.clone();
    graphs.push(GraphContract {
        pending_token: None,
        name: "proposal1".to_string(),
        kind: 10,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    });
    let proposal = ModelContract {
        graphs,
        ..model_v4.clone()
    };
    assert!(matches!(
        SpeculativeCatalog::validate_package(&proposal, &plan, &facts),
        Err(SpecRefusal::UnsupportedAbi { .. })
    ));
}

#[test]
fn width_base_vocab_and_abi_refusals_are_typed() {
    let (model_v4, plan, facts) = gb202();

    let mut narrow = facts.clone();
    narrow.declared_widths = vec![1, 2];
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &narrow),
        Err(SpecRefusal::WrongWidth { .. })
    ));

    let mut wider = facts.clone();
    wider.declared_widths.push(7);
    assert!(
        matches!(
            SpeculativeCatalog::validate_package(&model_v4, &plan, &wider),
            Ok(PackageEligibility::Eligible(_))
        ),
        "a declared width without a captured graph is a ceiling"
    );

    let mut no_widths = facts.clone();
    no_widths.declared_widths.clear();
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &no_widths),
        Err(SpecRefusal::WrongWidth { .. })
    ));

    let mut stale = facts.clone();
    stale.base_commit.clear();
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &stale),
        Err(SpecRefusal::StaleBase { .. })
    ));

    let mut not_mtp = facts.clone();
    not_mtp.base_spec = "dense".to_string();
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &not_mtp),
        Err(SpecRefusal::StaleBase { .. })
    ));

    let mut base_vocab = facts.clone();
    base_vocab.base_vocabulary = 1;
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &base_vocab),
        Err(SpecRefusal::MismatchedVocab { .. })
    ));

    let mut tokenizer = facts.clone();
    tokenizer.tokenizer_id_space = VOCAB + 1;
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &tokenizer),
        Err(SpecRefusal::MismatchedVocab { .. })
    ));

    let mut eos = facts.clone();
    eos.eos_ids.push(VOCAB as u64 + 4);
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &eos),
        Err(SpecRefusal::MismatchedVocab { .. })
    ));

    let mut v6 = facts.clone();
    v6.manifest_version = 6;
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &plan, &v6),
        Err(SpecRefusal::UnsupportedAbi { .. })
    ));

    let mut short = plan.clone();
    short
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "completion_records")
        .expect("measured completion table")
        .shape = vec![2, 16, 8];
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &short, &facts),
        Err(SpecRefusal::UnsupportedAbi { .. })
    ));

    let mut wrong_dtype = plan.clone();
    wrong_dtype
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "completion_records")
        .expect("measured completion table")
        .dtype = "float32".to_string();
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &wrong_dtype, &facts),
        Err(SpecRefusal::UnsupportedAbi { .. })
    ));

    let mut absent = plan.clone();
    absent
        .buffers
        .retain(|buffer| buffer.name != "completion_records");
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &absent, &facts),
        Err(SpecRefusal::UnsupportedAbi { .. })
    ));

    let mut missing_input = plan.clone();
    missing_input
        .buffers
        .retain(|buffer| buffer.name != "query_lengths");
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &missing_input, &facts),
        Err(SpecRefusal::CorruptGraph { .. })
    ));

    let mut violated = plan;
    violated.violations.push("synthetic violation".to_string());
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &violated, &facts),
        Err(SpecRefusal::CorruptGraph { .. })
    ));
}

#[test]
fn completion_layout_reads_the_declared_capacity() {
    let (model, mut plan, _) = gb202();
    plan.buffers
        .iter_mut()
        .find(|buffer| buffer.name == "completion_records")
        .expect("measured completion table")
        .shape = vec![2, 16, 21];
    let layout = completion_layout(&plan, 5).expect("T=5 is a complete 21-word row");
    assert_eq!(
        (layout.lanes(), layout.words(), layout.token_capacity()),
        (16, 21, Some(5))
    );

    // A declared T=8 table is not the package's T=5 geometry.
    let error = completion_layout(&plan, 8).unwrap_err().to_string();
    assert!(error.contains("21"), "{error}");
    assert!(error.contains("completion_token_capacity 8"), "{error}");
    // `T` is 1..=8: zero has no token slot and nine exceeds field 15.
    for capacity in [0u64, 9] {
        let error = completion_layout(&plan, capacity).unwrap_err().to_string();
        assert!(error.contains("1..=8"), "{error}");
    }

    // The survival frame follows the declared depth: T-1 = 4.
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model) else {
        panic!("the gb202 catalogue must classify");
    };
    let mut survival = plan.clone();
    push_buffer(
        &mut survival,
        "completion_speculative_survival",
        &[2, 16, 4],
        "float32",
    );
    validate_confidence(&survival, layout, &catalog, 5).unwrap();
    let mut too_deep = survival;
    if let Some(buffer) = too_deep
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "completion_speculative_survival")
    {
        buffer.shape = vec![2, 16, 7];
    }
    let error = validate_confidence(&too_deep, layout, &catalog, 5)
        .unwrap_err()
        .to_string();
    assert!(error.contains("[2, 16, 4]"), "{error}");
}

#[test]
fn confidence_frames_are_validated_when_present() {
    let (model_v4, plan, facts) = gb202();

    let mut malformed = plan.clone();
    push_buffer(
        &mut malformed,
        "completion_speculative_survival",
        &[2, 16, 6],
        "float32",
    );
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &malformed, &facts),
        Err(SpecRefusal::MalformedConfidenceFrame { .. })
    ));

    let mut wrong_type = plan.clone();
    push_buffer(
        &mut wrong_type,
        "completion_speculative_survival",
        &[2, 16, 7],
        "bfloat16",
    );
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &wrong_type, &facts),
        Err(SpecRefusal::MalformedConfidenceFrame { .. })
    ));

    let mut unknown = plan.clone();
    push_buffer(&mut unknown, "proposal_confidence", &[2, 16, 7], "float32");
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &unknown, &facts),
        Err(SpecRefusal::UnsupportedAbi { .. })
    ));

    let mut valid = plan;
    push_buffer(
        &mut valid,
        "completion_speculative_survival",
        &[2, 16, 7],
        "float32",
    );
    assert!(matches!(
        SpeculativeCatalog::validate_package(&model_v4, &valid, &facts),
        Ok(PackageEligibility::Eligible(_))
    ));
}

#[test]
fn accepted_rejected_partial_and_budget_rounds_publish_once() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let scripts = [
        (vec![10, 11], 2, 12, vec![10, 11, 12]),
        (vec![20, 21], 0, 22, vec![22]),
        (vec![30, 31], 1, 32, vec![30, 32]),
    ];
    let mut published = host.lane.text.clone();
    for (drafts, accepted, sample, expected) in scripts {
        let record = device.round(&graph, &host.limits, &drafts, accepted, sample);
        let layout = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
        let mut table = vec![0u8; layout.table_bytes()];
        put_record(&mut table, &layout, 1, 7, &record);
        let measured = ember_core::completion::read_record(&table, &layout, 1, 7).unwrap();
        let planned = host
            .limits
            .max_new_tokens
            .saturating_sub(host.lane.generated)
            .min(3);
        let outcome = host
            .commit(&graph, planned, &measured, measured.sampled)
            .unwrap();
        assert_eq!(outcome.publish.published, expected);
        published.extend_from_slice(&outcome.publish.published);
        assert_eq!(host.lane.text, published);
    }
    let record = device.round(&graph, &host.limits, &[], 0, 33);
    let outcome = host.commit(&graph, 1, &record, record.sampled).unwrap();
    published.extend_from_slice(&outcome.publish.published);
    assert_eq!(published, vec![900, 10, 11, 12, 22, 30, 32, 33]);
    assert!(!published.contains(&20) && !published.contains(&21) && !published.contains(&31));
    assert_eq!(outcome.publish.end, Some(End::Length));
    assert_eq!(outcome.published_tokens, 8);
    assert_eq!(
        outcome.round_tokens, 1,
        "the last round published one token"
    );
    assert_eq!(outcome.snapshot_point, 60);
    assert_eq!(host.lane.last_sequence, Some(record.sequence));
}

#[test]
fn eos_clips_publication_and_leaves_the_terminal_pending() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let record = device.round(&graph, &host.limits, &[40, EOS], 2, 42);
    assert_eq!(record.vector(), &[40, EOS as i64]);
    assert_eq!(record.accepted, record.emitted);
    let outcome = host.commit(&graph, 3, &record, record.sampled).unwrap();
    assert_eq!(outcome.publish.published, vec![40]);
    assert_eq!(host.lane.pending, Some(EOS));
    assert_eq!(outcome.publish.end, Some(End::Stop));
    assert!(!host.lane.text.contains(&EOS));
    assert!(host.commit(&graph, 0, &record, record.sampled).is_err());
    assert!(!host.lane.text.contains(&42));
}

#[test]
fn admission_token_must_fit_the_declared_vocabulary() {
    let outside = admission(7, 53, VOCAB);
    assert!(ServingLane::from_admission_record(
        &outside,
        7,
        53,
        VOCAB,
        8,
        512,
        vec![EOS],
        EosPolicy::default(),
        VOCAB,
        false,
        false,
    )
    .is_err());

    let inside = admission(7, 53, VOCAB - 1);
    assert!(ServingLane::from_admission_record(
        &inside,
        7,
        53,
        VOCAB - 1,
        8,
        512,
        vec![EOS],
        EosPolicy::default(),
        VOCAB,
        false,
        false,
    )
    .is_ok());
}

/// A restored lane is admitted from the **suffix prefill** record, whose
/// endpoint is the whole prompt, not from the restore record. The restore
/// row reports the prefix endpoint and generated = 0; using it would
/// truncate the sidecar's consumed count and its lag.
#[test]
fn a_suffix_prefill_record_admits_a_lane_restored_from_a_prefix() {
    let suffix = admission(7, 53, 900);
    let lane = ServingLane::from_admission_record(
        &suffix,
        7,
        53,
        900,
        8,
        512,
        vec![EOS],
        EosPolicy::default(),
        VOCAB,
        false,
        false,
    )
    .expect("the suffix endpoint admits the lane");
    assert_eq!(lane.lane.consumed, 53);
    assert_eq!(lane.lane.generated, 1);
    assert_eq!(lane.lane.pending, Some(900));
    assert_eq!(
        lane.limits.lag_tokens,
        Some(1),
        "the draft cursor is the suffix endpoint's, not the restored prefix's"
    );

    let mut restore = admission(7, 48, 900);
    restore.generated = 0;
    restore.sampled = -1;
    assert!(
        ServingLane::from_admission_record(
            &restore,
            7,
            53,
            900,
            8,
            512,
            vec![EOS],
            EosPolicy::default(),
            VOCAB,
            false,
            false,
        )
        .is_err(),
        "the restore record is not an admission"
    );
}

#[test]
fn max_tokens_one_publishes_admission_without_a_round() {
    let (host, _) = lane(7, 53, 900, 1, 512).unwrap();
    assert_eq!(host.lane.text, vec![900]);
    assert_eq!(host.lane.end, Some(End::Length));
    let catalog =
        match SpeculativeCatalog::classify(&model(vec![speculative("speculative1x3")])) {
            PackageEligibility::Eligible(catalog) => catalog,
            other => panic!("unexpected eligibility: {other:?}"),
        };
    assert!(catalog.plan(&[host], 3).is_err());
}

#[test]
fn grammar_completion_upgrades_length_and_never_runs_wide() {
    let (mut host, mut device) = lane(7, 53, 900, 2, 512).unwrap();
    host.lane.grammar = true;
    let graph = SpecGraph::from_name("speculative1x1").unwrap();
    assert!(host
        .commit(&graph, 1, &device.inactive_record(1), -1)
        .is_err());
    let record = device.round(&graph, &host.limits, &[], 0, 40);
    let mut grammar = |_token| Ok(GrammarStep::Complete);
    let outcome = host
        .commit_with_grammar(&graph, 1, &record, record.sampled, Some(&mut grammar))
        .unwrap();
    assert_eq!(outcome.publish.published, vec![40]);
    assert_eq!(outcome.publish.end, Some(End::Grammar));
}

#[test]
fn failed_commit_rolls_back_text_grammar_cursor_and_snapshot() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let before = host.lane.clone();
    let snapshot = host.lane.snapshot_point();
    let mut record = device.round(&graph, &host.limits, &[20, 21], 0, 22);
    record.consumed += 1;
    let mut calls = 0;
    let mut grammar = |_token| {
        calls += 1;
        Ok(GrammarStep::Tokens(vec![u32::MAX]))
    };
    // No grammar is required for this lane; passing one is itself refused
    // before either host or grammar state can move.
    assert!(host
        .commit_with_grammar(&graph, 3, &record, record.sampled, Some(&mut grammar))
        .is_err());
    assert_eq!(calls, 0);
    assert_eq!(host.lane, before);
    assert_eq!(host.lane.snapshot_point(), snapshot);
    assert!(!host.lane.text.contains(&22));

    // A valid retry after restoring the device transaction publishes only
    // the target bonus token, never either rejected draft. The malformed
    // device round above had already advanced device state, so recovery
    // starts from a clean device transaction at the lane's committed point.
    let mut retry_device = DeviceLane::new(7, 6, 53, 900, &host.limits);
    let record = retry_device.round(&graph, &host.limits, &[], 0, 22);
    let outcome = host.commit(&graph, 3, &record, record.sampled).unwrap();
    assert_eq!(outcome.publish.published, vec![22]);
    assert_eq!(host.lane.text, vec![900, 22]);
}

#[test]
fn failed_commit_does_not_advance_the_acceptance_estimate() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let record = device.round(&graph, &host.limits, &[10, 11], 2, 12);
    host.commit(&graph, 3, &record, record.sampled).unwrap();
    assert_eq!(host.acceptance, AcceptanceEstimate::observed(2, 2));

    let acceptance = host.acceptance;
    let lane = host.lane.clone();
    let mut bad = device.round(&graph, &host.limits, &[20, 21], 0, 22);
    bad.consumed += 1;
    assert!(host.commit(&graph, 3, &bad, bad.sampled).is_err());
    assert_eq!(host.acceptance, acceptance);
    assert_eq!(host.lane, lane);
}

#[test]
fn batch_records_use_physical_slots_and_finish_independently() {
    let (mut a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
    let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative2x3").unwrap();
    let plan_input = model(vec![
        speculative("speculative2x3"),
        speculative("speculative1x1"),
    ]);
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&plan_input)
    else {
        panic!("eligible test catalog")
    };
    let plan = catalog.plan(&[a.clone(), b.clone()], 3).unwrap();
    assert_eq!(plan.lengths, vec![Some(3), Some(3)]);
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let layout = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
    let mut table = vec![0u8; layout.table_bytes()];
    // A is physical slot 7 even though it is submission row 0; B is slot 2.
    put_record(&mut table, &layout, 0, 7, &rec_a);
    put_record(&mut table, &layout, 0, 2, &rec_b);
    let read_a = ember_core::completion::read_record(&table, &layout, 0, 7).unwrap();
    let read_b = ember_core::completion::read_record(&table, &layout, 0, 2).unwrap();
    let out_a = a.commit(&graph, 3, &read_a, read_a.sampled).unwrap();
    let out_b = b.commit(&graph, 3, &read_b, read_b.sampled).unwrap();
    assert_eq!(out_a.publish.end, Some(End::Length));
    assert_eq!(out_b.publish.end, None);
    assert_eq!(a.lane.text, vec![900, 10, 11, 12]);
    assert_eq!(b.lane.text, vec![800, 22]);

    let one = SpecGraph::from_name("speculative1x1").unwrap();
    let next = dev_b.round(&one, &b.limits, &[], 0, EOS);
    let out_b = b.commit(&one, 1, &next, next.sampled).unwrap();
    assert_eq!(out_b.publish.published, Vec::<u32>::new());
    assert_eq!(out_b.publish.end, Some(End::Stop));
    assert_eq!(a.lane.text, vec![900, 10, 11, 12]);
}

#[test]
fn page_and_context_bounds_are_per_lane_not_wave_shared() {
    let (a, _) = lane(7, 53, 900, 8, 54).unwrap();
    let (b, _) = lane(8, 17, 800, 8, 512).unwrap();
    let PackageEligibility::Eligible(catalog) =
        SpeculativeCatalog::classify(&model(vec![speculative("speculative2x3")]))
    else {
        panic!("eligible test catalog")
    };
    let plan = catalog.plan(&[a, b], 3).unwrap();
    assert_eq!(
        plan.lengths,
        vec![Some(1), Some(3)],
        "lane 0's tight context must not shrink lane 1"
    );
    assert_eq!(plan.total_rows, 4);
}

fn fixture_key() -> [u8; 32] {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/publisher-abi5-fixture.json");
    let raw = std::fs::read(path).expect("publisher profile");
    let value: serde_json::Value = serde_json::from_slice(&raw).expect("publisher JSON");
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let key = entry["public_key"].as_array().expect("public key");
    let mut out = [0u8; 32];
    for (index, byte) in key.iter().enumerate() {
        out[index] = u8::try_from(byte.as_u64().expect("key byte")).expect("key range");
    }
    out
}

fn fixture_eligibility(name: &str) -> PackageEligibility {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    let mut pkg = ember_core::Package::open(&path).expect("fixture opens");
    let raw = pkg.manifest_raw.clone();
    pkg.verify_serving(&fixture_key())
        .expect("fixture authenticates");
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let model = meta.model_contract().expect("model contract");
    let plan = LoadPlan::build(&meta.directory().expect("directory")).expect("load plan");
    let facts = SpecPackageFacts::from_metadata(&meta, 2);
    match SpeculativeCatalog::validate_package(&model, &plan, &facts) {
        Ok(eligibility) => eligibility,
        Err(refusal) => PackageEligibility::Unusable(refusal),
    }
}

#[test]
fn abi5_ple_spec_positive_validates_against_the_merged_catalog() {
    let PackageEligibility::Eligible(catalog) =
        fixture_eligibility("abi5-ple-spec.safetensors")
    else {
        panic!("the genuine ABI5 package must be MTP-eligible");
    };
    assert_eq!(catalog.max_batch(), 1);
    assert_eq!(catalog.max_width(), 4);
    assert_eq!(catalog.graphs().len(), 1);
    assert_eq!(catalog.graphs()[0].name, "speculative1x4");
}

#[test]
fn abi5_speculative_surface_refusals_are_typed() {
    let cases = [
        (
            "abi5-ple-spec-bad-width.safetensors",
            "the graph width is not in the signed widths",
        ),
        (
            "abi5-ple-spec-wrong-parent.safetensors",
            "64-hex prepared-checkpoint identity",
        ),
        (
            "abi5-ple-spec-missing-draft.safetensors",
            "missing draft page view",
        ),
        (
            "abi5-ple-spec-bad-page-offset.safetensors",
            "aliases the target view",
        ),
        (
            "abi5-ple-spec-mixed-graph.safetensors",
            "corrupt speculative graph",
        ),
        (
            "abi5-ple-spec-no-graph.safetensors",
            "declares ServingContract.speculative_widths",
        ),
    ];
    for (name, expected) in cases {
        match fixture_eligibility(name) {
            PackageEligibility::Unusable(refusal) => {
                let text = refusal.to_string();
                assert!(
                    text.contains(expected),
                    "{name}: expected {expected:?}, got {text}"
                );
            }
            other => panic!("{name}: expected a typed refusal, got {other:?}"),
        }
    }

    // ABI 5 keeps a fixed completion row, so the 23-word mutant is refused
    // by the payload-2 preflight during authentication, before speculative
    // eligibility is computed. This is the earlier gate the legacy row-width
    // guard adds; the eligibility cases above still cover the MTP-specific
    // refusals.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/abi5-ple-spec-bad-completion.safetensors");
    let mut pkg = ember_core::Package::open(&path).expect("fixture opens");
    let error = pkg
        .verify_serving(&fixture_key())
        .expect_err("the 23-word completion row is refused");
    let text = error.to_string();
    assert!(
        matches!(error, ember_core::Error::Manifest(_)),
        "expected a typed manifest refusal, got: {text}"
    );
    assert!(text.contains("completion_records"), "{text}");
    assert!(text.contains("23-word row"), "{text}");
    assert!(text.contains("ABI 5"), "{text}");
}

#[test]
fn abi5_unextended_and_abi4_controls_are_not_misclassified() {
    assert_eq!(
        fixture_eligibility("abi5-plain.safetensors"),
        PackageEligibility::NoSpeculativeGraphs
    );
    assert_eq!(
        fixture_eligibility("abi4-contract2.safetensors"),
        PackageEligibility::NoSpeculativeGraphs
    );
}

#[test]
fn payload2_speculative_graphs_below_abi5_contract3_are_refused_by_name() {
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let facts = SpecPackageFacts {
        manifest_version: 2,
        execution_abi: Some(4),
        contract_version: Some(2),
        declared_widths: vec![1, 4],
        tokenizer_id_space: VOCAB,
        ..SpecPackageFacts::default()
    };
    match SpeculativeCatalog::validate_package(
        &model(vec![speculative("speculative1x4")]),
        &plan,
        &facts,
    ) {
        Err(SpecRefusal::UnsupportedAbi { detail }) => {
            assert!(detail.contains("ABI 5"), "{detail}");
            assert!(detail.contains("contract 3"), "{detail}");
        }
        other => panic!("expected UnsupportedAbi, got {other:?}"),
    }
}

#[test]
fn a_packed_device_prefix_catalog_plans_ceilings_not_allocated_prefixes() {
    let graphs = vec![
        speculative("speculative32x1"),
        speculative_device("packed-speculative32x8-drafts7-tokens33"),
        speculative_device("packed-speculative32x8-drafts7-tokens64"),
        speculative_device("packed-speculative32x8-drafts7-tokens128"),
        speculative_device("packed-speculative1x8-drafts7-tokens8"),
    ];
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model(graphs))
    else {
        panic!("the upstream packed surface must be eligible");
    };
    assert_eq!(catalog.max_drafts(), 7);
    assert_eq!(catalog.max_width(), 8);
    assert_eq!(
        catalog
            .graphs()
            .iter()
            .filter(|graph| graph.device_prefix)
            .count(),
        4
    );
    let policy = VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 128,
        alpha: 0.6,
    };
    let mut live = lanes(32, 64, 512);
    for lane in &mut live {
        for _ in 0..32 {
            lane.forecast.observe_confidence(&[0.9; 7], 8, 0);
        }
    }
    let plan = catalog
        .plan_with_policy(&live, &policy)
        .expect("the C32 packed wave plans");
    assert_eq!(plan.named.name, "packed-speculative32x8-drafts7-tokens128");
    assert!(plan.named.device_prefix);
    // Every lane stages its full legal ceiling; the captured program trims
    // to the 128-row budget, so the ceilings sum above P.
    assert_eq!(plan.lengths, vec![Some(8); 32]);
    assert_eq!(plan.total_rows, 256);
    assert_eq!(plan.ple_rows(), 128);

    let one = catalog
        .plan_with_policy(&lanes(1, 64, 512), &policy)
        .expect("the C1 packed wave plans");
    assert_eq!(one.named.name, "packed-speculative1x8-drafts7-tokens8");
    assert_eq!(one.lengths, vec![Some(8)]);
    assert_eq!(one.total_rows, 8);
    assert_eq!(one.ple_rows(), 8);
}

#[test]
fn a_speculative_graph_may_not_bind_both_length_sources() {
    let mut graph = speculative_device("packed-speculative1x8-drafts7-tokens8");
    graph.inputs.push(ContractInput {
        name: "query_lengths".to_string(),
        source: 5,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    match SpeculativeCatalog::classify(&model(vec![graph])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("both"), "{detail}");
        }
        other => panic!("expected a typed CorruptGraph, got {other:?}"),
    }
}

#[test]
fn a_device_prefix_package_validates_its_ceiling_and_confidence_surfaces() {
    let graphs = vec![
        speculative("speculative32x1"),
        speculative_device("packed-speculative32x8-drafts7-tokens128"),
    ];
    let model = model(graphs.clone());
    let facts = payload2_facts();
    let eligible = SpeculativeCatalog::validate_package(
        &model,
        &synthetic_plan(&graphs, true, true, &[2, 16, 7], "int32"),
        &facts,
    )
    .expect("the synthetic DSV41 surface validates");
    let PackageEligibility::Eligible(catalog) = eligible else {
        panic!("the synthetic DSV41 surface must be eligible");
    };
    assert_eq!(catalog.max_drafts(), 7);

    let mut no_prefix = synthetic_plan(&graphs, true, true, &[2, 16, 7], "int32");
    no_prefix
        .buffers
        .retain(|buffer| buffer.name != ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER);
    match SpeculativeCatalog::validate_package(&model, &no_prefix, &facts) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("speculative_prefix_limits"), "{detail}");
        }
        other => panic!("expected CorruptGraph, got {other:?}"),
    }

    let no_confidence = synthetic_plan(&graphs, true, false, &[2, 16, 7], "int32");
    match SpeculativeCatalog::validate_package(&model, &no_confidence, &facts) {
        Err(SpecRefusal::UnsupportedAbi { detail }) => {
            assert!(detail.contains("proposal_confidence"), "{detail}");
        }
        other => panic!("expected UnsupportedAbi, got {other:?}"),
    }

    let wrong_shape = synthetic_plan(&graphs, true, true, &[2, 16, 6], "int32");
    match SpeculativeCatalog::validate_package(&model, &wrong_shape, &facts) {
        Err(SpecRefusal::MalformedConfidenceFrame { buffer, .. }) => {
            assert_eq!(buffer, "proposal_confidence");
        }
        other => panic!("expected MalformedConfidenceFrame, got {other:?}"),
    }

    let wrong_prefix_dtype = synthetic_plan(&graphs, true, true, &[2, 16, 7], "int64");
    match SpeculativeCatalog::validate_package(&model, &wrong_prefix_dtype, &facts) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("int32"), "{detail}");
        }
        other => panic!("expected CorruptGraph, got {other:?}"),
    }
}

/// The upstream ABI-6 8-input shape: the six row/frame bindings, one
/// `page_tables` view and exactly one length source. The DSV41 package has
/// no draft page view and no copy rows at all; proposals live inside the
/// captured program.
fn continuation(name: &str, device_prefix: bool) -> GraphContract {
    let mut inputs: Vec<ContractInput> = REQUIRED_INPUTS
        .iter()
        .filter(|required| {
            matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29)
                || (required.source == 14 && required.buffer == "page_tables")
        })
        .map(|required| ContractInput {
            name: required.buffer.to_string(),
            source: required.source,
            indexing: required.indexing,
            value_offset: 0,
            padding: required.padding,
            tensor: None,
        })
        .collect();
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
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs,
    }
}

#[test]
fn dsv41_eight_input_catalog_is_eligible_and_selects_the_speculative_family() {
    let mut packed = continuation("packed-speculative32x8-drafts7-tokens128", true);
    packed.state_rows_per_request = 8;
    let graphs = vec![
        continuation("speculative32x1", false),
        continuation("speculative1x1", false),
        packed,
    ];
    let mut model = model(graphs.clone());
    // The DSV41 package has one KV view; proposals are allocated from the
    // target pages by the captured program, not a host draft view.
    model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    model.cache.regions = 1;
    let facts = payload2_facts();
    let mut plan = synthetic_plan(&graphs, true, true, &[2, 16, 7], "int32");
    let needed: Vec<&str> = graphs
        .iter()
        .flat_map(|graph| graph.inputs.iter().map(|input| input.name.as_str()))
        .chain(["completion_records", "proposal_confidence"])
        .collect();
    plan.buffers
        .retain(|buffer| needed.contains(&buffer.name.as_str()));

    let eligibility = SpeculativeCatalog::validate_package(&model, &plan, &facts)
        .expect("the DSV41 8-input catalog validates");
    let PackageEligibility::Eligible(catalog) = eligibility else {
        panic!("the DSV41 8-input catalog must be eligible");
    };
    assert_eq!(catalog.graphs().len(), 3);
    assert_eq!(catalog.max_width(), 8);
    assert_eq!(catalog.max_drafts(), 7);
    assert!(!catalog.graphs()[0].draft_bindings);
    assert!(!catalog.graphs()[1].draft_bindings);
    assert!(catalog.graphs()[2].device_prefix);
    assert!(!catalog.graphs()[2].draft_bindings);
    assert_eq!(catalog.graphs()[2].state_rows_per_request, 8);
    // Flare derives the execution block from the catalogue, so the
    // width-one continuation is staged with the packed round's eight rows
    // even though its own graph declares one.
    assert_eq!(catalog.execution_rows(), 8);
    assert_eq!(catalog.execution_rows_for(&catalog.graphs()[0]), 8);
    assert_eq!(catalog.execution_rows_for(&catalog.graphs()[2]), 8);

    // Decode width one selects the 8-input continuation; a width above one
    // selects the package's packed graph, exactly as the reference routes
    // decode to GraphKind::Speculative.
    assert_eq!(
        catalog.graph_for(32, 1, false).expect("width one").name,
        "speculative32x1"
    );
    assert_eq!(
        catalog.graph_for(1, 8, false).expect("width eight").name,
        "packed-speculative32x8-drafts7-tokens128"
    );
    // A one-lane plan runs an exact one-lane capture, not the padded
    // 32-lane packed graph. This synthetic catalogue has no batch-1 packed
    // graph, so the exact width-one capture is the only unpadded shape; the
    // real DSV41 catalogue selects its `packed-speculative1x8` here.
    let lanes = lanes(1, 64, 512);
    let plan = catalog.plan(&lanes, 8).expect("one lane plans width eight");
    assert_eq!(plan.named.name, "speculative1x1");
    assert_eq!(plan.lengths, vec![Some(1)]);
}

/// The ABI-6 family may declare the packed round's eight-row execution
/// block; the ABI-4 fifteen-input operation keeps its one-row contract.
/// A plan whose state-row row is narrower than the declared block cannot
/// stage `state_slot + column`, so it is refused at boot.
#[test]
fn eight_state_rows_are_accepted_for_abi6_and_refused_for_abi4() {
    let facts = payload2_facts();

    let mut eight = continuation("speculative1x1", false);
    eight.state_rows_per_request = 8;
    let mut abi6_model = model(vec![eight.clone()]);
    abi6_model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    abi6_model.cache.regions = 1;
    let plan = synthetic_plan(&[eight.clone()], false, false, &[], "int32");
    let eligibility = SpeculativeCatalog::validate_package(&abi6_model, &plan, &facts)
        .expect("eight rows validate on an ABI-6 continuation");
    let PackageEligibility::Eligible(catalog) = eligibility else {
        panic!("the ABI-6 eight-row graph must be eligible");
    };
    assert_eq!(catalog.execution_rows(), 8);

    let mut narrow = plan.clone();
    let state = narrow
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_state_rows")
        .unwrap();
    state.shape = vec![32, 7];
    state.capacity = 32 * 7 * 8;
    match SpeculativeCatalog::validate_package(&abi6_model, &narrow, &facts) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("request_state_rows"), "{detail}");
            assert!(detail.contains("8"), "{detail}");
        }
        other => panic!("expected a narrow-block refusal, got {other:?}"),
    }

    let mut nine = eight.clone();
    nine.state_rows_per_request = 9;
    assert!(matches!(
        SpeculativeCatalog::classify(&model(vec![nine])),
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { .. })
    ));

    let mut abi4 = speculative("speculative1x1");
    abi4.state_rows_per_request = 8;
    match SpeculativeCatalog::classify(&model(vec![abi4])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("ABI-4"), "{detail}");
        }
        other => panic!("the ABI-4 fifteen-input path must stay one row: {other:?}"),
    }
}

/// ABI-6 declares `draft_cursor.lag_tokens = 0`; binding it before commit
/// makes field 13 equal the record's consumed count. A graph without the
/// field keeps the admission-derived lag, so the ABI-4 path is untouched.
#[test]
fn the_declared_draft_cursor_lag_binds_before_commit() {
    let mut declared = speculative_device("packed-speculative2x3-drafts2-tokens6");
    declared.draft_cursor_lag = Some(0);
    let PackageEligibility::Eligible(catalog) =
        SpeculativeCatalog::classify(&model(vec![declared]))
    else {
        panic!("the synthetic ABI-6 graph must be eligible");
    };
    let named = &catalog.graphs()[0];
    let (mut host, _) = lane(7, 53, 900, 8, 512).unwrap();
    assert_eq!(host.limits.lag_tokens, Some(1), "admission derives lag one");
    named.apply_commit_lag(&mut host.limits);
    assert_eq!(host.limits.lag_tokens, Some(0));
    let mut device = DeviceLane::new(7, 5, 53, 900, &host.limits);
    let record = device.round(&named.graph, &host.limits, &[10, 11], 2, 12);
    assert_eq!(record.draft_cursor, record.consumed);
    let outcome = host
        .commit(&named.graph, 3, &record, record.sampled)
        .expect("lag zero accepts field 13 == consumed");
    assert_eq!(outcome.publish.published, vec![10, 11, 12]);

    let PackageEligibility::Eligible(plain) =
        SpeculativeCatalog::classify(&model(vec![speculative_device(
            "packed-speculative2x3-drafts2-tokens6",
        )]))
    else {
        panic!("the graph without a cursor field must be eligible");
    };
    let (mut host, _) = lane(7, 53, 900, 8, 512).unwrap();
    plain.graphs()[0].apply_commit_lag(&mut host.limits);
    assert_eq!(
        host.limits.lag_tokens,
        Some(1),
        "a graph without field 5 keeps the admission lag"
    );
}

#[test]
fn an_eight_input_round_refuses_a_truncated_or_draft_bearing_shape() {
    let facts = payload2_facts();
    let mut model = model(Vec::new());
    model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    model.cache.regions = 1;

    let mut truncated = continuation("speculative1x1", false);
    truncated
        .inputs
        .retain(|input| input.name != "sample_enabled");
    let plan = synthetic_plan(&[truncated.clone()], false, false, &[], "int32");
    assert!(matches!(
        SpeculativeCatalog::validate_package(
            &ModelContract {
                graphs: vec![truncated],
                ..model.clone()
            },
            &plan,
            &facts
        ),
        Err(SpecRefusal::CorruptGraph { .. })
    ));

    let mut draft_bearing = continuation("speculative1x1", false);
    draft_bearing.inputs.push(ContractInput {
        name: "draft_page_tables".to_string(),
        source: 14,
        indexing: 3,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    draft_bearing
        .inputs
        .retain(|input| input.name != "page_tables");
    let plan = synthetic_plan(&[draft_bearing.clone()], false, false, &[], "int32");
    assert!(matches!(
        SpeculativeCatalog::validate_package(
            &ModelContract {
                graphs: vec![draft_bearing],
                ..model
            },
            &plan,
            &facts
        ),
        Err(SpecRefusal::CorruptGraph { detail, .. })
            if detail.contains("draft page view")
    ));
}

#[test]
fn stop_holdback_covers_round_boundaries_and_utf8() {
    let stops = vec!["STOP".to_string()];
    assert_eq!(streamable_text("aS", &stops, false), "a");
    assert_eq!(streamable_text("aST", &stops, false), "a");
    assert_eq!(streamable_text("aSTOP!hidden", &stops, false), "a");
    assert_eq!(streamable_text("aS", &stops, true), "aS");
    assert_eq!(streamable_text("🦀S", &stops, false), "🦀");
    assert_eq!(streamable_text("🦀", &stops, true), "🦀");
    let empty = vec![String::new()];
    assert_eq!(streamable_text("anything", &empty, false), "anything");
}
