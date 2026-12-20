//! Unit and device-fixture tests for the speculative serving surface.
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
    w[16..24].fill(-1);
    let copy_len = record.tokens.len().min(8);
    w[16..16 + copy_len].copy_from_slice(&record.tokens[..copy_len]);
    w
}

fn put_record(table: &mut [u8], layout: &RecordLayout, frame: usize, slot: usize, record: &Record) {
    let offset = layout.row_offset(frame, slot).unwrap();
    let bytes: Vec<u8> = words(record)
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    table[offset..offset + bytes.len()].copy_from_slice(&bytes);
}

fn admission(generation: i64, prompt: usize, first: u32) -> Record {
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
        tokens: ember_core::mtp::padded_tokens(
            ember_core::mtp::ABI4_RECORD_TOKENS,
            &[first as i64],
        ),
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
    let PackageEligibility::Eligible(catalog) =
        SpeculativeCatalog::classify(&model(names.iter().map(|name| speculative(name)).collect()))
    else {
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

#[test]
fn crowded_pricing_requires_device_allocation_even_with_a_confidence_buffer() {
    use super::crowded::Pricing;
    let names = ["packed-speculative4x8-drafts7-tokens8"];
    let host = packed_catalog(&names);
    let device = packed_device_catalog(&names);
    assert!(Pricing::for_boot(true, true, Some(&device)).is_some());
    assert!(Pricing::for_boot(true, true, Some(&host)).is_none());
    assert!(Pricing::for_boot(true, true, None).is_none());
    assert!(Pricing::for_boot(true, false, Some(&device)).is_none());
    assert!(Pricing::for_boot(false, true, Some(&device)).is_none());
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
    VerificationPolicy {
        alpha: 0.6,
        ..VerificationPolicy::for_catalog(catalog)
    }
}

// Price the fixture's samples at their own instant, regardless of how long
// the host took to construct the lanes or run the preceding rounds.
fn plan_one_at(
    now: std::time::Instant,
    catalog: &SpeculativeCatalog,
    lane: &ServingLane,
    policy: &VerificationPolicy,
    costs: &RoundCosts,
) -> Result<RoundPlan> {
    catalog
        .plan_with_costs_priced_at(std::slice::from_ref(lane), policy, costs, now)
        .map(|(plan, _, _)| plan)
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
        SpeculativeCatalog::classify(&model(vec![speculative("speculative1x129")])),
        PackageEligibility::Unusable(SpecRefusal::WrongWidth { width: 129, .. })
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
    let PackageEligibility::Eligible(catalog) =
        SpeculativeCatalog::classify(&model(names.iter().map(|name| speculative(name)).collect()))
    else {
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
fn serving_policy_uses_signed_depth_and_only_budgets_packed_graphs() {
    let packed = packed_catalog(&["packed-speculative2x4-drafts3-tokens8"]);
    let rectangular = packed_catalog(&["speculative2x4"]);
    assert_eq!(
        VerificationPolicy::for_catalog(&packed),
        VerificationPolicy {
            draft_tokens: 3,
            adaptive: true,
            max_verification_tokens: 8,
            alpha: 1.0,
        }
    );
    assert_eq!(
        VerificationPolicy::for_catalog(&rectangular),
        VerificationPolicy {
            draft_tokens: 3,
            ..VerificationPolicy::default()
        }
    );
}

#[test]
fn fixed_width_takes_the_widest_captured_packed_graph() {
    let catalog = full_packed_catalog();
    let policy = VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        ..VerificationPolicy::default()
    };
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
    let policy = VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        ..VerificationPolicy::default()
    };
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
    let policy = c32_policy(&catalog);

    // No acceptance history: the policy prior is 0.5, 0.25, ... at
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
    let policy = VerificationPolicy {
        max_verification_tokens: 64,
        alpha: 0.6,
        ..VerificationPolicy::for_catalog(&catalog)
    };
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
    let policy = VerificationPolicy {
        max_verification_tokens: 0,
        ..VerificationPolicy::for_catalog(&catalog)
    };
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
                let record =
                    devices[index].round(&plan.named.graph, &hosts[index].limits, &[], 0, sample);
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
/// The #615 post-merge A/B (`david/ember#615` comment 28133) is the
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
        ..policy.clone()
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
    // With the policy cold-start acceptance the same table takes the
    // probe arm: the request itself fills the missing speculative window.
    let prior =
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::official_prior())
            .expect("the cold prior prices a one-lane round");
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
    // of rounds and 2 on another 27 % (issue #564, comment 24442). A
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
            .expect("the cold prior prices a one-lane round");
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
            .expect("the cold prior prices a one-lane round");
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Dense, ArmReason::MeasuredDense)
    );
}

#[test]
fn a_graph_build_is_not_a_rate_sample() {
    // A cold 16-token request speculates four rounds; each is the first
    // launch of a shape and pays its capture (issue #564, comment 24872:
    // four `spec round` lines in the 41k cell, then seven `measured-dense`
    // requests; comment 24442: 185-201 ms with `stage_us` 156-173 ms).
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
            .expect("the cold prior prices a one-lane round");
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
    // Multi-lane cohorts never probe.
    assert_eq!(policy.take_probe(2, SpecArm::Dense), None);
}

/// A valid package may have no batch-one capture. In that case the measured
/// shape order still plans one lane, including exploration of an unpriced shape.
#[test]
fn one_lane_without_a_controller_rung_prices_its_padded_shapes() {
    let narrow = "packed-speculative2x8-drafts7-tokens4";
    let wide = "packed-speculative2x8-drafts7-tokens8";
    let catalog = packed_device_catalog(&[narrow, wide]);
    let policy = c32_policy(&catalog);
    let lane = lanes(1, 64, 512).remove(0);
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new();
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(now, narrow, 9_000, 2, RoundKind::Steady);
    }
    let probe = plan_one_at(now, &catalog, &lane, &policy, &costs).unwrap();
    assert_eq!(probe.named.name, wide);
    assert!(probe.probe);
    assert_eq!(probe.width_reason, None);
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(now, wide, 60_000, 3, RoundKind::Steady);
    }
    let plan = plan_one_at(now, &catalog, &lane, &policy, &costs).unwrap();
    assert_eq!(plan.named.name, narrow);
    assert_eq!(plan.lengths, vec![Some(4)]);
    assert!(!plan.probe);
}

/// The recorded C1 ladder with its measured policy, one lane whose forecast
/// carries the cold prior.
fn recorded_c1_choice() -> (SpeculativeCatalog, VerificationPolicy, ServingLane) {
    let catalog = packed_device_catalog(&[
        "speculative1x1",
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens3",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens5",
        "packed-speculative1x8-drafts7-tokens6",
        "packed-speculative1x8-drafts7-tokens7",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = c32_policy(&catalog);
    let mut lane = lanes(1, 64, 512).remove(0);
    for _ in 0..32 {
        lane.forecast.observe_confidence(&[0.9; 7], 8, 0);
    }
    (catalog, policy, lane)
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
    let policy = c32_policy(&catalog);
    let lane = lanes(1, 64, 512).remove(0);
    let costs = RoundCosts::new();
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
    assert_eq!(
        plan.width_reason,
        Some(crate::mtp_width::WidthReason::CostCalibration),
        "the plan carries the controller's reason to the step record"
    );
}

#[test]
fn one_lane_acceptance_updates_only_the_offered_depths() {
    let mut costs = RoundCosts::new();
    costs.observe_acceptance("packed-speculative1x8-drafts7-tokens2", 8_620, 1, 1);
    costs.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_143, 7, 7);
    assert_eq!(costs.width_estimate().rounds(), 2);
    // Depth 1 was observed by both rounds; depth 7 only by the wide one.
    assert!(costs.width_estimate().probability(1) > 0.7);
    assert!(costs.width_estimate().probability(7) > 0.5_f32.powi(7));
    // A width-one record prices its own round but observes no draft depth.
    let before = costs.width_estimate().rounds();
    costs.observe_acceptance("speculative1x1", 4_000, 0, 0);
    assert_eq!(costs.width_estimate().rounds(), before);
}

/// The P8 arm's post-sweep round p50 per rung (`david/ember#603` comment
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
/// controller's own cost/acceptance table pick.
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
    let policy = c32_policy(&catalog);
    let mut lane = lanes(1, 64, 512).remove(0);
    let mut costs = RoundCosts::new();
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

    // A low-acceptance stretch at the wide rung must move the choice down.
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

/// The DSV4.1 export names its one-lane rungs below eight tokens
/// `drafts{T-1}` (#998 c92303), so the ladder mixes depths at width eight.
/// Every rung still plans its full extent `T`, the calibration visits all of
/// them, and a low-acceptance stretch still moves the choice narrow.
#[test]
fn a_mixed_depth_one_lane_ladder_plans_every_rung_at_its_extent() {
    let names: Vec<String> = (2..=8)
        .map(|tokens| {
            format!(
                "packed-speculative1x8-drafts{}-tokens{tokens}",
                (tokens - 1).min(7)
            )
        })
        .collect();
    let catalog = packed_device_catalog(&names.iter().map(String::as_str).collect::<Vec<_>>());
    let policy = c32_policy(&catalog);
    assert_eq!(policy.draft_tokens, 7);
    let mut lane = lanes(1, 64, 512).remove(0);
    let mut costs = RoundCosts::new();
    let mut planned = std::collections::BTreeSet::new();
    for _ in 0..1 + crate::mtp_width::WIDTH_COST_CALIBRATION_SAMPLES * 7 {
        let plan = catalog
            .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
            .expect("the mixed-depth ladder plans");
        let graph = plan.named.graph;
        assert_eq!(graph.lane_limit(), graph.packed, "{}", plan.named.name);
        assert_eq!(plan.lengths, vec![Some(graph.packed)], "{}", plan.named.name);
        planned.insert(graph.packed);
        costs.observe_acceptance(
            &plan.named.name,
            agent_cost(graph.packed),
            graph.drafts,
            graph.drafts,
        );
    }
    assert_eq!(planned.into_iter().collect::<Vec<_>>(), (2..=8).collect::<Vec<_>>());
    for _ in 0..40 {
        costs.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_143, 7, 0);
    }
    lane.lane.generated = 30;
    let narrow = catalog
        .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
        .expect("the measured ladder plans");
    assert!(
        narrow.named.graph.packed <= 4
            && narrow.lengths == vec![Some(narrow.named.graph.packed)],
        "a low-acceptance wide rung should fall narrow, got {} at {:?}",
        narrow.named.name,
        narrow.lengths
    );
}

fn ml19_costs() -> RoundCosts {
    let mut costs = RoundCosts::new();
    costs.calibrated_one_lane = Some(7);
    costs
}

#[test]
fn calibrated_one_lane_does_not_pin_a_foreign_boot_or_a_cohort() {
    let (one, policy, lane) = recorded_c1_choice();
    let costs = ml19_costs();
    let choose = |c: &RoundCosts| {
        one.plan_with_costs(std::slice::from_ref(&lane), &policy, c)
            .unwrap()
    };
    assert_eq!(choose(&costs).named.graph.packed, 7);
    let foreign = RoundCosts::new();
    assert_eq!(choose(&foreign).named.graph.packed, 8);
    let capped = VerificationPolicy {
        max_verification_tokens: 5,
        ..policy
    };
    let capped_plan = |c| {
        one.plan_with_costs(std::slice::from_ref(&lane), &capped, c)
            .unwrap()
    };
    assert_eq!(capped_plan(&costs), capped_plan(&foreign));
    let shorter = VerificationPolicy {
        draft_tokens: 3,
        ..policy
    };
    let shorter_plan = |c| {
        one.plan_with_costs(std::slice::from_ref(&lane), &shorter, c)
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
        let plan = |c| cohort.plan_with_costs(&lanes, &policy, c).unwrap();
        assert_eq!(plan(&costs), plan(&foreign));
    }
}

#[test]
#[ignore = "CPU graph-selection replay of the on-disk real-agent pool"]
fn calibrated_one_lane_real_pool() {
    #[derive(serde::Deserialize)]
    struct Trace {
        turns: Vec<Turn>,
    }
    #[derive(serde::Deserialize)]
    struct Turn {
        max_tokens: usize,
        recorded: Recorded,
    }
    #[derive(serde::Deserialize)]
    struct Recorded {
        prompt_tokens: usize,
    }

    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/agent-replay/traces");
    let (catalog, policy, _) = recorded_c1_choice();
    let costs = ml19_costs();
    let (mut traces, mut turns, mut positions) = (0, 0, 0);
    for entry in dir.read_dir().unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if !(name.starts_with("real-") && name.ends_with(".json.gz")) {
            continue;
        }
        let reader = flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap());
        let trace: Trace = serde_json::from_reader(std::io::BufReader::new(reader)).unwrap();
        traces += 1;
        for turn in trace.turns {
            turns += 1;
            let budget = turn.max_tokens;
            let prompt = turn.recorded.prompt_tokens;
            let (mut host, _) = lane(1, prompt, 1, budget, prompt + budget).unwrap();
            // Visit every possible decode start: the traces have budgets but
            // no per-round accept/reject outcomes. Do not invent a token stream.
            for generated in 1..budget {
                host.lane.generated = generated;
                host.lane.consumed = prompt + generated - 1;
                let plan = catalog
                    .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
                    .unwrap();
                assert_eq!(plan.named.graph.packed, 7);
                assert_eq!(plan.lengths, [Some((budget - generated).min(7))]);
                positions += 1;
            }
        }
    }
    assert!(positions > 0 && traces > 0);
    println!("{traces} traces, {turns} turns, {positions} legal decode starts: all P7");
}

#[test]
fn a_device_prefix_plan_stages_the_measured_width_not_the_captured_envelope() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = c32_policy(&catalog);
    let mut lane = lanes(1, 64, 512).remove(0);
    lane.lane.generated = 2;
    let now = std::time::Instant::now();
    let mut costs = RoundCosts::new();
    for _ in 0..WIDTH_COST_CALIBRATION_SAMPLES {
        costs.observe_acceptance("packed-speculative1x8-drafts7-tokens2", 7_000, 1, 0);
        costs.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 60_000, 7, 0);
    }
    let plan = plan_one_at(now, &catalog, &lane, &policy, &costs)
        .expect("the measured device-prefix width fits");
    assert_eq!(plan.named.name, "packed-speculative1x8-drafts7-tokens2");
    assert_eq!(plan.lengths, vec![Some(2)]);
    assert_eq!(plan.total_rows, 2);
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
    // The default prior is 0.5, 0.25, ...; width 1 is the pending token.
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
}

#[test]
fn survival_extent_and_row_validation_follow_the_package_format() {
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
fn the_delivery_price_ranks_rate_then_age_then_the_shorter_round() {
    // Two rounds deliver the same value per millisecond; the shorter one
    // wins the exact tie because it holds the next boundary sooner.
    let short = ValueRate::new(10_000_000, 640.0, 0.0);
    let long = ValueRate::new(20_000_000, 1_280.0, 0.0);
    assert!(short.compare(long).is_gt());

    // A higher delivered rate wins outright.
    let faster = ValueRate::new(10_000_000, 800.0, 0.0);
    assert!(faster.compare(short).is_gt());

    // The same round priced with a decode-age charge scores lower: every
    // waiting lane is paid for half the round's own duration.
    let aged = ValueRate::new(10_000_000, 640.0, 0.2);
    assert!(short.compare(aged).is_gt());
    assert!(aged.score < short.score);

    // An unmeasured shape is the exploration probe: it ranks ahead of every
    // measured candidate, and among exploration candidates raw value decides.
    let unmeasured = ValueRate::new(0, 1.0, 0.0);
    assert!(unmeasured.compare(faster).is_gt());
    assert!(ValueRate::new(0, 6.0, 0.0)
        .compare(ValueRate::new(0, 5.0, 0.0))
        .is_gt());
}

#[test]
fn recorded_survival_rows_pick_the_next_width() {
    let catalog = packed_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = c32_policy(&catalog);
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
    let plan =
        plan_one_at(now, &catalog, &lane, &policy, &costs).expect("the survival profile plans");
    assert_eq!(plan.named.name, "packed-speculative1x8-drafts7-tokens8");
}

#[test]
fn a_forecast_seeded_at_the_current_generation_carries_full_weight() {
    // A seed at the observation's own generated count keeps its weight of two;
    // one observation then moves the mean by a third. A seed aged 128 tokens
    // (one half-life) has half that weight, so the same observation moves the
    // mean by a half.
    let mut fresh = AcceptanceProfile::from_prior_at(&[0.5], 128);
    fresh.observe_confidence(&[0.0], 2, 128);
    assert!((fresh.mean_at(0) - 1.0 / 3.0).abs() < 1e-12);
    let mut aged = AcceptanceProfile::from_prior_at(&[0.5], 0);
    aged.observe_confidence(&[0.0], 2, 128);
    assert!((aged.mean_at(0) - 0.25).abs() < 1e-12);
}

#[test]
fn a_slower_speculative_model_makes_every_step_dense() {
    // The ticket's acceptance test: after both one-lane rates are measured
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

    // A separate proposal/verification graph is a different ABI, but a graph
    // outside every served name family is present/not used: it must not refuse
    // the package that also captures the complete operation.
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
    let PackageEligibility::Eligible(catalog) =
        SpeculativeCatalog::validate_package(&proposal, &plan, &facts)
            .expect("an unserved proposal graph does not refuse the package")
    else {
        panic!("the complete speculative graphs must stay eligible");
    };
    assert!(catalog
        .graphs()
        .iter()
        .all(|graph| graph.name != "proposal1"));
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
    // Zero has no token slot. A T=9 row is legal (an unserved wide graph can
    // force one); it simply is not this package's 21-word geometry.
    let error = completion_layout(&plan, 0).unwrap_err().to_string();
    assert!(error.contains("completion_token_capacity is 0"), "{error}");
    let error = completion_layout(&plan, 9).unwrap_err().to_string();
    assert!(error.contains("25"), "{error}");
    assert!(error.contains("completion_token_capacity 9"), "{error}");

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
fn suppressed_eos_does_not_shift_the_confidence_clock() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    host.limits.eos.ignore_eos = true;
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let mut expected = host.forecast.clone();
    for (draft, before, published) in [(EOS, 1, 1), (41, 3, 2)] {
        let record = device.round(&graph, &host.limits, &[draft, 44], 1, 42);
        let outcome = host.commit(&graph, 3, &record, record.sampled).unwrap();
        assert_eq!(outcome.round_tokens, published);
        assert_eq!(outcome.publish.device_emitted, 2);
        let at = outcome.generated_before(host.lane.generated);
        host.observe_confidence(&[0.75, 0.5], 3, at);
        expected.observe_confidence(&[0.75, 0.5], 3, before);
        assert_eq!(host.forecast.snapshot(), expected.snapshot());
    }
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
    let catalog = match SpeculativeCatalog::classify(&model(vec![speculative("speculative1x3")])) {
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
    assert_eq!(
        outcome.publish.cause,
        ember_core::mtp::CommitCause::Grammar,
        "the cause upgrades the commit's budget end to the grammar that completed"
    );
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
fn a_refused_no_grammar_round_leaves_the_lane_byte_identical() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let mut bad = device.round(&graph, &host.limits, &[20, 21], 0, 22);
    bad.consumed += 1;
    let before = host.lane.clone();
    let acceptance = host.acceptance;
    let snapshot = host.lane.snapshot_point();
    assert!(host.commit(&graph, 3, &bad, bad.sampled).is_err());
    assert_eq!(host.lane, before, "the in-place path must retain rollback");
    assert_eq!(host.acceptance, acceptance);
    assert_eq!(host.lane.snapshot_point(), snapshot);
    assert!(!host.lane.text.contains(&22));
}

#[test]
fn no_grammar_commit_matches_the_core_transaction() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    let graph = SpecGraph::from_name("speculative1x3").unwrap();
    let record = device.round(&graph, &host.limits, &[10, 11], 2, 12);
    let mut core_lane = host.lane.clone();
    let core = ember_core::mtp::commit_round(
        &mut core_lane,
        &host.limits,
        &graph,
        3,
        &record,
        record.sampled,
    )
    .unwrap();
    let outcome = host.commit(&graph, 3, &record, record.sampled).unwrap();
    assert_eq!(outcome.publish, core);
    assert_eq!(host.lane, core_lane);
    assert_eq!(outcome.publish.published, vec![10, 11, 12]);
    assert_eq!(outcome.round_tokens, 3);
}

#[test]
fn a_grammar_callback_failure_rolls_back_the_whole_lane() {
    let (mut host, mut device) = lane(7, 53, 900, 8, 512).unwrap();
    host.lane.grammar = true;
    let graph = SpecGraph::from_name("speculative1x1").unwrap();
    let record = device.round(&graph, &host.limits, &[], 0, 40);
    let before = host.lane.clone();
    let acceptance = host.acceptance;
    let snapshot = host.lane.snapshot_point();

    let mut calls = 0;
    let mut fail = |_token: u32| -> anyhow::Result<GrammarStep> {
        calls += 1;
        anyhow::bail!("injected grammar callback failure")
    };
    assert!(host
        .commit_with_grammar(&graph, 1, &record, record.sampled, Some(&mut fail))
        .is_err());
    assert_eq!(calls, 1);
    assert_eq!(
        host.lane, before,
        "a failed callback must not move the lane"
    );
    assert_eq!(host.acceptance, acceptance);
    assert_eq!(host.lane.snapshot_point(), snapshot);

    let mut zero_calls = 0;
    let mut all_zero = |_token: u32| -> anyhow::Result<GrammarStep> {
        zero_calls += 1;
        Ok(GrammarStep::Tokens(vec![0]))
    };
    assert!(host
        .commit_with_grammar(&graph, 1, &record, record.sampled, Some(&mut all_zero))
        .is_err());
    assert_eq!(zero_calls, 1);
    assert_eq!(host.lane, before, "an all-zero Tokens row must roll back");
    assert_eq!(host.acceptance, acceptance);
    assert_eq!(host.lane.snapshot_point(), snapshot);
    assert!(!host.lane.text.contains(&40));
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
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&plan_input) else {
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
    let PackageEligibility::Eligible(catalog) = fixture_eligibility("abi5-ple-spec.safetensors")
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
    let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model(graphs)) else {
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

/// The upstream recipes #48 packed copy shape: today's eight ABI-6 inputs plus
/// the four copy-proposal rows the recipe appends to every packed graph.
fn continuation_copy(name: &str, device_prefix: bool) -> GraphContract {
    let mut graph = continuation(name, device_prefix);
    for required in REQUIRED_INPUTS
        .iter()
        .filter(|required| matches!(required.source, 31..=34))
    {
        graph.inputs.push(ContractInput {
            name: required.buffer.to_string(),
            source: required.source,
            indexing: required.indexing,
            value_offset: 0,
            padding: required.padding,
            tensor: None,
        });
    }
    graph
}

/// A synthetic ABI-6 catalogue's model: one KV view, like the DSV41 package.
fn dsv41_abi6_model(graphs: Vec<GraphContract>) -> ModelContract {
    let mut model = model(graphs);
    model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    model.cache.regions = 1;
    model
}

/// The synthetic ABI-6 load plan. With `with_copy` the four copy buffers use
/// recipes #48's dtypes and row widths: int64 ids at `[slots, copy_width]`,
/// int32 count, int64 consumed and generation, one row per request slot.
fn dsv41_abi6_plan(graphs: &[GraphContract], with_copy: bool) -> LoadPlan {
    let mut plan = synthetic_plan(graphs, true, true, &[2, 16, 7], "int32");
    if with_copy {
        for (name, shape, dtype) in [
            ("copy_token_ids", &[32u64, 7][..], "int64"),
            ("copy_token_count", &[32][..], "int32"),
            ("copy_expected_consumed", &[32][..], "int64"),
            ("copy_generation", &[32][..], "int64"),
        ] {
            plan.buffers.retain(|buffer| buffer.name != name);
            push_plan_buffer(&mut plan, name, shape, dtype);
        }
    }
    let needed: Vec<&str> = graphs
        .iter()
        .flat_map(|graph| graph.inputs.iter().map(|input| input.name.as_str()))
        .chain(["completion_records", "proposal_confidence"])
        .collect();
    plan.buffers
        .retain(|buffer| needed.contains(&buffer.name.as_str()));
    plan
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

/// recipes #48 appends four copy-proposal inputs to every packed DSV4.1
/// speculative graph: the eight ABI-6 forward inputs plus copy_token_ids (31),
/// copy_token_count (32), copy_expected_consumed (33) and copy_generation (34).
/// The package is still ABI 6 and selects the same graphs as today's
/// eight-input catalogue; only the declared rows and their buffers differ.
#[test]
fn dsv41_twelve_input_copy_catalog_selects_the_same_graphs_as_the_eight() {
    let facts = payload2_facts();
    let mut packed = continuation_copy("packed-speculative32x8-drafts7-tokens128", true);
    packed.state_rows_per_request = 8;
    assert_eq!(packed.inputs.len(), 12);
    for source in 31..=34 {
        assert_eq!(
            packed
                .inputs
                .iter()
                .filter(|input| input.source == source)
                .count(),
            1,
            "copy source {source} is declared exactly once"
        );
    }
    let copy_graphs = vec![
        continuation("speculative32x1", false),
        continuation("speculative1x1", false),
        packed,
    ];
    let copy_model = dsv41_abi6_model(copy_graphs.clone());
    let copy_plan = dsv41_abi6_plan(&copy_graphs, true);
    let eligibility = SpeculativeCatalog::validate_package(&copy_model, &copy_plan, &facts)
        .expect("the DSV41 12-input copy catalog validates");
    let PackageEligibility::Eligible(copy) = eligibility else {
        panic!("the DSV41 12-input copy catalog must be eligible");
    };
    assert_eq!(copy.graphs().len(), 3);
    assert_eq!(copy.max_width(), 8);
    assert_eq!(copy.max_drafts(), 7);
    assert_eq!(copy.max_batch(), 32);
    assert!(!copy.graphs()[0].draft_bindings);
    assert!(!copy.graphs()[1].draft_bindings);
    assert!(!copy.graphs()[2].draft_bindings);
    assert!(copy.graphs()[2].device_prefix);
    assert_eq!(copy.graphs()[2].state_rows_per_request, 8);
    assert_eq!(copy.execution_rows(), 8);
    assert_eq!(copy.execution_rows_for(&copy.graphs()[0]), 8);

    // The eight-input twin: the same named graphs without the copy rows and
    // without their buffers. Every catalogue fact and selection must match.
    let mut plain_packed = continuation("packed-speculative32x8-drafts7-tokens128", true);
    plain_packed.state_rows_per_request = 8;
    let plain_graphs = vec![
        continuation("speculative32x1", false),
        continuation("speculative1x1", false),
        plain_packed,
    ];
    let plain_model = dsv41_abi6_model(plain_graphs.clone());
    let plain_plan = dsv41_abi6_plan(&plain_graphs, false);
    let PackageEligibility::Eligible(plain) =
        SpeculativeCatalog::validate_package(&plain_model, &plain_plan, &facts)
            .expect("the eight-input twin validates")
    else {
        panic!("the eight-input twin must be eligible");
    };
    assert_eq!(copy.max_width(), plain.max_width());
    assert_eq!(copy.max_drafts(), plain.max_drafts());
    assert_eq!(copy.max_batch(), plain.max_batch());
    assert_eq!(copy.execution_rows(), plain.execution_rows());
    assert_eq!(copy.graphs(), plain.graphs());
    assert_eq!(copy.abi6(), plain.abi6());
    for (lanes, width, width_one) in [
        (1usize, 1usize, false),
        (1, 8, false),
        (5, 4, false),
        (32, 8, false),
        (32, 8, true),
    ] {
        assert_eq!(
            copy.graph_for(lanes, width, width_one)
                .expect("the copy catalogue selects")
                .name,
            plain
                .graph_for(lanes, width, width_one)
                .expect("the eight-input catalogue selects")
                .name,
            "graph selection differs for {lanes} lane(s), width {width}, width_one={width_one}"
        );
    }
    for live in [lanes(1, 64, 512), lanes(2, 64, 512), lanes(4, 64, 512)] {
        let copy_round = copy.plan(&live, 8).expect("the 12-input catalogue plans");
        let plain_round = plain
            .plan(&live, 8)
            .expect("the eight-input catalogue plans");
        assert_eq!(copy_round.named.name, plain_round.named.name);
        assert_eq!(copy_round.lengths, plain_round.lengths);
        assert_eq!(copy_round.total_rows, plain_round.total_rows);
        assert_eq!(copy_round.ple_rows(), plain_round.ple_rows());
    }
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

    let mut over = eight.clone();
    over.state_rows_per_request = MAX_SPECULATIVE_WIDTH as u64 + 1;
    assert!(matches!(
        SpeculativeCatalog::classify(&model(vec![over])),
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

/// A copy row is declared, never inferred. A 12-input graph that omits one,
/// binds one twice, or shifts one off the ABI row is a refusal, and the
/// grammar pair (35/36) stays ABI-4's surface.
#[test]
fn the_twelve_input_copy_surface_refuses_incomplete_foreign_or_duplicate_rows() {
    let base = || {
        let mut graph = continuation_copy("packed-speculative1x8-drafts7-tokens8", true);
        graph.state_rows_per_request = 8;
        graph
    };

    // Eleven inputs: one copy row omitted entirely.
    let mut missing = base();
    missing.inputs.retain(|input| input.source != 33);
    match SpeculativeCatalog::classify(&model(vec![missing])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("11"), "{detail}");
            assert!(detail.contains("12"), "{detail}");
        }
        other => panic!("expected a typed CorruptGraph, got {other:?}"),
    }

    // Twelve inputs, but the consumed row is declared under a source outside
    // the four-source surface: the binding for 33 is missing.
    let mut rebound = base();
    rebound
        .inputs
        .iter_mut()
        .find(|input| input.source == 33)
        .expect("the consumed row")
        .source = 30;
    match SpeculativeCatalog::classify(&model(vec![rebound])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("source 33"), "{detail}");
            assert!(detail.contains("0 time(s)"), "{detail}");
        }
        other => panic!("expected a missing copy binding, got {other:?}"),
    }

    // Wrong indexing: generation is a request row, not a submission row.
    let mut shifted = base();
    shifted
        .inputs
        .iter_mut()
        .find(|input| input.source == 34)
        .expect("the generation row")
        .indexing = 2;
    match SpeculativeCatalog::classify(&model(vec![shifted])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("copy_generation"), "{detail}");
            assert!(detail.contains("indexing=2"), "{detail}");
        }
        other => panic!("expected a misbound copy row, got {other:?}"),
    }

    // Wrong padding: the count row's "no proposals" value is the zero it
    // stages, not a padded -1.
    let mut padded = base();
    padded
        .inputs
        .iter_mut()
        .find(|input| input.source == 32)
        .expect("the count row")
        .padding = -1;
    match SpeculativeCatalog::classify(&model(vec![padded])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("copy_token_count"), "{detail}");
        }
        other => panic!("expected a misbound copy count, got {other:?}"),
    }

    // A duplicated source with another copy row removed keeps the count at
    // twelve: the duplicate is the refusal, not a silently staged row.
    let mut duplicate = base();
    duplicate.inputs.retain(|input| input.source != 34);
    duplicate.inputs.push(ContractInput {
        name: "copy_token_ids".to_string(),
        source: 31,
        indexing: 3,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    match SpeculativeCatalog::classify(&model(vec![duplicate])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("source 31"), "{detail}");
            assert!(detail.contains("2 time(s)"), "{detail}");
        }
        other => panic!("expected a duplicate copy source, got {other:?}"),
    }

    // The grammar pair is the ABI-4 surface, not a fifth and sixth ABI-6 row.
    let mut grammar = continuation("speculative1x1", false);
    for (name, source) in [
        ("copy_grammar_mask", 35u64),
        ("copy_grammar_mask_count", 36),
    ] {
        grammar.inputs.push(ContractInput {
            name: name.to_string(),
            source,
            indexing: 3,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    }
    match SpeculativeCatalog::classify(&model(vec![grammar])) {
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("35/36"), "{detail}");
            assert!(detail.contains("grammar"), "{detail}");
        }
        other => panic!("expected a refused grammar copy surface, got {other:?}"),
    }
}

/// The copy buffers must exist (the generic per-input rule), be integer rows
/// the stager can write, and be wide enough for every request slot the plan
/// admits. Otherwise the first wave would overflow or be refused per request
/// after GPU work.
#[test]
fn the_copy_rows_must_be_integer_rows_the_whole_request_capacity_can_hold() {
    let facts = payload2_facts();
    let mut packed = continuation_copy("packed-speculative1x8-drafts7-tokens8", true);
    packed.state_rows_per_request = 8;
    let graphs = vec![continuation("speculative1x1", false), packed];
    let graph_model = dsv41_abi6_model(graphs.clone());
    let plan = dsv41_abi6_plan(&graphs, true);
    assert!(matches!(
        SpeculativeCatalog::validate_package(&graph_model, &plan, &facts),
        Ok(PackageEligibility::Eligible(_))
    ));

    let mut missing = plan.clone();
    missing
        .buffers
        .retain(|buffer| buffer.name != "copy_generation");
    match SpeculativeCatalog::validate_package(&graph_model, &missing, &facts) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("copy_generation"), "{detail}");
            assert!(detail.contains("no declared buffer"), "{detail}");
        }
        other => panic!("expected a missing copy buffer, got {other:?}"),
    }

    let mut float = plan.clone();
    float
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "copy_token_count")
        .expect("the count buffer")
        .dtype = "float32".to_string();
    match SpeculativeCatalog::validate_package(&graph_model, &float, &facts) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("copy_token_count"), "{detail}");
            assert!(detail.contains("int32 or int64"), "{detail}");
        }
        other => panic!("expected a non-integer copy row, got {other:?}"),
    }

    // Two request rows of ids while the plan admits 32 slots: the write for
    // slot 2 would run past the allocation.
    let mut narrow = plan.clone();
    let ids = narrow
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "copy_token_ids")
        .expect("the ids buffer");
    ids.shape = vec![2, 7];
    ids.capacity = 2 * 7 * 8;
    match SpeculativeCatalog::validate_package(&graph_model, &narrow, &facts) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("copy_token_ids"), "{detail}");
            assert!(detail.contains("needs 224"), "{detail}");
        }
        other => panic!("expected a narrow copy buffer, got {other:?}"),
    }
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

/// The median of a recorded cost ring, computed independently of the cache.
fn sorted_ring_median(micros: &[u32], len: u8) -> Option<u64> {
    let len = usize::from(len).min(micros.len());
    if len == 0 {
        return None;
    }
    let mut samples = micros[..len].to_vec();
    samples.sort_unstable();
    let middle = len / 2;
    Some(if len % 2 == 0 {
        (u64::from(samples[middle - 1]) + u64::from(samples[middle])).div_ceil(2)
    } else {
        u64::from(samples[middle])
    })
}

#[test]
fn the_cached_shape_median_matches_a_fresh_sort_across_the_ring_wrap() {
    use std::time::{Duration, Instant};
    let mut costs = RoundCosts::new();
    let start = Instant::now();
    for step in 0..(3 * ROUND_COST_SAMPLES + 2) {
        let now = start + Duration::from_nanos(step as u64);
        let micros = 1_000 + (step as u64 * 137) % 4_000;
        costs.observe_at(now, "g", micros, 1, RoundKind::Steady);
        let snapshot = costs.snapshot_at(now);
        let entry = snapshot.shapes.get("g").expect("the observed entry");
        let expected = sorted_ring_median(&entry.micros, entry.len);
        assert_eq!(costs.median_at(now, "g"), expected, "step {step}");
        let (samples, median) = costs
            .fresh_window_and_median_at(now, "g")
            .expect("a fresh window");
        assert_eq!(samples, entry.count as usize, "step {step}");
        assert_eq!(median, expected, "step {step}");
    }
    assert_eq!(
        costs.median_at(start + Duration::from_secs(60), "g"),
        None,
        "an entry older than the TTL is not priced"
    );
}

#[test]
fn an_out_of_range_cost_ring_is_rejected_at_decode() {
    use serde_json::json;
    let mut snapshot = json!({
        "micros": vec![0u32; ROUND_COST_SAMPLES],
        "tokens": vec![0u32; ROUND_COST_SAMPLES],
        "len": ROUND_COST_SAMPLES as u8,
        "next": 0u8,
        "total_micros": 0u64,
        "total_tokens": 0u64,
        "count": 0u32,
        "post_micros": 0u64,
        "post_tokens": 0u64,
        "post_count": 0u32,
        "fresh": true,
        "age_ns": null
    });
    let valid: ShapeCostSnapshot =
        serde_json::from_value(snapshot.clone()).expect("a valid fixed-capacity ring");
    assert_eq!(valid.len, ROUND_COST_SAMPLES as u8);
    snapshot["len"] = json!(ROUND_COST_SAMPLES as u8 + 1);
    assert!(
        serde_json::from_value::<ShapeCostSnapshot>(snapshot.clone()).is_err(),
        "a ring length past the array must be refused"
    );
    snapshot["len"] = json!(0u8);
    snapshot["next"] = json!(ROUND_COST_SAMPLES as u8);
    assert!(
        serde_json::from_value::<ShapeCostSnapshot>(snapshot).is_err(),
        "a cursor outside the ring must be refused"
    );
}

#[test]
fn arm_windows_partial_eq_is_order_independent_across_hot_overlay_and_entries() {
    assert!(
        std::mem::size_of::<DenseFallbackPolicy>() <= 1024,
        "DenseFallbackPolicy must stay compact for StepReport/StepPlan: {} B",
        std::mem::size_of::<DenseFallbackPolicy>()
    );

    let mut a = DenseFallbackPolicy::default();
    a.observe_spec(1, 4, 2_000, RoundKind::Steady);
    a.observe_spec(32, 128, 8_000, RoundKind::Steady);

    let mut b = DenseFallbackPolicy::default();
    b.observe_spec(32, 128, 8_000, RoundKind::Steady);
    b.observe_spec(1, 4, 2_000, RoundKind::Steady);

    assert_eq!(a, b);
    assert_eq!(a.spec[1], b.spec[1]);
    assert_eq!(a.spec[32], b.spec[32]);
    assert!(a.spec.get(4).is_none());
    assert!(a.spec[4].is_empty());
    assert!(a.spec[0].is_empty());

    // Re-observing cohort 1 overlays the cold entry in `a.spec` while `b.spec`
    // already holds cohort 1 in its hot slot.
    a.observe_spec(1, 5, 2_500, RoundKind::Steady);
    assert_ne!(a, b);
    b.observe_spec(1, 5, 2_500, RoundKind::Steady);
    assert_eq!(a, b);

    // Seeded dense prior replacement clears both hot and cold entries cleanly.
    assert!(a.seed_dense_prior(9, 54_000));
    a.observe_dense(32, 12_000, RoundKind::Steady);
    assert_eq!(a.dense_totals(1), Some((9, 54_000, 1)));
    a.observe_dense(1, 5_000, RoundKind::Steady);
    assert!(!a.dense_seeded);
    assert_eq!(a.dense_totals(1), Some((1, 5_000, 1)));
    assert_eq!(a.dense_totals(32), Some((32, 12_000, 1)));

    // Ring wraparound past RATE_WINDOW preserves exact totals, rate, best_rate, latest.
    let mut win = RateWindow::default();
    for i in 1..=(RATE_WINDOW + 3) {
        win.push(CohortSample::new(1, i, (i as u64) * 1_000));
    }
    assert_eq!(win.len(), RATE_WINDOW);
    assert_eq!(win.latest(), Some(CohortSample::new(1, 12, 12_000)));
    let expected_tokens: u64 = (4..=12).sum();
    let expected_micros: u64 = expected_tokens * 1_000;
    assert_eq!(
        win.totals(),
        (expected_tokens, expected_micros, RATE_WINDOW)
    );
    assert!((win.rate().unwrap() - 1_000.0).abs() < 1e-3);
    assert!((win.best_rate().unwrap() - 1_000.0).abs() < 1e-3);
}

#[test]
fn split_catalog_classifies_ab_split_only_and_refuses_unpaired_or_missing_confidence() {
    let facts = payload2_facts();

    let abi6_device = |name: &str| {
        let mut g = continuation(name, true);
        g.state_rows_per_request = 8;
        g.draft_cursor_lag = Some(0);
        g
    };
    let mut base_model = model(Vec::new());
    base_model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    base_model.cache.regions = 1;

    // 1. Fused-only catalog (Class A default-unchanged guarantee):
    //    `has_split() == false`, `planning_graphs() == graphs()`, `all_graphs() == graphs()`.
    let fused_graphs = vec![
        continuation("speculative1x1", false),
        abi6_device("packed-speculative1x8-drafts7-tokens8"),
        abi6_device("packed-speculative1x8-drafts3-tokens4"),
    ];
    let fused_plan = synthetic_plan(&fused_graphs, true, true, &[2, 16, 7], "int32");
    let PackageEligibility::Eligible(fused_cat) = SpeculativeCatalog::validate_package(
        &ModelContract {
            graphs: fused_graphs,
            ..base_model.clone()
        },
        &fused_plan,
        &facts,
    )
    .expect("fused-only catalog must validate") else {
        panic!("expected eligible fused-only catalog");
    };
    assert!(!fused_cat.has_split());
    assert!(fused_cat.has_fused_draft());
    assert_eq!(fused_cat.planning_graphs(), fused_cat.graphs());
    assert_eq!(fused_cat.all_graphs().count(), fused_cat.graphs().len());
    assert!(fused_cat.split_proposals().is_empty());
    assert!(fused_cat.split_verifiers().is_empty());

    // 2. A/B catalog (fused + split): both families validate cleanly,
    //    `planning_graphs()` stays equal to fused `graphs()`, and split lookup
    //    returns verifiers sorted ascending by packed capacity.
    let ab_graphs = vec![
        continuation("speculative1x1", false),
        abi6_device("packed-speculative1x8-drafts7-tokens8"),
        abi6_device("packed-speculative1x8-drafts3-tokens4"),
        abi6_device("packed-proposal1x8-drafts7"),
        abi6_device("packed-verify1x8-drafts7-tokens8"),
        abi6_device("packed-verify1x8-drafts7-tokens4"),
        abi6_device("packed-verify1x8-drafts7-tokens2"),
    ];
    let ab_plan = synthetic_plan(&ab_graphs, true, true, &[2, 16, 7], "int32");
    let PackageEligibility::Eligible(ab_cat) = SpeculativeCatalog::validate_package(
        &ModelContract {
            graphs: ab_graphs,
            ..base_model.clone()
        },
        &ab_plan,
        &facts,
    )
    .expect("A/B split+fused catalog must validate") else {
        panic!("expected eligible A/B catalog");
    };
    assert!(ab_cat.has_split());
    assert!(ab_cat.has_fused_draft());
    assert_eq!(ab_cat.graphs().len(), 3);
    assert_eq!(ab_cat.planning_graphs(), ab_cat.graphs());
    assert_eq!(ab_cat.split_proposals().len(), 1);
    assert_eq!(ab_cat.split_verifiers().len(), 3);
    // One unfiltered split target disqualifies the whole ladder, even when
    // every fused frame accepts filters. Proposal frames do not verify P.
    let sampler = ab_cat
        .classify_sampler(|name| {
            assert!(!name.starts_with("packed-proposal"));
            Ok(if name == "packed-verify1x8-drafts7-tokens4" {
                super::SpecSampler::VocabularyUnfiltered
            } else {
                super::SpecSampler::VocabularyFiltered
            })
        })
        .unwrap();
    assert_eq!(sampler, super::SpecSampler::VocabularyUnfiltered);
    let prop = ab_cat
        .split_proposal_for(1, 8, 7)
        .expect("proposal1x8-drafts7 must resolve");
    let rungs: Vec<usize> = ab_cat
        .split_verifiers_for(prop, 1, 0)
        .into_iter()
        .map(|v| v.graph.packed)
        .collect();
    assert_eq!(rungs, vec![2, 4, 8]);
    let capped: Vec<usize> = ab_cat
        .split_verifiers_for(prop, 1, 5)
        .into_iter()
        .map(|v| v.graph.packed)
        .collect();
    assert_eq!(capped, vec![2, 4]);

    // 3. Split-only catalog (`speculative*x1` + `packed-proposal*` + `packed-verify*`):
    //    `has_split() && !has_fused_draft()`, `planning_graphs()` exposes verify
    //    anchors so cohort/single planning works, and missing `proposal_confidence`
    //    is refused cleanly.
    let split_only_graphs = vec![
        continuation("speculative1x1", false),
        continuation("speculative4x1", false),
        abi6_device("packed-proposal1x8-drafts7"),
        abi6_device("packed-verify1x8-drafts7-tokens2"),
        abi6_device("packed-verify1x8-drafts7-tokens4"),
        abi6_device("packed-verify1x8-drafts7-tokens8"),
        abi6_device("packed-proposal4x8-drafts7"),
        abi6_device("packed-verify4x8-drafts7-tokens8"),
        abi6_device("packed-verify4x8-drafts7-tokens16"),
    ];
    let split_plan_ok = synthetic_plan(&split_only_graphs, true, true, &[2, 16, 7], "int32");
    let PackageEligibility::Eligible(split_cat) = SpeculativeCatalog::validate_package(
        &ModelContract {
            graphs: split_only_graphs.clone(),
            ..base_model.clone()
        },
        &split_plan_ok,
        &facts,
    )
    .expect("split-only catalog with proposal_confidence must validate") else {
        panic!("expected eligible split-only catalog");
    };
    assert!(split_cat.has_split());
    assert!(!split_cat.has_fused_draft());
    assert_eq!(split_cat.max_batch(), 4);
    assert_eq!(split_cat.max_width(), 8);
    assert_eq!(split_cat.max_drafts(), 7);
    let policy = VerificationPolicy::for_catalog(&split_cat);
    assert_eq!(policy.max_verification_tokens, 16);
    assert_eq!(split_cat.wide_cohort_cap(&policy), 4);
    let (_, c4, _) = cohort_defaults::resolve(
        &policy,
        Some(&split_cat.clone().with_sampler(SpecSampler::VocabularyUnfiltered)),
    );
    assert!(c4, "B4/P8 is present even without a fused target");
    assert!(
        split_cat
            .planning_graphs()
            .iter()
            .any(|g| g.name == "packed-verify1x8-drafts7-tokens8"),
        "split-only planning_graphs must expose verify anchors"
    );

    let split_plan_no_conf = synthetic_plan(&split_only_graphs, true, false, &[], "int32");
    assert!(
        matches!(
            SpeculativeCatalog::validate_package(
                &ModelContract {
                    graphs: split_only_graphs,
                    ..base_model.clone()
                },
                &split_plan_no_conf,
                &facts,
            ),
            Err(SpecRefusal::UnsupportedAbi { detail }) if detail.contains("proposal_confidence")
        ),
        "split-only catalog without proposal_confidence must refuse"
    );

    // 4. Unpaired `packed-proposal` (no verifier) and unpaired `packed-verify`
    //    (no proposal) must both be refused with CorruptGraph.
    let orphan_prop = vec![
        continuation("speculative1x1", false),
        abi6_device("packed-proposal1x8-drafts7"),
    ];
    assert!(matches!(
        SpeculativeCatalog::classify(&ModelContract {
            graphs: orphan_prop,
            ..base_model.clone()
        }),
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. })
            if detail.contains("no matching packed-verify")
    ));

    let orphan_verify = vec![
        continuation("speculative1x1", false),
        abi6_device("packed-verify1x8-drafts7-tokens4"),
    ];
    assert!(matches!(
        SpeculativeCatalog::classify(&ModelContract {
            graphs: orphan_verify,
            ..base_model
        }),
        PackageEligibility::Unusable(SpecRefusal::CorruptGraph { detail, .. })
            if detail.contains("no matching packed-proposal")
    ));
}
