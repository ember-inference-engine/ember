//! A package may declare graphs this build does not serve.
//!
//! Recipes #49 can add `copy-speculative{B}x{W}` rounds (kind SPECULATIVE,
//! `draft_source = 2`) beside the MTP catalogue. Those graphs must not fail
//! the load, must be listed at boot, and must never enter the catalog the
//! scheduler selects from. The package-level facts they also move (the union
//! of declared widths and a completion row wider than eight tokens) must be
//! tolerated without changing what today's served graphs stage.
use super::*;
use ember_core::completion::{read_record, RecordLayout};
use ember_core::contract::{
    CacheContract, ContractInput, FrontendContract, PageTableView, VisionCapacity,
};

const EOS: u32 = 248044;
const VOCAB: u32 = 248320;

/// The upstream ABI-6 eight-input round: the six row/frame bindings, one
/// `page_tables` view and exactly one length source. Copied from
/// `mtp_serve/tests.rs`; that helper is private to its module.
fn base_round(name: &str, device_prefix: bool) -> GraphContract {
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

/// Recipes #49 commit 3: the forward round plus the four copy rows, exact
/// `query_lengths` (no GPU prefix limits) and `draft_source = 2` on the
/// execution row. The prepared contract only carries name/op/inputs.
fn copy_round(name: &str) -> GraphContract {
    let mut graph = base_round(name, false);
    for (buffer, source) in [
        ("copy_token_ids", 31),
        ("copy_token_count", 32),
        ("copy_expected_consumed", 33),
        ("copy_generation", 34),
    ] {
        graph.inputs.push(ContractInput {
            name: buffer.to_string(),
            source,
            indexing: 3,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    }
    graph
}

fn model(graphs: Vec<GraphContract>) -> ModelContract {
    ModelContract {
        version: 4,
        vocabulary: VOCAB as u64,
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

/// A plan backing every buffer the stored inputs name, with the #49
/// completion table: `completion_words = 16 + completion_token_capacity`.
fn synthetic_plan(completion_words: u64) -> LoadPlan {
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
            push_plan_buffer(&mut plan, required.buffer, &[32, 8], "int64");
            continue;
        }
        push_plan_buffer(&mut plan, required.buffer, &[32], "int32");
    }
    push_plan_buffer(&mut plan, "query_lengths", &[32], "int32");
    push_plan_buffer(
        &mut plan,
        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
        &[32],
        "int32",
    );
    push_plan_buffer(&mut plan, "page_tables", &[32, 8], "int32");
    push_plan_buffer(&mut plan, "draft_page_tables", &[32, 8], "int32");
    push_plan_buffer(
        &mut plan,
        "completion_records",
        &[2, 16, completion_words],
        "int64",
    );
    push_plan_buffer(&mut plan, "proposal_confidence", &[2, 16, 7], "float32");
    plan
}

/// The #49 package-level declaration: the union of the MTP widths and the
/// copy widths, the maximum width as the completion capacity, and a token
/// capacity grown to cover the copy shapes.
fn payload2_facts() -> SpecPackageFacts {
    SpecPackageFacts {
        manifest_version: 2,
        execution_abi: Some(6),
        contract_version: Some(3),
        package_identity: "synthetic-dsv41-copy".to_string(),
        serving_model_id: "DeepSeek-V4.1-Flash".to_string(),
        serving_identity: "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
            .to_string(),
        tokenizer_id_space: VOCAB,
        eos_ids: vec![u64::from(EOS)],
        declared_widths: vec![1, 2, 3, 4, 5, 6, 7, 8, 16, 24],
        token_capacity: 768,
        completion_capacity: 24,
        proposal_source: "mtp".to_string(),
        state_rows: 16,
        pages: 64,
        page_tokens: 128,
        ..SpecPackageFacts::default()
    }
}

fn served_graphs() -> Vec<GraphContract> {
    let mut packed = base_round("packed-speculative32x8-drafts7-tokens128", true);
    packed.state_rows_per_request = 8;
    vec![
        base_round("speculative1x1", false),
        base_round("speculative32x1", false),
        packed,
    ]
}

#[test]
fn a_package_with_copy_only_graphs_loads_and_serves_the_same_catalogue() {
    let served = served_graphs();
    let mut with_copy_graphs = served.clone();
    with_copy_graphs.push(copy_round("copy-speculative16x16"));
    with_copy_graphs.push(copy_round("copy-speculative8x24"));
    let with_copy = model(with_copy_graphs);
    let without_copy = model(served);
    let plan = synthetic_plan(40);
    let facts = payload2_facts();

    let eligibility = SpeculativeCatalog::validate_package(&with_copy, &plan, &facts)
        .expect("#49's copy-only graphs must not refuse the package");
    let PackageEligibility::Eligible(catalog) = eligibility else {
        panic!("a package with served MTP graphs must stay speculative: {eligibility:?}");
    };
    let names: Vec<&str> = catalog
        .graphs()
        .iter()
        .map(|graph| graph.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "speculative1x1",
            "speculative32x1",
            "packed-speculative32x8-drafts7-tokens128"
        ]
    );
    assert_eq!(catalog.max_width(), 8);
    assert_eq!(catalog.max_drafts(), 7);
    assert_eq!(catalog.execution_rows(), 8);

    // The same package without the copy graphs is the control: selection,
    // execution block and widths must be identical.
    let PackageEligibility::Eligible(plain) =
        SpeculativeCatalog::validate_package(&without_copy, &plan, &facts)
            .expect("the control package validates")
    else {
        panic!("the control catalogue must be eligible");
    };
    assert_eq!(catalog.execution_rows(), plain.execution_rows());
    assert_eq!(catalog.max_width(), plain.max_width());
    assert_eq!(catalog.max_drafts(), plain.max_drafts());
    for lanes in [1usize, 2, 4, 8, 16, 32] {
        for width in [1usize, 2, 4, 8] {
            let got = catalog
                .graph_for(lanes, width, false)
                .map(|graph| graph.name.clone())
                .unwrap_or_else(|error| {
                    panic!("with copy graphs, lanes {lanes} width {width}: {error}")
                });
            let want = plain
                .graph_for(lanes, width, false)
                .map(|graph| graph.name.clone())
                .unwrap_or_else(|error| panic!("control, lanes {lanes} width {width}: {error}"));
            assert_eq!(got, want, "lanes {lanes} width {width}");
        }
    }
    // The catalogue itself never names a copy graph, so no planner can select
    // one by falling back to "the first speculative graph".
    assert!(catalog
        .graphs()
        .iter()
        .all(|graph| !graph.name.starts_with("copy-speculative")));
}

#[test]
fn a_completion_table_wider_than_eight_tokens_keeps_its_declared_stride() {
    let plan = synthetic_plan(40);
    let layout = require_abi4_records(&plan).expect("#49 declares 16 + 24 words per row");
    assert_eq!(layout.words(), 40);
    // A 40-word completion table declares 24 token slots (`16 + 24`);
    // `RecordLayout` preserves that full declared capacity.
    assert_eq!(layout.token_capacity(), Some(24));
}

#[test]
fn a_wider_completion_row_is_decoded_at_the_declared_row_bytes() {
    let layout = RecordLayout::from_shape(&[2, 16, 40]).expect("a 40-word row");
    let mut table = vec![0u8; layout.table_bytes()];
    let put = |table: &mut [u8], frame: usize, slot: usize, generation: i64, sampled: i64| {
        let at = layout
            .row_offset(frame, slot)
            .expect("row is inside the table");
        let mut words = vec![0i64; 40];
        words[0] = generation;
        words[1] = 11;
        words[2] = 40;
        words[3] = 1;
        words[4] = sampled;
        words[5] = 1;
        words[8] = 1;
        words[12] = -1;
        words[13] = -1;
        words[15] = 1;
        words[16] = sampled;
        words[17..].fill(-1);
        for (index, word) in words.iter().enumerate() {
            let start = at + index * 8;
            table[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
    };
    put(&mut table, 1, 3, 7, 10);
    put(&mut table, 1, 9, 8, 20);
    let read = read_record(&table, &layout, 1, 3).expect("the first row decodes");
    assert_eq!(read.generation, 7);
    assert_eq!(read.tokens[0], 10);
    assert_eq!(read.width, 1);
    let second = read_record(&table, &layout, 1, 9).expect("the second row decodes");
    assert_eq!(second.generation, 8);
    assert_eq!(second.tokens[0], 20);
}

#[test]
fn a_copy_speculative_round_alone_does_not_make_a_speculative_catalogue() {
    let model = model(vec![copy_round("copy-speculative16x16")]);
    // A package that signs a speculative surface but captures only unserved
    // graphs keeps the existing refusal: it must not silently run dense.
    match SpeculativeCatalog::validate_package(&model, &synthetic_plan(40), &payload2_facts()) {
        Err(SpecRefusal::CorruptGraph { detail, .. }) => {
            assert!(detail.contains("declares"), "{detail}");
            assert!(detail.contains("speculative_widths"), "{detail}");
        }
        other => panic!("a declared speculative surface must be refused: {other:?}"),
    }
    // With no signed speculative surface the same graph is simply unused.
    let mut facts = payload2_facts();
    facts.declared_widths.clear();
    facts.token_capacity = 0;
    facts.completion_capacity = 0;
    facts.proposal_source.clear();
    let eligibility = SpeculativeCatalog::validate_package(&model, &synthetic_plan(24), &facts)
        .expect("without a speculative claim the package is dense");
    assert_eq!(eligibility, PackageEligibility::NoSpeculativeGraphs);
}

#[test]
fn the_copy_proposal_source_is_refused() {
    let mut facts = payload2_facts();
    facts.proposal_source = "copy".to_string();
    let plan = synthetic_plan(40);
    let model = model(served_graphs());
    let refusal = SpeculativeCatalog::validate_package(&model, &plan, &facts)
        .expect_err("this build refuses a copy-source package");
    assert!(
        refusal.to_string().contains("speculative_proposal_source"),
        "{refusal}"
    );
}
