//! Graphs outside every served name family load, list and never fail the
//! package; a malformed graph inside a served family still refuses it.
use super::*;

fn scheduler_graph(
    name: &str,
    kind: &str,
    batch: u64,
    tokens: u64,
    draft_source: u64,
) -> ExecutionGraphRow {
    ExecutionGraphRow {
        name: name.to_string(),
        kind: kind.to_string(),
        sampling_mode: "general".to_string(),
        batch_capacity: batch,
        token_capacity: tokens,
        packed_token_capacity: batch * tokens,
        prefill_capacity: 0,
        draft_tokens: Some(tokens.saturating_sub(1)),
        verify_tokens: Some(tokens),
        speculation_enabled: Some(draft_source != 0),
        draft_source,
        confidence_width: 0,
        estimated_duration_ns: 0,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    }
}

fn directory(graphs: Vec<ExecutionGraphRow>, buffers: Vec<SchedulerBuffer>) -> Directory {
    Directory {
        magic: Vec::new(),
        reservations: Vec::new(),
        scheduler: Some(SchedulerLayout {
            abi_version: 6,
            concurrency: 16,
            state_pool_bytes: 0,
            buffers,
            graphs,
            tuning_graphs: Vec::new(),
        }),
        context: CudaContext::default(),
        devices: Vec::new(),
        modules: Vec::new(),
        catalog: Vec::new(),
        graphs: Vec::new(),
        files: Vec::new(),
        table3: Vec::new(),
        table4: Vec::new(),
        footer: Footer {
            total: 0,
            hash: [0u8; 32],
            external: 0,
        },
        reservations_sha: String::new(),
    }
}

fn contract(graphs: &[(&str, u64)]) -> SemanticContract {
    SemanticContract {
        version: 3,
        graphs: graphs
            .iter()
            .map(|(name, kind)| SemanticGraph {
                name: (*name).to_string(),
                kind: *kind,
                ..SemanticGraph::default()
            })
            .collect(),
        ..SemanticContract::default()
    }
}

fn completion_buffer(shape: &[u64]) -> SchedulerBuffer {
    SchedulerBuffer {
        name: "completion_records".to_string(),
        capacity: shape.iter().product::<u64>() * 8,
        dtype: "int64".to_string(),
        shape: shape.to_vec(),
        layout: vec![shape[1], shape[2], 1],
        backing: Backing::Other {
            name: String::new(),
            extra: Vec::new(),
        },
    }
}

#[test]
fn unserved_graphs_lists_copy_rounds_and_future_kinds() {
    let dir = directory(
        vec![
            scheduler_graph("decode1", "decode", 1, 1, 0),
            scheduler_graph("copy-speculative16x16", "speculative", 16, 16, 2),
            scheduler_graph("future-block", "frobnicate", 4, 4, 0),
        ],
        Vec::new(),
    );
    let contract = contract(&[
        ("decode1", 5),
        ("copy-speculative16x16", 8),
        ("future-block", 15),
    ]);
    let unserved = unserved_graphs(&dir, &contract);
    assert_eq!(
        unserved
            .iter()
            .map(|graph| graph.name.as_str())
            .collect::<Vec<_>>(),
        ["copy-speculative16x16", "future-block"]
    );
    assert!(
        unserved[0].reason.contains("draft_source 2"),
        "{}",
        unserved[0].reason
    );
    assert!(
        unserved[0].reason.contains("copy-only"),
        "{}",
        unserved[0].reason
    );
    assert!(
        unserved[1].reason.contains("frobnicate"),
        "{}",
        unserved[1].reason
    );
}

#[test]
fn an_unserved_graph_does_not_fail_execution_validation() {
    let dir = directory(
        vec![
            scheduler_graph("copy-speculative16x16", "speculative", 16, 16, 2),
            scheduler_graph("future-block", "frobnicate", 4, 4, 0),
        ],
        Vec::new(),
    );
    let contract = contract(&[("copy-speculative16x16", 8), ("future-block", 15)]);
    validate_execution_shape(&dir, &contract, 8)
        .expect("a graph outside every served family must load, not fail");
}

#[test]
fn a_non_ember_speculative_name_is_set_aside_even_with_an_mtp_source() {
    let dir = directory(
        vec![scheduler_graph(
            "copy-speculative16x16",
            "speculative",
            16,
            16,
            1,
        )],
        Vec::new(),
    );
    let contract = contract(&[("copy-speculative16x16", 8)]);
    validate_execution_shape(&dir, &contract, 8)
        .expect("the name, not the source, decides servedness");
}

#[test]
fn a_served_family_graph_keeps_every_check() {
    // A speculative name outside the 1..=128 horizon ceiling.
    let dir = directory(
        vec![scheduler_graph(
            "speculative16x129",
            "speculative",
            16,
            129,
            2,
        )],
        Vec::new(),
    );
    let err = validate_execution_shape(&dir, &contract(&[("speculative16x129", 8)]), 8)
        .expect_err("a speculative name with W=129 is malformed");
    assert!(err.to_string().contains("not named speculative"), "{err}");

    // A packed name whose descriptor disagrees with the signed extents.
    let dir = directory(
        vec![scheduler_graph(
            "packed-speculative4x8-drafts7-tokens16",
            "speculative",
            16,
            8,
            1,
        )],
        Vec::new(),
    );
    let err = validate_execution_shape(
        &dir,
        &contract(&[("packed-speculative4x8-drafts7-tokens16", 8)]),
        8,
    )
    .expect_err("a descriptor that disagrees with the name is malformed");
    assert!(err.to_string().contains("signed name requires"), "{err}");

    // An unknown scheduler kind under a served name.
    let dir = directory(
        vec![scheduler_graph("decode3", "frobnicate", 4, 1, 0)],
        Vec::new(),
    );
    let err = validate_execution_shape(&dir, &contract(&[("decode3", 5)]), 8)
        .expect_err("a served-family name still needs an executed kind");
    assert!(err.to_string().contains("unsupported kind"), "{err}");

    // Operation 13 under an audio name is Ember's extension ABI, not a
    // future upstream graph.
    let dir = directory(
        vec![scheduler_graph("audio64", "decode", 1, 64, 0)],
        Vec::new(),
    );
    let err = validate_execution_shape(&dir, &contract(&[("audio64", 13)]), 8)
        .expect_err("payload-2 audio remains refused");
    assert!(err.to_string().contains("GraphOperation 13"), "{err}");

    // A reserved operation under a served speculative name.
    let dir = directory(
        vec![scheduler_graph("speculative2x8", "speculative", 2, 8, 1)],
        Vec::new(),
    );
    let err = validate_execution_shape(&dir, &contract(&[("speculative2x8", 10)]), 8)
        .expect_err("a served name cannot hide a separate proposal graph");
    assert!(err.to_string().contains("GraphOperation 10"), "{err}");
}

#[test]
fn a_reserved_operation_outside_every_family_is_set_aside() {
    let dir = directory(
        vec![scheduler_graph("proposal32x8", "speculative", 32, 8, 1)],
        Vec::new(),
    );
    validate_execution_shape(&dir, &contract(&[("proposal32x8", 10)]), 8)
        .expect("a separate proposal graph is present/not used");
}

#[test]
fn a_completion_table_wider_than_eight_tokens_is_accepted() {
    let dir = directory(
        vec![scheduler_graph("decode1", "decode", 1, 1, 0)],
        vec![completion_buffer(&[2, 16, 40])],
    );
    validate_completion_geometry(&dir, 24).expect("the package declares 16 + 24 words per row");
    // The declared row still has to match the declared capacity.
    let err =
        validate_completion_geometry(&dir, 8).expect_err("a 40-word row cannot be read as T = 8");
    assert!(err.to_string().contains("int64 shape [2, 16, 24]"), "{err}");
}

fn completion_survival(shape: &[u64]) -> SchedulerBuffer {
    SchedulerBuffer {
        name: "completion_speculative_survival".to_string(),
        capacity: shape.iter().product::<u64>() * 4,
        dtype: "float32".to_string(),
        shape: shape.to_vec(),
        layout: vec![shape[1], shape[2], 1],
        backing: Backing::Other {
            name: String::new(),
            extra: Vec::new(),
        },
    }
}

#[test]
fn the_official_package_completion_geometry_is_derived_from_its_declaration() {
    // gb202 a60e3d8728bf: completion_token_capacity 8, concurrency 32. The
    // declared geometry follows from the signed capacity and lane count.
    let mut dir = directory(
        vec![scheduler_graph("decode1", "decode", 1, 1, 0)],
        vec![
            completion_buffer(&[2, 32, 24]),
            completion_survival(&[2, 32, 7]),
        ],
    );
    dir.scheduler.as_mut().expect("scheduler").concurrency = 32;
    validate_completion_geometry(&dir, 8)
        .expect("capacity 8 over 32 lanes derives a 24-word row and 7 survival fields");

    // A row one word wider than the derivation refuses.
    dir.scheduler.as_mut().expect("scheduler").buffers[0] = completion_buffer(&[2, 32, 25]);
    let err = validate_completion_geometry(&dir, 8)
        .expect_err("a 25-word row is not the derived 24-word row");
    assert!(err.to_string().contains("int64 shape [2, 32, 24]"), "{err}");
}

#[test]
fn abi6_accepts_wide_packed_speculative_graph_and_completion_geometry_up_to_128() {
    let mut contract_64 = contract(&[("packed-speculative1x64-drafts63-tokens64", 8)]);
    contract_64.graphs[0].draft_cursor = Some("draft_cursor".to_string());
    let dir_64 = directory(
        vec![scheduler_graph(
            "packed-speculative1x64-drafts63-tokens64",
            "speculative",
            1,
            64,
            1,
        )],
        vec![
            completion_buffer(&[2, 16, 80]),
            completion_survival(&[2, 16, 63]),
        ],
    );
    validate_execution_shape(&dir_64, &contract_64, 8)
        .expect("ABI-6 accepts packed-speculative1x64-drafts63-tokens64");
    validate_completion_geometry(&dir_64, 64)
        .expect("ABI-6 accepts completion_token_capacity = 64 with [2, 16, 80]");

    // W = 128 is accepted when completion_token_capacity = 128.
    let mut contract_128 = contract(&[("packed-speculative1x128-drafts127-tokens128", 8)]);
    contract_128.graphs[0].draft_cursor = Some("draft_cursor".to_string());
    let dir_128 = directory(
        vec![scheduler_graph(
            "packed-speculative1x128-drafts127-tokens128",
            "speculative",
            1,
            128,
            1,
        )],
        vec![
            completion_buffer(&[2, 16, 144]),
            completion_survival(&[2, 16, 127]),
        ],
    );
    validate_execution_shape(&dir_128, &contract_128, 8)
        .expect("ABI-6 accepts packed-speculative1x128-drafts127-tokens128");
    validate_completion_geometry(&dir_128, 128)
        .expect("ABI-6 accepts completion_token_capacity = 128 with [2, 16, 144]");

    // Capacity > 128 is refused in ABI-6.
    let err = validate_completion_geometry(&dir_128, 129)
        .expect_err("completion_token_capacity = 129 exceeds MAX_RECORD_TOKENS");
    assert!(err.to_string().contains("129"), "{err}");

    // A graph wider than the declared completion_token_capacity is refused.
    let dir_too_narrow = directory(
        dir_64.scheduler.as_ref().unwrap().graphs.clone(),
        vec![completion_buffer(&[2, 16, 48])],
    );
    let err = validate_completion_geometry(&dir_too_narrow, 32)
        .expect_err("W=64 graph cannot fit in T=32 completion rows");
    assert!(
        err.to_string().contains("completion_token_capacity is 32"),
        "{err}"
    );

    // ABI-5 remains strict on completion row width.
    let mut dir_abi5 = directory(
        vec![scheduler_graph("decode1", "decode", 1, 1, 0)],
        vec![completion_buffer(&[2, 16, 20])],
    );
    dir_abi5.scheduler.as_mut().unwrap().abi_version = 5;
    let err =
        validate_completion_geometry(&dir_abi5, 4).expect_err("ABI 5 rejects shallow 20-word rows");
    assert!(err.to_string().contains("ABI 5"), "{err}");
}
