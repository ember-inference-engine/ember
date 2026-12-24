//! Graphs outside every served name family load, list and never fail the
//! package; a malformed graph inside a served family still refuses it.
use super::*;

mod dpep_catalog;
mod dual_mode_boundary;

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
        packed_token_capacity: if kind == "speculative" {
            batch * tokens
        } else {
            0
        },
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
fn upstream_narrow_dual_catalog_matches_internal_graphs() {
    let families = [
        (
            "narrow-packed-speculative4x8-drafts7-tokens16",
            "packed-speculative4x8-drafts7-tokens16",
            4,
            8,
            16,
            7,
        ),
        (
            "narrow-packed-speculative2x8-drafts3-tokens7",
            "packed-speculative2x8-drafts3-tokens7",
            2,
            8,
            7,
            3,
        ),
        ("narrow-speculative4x8", "speculative4x8", 4, 8, 32, 7),
    ];
    for (narrow, internal, batch, tokens, packed, drafts) in families {
        assert_eq!(strip_narrow_graph_prefix(narrow), Some(internal));
        assert!(is_narrow_graph_name(narrow));
        assert_eq!(is_served_graph_name(narrow), is_served_graph_name(internal));
        assert!(is_served_graph_name(narrow));
        assert_eq!(
            crate::mtp::SpecGraph::from_any_name(strip_narrow_graph_prefix(narrow).unwrap()),
            crate::mtp::SpecGraph::from_any_name(internal)
        );

        for name in [narrow, internal] {
            let mut row = scheduler_graph(name, "speculative", batch, tokens, 1);
            row.packed_token_capacity = packed;
            row.draft_tokens = Some(drafts);
            let dir = directory(vec![row], Vec::new());
            let mut contract = contract(&[(name, 8)]);
            contract.graphs[0].draft_cursor = Some("draft_cursor".to_string());
            validate_execution_shape(&dir, &contract, 8)
                .unwrap_or_else(|error| panic!("{name} must follow the speculative path: {error}"));
            assert!(
                unserved_graphs(&dir, &contract).is_empty(),
                "{name} must not be logged as present, not used"
            );
        }
    }

    for (narrow, internal, kind, operation, batch, tokens) in [
        ("narrow-resume4", "resume4", "resume", 6, 4, 1),
        ("narrow-prefill128", "prefill128", "prefill", 4, 1, 128),
        (
            "narrow-terminal_prefill2048",
            "terminal_prefill2048",
            "terminal_prefill",
            crate::contract::TERMINAL_PREFILL,
            1,
            2048,
        ),
    ] {
        assert_eq!(strip_narrow_graph_prefix(narrow), Some(internal));
        assert_eq!(is_served_graph_name(narrow), is_served_graph_name(internal));
        for name in [narrow, internal] {
            let dir = directory(
                vec![scheduler_graph(name, kind, batch, tokens, 0)],
                Vec::new(),
            );
            let contract = contract(&[(name, operation)]);
            validate_execution_shape(&dir, &contract, 8)
                .unwrap_or_else(|error| panic!("{name} must follow the {kind} path: {error}"));
            assert!(unserved_graphs(&dir, &contract).is_empty());
        }
    }

    let malformed = "narrow-speculative16x129";
    let dir = directory(
        vec![scheduler_graph(malformed, "speculative", 16, 129, 1)],
        Vec::new(),
    );
    let error = validate_execution_shape(&dir, &contract(&[(malformed, 8)]), 8)
        .expect_err("a narrow prefix must not hide a malformed speculative name");
    assert!(
        error.to_string().contains("not named speculative"),
        "{error}"
    );

    let unsupported = "narrow-future-block";
    let dir = directory(
        vec![scheduler_graph(unsupported, "frobnicate", 4, 4, 0)],
        Vec::new(),
    );
    let unsupported_contract = contract(&[(unsupported, 15)]);
    validate_execution_shape(&dir, &unsupported_contract, 8).unwrap();
    assert_eq!(
        unserved_graphs(&dir, &unsupported_contract)[0].name,
        unsupported
    );

    let nested = "narrow-narrow-prefill128";
    assert_eq!(strip_narrow_graph_prefix(nested), None);
    let dir = directory(
        vec![scheduler_graph(nested, "prefill", 1, 128, 0)],
        Vec::new(),
    );
    let nested_contract = contract(&[(nested, 4)]);
    validate_execution_shape(&dir, &nested_contract, 8).unwrap();
    assert_eq!(unserved_graphs(&dir, &nested_contract)[0].name, nested);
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
fn packed_prefill_geometry_is_checked_for_both_served_families() {
    for (name, kind, operation) in [
        ("packed_prefill4x4096", "prefill", 4),
        (
            "terminal_packed_prefill4x4096",
            "terminal_prefill",
            crate::contract::TERMINAL_PREFILL,
        ),
    ] {
        let contract = contract(&[(name, operation)]);
        for (batch, packed, valid) in [
            (4, 4096, true),
            (4, 0, true),
            (1, 0, true),
            (0, 4096, false),
            (1, 4096, false),
            (4, 4095, false),
            (4, 16384, false),
        ] {
            let mut row = scheduler_graph(name, kind, batch, 4096, 0);
            row.packed_token_capacity = packed;
            let dir = directory(vec![row], Vec::new());
            assert!(unserved_graphs(&dir, &contract).is_empty());
            let result = validate_execution_shape(&dir, &contract, 8);
            if valid {
                result.unwrap();
            } else {
                let message = result.unwrap_err().to_string();
                assert!(message.contains(name), "{message}");
                assert!(message.contains("packed_token_capacity"), "{message}");
            }
        }
    }
}

#[test]
fn compact_packed_terminal_prefill_geometry_is_validated_for_wide_and_narrow() {
    for prefix in ["", "narrow-"] {
        for (batch, width, packed) in [
            (4u64, 128u64, 512u64),
            (8, 128, 1024),
            (16, 128, 1024),
            (16, 128, 2048),
        ] {
            let name = format!("{prefix}packed-terminal-prefill-b{batch}-w{width}-p{packed}");
            assert!(is_served_graph_name(&name), "{name} must be served");
            assert_eq!(
                is_narrow_graph_name(&name),
                !prefix.is_empty(),
                "{name} narrow classification mismatch"
            );
            let mut row = scheduler_graph(&name, "terminal_prefill", batch, width, 0);
            row.packed_token_capacity = packed;
            let dir = directory(vec![row], Vec::new());
            let c = contract(&[(&name, crate::contract::TERMINAL_PREFILL)]);
            assert!(unserved_graphs(&dir, &c).is_empty());
            validate_execution_shape(&dir, &c, 8).unwrap();
        }
    }
    // Reject wrong kind, zero packed capacity, name/descriptor mismatch, and out-of-bounds packed extent.
    for (name, kind, batch, width, packed) in [
        (
            "packed-terminal-prefill-b4-w128-p512",
            "prefill",
            4,
            128,
            512,
        ),
        (
            "packed-terminal-prefill-b4-w128-p512",
            "terminal_prefill",
            4,
            128,
            0,
        ),
        (
            "packed-terminal-prefill-b8-w128-p1024",
            "terminal_prefill",
            4,
            128,
            1024,
        ),
        (
            "packed-terminal-prefill-b4-w128-p1024",
            "terminal_prefill",
            4,
            128,
            1024,
        ),
        (
            "packed-terminal-prefill-b4-w128-p64",
            "terminal_prefill",
            4,
            128,
            64,
        ),
        (
            "packed-terminal-prefill-b1-w128-p128",
            "terminal_prefill",
            1,
            128,
            128,
        ),
        (
            "packed-terminal-prefill-malformed",
            "terminal_prefill",
            4,
            128,
            512,
        ),
    ] {
        let mut row = scheduler_graph(name, kind, batch, width, 0);
        row.packed_token_capacity = packed;
        let op = if kind == "terminal_prefill" {
            crate::contract::TERMINAL_PREFILL
        } else {
            4
        };
        let dir = directory(vec![row], Vec::new());
        let c = contract(&[(name, op)]);
        assert!(
            validate_execution_shape(&dir, &c, 8).is_err(),
            "expected refusal for ({name}, {kind}, b={batch}, w={width}, p={packed})"
        );
    }
}

#[test]
fn compact_packed_encoder_prefill_geometry_is_validated_for_wide_and_narrow() {
    for prefix in ["", "narrow-"] {
        for (batch, width, packed) in [
            (2u64, 2048u64, 4096u64),
            (4, 1024, 4096),
            (8, 512, 4096),
            (4, 128, 512),
        ] {
            let name = format!("{prefix}packed-prefill-b{batch}-w{width}-p{packed}");
            assert!(is_served_graph_name(&name), "{name} must be served");
            assert_eq!(
                is_narrow_graph_name(&name),
                !prefix.is_empty(),
                "{name} narrow classification mismatch"
            );
            let mut row = scheduler_graph(&name, "prefill", batch, width, 0);
            row.packed_token_capacity = packed;
            let dir = directory(vec![row], Vec::new());
            let c = contract(&[(&name, 4)]);
            assert!(unserved_graphs(&dir, &c).is_empty());
            validate_execution_shape(&dir, &c, 8).unwrap();
        }
    }
    // Reject wrong kind, zero packed capacity, name/descriptor mismatch, and out-of-bounds packed extent.
    for (name, kind, batch, width, packed) in [
        (
            "packed-prefill-b2-w2048-p4096",
            "terminal_prefill",
            2,
            2048,
            4096,
        ),
        ("packed-prefill-b2-w2048-p4096", "prefill", 2, 2048, 0),
        ("packed-prefill-b4-w1024-p4096", "prefill", 2, 1024, 4096),
        ("packed-prefill-b2-w2048-p8192", "prefill", 2, 2048, 8192),
        ("packed-prefill-b4-w1024-p512", "prefill", 4, 1024, 512),
        ("packed-prefill-b1-w2048-p2048", "prefill", 1, 2048, 2048),
        ("packed-prefill-malformed", "prefill", 2, 2048, 4096),
    ] {
        let mut row = scheduler_graph(name, kind, batch, width, 0);
        row.packed_token_capacity = packed;
        let op = if kind == "terminal_prefill" {
            crate::contract::TERMINAL_PREFILL
        } else {
            4
        };
        let dir = directory(vec![row], Vec::new());
        let c = contract(&[(name, op)]);
        assert!(
            validate_execution_shape(&dir, &c, 8).is_err(),
            "expected refusal for ({name}, {kind}, b={batch}, w={width}, p={packed})"
        );
    }
}

#[test]
fn packed_prefill_capacity_is_not_a_general_token_override() {
    for (name, kind, operation) in [("decode4", "decode", 5), ("init4", "init", 1)] {
        let mut row = scheduler_graph(name, kind, 4, 1, 0);
        row.packed_token_capacity = row.token_capacity;
        let err = validate_execution_shape(
            &directory(vec![row], Vec::new()),
            &contract(&[(name, operation)]),
            8,
        )
        .unwrap_err();
        assert!(err.to_string().contains("packed_token_capacity"), "{err}");
    }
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
    validate_completion_geometry(&dir, 24).expect("#49 declares 16 + 24 words per row");
    // The declared row still has to match the declared capacity.
    let err =
        validate_completion_geometry(&dir, 8).expect_err("a 40-word row cannot be read as T = 8");
    assert!(err.to_string().contains("int64 shape [2, 16, 24]"), "{err}");
}

#[test]
fn overflowing_concurrency_is_refused_before_power_of_two_panics() {
    for concurrency in [(1u64 << 63) + 1, u64::MAX] {
        let mut dir = directory(
            vec![scheduler_graph("decode1", "decode", 1, 1, 0)],
            vec![completion_buffer(&[2, 16, 24])],
        );
        dir.scheduler.as_mut().expect("scheduler").concurrency = concurrency;
        let err = validate_completion_geometry(&dir, 8)
            .expect_err("a concurrency whose next power of two overflows must be refused");
        assert!(
            err.to_string().contains("concurrency"),
            "concurrency {concurrency}: {err}"
        );
    }
    // `1 << 63` is itself a power of two and fits in `u64`, so it must reach
    // the buffer shape check rather than panicking.
    let mut dir = directory(
        vec![scheduler_graph("decode1", "decode", 1, 1, 0)],
        vec![completion_buffer(&[2, 16, 24])],
    );
    dir.scheduler.as_mut().expect("scheduler").concurrency = 1u64 << 63;
    let err = validate_completion_geometry(&dir, 8).unwrap_err();
    assert!(err.to_string().contains("completion_records"), "{err}");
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

#[test]
fn wide_coexec_prefill_graphs_validate_strictly_and_narrow_twins_stay_unserved() {
    for (name, tokens) in [
        ("coexec_prefill512", 512),
        ("coexec_prefill1024", 1024),
        ("coexec_prefill2048", 2048),
        ("coexec_prefill4096", 4096),
        ("coexec_prefill2048-no-mtp", 2048),
    ] {
        assert!(is_served_graph_name(name), "{name} must be served");
        let dir = directory(
            vec![scheduler_graph(name, "prefill", 1, tokens, 0)],
            Vec::new(),
        );
        let c = contract(&[(name, 4)]);
        validate_execution_shape(&dir, &c, 8)
            .unwrap_or_else(|e| panic!("{name} must validate: {e}"));
        assert!(unserved_graphs(&dir, &c).is_empty());
    }

    // Wide-only: `narrow-coexec_prefill*` is outside served families.
    let narrow = "narrow-coexec_prefill2048";
    assert!(!is_served_graph_name(narrow));
    let dir_narrow = directory(
        vec![scheduler_graph(narrow, "prefill", 1, 2048, 0)],
        Vec::new(),
    );
    let c_narrow = contract(&[(narrow, 4)]);
    validate_execution_shape(&dir_narrow, &c_narrow, 8).unwrap();
    assert_eq!(unserved_graphs(&dir_narrow, &c_narrow)[0].name, narrow);

    // Malformed / disagreeing coexec_prefill descriptors fail closed.
    for (name, kind, batch, tokens, packed, op) in [
        ("coexec_prefill", "prefill", 1, 512, 0, 4),
        ("coexec_prefill0", "prefill", 1, 0, 0, 4),
        ("coexec_prefill02048", "prefill", 1, 2048, 0, 4),
        ("coexec_prefill02048-no-mtp", "prefill", 1, 2048, 0, 4),
        ("coexec_prefill2048", "terminal_prefill", 1, 2048, 0, 14),
        ("coexec_prefill2048", "prefill", 2, 2048, 0, 4),
        ("coexec_prefill2048", "prefill", 1, 1024, 0, 4),
        ("coexec_prefill2048", "prefill", 1, 2048, 2048, 4),
    ] {
        let mut row = scheduler_graph(name, kind, batch, tokens, 0);
        row.packed_token_capacity = packed;
        let dir = directory(vec![row], Vec::new());
        let c = contract(&[(name, op)]);
        assert!(
            validate_execution_shape(&dir, &c, 8).is_err(),
            "expected refusal for ({name}, {kind}, b={batch}, t={tokens}, p={packed})"
        );
    }
}

#[test]
fn cp4_terminal_prefill_requires_matching_signed_global_geometry() {
    let op = crate::contract::TERMINAL_PREFILL;
    for (name, tokens) in [
        ("cp4_terminal_prefill2048", 2048),
        ("cp4_terminal_prefill2048-no-mtp", 2048),
        ("cp4_terminal_prefill4096", 4096),
        ("cp4_terminal_prefill4096-no-mtp", 4096),
    ] {
        assert_eq!(cp4_terminal_prefill_capacity(name), Some(tokens as usize));
        assert!(!is_cp_decode_graph_name(name));
        let row = scheduler_graph(name, "terminal_prefill", 1, tokens, 0);
        let dir = directory(vec![row], Vec::new());
        let mut c = contract(&[(name, op)]);
        validate_execution_shape(&dir, &c, 8).unwrap();
        assert!(unserved_graphs(&dir, &c).is_empty());
        assert!(validate_execution_shape(&dir, &contract(&[]), 8).is_err());
        assert!(validate_execution_shape(&directory(vec![], vec![]), &c, 8).is_err());
        c.graphs[0].kind = 4;
        assert!(validate_execution_shape(&dir, &c, 8).is_err());
    }

    for name in [
        "cp4_terminal_prefill",
        "cp4_terminal_prefill02048",
        "cp4_terminal_prefill+2048",
        "cp4_terminal_prefill1024",
        "cp4_terminal_prefill8192",
        "cp4_terminal_prefill4096-no-mtp-no-mtp",
        "cp4_terminal_prefill2048x1",
    ] {
        assert_eq!(cp4_terminal_prefill_capacity(name), None);
        let row = scheduler_graph(name, "terminal_prefill", 1, 2048, 0);
        let dir = directory(vec![row], Vec::new());
        assert!(
            validate_execution_shape(&dir, &contract(&[(name, op)]), 8).is_err(),
            "{name}"
        );
    }

    let name = "cp4_terminal_prefill2048";
    for (kind, batch, tokens, packed) in [
        ("prefill", 1, 2048, 0),
        ("terminal_prefill", 2, 2048, 0),
        ("terminal_prefill", 1, 512, 0),
        ("terminal_prefill", 1, 4096, 0),
        ("terminal_prefill", 1, 2048, 2048),
    ] {
        let mut row = scheduler_graph(name, kind, batch, tokens, 0);
        row.packed_token_capacity = packed;
        let dir = directory(vec![row], Vec::new());
        assert!(validate_execution_shape(&dir, &contract(&[(name, op)]), 8).is_err());
    }
}

#[test]
fn cp4_terminal_prefill_does_not_claim_other_ladders_or_nested_names() {
    for name in [
        "terminal_prefill2048",
        "narrow-terminal_prefill2048",
        "cp4_prefill2048",
    ] {
        assert_eq!(cp4_terminal_prefill_capacity(name), None);
        assert!(is_served_graph_name(name));
    }
    for name in [
        "narrow-cp4_terminal_prefill2048",
        "cp2_terminal_prefill4096",
        "cp4_narrow-terminal_prefill2048",
        "cp4_cp4_terminal_prefill4096",
    ] {
        assert_eq!(cp4_terminal_prefill_capacity(name), None);
        assert!(!is_served_graph_name(name));
        assert!(!is_narrow_graph_name(name));
    }
}

#[test]
fn coexec_terminal_prefill_requires_wide_matching_terminal_descriptors() {
    use crate::contract::TERMINAL_PREFILL;

    for width in [256, 512, 1024] {
        for suffix in ["", "-no-mtp"] {
            let name = format!("coexec_terminal_prefill{width}{suffix}");
            let mut c = contract(&[(&name, TERMINAL_PREFILL)]);
            c.graphs[0].pending_token = Some("request_pending_token".to_string());
            let dir = directory(
                vec![scheduler_graph(&name, "terminal_prefill", 1, width, 0)],
                Vec::new(),
            );
            validate_execution_shape(&dir, &c, 8).unwrap();
            assert!(unserved_graphs(&dir, &c).is_empty());
            c.graphs[0].kind = 4;
            assert!(validate_execution_shape(&dir, &c, 8).is_err());
        }
    }
    let narrow = "narrow-coexec_terminal_prefill512";
    assert!(!is_served_graph_name(narrow));
    assert_eq!(crate::strip_narrow_graph_prefix(narrow), None);

    for (name, kind, batch, tokens, packed) in [
        ("coexec_terminal_prefill", "terminal_prefill", 1, 256, 0),
        ("coexec_terminal_prefill0256", "terminal_prefill", 1, 256, 0),
        (
            "coexec_terminal_prefill512-pipe",
            "terminal_prefill",
            1,
            512,
            0,
        ),
        ("coexec_terminal_prefill512", "prefill", 1, 512, 0),
        ("coexec_terminal_prefill512", "terminal_prefill", 2, 512, 0),
        ("coexec_terminal_prefill512", "terminal_prefill", 1, 256, 0),
        (
            "coexec_terminal_prefill512",
            "terminal_prefill",
            1,
            512,
            512,
        ),
    ] {
        let mut row = scheduler_graph(name, kind, batch, tokens, 0);
        row.packed_token_capacity = packed;
        let dir = directory(vec![row], Vec::new());
        let c = contract(&[(name, TERMINAL_PREFILL)]);
        assert!(
            validate_execution_shape(&dir, &c, 8).is_err(),
            "expected refusal for ({name}, {kind}, b={batch}, t={tokens}, p={packed})"
        );
    }
}

#[test]
fn coexec_packed_terminal_prefill_requires_wide_matching_terminal_descriptors() {
    use crate::contract::TERMINAL_PREFILL;

    for (batch, width, packed) in [(2, 2048, 4096), (4, 1024, 4096), (4, 512, 2048)] {
        for suffix in ["", "-no-mtp"] {
            let name = format!("coexec_packed_terminal_prefill-b{batch}-w{width}-p{packed}{suffix}");
            assert_eq!(
                parse_coexec_packed_terminal_prefill(&name),
                Some((batch, width, packed))
            );
            assert!(is_served_graph_name(&name));
            let mut c = contract(&[(&name, TERMINAL_PREFILL)]);
            c.graphs[0].pending_token = Some("request_pending_token".to_string());
            let mut row = scheduler_graph(&name, "terminal_prefill", batch, width, 0);
            row.packed_token_capacity = packed;
            let dir = directory(vec![row], Vec::new());
            validate_execution_shape(&dir, &c, 8).unwrap();
            assert!(unserved_graphs(&dir, &c).is_empty());
            // Contract-only or execution-only must fail closed.
            assert!(validate_execution_shape(&dir, &contract(&[]), 8).is_err());
            assert!(validate_execution_shape(&directory(vec![], vec![]), &c, 8).is_err());
            c.graphs[0].kind = 4;
            assert!(validate_execution_shape(&dir, &c, 8).is_err());
        }
    }
    let narrow = "narrow-coexec_packed_terminal_prefill-b2-w2048-p4096";
    assert!(!is_served_graph_name(narrow));
    assert_eq!(crate::strip_narrow_graph_prefix(narrow), None);
    assert_eq!(parse_coexec_packed_terminal_prefill(narrow), None);

    for (name, kind, batch, tokens, packed) in [
        (
            "coexec_packed_terminal_prefill-b2-w2048-p4096",
            "prefill",
            2,
            2048,
            4096,
        ),
        (
            "coexec_packed_terminal_prefill-b2-w2048-p4096",
            "terminal_prefill",
            2,
            2048,
            2048,
        ),
        (
            "coexec_packed_terminal_prefill-b1-w2048-p2048",
            "terminal_prefill",
            1,
            2048,
            2048,
        ),
        (
            "coexec_packed_terminal_prefill-b2-w2048-p1024",
            "terminal_prefill",
            2,
            2048,
            1024,
        ),
        (
            "coexec_packed_terminal_prefill-b2-w2048-p8192",
            "terminal_prefill",
            2,
            2048,
            8192,
        ),
        (
            "coexec_packed_terminal_prefill-b02-w2048-p4096",
            "terminal_prefill",
            2,
            2048,
            4096,
        ),
        (
            "coexec_packed_terminal_prefill-malformed",
            "terminal_prefill",
            2,
            2048,
            4096,
        ),
    ] {
        let mut row = scheduler_graph(name, kind, batch, tokens, 0);
        row.packed_token_capacity = packed;
        let dir = directory(vec![row], Vec::new());
        let c = contract(&[(name, TERMINAL_PREFILL)]);
        assert!(
            validate_execution_shape(&dir, &c, 8).is_err(),
            "expected refusal for ({name}, {kind}, b={batch}, t={tokens}, p={packed})"
        );
    }
}

#[test]
fn paired_cp_requires_both_signed_rows_for_the_same_variant() {
    let name = "coexec_cp2_prefill2048";
    let dir = directory(vec![scheduler_graph(name, "prefill", 1, 2048, 0)], vec![]);
    let c = contract(&[(name, 4)]);
    let wrong_twin = contract(&[("coexec_cp2_prefill2048-no-mtp", 4)]);
    assert!(validate_execution_shape(&dir, &wrong_twin, 8).is_err());
    assert!(validate_execution_shape(&directory(vec![], vec![]), &c, 8).is_err());
}

#[test]
fn wide_cp_prefill_graphs_validate_strictly_and_narrow_twins_stay_unserved() {
    for (name, tokens) in [
        ("cp4_prefill4096", 4096),
        ("cp4_prefill8192", 8192),
        ("cp4_prefill16384", 16384),
        ("cp4_prefill16384-no-mtp", 16384),
        ("cp2_prefill4096", 4096),
        ("cp2_prefill8192", 8192),
        ("cp2_prefill8192-no-mtp", 8192),
        ("coexec_cp2_prefill2048", 2048),
        ("coexec_cp2_prefill1024-no-mtp", 1024),
    ] {
        assert!(is_served_graph_name(name), "{name} must be served");
        let dir = directory(
            vec![scheduler_graph(name, "prefill", 1, tokens, 0)],
            Vec::new(),
        );
        let c = contract(&[(name, 4)]);
        validate_execution_shape(&dir, &c, 8)
            .unwrap_or_else(|e| panic!("{name} must validate: {e}"));
        assert!(unserved_graphs(&dir, &c).is_empty());
    }

    for narrow in [
        "narrow-cp4_prefill16384",
        "narrow-cp2_prefill8192",
        "narrow-coexec_cp2_prefill8192",
        "narrow-coexec_cp2_prefill8192-no-mtp",
    ] {
        assert!(!is_served_graph_name(narrow));
        assert_eq!(crate::strip_narrow_graph_prefix(narrow), None);
        let dir_narrow = directory(
            vec![scheduler_graph(narrow, "prefill", 1, 8192, 0)],
            Vec::new(),
        );
        let c_narrow = contract(&[(narrow, 4)]);
        validate_execution_shape(&dir_narrow, &c_narrow, 8).unwrap();
        assert_eq!(unserved_graphs(&dir_narrow, &c_narrow)[0].name, narrow);
    }

    // Malformed / misaligned / disagreeing CP descriptors fail closed.
    for (name, kind, batch, tokens, packed, op) in [
        ("cp4_prefill", "prefill", 1, 4096, 0, 4),
        ("cp4_prefill0", "prefill", 1, 0, 0, 4),
        ("cp4_prefill04096", "prefill", 1, 4096, 0, 4),
        ("cp4_prefill4092", "prefill", 1, 4092, 0, 4), // not divisible by 8
        ("cp2_prefill4094", "prefill", 1, 4094, 0, 4), // not divisible by 4
        ("cp4_prefill8192", "terminal_prefill", 1, 8192, 0, 14),
        ("cp4_prefill8192", "prefill", 2, 8192, 0, 4),
        ("cp4_prefill8192", "prefill", 1, 4096, 0, 4),
        ("cp2_prefill8192", "prefill", 1, 8192, 8192, 4),
        ("coexec_cp2_prefill", "prefill", 1, 2048, 0, 4),
        ("coexec_cp2_prefill02048", "prefill", 1, 2048, 0, 4),
        ("coexec_cp2_prefill2046", "prefill", 1, 2046, 0, 4),
        ("coexec_cp2_prefill2048-pipe", "prefill", 1, 2048, 0, 4),
        ("coexec_cp2_prefill2048", "terminal_prefill", 1, 2048, 0, 14),
        ("coexec_cp2_prefill2048", "prefill", 1, 2048, 0, 14),
        ("coexec_cp2_prefill2048", "prefill", 2, 2048, 0, 4),
        ("coexec_cp2_prefill2048", "prefill", 1, 1024, 0, 4),
        ("coexec_cp2_prefill2048", "prefill", 1, 2048, 2048, 4),
    ] {
        let mut row = scheduler_graph(name, kind, batch, tokens, 0);
        row.packed_token_capacity = packed;
        let dir = directory(vec![row], Vec::new());
        let c = contract(&[(name, op)]);
        assert!(
            validate_execution_shape(&dir, &c, 8).is_err(),
            "expected refusal for ({name}, {kind}, b={batch}, t={tokens}, p={packed})"
        );
    }
}
