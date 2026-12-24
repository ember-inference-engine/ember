use super::*;
use ember_core::{graph::Record, Node};

// Independent of TARGET_KERNELS: catalog presence alone is not a launch. Both
// regimes' symbols are present even when the verify graph runs only one.
const SYMBOLS: [&str; 11] = [
    "_target_scores_kernel",
    "_target_scores_finish",
    "_target_scores_compact_kernel",
    "_target_scores_compact_finish",
    "_score_tiles",
    "_finish_distribution",
    "_selected_records",
    "_correction_tiles",
    "_complete_block",
    "_publish_packed_grammar_drafts",
    "_scores",
];
const IDS_PTR: u64 = 0x1000;
const SLOTS: u64 = 0x2000;
const BASE: u64 = 0x3000;
const ENABLE: u64 = 0x4000;
const MASK_PTR: u64 = 0x5000;
const PARAMS: u64 = 0x6000;
const BLOCK_MAX: u64 = 0x7000;
const GENERATIONS: u64 = 0xb000;
const LIVE_ROWS: u64 = 0xc000;
const TOKEN_REQUESTS: u64 = 0xd100;
const QUERY_START_LOC: u64 = 0xd200;
const TOKEN_LIMITS: u64 = 0xd300;
const FULL: VocabRegime = VocabRegime::Full {
    generations: GENERATIONS,
    live_rows: LIVE_ROWS,
};

const DEFAULT_GEOM: DenseVerifyGeometry = DenseVerifyGeometry {
    batch: 4,
    depth: 7,
    width: 8,
    packed: 16,
    words: 4040,
    vocab: 129_280,
};

fn launch_with_grid(symbol: &str, grid_x: u64, words: &[u64]) -> Node {
    Node {
        catalog: SYMBOLS.iter().position(|&s| s == symbol).unwrap() as u64,
        grid: [grid_x, 1, 1],
        block: [128, 1, 1],
        shared: 0,
        args: words.iter().map(|p| p.to_le_bytes().to_vec()).collect(),
        slots: Vec::new(),
    }
}

fn launch(symbol: &str, words: &[u64]) -> Node {
    launch_with_grid(symbol, 8, words)
}

fn full_with_grid(grid_x: u64) -> Vec<Node> {
    // #998 c98402, test_split_grammar_dp_ep.py::_interpreted_kernels:
    // pointer arguments in launch order (addresses are illustrative).
    vec![
        launch_with_grid(
            "_target_scores_kernel",
            grid_x,
            &[
                11, 12, IDS_PTR, SLOTS, PARAMS, BASE, ENABLE, 13, BLOCK_MAX, MASK_PTR,
            ],
        ),
        launch_with_grid(
            "_target_scores_finish",
            grid_x,
            &[
                BLOCK_MAX,
                IDS_PTR,
                SLOTS,
                GENERATIONS,
                LIVE_ROWS,
                16,
                17,
                18,
                PARAMS,
                ENABLE,
                SLOTS,
                SLOTS,
                SLOTS,
                19,
                20,
                21,
                22,
            ],
        ),
    ]
}

fn full() -> Vec<Node> {
    full_with_grid(DEFAULT_GEOM.batch * DEFAULT_GEOM.width)
}

fn full_compact_with_grid(grid_x: u64) -> Vec<Node> {
    // hyperflare-recipes #146 (`speculation.py::_target_scores_compact_{kernel,finish}`):
    // pointer arguments in launch order for non-saturated local full-vocab split verify.
    vec![
        launch_with_grid(
            "_target_scores_compact_kernel",
            grid_x,
            &[
                11,
                12,
                IDS_PTR,
                SLOTS,
                PARAMS,
                BASE,
                ENABLE,
                13,
                BLOCK_MAX,
                MASK_PTR,
                TOKEN_REQUESTS,
                QUERY_START_LOC,
                TOKEN_LIMITS,
            ],
        ),
        launch_with_grid(
            "_target_scores_compact_finish",
            grid_x,
            &[
                BLOCK_MAX,
                IDS_PTR,
                SLOTS,
                GENERATIONS,
                LIVE_ROWS,
                16,
                17,
                18,
                PARAMS,
                ENABLE,
                SLOTS,
                TOKEN_LIMITS,
                TOKEN_REQUESTS,
                QUERY_START_LOC,
                19,
                20,
                21,
                22,
                23,
            ],
        ),
    ]
}

fn full_compact() -> Vec<Node> {
    full_compact_with_grid(DEFAULT_GEOM.packed)
}

fn vp() -> Vec<Node> {
    let (p, q, residual) = (0x8000, 0x9000, 0xa000);
    vec![
        launch(
            "_score_tiles",
            &[
                11, 12, p, 13, IDS_PTR, 14, SLOTS, 15, 16, 17, 18, 19, 20, BASE, ENABLE, MASK_PTR,
            ],
        ),
        launch("_finish_distribution", &[21, p]),
        launch("_selected_records", &[22, p, q, IDS_PTR]),
        launch("_correction_tiles", &[23, p, q, residual]),
        launch("_complete_block", &[residual, 24, IDS_PTR]),
    ]
}

fn launch_roles(nodes: &[Node], regime: VocabRegime) -> Result<ExtractedRoles> {
    let catalog: Vec<_> = SYMBOLS
        .iter()
        .map(|&function| CatalogRow {
            module: "capture".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        })
        .collect();
    let graph = Graph {
        records: nodes.iter().cloned().map(Record::Node).collect(),
    };
    let role_map = build_catalog_role_map(&catalog);
    Ok(match regime {
        VocabRegime::Full { .. } => extract_launch_roles(&graph, &role_map),
        VocabRegime::Vp => extract_roles_from_blob(&graph.encode(), &role_map)?,
    })
}

fn verify_with_geom(
    nodes: &[Node],
    regime: VocabRegime,
    geom: DenseVerifyGeometry,
) -> Result<(u64, u64)> {
    let roles = launch_roles(nodes, regime)?;
    verify_bindings(&roles, "verify", regime, SLOTS, BASE, MASK_PTR, geom)
}

fn verify(nodes: &[Node], regime: VocabRegime) -> Result<(u64, u64)> {
    verify_with_geom(nodes, regime, DEFAULT_GEOM)
}

#[test]
fn packed_mask_agrees_with_full_and_vp_launch_bindings() {
    assert_eq!(verify(&full(), FULL).unwrap(), (IDS_PTR, ENABLE));
    assert_eq!(verify(&full_compact(), FULL).unwrap(), (IDS_PTR, ENABLE));
    assert_eq!(verify(&vp(), VocabRegime::Vp).unwrap(), (IDS_PTR, ENABLE));
    assert!(verify(&vp(), FULL).is_err());
    assert!(verify(&full(), VocabRegime::Vp).is_err());
    assert!(verify(&full_compact(), VocabRegime::Vp).is_err());
}

#[test]
fn packed_mask_compact_full_vocab_rejects_mix_bad_metadata_and_width_one() {
    // Streaming wire decoder path matches in-memory Graph extraction.
    let catalog: Vec<_> = SYMBOLS
        .iter()
        .map(|&function| CatalogRow {
            module: "capture".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        })
        .collect();
    let role_map = build_catalog_role_map(&catalog);
    let compact_graph = Graph {
        records: full_compact().into_iter().map(Record::Node).collect(),
    };
    let blob_roles = extract_roles_from_blob(&compact_graph.encode(), &role_map).unwrap();
    assert_eq!(
        verify_bindings(
            &blob_roles,
            "verify",
            FULL,
            SLOTS,
            BASE,
            MASK_PTR,
            DEFAULT_GEOM,
        )
        .unwrap(),
        (IDS_PTR, ENABLE)
    );

    // Mixing dense and compact score/finish kernels fails closed.
    let dense = full();
    let compact = full_compact();
    assert!(verify(&[dense[0].clone(), compact[1].clone()], FULL)
        .unwrap_err()
        .to_string()
        .contains("mixes dense and compact"));
    assert!(verify(&[compact[0].clone(), dense[1].clone()], FULL)
        .unwrap_err()
        .to_string()
        .contains("mixes dense and compact"));

    // Missing partner or duplicate compact launch fails closed.
    assert!(verify(&[compact[0].clone()], FULL).is_err());
    assert!(verify(&[compact[1].clone()], FULL).is_err());
    assert!(verify(
        &[compact[0].clone(), compact[0].clone(), compact[1].clone()],
        FULL
    )
    .is_err());

    // Compact metadata (TokenRequests, QueryStartLoc, TokenLimits) must agree and be non-zero.
    for (score_idx, finish_idx) in [(10, 12), (11, 13), (12, 11)] {
        let mut mismatch = full_compact();
        mismatch[0].args[score_idx] = 0xdead_beefu64.to_le_bytes().to_vec();
        assert!(verify(&mismatch, FULL)
            .unwrap_err()
            .to_string()
            .contains("metadata disagree"));

        let mut null_both = full_compact();
        null_both[0].args[score_idx] = 0u64.to_le_bytes().to_vec();
        null_both[1].args[finish_idx] = 0u64.to_le_bytes().to_vec();
        assert!(verify(&null_both, FULL).is_err());
    }

    // Core grammar and submitted-row checks still apply to compact kernels.
    for (node_idx, arg_idx) in [(0, 3), (0, 5), (0, 9), (1, 3), (1, 4), (1, 0), (1, 8)] {
        let mut bad = full_compact();
        bad[node_idx].args[arg_idx] = 0x9999u64.to_le_bytes().to_vec();
        assert!(verify(&bad, FULL).is_err());
    }

    // Compact launch grid must equal exact `packed_token_capacity` on both kernels.
    for bad_grid_x in [0u64, 4, 15, 17, 32] {
        let err = verify(&full_compact_with_grid(bad_grid_x), FULL)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("disagrees with expected 16 (4x8, tokens 16)"),
            "compact grid_x={bad_grid_x} unexpected err: {err}"
        );
    }
    let mut compact_grid_mismatch = full_compact();
    compact_grid_mismatch[1].grid[0] = 8;
    assert!(verify(&compact_grid_mismatch, FULL).is_err());
    for bad_packed in [0u64, 3, 33] {
        let bad_geom = DenseVerifyGeometry {
            packed: bad_packed,
            ..DEFAULT_GEOM
        };
        assert!(
            verify_with_geom(&full_compact_with_grid(bad_packed), FULL, bad_geom).is_err(),
            "compact packed={bad_packed} must fail closed"
        );
    }

    // Width-1 (`speculative{B}x1`) attestation excludes compact kernels.
    let compact_roles = launch_roles(&full_compact(), FULL).unwrap();
    assert!(verify_width_one_full_bindings(
        &compact_roles,
        "speculative4x1",
        SLOTS,
        BASE,
        GENERATIONS,
        LIVE_ROWS,
        4,
    )
    .unwrap_err()
    .to_string()
    .contains("incompatible with full-vocabulary width-1 verifier"));
}

#[test]
fn full_split_agreed_ids_require_distinct_rank_local_device_storage() {
    let readback = 0xd000;
    let batch = 4;
    let depth = 7;
    let bytes = batch * depth * 8;
    let allocation = |va, size, memory| ember_core::plan::Allocation {
        name: "arena".into(),
        va,
        size,
        declared: size,
        storage: String::new(),
        extents: 0,
        stored: 0,
        arena: 0,
        memory,
    };
    let allocations = [
        allocation(IDS_PTR - 64, bytes + 64, Memory::Device),
        allocation(readback, bytes, Memory::MappedHost),
        allocation(MASK_PTR, bytes + 64, Memory::Device),
        allocation(0xe000, bytes, Memory::Peer),
        ember_core::plan::Allocation {
            name: "host-legacy".into(),
            ..allocation(0xf000, bytes, Memory::Device)
        },
    ];
    let pair = |published: u64, scored: u64| -> Result<()> {
        let publish = launch("_publish_packed_grammar_drafts", &[1, published, readback]);
        let proposed = proposal_ids(&launch_roles(&[publish], FULL)?, "proposal", readback)?;
        let mut nodes = full();
        nodes[0].args[2] = scored.to_le_bytes().to_vec();
        nodes[1].args[1] = scored.to_le_bytes().to_vec();
        let (verified, _) = verify(&nodes, FULL)?;
        common(&mut Some(proposed), verified, "device proposal IDs")?;
        check_full_draft_storage(&allocations, verified, batch, depth, MASK_PTR, 64)
    };
    pair(IDS_PTR, IDS_PTR).unwrap(); // suballocation, exact end
    pair(MASK_PTR + 64, MASK_PTR + 64).unwrap(); // adjacent in the same arena
    assert!(pair(IDS_PTR, MASK_PTR + 64).is_err()); // both valid, but disagree
    for wrong in [
        readback,
        MASK_PTR + 8,
        IDS_PTR + 8,
        0xe000,
        0xf000,
        u64::MAX - 7,
    ] {
        assert!(
            pair(wrong, wrong).is_err(),
            "agreed but invalid: {wrong:#x}"
        );
    }
}

#[test]
fn full_verifier_rejects_pointer_substitution_and_malformed_args() {
    // Without a packed plane the recipe passes slots as the kernel's dummy
    // PackedGrammar pointer. The role name still matches a masked verifier.
    for (node, arg, replacement) in [
        (0, 9, SLOTS),
        (0, 5, MASK_PTR),
        (0, 3, ENABLE),
        (0, 2, SLOTS),
        (1, 0, SLOTS),
        (1, 1, SLOTS),
        (1, 2, ENABLE),
        // A valid slot ID is neither a generation nor a live-row count.
        // E.g. slot 0 for the first of two live rows would exclude both.
        (1, 3, SLOTS),
        (1, 4, SLOTS),
        (1, 8, SLOTS),
        (1, 9, SLOTS),
    ] {
        let mut nodes = full();
        nodes[node].args[arg] = replacement.to_le_bytes().to_vec();
        assert!(verify(&nodes, FULL).is_err(), "node {node} arg {arg}");
    }
    for bad in [0u64.to_le_bytes().to_vec(), vec![1u8; 4]] {
        let mut nodes = full();
        nodes[0].args[9] = bad;
        assert!(verify(&nodes, FULL).is_err());
    }
}

#[test]
fn vp_verifier_still_checks_the_acceptance_chain() {
    for (node, arg) in [(0, 15), (1, 1), (2, 1), (2, 2), (2, 3), (3, 3), (4, 2)] {
        let mut nodes = vp();
        nodes[node].args[arg] = SLOTS.to_le_bytes().to_vec();
        assert!(
            verify(&nodes, VocabRegime::Vp).is_err(),
            "node {node} arg {arg}"
        );
    }
}

#[test]
fn missing_duplicate_and_hybrid_launches_fail_closed() {
    // _finish_distribution also occurs in full-vocabulary graphs. Its
    // presence without any VP-specific launch must not imply a hybrid.
    let mut vp_specific = vp();
    let generic_finish = vp_specific.remove(1);
    let mut with_finish = full();
    with_finish.push(generic_finish);
    assert_eq!(verify(&with_finish, FULL).unwrap(), (IDS_PTR, ENABLE));
    for (nodes, regime, foreign) in [(full(), FULL, vp_specific), (vp(), VocabRegime::Vp, full())] {
        for i in 0..nodes.len() {
            let mut missing = nodes.clone();
            missing.remove(i);
            assert!(
                verify(&missing, regime).is_err(),
                "absent {}",
                nodes[i].catalog
            );
            let mut duplicate = nodes.clone();
            duplicate.push(nodes[i].clone());
            assert!(
                verify(&duplicate, regime).is_err(),
                "duplicate {}",
                nodes[i].catalog
            );
        }
        for extra in foreign {
            let mut hybrid = nodes.clone();
            hybrid.push(extra);
            assert!(verify(&hybrid, regime).is_err(), "mixed verifier launches");
        }
    }
}

#[test]
fn dual_mode_packed_mask_skips_narrow_when_wide_only_and_attests_full_plus_vp_when_enabled() {
    use ember_core::manifest::{ExecutionGraphRow, InputBindingRow};
    use ember_core::GraphContract;

    let mask_capacity = 8_273_920u64;
    let layout = Layout {
        drafts_va: 0xd000,
        mask_va: MASK_PTR,
        batch: 64,
        depth: 7,
        width: 8,
        words: 4040,
    };

    let gc = |name: &str, kind: u64| GraphContract {
        name: name.into(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    };
    let exec = |name: &str, batch: u64, drafts: Option<u64>, with_mask: bool| {
        let logical = ember_core::strip_narrow_graph_prefix(name).unwrap_or(name);
        let packed_token_capacity = SplitSpecGraph::from_name(logical)
            .map_or(batch * drafts.map_or(1, |d| d + 1), |s| {
                s.graph.packed as u64
            });
        ExecutionGraphRow {
            name: name.into(),
            kind: "speculative".into(),
            sampling_mode: "general".into(),
            batch_capacity: batch,
            token_capacity: batch * 8,
            packed_token_capacity,
            prefill_capacity: 0,
            draft_tokens: drafts,
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: if with_mask {
                vec![InputBindingRow {
                    buffer: MASK.into(),
                    host_offset: 0,
                    nbytes: mask_capacity,
                }]
            } else {
                Vec::new()
            },
            tuned_bindings: Vec::new(),
        }
    };

    let graphs = vec![
        gc("packed-proposal4x8-drafts7", kind::SPECULATIVE),
        gc("packed-verify4x8-drafts7-tokens16", kind::SPECULATIVE),
        gc("prefill2048", kind::PREFILL),
        gc("terminal_prefill2048", kind::TERMINAL_PREFILL),
        gc("narrow-packed-proposal4x8-drafts7", kind::SPECULATIVE),
        gc(
            "narrow-packed-verify4x8-drafts7-tokens16",
            kind::SPECULATIVE,
        ),
        gc("narrow-prefill2048", kind::PREFILL),
        gc("narrow-terminal_prefill2048", kind::TERMINAL_PREFILL),
        gc("resume1", kind::RESUME),
        gc("narrow-resume1", kind::RESUME),
    ];
    let exec_graphs = vec![
        exec("packed-proposal4x8-drafts7", 4, Some(7), false),
        exec("packed-verify4x8-drafts7-tokens16", 4, Some(7), true),
        exec("prefill2048", 1, None, false),
        exec("terminal_prefill2048", 1, None, false),
        exec("narrow-packed-proposal4x8-drafts7", 4, Some(7), false),
        exec("narrow-packed-verify4x8-drafts7-tokens16", 4, Some(7), true),
        exec("narrow-prefill2048", 1, None, false),
        exec("narrow-terminal_prefill2048", 1, None, false),
        exec("resume1", 1, None, false),
        exec("narrow-resume1", 1, None, false),
    ];

    // 1. Wide-only mode cleanly skips embedded `narrow-*` graphs (no false crash on
    // `narrow-packed-verify*` binding `packed_grammar_mask`) and only picks wide terminal prefill.
    let wide_only = classify_packed_mask_targets(
        &graphs,
        &exec_graphs,
        layout,
        mask_capacity,
        7,
        false,
        false,
    )
    .expect("wide-only classification must skip narrow-*");
    let wide_names: Vec<&str> = wide_only.iter().map(|t| t.name).collect();
    assert_eq!(
        wide_names,
        vec![
            "packed-proposal4x8-drafts7",
            "packed-verify4x8-drafts7-tokens16",
            "terminal_prefill2048",
            "resume1",
        ]
    );

    // 2. Dual mode includes both wide and narrow split + terminal prefill targets, while
    // skipping encoder-only `narrow-prefill2048` paired with `narrow-terminal_prefill2048`.
    let dual =
        classify_packed_mask_targets(&graphs, &exec_graphs, layout, mask_capacity, 7, true, false)
            .expect("dual-mode classification");
    let dual_names: Vec<(&str, bool)> = dual.iter().map(|t| (t.name, t.narrow)).collect();
    assert_eq!(
        dual_names,
        vec![
            ("packed-proposal4x8-drafts7", false),
            ("packed-verify4x8-drafts7-tokens16", false),
            ("terminal_prefill2048", false),
            ("narrow-packed-proposal4x8-drafts7", true),
            ("narrow-packed-verify4x8-drafts7-tokens16", true),
            ("narrow-terminal_prefill2048", true),
            ("resume1", false),
            ("narrow-resume1", true),
        ]
    );

    // 3. Dual-regime attestation: wide uses `FULL`, narrow uses `Vp` with its own distinct
    // device_drafts pointer while sharing `slot_enable` across both regimes.
    let narrow_ids_ptr = 0x1800u64;
    let wide_prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[1, IDS_PTR, layout.drafts_va],
        )],
        FULL,
    )
    .unwrap();
    let wide_ver_roles = launch_roles(&full(), FULL).unwrap();
    let narrow_prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[1, narrow_ids_ptr, layout.drafts_va],
        )],
        VocabRegime::Vp,
    )
    .unwrap();
    let mut narrow_vp_nodes = vp();
    narrow_vp_nodes[0].args[4] = narrow_ids_ptr.to_le_bytes().to_vec();
    narrow_vp_nodes[2].args[3] = narrow_ids_ptr.to_le_bytes().to_vec();
    narrow_vp_nodes[4].args[2] = narrow_ids_ptr.to_le_bytes().to_vec();
    let narrow_ver_roles = launch_roles(&narrow_vp_nodes, VocabRegime::Vp).unwrap();

    let mut accum = AttestationAccum::default();
    for (target, roles) in [
        (&dual[0], &wide_prop_roles),
        (&dual[1], &wide_ver_roles),
        (&dual[3], &narrow_prop_roles),
        (&dual[4], &narrow_ver_roles),
    ] {
        attest_target(
            &mut accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .expect("mixed Full+Vp attestation must pass");
    }

    let first_sample_roles = launch_roles(
        &[launch(
            "_scores",
            &[0, 0, SLOTS, 0, 0, 0, 0, 0, 0, BASE, ENABLE],
        )],
        FULL,
    )
    .unwrap();
    for name in ["resume1", "narrow-resume1"] {
        let target = dual.iter().find(|target| target.name == name).unwrap();
        assert!(matches!(&target.kind, TargetKind::Prefill));
        attest_target(
            &mut accum,
            target,
            &first_sample_roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .expect("wide and narrow resume first samples must use the packed mask");
    }

    assert_eq!(accum.wide_proposals, BTreeSet::from([4]));
    assert_eq!(accum.wide_verifiers, BTreeSet::from([4]));
    assert_eq!(accum.narrow_proposals, BTreeSet::from([4]));
    assert_eq!(accum.narrow_verifiers, BTreeSet::from([4]));
    assert_eq!(accum.wide_device_drafts, Some(IDS_PTR));
    assert_eq!(accum.narrow_device_drafts, Some(narrow_ids_ptr));
    assert_eq!(accum.slot_enable, Some(ENABLE));

    // 4. Feeding Full-vocab verifier kernels into a `narrow-packed-verify*` target fails closed.
    let mut bad_accum = AttestationAccum::default();
    assert!(
        attest_target(
            &mut bad_accum,
            &dual[4],
            &wide_ver_roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .is_err(),
        "narrow verifier must reject Full-vocab kernels"
    );
}

#[test]
fn width_one_speculative_attestation_succeeds_for_full_vocab_and_fails_closed_on_mismatches() {
    use ember_core::manifest::{ExecutionGraphRow, InputBindingRow};
    use ember_core::GraphContract;

    let mask_capacity = 8_273_920u64;
    let layout = Layout {
        drafts_va: 0xd000,
        mask_va: MASK_PTR,
        batch: 64,
        depth: 7,
        width: 8,
        words: 4040,
    };
    let gc = |name: &str, kind: u64| GraphContract {
        name: name.into(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    };
    let exec =
        |name: &str, batch: u64, drafts: Option<u64>, with_mask: bool, with_slot_mask: bool| {
            let mut input_bindings = Vec::new();
            if with_mask {
                input_bindings.push(InputBindingRow {
                    buffer: MASK.into(),
                    host_offset: 0,
                    nbytes: mask_capacity,
                });
            }
            if with_slot_mask {
                input_bindings.push(InputBindingRow {
                    buffer: "sampling_grammar_mask".into(),
                    host_offset: 0,
                    nbytes: 4040 * 4 * 64,
                });
            }
            let logical = ember_core::strip_narrow_graph_prefix(name).unwrap_or(name);
            let packed_token_capacity = SplitSpecGraph::from_name(logical)
                .map_or(batch * drafts.map_or(1, |d| d + 1), |s| {
                    s.graph.packed as u64
                });
            ExecutionGraphRow {
                name: name.into(),
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: batch,
                token_capacity: batch * drafts.map_or(1, |d| d + 1),
                packed_token_capacity,
                prefill_capacity: 0,
                draft_tokens: drafts,
                verify_tokens: None,
                speculation_enabled: Some(true),
                draft_source: 1,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings,
                tuned_bindings: Vec::new(),
            }
        };

    let graphs = vec![
        gc("packed-proposal4x8-drafts7", kind::SPECULATIVE),
        gc("packed-verify4x8-drafts7-tokens16", kind::SPECULATIVE),
        gc("speculative4x1", kind::SPECULATIVE),
    ];
    let exec_graphs = vec![
        exec("packed-proposal4x8-drafts7", 4, Some(7), false, true),
        exec("packed-verify4x8-drafts7-tokens16", 4, Some(7), true, true),
        exec("speculative4x1", 4, None, false, true),
    ];

    // Pure-TP (`include_width_one = false`) skips width-1 targets completely.
    let tp_targets = classify_packed_mask_targets(
        &graphs,
        &exec_graphs,
        layout,
        mask_capacity,
        7,
        false,
        false,
    )
    .unwrap();
    assert_eq!(tp_targets.len(), 2);

    // DP-EP (`include_width_one = true`) classifies `speculative4x1` as `WidthOne`.
    let targets =
        classify_packed_mask_targets(&graphs, &exec_graphs, layout, mask_capacity, 7, false, true)
            .unwrap();
    assert_eq!(targets.len(), 3);
    assert!(matches!(targets[2].kind, TargetKind::WidthOne { batch: 4 }));

    // A width-1 graph whose `exec.batch_capacity` disagrees with its logical name
    // must fail closed with a named mismatch rather than silently degrading later.
    let mut bad_w1_exec = exec_graphs.clone();
    bad_w1_exec[2].batch_capacity = 8;
    let err =
        classify_packed_mask_targets(&graphs, &bad_w1_exec, layout, mask_capacity, 7, false, true)
            .err()
            .expect("mismatched width-1 batch_capacity must fail closed")
            .to_string();
    assert!(
        err.contains("incompatible width-1 batch_capacity 8 (expected 4)"),
        "unexpected width-1 batch_capacity mismatch error: {err}"
    );

    let prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[1, IDS_PTR, layout.drafts_va],
        )],
        FULL,
    )
    .unwrap();
    let ver_roles = launch_roles(&full(), FULL).unwrap();
    let w1_roles = launch_roles(
        &[
            launch_with_grid(
                "_target_scores_kernel",
                4,
                &[1, 2, IDS_PTR, SLOTS, 0x7700, BASE, ENABLE, 8, 0x8800, SLOTS],
            ),
            launch_with_grid(
                "_target_scores_finish",
                4,
                &[
                    0x8800,
                    IDS_PTR,
                    SLOTS,
                    GENERATIONS,
                    LIVE_ROWS,
                    6,
                    7,
                    8,
                    0x7700,
                    ENABLE,
                ],
            ),
        ],
        FULL,
    )
    .unwrap();

    // 1. Happy path: DP-EP with full-vocab width-1 + proposal slot-mask re-staging.
    let mut accum = AttestationAccum::default();
    for (target, roles) in [
        (&targets[0], &prop_roles),
        (&targets[1], &ver_roles),
        (&targets[2], &w1_roles),
    ] {
        attest_target(
            &mut accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap();
    }
    assert!(accum.width_one_attested(true));
    assert!(!accum.width_one_attested(false));

    // 2. Non-fatal fail-closed when width-1 binds a different `slot_enable` pointer.
    let bad_w1_roles = launch_roles(
        &[
            launch_with_grid(
                "_target_scores_kernel",
                4,
                &[
                    1,
                    2,
                    IDS_PTR,
                    SLOTS,
                    0x7700,
                    BASE,
                    ENABLE + 8,
                    8,
                    0x8800,
                    SLOTS,
                ],
            ),
            launch_with_grid(
                "_target_scores_finish",
                4,
                &[
                    0x8800,
                    IDS_PTR,
                    SLOTS,
                    GENERATIONS,
                    LIVE_ROWS,
                    6,
                    7,
                    8,
                    0x7700,
                    ENABLE + 8,
                ],
            ),
        ],
        FULL,
    )
    .unwrap();
    let mut bad_enable = AttestationAccum::default();
    for (target, roles) in [
        (&targets[0], &prop_roles),
        (&targets[1], &ver_roles),
        (&targets[2], &bad_w1_roles),
    ] {
        attest_target(
            &mut bad_enable,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .expect("width-1 mismatch must remain non-fatal");
    }
    assert!(!bad_enable.width_one_attested(true));

    // 3. Fail-closed when `packed-proposal` omits `sampling_grammar_mask` input binding.
    let no_prop_mask_exec = vec![
        exec("packed-proposal4x8-drafts7", 4, Some(7), false, false),
        exec("packed-verify4x8-drafts7-tokens16", 4, Some(7), true, true),
        exec("speculative4x1", 4, None, false, true),
    ];
    let no_prop_targets = classify_packed_mask_targets(
        &graphs,
        &no_prop_mask_exec,
        layout,
        mask_capacity,
        7,
        false,
        true,
    )
    .unwrap();
    let mut no_prop_accum = AttestationAccum::default();
    for (target, roles) in [
        (&no_prop_targets[0], &prop_roles),
        (&no_prop_targets[1], &ver_roles),
        (&no_prop_targets[2], &w1_roles),
    ] {
        attest_target(
            &mut no_prop_accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap();
    }
    assert!(!no_prop_accum.width_one_attested(true));
}

#[test]
fn width_one_contract_accepts_null_candidates_and_reports_diagnostic_reasons() {
    use crate::contract_stage::kind;
    use ember_core::{ExecutionGraphRow, GraphContract, InputBindingRow};

    let mask_capacity = 8_273_920u64;
    let layout = Layout {
        batch: 64,
        depth: 7,
        width: 8,
        words: 4040,
        drafts_va: 0xd000,
        mask_va: MASK_PTR,
    };
    let gc = |name: &str, k: u64| GraphContract {
        name: name.into(),
        kind: k,
        state_rows_per_request: 1,
        draft_cursor_lag: Some(0),
        pending_token: None,
        inputs: Vec::new(),
    };
    let exec = |name: &str,
                batch: u64,
                drafts: Option<u64>,
                with_packed_mask: bool,
                with_slot_mask: bool| {
        let mut input_bindings = Vec::new();
        if with_packed_mask {
            input_bindings.push(InputBindingRow {
                buffer: MASK.into(),
                host_offset: 0,
                nbytes: mask_capacity,
            });
        }
        if with_slot_mask {
            input_bindings.push(InputBindingRow {
                buffer: "sampling_grammar_mask".into(),
                host_offset: 0,
                nbytes: 4040 * 4 * 64,
            });
        }
        let logical = ember_core::strip_narrow_graph_prefix(name).unwrap_or(name);
        let packed_token_capacity = SplitSpecGraph::from_name(logical)
            .map_or(batch * drafts.map_or(1, |d| d + 1), |s| {
                s.graph.packed as u64
            });
        ExecutionGraphRow {
            name: name.into(),
            kind: "speculative".into(),
            sampling_mode: "general".into(),
            batch_capacity: batch,
            token_capacity: batch * drafts.map_or(1, |d| d + 1),
            packed_token_capacity,
            prefill_capacity: 0,
            draft_tokens: drafts,
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings,
            tuned_bindings: Vec::new(),
        }
    };

    let graphs = vec![
        gc("packed-proposal4x8-drafts7", kind::SPECULATIVE),
        gc("packed-verify4x8-drafts7-tokens16", kind::SPECULATIVE),
        gc("speculative4x1", kind::SPECULATIVE),
        gc("speculative8x1", kind::SPECULATIVE),
    ];
    let exec_graphs = vec![
        exec("packed-proposal4x8-drafts7", 4, Some(7), false, true),
        exec("packed-verify4x8-drafts7-tokens16", 4, Some(7), true, true),
        exec("speculative4x1", 4, None, false, true),
        exec("speculative8x1", 8, None, false, true),
    ];
    let targets =
        classify_packed_mask_targets(&graphs, &exec_graphs, layout, mask_capacity, 7, false, true)
            .unwrap();
    assert_eq!(targets.len(), 4);

    let prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[1, IDS_PTR, layout.drafts_va],
        )],
        FULL,
    )
    .unwrap();
    let ver_roles = launch_roles(&full(), FULL).unwrap();

    // Helper building width-1 launch roles with explicit batch/Candidates/Base/Enable/Slots.
    let mk_w1 =
        |batch: u64, score_ids: u64, finish_ids: u64, slots: u64, base: u64, enable: u64| {
            launch_roles(
                &[
                    launch_with_grid(
                        "_target_scores_kernel",
                        batch,
                        &[
                            1, 2, score_ids, slots, 0x7700, base, enable, 8, 0x8800, slots,
                        ],
                    ),
                    launch_with_grid(
                        "_target_scores_finish",
                        batch,
                        &[
                            0x8800,
                            finish_ids,
                            slots,
                            GENERATIONS,
                            LIVE_ROWS,
                            6,
                            7,
                            8,
                            0x7700,
                            enable,
                        ],
                    ),
                ],
                FULL,
            )
            .unwrap()
        };

    // 1. Real PyTorch width-1 export: `torch.zeros((B, 0), int64)` gives `Candidates = 0x0`
    // in both `_target_scores_kernel` arg 2 and `_target_scores_finish` arg 1.
    let null_w1_4 = mk_w1(4, 0, 0, SLOTS, BASE, ENABLE);
    let null_w1_8 = mk_w1(8, 0, 0, SLOTS, BASE, ENABLE);
    let mut accum = AttestationAccum::default();
    for (target, roles) in [
        (&targets[0], &prop_roles),
        (&targets[1], &ver_roles),
        (&targets[2], &null_w1_4),
        (&targets[3], &null_w1_8),
    ] {
        attest_target(
            &mut accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap();
    }
    assert_eq!(
        accum.width_one_outcome(true),
        WidthOneAttestation {
            attested: true,
            reason: None,
        }
    );
    assert_eq!(
        accum.width_one_outcome(false),
        WidthOneAttestation {
            attested: false,
            reason: Some("non-dp-ep".to_string()),
        }
    );

    // 2. Mismatched `Candidates` (0 vs non-zero) still fails closed with diagnostic reason.
    let mismatched_ids_w1 = mk_w1(4, 0, IDS_PTR, SLOTS, BASE, ENABLE);
    let mut mismatch_accum = AttestationAccum::default();
    for (target, roles) in [
        (&targets[0], &prop_roles),
        (&targets[1], &ver_roles),
        (&targets[2], &mismatched_ids_w1),
        (&targets[3], &null_w1_8),
    ] {
        attest_target(
            &mut mismatch_accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .expect("width-1 mismatch must remain non-fatal");
    }
    let outcome = mismatch_accum.width_one_outcome(true);
    assert!(!outcome.attested);
    let reason = outcome.reason.expect("diagnostic reason");
    assert!(
        reason.contains("speculative4x1") && reason.contains("disagree"),
        "unexpected reason: {reason}"
    );

    // 3. Zero active pointer (`enable = 0`, `base = 0`, `slots = 0`) STILL fails closed!
    for (label, bad_w1) in [
        ("enable=0", mk_w1(4, 0, 0, SLOTS, BASE, 0)),
        ("base=0", mk_w1(4, 0, 0, SLOTS, 0, ENABLE)),
        ("slots=0", mk_w1(4, 0, 0, 0, BASE, ENABLE)),
    ] {
        let mut z_accum = AttestationAccum::default();
        for (target, roles) in [
            (&targets[0], &prop_roles),
            (&targets[1], &ver_roles),
            (&targets[2], &bad_w1),
            (&targets[3], &null_w1_8),
        ] {
            attest_target(
                &mut z_accum,
                target,
                roles,
                FULL,
                layout,
                (layout.words as u64) * 32,
                SLOTS,
                0x2100,
                BASE,
                0x3100,
                0x4100,
            )
            .expect("width-1 zero active pointer must remain non-fatal");
        }
        let outcome = z_accum.width_one_outcome(true);
        assert!(!outcome.attested, "{label} must fail closed");
        let reason = outcome.reason.expect("diagnostic reason");
        assert!(
            reason.contains("speculative4x1"),
            "{label} reason should name failing graph: {reason}"
        );
    }

    // 4. Conflicting `state.grammar_enabled` across `speculative4x1` and `speculative8x1`.
    let alt_enable_w1 = mk_w1(8, 0, 0, SLOTS, BASE, ENABLE + 8);
    let mut conflict_accum = AttestationAccum::default();
    for (target, roles) in [
        (&targets[0], &prop_roles),
        (&targets[1], &ver_roles),
        (&targets[2], &null_w1_4),
        (&targets[3], &alt_enable_w1),
    ] {
        attest_target(
            &mut conflict_accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap();
    }
    let conflict_out = conflict_accum.width_one_outcome(true);
    assert!(!conflict_out.attested);
    assert!(
        conflict_out
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("disagree on state.grammar_enabled")),
        "unexpected reason: {:?}",
        conflict_out.reason
    );

    // 5. Missing `sampling_grammar_mask` on `packed-proposal` reports the proposal graph name.
    let no_prop_mask_exec = vec![
        exec("packed-proposal4x8-drafts7", 4, Some(7), false, false),
        exec("packed-verify4x8-drafts7-tokens16", 4, Some(7), true, true),
        exec("speculative4x1", 4, None, false, true),
    ];
    let no_prop_targets = classify_packed_mask_targets(
        &graphs[..3],
        &no_prop_mask_exec,
        layout,
        mask_capacity,
        7,
        false,
        true,
    )
    .unwrap();
    let mut no_prop_accum = AttestationAccum::default();
    for (target, roles) in [
        (&no_prop_targets[0], &prop_roles),
        (&no_prop_targets[1], &ver_roles),
        (&no_prop_targets[2], &null_w1_4),
    ] {
        attest_target(
            &mut no_prop_accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap();
    }
    let no_prop_out = no_prop_accum.width_one_outcome(true);
    assert!(!no_prop_out.attested);
    assert!(no_prop_out.reason.as_deref().is_some_and(|r| {
        r.contains("packed-proposal4x8-drafts7") && r.contains("sampling_grammar_mask")
    }));

    // 6. No `speculative*x1` graphs at all reports explicit reason.
    let no_w1_targets = classify_packed_mask_targets(
        &graphs[..2],
        &exec_graphs[..2],
        layout,
        mask_capacity,
        7,
        false,
        true,
    )
    .unwrap();
    let mut no_w1_accum = AttestationAccum::default();
    for (target, roles) in [
        (&no_w1_targets[0], &prop_roles),
        (&no_w1_targets[1], &ver_roles),
    ] {
        attest_target(
            &mut no_w1_accum,
            target,
            roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap();
    }
    let no_w1_out = no_w1_accum.width_one_outcome(true);
    assert!(!no_w1_out.attested);
    assert!(
        no_w1_out
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("no wide speculative*x1 graphs")),
        "unexpected reason: {:?}",
        no_w1_out.reason
    );
}

const EXPORT2_GEOM: DenseVerifyGeometry = DenseVerifyGeometry {
    batch: 256,
    depth: 5,
    width: 6,
    packed: 1536,
    words: 4040,
    vocab: 129_280,
};

fn full_chunked_pair(
    geom: DenseVerifyGeometry,
    row_offset: u64,
    chunk_rows: u64,
    block_max: u64,
) -> (Node, Node) {
    let grid_x = chunk_rows * geom.width;
    let cand_ptr = IDS_PTR + row_offset * geom.depth * 8;
    let slot_ptr = SLOTS + row_offset * 4;
    let mask_ptr = MASK_PTR + row_offset * geom.width * geom.words * 4;
    let limits_ptr = TOKEN_LIMITS + row_offset * 4;
    let score = launch_with_grid(
        "_target_scores_kernel",
        grid_x,
        &[
            11, 12, cand_ptr, slot_ptr, PARAMS, BASE, ENABLE, 13, block_max, mask_ptr,
        ],
    );
    let finish = launch_with_grid(
        "_target_scores_finish",
        grid_x,
        &[
            block_max,
            cand_ptr,
            SLOTS, // full un-offset Slots for global duplicate-slot & generation checks
            GENERATIONS,
            LIVE_ROWS,
            16,
            17,
            18,
            PARAMS,
            ENABLE,
            SLOTS,
            limits_ptr,
            19,
            20,
            21,
            22,
            geom.depth,
        ],
    );
    (score, finish)
}

fn full_chunked(
    geom: DenseVerifyGeometry,
    chunk_rows_list: &[u64],
    reuse_block_max: bool,
) -> Vec<Node> {
    let mut nodes = Vec::with_capacity(chunk_rows_list.len() * 2);
    let mut row_offset = 0u64;
    for (idx, &chunk_rows) in chunk_rows_list.iter().enumerate() {
        let bm = if reuse_block_max {
            BLOCK_MAX
        } else {
            BLOCK_MAX + (idx as u64) * 0x100
        };
        let (score, finish) = full_chunked_pair(geom, row_offset, chunk_rows, bm);
        nodes.push(score);
        nodes.push(finish);
        row_offset += chunk_rows;
    }
    nodes
}

#[test]
fn chunked_dense_full_vocab_attests_export2_and_additional_geometries() {
    use ember_core::manifest::{
        CudaContext, Device, Directory, ExecutionGraphRow, Footer, GraphRow, InputBindingRow,
        Reservation,
    };
    use ember_core::rank::schedule::RankSchedule;
    use ember_core::rank::{LowerContext, LowerPlan, RankGraph};
    use ember_core::GraphContract;

    let catalog: Vec<_> = SYMBOLS
        .iter()
        .map(|&function| CatalogRow {
            module: "capture".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        })
        .collect();
    let role_map = build_catalog_role_map(&catalog);

    // 1. Export 2 exact shape: packed-verify256x6-drafts5-tokens1536 (cb=64 -> 4 chunks),
    // with both reused (PyTorch caching allocator) and distinct BlockMax buffers.
    for reuse_block_max in [true, false] {
        let nodes = full_chunked(EXPORT2_GEOM, &[64, 64, 64, 64], reuse_block_max);
        assert_eq!(
            verify_with_geom(&nodes, FULL, EXPORT2_GEOM).unwrap(),
            (IDS_PTR, ENABLE)
        );
        // Streaming protobuf wire scanner matches Graph::parse extraction bit-for-bit.
        let graph = Graph {
            records: nodes.iter().cloned().map(Record::Node).collect(),
        };
        let blob = graph.encode();
        let graph_roles = extract_launch_roles(&graph, &role_map);
        let blob_roles = extract_roles_from_blob(&blob, &role_map).unwrap();
        assert_eq!(blob_roles, graph_roles);
        assert_eq!(
            verify_bindings(
                &blob_roles,
                "packed-verify256x6-drafts5-tokens1536",
                FULL,
                SLOTS,
                BASE,
                MASK_PTR,
                EXPORT2_GEOM,
            )
            .unwrap(),
            (IDS_PTR, ENABLE)
        );
    }

    // 2. Permuted protobuf node serialization order (e.g. arbitrary cuGraphGetNodes order)
    // still pairs each chunk's score and finish cleanly.
    let ordered = full_chunked(EXPORT2_GEOM, &[64, 64, 64, 64], false);
    let permuted = vec![
        ordered[4].clone(), // score chunk 2
        ordered[1].clone(), // finish chunk 0
        ordered[6].clone(), // score chunk 3
        ordered[5].clone(), // finish chunk 2
        ordered[0].clone(), // score chunk 0
        ordered[7].clone(), // finish chunk 3
        ordered[2].clone(), // score chunk 1
        ordered[3].clone(), // finish chunk 1
    ];
    assert_eq!(
        verify_with_geom(&permuted, FULL, EXPORT2_GEOM).unwrap(),
        (IDS_PTR, ENABLE)
    );

    // 3. DP-EP rank-private `LowerPlan::extract_selected_nodes` -> `extract_selected_roles`
    // path attests Export 2's 4-chunk graph identically.
    let exp2_nodes = full_chunked(EXPORT2_GEOM, &[64, 64, 64, 64], true);
    let exp2_graph = Graph {
        records: exp2_nodes.into_iter().map(Record::Node).collect(),
    };
    let (n_nodes, n_edges, n_binds, n_metas) = exp2_graph.counts();
    let exp2_blob = exp2_graph.encode();
    let target_dir = Directory {
        magic: Vec::new(),
        reservations: vec![Reservation {
            base: 0x1000,
            size: 0x1_0000_0000,
        }],
        scheduler: None,
        context: CudaContext::default(),
        devices: vec![Device {
            name: "arena".into(),
            size: 0x1_0000_0000,
            size2: 0,
            storage: String::new(),
            extents: Vec::new(),
            va: 0x1000,
            memory: Memory::Device,
            relocations: 0,
        }],
        modules: Vec::new(),
        catalog: catalog.clone(),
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
    };
    let rank0_dir = Directory {
        devices: Vec::new(),
        reservations: Vec::new(),
        ..target_dir.clone()
    };
    let schedule = RankSchedule {
        rank: 0,
        steps: Vec::new(),
    };
    let lower_ctx = LowerContext::new(0, &target_dir, &rank0_dir, &schedule, &[]);
    let plan = LowerPlan::new(&lower_ctx).unwrap();
    let selected_catalog: Vec<bool> = role_map.iter().map(|&r| r != NO_ROLE).collect();
    let rg = RankGraph {
        rank: 0,
        name: "packed-verify256x6-drafts5-tokens1536".into(),
        row: GraphRow {
            name: "packed-verify256x6-drafts5-tokens1536".into(),
            kind: 0,
            flags: None,
            file: "packed-verify256x6-drafts5-tokens1536.bin".into(),
            non_edge_records: (n_nodes + n_binds + n_metas) as u64,
            edge_records: n_edges as u64,
            kernel_ids: Vec::new(),
        },
        binding: None,
        bytes: exp2_blob,
    };
    let extracted =
        extract_rank_private_roles_with_plan(&plan, &[rg], &selected_catalog, &role_map, 1);
    let rank_roles = extracted.into_iter().next().unwrap().unwrap();
    assert_eq!(
        verify_bindings(
            &rank_roles,
            "packed-verify256x6-drafts5-tokens1536",
            FULL,
            SLOTS,
            BASE,
            MASK_PTR,
            EXPORT2_GEOM,
        )
        .unwrap(),
        (IDS_PTR, ENABLE)
    );

    // 4. End-to-end `classify_packed_mask_targets` + `attest_target` + `check_full_draft_storage`
    // for Export 2 proposal/verify pair.
    let mask_capacity = 256u64 * 6 * 4040 * 4;
    let layout = Layout {
        drafts_va: 0x2000_0000,
        mask_va: MASK_PTR,
        batch: 256,
        depth: 5,
        width: 6,
        words: 4040,
    };
    let graphs = vec![
        GraphContract {
            name: "packed-proposal256x6-drafts5".into(),
            kind: kind::SPECULATIVE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
        GraphContract {
            name: "packed-verify256x6-drafts5-tokens1536".into(),
            kind: kind::SPECULATIVE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
    ];
    let exec_graphs = vec![
        ExecutionGraphRow {
            name: "packed-proposal256x6-drafts5".into(),
            kind: "speculative".into(),
            sampling_mode: "general".into(),
            batch_capacity: 256,
            token_capacity: 256,
            packed_token_capacity: 256,
            prefill_capacity: 0,
            draft_tokens: Some(5),
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        },
        ExecutionGraphRow {
            name: "packed-verify256x6-drafts5-tokens1536".into(),
            kind: "speculative".into(),
            sampling_mode: "general".into(),
            batch_capacity: 256,
            token_capacity: 1536,
            packed_token_capacity: 1536,
            prefill_capacity: 0,
            draft_tokens: Some(5),
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![InputBindingRow {
                buffer: MASK.into(),
                host_offset: 0,
                nbytes: mask_capacity,
            }],
            tuned_bindings: Vec::new(),
        },
    ];
    let targets =
        classify_packed_mask_targets(&graphs, &exec_graphs, layout, mask_capacity, 5, false, true)
            .unwrap();
    let prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[1, IDS_PTR, layout.drafts_va],
        )],
        FULL,
    )
    .unwrap();
    let mut accum = AttestationAccum::default();
    attest_target(
        &mut accum,
        &targets[0],
        &prop_roles,
        FULL,
        layout,
        (layout.words as u64) * 32,
        SLOTS,
        0x2100,
        BASE,
        0x3100,
        0x4100,
    )
    .unwrap();
    attest_target(
        &mut accum,
        &targets[1],
        &rank_roles,
        FULL,
        layout,
        (layout.words as u64) * 32,
        SLOTS,
        0x2100,
        BASE,
        0x3100,
        0x4100,
    )
    .unwrap();
    assert_eq!(accum.wide_proposals, BTreeSet::from([256]));
    assert_eq!(accum.wide_verifiers, BTreeSet::from([256]));
    assert_eq!(accum.wide_device_drafts, Some(IDS_PTR));
    assert_eq!(accum.slot_enable, Some(ENABLE));

    // 5. Additional chunked dense geometries (128x6 cb=32, 64x6 cb=32, 256x8 cb=64, uneven tail).
    for (geom, chunks) in [
        (
            DenseVerifyGeometry {
                batch: 128,
                depth: 5,
                width: 6,
                packed: 768,
                words: 4040,
                vocab: 129_280,
            },
            &[32u64, 32, 32, 32][..],
        ),
        (
            DenseVerifyGeometry {
                batch: 64,
                depth: 5,
                width: 6,
                packed: 384,
                words: 4040,
                vocab: 129_280,
            },
            &[32u64, 32][..],
        ),
        (
            DenseVerifyGeometry {
                batch: 256,
                depth: 7,
                width: 8,
                packed: 2048,
                words: 4040,
                vocab: 129_280,
            },
            &[64u64, 64, 64, 64][..],
        ),
        (
            DenseVerifyGeometry {
                batch: 96,
                depth: 5,
                width: 6,
                packed: 576,
                words: 4040,
                vocab: 129_280,
            },
            &[64u64, 32][..],
        ),
    ] {
        let nodes = full_chunked(geom, chunks, true);
        assert_eq!(
            verify_with_geom(&nodes, FULL, geom).unwrap(),
            (IDS_PTR, ENABLE)
        );
    }
}

#[test]
fn chunked_dense_full_vocab_fails_closed_on_coverage_offset_mix_and_regime_violations() {
    let base_nodes = full_chunked(EXPORT2_GEOM, &[64, 64, 64, 64], false);

    // 1. Missing tail chunk (only covers 192 of 256 rows).
    assert!(verify_with_geom(&base_nodes[..6], FULL, EXPORT2_GEOM).is_err());

    // 2. Overrun past graph_batch (5 chunks covering 320 rows for batch=256).
    let mut overrun = base_nodes.clone();
    let (extra_s, extra_f) = full_chunked_pair(EXPORT2_GEOM, 256, 64, BLOCK_MAX + 0x400);
    overrun.push(extra_s);
    overrun.push(extra_f);
    assert!(verify_with_geom(&overrun, FULL, EXPORT2_GEOM).is_err());

    // 3. Non-zero starting row offset ([64, 128, 192, 256]).
    let shifted = (1..=4u64)
        .flat_map(|k| {
            let (s, f) = full_chunked_pair(EXPORT2_GEOM, k * 64, 64, BLOCK_MAX + k * 0x100);
            [s, f]
        })
        .collect::<Vec<_>>();
    assert!(verify_with_geom(&shifted, FULL, EXPORT2_GEOM).is_err());

    // 4. Gap between chunks (each chunk only covers 32 rows via grid_x, leaving holes).
    let mut gapped = base_nodes.clone();
    for node in &mut gapped {
        node.grid[0] = 32 * EXPORT2_GEOM.width;
    }
    assert!(verify_with_geom(&gapped, FULL, EXPORT2_GEOM).is_err());

    // 5. Duplicate / overlapping chunks (both chunked duplicate and doubled single-chunk).
    let mut dup_chunk = base_nodes.clone();
    dup_chunk[2] = base_nodes[0].clone();
    dup_chunk[3] = base_nodes[1].clone();
    assert!(verify_with_geom(&dup_chunk, FULL, EXPORT2_GEOM).is_err());

    let single = full();
    let doubled_single = vec![
        single[0].clone(),
        single[1].clone(),
        single[0].clone(),
        single[1].clone(),
    ];
    assert!(verify(&doubled_single, FULL).is_err());

    // 6. Mismatched score vs finish launch counts.
    assert!(verify_with_geom(&base_nodes[..7], FULL, EXPORT2_GEOM).is_err());
    let mut missing_score = base_nodes.clone();
    missing_score.remove(4);
    assert!(verify_with_geom(&missing_score, FULL, EXPORT2_GEOM).is_err());

    // 7. Launch grid violations (score/finish mismatch, zero grid, non-multiple of width).
    for (label, mutate) in [
        (
            "grid_mismatch",
            Box::new(|n: &mut Vec<Node>| n[3].grid[0] = 32 * EXPORT2_GEOM.width)
                as Box<dyn Fn(&mut Vec<Node>)>,
        ),
        (
            "grid_zero",
            Box::new(|n: &mut Vec<Node>| {
                n[2].grid[0] = 0;
                n[3].grid[0] = 0;
            }),
        ),
        (
            "grid_not_multiple_of_width",
            Box::new(|n: &mut Vec<Node>| {
                n[2].grid[0] = 64 * EXPORT2_GEOM.width - 1;
                n[3].grid[0] = 64 * EXPORT2_GEOM.width - 1;
            }),
        ),
    ] {
        let mut bad = base_nodes.clone();
        mutate(&mut bad);
        assert!(
            verify_with_geom(&bad, FULL, EXPORT2_GEOM).is_err(),
            "{label} must fail closed"
        );
    }

    // 8. Unaligned or below-base `Slots` pointer offset on chunk 1.
    for bad_slots in [SLOTS - 4, SLOTS + 2, SLOTS + 64 * 4 + 2] {
        let mut bad = base_nodes.clone();
        bad[2].args[3] = bad_slots.to_le_bytes().to_vec();
        assert!(verify_with_geom(&bad, FULL, EXPORT2_GEOM).is_err());
    }

    // 9. Per-chunk pointer tampering on chunk 1 (score = index 2, finish = index 3).
    let mask_row_bytes = EXPORT2_GEOM.width * EXPORT2_GEOM.words * 4;
    for (label, node_idx, arg_idx, replacement) in [
        ("score_unoffset_candidates", 2, 2, IDS_PTR),
        ("score_wrong_params", 2, 4, PARAMS + 8),
        (
            "score_mistakenly_offset_base",
            2,
            5,
            BASE + 64 * EXPORT2_GEOM.words * 4,
        ),
        ("score_wrong_enable", 2, 6, ENABLE + 8),
        ("score_unoffset_packed_mask", 2, 9, MASK_PTR),
        ("score_dummy_slots_packed_mask", 2, 9, SLOTS + 64 * 4),
        (
            "score_wrong_stride_packed_mask",
            2,
            9,
            MASK_PTR + mask_row_bytes,
        ),
        ("finish_mismatched_block_max", 3, 0, BLOCK_MAX + 0x999),
        ("finish_unoffset_candidates", 3, 1, IDS_PTR),
        ("finish_mistakenly_sliced_slots", 3, 2, SLOTS + 64 * 4),
        ("finish_wrong_generations", 3, 3, GENERATIONS + 64 * 8),
        ("finish_wrong_live_rows", 3, 4, SLOTS),
        ("finish_wrong_params", 3, 8, PARAMS + 8),
        ("finish_wrong_enable", 3, 9, ENABLE + 8),
        ("finish_unoffset_token_limits", 3, 11, TOKEN_LIMITS),
        (
            "finish_wrong_offset_token_limits",
            3,
            11,
            TOKEN_LIMITS + 32 * 4,
        ),
        ("finish_null_token_limits", 3, 11, 0),
    ] {
        let mut bad = base_nodes.clone();
        bad[node_idx].args[arg_idx] = replacement.to_le_bytes().to_vec();
        assert!(
            verify_with_geom(&bad, FULL, EXPORT2_GEOM).is_err(),
            "{label} must fail closed"
        );
    }

    // Truncated finish arg list missing TokenLimits (arg 11) on chunked launch fails closed.
    let mut short_finish = base_nodes.clone();
    short_finish[3].args.truncate(10);
    assert!(verify_with_geom(&short_finish, FULL, EXPORT2_GEOM).is_err());

    // 10. Mixing chunked dense launches with compact kernels fails closed.
    let compact = full_compact();
    for extra in [&compact[0], &compact[1]] {
        let mut mixed = base_nodes.clone();
        mixed.push(extra.clone());
        assert!(verify_with_geom(&mixed, FULL, EXPORT2_GEOM)
            .unwrap_err()
            .to_string()
            .contains("mixes dense and compact"));
    }

    // 11. Chunked dense launches are rejected under VocabRegime::Vp.
    let mut vp_plus_chunked = vp();
    vp_plus_chunked.extend(base_nodes.iter().cloned());
    assert!(
        verify_with_geom(&vp_plus_chunked, VocabRegime::Vp, EXPORT2_GEOM)
            .unwrap_err()
            .to_string()
            .contains("incompatible with the verifier regime")
    );

    // 12. Exceeding MAX_DENSE_CHUNKS caps memory as TooMany identically across
    // Graph::parse and streaming extract_roles_from_blob, failing closed with a
    // cap-specific message distinct from generic ambiguity.
    let catalog: Vec<_> = SYMBOLS
        .iter()
        .map(|&function| CatalogRow {
            module: "capture".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        })
        .collect();
    let role_map = build_catalog_role_map(&catalog);
    let score_node = base_nodes[0].clone();
    let overflow_graph = Graph {
        records: (0..=MAX_DENSE_CHUNKS)
            .map(|_| Record::Node(score_node.clone()))
            .collect(),
    };
    let g_roles = extract_launch_roles(&overflow_graph, &role_map);
    let b_roles = extract_roles_from_blob(&overflow_graph.encode(), &role_map).unwrap();
    assert_eq!(g_roles, b_roles);
    assert!(matches!(
        g_roles.slots[ROLE_TARGET_SCORES],
        RoleMatch::TooMany
    ));
    let overflow_err = verify_bindings(
        &g_roles,
        "overflow",
        FULL,
        SLOTS,
        BASE,
        MASK_PTR,
        EXPORT2_GEOM,
    )
    .unwrap_err()
    .to_string();
    assert!(
        overflow_err.contains("too many _target_scores_kernel launches (exceeds cap of 4096)")
            && !overflow_err.contains("ambiguous"),
        "unexpected overflow error: {overflow_err}"
    );
}

#[test]
fn chunked_width_one_full_vocab_attests_and_fails_closed() {
    let mk_w1_chunk = |row_offset: u64,
                       chunk_rows: u64,
                       score_ids: u64,
                       finish_ids: u64,
                       block_max: u64|
     -> (Node, Node) {
        let slot_ptr = SLOTS + row_offset * 4;
        let limits_ptr = TOKEN_LIMITS + row_offset * 4;
        (
            launch_with_grid(
                "_target_scores_kernel",
                chunk_rows,
                &[
                    1, 2, score_ids, slot_ptr, PARAMS, BASE, ENABLE, 8, block_max, slot_ptr,
                ],
            ),
            launch_with_grid(
                "_target_scores_finish",
                chunk_rows,
                &[
                    block_max,
                    finish_ids,
                    SLOTS,
                    GENERATIONS,
                    LIVE_ROWS,
                    6,
                    7,
                    8,
                    PARAMS,
                    ENABLE,
                    SLOTS,
                    limits_ptr,
                ],
            ),
        )
    };

    // 1. Happy path: speculative512x1 split into two 256-row chunks (null Candidates on both,
    // and also with chunk 1 non-zero empty-slice offset agreeing between score & finish).
    for (c1_ids, reuse_bm) in [(0u64, true), (0x800u64, false)] {
        let (s0, f0) = mk_w1_chunk(0, 256, 0, 0, BLOCK_MAX);
        let (s1, f1) = mk_w1_chunk(
            256,
            256,
            c1_ids,
            c1_ids,
            if reuse_bm {
                BLOCK_MAX
            } else {
                BLOCK_MAX + 0x100
            },
        );
        let roles = launch_roles(&[s1, f0, s0, f1], FULL).unwrap();
        assert_eq!(
            verify_width_one_full_bindings(
                &roles,
                "speculative512x1",
                SLOTS,
                BASE,
                GENERATIONS,
                LIVE_ROWS,
                512,
            )
            .unwrap(),
            ENABLE
        );
    }

    // 2. Fail-closed on missing coverage, sliced finish Slots, un-offset TokenLimits,
    // mismatched Candidates/BlockMax/enable/grid.
    let (s0, f0) = mk_w1_chunk(0, 256, 0, 0, BLOCK_MAX);
    let (s1, f1) = mk_w1_chunk(256, 256, 0, 0, BLOCK_MAX + 0x100);
    let base_w1 = vec![s0, f0, s1, f1];

    // Coverage shortfall (expects 1024, only has 512).
    assert!(verify_width_one_full_bindings(
        &launch_roles(&base_w1, FULL).unwrap(),
        "speculative1024x1",
        SLOTS,
        BASE,
        GENERATIONS,
        LIVE_ROWS,
        1024,
    )
    .is_err());

    for (label, node_idx, arg_idx, val) in [
        ("sliced_finish_slots", 3, 2, SLOTS + 256 * 4),
        ("unoffset_token_limits", 3, 11, TOKEN_LIMITS),
        ("mismatched_candidates", 3, 1, IDS_PTR),
        ("mismatched_block_max", 3, 0, BLOCK_MAX + 0x999),
        ("mismatched_enable", 2, 6, ENABLE + 8),
        ("offset_base", 2, 5, BASE + 256 * 4),
    ] {
        let mut bad = base_w1.clone();
        bad[node_idx].args[arg_idx] = val.to_le_bytes().to_vec();
        assert!(
            verify_width_one_full_bindings(
                &launch_roles(&bad, FULL).unwrap(),
                "speculative512x1",
                SLOTS,
                BASE,
                GENERATIONS,
                LIVE_ROWS,
                512,
            )
            .is_err(),
            "{label} must fail closed"
        );
    }

    let mut bad_grid = base_w1;
    bad_grid[3].grid[0] = 128;
    assert!(verify_width_one_full_bindings(
        &launch_roles(&bad_grid, FULL).unwrap(),
        "speculative512x1",
        SLOTS,
        BASE,
        GENERATIONS,
        LIVE_ROWS,
        512,
    )
    .is_err());
}

#[test]
fn single_chunk_dense_and_width_one_enforce_exact_geometry_grid_x() {
    // Dense K=1 (4x8, tokens 16 => expected dense grid_x = 32): equal-but-wrong
    // grid_x — including grid_x == packed (16) on batch > 1 — fails closed.
    for bad_grid_x in [0u64, 8, 16, 64] {
        let mut nodes = full();
        nodes[0].grid[0] = bad_grid_x;
        nodes[1].grid[0] = bad_grid_x;
        let err = verify(&nodes, FULL).unwrap_err().to_string();
        assert!(
            err.contains("disagrees with expected 32 (4x8, tokens 16)"),
            "grid_x={bad_grid_x} unexpected err: {err}"
        );
    }
    // Mismatched score vs finish grid_x still fails closed.
    let mut mismatch_dense = full();
    mismatch_dense[1].grid[0] = 16;
    assert!(verify(&mismatch_dense, FULL).is_err());

    // Width-1 K=1 (speculative4x1 => expected grid_x = 4): equal-but-wrong grid_x fails closed.
    let mk_w1 = |grid_x: u64| {
        launch_roles(
            &[
                launch_with_grid(
                    "_target_scores_kernel",
                    grid_x,
                    &[1, 2, 0, SLOTS, PARAMS, BASE, ENABLE, 8, BLOCK_MAX, SLOTS],
                ),
                launch_with_grid(
                    "_target_scores_finish",
                    grid_x,
                    &[
                        BLOCK_MAX,
                        0,
                        SLOTS,
                        GENERATIONS,
                        LIVE_ROWS,
                        6,
                        7,
                        8,
                        PARAMS,
                        ENABLE,
                    ],
                ),
            ],
            FULL,
        )
        .unwrap()
    };
    assert_eq!(
        verify_width_one_full_bindings(
            &mk_w1(4),
            "speculative4x1",
            SLOTS,
            BASE,
            GENERATIONS,
            LIVE_ROWS,
            4,
        )
        .unwrap(),
        ENABLE
    );
    for bad_grid_x in [0u64, 1, 8, 32] {
        let err = verify_width_one_full_bindings(
            &mk_w1(bad_grid_x),
            "speculative4x1",
            SLOTS,
            BASE,
            GENERATIONS,
            LIVE_ROWS,
            4,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("disagrees with batch 4"),
            "width-1 grid_x={bad_grid_x} unexpected err: {err}"
        );
    }
}

#[test]
fn check_slot_ids_plane_accepts_int32_uint32_and_padded_capacity_and_rejects_invalid() {
    let mk = |dtype: &str, shape: Vec<u64>, layout: Vec<u64>, capacity: u64| SchedulerBuffer {
        name: "row_slot_ids".into(),
        dtype: dtype.into(),
        shape,
        layout,
        capacity,
        backing: ember_core::manifest::Backing::Device {
            device: "device-001".into(),
            offset: 0,
        },
    };

    check_slot_ids_plane(&mk("int32", vec![64], vec![1], 256), 64).unwrap();
    check_slot_ids_plane(&mk("uint32", vec![64], vec![1], 256), 64).unwrap();
    // Padded capacity (>= slots_capacity * 4) is tolerated.
    check_slot_ids_plane(&mk("uint32", vec![64], vec![1], 512), 64).unwrap();

    // Reject wrong dtype, undersized capacity, non-contiguous stride, wrong shape, empty shape.
    assert!(check_slot_ids_plane(&mk("int64", vec![64], vec![1], 512), 64).is_err());
    assert!(check_slot_ids_plane(&mk("int32", vec![64], vec![1], 252), 64).is_err());
    assert!(check_slot_ids_plane(&mk("int32", vec![64], vec![2], 512), 64).is_err());
    assert!(check_slot_ids_plane(&mk("int32", vec![32], vec![1], 256), 64).is_err());
    assert!(check_slot_ids_plane(&mk("int32", vec![64, 1], vec![1, 1], 256), 64).is_err());
    assert!(check_slot_ids_plane(&mk("int32", vec![0], vec![1], 0), 0).is_err());
}

#[test]
fn single_row_narrowed_dense_full_vocab_attests_1214_and_fails_closed() {
    use ember_core::manifest::{
        CudaContext, Device, Directory, ExecutionGraphRow, Footer, GraphRow, InputBindingRow,
        Reservation,
    };
    use ember_core::rank::schedule::RankSchedule;
    use ember_core::rank::{LowerContext, LowerPlan, RankGraph};
    use ember_core::GraphContract;

    let catalog: Vec<_> = SYMBOLS
        .iter()
        .map(|&function| CatalogRow {
            module: "capture".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        })
        .collect();
    let role_map = build_catalog_role_map(&catalog);
    let selected_catalog: Vec<bool> = role_map.iter().map(|&r| r != NO_ROLE).collect();

    let target_dir = Directory {
        magic: Vec::new(),
        reservations: vec![Reservation {
            base: 0x1000,
            size: 0x1_0000_0000,
        }],
        scheduler: None,
        context: CudaContext::default(),
        devices: vec![Device {
            name: "arena".into(),
            size: 0x1_0000_0000,
            size2: 0,
            storage: String::new(),
            extents: Vec::new(),
            va: 0x1000,
            memory: Memory::Device,
            relocations: 0,
        }],
        modules: Vec::new(),
        catalog: catalog.clone(),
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
    };
    let rank0_dir = Directory {
        devices: Vec::new(),
        reservations: Vec::new(),
        ..target_dir.clone()
    };
    let schedule = RankSchedule {
        rank: 1,
        steps: Vec::new(),
    };
    let lower_ctx = LowerContext::new(1, &target_dir, &rank0_dir, &schedule, &[]);
    let plan = LowerPlan::new(&lower_ctx).unwrap();

    // 1. Exact 1214 C1024 single-row split verifier family:
    // `packed-verify1x6-drafts5-tokens{2,3,4,5,6}` (`bootstrap.py:1435-1457`).
    // Non-saturated rungs narrow `eff_width = packed` (`grid_x == packed`) while
    // saturated `tokens6` (and full-width DFly2 captures) launch `grid_x == 6`.
    for packed in 2u64..=6 {
        let name = format!("packed-verify1x6-drafts5-tokens{packed}");
        let geom = DenseVerifyGeometry {
            batch: 1,
            depth: 5,
            width: 6,
            packed,
            words: 4040,
            vocab: 129_280,
        };
        let allowed_grids: &[u64] = if packed < 6 { &[packed, 6] } else { &[6] };
        for &grid_x in allowed_grids {
            let nodes = full_with_grid(grid_x);
            let graph = Graph {
                records: nodes.iter().cloned().map(Record::Node).collect(),
            };
            let blob = graph.encode();
            let (n_nodes, n_edges, n_binds, n_metas) = graph.counts();

            // Path A: Graph::parse -> extract_launch_roles.
            let graph_roles = extract_launch_roles(&graph, &role_map);
            assert_eq!(
                verify_bindings(&graph_roles, &name, FULL, SLOTS, BASE, MASK_PTR, geom).unwrap(),
                (IDS_PTR, ENABLE),
                "{name} grid_x={grid_x} (Graph::parse)"
            );
            // Path B: streaming protobuf wire scanner.
            let blob_roles = extract_roles_from_blob(&blob, &role_map).unwrap();
            assert_eq!(blob_roles, graph_roles);
            assert_eq!(
                verify_bindings(&blob_roles, &name, FULL, SLOTS, BASE, MASK_PTR, geom).unwrap(),
                (IDS_PTR, ENABLE),
                "{name} grid_x={grid_x} (streaming)"
            );
            // Path C: DP-EP rank-private LowerPlan extraction (matches rank 1 boot path).
            let rg = RankGraph {
                rank: 1,
                name: name.clone(),
                row: GraphRow {
                    name: name.clone(),
                    kind: 0,
                    flags: None,
                    file: format!("{name}.bin"),
                    non_edge_records: (n_nodes + n_binds + n_metas) as u64,
                    edge_records: n_edges as u64,
                    kernel_ids: Vec::new(),
                },
                binding: None,
                bytes: blob,
            };
            let rank_roles =
                extract_rank_private_roles_with_plan(&plan, &[rg], &selected_catalog, &role_map, 1)
                    .into_iter()
                    .next()
                    .unwrap()
                    .unwrap();
            assert_eq!(*rank_roles, graph_roles);
            assert_eq!(
                verify_bindings(&rank_roles, &name, FULL, SLOTS, BASE, MASK_PTR, geom).unwrap(),
                (IDS_PTR, ENABLE),
                "{name} grid_x={grid_x} (rank-private)"
            );
        }

        // Every other grid_x (under-covering, intermediate, over-running) fails closed.
        for bad_grid_x in [0u64, 1, 2, 3, 4, 5, 6, 7, 12] {
            if allowed_grids.contains(&bad_grid_x) {
                continue;
            }
            let err = verify_with_geom(&full_with_grid(bad_grid_x), FULL, geom)
                .unwrap_err()
                .to_string();
            let expected_fragment = if packed < 6 {
                format!("disagrees with expected {packed} or 6 (1x6, tokens {packed})")
            } else {
                "disagrees with expected 6 (1x6, tokens 6)".to_string()
            };
            assert!(
                err.contains(&expected_fragment),
                "{name} bad grid_x={bad_grid_x} unexpected err: {err}"
            );
        }

        // Score vs finish grid mismatch (including (packed, 6) and (6, packed)) fails closed.
        let mut mismatch = full_with_grid(packed);
        mismatch[1].grid[0] = if packed < 6 { 6 } else { 5 };
        assert!(
            verify_with_geom(&mismatch, FULL, geom).is_err(),
            "{name} score/finish grid mismatch must fail closed"
        );
    }

    // 2. Pointer substitutions and chunked K>=2 on `packed-verify1x6-drafts5-tokens5` fail closed.
    let geom_1x6_t5 = DenseVerifyGeometry {
        batch: 1,
        depth: 5,
        width: 6,
        packed: 5,
        words: 4040,
        vocab: 129_280,
    };
    for (node, arg, replacement) in [
        (0, 9, SLOTS),
        (0, 5, MASK_PTR),
        (0, 3, ENABLE),
        (0, 2, SLOTS),
        (1, 0, SLOTS),
        (1, 1, SLOTS),
        (1, 2, ENABLE),
        (1, 3, SLOTS),
        (1, 4, SLOTS),
        (1, 8, SLOTS),
        (1, 9, SLOTS),
    ] {
        let mut bad = full_with_grid(5);
        bad[node].args[arg] = replacement.to_le_bytes().to_vec();
        assert!(
            verify_with_geom(&bad, FULL, geom_1x6_t5).is_err(),
            "1x6-tokens5 tampered node {node} arg {arg} must fail closed"
        );
    }
    let single_t5 = full_with_grid(5);
    let doubled_t5 = vec![
        single_t5[0].clone(),
        single_t5[1].clone(),
        single_t5[0].clone(),
        single_t5[1].clone(),
    ];
    assert!(
        verify_with_geom(&doubled_t5, FULL, geom_1x6_t5).is_err(),
        "batch==1 must still reject chunked K>=2 dense launches"
    );

    // 3. Invalid packed bounds (`0`, `< batch`, `> batch * width`) fail closed on dense K==1.
    for bad_packed in [0u64, 7] {
        let bad_geom = DenseVerifyGeometry {
            packed: bad_packed,
            ..geom_1x6_t5
        };
        assert!(
            verify_with_geom(&full_with_grid(5), FULL, bad_geom).is_err(),
            "1x6 packed={bad_packed} must fail closed"
        );
    }

    // 4. `batch > 1` non-saturated dense (`packed-verify2x6-drafts5-tokens5`) must STILL
    // reject `grid_x == packed` (5) because dense indexing `row = pid0 // width` cannot
    // cover both batch rows with 5 blocks; it requires either dense `2*6=12` or compact `5`.
    let geom_2x6_t5 = DenseVerifyGeometry {
        batch: 2,
        depth: 5,
        width: 6,
        packed: 5,
        words: 4040,
        vocab: 129_280,
    };
    let err_2x6 = verify_with_geom(&full_with_grid(5), FULL, geom_2x6_t5)
        .unwrap_err()
        .to_string();
    assert!(
        err_2x6.contains("disagrees with expected 12 (2x6, tokens 5)"),
        "2x6-tokens5 dense grid_x=5 unexpected err: {err_2x6}"
    );
    assert_eq!(
        verify_with_geom(&full_with_grid(12), FULL, geom_2x6_t5).unwrap(),
        (IDS_PTR, ENABLE)
    );
    assert_eq!(
        verify_with_geom(&full_compact_with_grid(5), FULL, geom_2x6_t5).unwrap(),
        (IDS_PTR, ENABLE)
    );

    // 5. End-to-end `classify_packed_mask_targets` + `attest_target` for the complete
    // 1214 single-row family (`packed-proposal1x6-drafts5` + `tokens{2..=6}`), plus
    // fail-closed rejection when `exec.packed_token_capacity` disagrees with the name.
    let mask_capacity = 256u64 * 6 * 4040 * 4;
    let layout = Layout {
        drafts_va: 0x2000_0000,
        mask_va: MASK_PTR,
        batch: 256,
        depth: 5,
        width: 6,
        words: 4040,
    };
    let mk_gc = |name: &str| GraphContract {
        name: name.into(),
        kind: kind::SPECULATIVE,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    };
    let mk_exec = |name: &str, packed: u64, with_mask: bool| ExecutionGraphRow {
        name: name.into(),
        kind: "speculative".into(),
        sampling_mode: "general".into(),
        batch_capacity: 1,
        token_capacity: 6,
        packed_token_capacity: packed,
        prefill_capacity: 0,
        draft_tokens: Some(5),
        verify_tokens: Some(6),
        speculation_enabled: Some(true),
        draft_source: 1,
        confidence_width: 0,
        estimated_duration_ns: 0,
        input_bindings: if with_mask {
            vec![InputBindingRow {
                buffer: MASK.into(),
                host_offset: 0,
                nbytes: mask_capacity,
            }]
        } else {
            Vec::new()
        },
        tuned_bindings: Vec::new(),
    };
    let graphs = vec![
        mk_gc("packed-proposal1x6-drafts5"),
        mk_gc("packed-verify1x6-drafts5-tokens6"),
        mk_gc("packed-verify1x6-drafts5-tokens5"),
        mk_gc("packed-verify1x6-drafts5-tokens4"),
        mk_gc("packed-verify1x6-drafts5-tokens3"),
        mk_gc("packed-verify1x6-drafts5-tokens2"),
    ];
    let exec_graphs = vec![
        mk_exec("packed-proposal1x6-drafts5", 1, false),
        mk_exec("packed-verify1x6-drafts5-tokens6", 6, true),
        mk_exec("packed-verify1x6-drafts5-tokens5", 5, true),
        mk_exec("packed-verify1x6-drafts5-tokens4", 4, true),
        mk_exec("packed-verify1x6-drafts5-tokens3", 3, true),
        mk_exec("packed-verify1x6-drafts5-tokens2", 2, true),
    ];
    let targets =
        classify_packed_mask_targets(&graphs, &exec_graphs, layout, mask_capacity, 5, false, true)
            .unwrap();
    let prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[1, IDS_PTR, layout.drafts_va],
        )],
        FULL,
    )
    .unwrap();
    let mut accum = AttestationAccum::default();
    attest_target(
        &mut accum,
        &targets[0],
        &prop_roles,
        FULL,
        layout,
        (layout.words as u64) * 32,
        SLOTS,
        0x2100,
        BASE,
        0x3100,
        0x4100,
    )
    .unwrap();
    for (idx, packed) in [6u64, 5, 4, 3, 2].into_iter().enumerate() {
        let ver_roles = launch_roles(&full_with_grid(packed), FULL).unwrap();
        attest_target(
            &mut accum,
            &targets[idx + 1],
            &ver_roles,
            FULL,
            layout,
            (layout.words as u64) * 32,
            SLOTS,
            0x2100,
            BASE,
            0x3100,
            0x4100,
        )
        .unwrap_or_else(|e| panic!("1x6 tokens{packed} must attest: {e:#}"));
    }
    assert_eq!(accum.wide_proposals, BTreeSet::from([1]));
    assert_eq!(accum.wide_verifiers, BTreeSet::from([1]));
    assert_eq!(accum.wide_device_drafts, Some(IDS_PTR));
    assert_eq!(accum.slot_enable, Some(ENABLE));

    // Tampered `exec.packed_token_capacity` (disagreeing with graph name) fails closed.
    let mut bad_verify_exec = exec_graphs.clone();
    bad_verify_exec[2].packed_token_capacity = 6; // name says tokens5
    assert!(
        classify_packed_mask_targets(
            &graphs,
            &bad_verify_exec,
            layout,
            mask_capacity,
            5,
            false,
            true
        )
        .is_err(),
        "mismatched verify packed_token_capacity must fail closed"
    );
    let mut bad_prop_exec = exec_graphs;
    bad_prop_exec[0].packed_token_capacity = 6; // proposal packed_tokens == batch == 1
    assert!(
        classify_packed_mask_targets(
            &graphs,
            &bad_prop_exec,
            layout,
            mask_capacity,
            5,
            false,
            true
        )
        .is_err(),
        "mismatched proposal packed_token_capacity must fail closed"
    );
}

const COMPACT_PROBS_BASE: u64 = 0x10_0000_0000;

#[derive(Clone, Copy)]
struct CompactFinishScalarMode {
    i32_scalars: bool,
    elide_candidate_stride: bool,
    trailing_scratch_ptrs: usize,
}

impl Default for CompactFinishScalarMode {
    fn default() -> Self {
        Self {
            i32_scalars: true,
            elide_candidate_stride: false,
            trailing_scratch_ptrs: 2,
        }
    }
}

fn compact_chunked_pair(
    geom: DenseVerifyGeometry,
    row_offset: u64,
    chunk_tokens: u64,
    block_max: u64,
    mode: CompactFinishScalarMode,
) -> (Node, Node) {
    let probs_ptr = COMPACT_PROBS_BASE + row_offset * geom.vocab * 4;
    let score = launch_with_grid(
        "_target_scores_compact_kernel",
        chunk_tokens,
        &[
            0x8100,
            0x8200,
            IDS_PTR,
            SLOTS,
            PARAMS,
            BASE,
            ENABLE,
            probs_ptr,
            block_max,
            MASK_PTR,
            TOKEN_REQUESTS,
            QUERY_START_LOC,
            TOKEN_LIMITS,
        ],
    );
    let mut finish = launch_with_grid(
        "_target_scores_compact_finish",
        chunk_tokens,
        &[
            block_max,
            IDS_PTR,
            SLOTS,
            GENERATIONS,
            LIVE_ROWS,
            0x9100,
            0x9200,
            0x9300,
            PARAMS,
            ENABLE,
            SLOTS,
            TOKEN_LIMITS,
            TOKEN_REQUESTS,
            QUERY_START_LOC,
            0x9400,
            0x9500,
            0x9600,
            0x9700,
        ],
    );
    let encode_scalar = |v: u64| -> Vec<u8> {
        if mode.i32_scalars {
            (v as i32).to_le_bytes().to_vec()
        } else {
            (v as i64).to_le_bytes().to_vec()
        }
    };
    if !mode.elide_candidate_stride {
        finish.args.push(encode_scalar(geom.depth));
    }
    finish.args.push(encode_scalar(row_offset));
    for _ in 0..mode.trailing_scratch_ptrs {
        finish.args.push(0u64.to_le_bytes().to_vec());
    }
    (score, finish)
}

fn full_compact_chunked(
    geom: DenseVerifyGeometry,
    chunk_tokens_list: &[u64],
    reuse_block_max: bool,
    mode: CompactFinishScalarMode,
) -> Vec<Node> {
    let mut nodes = Vec::with_capacity(chunk_tokens_list.len() * 2);
    let mut row_offset = 0u64;
    for (idx, &chunk_tokens) in chunk_tokens_list.iter().enumerate() {
        let bm = if reuse_block_max {
            BLOCK_MAX
        } else {
            BLOCK_MAX + (idx as u64) * 0x100
        };
        let (score, finish) = compact_chunked_pair(geom, row_offset, chunk_tokens, bm, mode);
        nodes.push(score);
        nodes.push(finish);
        row_offset += chunk_tokens;
    }
    nodes
}

#[test]
fn chunked_compact_full_vocab_attests_export1_sa16_and_partial_tail_geometries() {
    // 1. Export #1 SA-16 wide compact verify geometries from hyperflare-recipes@54baf2d1
    //    (`filter_batch = 64` whenever `P > 64`), including exact multiples of 64
    //    (`256x16 tokens1536`, 24 strips) and partial tail strips (`32x16 tokens78` -> [64, 14],
    //    `128x16 tokens314` -> [64, 64, 64, 64, 58]).
    let export1_256x16_1536 = DenseVerifyGeometry {
        batch: 256,
        depth: 15,
        width: 16,
        packed: 1536,
        words: 4040,
        vocab: 129_280,
    };
    let export1_chunks_1536 = [64u64; 24];
    for (reuse_bm, mode) in [
        (true, CompactFinishScalarMode::default()),
        (
            false,
            CompactFinishScalarMode {
                i32_scalars: false,
                elide_candidate_stride: false,
                trailing_scratch_ptrs: 0,
            },
        ),
    ] {
        let nodes = full_compact_chunked(export1_256x16_1536, &export1_chunks_1536, reuse_bm, mode);
        assert_eq!(
            verify_with_geom(&nodes, FULL, export1_256x16_1536).unwrap(),
            (IDS_PTR, ENABLE)
        );
        // Permuted protobuf node order via streaming wire decoder must pair identically.
        let mut permuted = nodes.clone();
        permuted.reverse();
        let catalog: Vec<_> = SYMBOLS
            .iter()
            .map(|&function| CatalogRow {
                module: "capture".into(),
                function: function.into(),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        let role_map = build_catalog_role_map(&catalog);
        let graph = Graph {
            records: permuted.into_iter().map(Record::Node).collect(),
        };
        let blob_roles = extract_roles_from_blob(&graph.encode(), &role_map).unwrap();
        assert_eq!(
            verify_bindings(
                &blob_roles,
                "packed-verify256x16-drafts5-tokens1536",
                FULL,
                SLOTS,
                BASE,
                MASK_PTR,
                export1_256x16_1536,
            )
            .unwrap(),
            (IDS_PTR, ENABLE)
        );
    }

    // Partial-tail, non-32-aligned vocabulary, and depth=1 (both elided and retained
    // candidate_stride) geometries must all attest cleanly.
    let extra_cases = [
        (
            DenseVerifyGeometry {
                batch: 32,
                depth: 15,
                width: 16,
                packed: 78,
                words: 4040,
                vocab: 129_280,
            },
            &[64u64, 14][..],
            CompactFinishScalarMode::default(),
        ),
        (
            DenseVerifyGeometry {
                batch: 128,
                depth: 15,
                width: 16,
                packed: 314,
                words: 4040,
                vocab: 129_280,
            },
            &[64u64, 64, 64, 64, 58][..],
            CompactFinishScalarMode::default(),
        ),
        (
            DenseVerifyGeometry {
                batch: 16,
                depth: 5,
                width: 6,
                packed: 90,
                words: 4740,
                vocab: 151_665,
            },
            &[64u64, 26][..],
            CompactFinishScalarMode::default(),
        ),
        (
            DenseVerifyGeometry {
                batch: 64,
                depth: 1,
                width: 2,
                packed: 100,
                words: 4040,
                vocab: 129_280,
            },
            &[64u64, 36][..],
            CompactFinishScalarMode {
                i32_scalars: true,
                elide_candidate_stride: true,
                trailing_scratch_ptrs: 2,
            },
        ),
        (
            DenseVerifyGeometry {
                batch: 64,
                depth: 1,
                width: 2,
                packed: 100,
                words: 4040,
                vocab: 129_280,
            },
            &[64u64, 36][..],
            CompactFinishScalarMode {
                i32_scalars: true,
                elide_candidate_stride: false,
                trailing_scratch_ptrs: 1,
            },
        ),
    ];
    for (geom, chunks, mode) in extra_cases {
        let nodes = full_compact_chunked(geom, chunks, true, mode);
        assert_eq!(
            verify_with_geom(&nodes, FULL, geom).unwrap(),
            (IDS_PTR, ENABLE)
        );
    }

    // 2. End-to-end `classify_packed_mask_targets` + `attest_target` for Export #1's
    //    wide SA-16 DP-EP pair (`packed-proposal256x6-drafts5` +
    //    `packed-verify256x16-drafts5-tokens1536` + `packed-verify32x16-drafts5-tokens78`).
    let vocab = 129_280u64;
    let words = vocab.div_ceil(32) as usize;
    let layout = Layout {
        drafts_va: 0x100_0000,
        mask_va: MASK_PTR,
        batch: 256,
        depth: 5,
        width: 16,
        words,
    };
    let mask_capacity = (layout.batch * layout.width * layout.words * 4) as u64;
    let mk_gc = |name: &str| ember_core::GraphContract {
        name: name.to_string(),
        kind: kind::SPECULATIVE,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    };
    let mk_exec = |name: &str, batch: u64, packed: u64, with_mask: bool| {
        let mut input_bindings = Vec::new();
        if with_mask {
            input_bindings.push(ember_core::InputBindingRow {
                buffer: MASK.to_string(),
                host_offset: 0,
                nbytes: mask_capacity,
            });
        }
        ember_core::ExecutionGraphRow {
            name: name.to_string(),
            kind: "speculative".into(),
            sampling_mode: "general".into(),
            batch_capacity: batch,
            token_capacity: packed,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            draft_tokens: Some(5),
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings,
            tuned_bindings: Vec::new(),
        }
    };
    let graphs = vec![
        mk_gc("packed-proposal256x6-drafts5"),
        mk_gc("packed-verify256x16-drafts5-tokens1536"),
        mk_gc("packed-verify32x16-drafts5-tokens78"),
    ];
    let exec_graphs = vec![
        mk_exec("packed-proposal256x6-drafts5", 256, 256, false),
        mk_exec("packed-verify256x16-drafts5-tokens1536", 256, 1536, true),
        mk_exec("packed-verify32x16-drafts5-tokens78", 32, 78, true),
    ];
    let targets =
        classify_packed_mask_targets(&graphs, &exec_graphs, layout, mask_capacity, 5, true, true)
            .unwrap();
    assert_eq!(targets.len(), 3);

    let prop_roles = launch_roles(
        &[launch(
            "_publish_packed_grammar_drafts",
            &[0, IDS_PTR, layout.drafts_va],
        )],
        FULL,
    )
    .unwrap();
    let ver_1536_roles = launch_roles(
        &full_compact_chunked(
            export1_256x16_1536,
            &export1_chunks_1536,
            true,
            CompactFinishScalarMode::default(),
        ),
        FULL,
    )
    .unwrap();
    let geom_32x16_78 = DenseVerifyGeometry {
        batch: 32,
        depth: 15,
        width: 16,
        packed: 78,
        words: 4040,
        vocab,
    };
    let ver_78_roles = launch_roles(
        &full_compact_chunked(
            geom_32x16_78,
            &[64, 14],
            true,
            CompactFinishScalarMode::default(),
        ),
        FULL,
    )
    .unwrap();

    let mut accum = AttestationAccum::default();
    attest_target(
        &mut accum,
        &targets[0],
        &prop_roles,
        FULL,
        layout,
        vocab,
        SLOTS,
        0x2100,
        BASE,
        0x3100,
        0x4100,
    )
    .unwrap();
    attest_target(
        &mut accum,
        &targets[1],
        &ver_1536_roles,
        FULL,
        layout,
        vocab,
        SLOTS,
        0x2100,
        BASE,
        0x3100,
        0x4100,
    )
    .unwrap();
    attest_target(
        &mut accum,
        &targets[2],
        &ver_78_roles,
        FULL,
        layout,
        vocab,
        SLOTS,
        0x2100,
        BASE,
        0x3100,
        0x4100,
    )
    .unwrap();
    assert_eq!(accum.wide_proposals, BTreeSet::from([256]));
    assert_eq!(accum.wide_verifiers, BTreeSet::from([32, 256]));
    assert_eq!(accum.sa_verify_drafts.len(), 2);
    assert_eq!(accum.slot_enable, Some(ENABLE));
}

#[test]
fn chunked_compact_full_vocab_fails_closed_on_coverage_offset_tampering_and_regime_violations() {
    let geom = DenseVerifyGeometry {
        batch: 32,
        depth: 15,
        width: 16,
        packed: 140,
        words: 4040,
        vocab: 129_280,
    };
    let chunks = [64u64, 64, 12];
    let mode = CompactFinishScalarMode::default();
    let baseline = full_compact_chunked(geom, &chunks, true, mode);
    assert_eq!(
        verify_with_geom(&baseline, FULL, geom).unwrap(),
        (IDS_PTR, ENABLE)
    );

    // 1. Mismatched score / finish counts fail closed.
    let mut missing_finish = baseline.clone();
    missing_finish.pop();
    assert!(verify_with_geom(&missing_finish, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("mismatched compact target score"));

    // 2. Truncated or overrun total token coverage fails closed.
    let truncated = full_compact_chunked(geom, &[64, 64], true, mode);
    assert!(verify_with_geom(&truncated, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("covers 128 tokens, expected 140"));
    let overrun = full_compact_chunked(geom, &[64, 64, 20], true, mode);
    assert!(verify_with_geom(&overrun, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("covers 148 tokens, expected 140"));

    // 3. Gap, duplicate, or misaligned Scores pointer (arg 7) fails closed.
    let mut gap_scores = baseline.clone();
    gap_scores[2].args[7] = (COMPACT_PROBS_BASE + 65 * geom.vocab * 4)
        .to_le_bytes()
        .to_vec();
    assert!(verify_with_geom(&gap_scores, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("non-contiguous or duplicate score row offset"));

    let mut dup_scores = baseline.clone();
    dup_scores[2].args[7] = COMPACT_PROBS_BASE.to_le_bytes().to_vec();
    assert!(verify_with_geom(&dup_scores, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("non-contiguous or duplicate score row offset"));

    let mut misaligned_scores = baseline.clone();
    misaligned_scores[2].args[7] = (COMPACT_PROBS_BASE + 64 * geom.vocab * 4 + 4)
        .to_le_bytes()
        .to_vec();
    assert!(verify_with_geom(&misaligned_scores, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("invalid probability slice"));

    // 4. Finish row_offset tampering (duplicate 0, shifted offset, negative scalar,
    //    bad width, missing row_offset, invalid candidate_stride) fails closed.
    let mut dup_finish_offset = baseline.clone();
    dup_finish_offset[3].args[19] = 0i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&dup_finish_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("finish row_offset"));

    let mut shifted_finish_offset = baseline.clone();
    shifted_finish_offset[3].args[19] = 65i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&shifted_finish_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("finish row_offset"));

    let mut neg_finish_offset = baseline.clone();
    neg_finish_offset[3].args[19] = (-1i32).to_le_bytes().to_vec();
    assert!(verify_with_geom(&neg_finish_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("negative i32 scalar"));

    let mut bad_width_offset = baseline.clone();
    bad_width_offset[3].args[19] = vec![0x40, 0x00];
    assert!(verify_with_geom(&bad_width_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("unexpected scalar argument byte width"));

    let mut missing_row_offset = baseline.clone();
    for idx in [1usize, 3, 5] {
        missing_row_offset[idx].args.truncate(19);
    }
    assert!(verify_with_geom(&missing_row_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("missing row_offset"));

    let mut bad_stride = baseline.clone();
    bad_stride[3].args[18] = 5i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&bad_stride, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("candidate_stride is invalid or inconsistent"));

    // 5. Mismatched finish grid_x fails closed.
    let mut bad_finish_grid = baseline.clone();
    bad_finish_grid[3].grid[0] = 32;
    assert!(verify_with_geom(&bad_finish_grid, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("launch grid (64, 32) disagrees"));

    // 6. Per-chunk pointer tampering on chunk 1 fails closed for EVERY bound pointer.
    for score_arg in [0usize, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12] {
        let mut tampered = baseline.clone();
        tampered[2].args[score_arg] = 0xdead_beefu64.to_le_bytes().to_vec();
        assert!(
            verify_with_geom(&tampered, FULL, geom).is_err(),
            "chunk 1 compact score arg {score_arg} tampering must fail closed"
        );
    }
    for finish_arg in 0usize..=17 {
        let mut tampered = baseline.clone();
        tampered[3].args[finish_arg] = 0xdead_beefu64.to_le_bytes().to_vec();
        assert!(
            verify_with_geom(&tampered, FULL, geom).is_err(),
            "chunk 1 compact finish arg {finish_arg} tampering must fail closed"
        );
    }

    // 7. Mixing chunked compact with dense, VP regime, or width-1 fails closed.
    let mut mixed = baseline.clone();
    mixed.push(full()[0].clone());
    assert!(verify_with_geom(&mixed, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("mixes dense and compact"));
    assert!(verify_with_geom(&baseline, VocabRegime::Vp, geom).is_err());

    let roles = launch_roles(&baseline, FULL).unwrap();
    assert!(verify_width_one_full_bindings(
        &roles,
        "speculative32x1",
        SLOTS,
        BASE,
        GENERATIONS,
        LIVE_ROWS,
        32,
    )
    .is_err());

    // 8. Exceeding MAX_DENSE_CHUNKS cap fails closed with `too many`.
    let mut overflow = ExtractedRoles::default();
    let sample_score = RoleLaunch {
        grid_x: 1,
        args: baseline[0].args.clone(),
    };
    let sample_finish = RoleLaunch {
        grid_x: 1,
        args: baseline[1].args.clone(),
    };
    for _ in 0..=MAX_DENSE_CHUNKS {
        overflow.slots[ROLE_TARGET_SCORES_COMPACT].record_launch(sample_score.clone(), true);
        overflow.slots[ROLE_TARGET_FINISH_COMPACT].record_launch(sample_finish.clone(), true);
    }
    assert!(
        verify_bindings(&overflow, "verify", FULL, SLOTS, BASE, MASK_PTR, geom,)
            .unwrap_err()
            .to_string()
            .contains("too many _target_scores_compact_kernel launches")
    );
}

fn compact_reused_strip_pair(
    geom: DenseVerifyGeometry,
    row_offset: u64,
    chunk_tokens: u64,
    block_max: u64,
    mode: CompactFinishScalarMode,
) -> (Node, Node) {
    let (mut score, finish) = compact_chunked_pair(geom, row_offset, chunk_tokens, block_max, mode);
    // Reusable L2-hot 64-row workspace strip (`reuses_scores=False`): arg 7 stays fixed at
    // `COMPACT_PROBS_BASE` while `_target_scores_compact_kernel` carries its 6 stride scalars
    // (5 if `candidate_stride == 1` is elided for `depth == 1`) plus explicit `row_offset`.
    score.args[7] = COMPACT_PROBS_BASE.to_le_bytes().to_vec();
    let encode_scalar = |v: u64| -> Vec<u8> {
        if mode.i32_scalars {
            (v as i32).to_le_bytes().to_vec()
        } else {
            (v as i64).to_le_bytes().to_vec()
        }
    };
    score.args.push(encode_scalar(geom.vocab)); // 13: hist_stride
    score.args.push(encode_scalar(geom.words)); // 14: mask_row_stride
    score.args.push(encode_scalar(0)); // 15: mask_col_stride
    if !mode.elide_candidate_stride {
        score.args.push(encode_scalar(geom.depth)); // 16: candidate_stride
    }
    score.args.push(encode_scalar(geom.width * geom.words)); // 17 (or 16): packed_row_stride
    score.args.push(encode_scalar(geom.words)); // 18 (or 17): packed_col_stride
    score.args.push(encode_scalar(row_offset)); // 19 (or 18): row_offset
    for _ in 0..mode.trailing_scratch_ptrs {
        score.args.push(0u64.to_le_bytes().to_vec());
    }
    (score, finish)
}

fn full_compact_reused_strip(
    geom: DenseVerifyGeometry,
    chunk_tokens_list: &[u64],
    mode: CompactFinishScalarMode,
) -> Vec<Node> {
    let mut nodes = Vec::with_capacity(chunk_tokens_list.len() * 2);
    let mut row_offset = 0u64;
    for &chunk_tokens in chunk_tokens_list {
        let (score, finish) =
            compact_reused_strip_pair(geom, row_offset, chunk_tokens, BLOCK_MAX, mode);
        nodes.push(score);
        nodes.push(finish);
        row_offset += chunk_tokens;
    }
    nodes
}

#[test]
fn chunked_compact_reused_score_strip_attests_reusable_strip_and_fails_closed() {
    // 1. Positive: exact reusable strip (`recipes 4add19a6`) 256x16 tokens1536 (24x64 strips)
    //    and partial-tail 32x16 tokens78 ([64, 14]), including permuted protobuf node order
    //    and `depth == 1` candidate_stride elision.
    let strip_256x16_1536 = DenseVerifyGeometry {
        batch: 256,
        depth: 15,
        width: 16,
        packed: 1536,
        words: 4040,
        vocab: 129_280,
    };
    let mode = CompactFinishScalarMode::default();
    let nodes_1536 = full_compact_reused_strip(strip_256x16_1536, &[64u64; 24], mode);
    assert_eq!(
        verify_with_geom(&nodes_1536, FULL, strip_256x16_1536).unwrap(),
        (IDS_PTR, ENABLE)
    );
    let mut permuted = nodes_1536.clone();
    permuted.reverse();
    let catalog: Vec<_> = SYMBOLS
        .iter()
        .map(|&function| CatalogRow {
            module: "capture".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        })
        .collect();
    let role_map = build_catalog_role_map(&catalog);
    let graph = Graph {
        records: permuted.into_iter().map(Record::Node).collect(),
    };
    let blob_roles = extract_roles_from_blob(&graph.encode(), &role_map).unwrap();
    assert_eq!(
        verify_bindings(
            &blob_roles,
            "packed-verify256x16-drafts5-tokens1536",
            FULL,
            SLOTS,
            BASE,
            MASK_PTR,
            strip_256x16_1536,
        )
        .unwrap(),
        (IDS_PTR, ENABLE)
    );

    let partial_78 = DenseVerifyGeometry {
        batch: 32,
        depth: 15,
        width: 16,
        packed: 78,
        words: 4040,
        vocab: 129_280,
    };
    let nodes_78 = full_compact_reused_strip(partial_78, &[64, 14], mode);
    assert_eq!(
        verify_with_geom(&nodes_78, FULL, partial_78).unwrap(),
        (IDS_PTR, ENABLE)
    );

    let depth1 = DenseVerifyGeometry {
        batch: 64,
        depth: 1,
        width: 2,
        packed: 80,
        words: 4040,
        vocab: 129_280,
    };
    let depth1_mode = CompactFinishScalarMode {
        elide_candidate_stride: true,
        ..CompactFinishScalarMode::default()
    };
    let nodes_depth1 = full_compact_reused_strip(depth1, &[64, 16], depth1_mode);
    assert_eq!(
        verify_with_geom(&nodes_depth1, FULL, depth1).unwrap(),
        (IDS_PTR, ENABLE)
    );

    // 2. Fail-closed negatives on reusable-strip score row_offset & strides.
    let geom = DenseVerifyGeometry {
        batch: 32,
        depth: 15,
        width: 16,
        packed: 140,
        words: 4040,
        vocab: 129_280,
    };
    let baseline = full_compact_reused_strip(geom, &[64, 64, 12], mode);
    assert_eq!(
        verify_with_geom(&baseline, FULL, geom).unwrap(),
        (IDS_PTR, ENABLE)
    );

    // Wrong / duplicate score row_offset (arg 19) must be refused.
    let mut dup_row_offset = baseline.clone();
    dup_row_offset[2].args[19] = 0i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&dup_row_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("non-contiguous or duplicate score row offset"));

    let mut gap_row_offset = baseline.clone();
    gap_row_offset[2].args[19] = 65i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&gap_row_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("non-contiguous or duplicate score row offset"));

    let mut neg_row_offset = baseline.clone();
    neg_row_offset[2].args[19] = (-1i32).to_le_bytes().to_vec();
    assert!(verify_with_geom(&neg_row_offset, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("negative i32 scalar"));

    // Score/finish candidate_stride mismatch, bad hist_stride, bad packed_col_stride,
    // or missing score row_offset must all fail closed.
    let mut bad_score_stride = baseline.clone();
    for idx in [0usize, 2, 4] {
        bad_score_stride[idx].args[16] = 16i32.to_le_bytes().to_vec();
    }
    assert!(verify_with_geom(&bad_score_stride, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("candidate_stride (16) disagrees with finish (15)"));

    let mut bad_hist_stride = baseline.clone();
    bad_hist_stride[2].args[13] = 100i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&bad_hist_stride, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("hist_stride is invalid or inconsistent"));

    let mut bad_packed_stride = baseline.clone();
    bad_packed_stride[2].args[18] = 100i32.to_le_bytes().to_vec();
    assert!(verify_with_geom(&bad_packed_stride, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("packed_col_stride is invalid or inconsistent"));

    let mut truncated_score_args = baseline.clone();
    for idx in [0usize, 2, 4] {
        truncated_score_args[idx].args.truncate(19);
    }
    assert!(verify_with_geom(&truncated_score_args, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("missing row_offset"));

    // Missing mask binding on chunk 1 of reusable strip must fail closed.
    let mut bad_mask = baseline.clone();
    bad_mask[2].args[9] = 0xdead_beefu64.to_le_bytes().to_vec();
    assert!(verify_with_geom(&bad_mask, FULL, geom)
        .unwrap_err()
        .to_string()
        .contains("full-vocabulary target mask is not bound"));
}

#[test]
fn proposals_bind_slot_mask_attestation_fails_closed_across_wide_narrow_and_cp() {
    let mut acc = AttestationAccum::default();
    assert!(!acc.all_proposals_bind_slot_mask(false));
    acc.wide_proposals.insert(256);
    assert!(acc.all_proposals_bind_slot_mask(false));
    assert!(acc.all_proposals_bind_slot_mask(true));

    // Missing narrow slot mask binding fails closed in dual-mode, stays true in wide-only.
    let mut no_narrow = AttestationAccum::default();
    no_narrow.wide_proposals.insert(256);
    no_narrow.narrow_proposals.insert(8);
    no_narrow.narrow_proposals_bind_slot_mask = false;
    assert!(no_narrow.all_proposals_bind_slot_mask(false));
    assert!(!no_narrow.all_proposals_bind_slot_mask(true));

    // Missing CP-decode slot mask binding fails closed in dual-mode once CP proposals exist.
    let mut no_cp = AttestationAccum::default();
    no_cp.wide_proposals.insert(256);
    no_cp.narrow_proposals.insert(8);
    no_cp.cp_decode_proposals.insert(4);
    no_cp.cp_decode_proposals_bind_slot_mask = false;
    assert!(!no_cp.all_proposals_bind_slot_mask(true));

    // Missing wide slot mask binding always fails closed.
    let mut no_wide = AttestationAccum::default();
    no_wide.wide_proposals.insert(256);
    no_wide.wide_proposals_bind_slot_mask = false;
    assert!(!no_wide.all_proposals_bind_slot_mask(false));
    assert!(!no_wide.all_proposals_bind_slot_mask(true));
}
