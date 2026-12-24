use super::*;

fn args(rows: u32, n: u32, k: u32) -> Vec<Vec<u8>> {
    vec![
        vec![0u8; 8],
        vec![0u8; 8],
        vec![0u8; 8],
        vec![0u8; 8],
        vec![0u8; 8],
        rows.to_le_bytes().to_vec(),
        n.to_le_bytes().to_vec(),
        k.to_le_bytes().to_vec(),
    ]
}

fn widths() -> Vec<u32> {
    vec![8, 8, 8, 8, 8, 4, 4, 4]
}

fn node<'a>(args: &'a [Vec<u8>], kinds: &'a [u32], grid: [u64; 3]) -> NodeView<'a> {
    NodeView {
        args,
        grid,
        block: [128, 1, 1],
        kinds,
    }
}

fn execution(
    name: &str,
    kind: &str,
    batch: u64,
    tokens: u64,
    packed: u64,
) -> ember_core::manifest::ExecutionGraphRow {
    ember_core::manifest::ExecutionGraphRow {
        name: name.to_string(),
        kind: kind.to_string(),
        sampling_mode: "general".to_string(),
        batch_capacity: batch,
        token_capacity: tokens,
        packed_token_capacity: packed,
        prefill_capacity: 0,
        draft_tokens: None,
        verify_tokens: None,
        speculation_enabled: None,
        draft_source: 0,
        confidence_width: 0,
        estimated_duration_ns: 0,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    }
}

fn bg(name: &str, batch: u64, tokens: u64) -> BatchGraph {
    BatchGraph {
        name: name.to_string(),
        batch,
        tokens,
        max_query_tokens: BatchGraph::default_max_query_tokens(batch, tokens),
        encoder_twin: None,
        speculation_enabled: None,
    }
}

#[test]
fn only_a_signed_wide_prefill_row_is_a_candidate() {
    let rows = vec![
        execution("prefill4096", "prefill", 1, 4096, 0),
        execution("decode32", "decode", 32, 1, 0),
        execution("coexec_cp2_prefill2048", "prefill", 1, 2048, 0),
        // Unsupported narrow spellings must stay out even if batchable.
        execution("narrow-coexec_cp2_prefill2048", "prefill", 2, 2048, 0),
        execution("prefill8192", "prefill", 32, 8192, 9000),
        execution("prefill512", "prefill", 8, 512, 0),
    ];
    let candidates = BatchGraph::from_execution(&rows);
    assert_eq!(
        candidates,
        vec![
            bg("prefill512", 8, 512),
            // packed_token_capacity wins over token_capacity
            bg("prefill8192", 32, 9000),
        ],
        "batch_capacity: 1 and decode rows are not prefill cohort candidates"
    );
    assert!(BatchGraph::from_execution_narrow(&rows).is_empty());
    assert_eq!(
        BatchGraph::from_execution(&rows[..2]).len(),
        0,
        "a batch-1 package has no candidate at all"
    );
    let mut terminal = rows.clone();
    terminal.push(execution(
        "coexec_terminal_prefill512",
        "terminal_prefill",
        1,
        512,
        0,
    ));
    assert_eq!(BatchGraph::from_execution(&terminal), candidates);
    let coexec_packed = BatchGraph::coexec_packed_terminal_from_name(
        "coexec_packed_terminal_prefill-b4-w512-p512",
        Some(true),
    )
    .expect("valid coexec packed terminal descriptor");
    assert_eq!(
        coexec_packed.launch_name(true),
        Some("coexec_packed_terminal_prefill-b4-w512-p512")
    );
    assert_eq!(
        coexec_packed.launch_name(false),
        None,
        "terminal-only coexec packed graph must never match encoder-only (sample=false) launches"
    );
    terminal.push(execution(
        "terminal_prefill8192",
        "terminal_prefill",
        1,
        8192,
        0,
    ));
    assert!(
        BatchGraph::from_execution(&terminal).is_empty(),
        "a terminal export's wide prefill rows are encoder-only"
    );
}

#[test]
fn a_batch_one_package_has_no_candidate() {
    let graphs = vec![bg("prefill128", 1, 128)];
    assert_eq!(
        select(&graphs, 2, 2),
        Err(Refusal::TooNarrow {
            lanes: 2,
            tokens: 2
        })
    );
    assert_eq!(select(&[], 2, 2), Err(Refusal::NoWidePrefill));
}

#[test]
fn the_smallest_graph_that_holds_the_pack_wins() {
    let graphs = vec![
        bg("prefill4096", 32, 4096),
        bg("prefill8192", 32, 8192),
        bg("prefill512", 4, 512),
    ];
    assert_eq!(
        select(&graphs, 32, 4096).expect("fits").name,
        "prefill4096",
        "32 lanes × 128 tokens is the 4096 bucket"
    );
    assert_eq!(
        select(&graphs, 4, 500).expect("fits").name,
        "prefill512",
        "four lanes of 125 tokens fit the 512 bucket"
    );
    assert_eq!(
        select(&graphs, 32, 4097).expect("fits").name,
        "prefill8192",
        "the next bucket holds the overflow"
    );
    assert_eq!(
        select(&graphs, 32, 8193),
        Err(Refusal::TooNarrow {
            lanes: 32,
            tokens: 8193
        })
    );
}

#[test]
fn the_patch_keeps_the_five_pointers_and_appends_the_tile() {
    let a = args(64, 1280, 5120);
    let kinds = widths();
    let n = node(&a, &kinds, [320, 64, 1]);
    let p = patched_gemv(&n).expect("frozen ABI patches");
    assert_eq!(p.args.len(), 9, "the phase-3 kernel takes one more arg");
    assert_eq!(p.args[..5], a[..5], "the five pointers are unchanged");
    assert_eq!(p.args[5], 64u32.to_le_bytes(), "rows stays the graph's M");
    assert_eq!(p.args[6], 1280u32.to_le_bytes(), "n is unchanged");
    assert_eq!(p.args[7], 5120u32.to_le_bytes(), "k is unchanged");
    assert_eq!(
        p.args[8],
        8u32.to_le_bytes(),
        "k > 1280 takes the 8-row tile"
    );
    assert_eq!(p.grid, [320, 8, 1], "ceil(64 / 8) block rows");
    assert_eq!(p.block, [128, 1, 1]);
    assert_eq!(p.shared, 0);
}

#[test]
fn a_small_k_takes_a_four_row_tile_and_short_m_one_row() {
    let a = args(8, 32768, 1280);
    let kinds = widths();
    let p = patched_gemv(&node(&a, &kinds, [8192, 8, 1])).expect("patches");
    assert_eq!(p.args[8], 4u32.to_le_bytes());
    assert_eq!(p.grid, [8192, 2, 1]);

    let a = args(3, 512, 5120);
    let p = patched_gemv(&node(&a, &kinds, [128, 3, 1])).expect("patches");
    assert_eq!(p.args[8], 3u32.to_le_bytes(), "rows clamp to the graph's M");
    assert_eq!(p.grid, [128, 1, 1]);
}

#[test]
fn a_malformed_node_makes_the_whole_plan_fall_back() {
    let good_args = args(8, 1280, 5120);
    let bad_args = args(8, 0, 5120);
    let kinds = widths();
    let mut bad_kinds = kinds.clone();
    bad_kinds[0] = 4;
    let good = node(&good_args, &kinds, [320, 8, 1]);
    let zero_n = node(&bad_args, &kinds, [320, 8, 1]);
    let wrong_width = node(&good_args, &bad_kinds, [320, 8, 1]);
    let short_args = node(&good_args[..7], &kinds, [320, 8, 1]);

    assert!(select_gemvs(&[good]).is_some(), "one valid node is a plan");
    assert!(
        select_gemvs(&[good, zero_n]).is_none(),
        "one malformed node kills the coexisting valid node"
    );
    assert!(select_gemvs(&[wrong_width]).is_none());
    assert!(select_gemvs(&[short_args]).is_none());
    assert!(
        select_gemvs(&[]).is_none(),
        "nothing to patch is not a selection"
    );
}

#[test]
fn eight_prefilling_lanes_share_one_declared_wide_launch() {
    let graphs = vec![bg("prefill1024", 4, 1024), bg("prefill8192", 8, 8192)];
    // Eight lanes, each with an 800-token remaining prompt: 6,400 packed
    // rows. Only the batch-8 graph can take them, so one launch does.
    let plan = select(&graphs, 8, 8 * 800).expect("the batch-8 graph holds the cohort");
    assert_eq!(plan.name, "prefill8192");
    assert_eq!(
        Plan::chunk(&plan, 8, 4096),
        1024,
        "8,192 packed rows split over eight lanes"
    );
    assert_eq!(
        Plan::chunk(&plan, 8, 4096) * 8,
        8192,
        "the planned chunk fills the graph's packed capacity"
    );
}

#[test]
fn eight_lanes_cannot_share_a_batch_one_catalogue() {
    let graphs: Vec<BatchGraph> = [128u64, 256, 512, 1024, 2048, 4096]
        .into_iter()
        .map(|tokens| bg(&format!("prefill{tokens}"), 1, tokens))
        .collect();
    assert_eq!(
        select(&graphs, 8, 8),
        Err(Refusal::TooNarrow {
            lanes: 8,
            tokens: 8
        }),
        "a batch_capacity: 1 graph stages one request's rows, never eight"
    );
    let signed = vec![execution("prefill4096", "prefill", 1, 4096, 0)];
    assert!(BatchGraph::from_execution(&signed).is_empty());
}

#[test]
fn the_chunk_is_the_graphs_pack_split_over_the_lanes() {
    let graph = bg("prefill8192", 32, 8192);
    assert_eq!(Plan::chunk(&graph, 32, 2048), 256);
    assert_eq!(
        Plan::chunk(&graph, 4, 2048),
        2048,
        "the operator chunk caps the per-lane run"
    );
    assert_eq!(
        Plan::chunk(&graph, 64, 2048),
        128,
        "more lanes than the graph can hold still splits the pack"
    );
}

#[test]
fn only_the_frozen_function_name_is_claimed() {
    assert!(is_gemv("dsv41_fp8_gemv_kernel"));
    assert!(!is_gemv("dsv41_fp8_gemv_batched_kernel"));
    assert!(!is_gemv("fp8_gemm_kernel"));
}

#[test]
fn terminal_export_selects_only_wide_terminal_prefill_and_resolves_encoder_twins() {
    let rows = vec![
        execution("prefill128", "prefill", 1, 128, 0),
        execution("prefill4096", "prefill", 1, 4096, 0),
        execution("terminal_prefill4096", "terminal_prefill", 1, 4096, 0),
        execution("packed_prefill8x1024", "prefill", 8, 1024, 1024),
        execution(
            "terminal_packed_prefill8x1024",
            "terminal_prefill",
            8,
            1024,
            1024,
        ),
        execution("packed_prefill32x4096", "prefill", 32, 4096, 4096),
        execution(
            "terminal_packed_prefill32x4096",
            "terminal_prefill",
            32,
            4096,
            4096,
        ),
    ];
    let candidates = BatchGraph::from_execution(&rows);
    assert_eq!(
        candidates,
        vec![
            BatchGraph {
                encoder_twin: Some("packed_prefill8x1024".to_string()),
                ..bg("terminal_packed_prefill8x1024", 8, 1024)
            },
            BatchGraph {
                encoder_twin: Some("packed_prefill32x4096".to_string()),
                ..bg("terminal_packed_prefill32x4096", 32, 4096)
            },
        ],
        "only complete batch_capacity > 1 terminal_prefill graphs are candidates"
    );
    assert_eq!(
        candidates[0].encoder_twin_in(&rows),
        Some("packed_prefill8x1024")
    );
    assert_eq!(
        candidates[1].encoder_twin_in(&rows),
        Some("packed_prefill32x4096")
    );
    assert_eq!(
        select(&candidates, 8, 1024).expect("8x1024 fits").name,
        "terminal_packed_prefill8x1024"
    );
    assert_eq!(
        select(&candidates, 24, 3072).expect("32x4096 fits").name,
        "terminal_packed_prefill32x4096"
    );
}

#[test]
fn compact_full_4k_packed_terminal_resolves_compact_packed_prefill_encoder_twins() {
    let mut rows = vec![
        execution("prefill4096", "prefill", 1, 4096, 0),
        execution("terminal_prefill4096", "terminal_prefill", 1, 4096, 0),
    ];
    for prefix in ["", "narrow-"] {
        for (b, w, p) in [(2u64, 2048u64, 4096u64), (4, 1024, 4096), (8, 512, 4096)] {
            rows.push(execution(
                &format!("{prefix}packed-terminal-prefill-b{b}-w{w}-p{p}"),
                "terminal_prefill",
                b,
                w,
                p,
            ));
            rows.push(execution(
                &format!("{prefix}packed-prefill-b{b}-w{w}-p{p}"),
                "prefill",
                b,
                w,
                p,
            ));
        }
    }
    // Mismatched query ceiling must NOT bind as an encoder twin.
    rows.push(execution(
        "packed-terminal-prefill-b16-w128-p2048",
        "terminal_prefill",
        16,
        128,
        2048,
    ));
    rows.push(execution(
        "packed-prefill-b16-w128-p2048",
        "prefill",
        16,
        256,
        2048,
    ));

    let wide = BatchGraph::from_execution(&rows);
    for (b, w, p) in [(2u64, 2048u64, 4096u64), (4, 1024, 4096), (8, 512, 4096)] {
        let term = format!("packed-terminal-prefill-b{b}-w{w}-p{p}");
        let enc = format!("packed-prefill-b{b}-w{w}-p{p}");
        let bg = wide
            .iter()
            .find(|g| g.name == term)
            .unwrap_or_else(|| panic!("missing wide {term}"));
        assert_eq!(bg.encoder_twin.as_deref(), Some(enc.as_str()));
        assert_eq!(bg.launch_name(true), Some(term.as_str()));
        assert_eq!(bg.launch_name(false), Some(enc.as_str()));
    }
    let mismatch = wide
        .iter()
        .find(|g| g.name == "packed-terminal-prefill-b16-w128-p2048")
        .expect("mismatched terminal present");
    assert_eq!(
        mismatch.encoder_twin, None,
        "encoder twin with mismatched per-request query ceiling must be refused"
    );

    let narrow = BatchGraph::from_execution_narrow(&rows);
    let n_b2 = narrow
        .iter()
        .find(|g| g.name == "narrow-packed-terminal-prefill-b2-w2048-p4096")
        .expect("narrow b2 present");
    assert_eq!(
        n_b2.encoder_twin.as_deref(),
        Some("narrow-packed-prefill-b2-w2048-p4096")
    );
    assert_eq!(
        n_b2.launch_name(false),
        Some("narrow-packed-prefill-b2-w2048-p4096")
    );

    // Non-sampling 2x1800 cohort packs onto compact EncoderOnly `packed-prefill-b2-w2048-p4096`,
    // while sampling 2x1800 packs onto `packed-terminal-prefill-b2-w2048-p4096`.
    let enc_items = [
        CohortTurnItem {
            slot: 0,
            tokens: 1800,
            sample: false,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        },
        CohortTurnItem {
            slot: 1,
            tokens: 1800,
            sample: false,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        },
    ];
    let enc_steps = plan_cohort_wave(PrefillBatch::Auto, &wide, &enc_items, false);
    assert_eq!(
        enc_steps,
        vec![CohortStep::Packed {
            graph: "packed-prefill-b2-w2048-p4096".to_string(),
            batch_capacity: 2,
            token_capacity: 4096,
            turn_indices: vec![0, 1],
            sample: false,
            is_mtp: true,
        }]
    );

    let term_items = [
        CohortTurnItem {
            sample: true,
            ..enc_items[0]
        },
        CohortTurnItem {
            sample: true,
            ..enc_items[1]
        },
    ];
    let term_steps = plan_cohort_wave(PrefillBatch::Auto, &wide, &term_items, false);
    assert_eq!(
        term_steps,
        vec![CohortStep::Packed {
            graph: "packed-terminal-prefill-b2-w2048-p4096".to_string(),
            batch_capacity: 2,
            token_capacity: 4096,
            turn_indices: vec![0, 1],
            sample: true,
            is_mtp: true,
        }]
    );
}

#[test]
fn cohort_wave_drains_restores_packs_encoders_and_terminals_and_isolates_mtp_from_dense() {
    let mut rows = vec![
        execution("packed_prefill4x512", "prefill", 4, 512, 512),
        execution(
            "terminal_packed_prefill4x512",
            "terminal_prefill",
            4,
            512,
            512,
        ),
        execution("packed_prefill8x1024", "prefill", 8, 1024, 1024),
        execution(
            "terminal_packed_prefill8x1024",
            "terminal_prefill",
            8,
            1024,
            1024,
        ),
        execution("packed_prefill16x2048", "prefill", 16, 2048, 2048),
        execution(
            "terminal_packed_prefill16x2048",
            "terminal_prefill",
            16,
            2048,
            2048,
        ),
        execution("packed_prefill32x4096", "prefill", 32, 4096, 4096),
        execution(
            "terminal_packed_prefill32x4096",
            "terminal_prefill",
            32,
            4096,
            4096,
        ),
        execution("packed_prefill8x1024-no-mtp", "prefill", 8, 1024, 1024),
        execution(
            "terminal_packed_prefill8x1024-no-mtp",
            "terminal_prefill",
            8,
            1024,
            1024,
        ),
    ];
    for r in &mut rows {
        r.speculation_enabled = Some(!r.name.ends_with("-no-mtp"));
    }
    let graphs = BatchGraph::from_execution(&rows);

    // Four MTP joiners, each with [restore, enc(1024), term(400)], plus two
    // Dense joiners each with [term(400)]:
    // 1. All 4 restores drain serially first.
    // 2. All 4 MTP encoders pack into ONE `packed_prefill32x4096` (4*1024 = 4096).
    // 3. All 4 MTP terminals pack into ONE `terminal_packed_prefill16x2048` (4*400 = 1600).
    // 4. Both Dense terminals pack into ONE `terminal_packed_prefill8x1024-no-mtp` (2*400 = 800).
    let mut items = Vec::new();
    for slot in 0..4i64 {
        items.push(CohortTurnItem {
            slot,
            tokens: 0,
            sample: false,
            is_mtp: true,
            eligible: false,
            settings_group: 0,
        });
        items.push(CohortTurnItem {
            slot,
            tokens: 1024,
            sample: false,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        });
        items.push(CohortTurnItem {
            slot,
            tokens: 400,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        });
    }
    for slot in 10..12i64 {
        items.push(CohortTurnItem {
            slot,
            tokens: 400,
            sample: true,
            is_mtp: false,
            eligible: true,
            settings_group: 0,
        });
    }

    let steps = plan_cohort_wave(PrefillBatch::Auto, &graphs, &items, false);
    assert_eq!(
        steps,
        vec![
            CohortStep::Serial(0),
            CohortStep::Serial(3),
            CohortStep::Serial(6),
            CohortStep::Serial(9),
            CohortStep::Packed {
                graph: "packed_prefill32x4096".to_string(),
                batch_capacity: 32,
                token_capacity: 4096,
                sample: false,
                is_mtp: true,
                turn_indices: vec![1, 4, 7, 10],
            },
            CohortStep::Packed {
                graph: "terminal_packed_prefill16x2048".to_string(),
                batch_capacity: 16,
                token_capacity: 2048,
                sample: true,
                is_mtp: true,
                turn_indices: vec![2, 5, 8, 11],
            },
            CohortStep::Packed {
                graph: "terminal_packed_prefill8x1024-no-mtp".to_string(),
                batch_capacity: 8,
                token_capacity: 1024,
                sample: true,
                is_mtp: false,
                turn_indices: vec![12, 13],
            },
        ]
    );
}

#[test]
fn costly_tail_stays_ready_after_packing_a_profitable_encoder_prefix() {
    let graphs = [
        bg("packed_prefill4x2048", 4, 2048),
        bg("packed_prefill4x4096", 4, 4096),
    ];
    let mut items: Vec<_> = [1024, 1024, 128]
        .into_iter()
        .enumerate()
        .map(|(slot, tokens)| CohortTurnItem {
            slot: slot as i64,
            tokens,
            sample: false,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &graphs, &items, false),
        vec![
            CohortStep::Packed {
                graph: "packed_prefill4x2048".into(),
                batch_capacity: 4,
                token_capacity: 2048,
                sample: false,
                is_mtp: true,
                turn_indices: vec![0, 1]
            },
            CohortStep::Serial(2),
        ]
    );
    // Both pairs beat their solo prices, but taking the first pair
    // would break a cheaper suffix and leave the largest lane serial.
    for (item, tokens) in items.iter_mut().zip([384, 768, 1024]) {
        item.tokens = tokens;
    }
    let steps = plan_cohort_wave(PrefillBatch::Auto, &graphs, &items, false);
    assert!(
        matches!(steps.as_slice(), [CohortStep::Serial(0), CohortStep::Packed { turn_indices, .. }] if turn_indices == &[1, 2])
    );
}

#[test]
fn auto_can_beat_an_affordable_terminal_pack_by_leaving_its_tail_ready() {
    let graphs = [
        bg("terminal_packed_prefill4x2048", 4, 2048),
        bg("terminal_packed_prefill4x4096", 4, 4096),
    ];
    let items = [(0, 1024), (1, 1024), (2, 128)].map(|(slot, tokens)| CohortTurnItem {
        slot,
        tokens,
        sample: true,
        is_mtp: true,
        eligible: true,
        settings_group: 0,
    });
    // Full pack: 115.0 ms vs 118.7 ms solo. Prefix plus tail: 66.8 + 23.3 ms.
    let auto = plan_cohort_wave(PrefillBatch::Auto, &graphs, &items, false);
    assert!(matches!(
        auto.as_slice(),
        [CohortStep::Packed { graph, turn_indices, .. }, CohortStep::Serial(2)]
            if graph == "terminal_packed_prefill4x2048" && turn_indices == &[0, 1]
    ));
    let required = plan_cohort_wave(PrefillBatch::Require, &graphs, &items, false);
    assert!(matches!(
        required.as_slice(),
        [CohortStep::Packed { graph, turn_indices, .. }]
            if graph == "terminal_packed_prefill4x4096" && turn_indices == &[0, 1, 2]
    ));
}

#[test]
fn cohort_wave_respects_cost_guard_in_auto_and_forces_pack_in_require() {
    let rows = vec![
        execution("packed_prefill32x4096", "prefill", 32, 4096, 4096),
        execution(
            "terminal_packed_prefill32x4096",
            "terminal_prefill",
            32,
            4096,
            4096,
        ),
    ];
    let graphs = BatchGraph::from_execution(&rows);
    // Two tiny 128-token terminal turns: solo cost 2 * 23.3 = 46.6 ms < 115.0 ms (4096).
    let items = vec![
        CohortTurnItem {
            slot: 0,
            tokens: 128,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        },
        CohortTurnItem {
            slot: 1,
            tokens: 128,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        },
    ];
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &graphs, &items, false),
        vec![CohortStep::Serial(0), CohortStep::Serial(1)],
        "Auto refuses a packed graph dearer than solo rungs"
    );
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Require, &graphs, &items, false),
        vec![CohortStep::Packed {
            graph: "terminal_packed_prefill32x4096".to_string(),
            batch_capacity: 32,
            token_capacity: 4096,
            sample: true,
            is_mtp: true,
            turn_indices: vec![0, 1],
        }],
        "Require packs whenever a declared wide graph holds >= 2 lanes"
    );
}

#[test]
fn default_max_query_tokens_matches_dsv41_recipe_shapes() {
    let cases = [
        // Dense-packing shapes (`batch * 128 == tokens`) and `< 2048` stay capped at 1024.
        (4, 512, 512),
        (4, 1_024, 1_024),
        (8, 1_024, 1_024),
        (16, 2_048, 1_024),
        (16, 4_096, 1_024),
        (32, 4_096, 1_024),
        (16, 8_192, 1_024),
        (64, 8_192, 1_024),
        // Suffix-packing shapes (`batch <= 8 && tokens >= 2048 && batch * 128 < tokens`)
        // and `tokens >= 16384` match `packed_prefill_max_query_tokens == 2048`.
        (4, 2_048, 2_048),
        (8, 2_048, 2_048),
        (4, 4_096, 2_048),
        (8, 4_096, 2_048),
        (8, 8_192, 2_048),
        (64, 16_384, 2_048),
    ];
    for (batch, tokens, expected) in cases {
        assert_eq!(
            BatchGraph::default_max_query_tokens(batch, tokens),
            expected,
            "mismatch for packed shape {batch}x{tokens}"
        );
    }
}

#[test]
fn cohort_wave_packs_2048_chunks_on_suffix_packing_shapes_only() {
    let rows = vec![
        execution("packed_prefill4x2048", "prefill", 4, 2_048, 2_048),
        execution(
            "terminal_packed_prefill4x2048",
            "terminal_prefill",
            4,
            2_048,
            2_048,
        ),
        execution("packed_prefill4x4096", "prefill", 4, 4_096, 4_096),
        execution(
            "terminal_packed_prefill4x4096",
            "terminal_prefill",
            4,
            4_096,
            4_096,
        ),
        execution("packed_prefill32x4096", "prefill", 32, 4_096, 4_096),
        execution(
            "terminal_packed_prefill32x4096",
            "terminal_prefill",
            32,
            4_096,
            4_096,
        ),
    ];
    let graphs = BatchGraph::from_execution(&rows);
    // Two 2048-token encoder chunks pack into `packed_prefill4x4096` (not `32x4096`,
    // whose max_query_tokens remains 1024).
    let enc_items: Vec<_> = [2_048, 2_048]
        .into_iter()
        .enumerate()
        .map(|(slot, tokens)| CohortTurnItem {
            slot: slot as i64,
            tokens,
            sample: false,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &graphs, &enc_items, false),
        vec![CohortStep::Packed {
            graph: "packed_prefill4x4096".to_string(),
            batch_capacity: 4,
            token_capacity: 4_096,
            sample: false,
            is_mtp: true,
            turn_indices: vec![0, 1],
        }]
    );
    // Returning 1280 + 768 terminal suffixes pack into `terminal_packed_prefill4x2048`.
    let term_items: Vec<_> = [1_280, 768]
        .into_iter()
        .enumerate()
        .map(|(slot, tokens)| CohortTurnItem {
            slot: slot as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &graphs, &term_items, false),
        vec![CohortStep::Packed {
            graph: "terminal_packed_prefill4x2048".to_string(),
            batch_capacity: 4,
            token_capacity: 2_048,
            sample: true,
            is_mtp: true,
            turn_indices: vec![0, 1],
        }]
    );
}

fn oracle_graph_matches_mode(graph: &BatchGraph, is_mtp: bool, has_dense_split: bool) -> bool {
    let is_no_mtp = graph.speculation_enabled == Some(false) || graph.name.ends_with("-no-mtp");
    if is_mtp {
        !is_no_mtp
    } else if has_dense_split {
        is_no_mtp
    } else {
        graph.speculation_enabled != Some(true)
    }
}

fn oracle_launch_name(graph: &BatchGraph, sample: bool) -> Option<&str> {
    if sample {
        Some(graph.name.as_str())
    } else if crate::prefill_policy::is_terminal_prefill(&graph.name) {
        graph.encoder_twin.as_deref()
    } else {
        Some(graph.name.as_str())
    }
}

fn oracle_plan_cohort_wave(
    mode: PrefillBatch,
    graphs: &[BatchGraph],
    items: &[CohortTurnItem],
    enforce_shared_settings: bool,
) -> Vec<CohortStep> {
    if mode == PrefillBatch::Off || graphs.is_empty() || items.len() < 2 {
        return (0..items.len()).map(CohortStep::Serial).collect();
    }
    let has_dense_split = graphs
        .iter()
        .any(|g| g.speculation_enabled == Some(false) || g.name.ends_with("-no-mtp"));
    let fits_any_graph =
        |lanes: usize, total_tokens: usize, longest_lane: usize, sample: bool, is_mtp: bool| {
            graphs.iter().any(|g| {
                oracle_graph_matches_mode(g, is_mtp, has_dense_split)
                    && oracle_launch_name(g, sample).is_some()
                    && g.batch >= lanes.max(2) as u64
                    && g.tokens >= total_tokens as u64
                    && g.max_query_tokens >= longest_lane as u64
            })
        };
    let select_graph =
        |lanes: usize, tokens: usize, max_lane_tokens: usize, sample: bool, is_mtp: bool| {
            if lanes < 2 || tokens == 0 || max_lane_tokens == 0 {
                return None;
            }
            graphs
                .iter()
                .filter(|g| oracle_graph_matches_mode(g, is_mtp, has_dense_split))
                .filter(|g| {
                    g.batch >= lanes as u64
                        && g.tokens >= tokens as u64
                        && g.max_query_tokens >= max_lane_tokens as u64
                })
                .filter_map(|g| Some((g.tokens, g.batch, oracle_launch_name(g, sample)?)))
                .min()
                .map(|(tokens, batch, name)| (name, batch, tokens))
        };

    let n = items.len();
    let mut done = vec![false; n];
    let mut steps = Vec::with_capacity(n);
    let mut remaining = n;
    while remaining > 0 {
        let mut ready: Vec<usize> = Vec::new();
        for i in 0..n {
            if done[i] {
                continue;
            }
            let slot = items[i].slot;
            if !ready.iter().any(|&r| items[r].slot == slot) {
                ready.push(i);
            }
        }
        let mut drained_serial = false;
        for &idx in &ready {
            let item = items[idx];
            let packable = item.eligible
                && item.tokens > 0
                && fits_any_graph(2, item.tokens, item.tokens, item.sample, item.is_mtp);
            if !packable {
                done[idx] = true;
                remaining -= 1;
                steps.push(CohortStep::Serial(idx));
                drained_serial = true;
            }
        }
        if drained_serial {
            continue;
        }
        let head = ready[0];
        let head_item = items[head];
        let mut group = vec![head];
        let mut sum_tokens = head_item.tokens;
        let mut max_lane_tokens = head_item.tokens;
        let mut min_q = u64::MAX;
        let mut max_q = 0u64;
        let mut has_explicit_cap = false;
        for g in graphs {
            if g.batch >= 2
                && oracle_graph_matches_mode(g, head_item.is_mtp, has_dense_split)
                && oracle_launch_name(g, head_item.sample).is_some()
            {
                min_q = min_q.min(g.max_query_tokens);
                max_q = max_q.max(g.max_query_tokens);
                if g.max_query_tokens < BatchGraph::default_max_query_tokens(g.batch, g.tokens) {
                    has_explicit_cap = true;
                }
            }
        }
        let multi_width = has_explicit_cap && min_q < max_q;
        let oracle_tier = |tok: usize| -> u64 {
            graphs
                .iter()
                .filter(|g| {
                    oracle_graph_matches_mode(g, head_item.is_mtp, has_dense_split)
                        && oracle_launch_name(g, head_item.sample).is_some()
                        && g.batch >= 2
                        && g.tokens >= tok as u64
                        && g.max_query_tokens >= tok as u64
                })
                .map(|g| g.max_query_tokens)
                .min()
                .unwrap_or(u64::MAX)
        };
        if !multi_width {
            for &idx in &ready[1..] {
                let cand = items[idx];
                if cand.sample != head_item.sample || cand.is_mtp != head_item.is_mtp {
                    continue;
                }
                if head_item.sample
                    && enforce_shared_settings
                    && cand.settings_group != head_item.settings_group
                {
                    continue;
                }
                let next_sum = sum_tokens.saturating_add(cand.tokens);
                let next_max = max_lane_tokens.max(cand.tokens);
                if !fits_any_graph(
                    group.len() + 1,
                    next_sum,
                    next_max,
                    head_item.sample,
                    head_item.is_mtp,
                ) {
                    continue;
                }
                group.push(idx);
                sum_tokens = next_sum;
                max_lane_tokens = next_max;
            }
        } else {
            let head_tier = oracle_tier(head_item.tokens);
            let mut smaller: Vec<(u64, usize)> = Vec::new();
            let mut larger: Vec<(u64, usize)> = Vec::new();
            for &idx in &ready[1..] {
                let cand = items[idx];
                if cand.sample != head_item.sample || cand.is_mtp != head_item.is_mtp {
                    continue;
                }
                if head_item.sample
                    && enforce_shared_settings
                    && cand.settings_group != head_item.settings_group
                {
                    continue;
                }
                let cand_tier = oracle_tier(cand.tokens);
                if cand_tier == head_tier {
                    let next_sum = sum_tokens.saturating_add(cand.tokens);
                    let next_max = max_lane_tokens.max(cand.tokens);
                    if fits_any_graph(
                        group.len() + 1,
                        next_sum,
                        next_max,
                        head_item.sample,
                        head_item.is_mtp,
                    ) {
                        group.push(idx);
                        sum_tokens = next_sum;
                        max_lane_tokens = next_max;
                    }
                } else if cand_tier < head_tier {
                    smaller.push((cand_tier, idx));
                } else {
                    larger.push((cand_tier, idx));
                }
            }
            smaller.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, idx) in &smaller {
                let cand = items[idx];
                let next_sum = sum_tokens.saturating_add(cand.tokens);
                let next_max = max_lane_tokens.max(cand.tokens);
                if fits_any_graph(
                    group.len() + 1,
                    next_sum,
                    next_max,
                    head_item.sample,
                    head_item.is_mtp,
                ) {
                    group.push(idx);
                    sum_tokens = next_sum;
                    max_lane_tokens = next_max;
                }
            }
            if group.len() < 2 {
                larger.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut locked_tier: Option<u64> = None;
                for &(cand_tier, idx) in &larger {
                    if locked_tier.is_some_and(|t| cand_tier > t) {
                        break;
                    }
                    let cand = items[idx];
                    let next_sum = sum_tokens.saturating_add(cand.tokens);
                    let next_max = max_lane_tokens.max(cand.tokens);
                    if fits_any_graph(
                        group.len() + 1,
                        next_sum,
                        next_max,
                        head_item.sample,
                        head_item.is_mtp,
                    ) {
                        group.push(idx);
                        sum_tokens = next_sum;
                        max_lane_tokens = next_max;
                        locked_tier.get_or_insert(cand_tier);
                    }
                }
            }
        }
        let solo =
            |idx: usize| modeled_base_tenths_ms(solo_bucket(items[idx].tokens), head_item.sample);
        let choose = |lanes, tokens, longest, solo_cost| {
            select_graph(lanes, tokens, longest, head_item.sample, head_item.is_mtp).filter(
                |&(_, _, cap)| {
                    mode == PrefillBatch::Require
                        || modeled_base_tenths_ms(cap, head_item.sample) < solo_cost
                },
            )
        };
        let solo_cost = if mode == PrefillBatch::Auto && group.len() >= 2 {
            group.iter().map(|&idx| solo(idx)).sum()
        } else {
            0
        };
        let mut selected = choose(group.len(), sum_tokens, max_lane_tokens, solo_cost);
        if mode == PrefillBatch::Auto && group.len() > 2 {
            let mut ceiling = selected.map_or_else(
                || solo(head) + group[1..].iter().map(|&idx| solo(idx)).max().unwrap(),
                |(_, _, cap)| modeled_base_tenths_ms(cap, head_item.sample),
            );
            let mut keep = group.len();
            let last_solo = solo(*group.last().unwrap());
            let (mut tokens, mut longest, mut cost) = (0, 0, 0);
            for (i, &idx) in group[..group.len() - 1].iter().enumerate() {
                tokens += items[idx].tokens;
                longest = longest.max(items[idx].tokens);
                cost += solo(idx);
                let tail = solo_cost - cost;
                let prefix_floor = modeled_base_tenths_ms(tokens as u64, head_item.sample);
                if prefix_floor + last_solo >= ceiling {
                    break;
                }
                if i == 0 || prefix_floor + tail >= ceiling {
                    continue;
                }
                if let Some(graph) = choose(i + 1, tokens, longest, cost) {
                    let price = modeled_base_tenths_ms(graph.2, head_item.sample) + tail;
                    if price < ceiling {
                        ceiling = price;
                        selected = Some(graph);
                        keep = i + 1;
                    }
                }
            }
            group.truncate(keep);
        }
        if let Some((graph, batch_capacity, token_capacity)) = selected {
            if multi_width {
                group.sort_unstable();
            }
            for &idx in &group {
                done[idx] = true;
                remaining -= 1;
            }
            steps.push(CohortStep::Packed {
                graph: graph.to_owned(),
                batch_capacity,
                token_capacity,
                sample: head_item.sample,
                is_mtp: head_item.is_mtp,
                turn_indices: group,
            });
        } else {
            done[head] = true;
            remaining -= 1;
            steps.push(CohortStep::Serial(head));
        }
    }
    steps
}

#[test]
fn plan_cohort_wave_matches_unindexed_oracle_across_dsv41_and_edge_cases() {
    let base_shapes = [
        (4u64, 512u64),
        (4, 1_024),
        (8, 1_024),
        (4, 2_048),
        (8, 2_048),
        (16, 2_048),
        (4, 4_096),
        (8, 4_096),
        (16, 4_096),
        (32, 4_096),
    ];
    let wide_graphs: Vec<BatchGraph> = base_shapes
        .into_iter()
        .map(|(b, t)| BatchGraph {
            name: format!("terminal_packed_prefill{b}x{t}"),
            batch: b,
            tokens: t,
            max_query_tokens: BatchGraph::default_max_query_tokens(b, t),
            encoder_twin: Some(format!("packed_prefill{b}x{t}")),
            speculation_enabled: None,
        })
        .collect();
    let mut split_and_narrow_graphs = wide_graphs.clone();
    for &(b, t) in &base_shapes[..5] {
        split_and_narrow_graphs.push(BatchGraph {
            name: format!("terminal_packed_prefill{b}x{t}-no-mtp"),
            batch: b,
            tokens: t,
            max_query_tokens: BatchGraph::default_max_query_tokens(b, t),
            encoder_twin: Some(format!("packed_prefill{b}x{t}-no-mtp")),
            speculation_enabled: Some(false),
        });
        split_and_narrow_graphs.push(BatchGraph {
            name: format!("narrow-terminal_packed_prefill{b}x{t}"),
            batch: b,
            tokens: t,
            max_query_tokens: BatchGraph::default_max_query_tokens(b, t),
            encoder_twin: Some(format!("narrow-packed_prefill{b}x{t}")),
            speculation_enabled: Some(true),
        });
    }
    split_and_narrow_graphs.push(BatchGraph {
        name: "narrow-terminal_packed_prefill4x512".into(),
        batch: 4,
        tokens: 512,
        max_query_tokens: 512,
        encoder_twin: None,
        speculation_enabled: None,
    });
    split_and_narrow_graphs.push(BatchGraph {
        name: "packed_prefill4x512".into(),
        batch: 4,
        tokens: 512,
        max_query_tokens: 512,
        encoder_twin: None,
        speculation_enabled: None,
    });
    // Verify launch_name parity across all graph variants.
    for g in &split_and_narrow_graphs {
        for sample in [false, true] {
            assert_eq!(
                g.launch_name(sample),
                oracle_launch_name(g, sample),
                "launch_name({}, sample={sample})",
                g.name
            );
        }
    }

    // Force overflow (> 48 bucket entries) graph catalog too.
    let mut huge_graphs = Vec::with_capacity(60);
    for i in 0..30u64 {
        huge_graphs.push(BatchGraph {
            name: format!("terminal_packed_prefill{}x{}", 2 + (i % 16), 256 + i * 128),
            batch: 2 + (i % 16),
            tokens: 256 + i * 128,
            max_query_tokens: 256 + i * 64,
            encoder_twin: Some(format!("packed_prefill{}x{}", 2 + (i % 16), 256 + i * 128)),
            speculation_enabled: None,
        });
    }

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let catalogs = [
        &wide_graphs[..],
        &split_and_narrow_graphs[..],
        &huge_graphs[..],
    ];
    let token_pool = [
        0usize, 16, 64, 128, 250, 384, 512, 768, 1_024, 1_536, 2_048, 3_072, 4_096, 5_000,
    ];
    for case in 0..180usize {
        let graphs = catalogs[case % catalogs.len()];
        let mode = match case % 3 {
            0 => PrefillBatch::Auto,
            1 => PrefillBatch::Require,
            _ => PrefillBatch::Off,
        };
        let enforce_shared = (case / 3) % 2 == 1;
        let distinct = case % 4 != 0;
        let len = match case % 5 {
            0 => 2,
            1 => 16,
            2 => 32,
            3 => 48,
            _ => 72, // exceeds 64 inline state/solo capacity
        };
        let mut items = Vec::with_capacity(len);
        for i in 0..len {
            let slot = if case % 17 == 0 {
                // Exercise negative and >= 512 overflow slots (with duplicates).
                match i % 4 {
                    0 => -1 - (i as i64 / 4),
                    1 => 512 + (i as i64 % 5),
                    2 => 10_000 + (i as i64 % 3),
                    _ => (i as i64) % 8,
                }
            } else if distinct {
                i as i64
            } else {
                (next_u64() % 12) as i64
            };
            items.push(CohortTurnItem {
                slot,
                tokens: token_pool[(next_u64() as usize) % token_pool.len()],
                sample: (next_u64() & 1) != 0,
                is_mtp: (next_u64() & 3) != 0,
                eligible: (next_u64() % 7) != 0,
                settings_group: next_u64() % 3,
            });
        }
        let got = plan_cohort_wave(mode, graphs, &items, enforce_shared);
        let want = oracle_plan_cohort_wave(mode, graphs, &items, enforce_shared);
        assert_eq!(
            got, want,
            "case {case} mismatch (len={len}, distinct={distinct})"
        );
    }
}

#[test]
fn served_compact_packed_terminal_prefill_populates_wide_and_narrow_lists_with_per_lane_cap() {
    let mut rows = vec![
        execution("prefill256", "prefill", 1, 256, 0),
        execution("prefill512", "prefill", 1, 512, 0),
        execution("terminal_prefill512", "terminal_prefill", 1, 512, 0),
        execution("narrow-prefill256", "prefill", 1, 256, 0),
        execution("narrow-prefill512", "prefill", 1, 512, 0),
        execution("narrow-terminal_prefill512", "terminal_prefill", 1, 512, 0),
    ];
    for prefix in ["", "narrow-"] {
        for (batch, width, packed) in [
            (4, 128, 512),
            (8, 128, 1024),
            (16, 128, 1024),
            (16, 128, 2048),
        ] {
            rows.push(execution(
                &format!("{prefix}packed-terminal-prefill-b{batch}-w{width}-p{packed}"),
                "terminal_prefill",
                batch,
                width,
                packed,
            ));
        }
    }
    let wide = BatchGraph::from_execution(&rows);
    assert_eq!(
        wide.iter()
            .map(|g| (g.name.as_str(), g.batch, g.tokens, g.max_query_tokens))
            .collect::<Vec<_>>(),
        vec![
            ("packed-terminal-prefill-b4-w128-p512", 4, 512, 128),
            ("packed-terminal-prefill-b8-w128-p1024", 8, 1024, 128),
            ("packed-terminal-prefill-b16-w128-p1024", 16, 1024, 128),
            ("packed-terminal-prefill-b16-w128-p2048", 16, 2048, 128),
        ],
        "wide prefill_batches must admit only wide packed-terminal-prefill graphs with w=128 cap"
    );
    let narrow = BatchGraph::from_execution_narrow(&rows);
    assert_eq!(
        narrow
            .iter()
            .map(|g| (g.name.as_str(), g.batch, g.tokens, g.max_query_tokens))
            .collect::<Vec<_>>(),
        vec![
            ("narrow-packed-terminal-prefill-b4-w128-p512", 4, 512, 128),
            ("narrow-packed-terminal-prefill-b8-w128-p1024", 8, 1024, 128),
            (
                "narrow-packed-terminal-prefill-b16-w128-p1024",
                16,
                1024,
                128
            ),
            (
                "narrow-packed-terminal-prefill-b16-w128-p2048",
                16,
                2048,
                128
            ),
        ],
        "narrow_prefill_batches must admit only narrow-packed-terminal-prefill graphs"
    );
    // 16 x 91-token sampling lanes pack cleanly into b16-w128-p2048;
    // 16 x 50-token sampling lanes pack tightly into b16-w128-p1024;
    // any lane > 128 tokens or non-sampling (sample=false) stays serial.
    let short_91: Vec<CohortTurnItem> = (0..16)
        .map(|i| CohortTurnItem {
            slot: i,
            tokens: 91,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &short_91, false),
        vec![CohortStep::Packed {
            graph: "packed-terminal-prefill-b16-w128-p2048".to_string(),
            batch_capacity: 16,
            token_capacity: 2048,
            turn_indices: (0..16).collect(),
            sample: true,
            is_mtp: true,
        }]
    );
    let short_50: Vec<CohortTurnItem> = (0..16)
        .map(|i| CohortTurnItem {
            slot: i,
            tokens: 50,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &short_50, false),
        vec![CohortStep::Packed {
            graph: "packed-terminal-prefill-b16-w128-p1024".to_string(),
            batch_capacity: 16,
            token_capacity: 1024,
            turn_indices: (0..16).collect(),
            sample: true,
            is_mtp: true,
        }]
    );
    let long_512: Vec<CohortTurnItem> = (0..4)
        .map(|i| CohortTurnItem {
            slot: i,
            tokens: 512,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &long_512, false),
        (0..4).map(CohortStep::Serial).collect::<Vec<_>>()
    );
    let non_sampling: Vec<CohortTurnItem> = (0..4)
        .map(|i| CohortTurnItem {
            slot: i,
            tokens: 91,
            sample: false,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &non_sampling, false),
        (0..4).map(CohortStep::Serial).collect::<Vec<_>>()
    );
}

#[test]
fn served_packed_prefill_caps_max_query_tokens_and_guards_compact_terminal_launch_name() {
    let rows = vec![
        execution(
            "terminal_packed_prefill4x512",
            "terminal_prefill",
            4,
            512,
            512,
        ),
        execution(
            "terminal_packed_prefill4x2048",
            "terminal_prefill",
            4,
            2048,
            2048,
        ),
        execution(
            "terminal_packed_prefill16x1024",
            "terminal_prefill",
            16,
            128,
            1024,
        ),
        execution(
            "terminal_packed_prefill32x4096",
            "terminal_prefill",
            32,
            4096,
            4096,
        ),
    ];
    let got: Vec<(String, u64, u64)> = BatchGraph::from_execution(&rows)
        .into_iter()
        .map(|g| (g.name, g.tokens, g.max_query_tokens))
        .collect();
    assert_eq!(
        got,
        vec![
            ("terminal_packed_prefill4x512".to_string(), 512, 512),
            ("terminal_packed_prefill16x1024".to_string(), 1024, 128),
            ("terminal_packed_prefill4x2048".to_string(), 2048, 2048),
            ("terminal_packed_prefill32x4096".to_string(), 4096, 1024),
        ]
    );
    for name in [
        "packed-terminal-prefill-b4-w128-p512",
        "narrow-packed-terminal-prefill-b4-w128-p512",
    ] {
        let compact = bg(name, 4, 512);
        assert_eq!(compact.launch_name(true), Some(name));
        assert_eq!(
            compact.launch_name(false),
            None,
            "terminal-only compact packed graph {name} has no encoder twin for sample=false"
        );
    }
}

#[test]
fn multi_width_recipes159_catalog_avoids_mix_poisoning_and_keeps_opportunistic_fallback() {
    let rows: Vec<_> = [
        (2, 128, 256),
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
        (8, 256, 2048),
        (4, 512, 2048),
        (2, 1024, 2048),
    ]
    .into_iter()
    .map(|(b, w, p)| {
        execution(
            &format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
            "terminal_prefill",
            b,
            w,
            p,
        )
    })
    .collect();
    let wide = BatchGraph::from_execution(&rows);
    assert!(PackedWidthTiers::build(&wide).any_multiple_tiers());

    let mk = |toks: &[usize]| -> Vec<CohortTurnItem> {
        toks.iter()
            .enumerate()
            .map(|(i, &tokens)| CohortTurnItem {
                slot: i as i64,
                tokens,
                sample: true,
                is_mtp: true,
                eligible: true,
                settings_group: 0,
            })
            .collect()
    };

    // 1. Short head followed by interleaved 900-tok turns: head (80) stays
    // in the w=128 tier (`b8-w128-p1024`) instead of grabbing index 1 (900)
    // and collapsing max_batch from 16 to 2; the two 900-tok turns then
    // pack cleanly into `b2-w1024-p2048` (1,800 tok) in 2 waves total.
    let mixed_short_head = mk(&[80, 900, 80, 900, 80, 80, 80, 80]);
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &mixed_short_head, false),
        vec![
            CohortStep::Packed {
                graph: "packed-terminal-prefill-b8-w128-p1024".to_string(),
                batch_capacity: 8,
                token_capacity: 1024,
                sample: true,
                is_mtp: true,
                turn_indices: vec![0, 2, 4, 5, 6, 7],
            },
            CohortStep::Packed {
                graph: "packed-terminal-prefill-b2-w1024-p2048".to_string(),
                batch_capacity: 2,
                token_capacity: 2048,
                sample: true,
                is_mtp: true,
                turn_indices: vec![1, 3],
            },
        ]
    );

    // 2. Long head (900) ahead of short turns and a trailing 900-tok peer:
    // pairs [0, 9] into `b2-w1024-p2048` (1,800 tok) instead of grabbing
    // index 1 (80) and stranding index 9 as a third serial wave.
    let mixed_long_head = mk(&[900, 80, 80, 80, 80, 80, 80, 80, 80, 900]);
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &mixed_long_head, false),
        vec![
            CohortStep::Packed {
                graph: "packed-terminal-prefill-b2-w1024-p2048".to_string(),
                batch_capacity: 2,
                token_capacity: 2048,
                sample: true,
                is_mtp: true,
                turn_indices: vec![0, 9],
            },
            CohortStep::Packed {
                graph: "packed-terminal-prefill-b8-w128-p1024".to_string(),
                batch_capacity: 8,
                token_capacity: 1024,
                sample: true,
                is_mtp: true,
                turn_indices: vec![1, 2, 3, 4, 5, 6, 7, 8],
            },
        ]
    );

    // 3. Lone short turn + lone wide turn still opportunistically pair into
    // `b2-w1024-p2048` (66.8 ms < 23.3 + 47.7 = 71.0 ms serial).
    let lone_pair = mk(&[80, 900]);
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &lone_pair, false),
        vec![CohortStep::Packed {
            graph: "packed-terminal-prefill-b2-w1024-p2048".to_string(),
            batch_capacity: 2,
            token_capacity: 2048,
            sample: true,
            is_mtp: true,
            turn_indices: vec![0, 1],
        }]
    );

    // 4. Relative `StepWork::prefill` order invariant holds even when
    // descending smaller-tier top-up picks a later index before an earlier one.
    let top_up = mk(&[900, 80, 400]);
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &wide, &top_up, false),
        vec![
            CohortStep::Packed {
                graph: "packed-terminal-prefill-b2-w1024-p2048".to_string(),
                batch_capacity: 2,
                token_capacity: 2048,
                sample: true,
                is_mtp: true,
                turn_indices: vec![0, 2],
            },
            CohortStep::Serial(1),
        ]
    );
}

#[test]
fn packed_width_tiers_unifies_inline_overflow_and_legacy_sub_window_gate() {
    // 1. Export 1f compact single-width catalog (all w=128): single tier -> false.
    let export1f: Vec<BatchGraph> = [(2u64, 256u64), (4, 512), (8, 1024), (16, 1024), (16, 2048)]
        .into_iter()
        .map(|(b, p)| BatchGraph {
            name: format!("packed-terminal-prefill-b{b}-w128-p{p}"),
            batch: b,
            tokens: p,
            max_query_tokens: 128,
            encoder_twin: None,
            speculation_enabled: None,
        })
        .collect();
    let export1f_tiers = PackedWidthTiers::build(&export1f);
    assert!(
        !export1f_tiers.any_multiple_tiers(),
        "single-width Export 1f catalog must stay on FIFO fast path"
    );
    assert_eq!(export1f_tiers.boot_summary(), "single-tier FIFO");

    // 2. Legacy shape-derived C64/C1024 catalog (`default_max_query_tokens`
    //    yields {512, 1024, 2048}, zero explicit sub-window caps): false.
    let legacy_c64: Vec<BatchGraph> = [
        (4u64, 512u64),
        (4, 1024),
        (8, 1024),
        (4, 2048),
        (8, 2048),
        (16, 2048),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (32, 4096),
    ]
    .into_iter()
    .map(|(b, t)| bg(&format!("terminal_packed_prefill{b}x{t}"), b, t))
    .collect();
    let legacy_tiers = PackedWidthTiers::build(&legacy_c64);
    assert!(
        !legacy_tiers.any_multiple_tiers(),
        "legacy shape-derived C64 catalog must stay on FIFO fast path"
    );

    // 3. Overflow path (> INLINE_WIDTH_TIERS = 8 distinct tiers) + dense split:
    //    must match brute-force scan across all 4 `(sample, is_mtp)` buckets.
    let mut many_tiers: Vec<BatchGraph> = (1u64..=12)
        .map(|k| {
            let w = k * 64;
            BatchGraph {
                name: format!("terminal_packed_tier_w{w}"),
                batch: 4,
                tokens: 2048,
                max_query_tokens: w,
                encoder_twin: Some(format!("packed_tier_w{w}")),
                speculation_enabled: Some(true),
            }
        })
        .collect();
    many_tiers.push(BatchGraph {
        name: "terminal_packed_dense_w128-no-mtp".to_string(),
        batch: 4,
        tokens: 1024,
        max_query_tokens: 128,
        encoder_twin: None,
        speculation_enabled: Some(false),
    });
    let tiers = PackedWidthTiers::build(&many_tiers);
    assert!(tiers.has_multiple_tiers(PackedWidthTiers::bucket_idx(true, true)));
    assert!(tiers.has_multiple_tiers(PackedWidthTiers::bucket_idx(false, true)));
    assert!(!tiers.has_multiple_tiers(PackedWidthTiers::bucket_idx(true, false)));
    assert!(!tiers.has_multiple_tiers(PackedWidthTiers::bucket_idx(false, false)));
    // Overflow migration must clear stale inline slots and inline_len.
    for sample in [false, true] {
        let b = PackedWidthTiers::bucket_idx(sample, true);
        assert_eq!(tiers.overflow[b].len(), 12);
        assert_eq!(tiers.inline_len[b], 0);
        assert!(tiers.inline[b].iter().all(|&entry| entry == (0, 0)));
    }
    assert!(
        tiers.boot_summary().starts_with("multi-width (")
            && tiers.boot_summary().contains("terminal+mtp=[64,128,"),
        "unexpected boot summary: {}",
        tiers.boot_summary()
    );

    let has_dense_split = batch_graph_has_dense_split(&many_tiers);
    for sample in [false, true] {
        for is_mtp in [false, true] {
            let bucket = PackedWidthTiers::bucket_idx(sample, is_mtp);
            for tokens in [1usize, 64, 65, 128, 129, 512, 768, 769, 2048] {
                let expected = many_tiers
                    .iter()
                    .filter(|g| {
                        let flags = batch_graph_mode_flags(g, has_dense_split);
                        flags[usize::from(is_mtp)]
                            && g.launch_name(sample).is_some()
                            && g.batch >= 2
                            && g.tokens >= tokens as u64
                            && g.max_query_tokens >= tokens as u64
                    })
                    .map(|g| g.max_query_tokens)
                    .min()
                    .unwrap_or(u64::MAX);
                assert_eq!(
                    tiers.tightest_tier(bucket, tokens),
                    expected,
                    "mismatch for sample={sample} is_mtp={is_mtp} tokens={tokens}"
                );
            }
        }
    }
}

#[test]
fn multi_width_cohort_invariants_hold_independently_on_recipes159_and_legacy_catalogs() {
    // Independent pure-FIFO reference planner (unaware of width tiers) to
    // test both semantic invariants on `recipes#159` and bit-exact FIFO
    // parity on legacy C64/C1024 and single-width Export 1f catalogs.
    fn pure_fifo_plan(
        mode: PrefillBatch,
        graphs: &[BatchGraph],
        items: &[CohortTurnItem],
        enforce_shared: bool,
    ) -> Vec<CohortStep> {
        if mode == PrefillBatch::Off || graphs.is_empty() || items.len() < 2 {
            return (0..items.len()).map(CohortStep::Serial).collect();
        }
        let has_dense_split = batch_graph_has_dense_split(graphs);
        let fits_any = |lanes: usize, total: usize, longest: usize, sample: bool, is_mtp: bool| {
            graphs.iter().any(|g| {
                batch_graph_mode_flags(g, has_dense_split)[usize::from(is_mtp)]
                    && g.launch_name(sample).is_some()
                    && g.batch >= lanes.max(2) as u64
                    && g.tokens >= total as u64
                    && g.max_query_tokens >= longest as u64
            })
        };
        let select = |lanes: usize, total: usize, longest: usize, sample: bool, is_mtp: bool| {
            graphs
                .iter()
                .filter_map(|g| {
                    let name = g.launch_name(sample)?;
                    let ok = batch_graph_mode_flags(g, has_dense_split)[usize::from(is_mtp)]
                        && lanes >= 2
                        && g.batch >= lanes as u64
                        && g.tokens >= total as u64
                        && g.max_query_tokens >= longest as u64;
                    ok.then_some((g.tokens, g.batch, name))
                })
                .min()
                .map(|(t, b, n)| (n, b, t))
        };
        let mut done = vec![false; items.len()];
        let mut rem = items.len();
        let mut steps = Vec::new();
        while rem > 0 {
            let mut ready = Vec::new();
            let mut seen_slots = Vec::new();
            for (i, it) in items.iter().enumerate() {
                if !done[i] && !seen_slots.contains(&it.slot) {
                    seen_slots.push(it.slot);
                    ready.push(i);
                }
            }
            let mut drained = false;
            for &idx in &ready {
                let it = items[idx];
                if !(it.eligible
                    && it.tokens > 0
                    && fits_any(2, it.tokens, it.tokens, it.sample, it.is_mtp))
                {
                    done[idx] = true;
                    rem -= 1;
                    steps.push(CohortStep::Serial(idx));
                    drained = true;
                }
            }
            if drained {
                continue;
            }
            let head = ready[0];
            let hi = items[head];
            let mut group = vec![head];
            let mut sum = hi.tokens;
            let mut max_q = hi.tokens;
            for &idx in &ready[1..] {
                let c = items[idx];
                if c.sample != hi.sample || c.is_mtp != hi.is_mtp {
                    continue;
                }
                if hi.sample && enforce_shared && c.settings_group != hi.settings_group {
                    continue;
                }
                if fits_any(
                    group.len() + 1,
                    sum + c.tokens,
                    max_q.max(c.tokens),
                    hi.sample,
                    hi.is_mtp,
                ) {
                    group.push(idx);
                    sum += c.tokens;
                    max_q = max_q.max(c.tokens);
                }
            }
            let solo = |i: usize| modeled_base_tenths_ms(solo_bucket(items[i].tokens), hi.sample);
            let choose = |lanes, toks, lq, sc| {
                select(lanes, toks, lq, hi.sample, hi.is_mtp).filter(|&(_, _, cap)| {
                    mode == PrefillBatch::Require || modeled_base_tenths_ms(cap, hi.sample) < sc
                })
            };
            let full_solo: u64 = group.iter().map(|&i| solo(i)).sum();
            let mut chosen = choose(group.len(), sum, max_q, full_solo);
            if mode == PrefillBatch::Auto && group.len() > 2 {
                let mut ceiling = chosen.map_or_else(
                    || solo(group[0]) + group[1..].iter().map(|&i| solo(i)).max().unwrap(),
                    |g| modeled_base_tenths_ms(g.2, hi.sample),
                );
                let mut best_keep = group.len();
                for keep in 2..group.len() {
                    let psum: usize = group[..keep].iter().map(|&i| items[i].tokens).sum();
                    let pmax = group[..keep]
                        .iter()
                        .map(|&i| items[i].tokens)
                        .max()
                        .unwrap();
                    let psolo: u64 = group[..keep].iter().map(|&i| solo(i)).sum();
                    let tail = full_solo - psolo;
                    if let Some(g) = choose(keep, psum, pmax, psolo) {
                        let tot = modeled_base_tenths_ms(g.2, hi.sample) + tail;
                        if tot < ceiling {
                            ceiling = tot;
                            best_keep = keep;
                            chosen = Some(g);
                        }
                    }
                }
                group.truncate(best_keep);
            }
            if let Some((gname, bcap, tcap)) = chosen {
                for &idx in &group {
                    done[idx] = true;
                    rem -= 1;
                }
                steps.push(CohortStep::Packed {
                    graph: gname.to_string(),
                    batch_capacity: bcap,
                    token_capacity: tcap,
                    sample: hi.sample,
                    is_mtp: hi.is_mtp,
                    turn_indices: group,
                });
            } else {
                done[head] = true;
                rem -= 1;
                steps.push(CohortStep::Serial(head));
            }
        }
        steps
    }

    fn verify_independent_invariants(
        mode: PrefillBatch,
        graphs: &[BatchGraph],
        items: &[CohortTurnItem],
        steps: &[CohortStep],
        enforce_shared: bool,
    ) -> u64 {
        let mut seen = vec![false; items.len()];
        let mut last_slot_idx: std::collections::HashMap<i64, usize> =
            std::collections::HashMap::new();
        let mut total_cost = 0u64;
        let has_dense_split = batch_graph_has_dense_split(graphs);
        for step in steps {
            match step {
                CohortStep::Serial(idx) => {
                    assert!(!seen[*idx], "duplicate turn index {idx}");
                    seen[*idx] = true;
                    let it = items[*idx];
                    if let Some(&prev) = last_slot_idx.get(&it.slot) {
                        assert!(*idx > prev, "per-slot causal violation");
                    }
                    last_slot_idx.insert(it.slot, *idx);
                    total_cost += modeled_base_tenths_ms(solo_bucket(it.tokens), it.sample);
                }
                CohortStep::Packed {
                    graph,
                    batch_capacity,
                    token_capacity,
                    sample,
                    is_mtp,
                    turn_indices,
                } => {
                    assert!(turn_indices.len() >= 2);
                    assert!(
                        turn_indices.windows(2).all(|w| w[0] < w[1]),
                        "turn_indices must be strictly ascending"
                    );
                    let g = graphs
                        .iter()
                        .find(|g| g.launch_name(*sample) == Some(graph.as_str()))
                        .expect("packed graph must exist in catalog");
                    assert!(batch_graph_mode_flags(g, has_dense_split)[usize::from(*is_mtp)]);
                    assert_eq!(g.batch, *batch_capacity);
                    assert_eq!(g.tokens, *token_capacity);
                    let mut wave_slots = std::collections::HashSet::new();
                    let mut sum_toks = 0usize;
                    let mut max_toks = 0usize;
                    let mut solo_sum = 0u64;
                    let s0 = items[turn_indices[0]].settings_group;
                    for &idx in turn_indices {
                        assert!(!seen[idx], "duplicate turn index {idx}");
                        seen[idx] = true;
                        let it = items[idx];
                        assert!(it.eligible && it.tokens > 0);
                        assert_eq!(it.sample, *sample);
                        assert_eq!(it.is_mtp, *is_mtp);
                        if *sample && enforce_shared {
                            assert_eq!(it.settings_group, s0);
                        }
                        assert!(wave_slots.insert(it.slot), "duplicate slot in packed wave");
                        if let Some(&prev) = last_slot_idx.get(&it.slot) {
                            assert!(idx > prev, "per-slot causal violation");
                        }
                        last_slot_idx.insert(it.slot, idx);
                        sum_toks += it.tokens;
                        max_toks = max_toks.max(it.tokens);
                        solo_sum += modeled_base_tenths_ms(solo_bucket(it.tokens), it.sample);
                    }
                    assert!(turn_indices.len() as u64 <= g.batch);
                    assert!(sum_toks as u64 <= g.tokens);
                    assert!(max_toks as u64 <= g.max_query_tokens);
                    let pack_cost = modeled_base_tenths_ms(g.tokens, *sample);
                    if mode == PrefillBatch::Auto {
                        assert!(
                            pack_cost < solo_sum,
                            "Auto pack must strictly beat serial cost"
                        );
                    }
                    total_cost += pack_cost;
                }
            }
        }
        assert!(
            seen.into_iter().all(|v| v),
            "every turn must be scheduled once"
        );
        total_cost
    }

    let recipes159 = recipes159_catalog();
    let export1f = BatchGraph::from_execution(
        &[
            (2, 128, 256),
            (4, 128, 512),
            (8, 128, 1024),
            (16, 128, 1024),
            (16, 128, 2048),
        ]
        .into_iter()
        .map(|(b, w, p)| {
            execution(
                &format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
                "terminal_prefill",
                b,
                w,
                p,
            )
        })
        .collect::<Vec<_>>(),
    );
    let legacy_c64: Vec<BatchGraph> = [
        (4u64, 512u64),
        (4, 1024),
        (8, 1024),
        (4, 2048),
        (8, 2048),
        (16, 2048),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (32, 4096),
    ]
    .into_iter()
    .map(|(b, t)| bg(&format!("terminal_packed_prefill{b}x{t}"), b, t))
    .collect();

    // Deterministic PRNG covering bimodal real-trace warm-turn lengths.
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || -> usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as usize
    };
    let sample_tok = |r: usize, max_w: usize| -> usize {
        match r % 10 {
            0..=3 => 20 + (r >> 4) % 108,                     // w=128 (40%)
            4..=5 => 129 + (r >> 4) % 128,                    // w=256 (20%)
            6..=7 => 257 + (r >> 4) % 256,                    // w=512 (20%)
            8 => 513 + (r >> 4) % 512,                        // w=1024 (10%)
            _ => (513 + (r >> 4) % (max_w - 512)).min(max_w), // up to max_w
        }
    };

    // 1. Legacy C64 and Export 1f: 100% bit-exact parity with unmodified pure FIFO.
    for case in 0..40 {
        let n = 8 + (case % 25);
        let items: Vec<CohortTurnItem> = (0..n)
            .map(|i| CohortTurnItem {
                slot: if case % 4 == 0 {
                    (i % 6) as i64
                } else {
                    i as i64
                },
                tokens: sample_tok(next(), 2048),
                sample: true,
                is_mtp: true,
                eligible: true,
                settings_group: 0,
            })
            .collect();
        assert_eq!(
            plan_cohort_wave(PrefillBatch::Auto, &legacy_c64, &items, false),
            pure_fifo_plan(PrefillBatch::Auto, &legacy_c64, &items, false),
            "legacy C64 catalog must stay bit-exact with pure FIFO (case {case})"
        );
        assert_eq!(
            plan_cohort_wave(PrefillBatch::Auto, &export1f, &items, false),
            pure_fifo_plan(PrefillBatch::Auto, &export1f, &items, false),
            "Export 1f single-width catalog must stay bit-exact with pure FIFO (case {case})"
        );
    }

    // 2. `recipes#159` multi-width invariants + aggregate cost/wave win vs pure FIFO.
    let mut tiered_cost_sum = 0u64;
    let mut fifo_cost_sum = 0u64;
    let mut tiered_waves_sum = 0usize;
    let mut fifo_waves_sum = 0usize;
    for case in 0..80 {
        let n = 32;
        let mut items: Vec<CohortTurnItem> = (0..n)
            .map(|i| CohortTurnItem {
                slot: if case % 5 == 0 {
                    (i % 12) as i64
                } else {
                    i as i64
                },
                tokens: sample_tok(next(), 1024),
                sample: true,
                is_mtp: true,
                eligible: true,
                settings_group: 0,
            })
            .collect();
        // Ensure head is w=128 with >= 2 w=128 peers and an interleaved 900-tok turn on even cases.
        if case % 2 == 0 {
            items[0].tokens = 64;
            items[1].tokens = 900;
            items[2].tokens = 72;
        }
        let mode = if case % 7 == 0 {
            PrefillBatch::Require
        } else {
            PrefillBatch::Auto
        };
        let got = plan_cohort_wave(mode, &recipes159, &items, false);
        let c_got = verify_independent_invariants(mode, &recipes159, &items, &got, false);
        // Anti-starvation: first packable turn (index 0) must be in step 0.
        match &got[0] {
            CohortStep::Packed { turn_indices, .. } => {
                assert_eq!(
                    turn_indices[0], 0,
                    "oldest packable turn must stay in step 0"
                );
                // No mix-poisoning on narrow head with same-tier peers.
                if case % 2 == 0 {
                    assert!(
                        turn_indices.iter().all(|&i| items[i].tokens <= 128),
                        "w=128 head with w=128 peers must not mix-poison with 900-tok turn: {turn_indices:?}"
                    );
                }
            }
            CohortStep::Serial(idx) => assert_eq!(*idx, 0),
        }
        if mode == PrefillBatch::Auto {
            let fifo = pure_fifo_plan(mode, &recipes159, &items, false);
            let c_fifo = verify_independent_invariants(mode, &recipes159, &items, &fifo, false);
            tiered_cost_sum += c_got;
            fifo_cost_sum += c_fifo;
            tiered_waves_sum += got.len();
            fifo_waves_sum += fifo.len();
        }
    }
    assert!(
        tiered_cost_sum * 100 <= fifo_cost_sum * 90,
        "recipes#159 multi-width tiering must cut modeled cost >= 10% vs pure FIFO: tiered={tiered_cost_sum} fifo={fifo_cost_sum}"
    );
    assert!(
        tiered_waves_sum < fifo_waves_sum,
        "recipes#159 multi-width tiering must reduce total waves vs pure FIFO: tiered={tiered_waves_sum} fifo={fifo_waves_sum}"
    );
}

#[test]
fn select_piggyback_lanes_uses_per_bucket_tier_gate_on_mixed_catalogs() {
    // Mixed catalog: MTP terminal bucket (`sample=true, is_mtp=true`) declares
    // explicit sub-window caps (`recipes#159`), whereas Dense (`-no-mtp`,
    // `sample=true, is_mtp=false`) declares only legacy shape-derived widths
    // (`default_max_query_tokens` -> {512, 1024, 2048}).
    let mut catalog: Vec<BatchGraph> = [
        (16u64, 128u64, 2048u64),
        (8, 256, 2048),
        (4, 512, 2048),
        (2, 1024, 2048),
    ]
    .into_iter()
    .map(|(b, w, p)| BatchGraph {
        name: format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
        batch: b,
        tokens: p,
        max_query_tokens: w,
        encoder_twin: None,
        speculation_enabled: Some(true),
    })
    .collect();
    // Legacy shape-derived `-no-mtp` graphs (max_query_tokens == default_max_query_tokens).
    let dense_b4_p2048 = BatchGraph {
        name: "terminal_packed_prefill4x2048-no-mtp".to_string(),
        batch: 4,
        tokens: 2048,
        max_query_tokens: BatchGraph::default_max_query_tokens(4, 2048), // 2048
        encoder_twin: None,
        speculation_enabled: Some(false),
    };
    let dense_b8_p1024 = BatchGraph {
        name: "terminal_packed_prefill8x1024-no-mtp".to_string(),
        batch: 8,
        tokens: 1024,
        max_query_tokens: BatchGraph::default_max_query_tokens(8, 1024), // 512
        encoder_twin: None,
        speculation_enabled: Some(false),
    };
    catalog.push(dense_b4_p2048.clone());
    catalog.push(dense_b8_p1024);

    let tiers = PackedWidthTiers::build(&catalog);
    assert!(tiers.any_multiple_tiers());
    assert!(tiers.has_multiple_tiers(PackedWidthTiers::bucket_idx(true, true)));
    assert!(!tiers.has_multiple_tiers(PackedWidthTiers::bucket_idx(true, false)));

    let has_dense_split = batch_graph_has_dense_split(&catalog);
    let lane_indices = vec![0usize, 1, 2, 3, 4];
    let mut lane_tiers = Vec::new();
    let mut selected = Vec::new();
    let mut smaller = Vec::new();
    let mut larger = Vec::new();

    // 1. MTP bucket (`is_mtp=true`, explicit multi-width): on `b2-w1024-p2048`,
    //    seed lane 0 (900 tok) skips lane 1 (80 tok) to pair with same-tier lane 2 (900 tok).
    let mtp_items: Vec<CohortTurnItem> = [900usize, 80, 900, 80, 80]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    tiers.precompute_lane_tiers(&mtp_items, &mut lane_tiers);
    let mtp_b2 = &catalog[3]; // b2-w1024-p2048
    let res_mtp = select_piggyback_lanes_for_graph(
        mtp_b2,
        &mtp_b2.name,
        has_dense_split,
        &tiers,
        &mtp_items,
        &lane_indices,
        Some(&lane_tiers),
        &mut selected,
        &mut smaller,
        &mut larger,
    );
    assert_eq!(res_mtp, Some((true, true, 1800)));
    assert_eq!(selected, vec![0, 2]);

    // 2. Dense `-no-mtp` bucket (`is_mtp=false`, shape-derived only): even though
    //    `tiers.any_multiple_tiers()` is true globally, `has_multiple_tiers((true,false))`
    //    is false, so `dense_b4_p2048` MUST stay on exact FIFO `[0, 1]` (900 + 800 = 1700)
    //    instead of skipping lane 1 (800, tier 2048) to grab later lanes `[2, 3, 4]` (80, tier 512).
    let dense_items: Vec<CohortTurnItem> = [80usize, 800, 80, 80, 80]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: false,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    let res_dense = select_piggyback_lanes_for_graph(
        &dense_b4_p2048,
        &dense_b4_p2048.name,
        has_dense_split,
        &tiers,
        &dense_items,
        &lane_indices,
        None,
        &mut selected,
        &mut smaller,
        &mut larger,
    );
    assert_eq!(res_dense, Some((true, false, 1040)));
    assert_eq!(
        selected,
        vec![0, 1, 2, 3],
        "shape-derived -no-mtp bucket must preserve legacy FIFO ordering"
    );
}

#[test]
fn legacy_c64_and_export1f_match_committed_pre2187_fifo_golden_plans() {
    // Committed golden plans matching pre-#2187 (`80867fc0c`) pure FIFO
    // selection — independent of `pure_fifo_plan` so any edit that drifts
    // the gate on legacy catalogs fails immediately.
    let legacy_c64: Vec<BatchGraph> = [
        (4u64, 512u64),
        (4, 1024),
        (8, 1024),
        (4, 2048),
        (8, 2048),
        (16, 2048),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (32, 4096),
    ]
    .into_iter()
    .map(|(b, t)| bg(&format!("terminal_packed_prefill{b}x{t}"), b, t))
    .collect();
    let c64_items: Vec<CohortTurnItem> = [80usize, 900, 120, 1800, 96, 600, 64, 480]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &legacy_c64, &c64_items, false),
        vec![
            CohortStep::Packed {
                graph: "terminal_packed_prefill8x4096".to_string(),
                batch_capacity: 8,
                token_capacity: 4096,
                sample: true,
                is_mtp: true,
                turn_indices: vec![0, 1, 2, 3, 4, 5, 6],
            },
            CohortStep::Serial(7),
        ],
        "legacy C64 mixed-width workload must match pre-#2187 FIFO golden plan"
    );

    let export1f: Vec<BatchGraph> = [(2u64, 256u64), (4, 512), (8, 1024), (16, 1024), (16, 2048)]
        .into_iter()
        .map(|(b, p)| BatchGraph {
            name: format!("packed-terminal-prefill-b{b}-w128-p{p}"),
            batch: b,
            tokens: p,
            max_query_tokens: 128,
            encoder_twin: None,
            speculation_enabled: None,
        })
        .collect();
    let e1f_items: Vec<CohortTurnItem> = [96usize, 128, 64, 120, 80, 112, 72, 104, 128, 48]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    assert_eq!(
        plan_cohort_wave(PrefillBatch::Auto, &export1f, &e1f_items, false),
        vec![CohortStep::Packed {
            graph: "packed-terminal-prefill-b16-w128-p1024".to_string(),
            batch_capacity: 16,
            token_capacity: 1024,
            sample: true,
            is_mtp: true,
            turn_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        }],
        "Export 1f compact workload must match pre-#2187 FIFO golden plan"
    );
}

fn recipes159_catalog() -> Vec<BatchGraph> {
    BatchGraph::from_execution(
        &[
            (2u64, 128u64, 256u64),
            (4, 128, 512),
            (8, 128, 1024),
            (16, 128, 1024),
            (16, 128, 2048),
            (8, 256, 2048),
            (4, 512, 2048),
            (2, 1024, 2048),
        ]
        .into_iter()
        .map(|(b, w, p)| {
            execution(
                &format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
                "terminal_prefill",
                b,
                w,
                p,
            )
        })
        .collect::<Vec<_>>(),
    )
}

fn recipes159_workloads(workload_count: usize) -> Vec<Vec<CohortTurnItem>> {
    let mut seed = 0x5eed_cafe_1234_5678u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 33
    };
    let sample_tok = |r: u64| match r % 10 {
        0..=5 => 32 + (r as usize % 96),
        6..=7 => 129 + (r as usize % 128),
        8 => 257 + (r as usize % 256),
        _ => 513 + (r as usize % 512),
    };
    (0..workload_count)
        .map(|_| {
            (0..32)
                .map(|i| CohortTurnItem {
                    slot: i as i64,
                    tokens: sample_tok(next()),
                    sample: true,
                    is_mtp: true,
                    eligible: true,
                    settings_group: 0,
                })
                .collect()
        })
        .collect()
}

fn cohort_plan_cost_and_waves(steps: &[CohortStep], items: &[CohortTurnItem]) -> (u64, usize) {
    let cost = steps
        .iter()
        .map(|s| match s {
            CohortStep::Packed {
                token_capacity,
                sample,
                ..
            } => modeled_base_tenths_ms(*token_capacity, *sample),
            CohortStep::Serial(idx) => {
                modeled_base_tenths_ms(solo_bucket(items[*idx].tokens), items[*idx].sample)
            }
        })
        .sum();
    (cost, steps.len())
}

fn accumulate_recipes159_cost_and_waves(
    catalog: &[BatchGraph],
    tiers: &PackedWidthTiers,
    workloads: &[Vec<CohortTurnItem>],
) -> (u64, usize) {
    let (mut total_cost, mut total_waves) = (0u64, 0usize);
    for w in workloads {
        let steps = plan_cohort_wave_with_tiers(PrefillBatch::Auto, catalog, tiers, w, false);
        let (cost, waves) = cohort_plan_cost_and_waves(&steps, w);
        total_cost += cost;
        total_waves += waves;
    }
    (total_cost, total_waves)
}

#[test]
fn recipes159_multi_width_cohorting_beats_legacy_fifo_cost_and_waves() {
    let recipes159 = recipes159_catalog();
    let workloads = recipes159_workloads(100);
    let tiers = PackedWidthTiers::build(&recipes159);
    let fifo_tiers = PackedWidthTiers::force_legacy_fifo_for_catalog(&recipes159);

    let (tiered_cost, tiered_waves) =
        accumulate_recipes159_cost_and_waves(&recipes159, &tiers, &workloads);
    let (fifo_cost, fifo_waves) =
        accumulate_recipes159_cost_and_waves(&recipes159, &fifo_tiers, &workloads);
    assert!(
        tiered_cost < fifo_cost,
        "multi-width cohorting must beat legacy FIFO cost: tiered={tiered_cost} fifo={fifo_cost}"
    );
    assert!(
        tiered_waves < fifo_waves,
        "multi-width cohorting must beat legacy FIFO wave count: tiered={tiered_waves} fifo={fifo_waves}"
    );
    // Pin >= 20% reduction on the fixed recipes#159 mixed-width distribution so
    // tier-heuristic regressions fail CI immediately.
    assert!(
        tiered_cost * 100 <= fifo_cost * 80,
        "expected >= 20% modeled cost win, got tiered={tiered_cost} vs fifo={fifo_cost}"
    );
    assert!(
        tiered_waves * 100 <= fifo_waves * 80,
        "expected >= 20% wave-count win, got tiered={tiered_waves} vs fifo={fifo_waves}"
    );
}

#[test]
fn catalog_fingerprint_and_matches_catalog_distinguish_encoder_twin_names() {
    let base = vec![BatchGraph {
        name: "terminal_packed_prefill4x2048".to_string(),
        batch: 4,
        tokens: 2048,
        max_query_tokens: 512,
        encoder_twin: Some("packed_prefill4x2048_a".to_string()),
        speculation_enabled: Some(true),
    }];
    let renamed_twin = vec![BatchGraph {
        encoder_twin: Some("packed_prefill4x2048_b".to_string()),
        ..base[0].clone()
    }];
    let no_twin = vec![BatchGraph {
        encoder_twin: None,
        ..base[0].clone()
    }];

    assert_ne!(
        catalog_fingerprint(&base),
        catalog_fingerprint(&renamed_twin),
        "catalog_fingerprint must hash encoder_twin names, not only presence"
    );
    assert_ne!(
        catalog_fingerprint(&base),
        catalog_fingerprint(&no_twin),
        "catalog_fingerprint must distinguish Some(twin) from None"
    );

    let tiers = PackedWidthTiers::build(&base);
    assert!(tiers.matches_catalog(&base));
    assert!(
        !tiers.matches_catalog(&renamed_twin),
        "PackedWidthTiers::matches_catalog must reject catalogs with a different encoder_twin name"
    );
    assert!(!tiers.matches_catalog(&no_twin));
}

#[test]
fn select_piggyback_lanes_skips_zero_token_lane_once_token_budget_is_full() {
    // Non-tiered FIFO bucket (`b4-w128-p256`): two 128-token lanes fill the 256-token
    // budget with 2 of 4 slots used; a trailing 0-token lane (`prompt_end == prompt_start`)
    // must NOT be packed into a paid slot once `tokens >= bg.tokens`.
    let single_tier = vec![BatchGraph {
        name: "packed-terminal-prefill-b4-w128-p256".to_string(),
        batch: 4,
        tokens: 256,
        max_query_tokens: 128,
        encoder_twin: None,
        speculation_enabled: None,
    }];
    let tiers_single = PackedWidthTiers::build(&single_tier);
    let items: Vec<CohortTurnItem> = [128usize, 128, 0]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    let lane_indices = vec![0usize, 1, 2];
    let mut selected = Vec::new();
    let mut smaller = Vec::new();
    let mut larger = Vec::new();
    let res = select_piggyback_lanes_for_graph(
        &single_tier[0],
        &single_tier[0].name,
        batch_graph_has_dense_split(&single_tier),
        &tiers_single,
        &items,
        &lane_indices,
        None,
        &mut selected,
        &mut smaller,
        &mut larger,
    );
    assert_eq!(res, Some((true, true, 256)));
    assert_eq!(
        selected,
        vec![0, 1],
        "zero-token lane must be skipped once tokens == bg.tokens"
    );

    // Same invariant on an explicit multi-width bucket where `tokens == bg.tokens`
    // is reached strictly BEFORE `selected.len() == bg.batch` (`b4-w1024-p2048`:
    // 2x 1024 = 2048 tokens with only 2 of 4 slots used, followed by a 0-token lane).
    let mut multi_catalog = recipes159_catalog();
    multi_catalog.push(BatchGraph {
        name: "packed-terminal-prefill-b4-w1024-p2048".to_string(),
        batch: 4,
        tokens: 2048,
        max_query_tokens: 1024,
        encoder_twin: None,
        speculation_enabled: None,
    });
    let tiers_multi = PackedWidthTiers::build(&multi_catalog);
    let b4_w1024 = multi_catalog.last().unwrap();
    let full_items: Vec<CohortTurnItem> = [1024usize, 1024, 0]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    let mut lane_tiers = Vec::new();
    tiers_multi.precompute_lane_tiers(&full_items, &mut lane_tiers);
    let res_multi = select_piggyback_lanes_for_graph(
        b4_w1024,
        &b4_w1024.name,
        batch_graph_has_dense_split(&multi_catalog),
        &tiers_multi,
        &full_items,
        &[0, 1, 2],
        Some(&lane_tiers),
        &mut selected,
        &mut smaller,
        &mut larger,
    );
    assert_eq!(res_multi, Some((true, true, 2048)));
    assert_eq!(
        selected,
        vec![0, 1],
        "multi-width bucket must stop at tokens == bg.tokens even with free batch slots"
    );
}

#[cfg(not(debug_assertions))]
#[test]
fn select_piggyback_lanes_degrades_safely_to_fifo_in_release_on_short_lane_tiers() {
    let recipes159 = recipes159_catalog();
    let tiers = PackedWidthTiers::build(&recipes159);
    let fifo_tiers = PackedWidthTiers::force_legacy_fifo_for_catalog(&recipes159);
    let b4_w512 = recipes159
        .iter()
        .find(|g| g.name == "packed-terminal-prefill-b4-w512-p2048")
        .unwrap();
    let has_dense_split = batch_graph_has_dense_split(&recipes159);
    // Interleaved tiers where tiered selection skips lane 1 (80 tok, tier 128) to pair
    // lane 0 (400 tok, tier 512) with same-tier lanes [2, 4, 5], whereas legacy FIFO
    // strictly selects the oldest four compatible lanes `[0, 1, 2, 3]`.
    let items: Vec<CohortTurnItem> = [400usize, 80, 420, 96, 450, 460]
        .into_iter()
        .enumerate()
        .map(|(i, tokens)| CohortTurnItem {
            slot: i as i64,
            tokens,
            sample: true,
            is_mtp: true,
            eligible: true,
            settings_group: 0,
        })
        .collect();
    let lane_indices: Vec<usize> = (0..items.len()).collect();
    let mut lane_tiers = Vec::new();
    tiers.precompute_lane_tiers(&items, &mut lane_tiers);

    let mut selected_tiered = Vec::new();
    let mut selected_fifo = Vec::new();
    let mut selected_short = Vec::new();
    let mut selected_none = Vec::new();
    let mut smaller = Vec::new();
    let mut larger = Vec::new();

    let res_tiered = select_piggyback_lanes_for_graph(
        b4_w512,
        &b4_w512.name,
        has_dense_split,
        &tiers,
        &items,
        &lane_indices,
        Some(&lane_tiers),
        &mut selected_tiered,
        &mut smaller,
        &mut larger,
    );
    let res_fifo = select_piggyback_lanes_for_graph(
        b4_w512,
        &b4_w512.name,
        has_dense_split,
        &fifo_tiers,
        &items,
        &lane_indices,
        None,
        &mut selected_fifo,
        &mut smaller,
        &mut larger,
    );
    let res_short = select_piggyback_lanes_for_graph(
        b4_w512,
        &b4_w512.name,
        has_dense_split,
        &tiers,
        &items,
        &lane_indices,
        Some(&lane_tiers[..2]),
        &mut selected_short,
        &mut smaller,
        &mut larger,
    );
    let res_none = select_piggyback_lanes_for_graph(
        b4_w512,
        &b4_w512.name,
        has_dense_split,
        &tiers,
        &items,
        &lane_indices,
        None,
        &mut selected_none,
        &mut smaller,
        &mut larger,
    );

    assert_eq!(res_tiered, Some((true, true, 1730)));
    assert_eq!(selected_tiered, vec![0, 2, 4, 5]);
    assert_eq!(res_fifo, Some((true, true, 996)));
    assert_eq!(selected_fifo, vec![0, 1, 2, 3]);
    assert_ne!(selected_tiered, selected_fifo);
    assert_eq!(res_short, res_fifo);
    assert_eq!(selected_short, selected_fifo);
    assert_eq!(res_none, res_fifo);
    assert_eq!(selected_none, selected_fifo);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "width_tiers was not built from `graphs`")]
fn plan_cohort_wave_with_tiers_panics_on_mismatched_catalog() {
    let recipes159 = recipes159_catalog();
    let workloads = recipes159_workloads(1);
    let wrong_tiers = PackedWidthTiers::build(&[]);
    let _ = plan_cohort_wave_with_tiers(
        PrefillBatch::Auto,
        &recipes159,
        &wrong_tiers,
        &workloads[0],
        false,
    );
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "width_tiers was not built from `graphs`")]
fn plan_cohort_wave_with_tiers_panics_on_mismatched_encoder_twin_name() {
    let base = vec![BatchGraph {
        name: "terminal_packed_prefill4x2048".to_string(),
        batch: 4,
        tokens: 2048,
        max_query_tokens: 512,
        encoder_twin: Some("packed_prefill4x2048_a".to_string()),
        speculation_enabled: Some(true),
    }];
    let renamed_twin = vec![BatchGraph {
        encoder_twin: Some("packed_prefill4x2048_b".to_string()),
        ..base[0].clone()
    }];
    let tiers = PackedWidthTiers::build(&base);
    let workloads = recipes159_workloads(1);
    let _ = plan_cohort_wave_with_tiers(
        PrefillBatch::Auto,
        &renamed_twin,
        &tiers,
        &workloads[0],
        false,
    );
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "requires lane_tiers.len() == items.len()")]
fn select_piggyback_lanes_panics_on_missing_or_short_lane_tiers_for_tiered_bucket() {
    let recipes159 = recipes159_catalog();
    let workloads = recipes159_workloads(1);
    let tiers = PackedWidthTiers::build(&recipes159);
    let b4_w512 = recipes159
        .iter()
        .find(|g| g.name == "packed-terminal-prefill-b4-w512-p2048")
        .unwrap();
    let lane_indices: Vec<usize> = (0..workloads[0].len()).collect();
    let mut selected = Vec::new();
    let mut smaller = Vec::new();
    let mut larger = Vec::new();
    let _ = select_piggyback_lanes_for_graph(
        b4_w512,
        &b4_w512.name,
        batch_graph_has_dense_split(&recipes159),
        &tiers,
        &workloads[0],
        &lane_indices,
        Some(&[]),
        &mut selected,
        &mut smaller,
        &mut larger,
    );
}

#[test]
#[ignore = "CPU release microbenchmark for recipes#159 multi-width cohorting vs legacy FIFO"]
fn bench_multi_width_cohorting_vs_legacy_fifo_recipes159() {
    let recipes159 = recipes159_catalog();
    let workloads = recipes159_workloads(1000);
    // Same shapes without explicit multi-width tiering (sanctioned legacy FIFO
    // override carrying `recipes159`'s catalog fingerprint for apples-to-apples timing).
    let tiers = PackedWidthTiers::build(&recipes159);
    let fifo_tiers = PackedWidthTiers::force_legacy_fifo_for_catalog(&recipes159);

    let t_tiered = std::time::Instant::now();
    let (tiered_cost, tiered_waves) =
        accumulate_recipes159_cost_and_waves(&recipes159, &tiers, &workloads);
    let tiered_ns = t_tiered.elapsed().as_nanos() as f64 / workloads.len() as f64;

    let t_fifo = std::time::Instant::now();
    let (fifo_cost, fifo_waves) =
        accumulate_recipes159_cost_and_waves(&recipes159, &fifo_tiers, &workloads);
    let fifo_ns = t_fifo.elapsed().as_nanos() as f64 / workloads.len() as f64;

    let cost_delta_pct = (tiered_cost as f64 - fifo_cost as f64) * 100.0 / fifo_cost as f64;
    let wave_delta_pct = (tiered_waves as f64 - fifo_waves as f64) * 100.0 / fifo_waves as f64;
    eprintln!(
        "BENCH_RECIPES159_COHORT(1000x32): fifo_cost={fifo_cost} tiered_cost={tiered_cost} ({cost_delta_pct:+.2}%) | fifo_waves={fifo_waves} tiered_waves={tiered_waves} ({wave_delta_pct:+.2}%) | plan_ns: fifo={fifo_ns:.0}ns tiered={tiered_ns:.0}ns"
    );
    assert!(tiered_cost < fifo_cost);
    assert!(tiered_waves < fifo_waves);
}

/// Verbatim pre-change reference implementation of `select_piggyback_lanes_for_graph`
/// used to pin bit-exact parity across ascending/shuffled lane indices, custom
/// synthetic `lane_tiers`, mixed settings groups, and single/multi-width catalogs.
#[allow(clippy::too_many_arguments)]
fn oracle_select_piggyback_lanes_for_graph(
    bg: &BatchGraph,
    graph_name: &str,
    has_dense_split: bool,
    width_tiers: &PackedWidthTiers,
    items: &[CohortTurnItem],
    lane_indices: &[usize],
    lane_tiers: Option<&[u64]>,
) -> (Option<(bool, bool, usize)>, Vec<usize>) {
    let mut selected = Vec::new();
    let mut smaller_peers: Vec<(u64, usize, usize)> = Vec::new();
    let mut larger_peers: Vec<(u64, usize, usize)> = Vec::new();
    let mut seed: Option<(bool, bool, u64)> = None;
    let mut tiered_slice: Option<&[u64]> = None;
    let mut seed_tier = u64::MAX;
    let mut tokens = 0usize;

    for (pos, (item, &idx)) in items.iter().zip(lane_indices).enumerate() {
        if selected.len() >= bg.batch as usize || tokens >= bg.tokens as usize {
            break;
        }
        if bg.launch_name(item.sample) != Some(graph_name)
            || !batch_graph_mode_flags(bg, has_dense_split)[usize::from(item.is_mtp)]
            || item.tokens as u64 > bg.max_query_tokens
            || item.tokens > bg.tokens as usize
        {
            continue;
        }
        let settings = if item.sample { item.settings_group } else { 0 };
        let group = (item.sample, item.is_mtp, settings);
        if let Some(seed_group) = seed {
            if seed_group != group {
                continue;
            }
            if let Some(tiers) = tiered_slice {
                let cand_tier = tiers[pos];
                if cand_tier == seed_tier {
                    if tokens.saturating_add(item.tokens) <= bg.tokens as usize {
                        selected.push(idx);
                        tokens += item.tokens;
                    }
                } else if cand_tier < seed_tier {
                    smaller_peers.push((cand_tier, idx, item.tokens));
                } else {
                    larger_peers.push((cand_tier, idx, item.tokens));
                }
            } else if tokens.saturating_add(item.tokens) <= bg.tokens as usize {
                selected.push(idx);
                tokens += item.tokens;
            }
        } else {
            let bucket = PackedWidthTiers::bucket_idx(item.sample, item.is_mtp);
            let wants_tiered = width_tiers.has_multiple_tiers(bucket);
            tiered_slice = if wants_tiered {
                lane_tiers.filter(|tiers| tiers.len() == items.len())
            } else {
                None
            };
            seed = Some(group);
            if let Some(tiers) = tiered_slice {
                seed_tier = tiers[pos];
            }
            selected.push(idx);
            tokens = item.tokens;
        }
    }

    if tiered_slice.is_some() {
        if selected.len() < bg.batch as usize
            && tokens < bg.tokens as usize
            && !smaller_peers.is_empty()
        {
            smaller_peers.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, idx, item_toks) in smaller_peers.iter() {
                if selected.len() >= bg.batch as usize || tokens >= bg.tokens as usize {
                    break;
                }
                if tokens.saturating_add(item_toks) <= bg.tokens as usize {
                    selected.push(idx);
                    tokens += item_toks;
                }
            }
        }
        if selected.len() < bg.batch as usize
            && tokens < bg.tokens as usize
            && !larger_peers.is_empty()
        {
            larger_peers.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, idx, item_toks) in larger_peers.iter() {
                if selected.len() >= bg.batch as usize || tokens >= bg.tokens as usize {
                    break;
                }
                if tokens.saturating_add(item_toks) <= bg.tokens as usize {
                    selected.push(idx);
                    tokens += item_toks;
                }
            }
        }
        selected.sort_unstable();
    }

    (
        seed.map(|(sample, is_mtp, _)| (sample, is_mtp, tokens)),
        selected,
    )
}

#[test]
fn plan_cohort_wave_and_piggyback_match_oracle_through_c2048_multi_turn_and_overflow() {
    let mut rng = 0x51a7_9c3e_d04b_28f1u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    // Catalog 1: recipes#159 explicit multi-width (encoder + terminal, MTP + dense).
    let mut recipes_mixed = recipes159_catalog();
    recipes_mixed.push(BatchGraph {
        name: "packed-terminal-prefill-b8-w256-p2048-no-mtp".to_string(),
        batch: 8,
        tokens: 2048,
        max_query_tokens: 256,
        encoder_twin: Some("packed-prefill-b8-w256-p2048-no-mtp".to_string()),
        speculation_enabled: Some(false),
    });
    // Catalog 2: single-width legacy Export 1f style.
    let single_width = vec![
        BatchGraph {
            name: "packed-terminal-prefill-b16-w128-p2048".to_string(),
            batch: 16,
            tokens: 2048,
            max_query_tokens: 128,
            encoder_twin: Some("packed-prefill-b16-w128-p2048".to_string()),
            speculation_enabled: Some(true),
        },
        BatchGraph {
            name: "packed-terminal-prefill-b8-w128-p1024".to_string(),
            batch: 8,
            tokens: 1024,
            max_query_tokens: 128,
            encoder_twin: Some("packed-prefill-b8-w128-p1024".to_string()),
            speculation_enabled: Some(true),
        },
    ];
    // Catalog 3: > INLINE_WIDTH_TIERS (10 tiers) and > INLINE_COHORT_GRAPHS (> 48 entries).
    let mut overflow_catalog = Vec::new();
    for (ti, &w) in [64u64, 96, 128, 192, 256, 384, 512, 640, 768, 1024]
        .iter()
        .enumerate()
    {
        for &p in &[1024u64, 2048, 4096] {
            let b = (p / w).max(2);
            overflow_catalog.push(BatchGraph {
                name: format!("ovf-term-t{ti}-b{b}-w{w}-p{p}"),
                batch: b,
                tokens: p,
                max_query_tokens: w,
                encoder_twin: Some(format!("ovf-enc-t{ti}-b{b}-w{w}-p{p}")),
                speculation_enabled: Some(true),
            });
        }
    }

    let catalogs: &[(&str, &[BatchGraph])] = &[
        ("recipes_mixed", &recipes_mixed),
        ("single_width", &single_width),
        ("overflow_catalog", &overflow_catalog),
    ];

    let token_pool = [
        0usize, 17, 64, 96, 128, 160, 220, 256, 340, 480, 512, 700, 960, 1024, 1500, 2048, 3000,
    ];

    // 1. Differential parity across distinct (including >= 512, >= 2048, negative)
    //    and duplicate multi-turn slot layouts.
    for &(cat_name, graphs) in catalogs {
        let tiers = PackedWidthTiers::build(graphs);
        let fifo_tiers = PackedWidthTiers::force_legacy_fifo_for_catalog(graphs);

        for case in 0..36usize {
            let n = match case % 6 {
                0 => 12,
                1 => 48,
                2 => 96,
                3 => 160,
                4 => 600, // crosses old slot < 512 boundary
                _ => 128,
            };
            let mode = if case % 3 == 0 {
                PrefillBatch::Require
            } else {
                PrefillBatch::Auto
            };
            let enforce_shared = (case & 1) != 0;
            let slot_kind = case / 6;

            let mut items = Vec::with_capacity(n);
            for i in 0..n {
                let slot: i64 = match slot_kind {
                    0 => i as i64,                                      // 0..n distinct
                    1 => 500 + i as i64,                                // crosses 512 distinct
                    2 => 2040 + i as i64,                               // crosses 2048 distinct
                    3 => (i as i64) - 64, // negative + positive distinct
                    4 => (next_u64() % ((n / 3).max(4) as u64)) as i64, // multi-turn dense slots
                    _ => ((next_u64() % 24) as i64) * 137 - 400, // multi-turn overflow & negative slots
                };
                let tokens = token_pool[(next_u64() as usize) % token_pool.len()];
                items.push(CohortTurnItem {
                    slot,
                    tokens,
                    sample: (next_u64() & 1) != 0,
                    is_mtp: (next_u64() % 4) != 0,
                    eligible: (next_u64() % 9) != 0,
                    settings_group: next_u64() % 3,
                });
            }

            let got = plan_cohort_wave_with_tiers(mode, graphs, &tiers, &items, enforce_shared);
            let want = oracle_plan_cohort_wave(mode, graphs, &items, enforce_shared);
            assert_eq!(
                got, want,
                "parity mismatch on {cat_name} case={case} slot_kind={slot_kind} n={n}"
            );

            // Also verify `force_legacy_fifo_for_catalog` matches pure FIFO oracle on small cases.
            if n <= 160 && cat_name == "recipes_mixed" {
                let got_fifo =
                    plan_cohort_wave_with_tiers(mode, graphs, &fifo_tiers, &items, enforce_shared);
                // Build equivalent single-tier catalog check: no tiering panic and all indices covered once.
                let mut covered = vec![false; n];
                for step in &got_fifo {
                    match step {
                        CohortStep::Serial(idx) => {
                            assert!(!covered[*idx]);
                            covered[*idx] = true;
                        }
                        CohortStep::Packed { turn_indices, .. } => {
                            assert!(turn_indices.len() >= 2);
                            for &idx in turn_indices {
                                assert!(!covered[idx]);
                                covered[idx] = true;
                            }
                        }
                    }
                }
                assert!(covered.iter().all(|&c| c));
            }
        }
    }

    // 2. High-scale distinct parity at C2048 (slots 0..2048 and 100..2148).
    let tiers_r159 = PackedWidthTiers::build(&recipes_mixed);
    for base_slot in [0i64, 100] {
        let items_2048: Vec<CohortTurnItem> = (0..2048usize)
            .map(|i| CohortTurnItem {
                slot: base_slot + i as i64,
                tokens: token_pool[(next_u64() as usize) % token_pool.len()],
                sample: (next_u64() & 1) != 0,
                is_mtp: (next_u64() % 5) != 0,
                eligible: (next_u64() % 13) != 0,
                settings_group: next_u64() % 2,
            })
            .collect();
        let got = plan_cohort_wave_with_tiers(
            PrefillBatch::Auto,
            &recipes_mixed,
            &tiers_r159,
            &items_2048,
            true,
        );
        // Verify exact partition & strict per-step invariants at C2048.
        let mut seen = vec![false; 2048];
        let mut packed_steps = 0usize;
        for step in &got {
            match step {
                CohortStep::Serial(i) => {
                    assert!(!seen[*i]);
                    seen[*i] = true;
                }
                CohortStep::Packed {
                    batch_capacity,
                    token_capacity,
                    sample,
                    is_mtp,
                    turn_indices,
                    ..
                } => {
                    packed_steps += 1;
                    assert!(
                        turn_indices.len() >= 2 && turn_indices.len() as u64 <= *batch_capacity
                    );
                    assert!(turn_indices.windows(2).all(|w| w[0] < w[1]));
                    let mut sum = 0usize;
                    let sg0 = items_2048[turn_indices[0]].settings_group;
                    for &idx in turn_indices {
                        assert!(!seen[idx]);
                        seen[idx] = true;
                        let it = items_2048[idx];
                        assert_eq!(it.sample, *sample);
                        assert_eq!(it.is_mtp, *is_mtp);
                        if *sample {
                            assert_eq!(it.settings_group, sg0);
                        }
                        sum += it.tokens;
                    }
                    assert!(sum as u64 <= *token_capacity);
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
        assert!(packed_steps > 0);
    }

    // 3. Exhaustive differential parity for `select_piggyback_lanes_for_graph`
    //    (ascending lanes, shuffled lanes, custom unknown tiers, overflow tiers).
    let mut sel_buf = Vec::new();
    let mut small_buf = Vec::new();
    let mut large_buf = Vec::new();
    for &(cat_name, graphs) in catalogs {
        let has_dense_split = batch_graph_has_dense_split(graphs);
        let tiers = PackedWidthTiers::build(graphs);
        for case in 0..30usize {
            let n = 40 + (case % 5) * 32;
            let mut items = Vec::with_capacity(n);
            for i in 0..n {
                items.push(CohortTurnItem {
                    slot: i as i64,
                    tokens: token_pool[(next_u64() as usize) % token_pool.len()],
                    sample: (next_u64() & 1) != 0,
                    is_mtp: (next_u64() % 4) != 0,
                    eligible: true,
                    settings_group: next_u64() % 3,
                });
            }
            let mut lane_indices: Vec<usize> = (0..n).map(|i| i * 2 + 1).collect();
            if case % 3 == 1 {
                // Reverse / shuffle lane_indices to test non-ascending fallback path.
                for i in (1..n).rev() {
                    let j = (next_u64() as usize) % (i + 1);
                    lane_indices.swap(i, j);
                }
            }
            let mut computed_tiers = Vec::new();
            tiers.precompute_lane_tiers(&items, &mut computed_tiers);
            if case % 5 == 4 {
                // Inject synthetic unknown tier values not present in `bucket_tiers`.
                for t in computed_tiers.iter_mut().step_by(3) {
                    *t = 333;
                }
            }

            let bg = &graphs[case % graphs.len()];
            for sample in [false, true] {
                let Some(gname) = bg.launch_name(sample) else {
                    continue;
                };
                let got_res = select_piggyback_lanes_for_graph(
                    bg,
                    gname,
                    has_dense_split,
                    &tiers,
                    &items,
                    &lane_indices,
                    Some(&computed_tiers),
                    &mut sel_buf,
                    &mut small_buf,
                    &mut large_buf,
                );
                let (want_res, want_sel) = oracle_select_piggyback_lanes_for_graph(
                    bg,
                    gname,
                    has_dense_split,
                    &tiers,
                    &items,
                    &lane_indices,
                    Some(&computed_tiers),
                );
                assert_eq!(
                    (got_res, sel_buf.as_slice()),
                    (want_res, want_sel.as_slice()),
                    "piggyback parity mismatch on {cat_name} case={case} graph={gname}"
                );
            }
        }
    }
}

#[test]
#[ignore = "manual release A/B scaling benchmark for prefill_batch cohort planning and piggyback selection"]
fn bench_prefill_batch_cohort_scaling_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    let recipes159 = recipes159_catalog();
    let tiers = PackedWidthTiers::build(&recipes159);
    let has_dense_split = batch_graph_has_dense_split(&recipes159);

    let mut rng = 0x77c1_49b2_e83a_105du64;
    let next_u64 = |state: &mut u64| -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let widths = [48usize, 80, 112, 160, 224, 320, 448, 640, 896, 1024, 1536];

    let make_distinct = |state: &mut u64,
                         waves: usize,
                         lanes: usize,
                         slot_offset: i64|
     -> Vec<Vec<CohortTurnItem>> {
        (0..waves)
            .map(|_| {
                (0..lanes)
                    .map(|i| CohortTurnItem {
                        slot: slot_offset + i as i64,
                        tokens: widths[(next_u64(state) as usize) % widths.len()],
                        sample: (next_u64(state) & 1) != 0,
                        is_mtp: true,
                        eligible: (next_u64(state) % 16) != 0,
                        settings_group: next_u64(state) % 2,
                    })
                    .collect()
            })
            .collect()
    };

    let make_multi_turn = |state: &mut u64,
                           waves: usize,
                           slots: usize,
                           turns_per_slot: usize|
     -> Vec<Vec<CohortTurnItem>> {
        (0..waves)
            .map(|_| {
                let mut v = Vec::with_capacity(slots * turns_per_slot);
                for turn in 0..turns_per_slot {
                    for s in 0..slots {
                        v.push(CohortTurnItem {
                            slot: s as i64,
                            tokens: widths[(next_u64(state) as usize) % widths.len()],
                            sample: turn + 1 == turns_per_slot,
                            is_mtp: true,
                            eligible: !(turn == 0 && (s % 5 == 0)),
                            settings_group: (s as u64) & 1,
                        });
                    }
                }
                v
            })
            .collect()
    };

    let hash_steps = |steps: &[CohortStep]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (steps.len() as u64);
        for step in steps {
            match step {
                CohortStep::Serial(idx) => {
                    h = h.wrapping_mul(0x0100_0000_01b3) ^ ((*idx as u64) << 1);
                }
                CohortStep::Packed {
                    graph,
                    batch_capacity,
                    token_capacity,
                    sample,
                    is_mtp,
                    turn_indices,
                } => {
                    h = h.wrapping_mul(0x0100_0000_01b3)
                        ^ (*batch_capacity)
                        ^ (*token_capacity << 16);
                    h = h.wrapping_mul(0x0100_0000_01b3)
                        ^ ((u64::from(*sample) << 1) | u64::from(*is_mtp));
                    for &b in graph.as_bytes() {
                        h = h.wrapping_mul(0x0100_0000_01b3) ^ u64::from(b);
                    }
                    for &idx in turn_indices {
                        h = h.wrapping_mul(0x0100_0000_01b3) ^ ((idx as u64) | 1);
                    }
                }
            }
        }
        h
    };

    let w_c32 = make_distinct(&mut rng, 2_000, 32, 0);
    let w_c256 = make_distinct(&mut rng, 400, 256, 0);
    let w_c1024 = make_distinct(&mut rng, 60, 1024, 0);
    let w_c2048 = make_distinct(&mut rng, 20, 2048, 0);
    let w_mt512 = make_multi_turn(&mut rng, 40, 128, 4);

    let run_case = |label: &str, waves: &[Vec<CohortTurnItem>]| -> (f64, u64) {
        // Warmup
        for w in waves.iter().take(2) {
            black_box(plan_cohort_wave_with_tiers(
                PrefillBatch::Auto,
                &recipes159,
                &tiers,
                w,
                true,
            ));
        }
        let t0 = Instant::now();
        let mut cksum = 0u64;
        for w in waves {
            let steps =
                plan_cohort_wave_with_tiers(PrefillBatch::Auto, &recipes159, &tiers, w, true);
            cksum = cksum.wrapping_mul(0x0100_0000_01b3) ^ hash_steps(&steps);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / waves.len() as f64;
        println!("BENCH_PREFILL_BATCH {label}: {us:.3} us/wave cksum={cksum:#018x}");
        (us, cksum)
    };

    run_case("c32_distinct_2000w", &w_c32);
    run_case("c256_distinct_400w", &w_c256);
    run_case("c1024_distinct_60w", &w_c1024);
    run_case("c2048_distinct_20w", &w_c2048);
    run_case("c512_multiturn_40w", &w_mt512);

    // Piggyback selection benchmark across 512 lanes x 4,000 calls.
    let pb_items = &w_c1024[0][..512];
    let pb_lanes: Vec<usize> = (0..512).collect();
    let mut pb_tiers = Vec::new();
    tiers.precompute_lane_tiers(pb_items, &mut pb_tiers);
    let pb_graph = recipes159
        .iter()
        .find(|g| g.name == "packed-terminal-prefill-b4-w512-p2048")
        .unwrap();
    let mut sel = Vec::new();
    let mut sp = Vec::new();
    let mut lp = Vec::new();
    let pb_iters = 4_000usize;
    for _ in 0..32 {
        black_box(select_piggyback_lanes_for_graph(
            pb_graph,
            &pb_graph.name,
            has_dense_split,
            &tiers,
            pb_items,
            &pb_lanes,
            Some(&pb_tiers),
            &mut sel,
            &mut sp,
            &mut lp,
        ));
    }
    let t0 = Instant::now();
    let mut pb_cksum = 0u64;
    for _ in 0..pb_iters {
        let res = select_piggyback_lanes_for_graph(
            pb_graph,
            &pb_graph.name,
            has_dense_split,
            &tiers,
            pb_items,
            &pb_lanes,
            Some(&pb_tiers),
            &mut sel,
            &mut sp,
            &mut lp,
        );
        if let Some((s, m, tok)) = res {
            pb_cksum = pb_cksum.wrapping_mul(0x0100_0000_01b3)
                ^ ((tok as u64) << 2)
                ^ ((u64::from(s) << 1) | u64::from(m));
        }
        for &idx in &sel {
            pb_cksum = pb_cksum.wrapping_mul(0x0100_0000_01b3) ^ (idx as u64);
        }
    }
    let pb_us = t0.elapsed().as_secs_f64() * 1e6 / pb_iters as f64;
    println!("BENCH_PREFILL_BATCH piggyback_c512_4000x: {pb_us:.3} us/call cksum={pb_cksum:#018x}");
}
