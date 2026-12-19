//! The `kindle_seq` tests, moved out of `kindle_seq.rs` unchanged.
    use super::*;
    use ember_core::graph::{Edge, Node, Record};

    fn catalog() -> Vec<CatalogRow> {
        vec![
            CatalogRow {
                module: "pkg".into(),
                function: "dsv41_mini_routed_expert_kernel".into(),
                kinds: SOURCE_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "kindle-overlay".into(),
                function: "q".into(),
                kinds: QUANT_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "kindle-overlay".into(),
                function: "g".into(),
                kinds: GATEUP_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "kindle-overlay".into(),
                function: "d".into(),
                kinds: DOWN_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "kindle-overlay".into(),
                function: "s".into(),
                kinds: SCATTER_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
        ]
    }

    fn ptr(value: u64) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    fn u32b(value: u32) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    fn source_node() -> Node {
        let mut args: Vec<Vec<u8>> = (1..=21).map(|i| ptr(0x1000 * i)).collect();
        for value in [2u32, 60, 2, 128, 64, 4] {
            args.push(u32b(value));
        }
        Node {
            catalog: 0,
            grid: [120, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args,
            slots: Vec::new(),
        }
    }

    fn rule() -> SequenceRule {
        SequenceRule {
            id: "routed".into(),
            kind: KIND.into(),
            source: "dsv41_mini_routed_expert_kernel".into(),
            targets: vec!["q".into(), "g".into(), "d".into(), "s".into()],
            graphs: vec!["decode*".into()],
            match_mode: "function".into(),
            source_parameter_sizes: SOURCE_WIDTHS.to_vec(),
        }
    }

    #[test]
    fn one_source_node_becomes_four_with_a_chain() {
        let mut graph = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 1,
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                    args: Vec::new(),
                    slots: Vec::new(),
                }),
                Record::Node(source_node()),
                Record::Node(Node {
                    catalog: 1,
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                    args: Vec::new(),
                    slots: Vec::new(),
                }),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [0; 8],
                }),
            ],
        };
        let catalog = catalog();
        let count = plan_sequence(&mut graph, &catalog, &[1, 2, 3, 4], &rule(), SOURCE_WIDTHS)
            .expect("plan");
        assert_eq!(count, 1);
        let nodes: Vec<&Node> = graph
            .records
            .iter()
            .filter_map(|record| match record {
                Record::Node(node) => Some(node),
                _ => None,
            })
            .collect();
        assert_eq!(nodes.len(), 6);
        assert_eq!(nodes[1].catalog, 1);
        assert_eq!(nodes[2].catalog, 2);
        assert_eq!(nodes[3].catalog, 3);
        assert_eq!(nodes[4].catalog, 4);
        let edges: Vec<(u64, u64)> = graph
            .records
            .iter()
            .filter_map(|record| match record {
                Record::Edge(edge) => Some((edge.from, edge.to)),
                _ => None,
            })
            .collect();
        for edge in [(1, 2), (2, 3), (3, 4), (0, 1), (4, 5)] {
            assert!(edges.contains(&edge), "missing edge {edge:?} in {edges:?}");
        }
    }

    #[test]
    fn wrong_source_widths_refuse_the_graph() {
        let mut graph = Graph {
            records: vec![Record::Node(Node {
                catalog: 0,
                ..source_node()
            })],
        };
        let mut catalog = catalog();
        catalog[0].kinds.pop();
        let error = plan_sequence(&mut graph, &catalog, &[1, 2, 3, 4], &rule(), SOURCE_WIDTHS)
            .expect_err("must refuse");
        assert!(format!("{error:#}").contains("frozen source ABI"));
    }

    #[test]
    fn a_mismatched_target_width_refuses_before_rewriting() {
        let mut graph = Graph {
            records: vec![Record::Node(source_node())],
        };
        let mut catalog = catalog();
        catalog[2].kinds = vec![8];
        let error = plan_sequence(&mut graph, &catalog, &[1, 2, 3, 4], &rule(), SOURCE_WIDTHS)
            .expect_err("must refuse");
        assert!(format!("{error:#}").contains("expected"));
        assert_eq!(graph.records.len(), 1);
    }

    #[test]
    fn the_signed_overlay_parser_accepts_a_sequence_rule() {
        let functions: Vec<serde_json::Value> = [
            ("q", QUANT_WIDTHS),
            ("g", GATEUP_WIDTHS),
            ("d", DOWN_WIDTHS),
            ("s", SCATTER_WIDTHS),
        ]
        .iter()
        .map(|(symbol, widths)| serde_json::json!({"symbol": symbol, "parameter_sizes": widths}))
        .collect();
        let json = serde_json::json!({
            "schema": "flare.kindle-nodes.v1",
            "asset": "kindle.kernels",
            "asset_sha256": "0".repeat(64),
            "arch": "sm_120",
            "functions": functions,
            "rules": [{
                "id": "routed",
                "kind": KIND,
                "source": "dsv41_mini_routed_expert_kernel",
                "targets": ["q", "g", "d", "s"],
                "source_parameter_sizes": SOURCE_WIDTHS,
                "graphs": ["decode*"],
                "match": "function",
            }],
        });
        let overlay = crate::kindle::Overlay::from_bytes(json.to_string().as_bytes())
            .expect("the sequence overlay must parse and validate");
        assert_eq!(overlay.functions.len(), 4);
        assert_eq!(overlay.rules.len(), 1);
    }

    #[test]
    fn no_matching_node_is_a_zero_patch() {
        let mut catalog = catalog();
        catalog[0].function = "other".into();
        let mut graph = Graph {
            records: vec![Record::Node(source_node())],
        };
        assert_eq!(
            plan_sequence(&mut graph, &catalog, &[1, 2, 3, 4], &rule(), SOURCE_WIDTHS)
                .expect("no match"),
            0
        );
        assert_eq!(graph.records.len(), 1);
    }

    // -----------------------------------------------------------------------
    // routed_sequence
    // -----------------------------------------------------------------------

    fn routed_catalog() -> Vec<CatalogRow> {
        let row = |function: &str, kinds: &[u32]| CatalogRow {
            module: "package".into(),
            function: function.into(),
            kinds: kinds.to_vec(),
            attrs: Vec::new(),
        };
        vec![
            row("dsv41_mini_gateup_kernel", SOURCE_GATEUP_WIDTHS),
            row("dsv41_mini_act_kernel", SOURCE_ACT_WIDTHS),
            row("dsv41_mini_phase2_kernel", SOURCE_PHASE2_WIDTHS),
            row("kindle_mini_route", ROUTE_WIDTHS),
            row("kindle_mini_gateup", ROUTED_GATEUP_WIDTHS),
            row("kindle_mini_phase2", ROUTED_PHASE2_WIDTHS),
            row("kindle_mini_down", ROUTED_DOWN_WIDTHS),
            row("kindle_mini_scatter", ROUTED_SCATTER_WIDTHS),
            row("kindle_mini_gateup_tp2", ROUTED_GATEUP_WIDTHS),
            row("kindle_mini_down_tp2", ROUTED_DOWN_TP2_WIDTHS),
            row("kindle_mini_sum", ROUTED_SUM_WIDTHS),
            row("dsv41_other_kernel", &[8]),
        ]
    }

    fn routed_rule(tp: u32) -> RoutedSequenceRule {
        let targets = if tp == 1 {
            vec![
                "kindle_mini_route".to_string(),
                "kindle_mini_gateup".to_string(),
                "kindle_mini_phase2".to_string(),
            ]
        } else {
            vec![
                "kindle_mini_route".to_string(),
                "kindle_mini_gateup_tp2".to_string(),
                "kindle_mini_down_tp2".to_string(),
                "kindle_mini_sum".to_string(),
                "kindle_mini_scatter".to_string(),
            ]
        };
        RoutedSequenceRule {
            id: "mini-routed".into(),
            kind: ROUTED_KIND.into(),
            gateup: "dsv41_mini_gateup_kernel".into(),
            act: "dsv41_mini_act_kernel".into(),
            phase2: "dsv41_mini_phase2_kernel".into(),
            targets,
            graphs: vec!["decode*".into()],
            match_mode: "function".into(),
            geometry: Geometry {
                hidden: 128,
                inter: 64,
                experts: 4,
                topk: 2,
                history: 60,
                max_rows: 64,
            },
            scratch_device: "scratch".into(),
            tp,
        }
    }

    fn routed_target_indices(tp: u32) -> Vec<usize> {
        if tp == 1 {
            vec![3, 4, 5]
        } else {
            vec![3, 8, 9, 10, 7]
        }
    }

    fn routed_source_nodes() -> (Node, Node, Node) {
        let num_pairs = 7680u32;
        let gateup = Node {
            catalog: 0,
            grid: [u64::from(num_pairs), 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: vec![
                ptr(0x1000),
                ptr(0x2000),
                ptr(0x3000),
                ptr(0x4000),
                ptr(0x5000), // projections
                ptr(0x6000), // topk_ids
                ptr(0x7000),
                ptr(0x8000),
                u32b(num_pairs),
            ],
            slots: Vec::new(),
        };
        let act = Node {
            catalog: 1,
            grid: [u64::from(num_pairs), 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: vec![
                ptr(0x5000), // projections
                ptr(0x9000), // hq
                ptr(0xa000), // hs
                u32b(num_pairs),
            ],
            slots: Vec::new(),
        };
        let phase2 = Node {
            catalog: 2,
            grid: [u64::from(num_pairs / 2), 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: vec![
                ptr(0x9000), // hq
                ptr(0xa000), // hs
                ptr(0xb000), // w2
                ptr(0xc000), // s2
                ptr(0x6000), // topk_ids
                ptr(0xd000), // topk_w
                ptr(0xe000), // y
                u32b(num_pairs),
                u32b(2),
            ],
            slots: Vec::new(),
        };
        (gateup, act, phase2)
    }

    fn routed_graph() -> Graph {
        let (gateup, act, phase2) = routed_source_nodes();
        let other = || {
            Record::Node(Node {
                catalog: 10,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: Vec::new(),
                slots: Vec::new(),
            })
        };
        Graph {
            records: vec![
                other(),
                Record::Node(gateup),
                Record::Node(act),
                Record::Node(phase2),
                other(),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 2,
                    to: 3,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 3,
                    to: 4,
                    tag: [0; 8],
                }),
            ],
        }
    }

    fn routed_arena(rule: &RoutedSequenceRule) -> ScratchArena {
        ScratchArena {
            device: "scratch".into(),
            base: 0x1_0000_0000,
            bytes: rule.scratch_bytes(),
        }
    }

    #[test]
    fn the_design_geometry_has_the_hand_computed_scratch_size() {
        // total_pairs = 64*60*2 = 7680; gids 256, offs 256, rows/pair_w/
        // pair_of_row 3*30720, num_live 256, dout 7680*128*2 = 1966080.
        assert_eq!(routed_rule(1).scratch_bytes(), 2_059_008);
        // tp2 adds partials 2*7680*128*4 = 7864320.
        assert_eq!(routed_rule(2).scratch_bytes(), 9_923_328);
    }

    #[test]
    fn a_three_node_boundary_becomes_the_routed_chain() {
        for tp in [1u32, 2] {
            let rule = routed_rule(tp);
            let targets = routed_target_indices(tp);
            let arena = routed_arena(&rule);
            let mut graph = routed_graph();
            let count = plan_routed_sequence(
                &mut graph,
                &routed_catalog(),
                &targets,
                &rule,
                Some(arena.clone()),
            )
            .expect("plan");
            assert_eq!(count, 1, "tp{tp}");

            let nodes: Vec<&Node> = graph
                .records
                .iter()
                .filter_map(|record| match record {
                    Record::Node(node) => Some(node),
                    _ => None,
                })
                .collect();
            let mut want = vec![10u64];
            want.extend(targets.iter().map(|index| *index as u64));
            want.push(10);
            let got: Vec<u64> = nodes.iter().map(|node| node.catalog).collect();
            assert_eq!(got, want, "tp{tp} node chain");

            // Inbound edge enters route; the chain links every target; the
            // outbound edge leaves the last target.
            let edges: Vec<(u64, u64)> = graph
                .records
                .iter()
                .filter_map(|record| match record {
                    Record::Edge(edge) => Some((edge.from, edge.to)),
                    _ => None,
                })
                .collect();
            let last = targets.len() as u64;
            let mut expected = vec![(0, 1)];
            for index in 1..last {
                expected.push((index, index + 1));
            }
            expected.push((last, last + 1));
            for edge in expected {
                assert!(edges.contains(&edge), "tp{tp} missing edge {edge:?}");
            }
            assert_eq!(edges.len(), targets.len() + 1, "tp{tp} edge count");

            // The route grid is one block, and every target reuses the act
            // node's hq/hs pointers.
            assert_eq!(nodes[1].grid, [1, 1, 1]);
            assert_eq!(nodes[1].block, [256, 1, 1]);
            assert_eq!(nodes[2].args[5], ptr(0x9000));
            assert_eq!(nodes[2].args[6], ptr(0xa000));
            // Route's routing pointers (gids, offs, rows, pair_w, pair_of_row,
            // num_live) are distinct 256-byte-aligned words inside the arena,
            // and GroupedArgs.num_groups_dev points at the second num_live
            // word, not the base.
            let word_at = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("u64"));
            let mut seen = std::collections::BTreeSet::new();
            for index in 2..=7 {
                let value = word_at(&nodes[1].args[index]);
                assert_eq!(value % 256, 0, "tp{tp} route arg {index} alignment");
                assert!(
                    value >= arena.base && value < arena.base + arena.bytes,
                    "tp{tp} route arg {index} outside the arena"
                );
                assert!(seen.insert(value), "tp{tp} route arg {index} aliases");
            }
            let num_live = word_at(&nodes[1].args[7]);
            let num_groups_dev = word_at(&nodes[2].args[4][32..40]);
            assert_eq!(num_groups_dev, num_live + 4);
            // gateup and down are both rank-parallel: `blockIdx.z` selects the
            // rank's K slice (gateup) and its partial plane (down_tp2, which
            // `sum` folds over `world` planes). A tp-wide z is what makes the
            // second plane exist at all.
            assert_eq!(nodes[2].grid[2], u64::from(tp), "tp{tp} gateup grid.z");
            if tp == 2 {
                // down_tp2 reads partials, sum folds them into the BF16 dout
                // the scatter node consumes.
                let down = &nodes[3];
                let sum = &nodes[4];
                let scatter = &nodes[5];
                assert_eq!(down.grid[2], u64::from(tp), "tp{tp} down grid.z");
                assert_eq!(down.args.len(), ROUTED_DOWN_TP2_WIDTHS.len());
                assert_eq!(down.args[5], sum.args[0]);
                assert_eq!(sum.args.len(), ROUTED_SUM_WIDTHS.len());
                assert_eq!(sum.args[1], scatter.args[0]);
                assert_eq!(sum.args[4], u32b(2));
                // The down launch covers exactly the planes `sum` folds.
                let planes = u32::from_le_bytes(sum.args[4].as_slice().try_into().expect("u32"));
                assert_eq!(down.grid[2], u64::from(planes), "tp{tp} down planes");
            } else {
                // tp1: route, gateup, fused phase2 (down + scatter).
                let phase2 = &nodes[3];
                assert_eq!(phase2.args[0], nodes[2].args[5]); // hq
                assert_eq!(phase2.args[1], nodes[2].args[6]); // hs
                assert_eq!(phase2.args[5], nodes[1].args[5]); // pair_w
                assert_eq!(phase2.args[6], nodes[1].args[6]); // pair_of_row
                assert_eq!(phase2.args.len(), ROUTED_PHASE2_WIDTHS.len());
            }
        }
    }

    #[test]
    fn a_missing_arena_refuses_the_graph() {
        let rule = routed_rule(1);
        let mut graph = routed_graph();
        let before = graph.records.len();
        let error = plan_routed_sequence(
            &mut graph,
            &routed_catalog(),
            &routed_target_indices(1),
            &rule,
            None,
        )
        .expect_err("a routed rule without an arena must refuse");
        assert!(format!("{error:#}").contains("scratch arena"), "{error:#}");
        assert_eq!(graph.records.len(), before);
    }

    #[test]
    fn an_arena_one_byte_short_refuses_the_graph() {
        let rule = routed_rule(1);
        let mut graph = routed_graph();
        let mut arena = routed_arena(&rule);
        arena.bytes = rule.scratch_bytes() - 1;
        let error = plan_routed_sequence(
            &mut graph,
            &routed_catalog(),
            &routed_target_indices(1),
            &rule,
            Some(arena),
        )
        .expect_err("an undersized arena must refuse");
        assert!(format!("{error:#}").contains("needs"), "{error:#}");
    }

    #[test]
    fn a_projection_pointer_mismatch_refuses_the_graph() {
        let rule = routed_rule(1);
        let mut graph = routed_graph();
        if let Record::Node(act) = &mut graph.records[2] {
            act.args[0] = ptr(0x1234);
        }
        let before = graph.records.len();
        let error = plan_routed_sequence(
            &mut graph,
            &routed_catalog(),
            &routed_target_indices(1),
            &rule,
            Some(routed_arena(&rule)),
        )
        .expect_err("mismatched projections must refuse");
        assert!(format!("{error:#}").contains("projections"), "{error:#}");
        assert_eq!(graph.records.len(), before);
    }

    #[test]
    fn the_signed_overlay_parser_accepts_a_routed_rule() {
        let functions: Vec<serde_json::Value> = [
            ("kindle_mini_route", ROUTE_WIDTHS),
            ("kindle_mini_gateup", ROUTED_GATEUP_WIDTHS),
            ("kindle_mini_phase2", ROUTED_PHASE2_WIDTHS),
        ]
        .iter()
        .map(|(symbol, widths)| serde_json::json!({"symbol": symbol, "parameter_sizes": widths}))
        .collect();
        let json = serde_json::json!({
            "schema": "flare.kindle-nodes.v1",
            "asset": "kindle.kernels",
            "asset_sha256": "0".repeat(64),
            "arch": "sm_120",
            "functions": functions,
            "rules": [{
                "id": "mini-routed",
                "kind": ROUTED_KIND,
                "gateup": "dsv41_mini_gateup_kernel",
                "act": "dsv41_mini_act_kernel",
                "phase2": "dsv41_mini_phase2_kernel",
                "targets": [
                    "kindle_mini_route",
                    "kindle_mini_gateup",
                    "kindle_mini_phase2"
                ],
                "graphs": ["decode*"],
                "geometry": {
                    "hidden": 128,
                    "inter": 64,
                    "experts": 4,
                    "topk": 2,
                    "history": 60,
                    "max_rows": 64
                },
                "scratch_device": "scratch",
                "tp": 1
            }],
        });
        let overlay = crate::kindle::Overlay::from_bytes(json.to_string().as_bytes())
            .expect("the routed overlay must parse and validate");
        assert_eq!(overlay.functions.len(), 3);
        assert_eq!(overlay.rules.len(), 1);
    }

    const REPLACE_WIDTHS: [u32; 10] = [8, 8, 8, 8, 8, 8, 4, 4, 4, 4];

    fn replace_rule() -> SymbolReplaceRule {
        SymbolReplaceRule {
            id: "mini-shared-gateup".into(),
            kind: REPLACE_KIND.into(),
            source: "dsv41_mini_shared_gateup_kernel".into(),
            target: "kindle_mini_shared_gateup".into(),
            graphs: vec!["decode*".into()],
            match_mode: "function".into(),
            parameter_sizes: REPLACE_WIDTHS.to_vec(),
            launch: ReplaceLaunch {
                rows_arg: 6,
                history_arg: 7,
                block: [64, 1, 1],
            },
        }
    }

    fn replace_catalog() -> Vec<CatalogRow> {
        vec![
            CatalogRow {
                module: "pkg".into(),
                function: "dsv41_mini_shared_gateup_kernel".into(),
                kinds: REPLACE_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "kindle-overlay".into(),
                function: "kindle_mini_shared_gateup".into(),
                kinds: REPLACE_WIDTHS.to_vec(),
                attrs: Vec::new(),
            },
        ]
    }

    fn replace_node(grid_x: u64) -> Node {
        let mut args: Vec<Vec<u8>> = (1..=6).map(|i| ptr(0x1000 * i)).collect();
        for value in [2u32, 60, 128, 64] {
            args.push(u32b(value));
        }
        Node {
            catalog: 0,
            grid: [grid_x, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args,
            slots: Vec::new(),
        }
    }

    #[test]
    fn symbol_replace_keeps_the_arguments_and_swaps_the_launch() {
        let catalog = replace_catalog();
        let mut graph = Graph {
            records: vec![
                Record::Node(replace_node(120)),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0u8; 8],
                }),
            ],
        };
        let count = plan_symbol_replace(&mut graph, &catalog, 1, &replace_rule()).expect("replace");
        assert_eq!(count, 1);
        let Record::Node(node) = &graph.records[0] else {
            panic!("the replaced record is not a node");
        };
        assert_eq!(node.catalog, 1);
        assert_eq!(node.grid, [120, 1, 1]);
        assert_eq!(node.block, [64, 1, 1]);
        assert_eq!(node.args, replace_node(120).args, "arguments are verbatim");
        // The edge records are untouched by an in-place replacement.
        assert_eq!(graph.records.len(), 2);
        assert!(matches!(graph.records[1], Record::Edge(_)));
    }

    #[test]
    fn symbol_replace_refuses_a_grid_it_cannot_derive() {
        let catalog = replace_catalog();
        let mut graph = Graph {
            records: vec![Record::Node(replace_node(119))],
        };
        let error = plan_symbol_replace(&mut graph, &catalog, 1, &replace_rule())
            .expect_err("a grid the rule cannot reproduce must be refused");
        assert!(format!("{error:#}").contains("captured grid"), "{error:#}");
    }

    #[test]
    fn symbol_replace_refuses_a_target_with_a_different_abi() {
        let mut catalog = replace_catalog();
        catalog[1].kinds = vec![8, 8, 8, 8, 8, 8, 4, 4, 4];
        let mut graph = Graph {
            records: vec![Record::Node(replace_node(120))],
        };
        let error = plan_symbol_replace(&mut graph, &catalog, 1, &replace_rule())
            .expect_err("an ABI mismatch must be refused");
        assert!(format!("{error:#}").contains("target"), "{error:#}");
    }

    #[test]
    fn symbol_replace_overlay_json_parses_and_validates() {
        let json = serde_json::json!({
            "schema": "flare.kindle-nodes.v1",
            "asset": "kindle.kernels",
            "asset_sha256": "0".repeat(64),
            "arch": "sm_120a",
            "functions": [{
                "symbol": "kindle_mini_shared_gateup",
                "parameter_sizes": REPLACE_WIDTHS,
            }],
            "rules": [{
                "id": "mini-shared-gateup",
                "kind": REPLACE_KIND,
                "source": "dsv41_mini_shared_gateup_kernel",
                "target": "kindle_mini_shared_gateup",
                "graphs": ["decode*"],
                "match": "function",
                "parameter_sizes": REPLACE_WIDTHS,
                "launch": {"rows_arg": 6, "history_arg": 7, "block": [64, 1, 1]},
            }],
        });
        let overlay = crate::kindle::Overlay::from_bytes(json.to_string().as_bytes())
            .expect("the symbol_replace overlay must parse and validate");
        assert_eq!(overlay.functions.len(), 1);
        assert_eq!(overlay.rules.len(), 1);
        match &overlay.rules[0] {
            crate::kindle::Rule::Replace(rule) => {
                assert_eq!(rule.target, "kindle_mini_shared_gateup");
                assert_eq!(rule.source, "dsv41_mini_shared_gateup_kernel");
            }
            other => panic!("parsed as the wrong rule kind: {other:?}"),
        }
    }
