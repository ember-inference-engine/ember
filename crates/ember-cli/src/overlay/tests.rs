//! The `overlay` planner tests, moved out of `overlay.rs` unchanged.
    use super::*;
    use ember_core::graph::Slot;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const BASE: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const MODULE_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";
    const OTHER_SHA: &str = "3333333333333333333333333333333333333333333333333333333333333333";

    fn digest(bytes: &[u8]) -> String {
        sha256_hex(bytes)
    }

    fn catalog_row(
        module: &str,
        function: &str,
        kinds: &[u32],
        attrs: &[(u32, i32)],
    ) -> CatalogRow {
        CatalogRow {
            module: module.to_owned(),
            function: function.to_owned(),
            kinds: kinds.to_vec(),
            attrs: attrs
                .iter()
                .map(|(id, value)| Attribute {
                    id: *id,
                    value: *value,
                })
                .collect(),
        }
    }

    fn node(catalog: u64, args: Vec<Vec<u8>>, grid: [u64; 3], block: [u64; 3]) -> Record {
        Record::Node(Node {
            catalog,
            grid,
            block,
            shared: 0,
            args,
            slots: Vec::new(),
        })
    }

    fn node_with_slots(catalog: u64, args: Vec<Vec<u8>>, slots: Vec<Slot>) -> Record {
        Record::Node(Node {
            catalog,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args,
            slots,
        })
    }

    fn edge(from: u64, to: u64, tag: u8) -> Record {
        Record::Edge(Edge {
            from,
            to,
            tag: [tag; 8],
        })
    }

    fn graph(records: Vec<Record>) -> Graph {
        Graph { records }
    }

    fn slot_record(graph: &Graph, slot: usize) -> usize {
        graph
            .records
            .iter()
            .enumerate()
            .filter(|(_, record)| !matches!(record, Record::Edge(_)))
            .nth(slot)
            .map(|(index, _)| index)
            .expect("slot exists")
    }

    fn body(graph: &Graph, slot: usize) -> Vec<u8> {
        let encoded = graph.encode();
        record_bodies(&encoded).expect("encoded graph")[slot_record(graph, slot)].to_vec()
    }

    fn source(graph: &Graph, slot: usize, entry: &str) -> Source {
        Source {
            node: slot,
            entry: entry.to_owned(),
            node_sha256: digest(&body(graph, slot)),
            outputs: None,
        }
    }

    fn written_source(graph: &Graph, slot: usize, entry: &str, arg: usize) -> Source {
        written_source_at(graph, slot, entry, arg, 0, false)
    }

    fn written_source_at(
        graph: &Graph,
        slot: usize,
        entry: &str,
        arg: usize,
        offset: usize,
        dead: bool,
    ) -> Source {
        let mut source = source(graph, slot, entry);
        source.outputs = Some(vec![Output { arg, offset, dead }]);
        source
    }

    fn swap_edit(node: usize, entry: &str, arg_sizes: &[u32], graph: &Graph) -> Edit {
        Edit {
            rank: 0,
            graph: "decode1".to_owned(),
            sources: vec![source(graph, node, entry)],
            module: format!("{MODULE_PREFIX}new.cubin"),
            filename: "new.cubin".to_owned(),
            module_sha256: MODULE_SHA.to_owned(),
            entry: "new_kernel".to_owned(),
            arg_sizes: arg_sizes.to_vec(),
            bindings: Bindings::Inherit,
            grid: None,
            block: None,
            shared_bytes: None,
        }
    }

    fn overlay(edits: Vec<Edit>) -> Overlay {
        Overlay {
            base_primary_sha256: BASE.to_owned(),
            deployment: "dep-0".to_owned(),
            edits,
            modules: Vec::new(),
        }
    }

    fn install_and_plan(
        overlay: &Overlay,
        catalog: &mut Vec<CatalogRow>,
        graph: &Graph,
    ) -> Result<Option<GraphPlan>> {
        overlay.install_catalog(0, catalog)?;
        let blob = graph.encode();
        overlay.plan_graph(0, "decode1", &blob, graph, catalog)
    }

    #[test]
    fn a_same_abi_swap_keeps_arguments_slots_and_inherits_geometry() {
        let g = graph(vec![
            node_with_slots(
                0,
                vec![vec![1; 8], vec![2; 8], vec![3; 4]],
                vec![Slot {
                    index: 8,
                    blob: vec![7, 0, 0, 0],
                }],
            ),
            Record::Meta(vec![1, 2, 3]),
            edge(0, 1, 0),
        ]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8, 8, 4], &[(8, 65_536)])];
        let edit = swap_edit(0, "old_kernel", &[8, 8, 4], &g);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("plan")
            .expect("edit");
        assert_eq!(planned.receipts.len(), 1);
        let receipt = &planned.receipts[0];
        assert!(!receipt.fused);
        assert_eq!(receipt.replacement_node, 0);
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog[1].module, format!("{MODULE_PREFIX}new.cubin"));
        assert_eq!(catalog[1].function, "new_kernel");
        assert_eq!(
            catalog[1].attrs,
            vec![Attribute {
                id: 8,
                value: 65_536
            }]
        );
        let Record::Node(replaced) = &planned.graph.records[0] else {
            panic!("node 0 must stay a kernel node");
        };
        assert_eq!(replaced.catalog, 1);
        assert_eq!(replaced.args, vec![vec![1; 8], vec![2; 8], vec![3; 4]]);
        assert_eq!(replaced.grid, [1, 1, 1]);
        assert_eq!(replaced.block, [1, 1, 1]);
        assert_eq!(replaced.slots.len(), 1);
        assert_eq!(replaced.slots[0].index, 8);
        // The untouched record and edge are preserved.
        assert!(matches!(planned.graph.records[1], Record::Meta(_)));
        assert_eq!(planned.graph.records[2], edge(0, 1, 0));
    }

    #[test]
    fn a_swap_can_state_new_geometry() {
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            Record::Meta(vec![1]),
            edge(0, 1, 0),
        ]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let mut edit = swap_edit(0, "old_kernel", &[8], &g);
        edit.grid = Some([8, 2, 1]);
        edit.block = Some([128, 1, 1]);
        edit.shared_bytes = Some(16_384);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("plan")
            .expect("edit");
        let Record::Node(replaced) = &planned.graph.records[0] else {
            panic!();
        };
        assert_eq!(replaced.grid, [8, 2, 1]);
        assert_eq!(replaced.block, [128, 1, 1]);
        assert_eq!(replaced.shared, 16_384);
    }

    #[test]
    fn a_zero_argument_swap_is_bindable() {
        let g = graph(vec![node(0, Vec::new(), [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[], &[])];
        let edit = swap_edit(0, "old_kernel", &[], &g);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("zero-arg swap")
            .expect("edit");
        let Record::Node(node) = &planned.graph.records[0] else {
            panic!();
        };
        assert!(node.args.is_empty());
        assert_eq!(node.catalog, 1);
        assert_eq!(catalog[1].kinds, Vec::<u32>::new());
    }

    fn packed_rebind_graph() -> Graph {
        let mut packed = Vec::new();
        packed.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        packed.extend_from_slice(&0x99aa_bbcc_ddee_ff00u64.to_le_bytes());
        graph(vec![
            node_with_slots(
                0,
                vec![packed, 42u32.to_le_bytes().to_vec()],
                vec![Slot {
                    index: 8,
                    blob: vec![7, 0, 0, 0],
                }],
            ),
            Record::Meta(vec![1]),
            edge(0, 1, 9),
        ])
    }

    fn rebind_catalog() -> Vec<CatalogRow> {
        vec![catalog_row("pkg", "old_kernel", &[16, 4], &[(8, 4096)])]
    }

    fn rebind_edit(g: &Graph) -> Edit {
        let mut edit = swap_edit(0, "old_kernel", &[8, 4, 4], g);
        edit.bindings = Bindings::Explicit(vec![
            Binding::Slice {
                node: 0,
                arg: 0,
                offset: 8,
            },
            Binding::Literal { value: 0xDEAD_BEEF },
            Binding::Copy { node: 0, arg: 1 },
        ]);
        edit.grid = Some([2, 1, 1]);
        edit.block = Some([64, 1, 1]);
        edit.shared_bytes = Some(0);
        edit
    }

    #[test]
    fn a_one_node_explicit_rebind_slices_literals_and_preserves_attrs() {
        let g = packed_rebind_graph();
        let mut catalog = rebind_catalog();
        let planned = install_and_plan(&overlay(vec![rebind_edit(&g)]), &mut catalog, &g)
            .expect("rebind")
            .expect("edit");
        let Record::Node(node) = &planned.graph.records[0] else {
            panic!();
        };
        let mut second_pointer = Vec::new();
        second_pointer.extend_from_slice(&0x99aa_bbcc_ddee_ff00u64.to_le_bytes());
        assert_eq!(
            node.args,
            vec![
                second_pointer,
                0xDEAD_BEEFu32.to_le_bytes().to_vec(),
                42u32.to_le_bytes().to_vec()
            ]
        );
        assert_eq!(node.grid, [2, 1, 1]);
        assert_eq!(node.block, [64, 1, 1]);
        assert_eq!(node.slots.len(), 1, "captured launch slots are preserved");
        assert_eq!(node.slots[0].index, 8);
        assert_eq!(catalog[1].attrs, catalog[0].attrs, "source attrs survive");
        // The Meta and edge records are untouched by a one-node rebind.
        assert_eq!(planned.graph.records[1], Record::Meta(vec![1]));
        assert_eq!(planned.graph.records[2], edge(0, 1, 9));
    }

    #[test]
    fn a_slice_past_the_old_argument_or_overflowing_is_refused() {
        for offset in [12u64, u64::MAX] {
            let g = packed_rebind_graph();
            let mut catalog = rebind_catalog();
            let mut edit = rebind_edit(&g);
            edit.bindings = Bindings::Explicit(vec![
                Binding::Slice {
                    node: 0,
                    arg: 0,
                    offset,
                },
                Binding::Literal { value: 1 },
                Binding::Copy { node: 0, arg: 1 },
            ]);
            let error =
                install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("slice bounds");
            let text = format!("{error:#}");
            assert!(
                text.contains("exceeds") || text.contains("overflows"),
                "{offset}: {text}"
            );
        }
    }

    #[test]
    fn a_literal_must_be_exactly_four_bytes() {
        let g = packed_rebind_graph();
        let mut catalog = rebind_catalog();
        let mut edit = rebind_edit(&g);
        edit.arg_sizes = vec![16, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Literal { value: 1 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("literal width");
        assert!(format!("{error:#}").contains("literal is 4 B"), "{error:#}");
    }

    #[test]
    fn an_explicit_rebind_requires_explicit_geometry() {
        let g = packed_rebind_graph();
        let mut catalog = rebind_catalog();
        let mut edit = rebind_edit(&g);
        edit.shared_bytes = None;
        let error = install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("geometry");
        assert!(
            format!("{error:#}").contains("no explicit shared_bytes"),
            "{error:#}"
        );
    }

    #[test]
    fn catalog_and_modules_are_filtered_to_the_asked_rank() {
        let g0 = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let g1 = graph(vec![node(0, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut e0 = swap_edit(0, "old0", &[8], &g0);
        e0.rank = 0;
        e0.entry = "new".to_owned();
        let mut e1 = swap_edit(0, "old1", &[8], &g1);
        e1.rank = 1;
        e1.entry = "new".to_owned();
        e1.module = format!("{MODULE_PREFIX}other.cubin");
        e1.filename = "other.cubin".to_owned();
        let overlay = Overlay {
            base_primary_sha256: BASE.to_owned(),
            deployment: "dep-0".to_owned(),
            edits: vec![e0, e1],
            modules: vec![
                ModuleImage {
                    name: format!("{MODULE_PREFIX}new.cubin"),
                    filename: "new.cubin".to_owned(),
                    bytes: Arc::from(vec![1u8]),
                },
                ModuleImage {
                    name: format!("{MODULE_PREFIX}other.cubin"),
                    filename: "other.cubin".to_owned(),
                    bytes: Arc::from(vec![2u8]),
                },
            ],
        };
        let modules0: Vec<&str> = overlay.modules_for(0).map(|m| m.name.as_str()).collect();
        let modules1: Vec<&str> = overlay.modules_for(1).map(|m| m.name.as_str()).collect();
        assert_eq!(modules0, vec![format!("{MODULE_PREFIX}new.cubin")]);
        assert_eq!(modules1, vec![format!("{MODULE_PREFIX}other.cubin")]);

        let mut catalog0 = vec![catalog_row("pkg", "old0", &[8], &[])];
        overlay.install_catalog(0, &mut catalog0).expect("rank 0");
        assert_eq!(catalog0.len(), 2);
        // Rank 1's source does not exist in rank 0's catalog, so installing
        // rank 1 into this catalog must fail rather than looking it up.
        let error = overlay
            .install_catalog(1, &mut catalog0)
            .expect_err("rank 1 source absent");
        assert!(
            format!("{error:#}").contains("not in the package catalog"),
            "{error:#}"
        );
        let mut catalog1 = vec![catalog_row("pkg", "old1", &[8], &[])];
        overlay.install_catalog(1, &mut catalog1).expect("rank 1");
        assert_eq!(catalog1.len(), 2);
    }

    #[test]
    fn a_swap_with_a_different_abi_is_refused() {
        let g = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let edit = swap_edit(0, "old_kernel", &[4], &g);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("ABI mismatch");
        assert!(format!("{error:#}").contains("same-ABI swap"), "{error:#}");
    }

    #[test]
    fn a_wrong_source_digest_is_refused() {
        let g = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let mut edit = swap_edit(0, "old_kernel", &[8], &g);
        edit.sources[0].node_sha256 = OTHER_SHA.to_owned();
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("digest mismatch");
        assert!(
            format!("{error:#}").contains("record hashes to"),
            "{error:#}"
        );
    }

    /// A node record whose original body is deliberately non-canonical: the
    /// slot's zero `index` field is omitted and an unknown inner field is
    /// present. `Graph::encode` emits the zero field and drops the unknown
    /// field, so hashing the re-encoding cannot match this record.
    fn noncanonical_node_blob() -> Vec<u8> {
        use ember_core::pb;
        let mut inner = Vec::new();
        let mut dims = Vec::new();
        pb::put_varint(&mut dims, 1);
        pb::put_varint(&mut dims, 1);
        pb::put_varint(&mut dims, 1);
        pb::put_bytes(&mut inner, 2, &dims);
        pb::put_bytes(&mut inner, 3, &dims);
        let mut arg = Vec::new();
        pb::put_bytes(&mut arg, 1, &[1u8; 8]);
        pb::put_msg(&mut inner, 5, &arg);
        let mut blob = Vec::new();
        pb::put_bytes(&mut blob, 1, &[9u8; 4]);
        let mut slot = Vec::new();
        // Field 1 (index) omitted because it is zero; only the blob is sent.
        pb::put_msg(&mut slot, 2, &blob);
        pb::put_msg(&mut inner, 6, &slot);
        pb::put_u64(&mut inner, 9, 0xDEAD_BEEF);
        let mut body = Vec::new();
        pb::put_msg(&mut body, 1, &inner);
        body
    }

    fn length_prefixed(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn node_sha256_is_the_original_body_not_a_reencoding() {
        let raw_body = noncanonical_node_blob();
        let raw_graph = length_prefixed(&raw_body);
        let parsed = Graph::parse(&raw_graph).expect("non-canonical graph");
        let encoded_body = record_bodies(&parsed.encode()).expect("encoded")[0].to_vec();
        assert_ne!(
            digest(&raw_body),
            digest(&encoded_body),
            "the fixture must expose a canonicalization difference"
        );
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let mut edit = swap_edit(0, "old_kernel", &[8], &parsed);
        edit.sources[0].node_sha256 = digest(&raw_body);
        let verified = overlay(vec![edit.clone()]);
        verified.install_catalog(0, &mut catalog).expect("install");
        let planned = verified
            .plan_graph(0, "decode1", &raw_graph, &parsed, &catalog)
            .expect("raw bodies")
            .expect("edit");
        assert_eq!(planned.receipts.len(), 1);

        // The canonical re-encoding is a different pin and must be refused.
        let mut wrong = edit;
        wrong.sources[0].node_sha256 = digest(&encoded_body);
        let refused = overlay(vec![wrong]);
        refused.install_catalog(0, &mut catalog).expect("install");
        let error = refused
            .plan_graph(0, "decode1", &raw_graph, &parsed, &catalog)
            .expect_err("canonicalized pin");
        assert!(
            format!("{error:#}").contains("record hashes to"),
            "{error:#}"
        );
    }

    #[test]
    fn the_lowered_executable_arguments_are_the_ones_bound() {
        let pinned = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let lowered = graph(vec![node(0, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let edit = swap_edit(0, "old_kernel", &[8], &pinned);
        let overlay = overlay(vec![edit]);
        overlay.install_catalog(0, &mut catalog).expect("install");
        let blob = pinned.encode();
        let planned = overlay
            .plan_graph(0, "decode1", &blob, &lowered, &catalog)
            .expect("lowered args")
            .expect("edit");
        let Record::Node(replaced) = &planned.graph.records[0] else {
            panic!();
        };
        assert_eq!(replaced.args, vec![vec![2; 8]]);
    }

    #[test]
    fn a_record_count_mismatch_between_raw_and_executable_is_refused() {
        let pinned = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            Record::Meta(vec![1]),
        ]);
        let executable = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let edit = swap_edit(0, "old_kernel", &[8], &pinned);
        let overlay = overlay(vec![edit]);
        overlay.install_catalog(0, &mut catalog).expect("install");
        let blob = pinned.encode();
        let error = overlay
            .plan_graph(0, "decode1", &blob, &executable, &catalog)
            .expect_err("record count mismatch");
        assert!(
            format!("{error:#}").contains("length-framed record"),
            "{error:#}"
        );
    }

    #[test]
    fn a_wrong_source_entry_is_refused() {
        let g = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![
            catalog_row("pkg", "old_kernel", &[8], &[]),
            catalog_row("pkg", "other_kernel", &[8], &[]),
        ];
        let mut edit = swap_edit(0, "old_kernel", &[8], &g);
        edit.sources[0].entry = "other_kernel".to_owned();
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("entry mismatch");
        assert!(format!("{error:#}").contains("manifest names"), "{error:#}");
    }

    #[test]
    fn a_source_outside_the_graph_is_refused() {
        let g = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let mut edit = swap_edit(0, "old_kernel", &[8], &g);
        edit.sources[0].node = 9;
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("outside graph");
        assert!(
            format!("{error:#}").contains("outside the graph"),
            "{error:#}"
        );
    }

    #[test]
    fn a_non_kernel_source_is_refused() {
        let g = graph(vec![
            Record::Meta(vec![1]),
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
        ]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let mut edit = swap_edit(0, "old_kernel", &[8], &g);
        // The manifest's entry matches the catalog but the record is meta, so
        // the digest of the meta body is what is pinned.
        edit.sources[0].node_sha256 = digest(&body(&g, 0));
        let error = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect_err("meta is not a kernel");
        assert!(
            format!("{error:#}").contains("not a kernel node"),
            "{error:#}"
        );
    }

    #[test]
    fn planning_an_unlisted_rank_or_graph_is_a_no_op() {
        let g = graph(vec![node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1])]);
        let mut catalog = vec![catalog_row("pkg", "old_kernel", &[8], &[])];
        let edit = swap_edit(0, "old_kernel", &[8], &g);
        let overlay = overlay(vec![edit]);
        overlay.install_catalog(0, &mut catalog).expect("install");
        let blob = g.encode();
        assert!(overlay
            .plan_graph(1, "decode1", &blob, &g, &catalog)
            .expect("rank 1")
            .is_none());
        assert!(overlay
            .plan_graph(0, "prefill1", &blob, &g, &catalog)
            .expect("other graph")
            .is_none());
    }

    fn fusion_graph() -> Graph {
        // slots: 0 = s0, 1 = s1, 2 = predecessor, 3 = successor, 4 = meta
        graph(vec![
            node(0, vec![vec![1; 8], vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![3; 8]], [1, 1, 1], [1, 1, 1]),
            node(2, vec![vec![4; 8]], [1, 1, 1], [1, 1, 1]),
            node(3, vec![vec![5; 8]], [1, 1, 1], [1, 1, 1]),
            Record::Meta(vec![9]),
            edge(0, 1, 0),
            edge(2, 0, 0x22),
            edge(1, 3, 0x33),
        ])
    }

    fn fusion_edit(g: &Graph) -> Edit {
        Edit {
            rank: 0,
            graph: "decode1".to_owned(),
            sources: vec![
                written_source(g, 0, "old0", 1),
                written_source(g, 1, "old1", 0),
            ],
            module: format!("{MODULE_PREFIX}fused.cubin"),
            filename: "fused.cubin".to_owned(),
            module_sha256: MODULE_SHA.to_owned(),
            entry: "fused_kernel".to_owned(),
            arg_sizes: vec![8, 8],
            // New args: s1's pointer then s0's pointer.
            bindings: Bindings::Explicit(vec![
                Binding::Copy { node: 1, arg: 0 },
                Binding::Copy { node: 0, arg: 1 },
            ]),
            grid: Some([2, 1, 1]),
            block: Some([128, 1, 1]),
            shared_bytes: Some(0),
            // The graph's own digests are filled by the helper.
        }
    }

    fn fusion_catalog() -> Vec<CatalogRow> {
        vec![
            catalog_row("pkg", "old0", &[8, 8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
            catalog_row("pkg", "pred", &[8], &[]),
            catalog_row("pkg", "succ", &[8], &[]),
        ]
    }

    #[test]
    fn a_proven_chain_fuses_into_one_node_and_preserves_outside_edges() {
        let g = fusion_graph();
        let mut catalog = fusion_catalog();
        let edit = fusion_edit(&g);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("plan")
            .expect("edit");
        let receipt = &planned.receipts[0];
        assert!(receipt.fused);
        assert_eq!(receipt.replacement_node, 0);
        assert_eq!(receipt.sources.len(), 2);
        assert_eq!(receipt.grid, [2, 1, 1]);
        // s0 removed; s1's slot becomes the replacement. Outside records keep
        // their relative order.
        let out = &planned.graph;
        let Record::Node(fused) = &out.records[0] else {
            panic!("replacement must be a kernel node");
        };
        assert_eq!(fused.catalog, 4);
        assert_eq!(fused.args, vec![vec![3; 8], vec![2; 8]]);
        assert_eq!(fused.grid, [2, 1, 1]);
        assert_eq!(fused.block, [128, 1, 1]);
        assert!(fused.slots.is_empty());
        assert_eq!(
            out.records[1],
            node(2, vec![vec![4; 8]], [1, 1, 1], [1, 1, 1])
        );
        assert_eq!(
            out.records[2],
            node(3, vec![vec![5; 8]], [1, 1, 1], [1, 1, 1])
        );
        assert_eq!(out.records[3], Record::Meta(vec![9]));
        // old (2 -> 0) becomes (1 -> 0); old (1 -> 3) becomes (0 -> 2).
        assert_eq!(out.records[4], edge(1, 0, 0x22));
        assert_eq!(out.records[5], edge(0, 2, 0x33));
        assert_eq!(out.records.len(), 6);
    }

    #[test]
    fn nodes_replaced_counts_every_source_across_fusions_and_ranks() {
        let g = fusion_graph();
        let fusion = fusion_edit(&g);
        let mut swap = swap_edit(2, "pred", &[8], &g);
        swap.rank = 1;
        let world = overlay(vec![fusion, swap]);
        // Two fusion sources plus one rank-1 swap, not two edits/receipts.
        assert_eq!(world.nodes_replaced(), 3);
    }

    #[test]
    fn two_disjoint_fusions_in_one_graph_are_contracted_together() {
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            node(2, vec![vec![3; 8]], [1, 1, 1], [1, 1, 1]),
            node(3, vec![vec![4; 8]], [1, 1, 1], [1, 1, 1]),
            edge(0, 1, 0),
            edge(2, 3, 0),
            edge(1, 2, 0x33),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
            catalog_row("pkg", "old2", &[8], &[]),
            catalog_row("pkg", "old3", &[8], &[]),
        ];
        let mut first = fusion_edit(&g);
        first.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        first.arg_sizes = vec![8, 8];
        first.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        first.entry = "fused_a".to_owned();
        let mut second = first.clone();
        second.sources = vec![
            written_source(&g, 2, "old2", 0),
            written_source(&g, 3, "old3", 0),
        ];
        second.entry = "fused_b".to_owned();
        second.module = format!("{MODULE_PREFIX}fused_b.cubin");
        second.filename = "fused_b.cubin".to_owned();
        let planned = install_and_plan(&overlay(vec![first, second]), &mut catalog, &g)
            .expect("two fusions")
            .expect("edits");
        assert_eq!(planned.receipts.len(), 2);
        assert_eq!(planned.receipts[0].replacement_node, 0);
        assert_eq!(planned.receipts[1].replacement_node, 1);
        // Internal edges vanish; the A -> B outside edge stays and is tagged.
        assert_eq!(planned.graph.records.len(), 3);
        assert_eq!(planned.graph.records[2], edge(0, 1, 0x33));
    }

    #[test]
    fn two_fusions_composing_into_a_cycle_are_refused() {
        // a -> b (fusion A), a -> x -> c, d -> y -> b, c -> d (fusion B).
        // The original DAG is acyclic, but contracting A and B creates
        // A -> x -> B -> y -> A.
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            node(2, vec![vec![3; 8]], [1, 1, 1], [1, 1, 1]),
            node(3, vec![vec![4; 8]], [1, 1, 1], [1, 1, 1]),
            node(4, vec![vec![5; 8]], [1, 1, 1], [1, 1, 1]),
            node(5, vec![vec![6; 8]], [1, 1, 1], [1, 1, 1]),
            edge(0, 1, 0),
            edge(3, 4, 0),
            edge(0, 2, 0x33),
            edge(2, 3, 0x44),
            edge(4, 5, 0x55),
            edge(5, 1, 0x66),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
            catalog_row("pkg", "old2", &[8], &[]),
            catalog_row("pkg", "old3", &[8], &[]),
            catalog_row("pkg", "old4", &[8], &[]),
        ];
        let mut first = fusion_edit(&g);
        first.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        first.arg_sizes = vec![8, 8];
        first.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        first.entry = "fused_a".to_owned();
        let mut second = first.clone();
        second.sources = vec![
            written_source(&g, 3, "old3", 0),
            written_source(&g, 4, "old4", 0),
        ];
        second.entry = "fused_b".to_owned();
        second.module = format!("{MODULE_PREFIX}fused_b.cubin");
        second.filename = "fused_b.cubin".to_owned();
        let error = install_and_plan(&overlay(vec![first, second]), &mut catalog, &g)
            .expect_err("composed cycle");
        assert!(
            format!("{error:#}").contains("dependency cycle"),
            "{error:#}"
        );
    }

    fn contraction_graph(source_tags: [u8; 2], internal_tag: [u8; 8]) -> Graph {
        graph(vec![
            node(0, vec![1u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(1, vec![2u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(2, vec![3u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(3, vec![4u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            Record::Edge(Edge {
                from: 0,
                to: 1,
                tag: internal_tag,
            }),
            edge(0, 2, source_tags[0]),
            edge(1, 2, source_tags[1]),
            edge(2, 3, 0xCD),
        ])
    }

    fn contraction_edit(g: &Graph) -> Edit {
        Edit {
            rank: 0,
            graph: "decode1".to_owned(),
            sources: vec![
                written_source(g, 0, "old0", 0),
                written_source(g, 1, "old1", 0),
            ],
            module: format!("{MODULE_PREFIX}fused.cubin"),
            filename: "fused.cubin".to_owned(),
            module_sha256: MODULE_SHA.to_owned(),
            entry: "fused_kernel".to_owned(),
            arg_sizes: vec![8, 8],
            bindings: Bindings::Explicit(vec![
                Binding::Copy { node: 0, arg: 0 },
                Binding::Copy { node: 1, arg: 0 },
            ]),
            grid: Some([1, 1, 1]),
            block: Some([1, 1, 1]),
            shared_bytes: Some(0),
        }
    }

    #[test]
    fn contraction_collapses_equal_dependency_tags_and_keeps_unrelated_edges() {
        let g = contraction_graph([0xAB, 0xAB], [0; 8]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let planned = install_and_plan(&overlay(vec![contraction_edit(&g)]), &mut catalog, &g)
            .expect("equal tags")
            .expect("edit");
        assert_eq!(
            planned.graph.records.len(),
            5,
            "3 nodes + one collapsed edge + one untouched edge"
        );
        assert_eq!(planned.graph.records[3], edge(0, 1, 0xAB));
        assert_eq!(planned.graph.records[4], edge(1, 2, 0xCD));
    }

    #[test]
    fn contraction_refuses_incompatible_duplicate_dependency_tags() {
        let g = contraction_graph([0xAB, 0xAC], [0; 8]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let error = install_and_plan(&overlay(vec![contraction_edit(&g)]), &mut catalog, &g)
            .expect_err("incompatible tags");
        let text = format!("{error:#}");
        assert!(text.contains("incompatible tags"), "{text}");
        assert!(text.contains("abababababababab"), "{text}");
        assert!(text.contains("acacacacacacacac"), "{text}");
    }

    #[test]
    fn contraction_refuses_an_annotated_internal_dependency() {
        let mut internal = [0u8; 8];
        internal[2] = 1; // a programmatic dependency, not ordinary completion
        let g = contraction_graph([0xAB, 0xAB], internal);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let error = install_and_plan(&overlay(vec![contraction_edit(&g)]), &mut catalog, &g)
            .expect_err("internal annotation");
        let text = format!("{error:#}");
        assert!(text.contains("early/programmatic"), "{text}");
        assert!(text.contains("0000010000000000"), "{text}");
    }

    #[test]
    fn a_group_that_renumbers_the_first_two_slots_refuses_a_shadow_graph() {
        let g = graph(vec![
            node(0, vec![1u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(1, vec![2u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(2, vec![3u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            Record::Meta(Graph::SHADOW.to_vec()),
            edge(0, 1, 0),
            edge(1, 2, 0),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let error = install_and_plan(&overlay(vec![contraction_edit(&g)]), &mut catalog, &g)
            .expect_err("shadow dependency");
        assert!(
            format!("{error:#}").contains("implicit SHADOW 0 -> 1"),
            "{error:#}"
        );
    }

    #[test]
    fn a_dead_write_on_a_graph_with_a_named_bind_is_refused() {
        let mut g = output_graph([0x1111, 0x2222, 0x3333]);
        g.records.push(Record::Bind(ember_core::graph::Bind {
            src: "a".to_owned(),
            src_offset: 0,
            dst: "b".to_owned(),
            dst_offset: 0,
            size: 8,
        }));
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let error = install_and_plan(&overlay(vec![output_edit(&g, true)]), &mut catalog, &g)
            .expect_err("named bind");
        assert!(format!("{error:#}").contains("Record::Bind"), "{error:#}");
    }

    #[test]
    fn an_unrelated_shifted_edge_is_not_treated_as_a_new_merge() {
        let g = graph(vec![
            node(0, vec![1u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(1, vec![2u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(2, vec![3u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            node(3, vec![4u64.to_le_bytes().to_vec()], [1, 1, 1], [1, 1, 1]),
            edge(0, 1, 0),
            edge(2, 3, 0xAA),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let planned = install_and_plan(&overlay(vec![contraction_edit(&g)]), &mut catalog, &g)
            .expect("shifted outside edge")
            .expect("edit");
        assert_eq!(planned.graph.records.len(), 4);
        assert_eq!(planned.graph.records[3], edge(1, 2, 0xAA));
    }

    #[test]
    fn a_fusion_without_a_direct_edge_is_refused() {
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = fusion_edit(&g);
        edit.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        let error = install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("no edge");
        assert!(
            format!("{error:#}").contains("not joined by a direct edge"),
            "{error:#}"
        );
    }

    #[test]
    fn a_fusion_through_an_outside_node_is_refused() {
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            node(2, vec![vec![3; 8]], [1, 1, 1], [1, 1, 1]),
            edge(0, 1, 0),
            edge(0, 2, 0x22),
            edge(2, 1, 0x33),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
            catalog_row("pkg", "outside", &[8], &[]),
        ];
        let mut edit = fusion_edit(&g);
        edit.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("outside path");
        assert!(
            format!("{error:#}").contains("dependency cycle")
                || format!("{error:#}").contains("outside node"),
            "{error:#}"
        );
    }

    fn output_graph(pointers: [u64; 3]) -> Graph {
        graph(vec![
            node(
                0,
                vec![pointers[0].to_le_bytes().to_vec()],
                [1, 1, 1],
                [1, 1, 1],
            ),
            node(
                1,
                vec![pointers[1].to_le_bytes().to_vec()],
                [1, 1, 1],
                [1, 1, 1],
            ),
            node(
                2,
                vec![pointers[2].to_le_bytes().to_vec()],
                [1, 1, 1],
                [1, 1, 1],
            ),
            edge(0, 1, 0),
            edge(1, 2, 0),
        ])
    }

    fn output_edit(g: &Graph, first_dead: bool) -> Edit {
        let mut edit = contraction_edit(g);
        edit.sources = vec![
            written_source_at(g, 0, "old0", 0, 0, first_dead),
            written_source(g, 1, "old1", 0),
        ];
        edit.arg_sizes = vec![8];
        edit.bindings = Bindings::Explicit(vec![Binding::Copy { node: 1, arg: 0 }]);
        edit
    }

    #[test]
    fn a_dead_output_is_accepted_only_with_no_surviving_pointer_reader() {
        let g = output_graph([0x1111, 0x2222, 0x3333]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let planned = install_and_plan(&overlay(vec![output_edit(&g, true)]), &mut catalog, &g)
            .expect("dead output")
            .expect("edit");
        let Record::Node(node) = &planned.graph.records[0] else {
            panic!();
        };
        assert_eq!(node.args, vec![0x2222u64.to_le_bytes().to_vec()]);
        assert!(node.slots.is_empty());

        let g = output_graph([0x1111, 0x2222, 0x1111]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let error = install_and_plan(&overlay(vec![output_edit(&g, true)]), &mut catalog, &g)
            .expect_err("surviving reader");
        let text = format!("{error:#}");
        assert!(text.contains("surviving node 2"), "{text}");
        assert!(text.contains("known reader cannot be waived"), "{text}");
    }

    #[test]
    fn a_dead_output_must_not_be_materialized_by_a_binding() {
        let g = output_graph([0x1111, 0x2222, 0x3333]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = output_edit(&g, true);
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("dead but bound");
        assert!(
            format!("{error:#}").contains("binding materializes that pointer"),
            "{error:#}"
        );
    }

    #[test]
    fn an_identical_declared_pointer_from_another_source_materializes_the_write() {
        let g = output_graph([0x4444, 0x4444, 0x5555]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = contraction_edit(&g);
        // Only source 1's copy is bound; source 0's declared write is the
        // same pointer and is accepted as a shared write.
        edit.arg_sizes = vec![8];
        edit.bindings = Bindings::Explicit(vec![Binding::Copy { node: 1, arg: 0 }]);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("shared pointer")
            .expect("edit");
        let Record::Node(node) = &planned.graph.records[0] else {
            panic!();
        };
        assert_eq!(node.args, vec![0x4444u64.to_le_bytes().to_vec()]);
    }

    #[test]
    fn a_fusion_source_must_declare_its_outputs() {
        let g = output_graph([0x1111, 0x2222, 0x3333]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = contraction_edit(&g);
        edit.sources = vec![source(&g, 0, "old0"), source(&g, 1, "old1")];
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("no contract");
        assert!(
            format!("{error:#}").contains("missing the producer `outputs`"),
            "{error:#}"
        );
    }

    #[test]
    fn a_declared_write_must_be_a_materialized_pointer_word() {
        let g = output_graph([0x1111, 0x2222, 0x3333]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = output_edit(&g, false);
        edit.sources[0] = written_source_at(&g, 0, "old0", 0, 0, false);
        edit.arg_sizes = vec![8];
        // Source 0's declared pointer is not bound: source 1 supplies the
        // only new argument and carries a different pointer.
        edit.bindings = Bindings::Explicit(vec![Binding::Copy { node: 1, arg: 0 }]);
        let error = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect_err("unmaterialized output");
        assert!(
            format!("{error:#}").contains("not materialized"),
            "{error:#}"
        );
    }

    #[test]
    fn non_adjacent_sources_report_the_intervening_dependency() {
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            Record::Meta(vec![1]),
            edge(0, 2, 0),
            edge(2, 1, 0),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let error = install_and_plan(&overlay(vec![contraction_edit(&g)]), &mut catalog, &g)
            .expect_err("0 and 1 cannot contract through 2");
        assert!(format!("{error:#}").contains("outside path 0 -> 2 -> 1"));
    }

    #[test]
    fn a_fusion_inherits_function_attributes_every_source_shares() {
        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            edge(0, 1, 0),
        ]);
        let shared = [(12, 1), (8, 65_536)];
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &shared),
            catalog_row("pkg", "old1", &[8], &shared),
        ];
        let mut edit = fusion_edit(&g);
        edit.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("shared attributes")
            .expect("edit");
        let Record::Node(replacement) = &planned.graph.records[0] else {
            panic!();
        };
        assert_eq!(
            catalog[replacement.catalog as usize].attrs,
            shared
                .iter()
                .map(|(id, value)| Attribute {
                    id: *id,
                    value: *value,
                })
                .collect::<Vec<_>>()
        );

        let g = graph(vec![
            node(0, vec![vec![1; 8]], [1, 1, 1], [1, 1, 1]),
            node(1, vec![vec![2; 8]], [1, 1, 1], [1, 1, 1]),
            edge(0, 1, 0),
        ]);
        let mut catalog = vec![
            catalog_row("pkg", "old0", &[8], &[(12, 1)]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = fusion_edit(&g);
        edit.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("attributes");
        assert!(
            format!("{error:#}").contains("different function attribute"),
            "{error:#}"
        );
    }

    fn slot(index: u64, blob: &[u8]) -> Slot {
        Slot {
            index,
            blob: blob.to_vec(),
        }
    }

    fn slot_fusion(slots: [Vec<Slot>; 2]) -> (Graph, Vec<CatalogRow>, Edit) {
        let g = graph(vec![
            node_with_slots(0, vec![vec![1; 8]], slots[0].clone()),
            node_with_slots(1, vec![vec![2; 8]], slots[1].clone()),
            edge(0, 1, 0),
        ]);
        let catalog = vec![
            catalog_row("pkg", "old0", &[8], &[]),
            catalog_row("pkg", "old1", &[8], &[]),
        ];
        let mut edit = fusion_edit(&g);
        edit.sources = vec![
            written_source(&g, 0, "old0", 0),
            written_source(&g, 1, "old1", 0),
        ];
        edit.arg_sizes = vec![8, 8];
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 0, arg: 0 },
            Binding::Copy { node: 1, arg: 0 },
        ]);
        (g, catalog, edit)
    }

    #[test]
    fn a_fusion_inherits_equal_captured_slots_and_refuses_a_difference() {
        let shared = vec![slot(2, &[7; 64]), slot(4, &[1; 12])];
        let (g, mut catalog, edit) = slot_fusion([shared.clone(), shared.clone()]);
        let planned = install_and_plan(&overlay(vec![edit]), &mut catalog, &g)
            .expect("equal slots")
            .expect("edit");
        let Record::Node(node) = &planned.graph.records[0] else {
            panic!();
        };
        assert_eq!(node.slots, shared, "the replacement keeps the exact set");

        let (g, mut catalog, edit) =
            slot_fusion([vec![slot(2, &[7; 64])], vec![slot(2, &[8; 64])]]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("slot mismatch");
        assert!(
            format!("{error:#}").contains("attribute 2 differs"),
            "{error:#}"
        );

        let (g, mut catalog, edit) = slot_fusion([vec![slot(2, &[7; 64])], Vec::new()]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("missing slot");
        assert!(
            format!("{error:#}").contains("missing captured launch attribute 2"),
            "{error:#}"
        );
    }

    #[test]
    fn grouped_proof_refuses_event_unknown_and_duplicate_slot_ids() {
        for (slots, wanted) in [
            (vec![slot(7, &[0; 64])], "event handle"),
            (vec![slot(12, &[0; 64])], "event handle"),
            (vec![slot(15, &[0; 64])], "not a CUDA 13.4"),
            (
                vec![slot(99, &[0; 64])],
                "unknown captured launch attribute",
            ),
            (vec![slot(2, &[1; 8]), slot(2, &[1; 8])], "repeats"),
        ] {
            let (g, mut catalog, edit) = slot_fusion([slots.clone(), slots]);
            let error = install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err(wanted);
            assert!(format!("{error:#}").contains(wanted), "{error:#}");
        }
    }

    #[test]
    fn a_fusion_binding_out_of_range_is_refused() {
        let g = fusion_graph();
        let mut catalog = fusion_catalog();
        let mut edit = fusion_edit(&g);
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 2, arg: 0 },
            Binding::Copy { node: 0, arg: 1 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("binding source");
        assert!(format!("{error:#}").contains("names source 2"), "{error:#}");

        let g = fusion_graph();
        let mut catalog = fusion_catalog();
        let mut edit = fusion_edit(&g);
        edit.bindings = Bindings::Explicit(vec![
            Binding::Copy { node: 1, arg: 5 },
            Binding::Copy { node: 0, arg: 1 },
        ]);
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("binding arg");
        assert!(
            format!("{error:#}").contains("names argument 5"),
            "{error:#}"
        );
    }

    #[test]
    fn a_fusion_binding_with_the_wrong_width_is_refused() {
        let g = fusion_graph();
        let mut catalog = fusion_catalog();
        let mut edit = fusion_edit(&g);
        edit.arg_sizes = vec![4, 4];
        let error =
            install_and_plan(&overlay(vec![edit]), &mut catalog, &g).expect_err("binding width");
        assert!(
            format!("{error:#}").contains("manifest states 4 B"),
            "{error:#}"
        );
    }

    #[test]
    fn base_primary_and_target_checks_are_typed_refusals() {
        let empty = overlay(Vec::new());
        assert_eq!(empty.base_primary_sha256(), BASE);

        let mut edit = Edit {
            rank: 2,
            graph: "decode1".to_owned(),
            sources: vec![Source {
                node: 0,
                entry: "old".to_owned(),
                node_sha256: BASE.to_owned(),
                outputs: None,
            }],
            module: format!("{MODULE_PREFIX}m.cubin"),
            filename: "m.cubin".to_owned(),
            module_sha256: MODULE_SHA.to_owned(),
            entry: "new".to_owned(),
            arg_sizes: vec![8],
            bindings: Bindings::Inherit,
            grid: None,
            block: None,
            shared_bytes: None,
        };
        let targeted = overlay(vec![edit.clone()]);
        targeted.check_target("dep-0", 4).expect("inside world");
        assert!(targeted
            .check_target("dep-1", 4)
            .expect_err("deployment")
            .to_string()
            .contains("does not match"));
        assert!(targeted
            .check_target("dep-0", 2)
            .expect_err("rank outside")
            .to_string()
            .contains("targets rank 2"));
        edit.rank = 0;
        let targeted = overlay(vec![edit]);
        let graphs: Vec<&str> = targeted.graphs(0).collect();
        assert_eq!(graphs, vec!["decode1"]);
        assert_eq!(targeted.graphs(1).count(), 0);
    }

    // ---- load-time negative cases ----

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-overlay-{}-{serial}", std::process::id()));
            std::fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn write(&self, name: &str, bytes: &[u8]) {
            std::fs::write(self.0.join(name), bytes).expect("write fixture");
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn cubin() -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2; // ELF64
        bytes[5] = 1; // little-endian
        bytes[6] = 1; // version
        bytes[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        bytes[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        bytes
    }

    fn cubin_with_initialized_global() -> Vec<u8> {
        // Section 0 null, section 1 shstrtab, section 2 `.nv.global.init`.
        let names = b"\0.shstrtab\0.nv.global.init\0";
        let str_offset = 64usize;
        let shoff = (str_offset + names.len() + 7) & !7;
        let shentsize = 64usize;
        let shnum = 3usize;
        let mut bytes = vec![0u8; shoff + shentsize * shnum];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[6] = 1;
        bytes[16..18].copy_from_slice(&2u16.to_le_bytes());
        bytes[18..20].copy_from_slice(&190u16.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        bytes[58..60].copy_from_slice(&(shentsize as u16).to_le_bytes());
        bytes[60..62].copy_from_slice(&(shnum as u16).to_le_bytes());
        bytes[62..64].copy_from_slice(&1u16.to_le_bytes()); // shstrndx
        bytes[str_offset..str_offset + names.len()].copy_from_slice(names);
        let shstr = shoff + shentsize;
        bytes[shstr + 24..shstr + 32].copy_from_slice(&(str_offset as u64).to_le_bytes());
        bytes[shstr + 32..shstr + 40].copy_from_slice(&(names.len() as u64).to_le_bytes());
        let init = shoff + 2 * shentsize;
        bytes[init..init + 4].copy_from_slice(&11u32.to_le_bytes()); // ".nv.global.init"
        bytes[init + 4..init + 8].copy_from_slice(&1u32.to_le_bytes()); // PROGBITS
        bytes[init + 32..init + 40].copy_from_slice(&4u64.to_le_bytes());
        bytes
    }

    fn manifest_json(schema: &str, module_sha: &str, module: &str, extra_edit: &str) -> String {
        format!(
            r#"{{
  "schema": "{schema}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [{{
    "rank": 0,
    "graph": "decode1",
    "sources": [{{"node": 0, "entry": "old", "node_sha256": "{BASE}"}}],
    "module": "{module}",
    "module_sha256": "{module_sha}",
    "entry": "new",
    "arg_sizes": [8],
    "bindings": "inherit"{extra_edit}
  }}]
}}"#
        )
    }

    fn load_fixture(manifest: &str, module: &str, module_bytes: &[u8]) -> Result<Overlay> {
        let dir = TempDir::new();
        dir.write("overlay.json", manifest.as_bytes());
        dir.write(module, module_bytes);
        Overlay::load(dir.path())
    }

    #[test]
    fn a_valid_overlay_loads_and_pins_its_digests() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = manifest_json(SCHEMA, &sha, "new.cubin", "");
        let overlay = load_fixture(&manifest, "new.cubin", &cubin).expect("load");
        assert_eq!(overlay.base_primary_sha256(), BASE);
        assert_eq!(overlay.deployment(), "dep-0");
        assert_eq!(overlay.modules_for(0).count(), 1);
        assert_eq!(overlay.modules_for(1).count(), 0);
        let module = overlay.modules_for(0).next().expect("module");
        assert_eq!(module.name, format!("{MODULE_PREFIX}new.cubin"));
        assert_eq!(module.filename, "new.cubin");
        assert_eq!(module.bytes.as_ref(), cubin.as_slice());
        assert_eq!(overlay.graphs(0).collect::<Vec<_>>(), vec!["decode1"]);
    }

    #[test]
    fn overlay_boot_accepts_a_package_alias_but_not_changed_primary_bytes() -> Result<()> {
        let package = TempDir::new();
        let overlay = TempDir::new();
        let primary = b"official primary";
        package.write("model.safetensors", primary);
        let register = package.path().join("current");
        std::os::unix::fs::symlink(package.path(), &register)?;
        let cubin = cubin();
        let manifest = manifest_json(SCHEMA, &digest(&cubin), "new.cubin", "");
        let manifest = manifest.replacen(BASE, &digest(primary), 1);
        overlay.write("overlay.json", manifest.as_bytes());
        overlay.write("new.cubin", &cubin);

        crate::overlay_boot::load(overlay.path(), &register)?;
        package.write("model.safetensors", b"different primary");
        let error = crate::overlay_boot::load(overlay.path(), &register).unwrap_err();
        assert!(error.to_string().contains("base_primary_sha256"));
        Ok(())
    }

    #[test]
    fn a_one_node_explicit_rebind_manifest_loads() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [{{
    "rank": 0, "graph": "prefill8192",
    "sources": [{{"node": 12, "entry": "old", "node_sha256": "{BASE}"}}],
    "module": "new.cubin", "module_sha256": "{sha}", "entry": "new",
    "arg_sizes": [4, 8],
    "bindings": [{{"u32": 7}}, {{"node": 0, "arg": 0, "offset": 8}}],
    "grid": [4, 1, 1], "block": [128, 1, 1], "shared_bytes": 32768
  }}]
}}"#
        );
        let overlay = load_fixture(&manifest, "new.cubin", &cubin).expect("explicit rebind");
        assert_eq!(overlay.graphs(0).collect::<Vec<_>>(), vec!["prefill8192"]);

        // The same one-node explicit shape is not a swap: it must state its
        // launch geometry explicitly.
        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [{{
    "rank": 0, "graph": "prefill8192",
    "sources": [{{"node": 12, "entry": "old", "node_sha256": "{BASE}"}}],
    "module": "new.cubin", "module_sha256": "{sha}", "entry": "new",
    "arg_sizes": [4],
    "bindings": [{{"u32": 7}}]
  }}]
}}"#
        );
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("geometry");
        assert!(format!("{error:#}").contains("must state"), "{error:#}");

        // Unknown binding keys (and a non-u32 literal type) are refusals.
        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [{{
    "rank": 0, "graph": "prefill8192",
    "sources": [{{"node": 12, "entry": "old", "node_sha256": "{BASE}"}}],
    "module": "new.cubin", "module_sha256": "{sha}", "entry": "new",
    "arg_sizes": [4],
    "bindings": [{{"node": 0, "arg": 0, "mystery": 1}}],
    "grid": [1, 1, 1], "block": [1, 1, 1], "shared_bytes": 0
  }}]
}}"#
        );
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("unknown binding");
        assert!(
            format!("{error:#}").contains("did not match any variant")
                || format!("{error:#}").contains("unknown field"),
            "{error:#}"
        );
    }

    #[test]
    fn a_one_source_edit_cannot_carry_a_producer_contract() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [{{
    "rank": 0, "graph": "decode1",
    "sources": [{{"node": 0, "entry": "old", "node_sha256": "{BASE}", "outputs": []}}],
    "module": "new.cubin", "module_sha256": "{sha}", "entry": "new",
    "arg_sizes": [8], "bindings": "inherit"
  }}]
}}"#
        );
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("one-source outputs");
        assert!(
            format!("{error:#}").contains("multi-source fusion"),
            "{error:#}"
        );
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = manifest_json(SCHEMA, &sha, "new.cubin", ",\n    \"mystery\": 1");
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("unknown field");
        assert!(format!("{error:#}").contains("unknown field"), "{error:#}");
    }

    #[test]
    fn a_wrong_schema_is_refused() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = manifest_json("ember.kernel-overlay.v2", &sha, "new.cubin", "");
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("schema");
        assert!(format!("{error:#}").contains("schema"), "{error:#}");
    }

    #[test]
    fn a_module_digest_mismatch_is_refused_before_use() {
        let cubin = cubin();
        let manifest = manifest_json(SCHEMA, OTHER_SHA, "new.cubin", "");
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("digest");
        assert!(format!("{error:#}").contains("bytes hash to"), "{error:#}");
    }

    #[test]
    fn a_missing_module_is_refused() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = manifest_json(SCHEMA, &sha, "new.cubin", "");
        let dir = TempDir::new();
        dir.write("overlay.json", manifest.as_bytes());
        let error = Overlay::load(dir.path()).expect_err("missing module");
        assert!(format!("{error:#}").contains("overlay module"), "{error:#}");
    }

    #[test]
    fn an_absolute_or_nested_module_filename_is_refused_at_load() {
        let cubin = cubin();
        let sha = digest(&cubin);
        for module in ["../new.cubin", "/tmp/new.cubin", "sub/new.cubin", "."] {
            let manifest = manifest_json(SCHEMA, &sha, module, "");
            let dir = TempDir::new();
            dir.write("overlay.json", manifest.as_bytes());
            let error = Overlay::load(dir.path()).expect_err(module);
            let text = format!("{error:#}");
            assert!(
                text.contains("flat filename")
                    || text.contains("contains a path separator")
                    || text.contains("control character")
                    || text.contains("normal filename"),
                "{module:?}: {text}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_module_is_refused() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = manifest_json(SCHEMA, &sha, "new.cubin", "");
        let dir = TempDir::new();
        dir.write("overlay.json", manifest.as_bytes());
        let outside = dir.path().join("outside.cubin");
        std::fs::write(&outside, &cubin).expect("outside");
        std::os::unix::fs::symlink(&outside, dir.path().join("new.cubin")).expect("symlink");
        let error = Overlay::load(dir.path()).expect_err("symlink");
        assert!(format!("{error:#}").contains("symlink"), "{error:#}");
    }

    #[test]
    fn a_non_elf_module_is_refused() {
        let bytes = b"not a cubin";
        let sha = digest(bytes);
        let manifest = manifest_json(SCHEMA, &sha, "new.cubin", "");
        let error = load_fixture(&manifest, "new.cubin", bytes).expect_err("non-ELF");
        assert!(format!("{error:#}").contains("not an ELF"), "{error:#}");
    }

    #[test]
    fn an_initialized_global_module_is_refused() {
        let cubin = cubin_with_initialized_global();
        let sha = digest(&cubin);
        let manifest = manifest_json(SCHEMA, &sha, "new.cubin", "");
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("init global");
        assert!(
            format!("{error:#}").contains("initialized global data"),
            "{error:#}"
        );
    }

    #[test]
    fn duplicate_targets_are_refused_and_disjoint_ones_are_allowed() {
        let cubin = cubin();
        let sha = digest(&cubin);
        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 0, "entry": "old", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{sha}", "entry": "new", "arg_sizes": [8], "bindings": "inherit"}},
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 1, "entry": "old", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{sha}", "entry": "new2", "arg_sizes": [8], "bindings": "inherit"}}
  ]
}}"#
        );
        let overlay = load_fixture(&manifest, "new.cubin", &cubin).expect("disjoint edits");
        assert_eq!(
            overlay.graphs(0).collect::<Vec<_>>(),
            vec!["decode1"],
            "the graph name is listed once"
        );

        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 0, "entry": "old", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{sha}", "entry": "new", "arg_sizes": [8], "bindings": "inherit"}},
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 0, "entry": "old", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{sha}", "entry": "new2", "arg_sizes": [8], "bindings": "inherit"}}
  ]
}}"#
        );
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("duplicate source");
        assert!(format!("{error:#}").contains("more than once"), "{error:#}");

        let manifest = format!(
            r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 0, "entry": "old", "node_sha256": "{BASE}"}}, {{"node": 0, "entry": "old", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{sha}", "entry": "new", "arg_sizes": [8], "bindings": [{{"node": 0, "arg": 0}}], "grid": [1,1,1], "block": [1,1,1], "shared_bytes": 0}}
  ]
}}"#
        );
        let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("duplicate source");
        assert!(
            format!("{error:#}").contains("not strictly ascending")
                || format!("{error:#}").contains("duplicate source"),
            "{error:#}"
        );
    }

    #[test]
    fn thirty_six_disjoint_swaps_share_one_rank_and_graph() {
        let records: Vec<Record> = (0..36)
            .map(|index| {
                node(
                    index as u64,
                    vec![vec![index as u8; 8]],
                    [1, 1, 1],
                    [1, 1, 1],
                )
            })
            .collect();
        let g = graph(records);
        let mut catalog: Vec<CatalogRow> = (0..36)
            .map(|index| catalog_row("pkg", &format!("old{index}"), &[8], &[]))
            .collect();
        let edits: Vec<Edit> = (0..36)
            .map(|index| {
                // All 36 sites share one replacement module/entry, so the
                // installer must return one row, not 36 duplicate indices.
                swap_edit(index, &format!("old{index}"), &[8], &g)
            })
            .collect();
        let overlay = overlay(edits);
        let installed = overlay.install_catalog(0, &mut catalog).expect("install");
        assert_eq!(installed, vec![36]);
        assert_eq!(catalog.len(), 37);
        let blob = g.encode();
        let planned = overlay
            .plan_graph(0, "decode1", &blob, &g, &catalog)
            .expect("36 swaps")
            .expect("edits");
        assert_eq!(planned.receipts.len(), 36);
        for (index, receipt) in planned.receipts.iter().enumerate() {
            assert_eq!(receipt.replacement_node, index);
        }
        for index in 0..36 {
            let Record::Node(node) = &planned.graph.records[index] else {
                panic!("slot {index}");
            };
            assert_eq!(node.catalog, 36);
        }
    }

    #[test]
    fn a_fusion_without_explicit_geometry_is_refused() {
        let cubin = cubin();
        let sha = digest(&cubin);
        for missing in [
            "\"block\": [1,1,1], \"shared_bytes\": 0",
            "\"grid\": [1,1,1], \"shared_bytes\": 0",
        ] {
            let manifest = format!(
                r#"{{
  "schema": "{SCHEMA}", "base_primary_sha256": "{BASE}", "deployment": "dep-0",
  "edits": [{{"rank": 0, "graph": "decode1",
    "sources": [{{"node": 0, "entry": "old0", "node_sha256": "{BASE}"}}, {{"node": 1, "entry": "old1", "node_sha256": "{BASE}"}}],
    "module": "new.cubin", "module_sha256": "{sha}", "entry": "new", "arg_sizes": [8],
    "bindings": [{{"node": 0, "arg": 0}}], {missing}}}]
}}"#
            );
            let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err(missing);
            assert!(
                format!("{error:#}").contains("must state"),
                "{missing}: {error:#}"
            );
        }
    }

#[test]
fn load_cached_module_still_refuses_later_edit_sha_mismatch() {
    let cubin = cubin();
    let sha = digest(&cubin);
    let manifest = format!(
        r#"{{
  "schema": "{SCHEMA}",
  "base_primary_sha256": "{BASE}",
  "deployment": "dep-0",
  "edits": [
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 0, "entry": "old0", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{sha}", "entry": "new0", "arg_sizes": [8], "bindings": "inherit"}},
    {{"rank": 0, "graph": "decode1", "sources": [{{"node": 1, "entry": "old1", "node_sha256": "{BASE}"}}], "module": "new.cubin", "module_sha256": "{OTHER_SHA}", "entry": "new1", "arg_sizes": [8], "bindings": "inherit"}}
  ]
}}"#
    );
    let err = load_fixture(&manifest, "new.cubin", &cubin)
        .expect_err("cached module must still refuse a mismatched sha on a later edit");
    let text = format!("{err:#}");
    assert!(text.contains(OTHER_SHA), "{text}");
}

#[test]
fn multi_dead_output_scan_detects_unaligned_pointer_in_wide_arg() {
    let dead0 = 0x1011_1213_1415_1617u64.to_le_bytes();
    let dead1 = 0x2021_2223_2425_2627u64.to_le_bytes();
    let live0 = 0x3031_3233_3435_3637u64.to_le_bytes();
    let live1 = 0x4041_4243_4445_4647u64.to_le_bytes();
    let mut wide_arg = vec![0u8; 16];
    wide_arg[3..11].copy_from_slice(&dead1);
    let g = graph(vec![
        node(0, vec![dead0.to_vec()], [1, 1, 1], [1, 1, 1]),
        node(1, vec![live0.to_vec()], [1, 1, 1], [1, 1, 1]),
        node(2, vec![dead1.to_vec()], [1, 1, 1], [1, 1, 1]),
        node(3, vec![live1.to_vec()], [1, 1, 1], [1, 1, 1]),
        node(4, vec![wide_arg], [1, 1, 1], [1, 1, 1]),
        edge(0, 1, 0),
        edge(2, 3, 0),
    ]);
    let mut catalog = vec![
        catalog_row("pkg", "a0", &[8], &[]),
        catalog_row("pkg", "b0", &[8], &[]),
        catalog_row("pkg", "a1", &[8], &[]),
        catalog_row("pkg", "b1", &[8], &[]),
        catalog_row("pkg", "surv", &[16], &[]),
    ];
    let mk_fuse = |s0: usize, e0: &str, s1: usize, e1: &str, entry: &str| Edit {
        rank: 0,
        graph: "decode1".to_owned(),
        sources: vec![
            written_source_at(&g, s0, e0, 0, 0, true),
            written_source(&g, s1, e1, 0),
        ],
        module: format!("{MODULE_PREFIX}new.cubin"),
        filename: "new.cubin".to_owned(),
        module_sha256: MODULE_SHA.to_owned(),
        entry: entry.to_owned(),
        arg_sizes: vec![8],
        bindings: Bindings::Explicit(vec![Binding::Copy { node: 1, arg: 0 }]),
        grid: Some([1, 1, 1]),
        block: Some([1, 1, 1]),
        shared_bytes: Some(0),
    };
    let ov = overlay(vec![
        mk_fuse(0, "a0", 1, "b0", "fused0"),
        mk_fuse(2, "a1", 3, "b1", "fused1"),
    ]);
    ov.install_catalog(0, &mut catalog).expect("install");
    let blob = g.encode();
    let err = ov
        .plan_graph(0, "decode1", &blob, &g, &catalog)
        .expect_err("unaligned dead pointer in surviving node must refuse");
    let text = format!("{err:#}");
    assert!(
        text.contains("surviving node 4") && text.contains("offset 3"),
        "{text}"
    );
}

    #[test]
    fn invalid_geometry_is_refused() {
        let cubin = cubin();
        let sha = digest(&cubin);
        for (grid, block, shared) in [
            ("[0,1,1]", "[1,1,1]", "0"),
            ("[1,1,1]", "[2048,1,1]", "0"),
            ("[1,1,1]", "[32,64,1]", "0"),
            ("[1,1,1]", "[1,1,1]", "999999"),
        ] {
            let manifest = manifest_json(
                SCHEMA,
                &sha,
                "new.cubin",
                &format!(",\n    \"grid\": {grid}, \"block\": {block}, \"shared_bytes\": {shared}"),
            );
            let error = load_fixture(&manifest, "new.cubin", &cubin).expect_err("geometry");
            let text = format!("{error:#}");
            assert!(
                text.contains("grid axis") || text.contains("block") || text.contains("shared"),
                "{grid} {block} {shared}: {text}"
            );
        }
    }
