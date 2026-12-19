//! The `kindle` tests, moved out of `kindle.rs` unchanged.
    use super::*;
    use ember_core::graph::Node;
    use ember_core::pb::{put_bytes, put_msg, put_str, put_u64};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn catalog() -> Vec<CatalogRow> {
        vec![
            CatalogRow {
                module: "package".into(),
                function: GATHER.into(),
                kinds: GATHER_WIDTHS.to_vec(),
                attrs: vec![],
            },
            CatalogRow {
                module: "package".into(),
                function: GEMV.into(),
                kinds: GEMV_WIDTHS[..GEMV_ARGS].to_vec(),
                attrs: vec![],
            },
            CatalogRow {
                module: "kindle".into(),
                function: BATCHED.into(),
                kinds: BATCHED_WIDTHS.to_vec(),
                attrs: vec![],
            },
            CatalogRow {
                module: "kindle".into(),
                function: FUSED.into(),
                kinds: FUSED_WIDTHS.to_vec(),
                attrs: vec![],
            },
        ]
    }

    fn overlay(rules: Vec<Rule>) -> Loaded {
        let mut functions = Vec::new();
        if rules.iter().any(|r| matches!(r, Rule::Fused(_))) {
            functions.push(Function {
                symbol: FUSED.into(),
                parameter_sizes: FUSED_WIDTHS.to_vec(),
            });
        }
        if rules.iter().any(|r| matches!(r, Rule::Batched(_))) {
            functions.push(Function {
                symbol: BATCHED.into(),
                parameter_sizes: BATCHED_WIDTHS.to_vec(),
            });
        }
        Loaded {
            overlay: Overlay {
                schema: SCHEMA.into(),
                asset: KERNEL_ASSET.into(),
                asset_sha256: "0".repeat(64),
                arch: "sm_120".into(),
                functions,
                rules,
            },
            targets: BTreeMap::from([(BATCHED.to_string(), 2), (FUSED.to_string(), 3)]),
            cubin: Vec::new(),
            scratch: None,
        }
    }

    fn node(catalog: u64, args: Vec<Vec<u8>>, grid: [u64; 3]) -> Record {
        Record::Node(Node {
            catalog,
            grid,
            block: [128, 1, 1],
            shared: 0,
            args,
            slots: Vec::new(),
        })
    }

    fn pointer(value: u64) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    fn scalar(value: u32) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    fn gemv_args(a: u64, a_s: u64, out: u64, rows: u32, n: u32, k: u32) -> Vec<Vec<u8>> {
        vec![
            pointer(a),
            pointer(a_s),
            pointer(0x1000),
            pointer(0x2000),
            pointer(out),
            scalar(rows),
            scalar(n),
            scalar(k),
        ]
    }

    fn gather_args(
        table: u64,
        table_s: u64,
        ids: u64,
        a: u64,
        a_s: u64,
        rows: u32,
        k: u32,
    ) -> Vec<Vec<u8>> {
        let ids_per_row = 24;
        let blocks_per_id = k / (ids_per_row * 32);
        assert_eq!(k, ids_per_row * blocks_per_id * 32);
        vec![
            pointer(table),
            pointer(table_s),
            pointer(ids),
            pointer(a),
            pointer(a_s),
            scalar(rows),
            scalar(k),
            scalar(ids_per_row),
            scalar(blocks_per_id),
        ]
    }

    /// A disposable directory for a signed-package fixture.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-kindle-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn digest(bytes: &[u8]) -> [u8; 32] {
        sha2::Sha256::digest(bytes).into()
    }

    /// One `Info.assets` record: name, span and signed digest.
    fn asset_record(name: &str, offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut span = Vec::new();
        put_u64(&mut span, 1, offset);
        put_u64(&mut span, 2, size);
        let mut record = Vec::new();
        put_str(&mut record, 1, name);
        put_msg(&mut record, 2, &span);
        put_str(&mut record, 3, &hex::encode(sha));
        record
    }

    /// One section-2 catalog row covering an asset span.
    fn section_row(offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, size);
        put_u64(&mut row, 3, size);
        put_bytes(&mut row, 4, sha);
        row
    }

    /// A version-4 manifest: section 1 joins the info assets, section 2 carries
    /// the catalog rows.
    fn v4_manifest(assets: &[Vec<u8>], rows: &[Vec<u8>]) -> Vec<u8> {
        let mut sec1 = Vec::new();
        let mut info = Vec::new();
        put_u64(&mut info, 1, 1);
        for record in assets {
            put_msg(&mut info, 5, record);
        }
        put_msg(&mut sec1, 1, &info);

        let mut sec2 = Vec::new();
        for record in rows {
            put_msg(&mut sec2, 1, record);
        }

        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (id, payload) in [(1u64, &sec1), (2, &sec2), (3, &vec![]), (4, &vec![])] {
            let mut rec = Vec::new();
            put_u64(&mut rec, 1, id);
            put_bytes(&mut rec, 2, payload);
            put_msg(&mut man, 4, &rec);
        }
        man
    }

    fn v4_container(payload: &[u8], manifest: &[u8]) -> Vec<u8> {
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
                "data_offsets": [payload.len(), payload.len() + manifest.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(payload);
        bytes.extend_from_slice(manifest);
        bytes
    }

    /// Write a v4 package whose payload concatenates `payload_assets`. The
    /// signed manifest records `signed_digests` by name; keeping the two lists
    /// separate lets a test sign one set of bytes and ship another.
    fn package_with(
        payload_assets: &[(&str, &[u8])],
        signed_digests: &[(&str, [u8; 32])],
    ) -> (TempDir, ember_core::Package) {
        let mut payload = Vec::new();
        let mut assets = Vec::new();
        let mut rows = Vec::new();
        for (name, bytes) in payload_assets {
            let offset = payload.len() as u64;
            let size = bytes.len() as u64;
            payload.extend_from_slice(bytes);
            let (_, sha) = signed_digests
                .iter()
                .find(|(signed, _)| signed == name)
                .unwrap_or_else(|| panic!("no signed digest for {name}"));
            assets.push(asset_record(name, offset, size, sha));
            rows.push(section_row(offset, size, sha));
        }
        let manifest = v4_manifest(&assets, &rows);
        let dir = TempDir::new();
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, v4_container(&payload, &manifest)).unwrap();
        let package = ember_core::Package::open(&path).unwrap();
        (dir, package)
    }

    /// The smallest overlay this build accepts: one batched function and one
    /// batched rule over every graph.
    fn batched_overlay(asset_sha256: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "schema": SCHEMA,
            "asset": KERNEL_ASSET,
            "asset_sha256": asset_sha256,
            "arch": "sm_120",
            "functions": [{"symbol": BATCHED, "parameter_sizes": BATCHED_WIDTHS}],
            "rules": [{
                "id": "b",
                "kind": "batched_gemv",
                "source": GEMV,
                "target": BATCHED,
                "graphs": ["*"],
            }],
        }))
        .unwrap()
    }

    #[test]
    fn batched_rule_rewrites_the_eight_argument_gemv() {
        let graph = Graph {
            records: vec![node(
                1,
                gemv_args(0xa, 0xb, 0xc, 8, 1280, 6144),
                [320, 8, 1],
            )],
        };
        let loaded = overlay(vec![Rule::Batched(BatchedGemv {
            id: "b".into(),
            kind: "batched_gemv".into(),
            source: GEMV.into(),
            target: BATCHED.into(),
            graphs: vec!["prefill*".into()],
            match_mode: "auto".into(),
        })]);
        let plan = plan_graph(&loaded, "prefill64", &graph, &catalog())
            .expect("plan")
            .expect("batched");
        assert_eq!(plan.stats.batched_nodes, 1);
        assert_eq!(plan.stats.removed_nodes, 0);
        let Record::Node(patched) = &plan.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(patched.catalog, 2);
        assert_eq!(patched.args.len(), BATCHED_ARGS);
        assert_eq!(patched.args[8], scalar(8));
        assert_eq!(patched.grid, [320, 1, 1]);
    }

    #[test]
    fn fused_rule_collapses_the_pair_and_rewires_the_chain() {
        let a = 0x100;
        let a_s = 0x200;
        let graph = Graph {
            records: vec![
                node(0, gather_args(0x10, 0x20, 0x30, a, a_s, 8, 6144), [1, 8, 1]),
                node(1, gemv_args(a, a_s, 0x300, 8, 1280, 6144), [320, 8, 1]),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 0,
                    tag: [0; 8],
                }),
            ],
        };
        let loaded = overlay(vec![Rule::Fused(EngramFused {
            id: "f".into(),
            kind: "engram_fused".into(),
            gather: GATHER.into(),
            gemv: GEMV.into(),
            target: FUSED.into(),
            graphs: vec!["*".into()],
            match_mode: "auto".into(),
        })]);
        let plan = plan_graph(&loaded, "decode1", &graph, &catalog())
            .expect("plan")
            .expect("fused");
        assert_eq!(plan.stats.fused_pairs, 1);
        assert_eq!(plan.stats.removed_nodes, 1);
        let nodes: Vec<&Node> = plan
            .graph
            .records
            .iter()
            .filter_map(|record| match record {
                Record::Node(node) => Some(node),
                _ => None,
            })
            .collect();
        assert_eq!(nodes.len(), 1, "the gather node is gone");
        assert_eq!(nodes[0].catalog, 3);
        assert_eq!(nodes[0].args.len(), FUSED_ARGS);
        assert_eq!(nodes[0].args[0], pointer(0x10));
        assert_eq!(nodes[0].args[3], pointer(0x1000));
        assert_eq!(nodes[0].args[5], pointer(0x300));
        assert_eq!(nodes[0].args[7], scalar(1280));
        assert_eq!(nodes[0].args[9], scalar(8));
        assert_eq!(nodes[0].args[10], scalar(24));
        assert_eq!(nodes[0].args[11], scalar(3));
        assert_eq!(nodes[0].args[12], scalar(7));
        assert_eq!(nodes[0].grid, [320, 1, 1]);
    }

    #[test]
    fn a_second_reader_of_the_gather_activation_refuses_the_whole_graph() {
        let a = 0x100;
        let a_s = 0x200;
        let graph = Graph {
            records: vec![
                node(0, gather_args(0x10, 0x20, 0x30, a, a_s, 8, 6144), [1, 8, 1]),
                node(1, gemv_args(a, a_s, 0x300, 8, 1280, 6144), [320, 8, 1]),
                // A second consumer of the gather's materialized activation.
                // Its row count differs, so it is not an ambiguous pair; it is
                // a second reader of the activation pointer.
                node(1, gemv_args(a, a_s, 0x400, 4, 1280, 6144), [320, 4, 1]),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
            ],
        };
        let before = graph.records.clone();
        let loaded = overlay(vec![Rule::Fused(EngramFused {
            id: "f".into(),
            kind: "engram_fused".into(),
            gather: GATHER.into(),
            gemv: GEMV.into(),
            target: FUSED.into(),
            graphs: vec!["*".into()],
            match_mode: "auto".into(),
        })]);
        let error = plan_graph(&loaded, "decode1", &graph, &catalog())
            .expect_err("a second activation reader must refuse the graph");
        assert!(
            format!("{error:#}").contains("activation reader"),
            "{error:#}"
        );
        assert_eq!(
            graph.records, before,
            "the refusal must leave the caller's graph untouched"
        );
    }

    #[test]
    fn a_valid_overlay_installs_both_target_rows() {
        let bytes = format!(
            r#"{{"schema":"{SCHEMA}","asset":"kindle.kernels","asset_sha256":"{}","arch":"sm_120","functions":[{{"symbol":"{BATCHED}","parameter_sizes":{:?}}},{{"symbol":"{FUSED}","parameter_sizes":{:?}}}],"rules":[{{"id":"f","kind":"engram_fused","gather":"{GATHER}","gemv":"{GEMV}","target":"{FUSED}","graphs":["*"]}},{{"id":"b","kind":"batched_gemv","source":"{GEMV}","target":"{BATCHED}","graphs":["prefill*"]}}]}}"#,
            "0".repeat(64),
            BATCHED_WIDTHS,
            FUSED_WIDTHS
        );
        let mut loaded = Loaded {
            overlay: Overlay::from_bytes(bytes.as_bytes()).expect("valid overlay"),
            targets: BTreeMap::new(),
            cubin: Vec::new(),
            scratch: None,
        };
        let mut catalog = catalog()[..2].to_vec();
        let targets = loaded.install_catalog(&mut catalog);
        assert_eq!(catalog.len(), 4);
        assert_eq!(targets[BATCHED], 2);
        assert_eq!(targets[FUSED], 3);
        assert_eq!(catalog[2].module, MODULE);
        assert_eq!(catalog[3].function, FUSED);
    }

    #[test]
    fn auto_match_falls_back_to_the_abi_when_symbols_are_stripped() {
        // The publisher strips catalog symbols to `_fN`; the widths are the
        // surviving identity. The same graph with semantic names must keep
        // using the names, not the ABI.
        let mut stripped = catalog()[..2].to_vec();
        stripped[0].function = "_f1".into();
        stripped[1].function = "_f2".into();
        let a = 0x100;
        let a_s = 0x200;
        let graph = Graph {
            records: vec![
                node(0, gather_args(0x10, 0x20, 0x30, a, a_s, 8, 6144), [1, 8, 1]),
                node(1, gemv_args(a, a_s, 0x300, 8, 1280, 6144), [320, 8, 1]),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
            ],
        };
        let loaded = overlay(vec![
            Rule::Fused(EngramFused {
                id: "f".into(),
                kind: "engram_fused".into(),
                gather: GATHER.into(),
                gemv: GEMV.into(),
                target: FUSED.into(),
                graphs: vec!["*".into()],
                match_mode: "auto".into(),
            }),
            Rule::Batched(BatchedGemv {
                id: "b".into(),
                kind: "batched_gemv".into(),
                source: GEMV.into(),
                target: BATCHED.into(),
                graphs: vec!["prefill*".into()],
                match_mode: "auto".into(),
            }),
        ]);
        let plan = plan_graph(&loaded, "prefill64", &graph, &stripped)
            .expect("plan")
            .expect("abi fallback");
        assert_eq!(plan.stats.fused_pairs, 1);
        let nodes: Vec<&Node> = plan
            .graph
            .records
            .iter()
            .filter_map(|record| match record {
                Record::Node(node) => Some(node),
                _ => None,
            })
            .collect();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].catalog, 3, "the fused target row");

        // A graph with only the stripped GEMV node takes the batched rule.
        let only_gemv = Graph {
            records: vec![node(
                1,
                gemv_args(a, a_s, 0x300, 8, 1280, 6144),
                [320, 8, 1],
            )],
        };
        let plan = plan_graph(&loaded, "prefill64", &only_gemv, &stripped)
            .expect("plan")
            .expect("batched abi fallback");
        assert_eq!(plan.stats.batched_nodes, 1);

        // `function` mode is strict: the stripped GEMV is not the named
        // source, so it must not take the batched rule.
        let strict = overlay(vec![Rule::Batched(BatchedGemv {
            id: "b".into(),
            kind: "batched_gemv".into(),
            source: GEMV.into(),
            target: BATCHED.into(),
            graphs: vec!["prefill*".into()],
            match_mode: "function".into(),
        })]);
        assert!(plan_graph(&strict, "prefill64", &only_gemv, &stripped)
            .expect("plan")
            .is_none());
    }

    #[test]
    fn a_dangling_edge_is_skipped_not_remapped_to_the_first_record() {
        let a = 0x100;
        let a_s = 0x200;
        let graph = Graph {
            records: vec![
                node(0, gather_args(0x10, 0x20, 0x30, a, a_s, 8, 6144), [1, 8, 1]),
                node(1, gemv_args(a, a_s, 0x300, 8, 1280, 6144), [320, 8, 1]),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 99,
                    tag: [0; 8],
                }),
            ],
        };
        let loaded = overlay(vec![Rule::Fused(EngramFused {
            id: "f".into(),
            kind: "engram_fused".into(),
            gather: GATHER.into(),
            gemv: GEMV.into(),
            target: FUSED.into(),
            graphs: vec!["*".into()],
            match_mode: "auto".into(),
        })]);
        let plan = plan_graph(&loaded, "decode1", &graph, &catalog())
            .expect("plan")
            .expect("fused");
        let edges: Vec<&Edge> = plan
            .graph
            .records
            .iter()
            .filter_map(|record| match record {
                Record::Edge(edge) => Some(edge),
                _ => None,
            })
            .collect();
        assert!(
            !edges.iter().any(|edge| edge.from == 0 || edge.to == 0),
            "the dangling endpoint must not be remapped to record 0: {edges:?}"
        );
    }

    #[test]
    fn a_malformed_batched_node_refuses_the_whole_graph() {
        let graph = Graph {
            records: vec![node(
                1,
                gemv_args(0xa, 0xb, 0xc, 0, 1280, 6144),
                [320, 1, 1],
            )],
        };
        let before = graph.records.clone();
        let loaded = overlay(vec![Rule::Batched(BatchedGemv {
            id: "b".into(),
            kind: "batched_gemv".into(),
            source: GEMV.into(),
            target: BATCHED.into(),
            graphs: vec!["prefill*".into()],
            match_mode: "auto".into(),
        })]);
        let error = plan_graph(&loaded, "prefill64", &graph, &catalog())
            .expect_err("rows=0 must refuse the whole graph");
        assert!(
            format!("{error:#}").contains("does not carry the frozen"),
            "{error:#}"
        );
        assert_eq!(
            graph.records, before,
            "the refusal must leave the caller's graph untouched"
        );
    }

    #[test]
    fn a_later_rule_failure_discards_an_earlier_rule_patch() {
        let a = 0x100;
        let a_s = 0x200;
        let graph = Graph {
            records: vec![
                node(0, gather_args(0x10, 0x20, 0x30, a, a_s, 8, 6144), [1, 8, 1]),
                node(1, gemv_args(a, a_s, 0x300, 8, 1280, 6144), [320, 8, 1]),
                // A GEMV that is not part of the pair (different pointers) and
                // carries rows=0, so the batched rule refuses it.
                node(
                    1,
                    gemv_args(0x500, 0x600, 0x700, 0, 1280, 6144),
                    [320, 1, 1],
                ),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
            ],
        };
        let before = graph.records.clone();
        let fused = Rule::Fused(EngramFused {
            id: "f".into(),
            kind: "engram_fused".into(),
            gather: GATHER.into(),
            gemv: GEMV.into(),
            target: FUSED.into(),
            graphs: vec!["*".into()],
            match_mode: "auto".into(),
        });
        let batched = Rule::Batched(BatchedGemv {
            id: "b".into(),
            kind: "batched_gemv".into(),
            source: GEMV.into(),
            target: BATCHED.into(),
            graphs: vec!["*".into()],
            match_mode: "auto".into(),
        });

        // The fused rule by itself rewrites the pair: the mid-apply state the
        // cross-rule regression needs is real.
        let fused_only = overlay(vec![fused.clone()]);
        let plan = plan_graph(&fused_only, "decode1", &graph, &catalog())
            .expect("fused plan")
            .expect("the fused pair must rewrite");
        assert_eq!(plan.stats.fused_pairs, 1);
        assert_eq!(plan.stats.removed_nodes, 1);

        // With the batched rule behind it, the refusal drops the fused patch.
        let both = overlay(vec![fused, batched]);
        let error = plan_graph(&both, "decode1", &graph, &catalog())
            .expect_err("the batched rule must refuse the whole graph");
        let chain = format!("{error:#}");
        assert!(chain.contains("\"b\""), "{chain}");
        assert!(chain.contains("does not carry the frozen"), "{chain}");
        assert_eq!(
            graph.records, before,
            "the earlier fused patch must be discarded"
        );
    }

    #[test]
    fn overlay_digest_mismatch_is_a_typed_refusal_before_module_load() {
        let cubin = b"sm_120 cubin bytes";
        let wrong = "0".repeat(64);
        let json = batched_overlay(&wrong);
        // The manifest signs both assets' real bytes, so the package itself is
        // valid; only the overlay's declared cubin digest is wrong.
        let signed = [
            (OVERLAY_ASSET, digest(&json)),
            (KERNEL_ASSET, digest(cubin)),
        ];
        let (_dir, mut package) = package_with(
            &[
                (OVERLAY_ASSET, json.as_slice()),
                (KERNEL_ASSET, cubin.as_slice()),
            ],
            &signed,
        );
        // `load` is the seam: it authenticates bytes but never calls
        // cuModuleLoadData, so the refusal lands before any module load.
        let error = load(&mut package).expect_err("the overlay digest must be refused");
        match error.downcast_ref::<Error>() {
            Some(Error::KernelDigestMismatch { expected, actual }) => {
                assert_eq!(expected, &wrong);
                assert_eq!(actual, &hex::encode(digest(cubin)));
            }
            other => panic!("expected a typed KernelDigestMismatch, got {other:?}: {error:#}"),
        }

        // Positive control: the same fixture with the real digest loads.
        let json = batched_overlay(&hex::encode(digest(cubin)));
        let signed = [
            (OVERLAY_ASSET, digest(&json)),
            (KERNEL_ASSET, digest(cubin)),
        ];
        let (_dir, mut package) = package_with(
            &[
                (OVERLAY_ASSET, json.as_slice()),
                (KERNEL_ASSET, cubin.as_slice()),
            ],
            &signed,
        );
        assert!(
            load(&mut package).unwrap().is_some(),
            "the fixture must be otherwise valid"
        );
    }

    #[test]
    fn signed_asset_digest_mismatch_is_refused_before_module_load() {
        let signed_cubin = b"signed sm_120 cubin bytes";
        let tampered = b"tampered sm_120 cubin bytes";
        let json = batched_overlay(&hex::encode(digest(signed_cubin)));
        let signed = [
            (OVERLAY_ASSET, digest(&json)),
            (KERNEL_ASSET, digest(signed_cubin)),
        ];
        // The payload ships different cubin bytes than the manifest signs, so
        // the authenticated read must refuse before `load` ever sees a cubin.
        let (_dir, mut package) = package_with(
            &[
                (OVERLAY_ASSET, json.as_slice()),
                (KERNEL_ASSET, tampered.as_slice()),
            ],
            &signed,
        );
        let error = load(&mut package).expect_err("a tampered cubin must be refused");
        let chain = format!("{error:#}");
        assert!(chain.contains(KERNEL_ASSET), "{chain}");
        assert!(chain.contains("sha256 mismatch"), "{chain}");

        // Positive control: payload bytes matching the signed digest load.
        let (_dir, mut package) = package_with(
            &[
                (OVERLAY_ASSET, json.as_slice()),
                (KERNEL_ASSET, signed_cubin.as_slice()),
            ],
            &signed,
        );
        assert!(
            load(&mut package).unwrap().is_some(),
            "the fixture must be otherwise valid"
        );
    }

    #[test]
    fn overlay_parser_rejects_an_unknown_field_and_rule_order() {
        let bytes = br#"{"schema":"flare.kindle-nodes.v1","asset":"x","asset_sha256":"0000000000000000000000000000000000000000000000000000000000000000","arch":"sm_120","functions":[],"rules":[],"extra":1}"#;
        assert!(Overlay::from_bytes(bytes).is_err());
        let bad = br#"{"schema":"flare.kindle-nodes.v1","asset":"kindle.kernels","asset_sha256":"0000000000000000000000000000000000000000000000000000000000000000","arch":"sm_120","functions":[{"symbol":"dsv41_fp8_gemv_batched_kernel","parameter_sizes":[8,8,8,8,8,4,4,4,4]},{"symbol":"dsv41_fp8_gemv_engram_fused_kernel","parameter_sizes":[8,8,8,8,8,8,4,4,4,4,4,4,4]}],"rules":[{"id":"b","kind":"batched_gemv","source":"dsv41_fp8_gemv_kernel","target":"dsv41_fp8_gemv_batched_kernel","graphs":["*"]},{"id":"f","kind":"engram_fused","gather":"dsv41_engram_gather_kernel","gemv":"dsv41_fp8_gemv_kernel","target":"dsv41_fp8_gemv_engram_fused_kernel","graphs":["*"]}]}"#;
        assert!(Overlay::from_bytes(bad).is_err(), "batched before fused");
    }

    fn routed_overlay() -> Overlay {
        let functions: Vec<serde_json::Value> = [
            ("kindle_mini_route", crate::kindle_seq::ROUTE_WIDTHS),
            (
                "kindle_mini_gateup",
                crate::kindle_seq::ROUTED_GATEUP_WIDTHS,
            ),
            (
                "kindle_mini_phase2",
                crate::kindle_seq::ROUTED_PHASE2_WIDTHS,
            ),
        ]
        .iter()
        .map(|(symbol, widths)| serde_json::json!({"symbol": symbol, "parameter_sizes": widths}))
        .collect();
        let json = serde_json::json!({
            "schema": SCHEMA,
            "asset": KERNEL_ASSET,
            "asset_sha256": "0".repeat(64),
            "arch": "sm_120",
            "functions": functions,
            "rules": [{
                "id": "mini-routed",
                "kind": crate::kindle_seq::ROUTED_KIND,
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
        Overlay::from_bytes(json.to_string().as_bytes()).expect("the routed overlay must validate")
    }

    fn scratch_directory(
        devices: Vec<ember_core::manifest::Device>,
    ) -> ember_core::manifest::Directory {
        use ember_core::manifest::{
            CudaContext, Directory, FileRow, Footer, ModuleResource, Reservation, SchedulerLayout,
        };
        Directory {
            magic: Vec::new(),
            reservations: Vec::<Reservation>::new(),
            scheduler: None::<SchedulerLayout>,
            context: CudaContext::default(),
            devices,
            modules: Vec::<ModuleResource>::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files: Vec::<FileRow>::new(),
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

    fn scratch_device(name: &str, va: u64, size: u64, size2: u64) -> ember_core::manifest::Device {
        ember_core::manifest::Device {
            name: name.into(),
            size,
            size2,
            storage: String::new(),
            extents: Vec::new(),
            va,
            memory: ember_core::Memory::Device,
            relocations: 0,
        }
    }

    fn scheduler_with(
        buffer: ember_core::manifest::SchedulerBuffer,
    ) -> ember_core::manifest::SchedulerLayout {
        ember_core::manifest::SchedulerLayout {
            abi_version: 6,
            concurrency: 1,
            state_pool_bytes: 0,
            buffers: vec![buffer],
            graphs: Vec::new(),
            tuning_graphs: Vec::new(),
        }
    }

    fn routed_loaded() -> Loaded {
        Loaded {
            overlay: routed_overlay(),
            targets: BTreeMap::new(),
            cubin: Vec::new(),
            scratch: None,
        }
    }

    fn required_scratch(loaded: &Loaded) -> u64 {
        loaded
            .overlay
            .rules
            .iter()
            .filter_map(|rule| match rule {
                Rule::Routed(rule) => Some(rule.scratch_bytes()),
                _ => None,
            })
            .max()
            .expect("the overlay carries a routed rule")
    }

    #[test]
    fn configure_scratch_reserves_the_device_tail_and_fails_closed() {
        let mut loaded = routed_loaded();
        let required = required_scratch(&loaded);
        assert_eq!(required, 2_059_008);

        // A package without the named device refuses (the caller maps this to
        // a boot failure in `require` and a warn + no arena in `auto`).
        let dir = scratch_directory(vec![scratch_device(
            "weights",
            0x1000_0000,
            1 << 20,
            1 << 20,
        )]);
        let error = loaded.configure_scratch(&dir).expect_err("missing device");
        assert!(format!("{error:#}").contains("scratch"), "{error:#}");
        assert!(loaded.scratch.is_none());

        // A device shorter than the rule needs refuses: the mapped range is
        // what counts.
        let va = 0x2000_0000u64;
        let dir = scratch_directory(vec![scratch_device(
            "scratch",
            va,
            required - 1,
            required - 1,
        )]);
        assert!(loaded.configure_scratch(&dir).is_err());
        assert!(loaded.scratch.is_none());

        // A storage-backed device refuses: its payload may sit anywhere in the
        // mapped range, so the tail is not proven spare.
        let va = 0x2800_0000u64;
        let mut device = scratch_device("scratch", va, required, required);
        device.extents.push(ember_core::manifest::Extent {
            dst_offset: 0,
            length: 1 << 20,
        });
        let dir = scratch_directory(vec![device]);
        let error = loaded.configure_scratch(&dir).expect_err("payload device");
        let text = format!("{error:#}");
        assert!(text.contains("payload extent"), "{text}");
        assert!(loaded.scratch.is_none());

        // A storage-less allocation is the package's statement that the whole
        // range is spare: the arena is its tail.
        let va = 0x3000_0000u64;
        let dir = scratch_directory(vec![scratch_device("scratch", va, required, required)]);
        loaded.configure_scratch(&dir).expect("configure");
        let arena = loaded.scratch.as_ref().expect("arena");
        assert_eq!(arena.device, "scratch");
        assert_eq!(arena.bytes, required);
        assert_eq!(arena.base, va);

        // No routed rule: no arena, and no error.
        let mut plain = Loaded {
            overlay: Overlay::from_bytes(
                format!(
                    r#"{{"schema":"{SCHEMA}","asset":"kindle.kernels","asset_sha256":"{}","arch":"sm_120","functions":[{{"symbol":"{BATCHED}","parameter_sizes":{:?}}}],"rules":[{{"id":"b","kind":"batched_gemv","source":"{GEMV}","target":"{BATCHED}","graphs":["prefill*"]}}]}}"#,
                    "0".repeat(64),
                    BATCHED_WIDTHS
                )
                .as_bytes(),
            )
            .expect("valid batched overlay"),
            targets: BTreeMap::new(),
            cubin: Vec::new(),
            scratch: Some(crate::kindle_seq::ScratchArena {
                device: "scratch".into(),
                base: 0,
                bytes: 0,
            }),
        };
        plain
            .configure_scratch(&scratch_directory(Vec::new()))
            .expect("no routed rule");
        assert!(plain.scratch.is_none());
    }

    #[test]
    fn a_payload_extent_over_the_tail_is_refused() {
        let mut loaded = routed_loaded();
        let required = required_scratch(&loaded);
        let va = 0x4000_0000u64;
        let slack = 0x20_0000u64;
        let size = required + slack;
        // Another allocation's payload covers the arena's whole range.
        let mut weights = scratch_device("weights", va + size - required, required, required);
        weights.extents.push(ember_core::manifest::Extent {
            dst_offset: 0,
            length: required,
        });
        let dir = scratch_directory(vec![scratch_device("scratch", va, size, size), weights]);
        let error = loaded
            .configure_scratch(&dir)
            .expect_err("payload in the tail");
        let text = format!("{error:#}");
        assert!(text.contains("payload extent"), "{text}");
        assert!(loaded.scratch.is_none());
    }

    #[test]
    fn a_scheduler_buffer_in_the_tail_is_refused() {
        let mut loaded = routed_loaded();
        let required = required_scratch(&loaded);
        let va = 0x5000_0000u64;
        let slack = 0x20_0000u64;
        let size = required + slack;
        let mut dir = scratch_directory(vec![scratch_device("scratch", va, size, size)]);
        dir.scheduler = Some(scheduler_with(ember_core::manifest::SchedulerBuffer {
            name: "state_pool".into(),
            capacity: 4096,
            dtype: "uint8".into(),
            shape: vec![4096],
            layout: Vec::new(),
            backing: ember_core::Backing::Device {
                device: "scratch".into(),
                offset: size - required,
            },
        }));
        let error = loaded
            .configure_scratch(&dir)
            .expect_err("buffer in the tail");
        let text = format!("{error:#}");
        assert!(text.contains("scheduler buffer"), "{text}");
        assert!(loaded.scratch.is_none());
    }

    #[test]
    fn a_storage_less_spare_tail_is_configured() {
        let mut loaded = routed_loaded();
        let required = required_scratch(&loaded);
        let va = 0x6000_0000u64;
        let slack = 0x20_0000u64;
        let size = required + slack;
        // Shaped like the real package: the scratch allocation is storage-less
        // and declares no band; other allocations and scheduler buffers stay
        // outside its tail.
        let mut weights = scratch_device("weights", 0x5000_0000, 1 << 20, 1 << 20);
        weights.extents.push(ember_core::manifest::Extent {
            dst_offset: 0,
            length: 1 << 20,
        });
        let mut dir = scratch_directory(vec![scratch_device("scratch", va, size, size), weights]);
        dir.scheduler = Some(scheduler_with(ember_core::manifest::SchedulerBuffer {
            name: "state_pool".into(),
            capacity: 4096,
            dtype: "uint8".into(),
            shape: vec![4096],
            layout: Vec::new(),
            backing: ember_core::Backing::Device {
                device: "weights".into(),
                offset: 0,
            },
        }));
        loaded
            .configure_scratch(&dir)
            .expect("a storage-less spare tail");
        let arena = loaded.scratch.as_ref().expect("arena");
        assert_eq!(arena.device, "scratch");
        assert_eq!(arena.base, va + size - required);
        assert_eq!(arena.base + arena.bytes, va + size);
    }

    #[test]
    fn size2_does_not_extend_the_arena_past_the_mapped_range() {
        let mut loaded = routed_loaded();
        let required = required_scratch(&loaded);
        let va = 0x7000_0000u64;
        // The mapped `size` is exactly the arena; the declared `size2` is four
        // times larger and must not lengthen the tail.
        let dir = scratch_directory(vec![scratch_device("scratch", va, required, required * 4)]);
        loaded.configure_scratch(&dir).expect("mapped range");
        let arena = loaded.scratch.as_ref().expect("arena");
        assert_eq!(arena.base, va);
        assert_eq!(arena.base + arena.bytes, va + required);
        assert!(arena.base + arena.bytes <= va + required);

        // A short mapped range cannot borrow the declared extra bytes.
        let dir = scratch_directory(vec![scratch_device(
            "scratch",
            va,
            required - 1,
            required + 0x100000,
        )]);
        assert!(loaded.configure_scratch(&dir).is_err());
        assert!(loaded.scratch.is_none());
    }

#[test]
fn non_matching_graph_returns_none_without_rewriting() {
    let graph = Graph {
        records: vec![node(
            1,
            gemv_args(0xa, 0xb, 0xc, 8, 1280, 6144),
            [320, 8, 1],
        )],
    };
    let loaded = overlay(vec![Rule::Batched(BatchedGemv {
        id: "b".into(),
        kind: "batched_gemv".into(),
        source: GEMV.into(),
        target: BATCHED.into(),
        graphs: vec!["prefill*".into()],
        match_mode: "auto".into(),
    })]);
    assert!(
        plan_graph(&loaded, "decode1", &graph, &catalog())
            .expect("plan")
            .is_none(),
        "non-matching graph must return None"
    );
}

#[test]
fn fused_rule_counts_shared_data_and_scale_reader_once() {
    let a = 0x100u64;
    let a_s = 0x200u64;
    let graph = Graph {
        records: vec![
            node(0, gather_args(0x10, 0x20, 0x30, a, a_s, 8, 6144), [1, 8, 1]),
            node(1, gemv_args(a, a_s, 0x300, 8, 1280, 6144), [320, 8, 1]),
            // A second reader that references BOTH `a` and `a_s` must be
            // counted once so the error reports 2 readers, not 3.
            node(
                2,
                vec![a.to_le_bytes().to_vec(), a_s.to_le_bytes().to_vec()],
                [1, 1, 1],
            ),
            Record::Edge(Edge {
                from: 0,
                to: 1,
                tag: [0; 8],
            }),
        ],
    };
    let loaded = overlay(vec![Rule::Fused(EngramFused {
        id: "f".into(),
        kind: "engram_fused".into(),
        gather: GATHER.into(),
        gemv: GEMV.into(),
        target: FUSED.into(),
        graphs: vec!["*".into()],
        match_mode: "auto".into(),
    })]);
    let err = plan_graph(&loaded, "decode1", &graph, &catalog())
        .expect_err("extra reader of gather output must refuse");
    let text = format!("{err:#}");
    assert!(text.contains("2 activation reader(s)"), "{text}");
}
