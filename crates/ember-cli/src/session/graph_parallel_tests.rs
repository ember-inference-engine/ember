use super::*;
use ember_core::graph::{Bind, Edge, EventWait, Memset, Node, Slot};
use std::sync::atomic::AtomicU64;

#[derive(Debug, Clone, PartialEq, Eq)]
enum RecordedOp {
    Create(u64),
    Kernel {
        graph: u64,
        deps: Vec<u64>,
        func: u64,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        arg_bytes: Vec<Vec<u8>>,
        widths: Vec<usize>,
    },
    Attr {
        node: u64,
        id: u64,
        value: Vec<u8>,
    },
    Memcpy {
        graph: u64,
        dst: u64,
        src: u64,
        len: u64,
    },
    Memset {
        graph: u64,
        dst: u64,
        params: ember_cuda::MemsetParams,
    },
    Empty {
        graph: u64,
    },
    EventWait {
        graph: u64,
        event: u64,
    },
    Dep {
        graph: u64,
        from: u64,
        to: u64,
    },
    Deps {
        graph: u64,
        pairs: Vec<(u64, u64)>,
    },
    Instantiate {
        graph: u64,
        flags: u64,
        exec: u64,
    },
    Destroy(u64),
}

struct MockBackend {
    next_graph: AtomicU64,
    next_exec: AtomicU64,
    next_node: AtomicU64,
    funcs: HashMap<(u64, String), (u64, Vec<usize>)>,
    smem_calls: Mutex<Vec<(u64, u32)>>,
    ops: Mutex<Vec<RecordedOp>>,
    destroyed: Mutex<Vec<u64>>,
    fail_on_kernel_call: Option<usize>,
    fail_on_instantiate: bool,
    kernel_calls: AtomicU64,
}

impl MockBackend {
    fn new(funcs: HashMap<(u64, String), (u64, Vec<usize>)>) -> Self {
        Self {
            next_graph: AtomicU64::new(100),
            next_exec: AtomicU64::new(1000),
            next_node: AtomicU64::new(1),
            funcs,
            smem_calls: Mutex::new(Vec::new()),
            ops: Mutex::new(Vec::new()),
            destroyed: Mutex::new(Vec::new()),
            fail_on_kernel_call: None,
            fail_on_instantiate: false,
            kernel_calls: AtomicU64::new(0),
        }
    }
}

impl GraphBuildBackend for MockBackend {
    type Module = u64;
    type Function = u64;

    fn function(&self, module: &u64, name: &str) -> Result<u64> {
        self.funcs
            .get(&(*module, name.to_string()))
            .map(|(f, _)| *f)
            .ok_or_else(|| anyhow::anyhow!("missing function {name} in module {module}"))
    }

    fn func_param_info(&self, f: &u64, index: usize) -> Result<Option<(usize, usize)>> {
        let widths = self
            .funcs
            .values()
            .find(|(id, _)| id == f)
            .map(|(_, w)| w)
            .ok_or_else(|| anyhow::anyhow!("unknown func {f}"))?;
        Ok(widths.get(index).map(|&sz| (index * 8, sz)))
    }

    fn parameter_widths_uncached(&self, f: &u64) -> Result<Arc<[usize]>> {
        let widths = self
            .funcs
            .values()
            .find(|(id, _)| id == f)
            .map(|(_, w)| w.clone())
            .ok_or_else(|| anyhow::anyhow!("unknown func {f}"))?;
        Ok(widths.into())
    }

    fn set_max_dynamic_smem(&self, f: &u64, bytes: u32) -> Result<()> {
        self.smem_calls.lock().unwrap().push((*f, bytes));
        Ok(())
    }

    fn graph_create(&self) -> Result<u64> {
        let g = self.next_graph.fetch_add(1, Ordering::Relaxed);
        self.ops.lock().unwrap().push(RecordedOp::Create(g));
        Ok(g)
    }

    fn graph_add_kernel_ref(
        &self,
        graph: u64,
        deps: &[u64],
        func: &u64,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        args: ember_cuda::AlignedArgRef<'_>,
        widths: &[usize],
    ) -> Result<u64> {
        let call = self.kernel_calls.fetch_add(1, Ordering::Relaxed) as usize + 1;
        if self.fail_on_kernel_call == Some(call) {
            bail!("injected kernel add failure at call {call}");
        }
        let mut arg_bytes = Vec::with_capacity(args.lengths().len());
        args.with_pointers(|ptrs| {
            for (&ptr, len) in ptrs.iter().zip(args.lengths()) {
                // SAFETY: `AlignedArgRef::with_pointers` yields valid
                // pointers to `len` initialized bytes for this closure.
                let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
                arg_bytes.push(slice.to_vec());
            }
        });
        let node = self.next_node.fetch_add(1, Ordering::Relaxed);
        self.ops.lock().unwrap().push(RecordedOp::Kernel {
            graph,
            deps: deps.to_vec(),
            func: *func,
            grid,
            block,
            smem,
            arg_bytes,
            widths: widths.to_vec(),
        });
        Ok(node)
    }

    fn graph_set_kernel_attribute(&self, node: u64, id: u64, value: &[u8]) -> Result<()> {
        self.ops.lock().unwrap().push(RecordedOp::Attr {
            node,
            id,
            value: value.to_vec(),
        });
        Ok(())
    }

    fn graph_add_memcpy(
        &self,
        graph: u64,
        _deps: &[u64],
        dst: u64,
        src: u64,
        len: u64,
    ) -> Result<u64> {
        let node = self.next_node.fetch_add(1, Ordering::Relaxed);
        self.ops.lock().unwrap().push(RecordedOp::Memcpy {
            graph,
            dst,
            src,
            len,
        });
        Ok(node)
    }

    fn graph_add_memset(
        &self,
        graph: u64,
        _deps: &[u64],
        dst: u64,
        params: ember_cuda::MemsetParams,
    ) -> Result<u64> {
        let node = self.next_node.fetch_add(1, Ordering::Relaxed);
        self.ops
            .lock()
            .unwrap()
            .push(RecordedOp::Memset { graph, dst, params });
        Ok(node)
    }

    fn graph_add_empty(&self, graph: u64, _deps: &[u64]) -> Result<u64> {
        let node = self.next_node.fetch_add(1, Ordering::Relaxed);
        self.ops.lock().unwrap().push(RecordedOp::Empty { graph });
        Ok(node)
    }

    fn graph_add_event_wait(&self, graph: u64, _deps: &[u64], event: u64) -> Result<u64> {
        let node = self.next_node.fetch_add(1, Ordering::Relaxed);
        self.ops
            .lock()
            .unwrap()
            .push(RecordedOp::EventWait { graph, event });
        Ok(node)
    }

    fn graph_add_dependency(&self, graph: u64, from: u64, to: u64) -> Result<()> {
        self.ops
            .lock()
            .unwrap()
            .push(RecordedOp::Dep { graph, from, to });
        Ok(())
    }

    fn graph_add_dependencies(&self, graph: u64, from: &[u64], to: &[u64]) -> Result<()> {
        let pairs = from.iter().copied().zip(to.iter().copied()).collect();
        self.ops
            .lock()
            .unwrap()
            .push(RecordedOp::Deps { graph, pairs });
        Ok(())
    }

    fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> Result<u64> {
        if self.fail_on_instantiate {
            bail!("injected cuGraphInstantiateWithFlags error");
        }
        let exec = self.next_exec.fetch_add(1, Ordering::Relaxed);
        self.ops
            .lock()
            .unwrap()
            .push(RecordedOp::Instantiate { graph, flags, exec });
        Ok(exec)
    }

    fn graph_destroy(&self, graph: u64) -> Result<()> {
        self.destroyed.lock().unwrap().push(graph);
        self.ops.lock().unwrap().push(RecordedOp::Destroy(graph));
        Ok(())
    }
}

fn test_catalog_row(module: &str, function: &str, kinds: Vec<u32>) -> CatalogRow {
    CatalogRow {
        module: module.to_string(),
        function: function.to_string(),
        kinds,
        attrs: Vec::new(),
    }
}

#[test]
fn parallel_builder_handles_all_record_types_attributes_shadow_and_engram_waits() {
    let rows = vec![
        test_catalog_row("m0", "kern_a", vec![8, 4]),
        test_catalog_row("m0", "kern_hi_smem", vec![8]),
    ];
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut funcs = HashMap::new();
    funcs.insert((1u64, "kern_a".to_string()), (11u64, vec![8, 4]));
    funcs.insert((1u64, "kern_hi_smem".to_string()), (22u64, vec![8]));

    let mut device_info = HashMap::new();
    device_info.insert("local_buf".to_string(), (0x1000_0000, false));
    device_info.insert("peer_buf".to_string(), (0x2000_0000, true));

    let mut graph_flags = HashMap::new();
    graph_flags.insert("prefill512".to_string(), Some(0x9));

    let mut engram_ready_graphs = HashSet::new();
    engram_ready_graphs.insert("prefill512".to_string());
    let mut engram_ready_events = HashSet::new();
    engram_ready_events.insert("engram_t0".to_string());
    let mut engram_ready_handles = HashMap::new();
    engram_ready_handles.insert("engram_t0".to_string(), 0xEE00);

    let ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0, 0]),
        device_info,
        graph_flags,
        engram_ready_graphs,
        engram_ready_events,
        engram_ready_handles,
        logits_gather: None,
        launch_flags_receipt: "current (attributes applied; instantiate 0x1; stream 0x1)",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };

    let graph = Graph {
        records: vec![
            Record::Node(Node {
                catalog: 0,
                grid: [2, 3, 1],
                block: [128, 1, 1],
                shared: 1024,
                args: vec![
                    0xAABB_CCDDu64.to_le_bytes().to_vec(),
                    7u32.to_le_bytes().to_vec(),
                ],
                slots: vec![
                    Slot {
                        index: 8,
                        blob: vec![1, 2, 3, 4],
                    },
                    Slot {
                        index: 2,
                        blob: vec![9],
                    },
                ],
            }),
            Record::Node(Node {
                catalog: 1,
                grid: [1, 1, 1],
                block: [64, 1, 1],
                shared: 65_536,
                args: vec![0x1122u64.to_le_bytes().to_vec()],
                slots: Vec::new(),
            }),
            Record::Bind(Bind {
                src: "local_buf".to_string(),
                src_offset: 16,
                dst: "peer_buf".to_string(),
                dst_offset: 32,
                size: 256,
            }),
            Record::Memset(Memset {
                dst: "local_buf".to_string(),
                dst_offset: 64,
                pitch: 64,
                value: 0,
                element_size: 4,
                width: 16,
                height: 1,
                raw: Vec::new(),
            }),
            Record::EventWait(EventWait {
                event: "engram_t0".to_string(),
                raw: Vec::new(),
            }),
            Record::EventWait(EventWait {
                event: "unknown_ev".to_string(),
                raw: Vec::new(),
            }),
            Record::Meta(Graph::SHADOW.to_vec()),
            Record::Edge(Edge {
                from: 0,
                to: 1,
                tag: [0u8; 8],
            }),
            Record::Edge(Edge {
                from: 1,
                to: 2,
                tag: [0u8; 8],
            }),
            Record::Edge(Edge {
                from: 4,
                to: 5,
                tag: [0u8; 8],
            }),
        ],
    };

    let backend = MockBackend::new(funcs);
    let tpl = match build_graph_template_with_backend(&ctx, &backend, &graph, "prefill512") {
        Ok(tpl) => tpl,
        Err(e) => panic!("expected build success, got: {}", e.error),
    };

    let PrebuiltArtifact::Template(built) = tpl.artifact else {
        panic!("expected uninstantiated template");
    };
    assert_eq!(built.graph, 100);
    assert!(built.peer_bind);
    assert!(built.all_binds_built);
    assert_eq!(built.flags, Some(0x9));
    assert_eq!(tpl.logs.nodes_added, 2);
    assert_eq!(tpl.logs.attributes_applied, 2);
    assert_eq!(tpl.logs.logged_attr_ids, vec![2, 8]);
    assert_eq!(tpl.logs.edges_added, 3);
    assert_eq!(tpl.logs.record_errs.len(), 1); // unknown_ev warning
    assert_eq!(tpl.logs.record_outs.len(), 1); // memset line
    assert_eq!(*backend.smem_calls.lock().unwrap(), vec![(22, 65_536)]);
    assert!(backend.destroyed.lock().unwrap().is_empty());

    let ops = backend.ops.lock().unwrap();
    assert!(ops.contains(&RecordedOp::Memcpy {
        graph: 100,
        dst: 0x2000_0020,
        src: 0x1000_0010,
        len: 256,
    }));
    assert!(ops.contains(&RecordedOp::EventWait {
        graph: 100,
        event: 0xEE00,
    }));
    assert!(ops.contains(&RecordedOp::Dep {
        graph: 100,
        from: 1,
        to: 2,
    }));
    assert!(ops.contains(&RecordedOp::Deps {
        graph: 100,
        pairs: vec![(1, 2), (2, 3), (5, 6)],
    }));

    // Verify cache merge back into KernelMetaCacheInner.
    let mut cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::new(2);
    ctx.catalog.merge_into(&mut cache);
    assert_eq!(cache.resolved_or_checked_func(0), Some(11));
    assert_eq!(cache.resolved_or_checked_func(1), Some(22));
    // Second smem check at <= 65_536 must be a no-op after merge.
    let mut smem_called = false;
    cache
        .record_smem_if_needed(1, 65_536, |_| {
            smem_called = true;
            Ok::<(), &str>(())
        })
        .unwrap();
    assert!(!smem_called);
}

#[test]
fn parallel_builder_destroys_graph_on_midbuild_error_and_checks_abi_and_engram_wait() {
    let rows = vec![test_catalog_row("m0", "kern_bad_abi", vec![8, 8])];
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut funcs = HashMap::new();
    // Cubin reports 4 B for arg 1 instead of signed 8 B -> ABI mismatch.
    funcs.insert((1u64, "kern_bad_abi".to_string()), (11u64, vec![8, 4]));

    let ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0]),
        device_info: HashMap::new(),
        graph_flags: HashMap::new(),
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: None,
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };
    let graph = Graph {
        records: vec![Record::Node(Node {
            catalog: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args: vec![vec![0; 8], vec![0; 8]],
            slots: Vec::new(),
        })],
    };
    let backend = MockBackend::new(funcs);
    let err = match build_graph_template_with_backend(&ctx, &backend, &graph, "g_abi") {
        Ok(_) => panic!("expected ABI mismatch error"),
        Err(e) => e,
    };
    assert!(
        err.error.to_string().contains("4 B in the cubin"),
        "unexpected error: {}",
        err.error
    );
    // `LocalGraphGuard` must destroy graph 100 on error unwind.
    assert_eq!(*backend.destroyed.lock().unwrap(), vec![100]);

    // Missing required Engram readiness event fails before graph_create.
    let mut engram_graphs = HashSet::new();
    engram_graphs.insert("g_engram".to_string());
    let mut engram_events = HashSet::new();
    engram_events.insert("ev_req".to_string());
    let ctx_engram = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(Vec::new(), HashMap::new(), &[], &[], &[]),
        device_info: HashMap::new(),
        graph_flags: HashMap::new(),
        engram_ready_graphs: engram_graphs,
        engram_ready_events: engram_events,
        engram_ready_handles: HashMap::new(),
        logits_gather: None,
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };
    let backend2 = MockBackend::new(HashMap::new());
    let err2 = match build_graph_template_with_backend(
        &ctx_engram,
        &backend2,
        &Graph { records: vec![] },
        "g_engram",
    ) {
        Ok(_) => panic!("expected missing Engram wait error"),
        Err(e) => e,
    };
    assert!(err2.error.to_string().contains("ev_req"));
    assert!(backend2.ops.lock().unwrap().is_empty());
}

#[test]
fn parallel_builder_concurrent_workers_share_smem_updates_and_match_serial_parity() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let decode1 = std::fs::read(format!("{base}/graph-28-decode1.bin")).unwrap();
    let g = Graph::parse(&decode1).unwrap();

    let max_cat = g
        .records
        .iter()
        .filter_map(|r| match r {
            Record::Node(n) => Some(n.catalog as usize),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let mut rows = Vec::with_capacity(max_cat + 1);
    let mut funcs = HashMap::new();
    // Inspect first occurrence of each catalog row to derive exact signed widths.
    let mut widths_by_cat: Vec<Vec<u32>> = vec![Vec::new(); max_cat + 1];
    for r in &g.records {
        if let Record::Node(n) = r {
            let c = n.catalog as usize;
            if widths_by_cat[c].is_empty() {
                widths_by_cat[c] = n.args.iter().map(|a| a.len() as u32).collect();
            }
        }
    }
    for (cat, kinds) in widths_by_cat.into_iter().enumerate() {
        let fname = format!("f_{cat}");
        let w_usize: Vec<usize> = kinds.iter().map(|&k| k as usize).collect();
        funcs.insert((1u64, fname.clone()), (1000 + cat as u64, w_usize));
        rows.push(test_catalog_row("m0", &fname, kinds));
    }
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut device_info = HashMap::new();
    for r in &g.records {
        match r {
            Record::Bind(b) => {
                device_info.entry(b.src.clone()).or_insert((0x1000, false));
                device_info.entry(b.dst.clone()).or_insert((0x2000, false));
            }
            Record::Memset(m) => {
                device_info.entry(m.dst.clone()).or_insert((0x3000, false));
            }
            _ => {}
        }
    }

    let ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &vec![0u32; max_cat + 1]),
        device_info,
        graph_flags: HashMap::new(),
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: None,
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };
    let backend = MockBackend::new(funcs);

    let serial = build_graph_template_with_backend(&ctx, &backend, &g, "decode1")
        .unwrap_or_else(|e| panic!("serial build failed: {}", e.error));

    let parallel_results: Vec<PrebuiltGraphTemplate> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let ctx_ref = &ctx;
                let backend_ref = &backend;
                let g_ref = &g;
                scope.spawn(move || {
                    build_graph_template_with_backend(ctx_ref, backend_ref, g_ref, "decode1")
                        .unwrap_or_else(|e| panic!("worker build failed: {}", e.error))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let PrebuiltArtifact::Template(serial_built) = &serial.artifact else {
        panic!("expected serial template");
    };
    for tpl in parallel_results {
        let PrebuiltArtifact::Template(built) = &tpl.artifact else {
            panic!("expected parallel template");
        };
        assert_eq!(tpl.counts, serial.counts);
        assert_eq!(tpl.logs.nodes_added, serial.logs.nodes_added);
        assert_eq!(tpl.logs.attributes_applied, serial.logs.attributes_applied);
        assert_eq!(tpl.logs.logged_attr_ids, serial.logs.logged_attr_ids);
        assert_eq!(tpl.logs.edges_added, serial.logs.edges_added);
        assert_eq!(tpl.logs.dangling, serial.logs.dangling);
        assert_eq!(built.peer_bind, serial_built.peer_bind);
        assert_eq!(built.all_binds_built, serial_built.all_binds_built);
    }
}

#[test]
fn parallel_builder_isolates_unresolved_nodes_and_guards_unloaded_logits_gather() {
    let rows = vec![
        test_catalog_row("m_present", "missing_fn", vec![8]),
        test_catalog_row("m_absent", "any_fn", vec![8]),
    ];
    let mut modules = HashMap::new();
    modules.insert("m_present".to_string(), 1u64);

    let ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0, 0]),
        device_info: HashMap::new(),
        graph_flags: HashMap::new(),
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: Some(PreparedLogitsGather {
            buffers: Buffers {
                target: logits_gather::Buffer::new([0x1000; logits_gather::WORLD], 0, 1 << 20),
                draft: None,
                repeat: None,
            },
            kernels: None,
            kernels_unloaded: true,
            devices: Vec::new(),
        }),
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };
    // Unloaded logits-gather module skips decode/speculative candidates so
    // the main thread can load it lazily, while still building prefill/init
    // graphs in parallel.
    assert!(!ctx.can_build_name("decode1"));
    assert!(!ctx.can_build_name("packed-speculative1x8-drafts7-tokens2"));
    assert!(ctx.can_build_name("prefill4096"));
    assert!(ctx.can_build_name("packed-proposal1x8-drafts7"));
    assert!(ctx.can_build_name("packed-verify1x8-drafts7-tokens2"));

    let graph = Graph {
        records: vec![
            Record::Node(Node {
                catalog: 0,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared: 0,
                args: vec![vec![0; 8]],
                slots: Vec::new(),
            }),
            Record::Node(Node {
                catalog: 1,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared: 0,
                args: vec![vec![0; 8]],
                slots: Vec::new(),
            }),
        ],
    };
    let backend = MockBackend::new(HashMap::new());
    let err = match build_graph_template_with_backend(&ctx, &backend, &graph, "prefill512") {
        Ok(_) => panic!("expected unresolved error"),
        Err(e) => e,
    };
    assert!(err
        .error
        .to_string()
        .contains("2 records could not resolve a function"));
    assert_eq!(err.logs.unresolved, 2);
    // Only the missing function inside a loaded module emits a record warning
    // (matching `session/graph.rs:1393-1405, 1737-1743`).
    assert_eq!(err.logs.record_errs.len(), 1);
    assert!(err.records_elapsed.is_some());
    assert_eq!(*backend.destroyed.lock().unwrap(), vec![100]);
}

#[test]
fn parallel_builder_supports_lane_attn_worker_instantiate_and_preinst_budget() {
    let mut args: Vec<Vec<u8>> = vec![vec![0u8; 8]; 21];
    args[10] = 0xDEAD_BEEFu64.to_le_bytes().to_vec();
    for (index, value) in [
        (11usize, 0u32),
        (12, 512),
        (13, 8),
        (14, 1),
        (15, 512),
        (16, 64),
        (17, 1.0f32.to_bits()),
        (18, 3),
        (19, 0),
        (20, 16384),
    ] {
        args[index] = value.to_le_bytes().to_vec();
    }
    let kinds: Vec<u32> = args.iter().map(|a| a.len() as u32).collect();
    let widths: Vec<usize> = args.iter().map(Vec::len).collect();

    let rows = vec![test_catalog_row("m0", "attn_paged_kernel", kinds)];
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut funcs = HashMap::new();
    funcs.insert(
        (1u64, "attn_paged_kernel".to_string()),
        (11u64, widths.clone()),
    );
    funcs.insert((1u64, "attn_prefill_kernel".to_string()), (77u64, widths));

    let mut graph_flags = HashMap::new();
    graph_flags.insert("prefill512".to_string(), Some(0x9));
    let ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0]),
        device_info: HashMap::new(),
        graph_flags,
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: None,
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };
    let graph = Graph {
        records: vec![Record::Node(Node {
            catalog: 0,
            grid: [8, 512, 1],
            block: [128, 1, 1],
            shared: 0,
            args: args.clone(),
            slots: Vec::new(),
        })],
    };
    let backend = MockBackend::new(funcs);

    // 1. Worker build with `lane_attn = true` + `instantiate = true`:
    // substitutes `attn_prefill_kernel` (func 77), nulls `args[10]`, raises
    // dynamic smem, instantiates with graph flags `0x9`, and destroys the
    // `CUgraph` template immediately on the worker thread.
    let res = build_graph_artifact_with_backend(&ctx, &backend, &graph, "prefill512", true, true)
        .unwrap_or_else(|e| panic!("worker lane_attn instantiate failed: {}", e.error));
    match res.artifact {
        PrebuiltArtifact::Instantiated {
            exec,
            retained_template,
            ..
        } => assert_eq!((exec, retained_template), (1000, None)),
        PrebuiltArtifact::Template(_) => panic!("expected PrebuiltArtifact::Instantiated"),
    }
    assert_eq!(*backend.destroyed.lock().unwrap(), vec![100]);
    let ops = backend.ops.lock().unwrap().clone();
    let lane_kernel = ops.iter().find_map(|op| match op {
        RecordedOp::Kernel {
            func,
            grid,
            block,
            smem,
            arg_bytes,
            ..
        } => Some((*func, *grid, *block, *smem, arg_bytes.clone())),
        _ => None,
    });
    let (func, grid, block, smem, arg_bytes) = lane_kernel.expect("lane kernel recorded");
    assert_eq!(func, 77);
    assert_eq!(grid, [8, 64, 1]);
    assert_eq!(block, [256, 1, 1]);
    assert_eq!(smem, lane_prefill_smem(512) as u32);
    assert_eq!(arg_bytes[10], vec![0u8; 8]);
    assert!(ops.contains(&RecordedOp::Instantiate {
        graph: 100,
        flags: 0x9,
        exec: 1000,
    }));

    // Verify lane_funcs merges back cleanly into KernelMetaCacheInner.
    let mut cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::new(1);
    ctx.catalog.merge_into(&mut cache);
    assert_eq!(cache.snapshot_lane_funcs().get("m0"), Some(&Some(77)));

    // 1b. Narrow pair graphs keep worker instantiation and carry `retained_template`.
    let pair_be = MockBackend::new(backend.funcs.clone());
    let pair_name = "narrow-packed-proposal1x8-drafts7";
    let pair = build_graph_artifact_with_backend(&ctx, &pair_be, &graph, pair_name, false, true)
        .ok()
        .expect("narrow-pair worker instantiate");
    let PrebuiltArtifact::Instantiated {
        exec,
        retained_template,
        ..
    } = pair.artifact
    else {
        panic!("expected Instantiated");
    };
    assert_eq!((exec, retained_template), (1000, Some((100, None))));
    assert!(pair_be.destroyed.lock().unwrap().is_empty());

    // 2. Instantiation error destroys the template cleanly and propagates edges_elapsed.
    let mut fail_backend = MockBackend::new(backend.funcs.clone());
    fail_backend.fail_on_instantiate = true;
    let err = match build_graph_artifact_with_backend(
        &ctx,
        &fail_backend,
        &graph,
        "prefill512",
        false,
        true,
    ) {
        Ok(_) => panic!("expected instantiate failure"),
        Err(e) => e,
    };
    assert!(err.records_elapsed.is_some());
    assert!(err.edges_elapsed.is_some());
    assert_eq!(*fail_backend.destroyed.lock().unwrap(), vec![100]);

    // 3. `PreinstBudget` enforces the 512 MiB safety cushion and rebases cleanly.
    let margin = 1u64 << 30;
    let budget = PreinstBudget::new(margin + PREINST_SAFETY_HEADROOM_BYTES + (64 << 20), margin);
    assert!(budget.try_reserve(32 << 20));
    assert!(budget.try_reserve(32 << 20));
    assert!(!budget.try_reserve(1));
    budget.rebase(margin + PREINST_SAFETY_HEADROOM_BYTES + (16 << 20), margin);
    assert!(budget.try_reserve(16 << 20));
    assert!(!budget.try_reserve(1));
    assert!(budget.can_fit_template(PREINST_SAFETY_HEADROOM_BYTES + (16 << 20)));
    assert!(!budget.can_fit_template(PREINST_SAFETY_HEADROOM_BYTES + (16 << 20) + 1));
    budget.rebase(margin + (4 << 20), margin);
    assert!(!budget.try_reserve(1));
    assert!(budget.can_fit_template(4 << 20));
    assert!(!budget.can_fit_template((4 << 20) + 1));
    budget.rebase(margin, margin);
    assert!(!budget.can_fit_template(4 << 10));
}

#[test]
fn compact_builder_matches_full_builder_recorded_ops_bit_for_bit() {
    // 1. Mixed records: normal + hi-smem nodes, low & overflow (>63) slots,
    //    local + peer binds, memset, honored + unhonored Engram event waits,
    //    SHADOW meta + ordinary meta, canonical + dangling edges.
    let mut memset_inner = Vec::new();
    let mut dst_ep = Vec::new();
    ember_core::pb::put_bytes(&mut dst_ep, 1, b"dst_dev");
    ember_core::pb::put_u64(&mut dst_ep, 2, 32);
    ember_core::pb::put_bytes(&mut memset_inner, 1, &dst_ep);
    ember_core::pb::put_u64(&mut memset_inner, 2, 64);
    ember_core::pb::put_u64(&mut memset_inner, 3, 0x55);
    ember_core::pb::put_u64(&mut memset_inner, 4, 4);
    ember_core::pb::put_u64(&mut memset_inner, 5, 16);
    ember_core::pb::put_u64(&mut memset_inner, 6, 1);
    let mut memset_raw = Vec::new();
    ember_core::pb::put_bytes(&mut memset_raw, 2, &memset_inner);

    let mk_ew = |name: &str| {
        let mut inner = Vec::new();
        ember_core::pb::put_bytes(&mut inner, 1, name.as_bytes());
        let mut raw = Vec::new();
        ember_core::pb::put_bytes(&mut raw, 5, &inner);
        EventWait {
            event: name.into(),
            raw,
        }
    };

    let mut lane_args: Vec<Vec<u8>> = vec![vec![0u8; 8]; 21];
    lane_args[10] = 0xCAFE_BABEu64.to_le_bytes().to_vec();
    for (index, value) in [
        (11usize, 0u32),
        (12, 512),
        (13, 8),
        (14, 1),
        (15, 512),
        (16, 64),
        (17, 1.0f32.to_bits()),
        (18, 3),
        (19, 0),
        (20, 16384),
    ] {
        lane_args[index] = value.to_le_bytes().to_vec();
    }
    let lane_kinds: Vec<u32> = lane_args.iter().map(|a| a.len() as u32).collect();
    let lane_widths: Vec<usize> = lane_args.iter().map(Vec::len).collect();

    let rows = vec![
        test_catalog_row("m0", "kern_a", vec![8, 4, 128]),
        test_catalog_row("m0", "kern_hi_smem", vec![8]),
        test_catalog_row("m0", "attn_paged_kernel", lane_kinds),
    ];
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut funcs = HashMap::new();
    funcs.insert((1u64, "kern_a".to_string()), (11u64, vec![8, 4, 128]));
    funcs.insert((1u64, "kern_hi_smem".to_string()), (22u64, vec![8]));
    funcs.insert(
        (1u64, "attn_paged_kernel".to_string()),
        (33u64, lane_widths.clone()),
    );
    funcs.insert(
        (1u64, "attn_prefill_kernel".to_string()),
        (77u64, lane_widths),
    );

    let mut device_info = HashMap::new();
    device_info.insert("src_dev".to_string(), (0x1000_0000u64, false));
    device_info.insert("dst_dev".to_string(), (0x2000_0000u64, false));
    device_info.insert("peer_dev".to_string(), (0x3000_0000u64, true));

    let mut engram_ready_graphs = HashSet::new();
    engram_ready_graphs.insert("prefill512".to_string());
    let mut engram_ready_events = HashSet::new();
    engram_ready_events.insert("engram_ready".to_string());
    let mut engram_ready_handles = HashMap::new();
    engram_ready_handles.insert("engram_ready".to_string(), 0xEE01u64);

    let mut graph_flags = HashMap::new();
    graph_flags.insert("prefill512".to_string(), Some(0x9));

    let mk_ctx = |with_logits_gather: bool| ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows.clone(), modules.clone(), &[], &[], &[0]),
        device_info: device_info.clone(),
        graph_flags: graph_flags.clone(),
        engram_ready_graphs: engram_ready_graphs.clone(),
        engram_ready_events: engram_ready_events.clone(),
        engram_ready_handles: engram_ready_handles.clone(),
        logits_gather: with_logits_gather.then(|| PreparedLogitsGather {
            buffers: logits_gather::Buffers {
                target: logits_gather::Buffer::new([0x1000; logits_gather::WORLD], 0, 1 << 20),
                draft: None,
                repeat: None,
            },
            kernels: None,
            kernels_unloaded: false,
            devices: Vec::new(),
        }),
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };

    let blob = Graph {
        records: vec![
            Record::Node(Node {
                catalog: 0,
                grid: [4, 2, 1],
                block: [128, 1, 1],
                shared: 0,
                args: vec![
                    0x8000_1000u64.to_le_bytes().to_vec(),
                    42u32.to_le_bytes().to_vec(),
                    vec![0x3c; 128],
                ],
                slots: vec![
                    Slot {
                        index: 2,
                        blob: vec![0xaa; 64],
                    },
                    Slot {
                        index: 68,
                        blob: vec![0xbb; 16],
                    },
                ],
            }),
            Record::Node(Node {
                catalog: 1,
                grid: [2, 1, 1],
                block: [64, 1, 1],
                shared: 65536,
                args: vec![0x8000_2000u64.to_le_bytes().to_vec()],
                slots: Vec::new(),
            }),
            Record::Node(Node {
                catalog: 2,
                grid: [8, 512, 1],
                block: [128, 1, 1],
                shared: 0,
                args: lane_args,
                slots: Vec::new(),
            }),
            Record::Bind(Bind {
                src: "src_dev".into(),
                src_offset: 16,
                dst: "dst_dev".into(),
                dst_offset: 64,
                size: 256,
            }),
            Record::Bind(Bind {
                src: "peer_dev".into(),
                src_offset: 0,
                dst: "dst_dev".into(),
                dst_offset: 512,
                size: 128,
            }),
            Record::Memset(Memset {
                dst: "dst_dev".into(),
                dst_offset: 32,
                pitch: 64,
                value: 0x55,
                element_size: 4,
                width: 16,
                height: 1,
                raw: memset_raw,
            }),
            Record::EventWait(mk_ew("engram_ready")),
            Record::EventWait(mk_ew("unknown_ev")),
            Record::Meta(Graph::SHADOW.to_vec()),
            Record::Meta(vec![0x78, 0x01]),
            Record::Edge(Edge {
                from: 0,
                to: 1,
                tag: [1; 8],
            }),
            Record::Edge(Edge {
                from: 1,
                to: 2,
                tag: [2; 8],
            }),
            Record::Edge(Edge {
                from: 99,
                to: 100,
                tag: [3; 8],
            }),
        ],
    }
    .encode();
    let full_graph = Graph::parse(&blob).expect("parse full");
    let compact_graph = CompactGraph::parse(&blob).expect("parse compact");

    let assert_logs_eq = |a: &PrebuiltGraphLogs, b: &PrebuiltGraphLogs, label: &str| {
        assert_eq!(a.gather_route, b.gather_route, "gather_route: {label}");
        assert_eq!(a.gather_warns, b.gather_warns, "gather_warns: {label}");
        assert_eq!(a.gather_claims, b.gather_claims, "gather_claims: {label}");
        assert_eq!(a.nb, b.nb, "nb: {label}");
        assert_eq!(a.nm, b.nm, "nm: {label}");
        assert_eq!(a.ne, b.ne, "ne: {label}");
        assert_eq!(a.nodes_added, b.nodes_added, "nodes_added: {label}");
        assert_eq!(a.unresolved, b.unresolved, "unresolved: {label}");
        assert_eq!(
            a.attributes_applied, b.attributes_applied,
            "attributes_applied: {label}"
        );
        assert_eq!(
            a.logged_attr_ids, b.logged_attr_ids,
            "logged_attr_ids: {label}"
        );
        assert_eq!(a.edges_added, b.edges_added, "edges_added: {label}");
        assert_eq!(a.dangling, b.dangling, "dangling: {label}");
        assert_eq!(a.record_errs, b.record_errs, "record_errs: {label}");
        assert_eq!(a.record_outs, b.record_outs, "record_outs: {label}");
    };

    for (label, name, lane_attn, instantiate, with_lg) in [
        ("template_plain", "prefill512", false, false, false),
        ("lane_instantiate", "prefill512", true, true, false),
        ("unselected_with_lg", "prefill512", true, false, true),
        ("selected_decode_lg", "decode1", false, false, true),
    ] {
        let ctx_ref = mk_ctx(with_lg);
        let ctx_cmp = mk_ctx(with_lg);
        let backend_ref = MockBackend::new(funcs.clone());
        let backend_cmp = MockBackend::new(funcs.clone());

        let res_ref = build_graph_artifact_with_backend(
            &ctx_ref,
            &backend_ref,
            &full_graph,
            name,
            lane_attn,
            instantiate,
        )
        .unwrap_or_else(|e| panic!("full {label} failed: {}", e.error));
        let res_cmp = build_compact_graph_artifact_with_backend(
            &ctx_cmp,
            &backend_cmp,
            &compact_graph,
            name,
            lane_attn,
            instantiate,
        )
        .unwrap_or_else(|e| panic!("compact {label} failed: {}", e.error));

        assert_eq!(res_cmp.counts, res_ref.counts, "counts: {label}");
        assert_logs_eq(&res_cmp.logs, &res_ref.logs, label);
        assert_eq!(
            *backend_cmp.ops.lock().unwrap(),
            *backend_ref.ops.lock().unwrap(),
            "ops mismatch: {label}"
        );
        assert_eq!(
            *backend_cmp.smem_calls.lock().unwrap(),
            *backend_ref.smem_calls.lock().unwrap(),
            "smem_calls mismatch: {label}"
        );
        assert_eq!(
            *backend_cmp.destroyed.lock().unwrap(),
            *backend_ref.destroyed.lock().unwrap(),
            "destroyed mismatch: {label}"
        );
        match (&res_cmp.artifact, &res_ref.artifact) {
            (PrebuiltArtifact::Template(a), PrebuiltArtifact::Template(b)) => {
                assert_eq!(a.graph, b.graph, "template graph: {label}");
                assert_eq!(a.name, b.name, "template name: {label}");
                assert_eq!(a.peer_bind, b.peer_bind, "peer_bind: {label}");
                assert_eq!(
                    a.all_binds_built, b.all_binds_built,
                    "all_binds_built: {label}"
                );
                assert_eq!(a.flags, b.flags, "flags: {label}");
            }
            (
                PrebuiltArtifact::Instantiated {
                    exec: e_a,
                    name: n_a,
                    peer_bind: p_a,
                    all_binds_built: ab_a,
                    retained_template: rt_a,
                    ..
                },
                PrebuiltArtifact::Instantiated {
                    exec: e_b,
                    name: n_b,
                    peer_bind: p_b,
                    all_binds_built: ab_b,
                    retained_template: rt_b,
                    ..
                },
            ) => {
                assert_eq!(e_a, e_b, "exec: {label}");
                assert_eq!(n_a, n_b, "name: {label}");
                assert_eq!(p_a, p_b, "peer_bind: {label}");
                assert_eq!(ab_a, ab_b, "all_binds_built: {label}");
                assert_eq!(rt_a, rt_b, "retained_template: {label}");
            }
            _ => panic!("artifact variant mismatch: {label}"),
        }
    }

    // Error-path parity: instantiate failure destroys template and preserves elapsed markers.
    let ctx_ref = mk_ctx(false);
    let ctx_cmp = mk_ctx(false);
    let mut fail_ref = MockBackend::new(funcs.clone());
    let mut fail_cmp = MockBackend::new(funcs);
    fail_ref.fail_on_instantiate = true;
    fail_cmp.fail_on_instantiate = true;
    let err_ref = build_graph_artifact_with_backend(
        &ctx_ref,
        &fail_ref,
        &full_graph,
        "prefill512",
        false,
        true,
    )
    .err()
    .expect("ref instantiate err");
    let err_cmp = build_compact_graph_artifact_with_backend(
        &ctx_cmp,
        &fail_cmp,
        &compact_graph,
        "prefill512",
        false,
        true,
    )
    .err()
    .expect("compact instantiate err");
    assert_eq!(err_cmp.error.to_string(), err_ref.error.to_string());
    assert_logs_eq(&err_cmp.logs, &err_ref.logs, "instantiate_err");
    assert_eq!(
        err_cmp.records_elapsed.is_some(),
        err_ref.records_elapsed.is_some()
    );
    assert_eq!(
        err_cmp.edges_elapsed.is_some(),
        err_ref.edges_elapsed.is_some()
    );
    assert_eq!(
        *fail_cmp.destroyed.lock().unwrap(),
        *fail_ref.destroyed.lock().unwrap()
    );
}

struct ChecksumBackend {
    funcs: HashMap<(u64, String), (u64, Vec<usize>)>,
    next_graph: std::sync::atomic::AtomicU64,
    next_node: std::sync::atomic::AtomicU64,
    checksum: std::sync::atomic::AtomicU64,
}
impl ChecksumBackend {
    fn new(funcs: HashMap<(u64, String), (u64, Vec<usize>)>) -> Self {
        Self {
            funcs,
            next_graph: std::sync::atomic::AtomicU64::new(1),
            next_node: std::sync::atomic::AtomicU64::new(1),
            checksum: std::sync::atomic::AtomicU64::new(0),
        }
    }
    #[inline(always)]
    fn mix(&self, v: u64) {
        self.checksum
            .fetch_add(v.wrapping_mul(0x9E37_79B9_7F4A_7C15), Ordering::Relaxed);
    }
    fn take_checksum(&self) -> u64 {
        self.checksum.swap(0, Ordering::Relaxed)
    }
}
impl GraphBuildBackend for ChecksumBackend {
    type Module = u64;
    type Function = u64;

    fn function(&self, module: &u64, name: &str) -> Result<u64> {
        self.funcs
            .get(&(*module, name.to_string()))
            .map(|(f, _)| *f)
            .ok_or_else(|| anyhow::anyhow!("missing {name}"))
    }
    fn func_param_info(&self, f: &u64, index: usize) -> Result<Option<(usize, usize)>> {
        let w = self
            .funcs
            .values()
            .find(|(id, _)| id == f)
            .map(|(_, w)| w)
            .ok_or_else(|| anyhow::anyhow!("unknown {f}"))?;
        Ok(w.get(index).map(|&sz| (index * 8, sz)))
    }
    fn parameter_widths_uncached(&self, f: &u64) -> Result<Arc<[usize]>> {
        let w = self
            .funcs
            .values()
            .find(|(id, _)| id == f)
            .map(|(_, w)| w.clone())
            .ok_or_else(|| anyhow::anyhow!("unknown {f}"))?;
        Ok(w.into())
    }
    fn set_max_dynamic_smem(&self, f: &u64, bytes: u32) -> Result<()> {
        self.mix(*f ^ u64::from(bytes));
        Ok(())
    }
    fn graph_create(&self) -> Result<u64> {
        Ok(self.next_graph.fetch_add(1, Ordering::Relaxed))
    }
    fn graph_add_kernel_ref(
        &self,
        _graph: u64,
        _deps: &[u64],
        func: &u64,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        args: ember_cuda::AlignedArgRef<'_>,
        widths: &[usize],
    ) -> Result<u64> {
        let mut h = *func
            ^ (u64::from(grid[0]) << 1)
            ^ (u64::from(block[0]) << 17)
            ^ (u64::from(smem) << 33)
            ^ (widths.len() as u64);
        args.with_pointers(|ptrs| {
            for (&ptr, len) in ptrs.iter().zip(args.lengths()) {
                // SAFETY: `AlignedArgRef` guarantees `len` initialized bytes at `ptr`.
                let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
                let first = bytes.first().copied().unwrap_or(0) as u64;
                let last = bytes.last().copied().unwrap_or(0) as u64;
                h = h.rotate_left(7) ^ ((len as u64) << 16) ^ (first << 8) ^ last;
            }
        });
        self.mix(h);
        Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
    }
    fn graph_set_kernel_attribute(&self, _node: u64, id: u64, value: &[u8]) -> Result<()> {
        self.mix(id ^ (value.len() as u64) ^ u64::from(value.first().copied().unwrap_or(0)));
        Ok(())
    }
    fn graph_add_memcpy(
        &self,
        _graph: u64,
        _deps: &[u64],
        dst: u64,
        src: u64,
        len: u64,
    ) -> Result<u64> {
        self.mix(dst ^ src.rotate_left(13) ^ len);
        Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
    }
    fn graph_add_memset(
        &self,
        _graph: u64,
        _deps: &[u64],
        dst: u64,
        params: ember_cuda::MemsetParams,
    ) -> Result<u64> {
        self.mix(dst ^ u64::from(params.value) ^ params.width);
        Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
    }
    fn graph_add_empty(&self, _graph: u64, _deps: &[u64]) -> Result<u64> {
        self.mix(0xE117);
        Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
    }
    fn graph_add_event_wait(&self, _graph: u64, _deps: &[u64], event: u64) -> Result<u64> {
        self.mix(event);
        Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
    }
    fn graph_add_dependency(&self, _graph: u64, from: u64, to: u64) -> Result<()> {
        self.mix(from ^ to.rotate_left(5));
        Ok(())
    }
    fn graph_add_dependencies(&self, _graph: u64, from: &[u64], to: &[u64]) -> Result<()> {
        self.mix((from.len() as u64) ^ ((to.len() as u64) << 24));
        Ok(())
    }
    fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> Result<u64> {
        self.mix(graph ^ flags);
        Ok(graph + 10_000)
    }
    fn graph_destroy(&self, _graph: u64) -> Result<()> {
        Ok(())
    }
}

#[test]
#[ignore = "paired A/B benchmark: run with --release -- --ignored --nocapture"]
fn bench_compact_graph_lower_and_build_ab() {
    use ember_core::manifest::CudaContext;
    use ember_core::rank::schedule::RankSchedule;
    use ember_core::rank::{LowerContext, LowerPlan, RankGraph};
    use ember_core::{Device, Directory, Footer, GraphRow, Memory, Reservation};

    // Synthesize a DSV4.1-Flash-scale graph: 10,700 nodes x 14 args
    // (8x8B VAs, 5x4B scalars, 1x128B TMA) + 2,400 slots + 16 binds +
    // 8 memsets + 22,000 edges.
    const N_NODES: usize = 10_700;
    const N_EDGES: usize = 22_000;
    const N_KERNELS: usize = 128;

    let arg_kinds: Vec<u32> = vec![8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 128];
    let arg_widths: Vec<usize> = arg_kinds.iter().map(|&k| k as usize).collect();

    let rows: Vec<CatalogRow> = (0..N_KERNELS)
        .map(|k| test_catalog_row("m0", &format!("k_{k}"), arg_kinds.clone()))
        .collect();
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut funcs = HashMap::new();
    for k in 0..N_KERNELS {
        funcs.insert(
            (1u64, format!("k_{k}")),
            ((k + 1) as u64, arg_widths.clone()),
        );
    }

    let mut records: Vec<Record> = Vec::with_capacity(N_NODES + N_EDGES + 32);
    for i in 0..N_NODES {
        let mut args = Vec::with_capacity(14);
        for a in 0..8 {
            let va = 0x8_0000_0000u64 + ((i as u64 * 8 + a as u64) & 0xFFFFF) * 16;
            args.push(va.to_le_bytes().to_vec());
        }
        for a in 0..5 {
            let scalar = ((i * 7 + a) as u32).to_le_bytes();
            args.push(scalar.to_vec());
        }
        let mut tma = vec![0u8; 128];
        tma[0] = (i & 0xFF) as u8;
        tma[127] = ((i >> 8) & 0xFF) as u8;
        args.push(tma);
        let slots = if i % 4 == 0 && i < 9600 {
            vec![Slot {
                index: 3,
                blob: vec![(i & 0xFF) as u8; 64],
            }]
        } else {
            Vec::new()
        };
        records.push(Record::Node(Node {
            catalog: (i % N_KERNELS) as u64,
            grid: [16, (i % 64 + 1) as u64, 1],
            block: [128, 1, 1],
            shared: if i % 32 == 0 { 65536 } else { 0 },
            args,
            slots,
        }));
    }
    for b in 0..16u64 {
        records.push(Record::Bind(Bind {
            src: "weights".into(),
            src_offset: b * 256,
            dst: "scratch".into(),
            dst_offset: b * 256,
            size: 256,
        }));
    }
    for e in 0..N_EDGES {
        let from = (e % (N_NODES - 1)) as u64;
        let to = from + 1;
        records.push(Record::Edge(Edge {
            from,
            to,
            tag: [(e & 0xFF) as u8; 8],
        }));
    }
    let synth = Graph { records };
    let (n_nodes, n_edges, n_binds, n_metas) = synth.counts();
    let blob = synth.encode();
    eprintln!(
        "DSV4.1-scale synthetic graph: {:.2} MiB, {} nodes, {} args, {} edges",
        blob.len() as f64 / (1024.0 * 1024.0),
        n_nodes,
        n_nodes * 14,
        n_edges
    );

    let target = Directory {
        magic: Vec::new(),
        reservations: vec![Reservation {
            base: 0x8_0000_0000,
            size: 0x2_0000_0000,
        }],
        scheduler: None,
        context: CudaContext::default(),
        devices: vec![
            Device {
                name: "weights".into(),
                size: 0x1_0000_0000,
                size2: 0,
                storage: String::new(),
                extents: Vec::new(),
                va: 0x8_0000_0000,
                memory: Memory::Device,
                relocations: 0,
            },
            Device {
                name: "scratch".into(),
                size: 0x1_0000_0000,
                size2: 0,
                storage: String::new(),
                extents: Vec::new(),
                va: 0x9_0000_0000,
                memory: Memory::Device,
                relocations: 0,
            },
        ],
        modules: Vec::new(),
        catalog: rows.clone(),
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
    let rank0 = Directory {
        magic: Vec::new(),
        reservations: Vec::new(),
        scheduler: None,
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
    };
    let schedule = RankSchedule {
        rank: 1,
        steps: Vec::new(),
    };
    let lower_ctx = LowerContext::new(1, &target, &rank0, &schedule, &[]);
    let lower_plan = LowerPlan::new(&lower_ctx).expect("lower plan");

    let rg = RankGraph {
        rank: 1,
        name: "prefill4096".into(),
        row: GraphRow {
            name: "prefill4096".into(),
            kind: 0,
            flags: None,
            file: "prefill4096.bin".into(),
            non_edge_records: (n_nodes + n_binds + n_metas) as u64,
            edge_records: n_edges as u64,
            kernel_ids: Vec::new(),
        },
        binding: None,
        bytes: blob,
    };

    let mut device_info = HashMap::new();
    device_info.insert("weights".to_string(), (0x8_0000_0000u64, false));
    device_info.insert("scratch".to_string(), (0x9_0000_0000u64, false));
    let build_ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0]),
        device_info,
        graph_flags: HashMap::new(),
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: None,
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0x1,
    };
    let backend = ChecksumBackend::new(funcs);

    // Warmup once to populate `PreparedCatalog` caches (function handles &
    // dynamic smem watermarks) before asserting bit-exact parity.
    {
        let warm = lower_plan.lower_with_workers(&rg, 1).expect("warm lower");
        let _ = build_graph_artifact_with_backend(
            &build_ctx,
            &backend,
            &warm.graph,
            "prefill4096",
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("warm build: {}", e.error));
        let _ = backend.take_checksum();
    }

    // Exact parity proof (audit + counts + build checksum across all 149,800 args).
    let base_lowered = lower_plan.lower_with_workers(&rg, 1).expect("base lower");
    let base_tpl = build_graph_artifact_with_backend(
        &build_ctx,
        &backend,
        &base_lowered.graph,
        "prefill4096",
        false,
        false,
    )
    .unwrap_or_else(|e| panic!("base build: {}", e.error));
    let base_ck = backend.take_checksum();
    let base_audit = base_lowered.own_audit.clone();
    drop(base_lowered);

    let opt_lowered = lower_plan.lower_compact(&rg).expect("compact lower");
    let opt_tpl = build_compact_graph_artifact_with_backend(
        &build_ctx,
        &backend,
        &opt_lowered.graph,
        "prefill4096",
        false,
        false,
    )
    .unwrap_or_else(|e| panic!("compact build: {}", e.error));
    let opt_ck = backend.take_checksum();
    assert_eq!(opt_lowered.own_audit, base_audit, "audit mismatch");
    assert_eq!(opt_tpl.counts, base_tpl.counts, "counts mismatch");
    assert_eq!(opt_ck, base_ck, "build checksum mismatch");
    drop(opt_lowered);

    // 5-round interleaved single-graph A/B (lower_with_workers(1) + full build + drop
    // vs lower_compact + compact build + drop), plus per-phase breakdown.
    let mut s_base_ms = Vec::new();
    let mut s_opt_ms = Vec::new();
    let mut s_base_lower_ms = Vec::new();
    let mut s_opt_lower_ms = Vec::new();
    for round in 0..5 {
        let run_base = || {
            let t0 = Instant::now();
            let lg = lower_plan.lower_with_workers(&rg, 1).unwrap();
            let t_low = t0.elapsed().as_secs_f64() * 1e3;
            let _ = build_graph_artifact_with_backend(
                &build_ctx,
                &backend,
                &lg.graph,
                "prefill4096",
                false,
                false,
            )
            .unwrap_or_else(|e| panic!("base build failed: {}", e.error));
            drop(lg);
            assert_eq!(backend.take_checksum(), base_ck);
            (t_low, t0.elapsed().as_secs_f64() * 1e3)
        };
        let run_opt = || {
            let t0 = Instant::now();
            let lg = lower_plan.lower_compact(&rg).unwrap();
            let t_low = t0.elapsed().as_secs_f64() * 1e3;
            let _ = build_compact_graph_artifact_with_backend(
                &build_ctx,
                &backend,
                &lg.graph,
                "prefill4096",
                false,
                false,
            )
            .unwrap_or_else(|e| panic!("compact build failed: {}", e.error));
            drop(lg);
            assert_eq!(backend.take_checksum(), base_ck);
            (t_low, t0.elapsed().as_secs_f64() * 1e3)
        };
        let ((bl, b), (ol, o)) = if round % 2 == 0 {
            (run_base(), run_opt())
        } else {
            let o = run_opt();
            let b = run_base();
            (b, o)
        };
        s_base_lower_ms.push(bl);
        s_opt_lower_ms.push(ol);
        s_base_ms.push(b);
        s_opt_ms.push(o);
    }
    s_base_lower_ms.sort_by(f64::total_cmp);
    s_opt_lower_ms.sort_by(f64::total_cmp);
    s_base_ms.sort_by(f64::total_cmp);
    s_opt_ms.sort_by(f64::total_cmp);
    eprintln!(
        "1-graph lower-only (5 rounds): old_1t median={:.2}ms vs compact median={:.2}ms ({:.2}x)",
        s_base_lower_ms[2],
        s_opt_lower_ms[2],
        s_base_lower_ms[2] / s_opt_lower_ms[2]
    );
    eprintln!(
        "1-graph lower+build+drop (5 rounds): old_1t median={:.2}ms vs compact median={:.2}ms ({:.2}x)",
        s_base_ms[2],
        s_opt_ms[2],
        s_base_ms[2] / s_opt_ms[2]
    );

    // 5-round interleaved 4-worker concurrent streaming A/B
    // (old `plan.lower(&rg)` nested-threads + full build + drop vs
    //  new `plan.lower_compact(&rg)` + compact build + drop).
    let mut p_base_ms = Vec::new();
    let mut p_opt_ms = Vec::new();
    for round in 0..5 {
        let run_base_4w = || {
            let t0 = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    sc.spawn(|| {
                        let lg = lower_plan.lower(&rg).unwrap();
                        let _ = build_graph_artifact_with_backend(
                            &build_ctx,
                            &backend,
                            &lg.graph,
                            "prefill4096",
                            false,
                            false,
                        )
                        .unwrap_or_else(|e| panic!("base 4w build failed: {}", e.error));
                        drop(lg);
                    });
                }
            });
            let _ = backend.take_checksum();
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_opt_4w = || {
            let t0 = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    sc.spawn(|| {
                        let lg = lower_plan.lower_compact(&rg).unwrap();
                        let _ = build_compact_graph_artifact_with_backend(
                            &build_ctx,
                            &backend,
                            &lg.graph,
                            "prefill4096",
                            false,
                            false,
                        )
                        .unwrap_or_else(|e| panic!("compact 4w build failed: {}", e.error));
                        drop(lg);
                    });
                }
            });
            let _ = backend.take_checksum();
            t0.elapsed().as_secs_f64() * 1e3
        };
        let (b, o) = if round % 2 == 0 {
            (run_base_4w(), run_opt_4w())
        } else {
            let o = run_opt_4w();
            let b = run_base_4w();
            (b, o)
        };
        p_base_ms.push(b);
        p_opt_ms.push(o);
    }
    p_base_ms.sort_by(f64::total_cmp);
    p_opt_ms.sort_by(f64::total_cmp);
    eprintln!(
        "4-worker concurrent boot-stream (4 graphs, 5 rounds): old_nested median={:.2}ms vs compact median={:.2}ms ({:.2}x)",
        p_base_ms[2],
        p_opt_ms[2],
        p_base_ms[2] / p_opt_ms[2]
    );
}

#[test]
fn compact_build_matches_full_build_with_tp4_logits_gather_dense_and_speculative() {
    let target_out = 0x0001_0000_0000u64;
    let draft_out = 0x0002_0000_0000u64;
    let other_va = 0x0003_0000_0000u64;
    let mut gather_kinds = vec![8u32; 34];
    gather_kinds.extend([4u32; 4]);
    let gather_widths: Vec<usize> = gather_kinds.iter().map(|&k| k as usize).collect();
    let rows = vec![
        test_catalog_row("m0", "AllGatherHeadsLaunch", gather_kinds),
        test_catalog_row("m0", "sampler_consume", vec![8, 8]),
        test_catalog_row("m0", "plain_op", vec![8]),
    ];
    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut funcs = HashMap::new();
    funcs.insert(
        (1u64, "AllGatherHeadsLaunch".to_string()),
        (10u64, gather_widths),
    );
    funcs.insert((1u64, "sampler_consume".to_string()), (20u64, vec![8, 8]));
    funcs.insert((1u64, "plain_op".to_string()), (30u64, vec![8]));

    let mut device_info = HashMap::new();
    device_info.insert("logits_dev".to_string(), (target_out, false));
    device_info.insert("draft_dev".to_string(), (draft_out, false));
    device_info.insert("other_dev".to_string(), (other_va, true));
    let devices = vec![
        ("logits_dev".to_string(), target_out),
        ("draft_dev".to_string(), draft_out),
        ("other_dev".to_string(), other_va),
    ];

    let mk_ctx = || ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(rows.clone(), modules.clone(), &[], &[], &[0]),
        device_info: device_info.clone(),
        graph_flags: HashMap::new(),
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: Some(PreparedLogitsGather {
            buffers: logits_gather::Buffers {
                target: logits_gather::Buffer::new(
                    [
                        0x10_0000_0000,
                        0x20_0000_0000,
                        0x30_0000_0000,
                        0x40_0000_0000,
                    ],
                    1,
                    logits_gather::MAX_BYTES,
                ),
                draft: Some(logits_gather::Buffer::new(
                    [
                        0x50_0000_0000,
                        0x60_0000_0000,
                        0x70_0000_0000,
                        0x80_0000_0000,
                    ],
                    1,
                    logits_gather::DRAFT_BYTES,
                )),
                repeat: None,
            },
            kernels: Some(PreparedGatherKernels {
                dst: 901u64,
                dst_widths: Arc::from([8usize, 8, 4, 4, 4]),
                rendezvous: 902u64,
                rendezvous_widths: Arc::from([8usize, 8, 8, 8, 4]),
            }),
            kernels_unloaded: false,
            devices: devices.clone(),
        }),
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0,
    };

    let make_gather = |src: u64, out: u64, batch: u32, heads: u32, packs: u32| {
        let mut args = Vec::with_capacity(38);
        args.push(src.to_le_bytes().to_vec());
        args.push(out.to_le_bytes().to_vec());
        for k in 0..32u64 {
            args.push((0x9000_0000u64 + k * 64).to_le_bytes().to_vec());
        }
        args.push(batch.to_le_bytes().to_vec());
        args.push(heads.to_le_bytes().to_vec());
        args.push(packs.to_le_bytes().to_vec());
        args.push(16u32.to_le_bytes().to_vec());
        Record::Node(Node {
            catalog: 0,
            grid: [16, 1, 1],
            block: [256, 1, 1],
            shared: 0,
            args,
            slots: Vec::new(),
        })
    };
    let make_consumer = |a: u64, b: u64| {
        Record::Node(Node {
            catalog: 1,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: vec![a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()],
            slots: Vec::new(),
        })
    };
    let make_plain = |a: u64| {
        Record::Node(Node {
            catalog: 2,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            shared: 0,
            args: vec![a.to_le_bytes().to_vec()],
            slots: Vec::new(),
        })
    };

    let shard = u64::from(logits_gather::EXPECTED_LOCAL_PACKS) * 16;
    // Case 1: Dense decode4 fast-gather replacement (edge into & out of gather chain,
    //         3 consumers, relocated covering bind).
    let dense_blob = Graph {
        records: vec![
            make_plain(0x0007_0000_0000),
            make_gather(0x0005_0000_0000, target_out, 4, 1010, 8),
            make_consumer(target_out, target_out + shard),
            make_consumer(target_out + 2 * logits_gather::WORLD_ROW_BYTES, 0x1234),
            make_consumer(target_out + 3 * logits_gather::WORLD_ROW_BYTES, 0x5678),
            Record::Bind(ember_core::Bind {
                dst: "logits_dev".into(),
                dst_offset: 0,
                src: "other_dev".into(),
                src_offset: 0,
                size: 6 * logits_gather::WORLD_ROW_BYTES,
            }),
            Record::Edge(ember_core::Edge {
                from: 0,
                to: 1,
                tag: [0; 8],
            }),
            Record::Edge(ember_core::Edge {
                from: 1,
                to: 2,
                tag: [1; 8],
            }),
            Record::Edge(ember_core::Edge {
                from: 1,
                to: 5,
                tag: [2; 8],
            }),
        ],
    }
    .encode();

    // Case 2: Dual-site packed speculative graph (target + draft BOTH claimed,
    //         consumer reading BOTH tensors, cross-site bind).
    let spec_name = "packed-speculative1x8-drafts7-tokens8";
    let spec_blob = Graph {
        records: vec![
            make_plain(0x0007_0000_0000),
            make_gather(0x0005_1000_0000, target_out, 8, 1010, 8),
            make_gather(0x0005_2000_0000, draft_out, 7, 505, 8),
            make_consumer(target_out, draft_out + logits_gather::DRAFT_ROW_BYTES),
            Record::Bind(ember_core::Bind {
                dst: "logits_dev".into(),
                dst_offset: 0,
                src: "draft_dev".into(),
                src_offset: 0,
                size: logits_gather::DRAFT_WORLD_ROW_BYTES,
            }),
            Record::Edge(ember_core::Edge {
                from: 0,
                to: 1,
                tag: [0; 8],
            }),
            Record::Edge(ember_core::Edge {
                from: 1,
                to: 2,
                tag: [1; 8],
            }),
            Record::Edge(ember_core::Edge {
                from: 2,
                to: 3,
                tag: [2; 8],
            }),
        ],
    }
    .encode();

    // Case 3: ForeignLayout refusal keeps package gather and records exact warning.
    let refused_blob = Graph {
        records: vec![
            make_gather(0x0005_0000_0000, target_out, 4, 999, 8),
            make_consumer(target_out, 0),
            make_consumer(target_out, 0),
            make_consumer(target_out, 0),
        ],
    }
    .encode();

    for (label, name, blob, expect_fast) in [
        ("dense_decode4_fast", "decode4", dense_blob, true),
        ("spec_dual_site_fast", spec_name, spec_blob, true),
        ("dense_decode4_refused", "decode4", refused_blob, false),
    ] {
        let full = Graph::parse(&blob).expect("parse full");
        let compact = CompactGraph::parse(&blob).expect("parse compact");
        let ctx_ref = mk_ctx();
        let ctx_cmp = mk_ctx();
        let backend_ref = MockBackend::new(funcs.clone());
        let backend_cmp = MockBackend::new(funcs.clone());

        let res_ref =
            build_graph_artifact_with_backend(&ctx_ref, &backend_ref, &full, name, false, false)
                .unwrap_or_else(|e| panic!("full {label} failed: {}", e.error));
        let res_cmp = build_compact_graph_artifact_with_backend(
            &ctx_cmp,
            &backend_cmp,
            &compact,
            name,
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("compact {label} failed: {}", e.error));

        assert_eq!(res_cmp.counts, res_ref.counts, "counts: {label}");
        assert_eq!(
            res_cmp.logs.gather_route, res_ref.logs.gather_route,
            "gather_route: {label}"
        );
        assert_eq!(
            res_cmp.logs.gather_claims, res_ref.logs.gather_claims,
            "gather_claims: {label}"
        );
        assert_eq!(
            res_cmp.logs.gather_warns, res_ref.logs.gather_warns,
            "gather_warns: {label}"
        );
        assert_eq!(
            res_cmp.logs.edges_added, res_ref.logs.edges_added,
            "edges_added: {label}"
        );
        assert_eq!(
            *backend_cmp.ops.lock().unwrap(),
            *backend_ref.ops.lock().unwrap(),
            "driver ops mismatch: {label}"
        );
        if expect_fast {
            assert_eq!(
                res_cmp.logs.gather_route,
                Some(GatherRoute::Fast),
                "{label}"
            );
            assert!(!res_cmp.logs.gather_claims.is_empty(), "{label}");
        } else {
            assert_eq!(
                res_cmp.logs.gather_route,
                Some(GatherRoute::Package),
                "{label}"
            );
            assert!(!res_cmp.logs.gather_warns.is_empty(), "{label}");
        }
    }
}

#[test]
#[ignore = "paired release A/B benchmark: TP4 decode32 logits_gather to_graph()+full vs direct CompactGraph"]
fn bench_tp4_decode32_logits_gather_compact_ab() {
    use ember_core::manifest::CudaContext;
    use ember_core::rank::schedule::RankSchedule;
    use ember_core::rank::{LowerContext, LowerPlan, RankGraph};
    use ember_core::{Device, Directory, Edge, Footer, GraphRow, Memory, Reservation, Slot};

    let target_out = 0x0001_0000_0000u64;
    let other_va = 0x0002_0000_0000u64;
    let n_nodes = 10_700usize;
    let n_edges = 22_000usize;
    let mut records = Vec::with_capacity(n_nodes + n_edges + 2);
    let mut gather_kinds = vec![8u32; 34];
    gather_kinds.extend([4u32; 4]);
    let gather_widths: Vec<usize> = gather_kinds.iter().map(|&k| k as usize).collect();

    let shard = u64::from(logits_gather::EXPECTED_LOCAL_PACKS) * 16;
    // Record 0..n_nodes-5: normal kernel nodes (14 args each, occasional 64B TMA slot).
    for idx in 0..(n_nodes - 5) {
        let mut args = Vec::with_capacity(14);
        for a in 0..10usize {
            let va = other_va + (((idx * 10 + a) % 4096) as u64) * 64;
            args.push(va.to_le_bytes().to_vec());
        }
        for a in 0..4usize {
            args.push(((idx + a) as u32).to_le_bytes().to_vec());
        }
        let slots = if idx % 64 == 0 {
            vec![Slot {
                index: 1,
                blob: vec![0x11u8; 64],
            }]
        } else {
            Vec::new()
        };
        records.push(Record::Node(Node {
            catalog: (idx % 16) as u64,
            grid: [128, 1, 1],
            block: [256, 1, 1],
            shared: if idx % 16 == 0 { 64 * 1024 } else { 0 },
            args,
            slots,
        }));
    }
    // Record n_nodes-5: hot 38-arg AllGatherHeadsLaunch for decode32.
    let gather_idx = records.len();
    let mut g_args = Vec::with_capacity(38);
    g_args.push((other_va + 4096).to_le_bytes().to_vec());
    g_args.push(target_out.to_le_bytes().to_vec());
    for k in 0..32u64 {
        g_args.push((other_va + 8192 + k * 64).to_le_bytes().to_vec());
    }
    g_args.push(32u32.to_le_bytes().to_vec());
    g_args.push(1010u32.to_le_bytes().to_vec());
    g_args.push(8u32.to_le_bytes().to_vec());
    g_args.push(16u32.to_le_bytes().to_vec());
    records.push(Record::Node(Node {
        catalog: 16,
        grid: [64, 1, 1],
        block: [256, 1, 1],
        shared: 0,
        args: g_args,
        slots: Vec::new(),
    }));
    // 4 sampler consumer nodes reading target_out.
    for c in 0..4u64 {
        records.push(Record::Node(Node {
            catalog: 17,
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared: 0,
            args: vec![
                (target_out + c * shard).to_le_bytes().to_vec(),
                other_va.to_le_bytes().to_vec(),
            ],
            slots: Vec::new(),
        }));
    }
    // 1 covering bind relocating target_out.
    records.push(Record::Bind(ember_core::Bind {
        dst: "logits_dev".into(),
        dst_offset: 0,
        src: "other_dev".into(),
        src_offset: 0,
        size: 32 * logits_gather::WORLD_ROW_BYTES,
    }));
    for e in 0..n_edges {
        records.push(Record::Edge(Edge {
            from: (e % (n_nodes - 1)) as u64,
            to: ((e % (n_nodes - 1)) + 1) as u64,
            tag: [0; 8],
        }));
    }
    let non_edge_count = (n_nodes + 1) as u64;
    let blob = Graph { records }.encode();
    eprintln!(
        "TP4 decode32 bench blob: {} bytes ({} nodes, gather_idx={}, {} edges)",
        blob.len(),
        n_nodes,
        gather_idx,
        n_edges
    );

    let mut catalog = Vec::new();
    let mut funcs = HashMap::new();
    for c in 0..16u64 {
        let fname = format!("kern_{c}");
        let kinds = vec![8u32, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4];
        let widths: Vec<usize> = kinds.iter().map(|&k| k as usize).collect();
        catalog.push(test_catalog_row("m0", &fname, kinds));
        funcs.insert((1u64, fname), (100 + c, widths));
    }
    catalog.push(test_catalog_row("m0", "AllGatherHeadsLaunch", gather_kinds));
    funcs.insert(
        (1u64, "AllGatherHeadsLaunch".to_string()),
        (200u64, gather_widths),
    );
    catalog.push(test_catalog_row("m0", "sampler_consume", vec![8, 8]));
    funcs.insert((1u64, "sampler_consume".to_string()), (201u64, vec![8, 8]));

    let target_dir = Directory {
        magic: Vec::new(),
        reservations: vec![
            Reservation {
                base: target_out,
                size: 64 << 20,
            },
            Reservation {
                base: other_va,
                size: 64 << 20,
            },
        ],
        scheduler: None,
        context: CudaContext::default(),
        devices: vec![
            Device {
                name: "logits_dev".into(),
                size: 64 << 20,
                size2: 0,
                storage: String::new(),
                extents: Vec::new(),
                va: target_out,
                memory: Memory::Device,
                relocations: 0,
            },
            Device {
                name: "other_dev".into(),
                size: 64 << 20,
                size2: 0,
                storage: String::new(),
                extents: Vec::new(),
                va: other_va,
                memory: Memory::Device,
                relocations: 0,
            },
        ],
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
    let rank0 = Directory {
        magic: Vec::new(),
        reservations: Vec::new(),
        scheduler: None,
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
    };
    let schedule = RankSchedule {
        rank: 1,
        steps: Vec::new(),
    };
    let lower_ctx = LowerContext::new(1, &target_dir, &rank0, &schedule, &[]);
    let lower_plan = LowerPlan::new(&lower_ctx).expect("lower plan");

    let rg = RankGraph {
        rank: 1,
        name: "decode32".into(),
        row: GraphRow {
            name: "decode32".into(),
            kind: 0,
            flags: None,
            file: "decode32.bin".into(),
            non_edge_records: non_edge_count,
            edge_records: n_edges as u64,
            kernel_ids: Vec::new(),
        },
        binding: None,
        bytes: blob,
    };

    let mut modules = HashMap::new();
    modules.insert("m0".to_string(), 1u64);
    let mut device_info = HashMap::new();
    device_info.insert("logits_dev".to_string(), (target_out, false));
    device_info.insert("other_dev".to_string(), (other_va, false));
    let build_ctx = ParallelGraphBuildContext {
        catalog: PreparedCatalog::from_parts(catalog, modules, &[], &[], &[0; 18]),
        device_info,
        graph_flags: HashMap::new(),
        engram_ready_graphs: HashSet::new(),
        engram_ready_events: HashSet::new(),
        engram_ready_handles: HashMap::new(),
        logits_gather: Some(PreparedLogitsGather {
            buffers: logits_gather::Buffers {
                target: logits_gather::Buffer::new(
                    [
                        0x10_0000_0000,
                        0x20_0000_0000,
                        0x30_0000_0000,
                        0x40_0000_0000,
                    ],
                    0,
                    logits_gather::MAX_BYTES,
                ),
                draft: None,
                repeat: None,
            },
            kernels: Some(PreparedGatherKernels {
                dst: 901u64,
                dst_widths: Arc::from([8usize, 8, 4, 4, 4]),
                rendezvous: 902u64,
                rendezvous_widths: Arc::from([8usize, 8, 8, 8, 4]),
            }),
            kernels_unloaded: false,
            devices: vec![
                ("logits_dev".to_string(), target_out),
                ("other_dev".to_string(), other_va),
            ],
        }),
        launch_flags_receipt: "current",
        shadow_probe: None,
        default_instantiate_flags: 0,
    };
    let backend = ChecksumBackend::new(funcs);

    // Warmup once so PreparedCatalog caches are populated before parity check.
    {
        let lg = lower_plan.lower_compact(&rg).unwrap();
        let _ = build_compact_graph_artifact_with_backend(
            &build_ctx, &backend, &lg.graph, "decode32", false, false,
        )
        .unwrap_or_else(|e| panic!("warm: {}", e.error));
        let _ = backend.take_checksum();
    }

    // Exact parity verification: old (`to_graph` + full build) vs new (direct compact).
    let old_lg = lower_plan.lower_compact(&rg).unwrap();
    let old_full = old_lg.graph.to_graph();
    let old_tpl = build_graph_artifact_with_backend(
        &build_ctx, &backend, &old_full, "decode32", false, false,
    )
    .unwrap_or_else(|e| panic!("old build: {}", e.error));
    let old_ck = backend.take_checksum();
    drop(old_full);
    drop(old_lg);

    let new_lg = lower_plan.lower_compact(&rg).unwrap();
    let new_tpl = build_compact_graph_artifact_with_backend(
        &build_ctx,
        &backend,
        &new_lg.graph,
        "decode32",
        false,
        false,
    )
    .unwrap_or_else(|e| panic!("new build: {}", e.error));
    let new_ck = backend.take_checksum();
    assert_eq!(new_tpl.logs.gather_route, Some(GatherRoute::Fast));
    assert_eq!(new_tpl.logs.gather_claims, old_tpl.logs.gather_claims);
    assert_eq!(new_tpl.counts, old_tpl.counts);
    assert_eq!(new_ck, old_ck, "decode32 checksum mismatch");
    drop(new_lg);

    // 5-round interleaved A/B:
    // - Old (`upstream/main`): `lower_compact` -> `to_graph()` -> `build_graph_artifact_with_backend`
    // - New (direct compact):  `lower_compact` -> `build_compact_graph_artifact_with_backend`
    let mut s_old_build_ms = Vec::new();
    let mut s_new_build_ms = Vec::new();
    let mut s_old_total_ms = Vec::new();
    let mut s_new_total_ms = Vec::new();
    for round in 0..5 {
        let run_old = || {
            let t0 = Instant::now();
            let lg = lower_plan.lower_compact(&rg).unwrap();
            let t_b0 = Instant::now();
            let full = lg.graph.to_graph();
            let _ = build_graph_artifact_with_backend(
                &build_ctx, &backend, &full, "decode32", false, false,
            )
            .unwrap_or_else(|e| panic!("old: {}", e.error));
            drop(full);
            let tb = t_b0.elapsed().as_secs_f64() * 1e3;
            drop(lg);
            assert_eq!(backend.take_checksum(), old_ck);
            (tb, t0.elapsed().as_secs_f64() * 1e3)
        };
        let run_new = || {
            let t0 = Instant::now();
            let lg = lower_plan.lower_compact(&rg).unwrap();
            let t_b0 = Instant::now();
            let _ = build_compact_graph_artifact_with_backend(
                &build_ctx, &backend, &lg.graph, "decode32", false, false,
            )
            .unwrap_or_else(|e| panic!("new: {}", e.error));
            let tb = t_b0.elapsed().as_secs_f64() * 1e3;
            drop(lg);
            assert_eq!(backend.take_checksum(), old_ck);
            (tb, t0.elapsed().as_secs_f64() * 1e3)
        };
        let ((ob, ot), (nb, nt)) = if round % 2 == 0 {
            (run_old(), run_new())
        } else {
            let n = run_new();
            let o = run_old();
            (o, n)
        };
        s_old_build_ms.push(ob);
        s_new_build_ms.push(nb);
        s_old_total_ms.push(ot);
        s_new_total_ms.push(nt);
    }
    s_old_build_ms.sort_by(f64::total_cmp);
    s_new_build_ms.sort_by(f64::total_cmp);
    s_old_total_ms.sort_by(f64::total_cmp);
    s_new_total_ms.sort_by(f64::total_cmp);
    eprintln!(
        "TP4 decode32 select+build+drop (5 rounds): old(to_graph+full) median={:.2}ms vs new(direct compact) median={:.2}ms ({:.2}x)",
        s_old_build_ms[2],
        s_new_build_ms[2],
        s_old_build_ms[2] / s_new_build_ms[2]
    );
    eprintln!(
        "TP4 decode32 lower+select+build+drop (5 rounds): old median={:.2}ms vs new median={:.2}ms ({:.2}x)",
        s_old_total_ms[2],
        s_new_total_ms[2],
        s_old_total_ms[2] / s_new_total_ms[2]
    );

    let mut p_old_ms = Vec::new();
    let mut p_new_ms = Vec::new();
    for round in 0..5 {
        let run_old_4w = || {
            let t0 = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    sc.spawn(|| {
                        let lg = lower_plan.lower_compact(&rg).unwrap();
                        let full = lg.graph.to_graph();
                        let _ = build_graph_artifact_with_backend(
                            &build_ctx, &backend, &full, "decode32", false, false,
                        )
                        .unwrap_or_else(|e| panic!("old 4w: {}", e.error));
                        drop(full);
                        drop(lg);
                    });
                }
            });
            let _ = backend.take_checksum();
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_new_4w = || {
            let t0 = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    sc.spawn(|| {
                        let lg = lower_plan.lower_compact(&rg).unwrap();
                        let _ = build_compact_graph_artifact_with_backend(
                            &build_ctx, &backend, &lg.graph, "decode32", false, false,
                        )
                        .unwrap_or_else(|e| panic!("new 4w: {}", e.error));
                        drop(lg);
                    });
                }
            });
            let _ = backend.take_checksum();
            t0.elapsed().as_secs_f64() * 1e3
        };
        let (o, n) = if round % 2 == 0 {
            (run_old_4w(), run_new_4w())
        } else {
            let n = run_new_4w();
            let o = run_old_4w();
            (o, n)
        };
        p_old_ms.push(o);
        p_new_ms.push(n);
    }
    p_old_ms.sort_by(f64::total_cmp);
    p_new_ms.sort_by(f64::total_cmp);
    eprintln!(
        "TP4 decode32 4-rank concurrent boot-stream (4 graphs, 5 rounds): old median={:.2}ms vs new median={:.2}ms ({:.2}x)",
        p_old_ms[2],
        p_new_ms[2],
        p_old_ms[2] / p_new_ms[2]
    );
}
