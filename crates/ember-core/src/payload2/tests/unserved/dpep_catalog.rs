//! C_rank=32 DP4-EP4, `--mtp-only --mtp-draft-tokens 7 --split-speculative off
//! --prefill-chunk-size 4096 --packed-prefill --speculative-graph-budget 32`.
//! ember#998 c96520/c96546/c97124 give the census and ten packed prefill shapes. The
//! geometry and mode fields below follow deepseek41/bootstrap.py at recipes
//! 4c2cb9e5e321 and GraphSignature/export at runtime 307e6951. This reconstructs
//! descriptor geometry, not captured executables, timings or upload bindings.
use super::*;

fn signed_catalog() -> (PathBuf, Payload2) {
    let gzip = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/equiv/fixtures/dpep-c32-catalog.safetensors.gz"
    ));
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(&gzip[..])
        .read_to_end(&mut bytes)
        .unwrap();
    let (dir, path) = write(&bytes);
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    (dir, Payload2::open(&path, &layout, &mut file).unwrap())
}

#[test]
fn dpep_c32_packed_prefill_catalog() {
    let mut rows = Vec::new();

    let mut add = |name: String, kind: &str, op, batch, tokens, packed, drafts: Option<u64>| {
        rows.push((name, kind.to_owned(), op, batch, tokens, packed, drafts));
    };
    let prefill = [
        ("prefill", 4),
        ("terminal_prefill", crate::contract::TERMINAL_PREFILL),
    ];
    for t in [128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096] {
        for (kind, op) in prefill {
            if t != 128 || kind == "prefill" {
                add(format!("{kind}{t}"), kind, op, 1, t, 0, None);
            }
        }
    }
    for (b, t) in [
        (4, 512),
        (4, 1024),
        (8, 1024),
        (4, 2048),
        (8, 2048),
        (16, 2048),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (32, 4096),
    ] {
        for ((kind, op), prefix) in prefill
            .into_iter()
            .zip(["packed_prefill", "terminal_packed_prefill"])
        {
            add(format!("{prefix}{b}x{t}"), kind, op, b, t, t, None);
        }
    }
    for b in [1, 2, 4, 6, 8, 12, 16, 24, 32] {
        add(
            format!("speculative{b}x1"),
            "speculative",
            8,
            b,
            1,
            b,
            Some(0),
        );
        for (kind, op) in [("init", 1), ("restore", 2), ("snapshot", 3), ("resume", 6)] {
            add(format!("{kind}{b}"), kind, op, b, 1, 0, None);
        }
    }
    // ignition/components/capacity.py: packed_speculative_shapes(32, 8, 128, 32).
    // Width stays 8 even when _packed_proposal_depth gives the graph fewer drafts.
    let packed_budgets: &[(u64, &[u64])] = &[
        (1, &[2, 4, 8]),
        (2, &[3, 7, 16]),
        (4, &[5, 13, 32]),
        (6, &[7, 18, 29, 48]),
        (8, &[9, 24, 64]),
        (12, &[13, 21, 35, 58, 96]),
        (16, &[17, 28, 47, 78, 128]),
        (24, &[25, 57, 128]),
        (32, &[33, 65, 128]),
    ];
    for &(b, budgets) in packed_budgets {
        for &p in budgets {
            let d = (p - 1).min(7);
            add(
                format!("packed-speculative{b}x8-drafts{d}-tokens{p}"),
                "speculative",
                8,
                b,
                8,
                p,
                Some(d),
            );
        }
    }
    for patches in [576, 1152, 2304, 4608, 9216] {
        add(format!("vision{patches}"), "vision", 7, 1, patches, 0, None);
    }

    assert_eq!(rows.len(), 121);
    let (dir, p2) = signed_catalog();
    assert_eq!(p2.authenticate(&tp2_key()).unwrap(), 6);
    assert!(p2.parallelism.is_dp_ep());
    assert_eq!(p2.world(), 4);
    p2.preflight().unwrap();
    let model = p2.model_contract().unwrap();
    assert_eq!(model.vision.max_images, 4);
    assert_eq!(model.vision.patch_capacities, [576, 1152, 2304, 4608, 9216]);
    for graph in model.graphs.iter().filter(|g| g.kind == 8) {
        assert_eq!(graph.inputs.len(), 8, "{}", graph.name);
        let shape = crate::mtp::SpecGraph::from_name(&graph.name).unwrap();
        assert_eq!(
            graph.state_rows_per_request, shape.width as u64,
            "{}",
            graph.name
        );
        assert_eq!(
            graph
                .inputs
                .iter()
                .any(|input| input.is_speculative_prefix_limit()),
            shape.drafts != 0,
            "{}",
            graph.name
        );
    }
    let ops: BTreeMap<_, _> = model
        .graphs
        .iter()
        .map(|row| (row.name.as_str(), row.kind))
        .collect();
    assert_eq!(ops.len(), rows.len());
    let names: Vec<_> = rows.iter().map(|row| row.0.as_str()).collect();
    let mut resource_ids = std::collections::BTreeSet::new();
    for rank in 0..4 {
        p2.preflight_for_rank(rank).unwrap();
        let view = p2.rank_view(rank).unwrap();
        let layout = view.directory.scheduler.as_ref().unwrap();
        assert_eq!((layout.concurrency, layout.graphs.len()), (32, rows.len()));
        assert_eq!(view.graphs.len(), rows.len());
        assert!(unserved_graphs(&view.directory, &p2.contract).is_empty());
        let execution: BTreeMap<_, _> = layout
            .graphs
            .iter()
            .map(|row| (row.name.as_str(), row))
            .collect();
        let decoded = p2.read_rank_graphs_direct(rank, &names, 1).unwrap();
        assert_eq!(decoded.len(), rows.len());
        for ((name, kind, op, b, t, p, drafts), blob) in rows.iter().zip(decoded) {
            let blob = blob.unwrap().unwrap();
            assert_eq!((blob.rank, &blob.name), (rank as usize, name));
            // The test carrier aliases one tiny synthetic resource per rank,
            // not the forthcoming export's graphs or their decoded lengths.
            let file = view.directory.file(&blob.row.file).unwrap();
            assert_eq!(blob.bytes.len() as u64, file.size);
            let binding = blob.binding.unwrap();
            resource_ids.insert(binding.resource_id);
            let shape = (kind, *b, *t, *p);
            assert_eq!(
                (
                    &binding.kind,
                    binding.batch_capacity,
                    binding.token_capacity,
                    binding.packed_token_capacity
                ),
                shape,
                "rank {rank}: {name} executable binding"
            );
            let exec = execution[name.as_str()];
            assert_eq!(
                (
                    &exec.kind,
                    exec.batch_capacity,
                    exec.token_capacity,
                    exec.packed_token_capacity
                ),
                shape,
                "rank {rank}: {name} execution descriptor"
            );
            assert_eq!(
                (exec.draft_tokens, exec.verify_tokens, exec.confidence_width),
                (*drafts, drafts.map(|_| *t), drafts.unwrap_or(0))
            );
            assert_eq!(ops[name.as_str()], *op);
        }
    }
    assert_eq!(
        resource_ids.len(),
        4,
        "did a rank fall back to rank 0's resource?"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dpep_c32_rank_three_cannot_borrow_rank_zero_completion_width() {
    let (dir, mut p2) = signed_catalog();
    p2.rank_views[3]
        .body
        .execution
        .as_mut()
        .unwrap()
        .completion_token_capacity = 4;
    let err = validation::validate_rank_view(&p2, &p2.rank_views[3]).unwrap_err();
    assert!(
        err.to_string()
            .contains("rank 3 declares completion_token_capacity 4; rank 0 declares 8"),
        "{err}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn stream_graphs_direct_preserves_order_isolates_errors_bounds_inflight_and_cancels() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let (dir, p2) = signed_catalog();
    assert_eq!(p2.authenticate(&tp2_key()).unwrap(), 6);
    p2.preflight().unwrap();
    p2.preflight_for_rank(2).unwrap();

    let view = p2.rank_view(2).unwrap();
    let mut names: Vec<String> = view
        .directory
        .graphs
        .iter()
        .map(|g| g.name.clone())
        .collect();
    assert_eq!(names.len(), 121);
    names.insert(3, "missing-stream-graph".to_string());
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();

    // Reference output via `read_rank_graphs_direct`.
    let reference = p2.read_rank_graphs_direct(2, &name_refs, 2).unwrap();
    assert_eq!(reference.len(), name_refs.len());

    // 1. Streaming decode with 4 workers and bounded lookahead=8 matches
    //    `read_rank_graphs_direct` in exact order 0..N and isolates errors.
    let cancel = AtomicBool::new(false);
    let in_flight = AtomicUsize::new(0);
    let max_seen_inflight = AtomicUsize::new(0);
    type StreamItem = std::result::Result<Option<(String, Vec<u8>)>, String>;
    let mut got_indices = Vec::new();
    let mut got_items: Vec<StreamItem> = Vec::new();
    p2.stream_graphs_direct(
        Some(2),
        &name_refs,
        4,
        8,
        &cancel,
        |raw| {
            let cur = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            max_seen_inflight.fetch_max(cur, Ordering::AcqRel);
            match raw {
                DirectGraphRaw::Rank(rg) => Ok((rg.name, rg.bytes)),
                DirectGraphRaw::RankZero(_) => Err("unexpected rank-0 payload".into()),
            }
        },
        |idx, item, _wait| {
            if matches!(item, Ok(Some(_))) {
                in_flight.fetch_sub(1, Ordering::AcqRel);
            }
            got_indices.push(idx);
            got_items.push(item);
            true
        },
    )
    .unwrap();
    let expected_indices: Vec<usize> = (0..name_refs.len()).collect();
    assert_eq!(got_indices, expected_indices);
    assert!(
        max_seen_inflight.load(Ordering::Acquire) <= 12,
        "lookahead window exceeded bound: {}",
        max_seen_inflight.load(Ordering::Acquire)
    );
    for (i, (ref_item, stream_item)) in reference.iter().zip(&got_items).enumerate() {
        match (ref_item, stream_item) {
            (Ok(Some(rg)), Ok(Some((name, bytes)))) => {
                assert_eq!(name, &rg.name, "name mismatch at {i}");
                assert_eq!(bytes, &rg.bytes, "bytes mismatch at {i}");
            }
            (Err(e1), Err(e2)) => assert_eq!(e1.to_string(), *e2, "error mismatch at {i}"),
            other => panic!("unexpected parity mismatch at {i}: {other:?}"),
        }
    }

    // 2. Early consumer stop (`consume -> false`) halts cleanly after 5 items
    //    without blocking or processing the full catalog.
    let mut stopped_at = Vec::new();
    p2.stream_graphs_direct(
        Some(2),
        &name_refs,
        4,
        4,
        &cancel,
        |raw| match raw {
            DirectGraphRaw::Rank(rg) => Ok(rg.name),
            DirectGraphRaw::RankZero(_) => Err("unexpected rank-0".into()),
        },
        |idx, _item, _wait| {
            stopped_at.push(idx);
            idx < 4
        },
    )
    .unwrap();
    assert_eq!(stopped_at, vec![0, 1, 2, 3, 4]);

    // 3. Pre-cancelled stream delivers zero items immediately.
    cancel.store(true, Ordering::Release);
    let mut after_cancel = 0usize;
    p2.stream_graphs_direct(
        Some(2),
        &name_refs,
        4,
        8,
        &cancel,
        |raw| match raw {
            DirectGraphRaw::Rank(rg) => Ok(rg.name),
            DirectGraphRaw::RankZero(_) => Err("unexpected rank-0".into()),
        },
        |_idx, _item, _wait| {
            after_cancel += 1;
            true
        },
    )
    .unwrap();
    assert_eq!(after_cancel, 0);

    // 4. `stream_graphs_direct_indexed` passes exact `0..n` indices to workers
    //    and drops every unconsumed worker-built item before returning on early
    //    consumer stop (the invariant `OwnedPrebuiltGraph` relies on for
    //    zero-leak `CUgraph` cleanup).
    cancel.store(false, Ordering::Release);
    let created = std::sync::atomic::AtomicUsize::new(0);
    let dropped = std::sync::atomic::AtomicUsize::new(0);
    struct DropCounter<'a> {
        idx: usize,
        name: String,
        dropped: &'a std::sync::atomic::AtomicUsize,
    }
    impl Drop for DropCounter<'_> {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::AcqRel);
        }
    }
    let mut seen_pairs = Vec::new();
    let mut seen_errs = Vec::new();
    p2.stream_graphs_direct_indexed(
        Some(2),
        &name_refs,
        4,
        8,
        &cancel,
        |idx, raw| {
            created.fetch_add(1, Ordering::AcqRel);
            match raw {
                DirectGraphRaw::Rank(rg) => Ok(DropCounter {
                    idx,
                    name: rg.name,
                    dropped: &dropped,
                }),
                DirectGraphRaw::RankZero(_) => Err("unexpected rank-0".into()),
            }
        },
        |idx, item, _wait| {
            match item {
                Ok(Some(dc)) => {
                    assert_eq!(dc.idx, idx, "worker index must equal consumer index");
                    seen_pairs.push((idx, dc.name.clone()));
                }
                Err(_) => seen_errs.push(idx),
                Ok(None) => panic!("unexpected fallback at {idx}"),
            }
            idx < 4
        },
    )
    .unwrap();
    assert_eq!(seen_pairs.len(), 4);
    assert_eq!(seen_errs, vec![3]);
    assert!(created.load(Ordering::Acquire) >= 4);
    assert_eq!(
        dropped.load(Ordering::Acquire),
        created.load(Ordering::Acquire),
        "every worker-built item (consumed or prefetched ahead of stop) must drop before return"
    );

    std::fs::remove_dir_all(dir).unwrap();
}
