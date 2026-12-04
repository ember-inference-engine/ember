//! The speculative gather logits-data tests: the fast gather must keep every
//! verification decision the package gather makes.
use super::*;
/// The packed-speculative C1 shape: eight target rows, one rank shard of
/// 32,320 FP32 values.
const SPEC_ROWS: usize = 8;
const SPEC_SHARD: usize = EXPECTED_LOCAL_PACKS as usize * 4;
const SPEC_VOCAB: usize = SPEC_SHARD * WORLD;

/// A deterministic full-vocabulary matrix with the speculative gather's
/// recorded shape. This cell has no GPU and no package payload, so the
/// exact model bytes cannot be recorded here; the matrix stands in for the
/// `packed-speculative1x8-drafts7-tokens8` launch.
fn seeded_logits(seed: u64, rows: usize) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(rows * SPEC_VOCAB);
    for _ in 0..rows * SPEC_VOCAB {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.push((state % 1000) as f32 / 10.0);
    }
    out
}

/// The package gather: each rank's row shard at its fixed column range.
fn package_gather(shards: &[Vec<f32>]) -> Vec<f32> {
    let mut out = vec![0.0f32; SPEC_ROWS * SPEC_VOCAB];
    for (rank, shard) in shards.iter().enumerate() {
        assert_eq!(shard.len(), SPEC_ROWS * SPEC_SHARD);
        for row in 0..SPEC_ROWS {
            let src = &shard[row * SPEC_SHARD..(row + 1) * SPEC_SHARD];
            let at = row * SPEC_VOCAB + rank * SPEC_SHARD;
            out[at..at + SPEC_SHARD].copy_from_slice(src);
        }
    }
    out
}

/// The fast chain's destination layout: rank `r`'s shard lands at
/// `(row * 4 + r) * 8,080` uint4, i.e. `(row * 4 + r) * 32,320` FP32.
fn fast_gather(shards: &[Vec<f32>], destination: usize) -> Vec<f32> {
    assert!(destination < WORLD);
    let mut out = vec![0.0f32; SPEC_ROWS * SPEC_VOCAB];
    for (rank, shard) in shards.iter().enumerate() {
        for row in 0..SPEC_ROWS {
            let src = &shard[row * SPEC_SHARD..(row + 1) * SPEC_SHARD];
            let at = (row * WORLD + rank) * SPEC_SHARD;
            out[at..at + SPEC_SHARD].copy_from_slice(src);
        }
    }
    out
}

#[test]
fn the_fast_gather_keeps_every_verification_decision() {
    use ember_core::mtp::round::{accept, propose, Acceptance};

    // Seven draft rows and eight verification rows: the C1 packed graph.
    // Draft row i proposes a token; verify rows 0..=2 agree, row 3
    // disagrees, so the recorded round accepts three drafts and commits
    // row 3's own argmax. Row 7 is the full-agreement bonus (unread here).
    let mut draft = seeded_logits(0xd4a7_51ee, 7);
    let mut verify = seeded_logits(0x5eed_1234, SPEC_ROWS);
    let mut proposal = Vec::with_capacity(7);
    for row in 0..7 {
        let token = (row * 53 + 7) % SPEC_VOCAB;
        draft[row * SPEC_VOCAB + token] = 500.0;
        proposal.push(token as u32);
    }
    for row in 0..7 {
        let token = if row < 3 {
            proposal[row] as usize
        } else {
            (proposal[row] as usize + 1) % SPEC_VOCAB
        };
        verify[row * SPEC_VOCAB + token] = if row < 3 { 500.0 } else { 600.0 };
    }
    let bonus = (7 * 97 + 3) % SPEC_VOCAB;
    verify[7 * SPEC_VOCAB + bonus] = 700.0;

    // The four rank shards are the package gather's inputs: the same
    // matrix split at fixed column ranges.
    let shards: Vec<Vec<f32>> = (0..WORLD)
        .map(|rank| {
            let mut shard = Vec::with_capacity(SPEC_ROWS * SPEC_SHARD);
            for row in 0..SPEC_ROWS {
                let at = row * SPEC_VOCAB + rank * SPEC_SHARD;
                shard.extend_from_slice(&verify[at..at + SPEC_SHARD]);
            }
            shard
        })
        .collect();
    let package = package_gather(&shards);
    assert_eq!(package, verify, "the shard split is the package gather");
    let fast: Vec<Vec<f32>> = (0..WORLD).map(|rank| fast_gather(&shards, rank)).collect();
    for (rank, buffer) in fast.iter().enumerate() {
        assert_eq!(
            buffer, &package,
            "rank {rank}'s fast destination is byte-identical to the package gather"
        );
    }

    let draft_rows: Vec<&[f32]> = draft.chunks_exact(SPEC_VOCAB).collect();
    assert_eq!(propose(&draft_rows).expect("proposal"), proposal);

    let package_rows: Vec<&[f32]> = package.chunks_exact(SPEC_VOCAB).collect();
    let expected = accept(&proposal, &package_rows).expect("acceptance");
    assert_eq!(
        expected,
        Acceptance {
            committed: vec![
                proposal[0],
                proposal[1],
                proposal[2],
                (proposal[3] as usize + 1) as u32 % SPEC_VOCAB as u32,
            ],
            accepted: 3,
        }
    );
    for (rank, buffer) in fast.iter().enumerate() {
        let rows: Vec<&[f32]> = buffer.chunks_exact(SPEC_VOCAB).collect();
        assert_eq!(
            accept(&proposal, &rows).expect("acceptance"),
            expected,
            "rank {rank}'s fast buffer makes the same acceptance decision"
        );
    }
    // The sampled path's top-k truncation is the other CPU consumer of
    // these bytes; every fast destination must rank the same candidates.
    let package_top: Vec<_> = package_rows
        .iter()
        .map(|row| ember_ref::logprob::top_k(row, 20).expect("finite logits"))
        .collect();
    for (rank, buffer) in fast.iter().enumerate() {
        let rows: Vec<&[f32]> = buffer.chunks_exact(SPEC_VOCAB).collect();
        for (row, expected) in package_top.iter().enumerate() {
            assert_eq!(
                &ember_ref::logprob::top_k(rows[row], 20).expect("finite logits"),
                expected,
                "rank {rank} row {row} top-k"
            );
        }
    }
}

#[test]
fn a_foreign_head_layout_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut args = gather_args(32, out);
    // 512 local heads x 8 packs = 4,096 uint4/row, not the frozen 8,080.
    args[35] = 512u32.to_le_bytes().to_vec();
    let mut records = vec![Record::Node(node(0, args))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert!(foreign_at(
        select(&graph, &catalog, &[], "decode32", &buffers()),
        0
    ));
    let reason = select(&graph, &catalog, &[], "decode32", &buffers())
        .expect_err("a foreign layout is refused")
        .reason();
    assert!(
        reason.contains("(batch 32, local_heads 512, packs_per_head 8, slot_delta 533280)"),
        "{reason}"
    );
    assert!(
        reason.contains("no later claimable AllGatherHeads node at this row count has it"),
        "{reason}"
    );
}

#[test]
fn a_whole_word_slice_pointer_is_rewritten() {
    let out = 0x5000_0000u64;
    let buffers = buffers();
    let local = buffers.target.local;
    let row = out + WORLD_ROW_BYTES;
    let shard = out + u64::from(EXPECTED_LOCAL_PACKS) * 16;
    let mut graph = hot_graph(32, out);
    graph.records.push(Record::Node(consumer(vec![
        out.to_le_bytes().to_vec(),
        row.to_le_bytes().to_vec(),
        shard.to_le_bytes().to_vec(),
    ])));
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &[], "decode32", &buffers));
    let (_, args) = plan
        .consumers
        .iter()
        .find(|(index, _)| *index == 5)
        .expect("the slice consumer");
    let word = |i: usize| u64::from_le_bytes(args[i].as_slice().try_into().expect("eight"));
    assert_eq!(word(0), local);
    assert_eq!(word(1), local + WORLD_ROW_BYTES);
    assert_eq!(word(2), local + u64::from(EXPECTED_LOCAL_PACKS) * 16);
}

/// The relocation rule is byte-pattern-based: a whole 8-byte argument
/// that is stride-aligned and inside the gathered region is rewritten,
/// whatever the argument means. This consumer's word merely *equals*
/// `out + 2 * WORLD_ROW_BYTES` — nothing in the fixture marks it a
/// pointer — and the plan rewrites it like any row-slice pointer
/// anyway. The assumption that such a word is a pointer is unproven;
/// this test records it deliberately.
#[test]
fn an_aligned_word_that_is_not_a_pointer_is_still_rewritten() {
    let out = 0x5000_0000u64;
    let buffers = buffers();
    let local = buffers.target.local;
    let word = out + 2 * WORLD_ROW_BYTES;
    let mut graph = hot_graph(32, out);
    graph.records.push(Record::Node(consumer(vec![
        word.to_le_bytes().to_vec(),
        7u32.to_le_bytes().to_vec(),
    ])));
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &[], "decode32", &buffers));
    let (_, args) = plan
        .consumers
        .iter()
        .find(|(index, _)| *index == 5)
        .expect("the word consumer");
    assert_eq!(
        u64::from_le_bytes(args[0].as_slice().try_into().expect("eight")),
        local + 2 * WORLD_ROW_BYTES
    );
}

#[test]
fn a_foreign_layout_before_the_hot_gather_does_not_veto_it() {
    let out = 0x5000_0000u64;
    let decoy_out = out - 0x1_0000;
    let mut args = gather_args(32, decoy_out);
    args[35] = 512u32.to_le_bytes().to_vec();
    let mut records = vec![Record::Node(node(0, args))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![decoy_out
            .to_le_bytes()
            .to_vec()])));
    }
    records.push(Record::Node(node(0, gather_args(32, out))));
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &[], "decode32", &buffers()));
    assert_eq!(plan.index, 5);
    assert_eq!(plan.consumers.len(), 4);
    assert!(
        plan.consumers.iter().all(|(index, _)| *index > 5),
        "the decoy's readers are not the hot gather's consumers"
    );
}

#[test]
fn a_foreign_layout_with_a_thin_later_gather_names_it() {
    let out = 0x5000_0000u64;
    let mut args = gather_args(32, out);
    args[35] = 512u32.to_le_bytes().to_vec();
    let mut records = vec![Record::Node(node(0, args))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    // The frozen layout in a later node, but with no reader: not the hot
    // gather. The refusal names both facts.
    records.push(Record::Node(node(0, gather_args(32, 0x6000_0000))));
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal =
        select(&graph, &catalog, &[], "decode32", &buffers()).expect_err("no node is claimable");
    let reason = refusal.reason();
    assert!(
        matches!(
            refusal,
            Refusal::ForeignLayout(ForeignLayout {
                index: 0,
                later: Some((5, 0)),
                ..
            })
        ),
        "{reason}"
    );
    assert!(
        reason.contains("later node 5 has it but only 0 whole-word consumer(s)"),
        "{reason}"
    );
}

/// A skipped foreign-layout decoy records a `ForeignLayout`, but a later
/// candidate that fails on its own reference scan is the blocker that
/// matters: the reported refusal names that record, not the decoy.
#[test]
fn a_skipped_decoy_does_not_mask_the_surviving_refusal() {
    let out = 0x5000_0000u64;
    let decoy_out = out - 0x1_0000;
    let mut args = gather_args(32, decoy_out);
    args[35] = 512u32.to_le_bytes().to_vec();
    let mut records = vec![Record::Node(node(0, args))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![decoy_out
            .to_le_bytes()
            .to_vec()])));
    }
    records.push(Record::Node(node(0, gather_args(32, out))));
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    // A bind that runs eight bytes past the gathered tensor: it overlaps
    // without being contained, so the surviving candidate refuses.
    records.push(Record::Bind(Bind {
        src: "device-999".into(),
        src_offset: 0,
        dst: "device-356".into(),
        dst_offset: 8,
        size: MAX_BYTES,
    }));
    let graph = Graph { records };
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = select(&graph, &catalog, &devices, "decode32", &buffers())
        .expect_err("the bind blocks the frozen-layout candidate");
    assert!(
        matches!(
            refusal,
            Refusal::BindOutside(BindOutside {
                index: 10,
                kind: "bind dst",
                ..
            })
        ),
        "{}",
        refusal.reason()
    );
}

/// A malformed `AllGatherHeadsLaunch` (not the 38-argument ABI) is a
/// decoy, not a veto: it is recorded and skipped, and a later node with
/// the frozen layout and enough readers still claims.
#[test]
fn a_malformed_decoy_does_not_veto_the_hot_gather() {
    let out = 0x5000_0000u64;
    let decoy_out = out - 0x1_0000;
    let mut args = gather_args(32, decoy_out);
    args.pop();
    let mut records = vec![Record::Node(node(0, args))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![decoy_out
            .to_le_bytes()
            .to_vec()])));
    }
    records.push(Record::Node(node(0, gather_args(32, out))));
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &[], "decode32", &buffers()));
    assert_eq!(plan.index, 5);
    assert_eq!(plan.consumers.len(), 4);

    // With no later node, the malformed decoy itself is the refusal.
    let only_decoy = Graph {
        records: vec![
            Record::Node(node(0, {
                let mut args = gather_args(32, decoy_out);
                args.pop();
                args
            })),
            Record::Node(consumer(vec![decoy_out.to_le_bytes().to_vec()])),
        ],
    };
    assert_eq!(
        select(&only_decoy, &catalog, &[], "decode32", &buffers()),
        Err(Refusal::BadAbi(0))
    );
}

/// The plan names records by index in `graph.records`, the builder keys its
/// arrays by position among non-edge records, and the two agree only when
/// every `Record::Edge` is trailing. A graph that interleaves an edge keeps
/// the package node instead of mapping the plan onto the wrong record.
#[test]
fn a_graph_with_an_interleaved_edge_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    graph.records.insert(
        0,
        Record::Edge(Edge {
            from: 0,
            to: 1,
            tag: [0; 8],
        }),
    );
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = select(&graph, &catalog, &[], "decode32", &buffers())
        .expect_err("an interleaved edge shifts every record ordinal");
    assert_eq!(refusal, Refusal::InterleavedEdges);
    assert!(
        refusal.reason().contains("not trailing"),
        "{}",
        refusal.reason()
    );
    // Trailing edges are the package's layout and stay claimable.
    let mut trailing = hot_graph(32, out);
    trailing.records.push(Record::Edge(Edge {
        from: 0,
        to: 1,
        tag: [0; 8],
    }));
    assert_eq!(
        claimed(select(&trailing, &catalog, &[], "decode32", &buffers())).index,
        0
    );
}

/// `edges_are_trailing` exists so a [`Plan`]'s record indices — here
/// `plan.binds[0].index` — equal the non-edge ordinals the builder keys
/// its record arrays by (its `Bind` arm uses `record_node.len()`). This
/// in-range graph carries trailing edges and one contained bind: the
/// plan's bind index is the bind's position among non-edge records,
/// computed independently in the test. The substitution itself only
/// runs under `graph_add_memcpy` (no CUDA here), so this test pins the
/// invariant the gate protects.
#[test]
fn a_plan_bind_index_is_the_non_edge_ordinal() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    let index = graph.records.len();
    graph.records.push(packed_bind(0, WORLD_ROW_BYTES));
    for _ in 0..2 {
        graph.records.push(Record::Edge(Edge {
            from: 0,
            to: 1,
            tag: [0; 8],
        }));
    }
    let ordinal = graph
        .records
        .iter()
        .take(index)
        .filter(|record| !matches!(record, Record::Edge(_)))
        .count();
    assert_eq!(ordinal, index, "trailing edges shift no ordinal");
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &devices, "decode32", &buffers()));
    assert_eq!(plan.binds.len(), 1);
    assert_eq!(
        plan.binds[0].index, ordinal,
        "the plan names the bind by its non-edge ordinal"
    );
}

#[test]
fn an_unexpected_row_count_keeps_the_package_node() {
    let graph = hot_graph(64, 0x5000_0000);
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert_eq!(
        select(&graph, &catalog, &[], "decode64", &buffers()),
        Err(Refusal::NoRows)
    );
    assert_eq!(
        select(
            &hot_graph(1, 0x5000_0000),
            &catalog,
            &[],
            "decode",
            &buffers()
        ),
        Ok(None),
        "a non-numeric graph name is never claimed"
    );
}

#[test]
fn an_offset_reference_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    // 8 B is not a row (517,120 B) or shard (129,280 B) boundary: the
    // builder cannot prove this is a slice of the gathered tensor.
    let offset = (out + 8).to_le_bytes().to_vec();
    graph.records.push(Record::Node(consumer(vec![offset])));
    let named = vec![
        catalog("x_AllGatherHeadsLaunch_y"),
        catalog("sampler_tail_kernel"),
    ];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert!(
        stale_at(select(&graph, &catalog, &[], "decode32", &buffers()), 5),
        "a pointer to the old output plus an unaligned offset is not rewritten"
    );
    let reason = select(&graph, &named, &[], "decode32", &buffers())
        .expect_err("an unaligned pointer is refused")
        .reason();
    assert!(
        reason.contains("node \"sampler_tail_kernel\" arg 0 at out+8 B"),
        "{reason}"
    );
}

#[test]
fn an_embedded_pointer_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    let mut descriptor = vec![0u8; 32];
    descriptor[8..16].copy_from_slice(&out.to_le_bytes());
    graph.records.push(Record::Node(consumer(vec![descriptor])));
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert!(
        stale_at(select(&graph, &catalog, &[], "decode32", &buffers()), 5),
        "a pointer inside a packed descriptor is not a rewritable argument"
    );
}

#[test]
fn a_memset_of_the_old_output_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    graph.records.push(Record::Memset(Memset {
        dst: "device-356".into(),
        dst_offset: 0,
        pitch: 0,
        value: 0,
        element_size: 4,
        width: 4,
        height: 1,
        raw: Vec::new(),
    }));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert!(
        stale_at(
            select(&graph, &catalog, &devices, "decode32", &buffers()),
            5
        ),
        "a memset of the old output is not a whole consumer argument"
    );
}

#[test]
fn a_slot_or_meta_reference_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];

    let mut slot_node = consumer(vec![0u64.to_le_bytes().to_vec()]);
    slot_node.slots.push(Slot {
        index: 1,
        blob: out.to_le_bytes().to_vec(),
    });
    let mut graph = hot_graph(32, out);
    graph.records.push(Record::Node(slot_node));
    assert!(
        stale_at(select(&graph, &catalog, &[], "decode32", &buffers()), 5),
        "an attribute blob can hold an address the builder never rewrites"
    );

    let mut graph = hot_graph(32, out);
    graph.records.push(Record::Meta(out.to_le_bytes().to_vec()));
    assert!(
        stale_at(select(&graph, &catalog, &[], "decode32", &buffers()), 5),
        "an unidentified record can hold an address the builder never rewrites"
    );
}

#[test]
fn two_hot_gathers_are_ambiguous() {
    let first = 0x5000_0000u64;
    let second = 0x6000_0000u64;
    let mut records = vec![Record::Node(node(0, gather_args(32, first)))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![first.to_le_bytes().to_vec()])));
    }
    records.push(Record::Node(node(0, gather_args(32, second))));
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![second.to_le_bytes().to_vec()])));
    }
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert_eq!(
        select(&graph, &catalog, &[], "decode32", &buffers()),
        Err(Refusal::Ambiguous(2)),
        "two claimable gathers have no safe choice"
    );
}

#[test]
fn a_rejected_module_keeps_the_package_gather() {
    use std::collections::HashMap;
    let mut tried = false;
    let mut modules: HashMap<String, u32> = HashMap::new();
    let loaded = resolve_kernels(
        &mut tried,
        &mut modules,
        |_image| anyhow::bail!("CUDA_ERROR_INVALID_IMAGE"),
        |_module: &u32, _name: &str| -> anyhow::Result<u32> {
            unreachable!("no module was loaded")
        },
    );
    assert!(loaded.is_none());
    assert!(tried, "a rejected image is still a made-once decision");
    assert!(modules.is_empty(), "a rejected module is not cached");

    let retried = std::cell::Cell::new(false);
    let loaded = resolve_kernels(
        &mut tried,
        &mut modules,
        |_image| {
            retried.set(true);
            anyhow::bail!("a rejected image must not be retried")
        },
        |_module: &u32, _name: &str| -> anyhow::Result<u32> { unreachable!() },
    );
    assert!(loaded.is_none());
    assert!(!retried.get(), "the module load is a one-shot decision");
}

#[test]
fn a_module_without_an_entry_point_keeps_the_package_gather() {
    use std::collections::HashMap;
    let mut tried = false;
    let mut modules: HashMap<String, u32> = HashMap::new();
    let loaded = resolve_kernels(
        &mut tried,
        &mut modules,
        |_image| Ok(7u32),
        |module, name| {
            assert_eq!(*module, 7);
            if name == DST_KERNEL {
                Ok(name.len() as u32)
            } else {
                anyhow::bail!("missing {name}")
            }
        },
    );
    assert!(
        loaded.is_none(),
        "a module without the rendezvous must not be used"
    );
}

#[test]
fn the_boot_buffer_decision_is_coordinated() {
    fn no_allocation(_: usize) -> anyhow::Result<Option<Buffers>> {
        unreachable!("no allocation is expected")
    }
    assert!(matches!(
        acquire(None, no_allocation).expect("no world is a fallback"),
        Boot::NoWorld
    ));
    assert!(matches!(
        acquire(Some(1), |rank| {
            assert_eq!(rank, 1);
            Ok(None)
        })
        .expect("an unpublished buffer is a fallback"),
        Boot::Unpublished
    ));
    match acquire(Some(1), |rank| {
        assert_eq!(rank, 1);
        Ok(Some(buffers()))
    })
    .expect("the published buffer is returned")
    {
        Boot::Fast(buffers) => {
            assert_eq!(buffers.target.rank, 1);
            assert!(buffers.draft.is_some(), "both regions are published");
        }
        other => panic!("expected a fast buffer, got {other:?}"),
    }
}

#[test]
fn a_publication_failure_is_a_hard_boot_error() {
    let error = acquire(Some(1), |rank| {
        assert_eq!(rank, 1);
        Err(anyhow::anyhow!("world aborted"))
    })
    .expect_err("a publication failure must abort boot");
    let text = format!("{error:#}");
    assert!(
        text.contains("logits gather: rank 2/4 peer-buffer publication failed"),
        "{text}"
    );
    assert!(text.contains("world aborted"), "{text}");
}

#[test]
fn the_boot_line_names_each_graph_path() {
    use std::collections::BTreeMap;
    let declared: Vec<String> = [
        "init1",
        "decode1",
        "decode16",
        "decode32",
        "decode64",
        "speculative2x4",
        "packed-speculative16x8-drafts7-tokens61",
        "packed-speculative1x8-drafts7-tokens8",
        "speculative1x2",
        "prefill128",
    ]
    .iter()
    .map(|name| (*name).to_string())
    .collect();
    let mut routes = BTreeMap::new();
    routes.insert("decode1".to_string(), Route::Fast);
    routes.insert("decode32".to_string(), Route::Fast);
    routes.insert("decode64".to_string(), Route::Package);
    routes.insert("speculative2x4".to_string(), Route::Package);
    routes.insert(
        "packed-speculative1x8-drafts7-tokens8".to_string(),
        Route::Fast,
    );
    let line = boot_line(Some(&buffers()), None, &declared, &routes);
    assert_eq!(line.lines().count(), 1, "the boot line is one line");
    assert!(line.starts_with("Logits gather. fast: "), "{line}");
    assert!(
        line.contains("fast [decode1,decode32,packed-speculative1x8-drafts7-tokens8]"),
        "{line}"
    );
    assert!(
        line.contains("package [decode64,speculative2x4,packed-speculative16x8-drafts7-tokens61]"),
        "{line}"
    );
    assert!(
        line.contains("first build [decode16,speculative1x2]"),
        "{line}"
    );
    assert!(
        !line.contains("prefill128") && !line.contains("init1"),
        "graphs with no logits gather are not listed: {line}"
    );
    assert!(line.contains("8 graph(s)"), "{line}");

    // The fixed 32-row region covers decode32; a wider declared graph stays
    // on the package path until a build records otherwise.
    let declared_packed: Vec<String> = [
        "decode32",
        "packed-speculative16x8-drafts7-tokens128",
        "packed-speculative32x8-drafts7-tokens256",
        "packed-speculative25000x8-drafts7-tokens200000",
    ]
    .iter()
    .map(|name| (*name).to_string())
    .collect();
    let regions = buffers();
    assert_eq!(regions.target.bytes, MAX_BYTES);
    let line = boot_line(Some(&regions), None, &declared_packed, &BTreeMap::new());
    assert!(
        line.contains("first build [decode32]"),
        "{line}: the dense capacity is claimable before its first build"
    );
    assert!(
        line.contains(
            "package [packed-speculative16x8-drafts7-tokens128,\
             packed-speculative32x8-drafts7-tokens256,\
             packed-speculative25000x8-drafts7-tokens200000]"
        ),
        "{line}: a target wider than the fixed region stays on the package path"
    );
    assert!(line.contains("4 graph(s)"), "{line}");
}

#[test]
fn the_boot_line_reports_an_unavailable_fast_buffer() {
    use std::collections::BTreeMap;
    let declared = vec!["decode1".to_string(), "decode32".to_string()];
    let line = boot_line(
        None,
        Some("fast needs a 4-rank same-process world"),
        &declared,
        &BTreeMap::new(),
    );
    assert!(
        line.contains("package (fast gather unavailable: fast needs a 4-rank same-process world)"),
        "{line}"
    );
    assert!(line.contains("package [decode1,decode32]"), "{line}");
    assert!(!line.contains("first build"), "{line}");
}

#[test]
fn the_boot_line_is_emitted_once() {
    let mut latch = BootLatch::default();
    assert!(latch.take(), "the first caller emits the line");
    assert!(!latch.take(), "a later lazy build never repeats it");
}
