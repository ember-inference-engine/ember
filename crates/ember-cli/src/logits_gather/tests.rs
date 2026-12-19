use super::*;
use ember_core::graph::{Bind, Edge, Memset, Slot};

fn catalog(function: &str) -> CatalogRow {
    CatalogRow {
        module: "module-153".into(),
        function: function.into(),
        kinds: vec![8; 38],
        attrs: Vec::new(),
    }
}

fn gather_args(batch: u32, out: u64) -> Vec<Vec<u8>> {
    gather_args_with(batch, out, 1010, 8, 533_280)
}

/// The 38-argument gather for an explicit shard layout. `slot_delta` is
/// carried only for the refusal text; the selector reads `batch` and
/// `local_heads * packs_per_head`.
fn gather_args_with(
    batch: u32,
    out: u64,
    local_heads: u32,
    packs_per_head: u32,
    slot_delta: u32,
) -> Vec<Vec<u8>> {
    let mut args = vec![0x1000u64.to_le_bytes().to_vec()];
    args.push(out.to_le_bytes().to_vec());
    for i in 0..16 {
        args.push((0x2000u64 + i as u64 * 0x10).to_le_bytes().to_vec());
    }
    for i in 0..16 {
        args.push((0x3000u64 + i as u64 * 0x10).to_le_bytes().to_vec());
    }
    args.push(batch.to_le_bytes().to_vec());
    args.push(local_heads.to_le_bytes().to_vec());
    args.push(packs_per_head.to_le_bytes().to_vec());
    args.push(slot_delta.to_le_bytes().to_vec());
    args
}

fn node(catalog: u64, args: Vec<Vec<u8>>) -> Node {
    Node {
        catalog,
        grid: [16, 1, 1],
        block: [512, 1, 1],
        shared: 0,
        args,
        slots: Vec::<Slot>::new(),
    }
}

fn consumer(args: Vec<Vec<u8>>) -> Node {
    Node {
        catalog: 1,
        grid: [32, 1, 1],
        block: [128, 1, 1],
        shared: 0,
        args,
        slots: Vec::new(),
    }
}

/// The target region's peers, with this rank at index 1.
fn buffer() -> Buffer {
    Buffer::new(
        [0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000],
        1,
        MAX_BYTES,
    )
}

/// The draft region's peers, deliberately disjoint from the target's.
fn draft_buffer() -> Buffer {
    Buffer::new(
        [0x7000_0000, 0x8000_0000, 0x9000_0000, 0xa000_0000],
        1,
        DRAFT_BYTES,
    )
}

/// Both regions a serving session publishes by default.
fn buffers() -> Buffers {
    Buffers {
        target: buffer(),
        draft: Some(draft_buffer()),
        repeat: None,
    }
}

/// The single plan a covered graph claims.
fn claimed(selection: Result<Option<Selection>, Refusal>) -> Plan {
    let mut selection = selection.expect("selection").expect("a covered graph");
    assert_eq!(selection.plans.len(), 1, "expected exactly one plan");
    selection.plans.remove(0)
}

#[test]
fn the_hot_gather_is_the_node_with_four_consumers() {
    // decode1 shape: hot and broadcast are both batch 1, grid 32 and
    // catalog 167; only the output and the consumer count differ.
    let hot_out = 0x5000_0000u64;
    let broadcast_out = 0x6000_0000u64;
    let mut records = vec![
        Record::Node(node(0, gather_args(1, hot_out))),
        Record::Node(consumer(vec![hot_out.to_le_bytes().to_vec()])),
        Record::Node(consumer(vec![hot_out.to_le_bytes().to_vec()])),
        Record::Node(consumer(vec![hot_out.to_le_bytes().to_vec()])),
        Record::Node(consumer(vec![hot_out.to_le_bytes().to_vec()])),
        Record::Node(node(0, gather_args(1, broadcast_out))),
        Record::Node(consumer(vec![broadcast_out.to_le_bytes().to_vec()])),
    ];
    records.push(Record::Meta(Vec::new()));
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y"), catalog("other")];
    let plan = claimed(select(&graph, &catalog, &[], "decode1", &buffers()));
    assert_eq!(plan.index, 0);
    assert_eq!(plan.rows, 1);
    assert_eq!(plan.local_packs, 8080);
    assert_eq!(plan.consumers.len(), 4);
    for (_, args) in &plan.consumers {
        assert_eq!(
            u64::from_le_bytes(args[0].as_slice().try_into().unwrap()),
            buffers().target.local
        );
    }
    // The broadcast node and its one consumer are untouched.
    assert!(!plan.consumers.iter().any(|(index, _)| *index >= 5));
}

#[test]
fn a_batch_mismatch_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let graph = Graph {
        records: vec![
            Record::Node(node(0, gather_args(1, out))),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
        ],
    };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert!(select(&graph, &catalog, &[], "decode8", &buffers())
        .expect("selection")
        .is_none());
}

#[test]
fn a_too_wide_shard_is_refused() {
    let out = 0x5000_0000u64;
    let mut args = gather_args(32, out);
    // local_heads 65,536 * 8 packs * 32 rows * 4 ranks * 16 B overflows.
    args[35] = 65_536u32.to_le_bytes().to_vec();
    let mut records = vec![Record::Node(node(0, args))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    let graph = Graph { records };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert_eq!(
        select(&graph, &catalog, &[], "decode32", &buffers()),
        Err(Refusal::BadAbi(0))
    );
}

#[test]
fn a_malformed_gather_is_refused_by_name() {
    let mut args = gather_args(32, 0x5000_0000);
    args.pop();
    let graph = Graph {
        records: vec![Record::Node(node(0, args))],
    };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert_eq!(
        select(&graph, &catalog, &[], "decode32", &buffers()),
        Err(Refusal::BadAbi(0))
    );
}

#[test]
fn the_destination_and_rendezvous_arguments_are_rank_local() {
    let plan = Plan {
        site: Site::Target,
        index: 0,
        src: 0x1_0000,
        local: 0x1234_0000,
        rows: 32,
        local_packs: 8080,
        rank: 1,
        verify: 0x1234_0000 + MAX_BYTES + SIGNAL_BYTES,
        destinations: [10, 20, 30, 40],
        signals: [110, 120, 130, 140],
        consumers: Vec::new(),
        binds: Vec::new(),
    };
    let dst = plan.dst_args(2);
    assert_eq!(dst.len(), 5);
    assert_eq!(
        u64::from_le_bytes(dst[1].as_slice().try_into().unwrap()),
        30
    );
    assert_eq!(
        u32::from_le_bytes(dst[2].as_slice().try_into().unwrap()),
        32
    );
    assert_eq!(
        u32::from_le_bytes(dst[3].as_slice().try_into().unwrap()),
        8080
    );
    assert_eq!(u32::from_le_bytes(dst[4].as_slice().try_into().unwrap()), 1);
    let rendezvous = plan.rendezvous_args();
    assert_eq!(rendezvous.len(), 5);
    assert_eq!(
        u64::from_le_bytes(rendezvous[3].as_slice().try_into().unwrap()),
        140
    );
}

fn hot_graph(rows: u32, out: u64) -> Graph {
    let mut records = vec![Record::Node(node(0, gather_args(rows, out)))];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    Graph { records }
}

/// The record a [`Refusal::StaleReference`] names.
fn stale_at(selection: Result<Option<Selection>, Refusal>, index: usize) -> bool {
    matches!(
        selection,
        Err(Refusal::StaleReference(StaleRef { index: at, .. })) if at == index
    )
}

/// The gather node a [`Refusal::ForeignLayout`] names.
fn foreign_at(selection: Result<Option<Selection>, Refusal>, index: usize) -> bool {
    matches!(
        selection,
        Err(Refusal::ForeignLayout(ForeignLayout { index: at, .. })) if at == index
    )
}

#[test]
fn eligible_graph_claims_only_with_a_published_buffer() {
    let graph = hot_graph(32, 0x5000_0000);
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert!(
        matches!(
            plan_for(Some(&buffers()), &graph, &catalog, &[], "decode32"),
            Ok(Some(_))
        ),
        "an eligible graph with a mapped buffer uses the fast chain"
    );
    assert_eq!(
        plan_for(None, &graph, &catalog, &[], "decode32"),
        Ok(None),
        "fast without a mapped buffer has nothing to write into"
    );
}

#[test]
fn the_gather_width_reads_dense_and_speculative_names() {
    assert_eq!(gather_width("decode1"), Some(1));
    assert_eq!(gather_width("decode32"), Some(32));
    assert_eq!(gather_width("speculative2x4"), Some(8));
    assert_eq!(gather_width("speculative2x4p6"), Some(6));
    assert_eq!(
        gather_width("packed-speculative1x8-drafts7-tokens8"),
        Some(8)
    );
    assert_eq!(
        gather_width("packed-speculative16x8-drafts7-tokens61"),
        Some(61)
    );
    for name in [
        "decode",
        "prefill64",
        "speculative",
        "packed-speculative2x4",
        "speculative0x4",
    ] {
        assert_eq!(gather_width(name), None, "{name}");
    }
}

#[test]
fn the_graph_name_declares_both_row_counts() {
    assert_eq!(gather_widths("decode8"), Some((8, None)));
    assert_eq!(
        gather_widths("packed-speculative1x8-drafts7-tokens8"),
        Some((8, Some(7)))
    );
    assert_eq!(gather_widths("speculative2x4"), Some((8, Some(3))));
    assert_eq!(gather_widths("speculative2x4p6"), Some((6, Some(3))));
    assert_eq!(
        gather_widths("speculative1x1"),
        Some((1, None)),
        "width one draws no drafts, so there is no draft site"
    );
    assert_eq!(gather_widths("prefill64"), None);
}

/// The target region holds the fixed dense capacity: a wider dense or packed
/// graph keeps the package gather, and the kernel's uint32 index bound still
/// covers one grid stride past the largest addressable row count.
#[test]
fn the_target_region_holds_the_dense_capacity() {
    assert_eq!(MAX_BYTES, MAX_ROWS as u64 * WORLD_ROW_BYTES);
    let regions = buffers();
    assert_eq!(regions.target.bytes, MAX_BYTES);
    assert!(covers("decode32", Some(&regions)));
    assert!(!covers("decode64", Some(&regions)));
    assert!(!covers(
        "packed-speculative16x8-drafts7-tokens128",
        Some(&regions)
    ));
    // The bound fits the copy and compare kernels' uint32 index domain,
    // including one grid stride past the last element.
    let count = u64::from(MAX_TARGET_ROWS) * WORLD as u64 * u64::from(EXPECTED_LOCAL_PACKS);
    let step = DST_GRID[0] * DST_BLOCK[0];
    assert_eq!(count * 16, u64::from(MAX_TARGET_ROWS) * WORLD_ROW_BYTES);
    assert!(
        count
            .checked_add(step)
            .is_some_and(|last| last <= u64::from(u32::MAX)),
        "{count} uint4 + {step} thread step must fit a uint32 index"
    );
}

/// A declared `P` above the fixed region can never claim; the draft site
/// still claims, and a `P` that fills a `u32` is refused the same way.
#[test]
fn a_target_width_above_the_region_never_claims() {
    let oversized = "packed-speculative25000x8-drafts7-tokens200000";
    assert_eq!(gather_width(oversized), Some(200_000));
    // The name parser does not bound `B`: this P fills a `u32`.
    let unaddressable = "packed-speculative536870912x8-drafts7-tokens4294967295";
    assert_eq!(gather_width(unaddressable), Some(u32::MAX));
    assert!(!covers(unaddressable, Some(&buffers())));
    assert!(!covers(oversized, Some(&buffers())));
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let regions = buffers();
    let selection = plan_for(
        Some(&regions),
        &packed_spec_graph_both(200_000),
        &catalog,
        &[],
        oversized,
    )
    .expect("selection")
    .expect("the draft site claims");
    assert_eq!(selection.plans.len(), 1);
    assert_eq!(selection.plans[0].site, Site::Draft);
    assert_eq!(
        selection.refusals,
        vec![(Site::Target, Refusal::NoRows)],
        "the oversized target site refuses before it is scanned or launched"
    );
}

/// The mapping must cover the whole tail `map_region` clears. Rounding
/// only `bytes + SIGNAL_BYTES` maps exactly 64 B past the rows when the
/// sum is granularity-aligned, while the zeroing writes 128 B.
#[test]
fn the_mapped_region_covers_the_zeroed_tail() {
    let gran = 2 * 1024 * 1024u64;
    for (bytes, granularity) in [
        (MAX_BYTES, gran),
        (64 * WORLD_ROW_BYTES, gran),
        (u64::from(MAX_TARGET_ROWS) * WORLD_ROW_BYTES, gran),
        (3 * gran - SIGNAL_BYTES, gran),
        (3 * gran - TAIL_BYTES, gran),
    ] {
        let mapped = mapped_region_bytes(bytes, granularity).expect("a mapped extent");
        assert_eq!(mapped % granularity, 0, "{bytes} B");
        assert!(mapped >= bytes + TAIL_BYTES, "{bytes} B");
        assert!(
            mapped >= bytes + SIGNAL_BYTES + 4,
            "{bytes} B: the verify word"
        );
    }
    assert_eq!(mapped_region_bytes(0, 0), None);
    assert_eq!(mapped_region_bytes(u64::MAX, 4096), None);
}

/// A rank publishes the region's logical capacity, so a table whose entries
/// disagree must not pass the check: the counters and verify word are
/// addressed at `va + capacity`.
#[test]
fn the_peer_table_must_agree_on_the_logical_capacity() {
    let capacity = MAX_BYTES;
    let other = 2 * MAX_BYTES;
    let local = 0x2000_0000u64;
    let table = [
        (0x1000_0000, capacity),
        (local, capacity),
        (0x3000_0000, capacity),
        (0x4000_0000, capacity),
    ];
    let region = buffer_from_table(&table, 1, capacity).expect("an agreed table");
    assert_eq!(region.local, local);
    assert_eq!(region.bytes, capacity);
    let mixed = [
        (0x1000_0000, capacity),
        (local, other),
        (0x3000_0000, other),
        (0x4000_0000, other),
    ];
    assert!(buffer_from_table(&mixed, 1, capacity).is_none());
    assert!(
        buffer_from_table(&mixed, 1, other).is_none(),
        "the other ranks still disagree"
    );
    assert!(buffer_from_table(&table[..3], 1, capacity).is_none());
}

/// The package gather and the fast chain use one address map. For a
/// rank's shard width `local_packs` uint4, the package writes row `r`'s
/// shard at `r * 4 * local_packs + rank * local_packs` and the fast
/// kernel writes it at `(r * 4 + rank) * local_packs`; the two expressions
/// are equal, byte for byte, so the 8,080-pack target layout and the
/// 4,040-pack draft layout are the same map with a different width. This
/// is the exactness argument the two-site claim rests on.
#[test]
fn the_address_map_is_the_same_for_both_layouts() {
    for (local_packs, rows, gathered_row) in [
        (EXPECTED_LOCAL_PACKS, 128, WORLD_ROW_BYTES),
        (DRAFT_LOCAL_PACKS, DRAFT_MAX_ROWS, DRAFT_WORLD_ROW_BYTES),
    ] {
        let shard = u64::from(local_packs) * 16;
        assert_eq!(gathered_row, WORLD as u64 * shard);
        for row in 0..rows {
            for rank in 0..WORLD as u32 {
                for pack in [0, 1, local_packs / 2, local_packs - 1] {
                    let package = row * WORLD as u32 * local_packs + rank * local_packs + pack;
                    let fast = (row * WORLD as u32 + rank) * local_packs + pack;
                    assert_eq!(package, fast, "{local_packs}: row {row} rank {rank}");
                    assert_eq!(
                        u64::from(package) * 16,
                        u64::from(row) * gathered_row
                            + u64::from(rank) * shard
                            + u64::from(pack) * 16
                    );
                }
            }
        }
    }
    // The draft's gathered row and region are exactly half the target's,
    // and the region holds the eight rows the name parser can declare.
    assert_eq!(DRAFT_WORLD_ROW_BYTES, WORLD_ROW_BYTES / 2);
    assert_eq!(DRAFT_BYTES, 2_068_480);
    assert_eq!(DRAFT_BYTES, DRAFT_MAX_ROWS as u64 * DRAFT_WORLD_ROW_BYTES);
}

/// The draft plan carries its own region, geometry and verify word: it
/// must never alias the target plan's destinations or counters.
#[test]
fn the_draft_plan_uses_its_own_region_and_verify_word() {
    let buffers = buffers();
    let draft = buffers.draft.expect("the draft region");
    let graph = packed_spec_graph_both(3);
    let devices = [DeviceRange {
        name: "device-356",
        va: 0x5000_0000,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let selection = plan_for(
        Some(&buffers),
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens3",
    )
    .expect("selection")
    .expect("the packed graph is covered");
    let target = selection
        .plans
        .iter()
        .find(|plan| plan.site == Site::Target)
        .expect("the target plan");
    let draft_plan = selection
        .plans
        .iter()
        .find(|plan| plan.site == Site::Draft)
        .expect("the draft plan");
    assert_ne!(target.local, draft_plan.local, "the regions never alias");
    assert_eq!(draft_plan.local, draft.local);
    assert_eq!(
        draft_plan.verify,
        draft.local + DRAFT_BYTES + SIGNAL_BYTES,
        "the draft word sits past its own counters"
    );
    assert_ne!(target.verify, draft_plan.verify);
    assert_eq!(draft_plan.rows, 7);
    assert_eq!(draft_plan.local_packs, DRAFT_LOCAL_PACKS);
    let dst = draft_plan.dst_args(3);
    assert_eq!(
        u64::from_le_bytes(dst[0].as_slice().try_into().expect("eight")),
        0x1000,
        "the draft's source is the package shard pointer"
    );
    assert_eq!(
        u64::from_le_bytes(dst[1].as_slice().try_into().expect("eight")),
        draft.peers[3]
    );
    assert_eq!(
        u32::from_le_bytes(dst[2].as_slice().try_into().expect("four")),
        7
    );
    assert_eq!(
        u32::from_le_bytes(dst[3].as_slice().try_into().expect("four")),
        DRAFT_LOCAL_PACKS
    );
    let rendezvous = draft_plan.rendezvous_args();
    for (rank, arg) in rendezvous.iter().take(WORLD).enumerate() {
        assert_eq!(
            u64::from_le_bytes(arg.as_slice().try_into().expect("eight")),
            draft.peers[rank] + DRAFT_BYTES,
            "rank {rank}'s draft counter"
        );
    }
}

/// One claim line per site: receipts count the target and draft lines
/// independently, so each line names its site and geometry.
#[test]
fn the_boot_claim_line_names_each_site() {
    let buffers = buffers();
    let graph = packed_spec_graph_both(3);
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let selection = plan_for(
        Some(&buffers),
        &graph,
        &catalog,
        &[],
        "packed-speculative1x8-drafts7-tokens3",
    )
    .expect("selection")
    .expect("the packed graph is covered");
    let name = "packed-speculative1x8-drafts7-tokens3";
    let lines: Vec<String> = selection
        .plans
        .iter()
        .map(|plan| claim_line(name, plan))
        .collect();
    assert_eq!(lines.len(), 2, "one line per claimed site");
    assert!(
        lines[0].starts_with(
            "[    OK    ] Logits gather. packed-speculative1x8-drafts7-tokens3: target record 3"
        ),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].starts_with(
            "[    OK    ] Logits gather. packed-speculative1x8-drafts7-tokens3: draft record 0"
        ),
        "{}",
        lines[1]
    );
    assert!(
        lines[0].contains("for 3 row(s), shard 129280 B"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].contains("for 7 row(s), shard 64640 B"),
        "{}",
        lines[1]
    );
}

#[test]
fn a_speculative_graph_is_claimed_at_its_packed_width() {
    let out = 0x5000_0000u64;
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    for (name, rows) in [
        ("speculative2x4", 8u32),
        ("packed-speculative1x8-drafts7-tokens8", 8),
        ("speculative1x1", 1),
    ] {
        let plan = claimed(plan_for(
            Some(&buffers()),
            &hot_graph(rows, out),
            &catalog,
            &[],
            name,
        ));
        assert_eq!(plan.rows, rows, "{name}");
        assert_eq!(plan.consumers.len(), 4, "{name}");
    }
    // The launch batch is the packed target-row count: a graph whose
    // gather batch is B*W rather than P is not the launch-width node.
    assert_eq!(
        plan_for(
            Some(&buffers()),
            &hot_graph(16, out),
            &catalog,
            &[],
            "speculative2x4"
        ),
        Ok(None)
    );
}

/// The target-only half of a packed graph: the verification head at
/// `rows` with four sampler-tail consumers (one naming the last row's
/// slice directly for tokens3..6), the 1-row sampling broadcast, and —
/// measured by SPEC-GATHER-5 — a `Record::Bind` that sends
/// [`PACKED_BIND_BYTES`] (8 x 517,120 B, the whole 8-row logits capacity)
/// to `out+0` in tokens2..7 (records 1721/1729/1681/1649/1651/1683).
/// Each graph's own gathered tensor is only `rows` x 517,120 B, so the
/// bind covers the tensor and runs past its end; tokens8 has no such bind
/// (its claim line reads 0 relocated bind(s)). No draft gather: the bind
/// and tail tests need the target's record indices alone.
fn packed_spec_graph(rows: u32, out: u64) -> Graph {
    let mut records = vec![Record::Node(node(0, gather_args(rows, out)))];
    for i in 0..4 {
        let arg = if (3..=6).contains(&rows) && i == 3 {
            (out + u64::from(rows - 1) * WORLD_ROW_BYTES)
                .to_le_bytes()
                .to_vec()
        } else {
            out.to_le_bytes().to_vec()
        };
        records.push(Record::Node(consumer(vec![arg])));
    }
    // The sampling broadcast: one row, one reader, its own kernel and its
    // own output tensor (never the gathered region).
    let broadcast = 0x6000_0000u64;
    records.push(Record::Node(node(0, gather_args(1, broadcast))));
    records.push(Record::Node(consumer(vec![broadcast
        .to_le_bytes()
        .to_vec()])));
    if (2..=7).contains(&rows) {
        records.push(packed_bind(0, PACKED_BIND_BYTES));
    }
    Graph { records }
}

/// The measured packed graph with both head gathers: the DSpark proposal
/// head at batch `D = 7` (record 184: 505 local heads x 8 packs = 4,040
/// uint4/row) ahead of the verification head at `P = rows`, each with its
/// own output tensor. At tokens7 both nodes have batch 7 and are separated
/// by their shard width; at every other width the batch separates them
/// too. The measured target bind moves with the target plan and its
/// 4,136,960-B range does not reach the draft region.
fn packed_spec_graph_both(rows: u32) -> Graph {
    let out = 0x5000_0000u64;
    let draft_out = 0x9000_0000u64;
    let mut records = vec![
        Record::Node(node(0, gather_args_with(7, draft_out, 505, 8, 266_640))),
        Record::Node(consumer(vec![draft_out.to_le_bytes().to_vec()])),
        Record::Node(consumer(vec![draft_out.to_le_bytes().to_vec()])),
        Record::Node(node(0, gather_args(rows, out))),
    ];
    for i in 0..4 {
        let arg = if (3..=6).contains(&rows) && i == 3 {
            (out + u64::from(rows - 1) * WORLD_ROW_BYTES)
                .to_le_bytes()
                .to_vec()
        } else {
            out.to_le_bytes().to_vec()
        };
        records.push(Record::Node(consumer(vec![arg])));
    }
    let broadcast = 0x6000_0000u64;
    records.push(Record::Node(node(0, gather_args(1, broadcast))));
    records.push(Record::Node(consumer(vec![broadcast
        .to_le_bytes()
        .to_vec()])));
    if (2..=7).contains(&rows) {
        records.push(packed_bind(0, PACKED_BIND_BYTES));
    }
    Graph { records }
}

/// The bind extent SPEC-GATHER-5 measured in every refusing packed width:
/// 8 x 517,120 B, the whole 8-row logits capacity.
const PACKED_BIND_BYTES: u64 = 8 * WORLD_ROW_BYTES;

/// The measured packed bind: a copy of `size` bytes from `device-999` at
/// offset 8 into `device-356` (the gathered tensor's device) at `offset`.
/// The receipt measured `out+0` and [`PACKED_BIND_BYTES`]; a test that
/// varies either states its own premise.
fn packed_bind(offset: u64, size: u64) -> Record {
    Record::Bind(Bind {
        src: "device-999".into(),
        src_offset: 8,
        dst: "device-356".into(),
        dst_offset: offset,
        size,
    })
}

/// The packed width `rows` claims both sites: the target hot gather (not
/// a foreign decoy) and the batch-`D` draft gather, each on its own
/// region, the sampler's row slice relocated at its own offset, and the
/// measured bind (tokens2..7) moving whole with the target. `tokens8`
/// carries no bind and expects none.
fn assert_packed_claim(rows: u32) {
    let out = 0x5000_0000u64;
    let buffers = buffers();
    let draft = buffers.draft.expect("the draft region");
    let graph = packed_spec_graph_both(rows);
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let name = format!("packed-speculative1x8-drafts7-tokens{rows}");
    let selection = match plan_for(Some(&buffers), &graph, &catalog, &devices, &name) {
        Ok(Some(selection)) => selection,
        Ok(None) => panic!("{name}: the graph is not covered"),
        Err(refusal) => panic!("{name}: {refusal:?}"),
    };
    assert!(
        selection.refusals.is_empty(),
        "{name}: unexpected refusals {:?}",
        selection.refusals
    );
    assert_eq!(selection.plans.len(), 2, "{name}: target and draft");
    let plan = selection
        .plans
        .iter()
        .find(|plan| plan.site == Site::Target)
        .expect("the target plan");
    assert_eq!(plan.rows, rows, "{name}");
    assert_eq!(plan.local_packs, EXPECTED_LOCAL_PACKS, "{name}");
    assert_eq!(plan.local, buffers.target.local, "{name}");
    assert_eq!(
        plan.verify,
        buffers.target.local + MAX_BYTES + SIGNAL_BYTES,
        "{name}"
    );
    assert_eq!(plan.consumers.len(), 4, "{name}");
    let hot = graph
        .records
        .iter()
        .position(|record| {
            matches!(record, Record::Node(node)
                    if node.args.len() == 38
                        && u32::from_le_bytes(node.args[34].as_slice().try_into().expect("four"))
                            == rows
                        && u32::from_le_bytes(node.args[35].as_slice().try_into().expect("four"))
                            == 1010)
        })
        .expect("the target gather");
    assert_eq!(plan.index, hot, "{name}: the hot gather wins over a decoy");
    if (3..=6).contains(&rows) {
        let slice = buffers.target.local + u64::from(rows - 1) * WORLD_ROW_BYTES;
        let patched = plan.consumers.iter().any(|(_, args)| {
            args.iter().any(|arg| {
                arg.len() == 8
                    && u64::from_le_bytes(arg.as_slice().try_into().expect("eight bytes")) == slice
            })
        });
        assert!(patched, "{name}: the row slice moves to its own offset");
    }
    let binds = match graph
        .records
        .iter()
        .position(|record| matches!(record, Record::Bind(_)))
    {
        Some(index) => vec![BindRelocation {
            index,
            src: None,
            dst: Some(buffers.target.local),
        }],
        None => Vec::new(),
    };
    assert_eq!(
        plan.binds, binds,
        "{name}: the measured bind moves whole to the fast buffer"
    );
    // The draft site is the measured record-184 shape: batch `D = 7`,
    // 4,040 uint4/row, its own peer-visible region and its own verify
    // word. No package bind touches that region.
    let draft_plan = selection
        .plans
        .iter()
        .find(|plan| plan.site == Site::Draft)
        .expect("the draft plan");
    assert_eq!(draft_plan.index, 0, "{name}: the proposal head is record 0");
    assert_eq!(draft_plan.rows, 7, "{name}");
    assert_eq!(draft_plan.local_packs, DRAFT_LOCAL_PACKS, "{name}");
    assert_eq!(draft_plan.local, draft.local, "{name}");
    assert_eq!(
        draft_plan.verify,
        draft.local + DRAFT_BYTES + SIGNAL_BYTES,
        "{name}"
    );
    assert!(draft_plan.binds.is_empty(), "{name}: the draft has no bind");
    let dst = draft_plan.dst_args(2);
    assert_eq!(
        u64::from_le_bytes(dst[1].as_slice().try_into().expect("eight")),
        draft.peers[2],
        "{name}: the draft's destination is its own rank's region"
    );
}

/// A destination may cover the gathered tensor, but its whole range must
/// still fit the fast buffer: the tail is written there too. `MAX_BYTES`
/// is the tensor capacity and the rendezvous counters sit at its end, so
/// eight bytes more than the capacity refuses rather than overwriting
/// them.
#[test]
fn a_covering_bind_past_the_fast_buffer_is_refused() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    let index = graph.records.len();
    graph.records.push(packed_bind(0, MAX_BYTES + 8));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = plan_for(Some(&buffers()), &graph, &catalog, &devices, "decode32")
        .expect_err("a range past the fast buffer is refused");
    assert!(
        matches!(
            refusal,
            Refusal::BindOutside(BindOutside {
                index: at,
                kind: "bind dst",
                offset: Some(0),
                size,
                gathered,
                capacity,
                cause: BindOutsideCause::PastFastBuffer,
            }) if at == index && size == MAX_BYTES + 8 && gathered == MAX_BYTES
                && capacity == MAX_BYTES
        ),
        "{refusal:?}"
    );
    let reason = refusal.reason();
    assert!(
        reason.contains(&format!("would end at out+{} B", MAX_BYTES + 8)),
        "{reason}"
    );
    assert!(
        reason.contains(&format!("past the fast buffer's {MAX_BYTES} B")),
        "{reason}"
    );
}

/// The fast buffer's bound is inclusive: a covering destination that ends
/// exactly at `MAX_BYTES` still claims, because the rendezvous counters
/// start at that byte and the write stops before it. A regression to `>=`
/// would refuse this graph.
#[test]
fn a_covering_bind_ending_at_the_fast_buffer_is_relocated() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(2, out);
    let index = graph.records.len();
    graph.records.push(packed_bind(0, MAX_BYTES));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &devices, "decode2", &buffers()));
    assert_eq!(
        plan.binds,
        vec![BindRelocation {
            index,
            src: None,
            dst: Some(buffers().target.local),
        }]
    );
}

/// A covering destination keeps its offset: the fast buffer mirrors the
/// package's logits buffer from its base, so `out + k` maps to
/// `local + k` and the record's own `size` carries the tail.
#[test]
fn a_covering_bind_keeps_its_offset() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(2, out);
    let index = graph.records.len();
    graph
        .records
        .push(packed_bind(WORLD_ROW_BYTES, PACKED_BIND_BYTES));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &devices, "decode2", &buffers()));
    assert_eq!(
        plan.binds,
        vec![BindRelocation {
            index,
            src: None,
            dst: Some(buffers().target.local + WORLD_ROW_BYTES),
        }],
        "the tail rides along at the same offset"
    );
}

/// `tokens2` claims both sites. Its measured bind — 4,136,960 B at
/// `out+0` (record 1721) — covers the two-row target tensor and runs past
/// its end. The whole range moves to the fast buffer, so the bytes past
/// the gathered end still mirror the package's.
#[test]
fn packed_speculative_tokens2_claims_both_gathers() {
    assert_packed_claim(2);
}

/// `tokens3` claims both sites. Its measured bind — 4,136,960 B at
/// `out+0` (record 1729) — covers the three-row target tensor; the
/// sampler's last-row slice is relocated at its own offset.
#[test]
fn packed_speculative_tokens3_claims_both_gathers() {
    assert_packed_claim(3);
}

/// `tokens4` claims both sites; its measured bind — 4,136,960 B at
/// `out+0` (record 1681) — covers the four-row target tensor.
#[test]
fn packed_speculative_tokens4_claims_both_gathers() {
    assert_packed_claim(4);
}

/// `tokens5` claims both sites; its measured bind — 4,136,960 B at
/// `out+0` (record 1649) — covers the five-row target tensor.
#[test]
fn packed_speculative_tokens5_claims_both_gathers() {
    assert_packed_claim(5);
}

/// `tokens6` claims both sites; its measured bind — 4,136,960 B at
/// `out+0` (record 1651) — covers the six-row target tensor.
#[test]
fn packed_speculative_tokens6_claims_both_gathers() {
    assert_packed_claim(6);
}

/// A bind that starts before the gathered tensor and runs into it cannot
/// move by one delta either: the bytes before `out` have no home in the
/// fast buffer.
#[test]
fn a_bind_starting_before_the_gathered_tensor_is_refused() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    graph.records.push(Record::Bind(Bind {
        src: "device-999".into(),
        src_offset: 0,
        dst: "device-356".into(),
        dst_offset: 0,
        size: 4096,
    }));
    // `device-356` names the word before the gathered tensor: the range
    // [out - 8, out + 4088) overlaps without being contained.
    let devices = [DeviceRange {
        name: "device-356",
        va: out - 8,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = select(&graph, &catalog, &devices, "decode32", &buffers())
        .expect_err("a bind that starts before the tensor is refused");
    assert!(
        matches!(
            refusal,
            Refusal::BindOutside(BindOutside {
                kind: "bind dst",
                offset: None,
                size: 4096,
                ..
            })
        ),
        "{refusal:?}"
    );
    assert!(
        refusal
            .reason()
            .contains("starting before the gathered tensor"),
        "{}",
        refusal.reason()
    );
}

/// A bind that only *reads* the gathered tensor is relocatable too: the
/// fast buffer holds the same bytes, so the source moves by the same
/// delta and the copy is identical.
#[test]
fn a_bind_reading_the_old_output_is_relocated() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(32, out);
    let index = graph.records.len();
    graph.records.push(Record::Bind(Bind {
        src: "device-356".into(),
        src_offset: WORLD_ROW_BYTES,
        dst: "device-999".into(),
        dst_offset: 0,
        size: 4096,
    }));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let plan = claimed(select(&graph, &catalog, &devices, "decode32", &buffers()));
    assert_eq!(
        plan.binds,
        vec![BindRelocation {
            index,
            src: Some(buffers().target.local + WORLD_ROW_BYTES),
            dst: None,
        }]
    );
}

/// Only a destination may cover the gathered tensor. A source range that
/// runs past the gathered end would read bytes the fast buffer has no
/// reason to mirror, so the graph keeps the package node.
#[test]
fn a_bind_source_past_the_gathered_tensor_is_refused() {
    let out = 0x5000_0000u64;
    let mut graph = hot_graph(2, out);
    let index = graph.records.len();
    graph.records.push(Record::Bind(Bind {
        src: "device-356".into(),
        src_offset: 0,
        dst: "device-999".into(),
        dst_offset: 0,
        size: PACKED_BIND_BYTES,
    }));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = select(&graph, &catalog, &devices, "decode2", &buffers())
        .expect_err("a covering source is refused");
    assert!(
        matches!(
            refusal,
            Refusal::BindOutside(BindOutside {
                index: at,
                kind: "bind src",
                offset: Some(0),
                size,
                gathered,
                capacity,
                cause: BindOutsideCause::SourcePastEnd,
            }) if at == index && size == PACKED_BIND_BYTES && gathered == 2 * WORLD_ROW_BYTES
                && capacity == MAX_BYTES
        ),
        "{refusal:?}"
    );
    assert!(
        refusal
            .reason()
            .contains("only a destination may cover the gathered tensor"),
        "{}",
        refusal.reason()
    );
}

/// tokens7 is the width where both sites launch at the same batch:
/// record 184 is the draft gather (batch 7, local_heads 505,
/// packs_per_head 8, slot_delta 266640 = 4,040 uint4/row = 64,640 B per
/// rank = 258,560 B across four ranks, exactly half the 517,120-B FP32
/// logits row), and the verification gather is the later 8,080-pack node
/// off which the live package claims. The per-candidate gate must claim
/// both, on separate regions, and never report the pair as `Ambiguous`.
#[test]
fn packed_speculative_tokens7_claims_both_gathers() {
    assert_packed_claim(7);
}

/// A packed graph whose batch-`D` proposal head is present but whose
/// verification head is absent: the draft still claims, and the target
/// site's refusal names record 184's half-width layout without vetoing
/// the draft plan. This is the per-site independence the two claims rest
/// on.
#[test]
fn a_draft_only_graph_keeps_the_target_on_package() {
    let draft_out = 0x9000_0000u64;
    let broadcast = 0x6000_0000u64;
    let graph = Graph {
        records: vec![
            Record::Node(node(0, gather_args_with(7, draft_out, 505, 8, 266_640))),
            Record::Node(consumer(vec![draft_out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![draft_out.to_le_bytes().to_vec()])),
            Record::Node(node(0, gather_args(1, broadcast))),
            Record::Node(consumer(vec![broadcast.to_le_bytes().to_vec()])),
        ],
    };
    let devices = [DeviceRange {
        name: "device-356",
        va: 0x5000_0000,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let selection = plan_for(
        Some(&buffers()),
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens7",
    )
    .expect("selection")
    .expect("the graph is covered");
    assert_eq!(selection.plans.len(), 1, "the draft claims alone");
    assert_eq!(selection.plans[0].site, Site::Draft);
    assert_eq!(selection.plans[0].rows, 7);
    assert_eq!(selection.plans[0].local_packs, DRAFT_LOCAL_PACKS);
    let (site, refusal) = &selection.refusals[0];
    assert_eq!(*site, Site::Target, "the target site reports the refusal");
    assert!(
        matches!(
            refusal,
            Refusal::ForeignLayout(ForeignLayout {
                index: 0,
                batch: 7,
                local_heads: 505,
                packs_per_head: 8,
                slot_delta: 266_640,
                later: None,
                ref other_batches,
                ..
            }) if other_batches == &vec![1]
        ),
        "{refusal:?}"
    );
    let reason = refusal.reason();
    assert!(
        reason.contains("4040 uint4/row = 64640 B per rank, 258560 B across 4 ranks"),
        "{reason}"
    );
    assert!(
        reason.contains("not the 8080-pack four-rank shard layout"),
        "{reason}"
    );
    assert!(reason.contains("517120 B/row"), "{reason}");
    assert!(
        reason.contains("other AllGatherHeadsLaunch nodes are at batch [1]"),
        "{reason}"
    );
}

#[test]
fn the_fast_chain_claims_packed_speculative_tokens8() {
    // The measured tokens8 graph carries no bind into the gathered
    // tensor: its claim line reads 0 relocated bind(s).
    assert_packed_claim(8);
}

/// A bind whose destination lies inside the target's old gathered tensor
/// and whose source lies inside the draft's is recorded by two plans, one
/// side each. The builder applies the merged record: taking the first
/// matching plan would leave the source at the package address the claimed
/// draft chain no longer writes.
#[test]
fn a_cross_site_bind_is_relocated_on_both_sides() {
    let out = 0x5000_0000u64;
    let draft_out = 0x9000_0000u64;
    let mut graph = packed_spec_graph_both(8);
    let index = graph.records.len();
    graph.records.push(Record::Bind(Bind {
        src: "device-905".into(),
        src_offset: 0,
        dst: "device-356".into(),
        dst_offset: 0,
        size: DRAFT_WORLD_ROW_BYTES,
    }));
    let devices = [
        DeviceRange {
            name: "device-356",
            va: out,
        },
        DeviceRange {
            name: "device-905",
            va: draft_out,
        },
    ];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let buffers = buffers();
    let draft = buffers.draft.expect("the draft region");
    let selection = select(
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens8",
        &buffers,
    )
    .expect("selection")
    .expect("a covered graph");
    let target = selection
        .plans
        .iter()
        .find(|plan| plan.site == Site::Target)
        .expect("the target plan");
    let draft_plan = selection
        .plans
        .iter()
        .find(|plan| plan.site == Site::Draft)
        .expect("the draft plan");
    assert_eq!(
        target.binds,
        vec![BindRelocation {
            index,
            dst: Some(buffers.target.local),
            src: None,
        }],
        "the target plan relocates only the destination"
    );
    assert_eq!(
        draft_plan.binds,
        vec![BindRelocation {
            index,
            dst: None,
            src: Some(draft.local),
        }],
        "the draft plan relocates only the source"
    );
    assert_eq!(
        relocated(&selection.plans, index),
        BindRelocation {
            index,
            dst: Some(buffers.target.local),
            src: Some(draft.local),
        },
        "the builder must apply both sides, not the first matching plan"
    );
}

/// A bind side inside both sites' old gathered tensors means the two
/// outputs overlap in the package: each plan would move that side to its
/// own fast buffer, so no single relocation is exact and both sites keep
/// the package node.
#[test]
fn a_bind_inside_both_sites_outputs_keeps_both_package_nodes() {
    let out = 0x5000_0000u64;
    let mut records = vec![
        // The draft gather writes the same package tensor as the target
        // gather below: the outputs alias.
        Record::Node(node(0, gather_args_with(7, out, 505, 8, 266_640))),
        Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
        Record::Node(node(0, gather_args(3, out))),
    ];
    for _ in 0..4 {
        records.push(Record::Node(consumer(vec![out.to_le_bytes().to_vec()])));
    }
    let index = records.len();
    records.push(Record::Bind(Bind {
        src: "device-999".into(),
        src_offset: 0,
        dst: "device-356".into(),
        dst_offset: 0,
        size: 4096,
    }));
    let graph = Graph { records };
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = select(
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens3",
        &buffers(),
    )
    .expect_err("one side inside both outputs cannot be relocated exactly");
    assert_eq!(
        refusal,
        Refusal::SplitBind(SplitBind {
            index,
            kind: "bind dst"
        })
    );
    assert!(
        refusal
            .reason()
            .contains("both sites keep the package node"),
        "{}",
        refusal.reason()
    );
}

/// The row cap is per site. From the dense-minimum 32-row region, `P` = 64
/// keeps the target on the package node with a typed `NoRows` refusal,
/// while the draft site's own 2,068,480-B region fits `D` = 7 and claims.
#[test]
fn a_multi_lane_speculative_graph_claims_its_draft_site() {
    let name = "packed-speculative8x8-drafts7-tokens64";
    assert!(
        !covers(name, Some(&buffers())),
        "{name} exceeds the published target region"
    );
    let graph = packed_spec_graph_both(64);
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let selection = plan_for(Some(&buffers()), &graph, &catalog, &[], name)
        .expect("selection")
        .expect("the draft site claims");
    assert_eq!(selection.plans.len(), 1, "only the draft site claims");
    assert_eq!(selection.plans[0].site, Site::Draft);
    assert_eq!(selection.plans[0].rows, 7);
    assert_eq!(selection.plans[0].local_packs, DRAFT_LOCAL_PACKS);
    assert_eq!(
        selection.refusals,
        vec![(Site::Target, Refusal::NoRows)],
        "the capped target site reports a typed refusal"
    );
    assert!(
        selection.refusals[0]
            .1
            .reason()
            .contains("target row count is outside the fast buffer"),
        "{}",
        selection.refusals[0].1.reason()
    );
    // The cap alone is not a covered graph: with no batch-`D` gather
    // neither site claims and the graph keeps the package node silently.
    assert_eq!(
        plan_for(
            Some(&buffers()),
            &hot_graph(32, 0x5000_0000),
            &catalog,
            &[],
            name
        ),
        Ok(None)
    );
}

/// The target region holds its fixed capacity, so a graph narrower than it
/// may still carry a record that covers the whole catalog tensor. The region
/// holds that range; one byte more than the region refuses with the capacity
/// in the detail.
#[test]
fn a_record_may_cover_the_whole_shared_target_region() {
    let out = 0x5000_0000u64;
    let bytes = MAX_BYTES;
    let regions = buffers();
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let name = "packed-speculative4x8-drafts7-tokens31";

    let mut graph = hot_graph(31, out);
    let index = graph.records.len();
    graph.records.push(packed_bind(0, bytes));
    let plan = claimed(plan_for(Some(&regions), &graph, &catalog, &devices, name));
    assert_eq!(plan.rows, 31);
    assert_eq!(
        plan.binds,
        vec![BindRelocation {
            index,
            dst: Some(regions.target.local),
            src: None,
        }]
    );

    let mut graph = hot_graph(31, out);
    graph.records.push(packed_bind(0, bytes + 8));
    let refusal = plan_for(Some(&regions), &graph, &catalog, &devices, name)
        .expect_err("a bind past the shared region is refused");
    assert!(
        matches!(
            refusal,
            Refusal::BindOutside(BindOutside {
                kind: "bind dst",
                offset: Some(0),
                size,
                gathered,
                capacity,
                cause: BindOutsideCause::PastFastBuffer,
                ..
            }) if size == bytes + 8
                && gathered == 31 * WORLD_ROW_BYTES
                && capacity == bytes
        ),
        "{refusal:?}"
    );
}

/// The covering bind's whole destination moves to the fast buffer, so the
/// package bytes past the gathered end are no longer written there. A
/// node argument naming the first byte past the gathered tensor (`out +
/// gathered`) is a record left in place that would read them: the graph
/// keeps the package node and the refusal names both records.
#[test]
fn a_record_naming_a_covering_bind_tail_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = packed_spec_graph(2, out);
    let bind = graph
        .records
        .iter()
        .position(|record| matches!(record, Record::Bind(_)))
        .expect("the measured bind");
    let tail = out + 2 * WORLD_ROW_BYTES;
    let reader = graph.records.len();
    graph
        .records
        .push(Record::Node(consumer(vec![tail.to_le_bytes().to_vec()])));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = plan_for(
        Some(&buffers()),
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens2",
    )
    .expect_err("the tail reader refuses the covering bind");
    assert!(
        matches!(
            refusal,
            Refusal::BindTail(BindTail {
                bind: at,
                offset: 0,
                size: PACKED_BIND_BYTES,
                gathered,
                reference: StaleRef {
                    index: named,
                    kind: "node",
                    arg: Some(0),
                    offset: Some(delta),
                    ..
                },
            }) if at == bind
                && named == reader
                && gathered == 2 * WORLD_ROW_BYTES
                && delta == 2 * WORLD_ROW_BYTES
        ),
        "{refusal:?}"
    );
    let reason = refusal.reason();
    assert!(
        reason.contains(&format!(
            "record {bind} (bind dst at out+0 B, {PACKED_BIND_BYTES} B) covers the old \
                 gathered tensor ({} B)",
            2 * WORLD_ROW_BYTES
        )),
        "{reason}"
    );
    assert!(
        reason.contains(&format!(
            "record {reader} (node arg 0 at out+{} B)",
            2 * WORLD_ROW_BYTES
        )),
        "{reason}"
    );
}

/// A second bind into the covering bind's tail is a record left in place
/// that the relocation would never satisfy: its write would land on
/// package memory no reader of the fast buffer sees. It refuses and names
/// both binds.
#[test]
fn a_second_bind_into_a_covering_bind_tail_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = packed_spec_graph(3, out);
    let cover = graph
        .records
        .iter()
        .position(|record| matches!(record, Record::Bind(_)))
        .expect("the measured bind");
    let writer = graph.records.len();
    graph.records.push(packed_bind(3 * WORLD_ROW_BYTES, 8));
    let devices = [DeviceRange {
        name: "device-356",
        va: out,
    }];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let refusal = plan_for(
        Some(&buffers()),
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens3",
    )
    .expect_err("a bind into the tail refuses the covering bind");
    assert!(
        matches!(
            refusal,
            Refusal::BindTail(BindTail {
                bind: at,
                reference: StaleRef {
                    index: named,
                    kind: "bind dst",
                    offset: Some(delta),
                    ..
                },
                ..
            }) if at == cover && named == writer && delta == 3 * WORLD_ROW_BYTES
        ),
        "{refusal:?}"
    );
    assert!(
        refusal
            .reason()
            .contains(&format!("(bind dst at out+{} B)", 3 * WORLD_ROW_BYTES)),
        "{}",
        refusal.reason()
    );
}

/// A memset into the covering bind's tail is refused for the same reason:
/// it would clear package bytes the fast buffer never reads.
#[test]
fn a_memset_of_a_covering_bind_tail_keeps_the_package_node() {
    let out = 0x5000_0000u64;
    let mut graph = packed_spec_graph(4, out);
    graph.records.push(Record::Memset(Memset {
        dst: "device-356".into(),
        dst_offset: 4 * WORLD_ROW_BYTES,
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
    let refusal = plan_for(
        Some(&buffers()),
        &graph,
        &catalog,
        &devices,
        "packed-speculative1x8-drafts7-tokens4",
    )
    .expect_err("a memset into the tail refuses the covering bind");
    assert!(
        matches!(
            refusal,
            Refusal::BindTail(BindTail {
                reference: StaleRef {
                    kind: "memset",
                    offset: Some(delta),
                    ..
                },
                ..
            }) if delta == 4 * WORLD_ROW_BYTES
        ),
        "{refusal:?}"
    );
}

/// From the fixed dense-capacity region, a multi-lane graph with no batch-`D`
/// gather has nothing to claim: the capped target site is not a covered
/// graph on its own, so the graph keeps the package node without a typed
/// refusal.
#[test]
fn a_multi_lane_speculative_graph_without_a_draft_gather_keeps_the_package_node() {
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    for (name, rows) in [
        ("packed-speculative16x8-drafts7-tokens61", 61u32),
        ("packed-speculative8x8-drafts7-tokens64", 64),
    ] {
        assert!(
            !covers(name, Some(&buffers())),
            "{name} exceeds the target region"
        );
        assert_eq!(
            plan_for(
                Some(&buffers()),
                &hot_graph(32, 0x5000_0000),
                &catalog,
                &[],
                name
            ),
            Ok(None),
            "{name} has no draft gather to claim, so neither site claims"
        );
        assert!(
            rows > MAX_ROWS,
            "the fixture must actually exceed the buffer"
        );
    }
    // The buffer edge itself is claimable.
    let edge = "packed-speculative4x8-drafts7-tokens32";
    assert!(covers(edge, Some(&buffers())));
    let plan = claimed(plan_for(
        Some(&buffers()),
        &hot_graph(32, 0x5000_0000),
        &catalog,
        &[],
        edge,
    ));
    assert_eq!(plan.rows, 32);
}

#[test]
fn a_one_row_speculative_broadcast_keeps_its_kernel() {
    let out = 0x5000_0000u64;
    let graph = Graph {
        records: vec![
            Record::Node(node(0, gather_args(1, out))),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
        ],
    };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    assert_eq!(
        plan_for(Some(&buffers()), &graph, &catalog, &[], "speculative1x1"),
        Ok(None),
        "a one-consumer one-row gather is the broadcast, not the hot verify gather"
    );
}

#[test]
fn duplicate_device_names_use_first_match_for_bind_and_memset() {
    let out = 0x5000_0000u64;
    let first_va = out;
    let second_va = 0x9000_0000u64;
    let devices = vec![
        DeviceRange {
            name: "dup",
            va: first_va,
        },
        DeviceRange {
            name: "dup",
            va: second_va,
        },
    ];
    let graph = Graph {
        records: vec![
            Record::Node(node(0, gather_args(1, out))),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Bind(Bind {
                src: "other".into(),
                src_offset: 0,
                dst: "dup".into(),
                dst_offset: 0,
                size: WORLD_ROW_BYTES,
            }),
        ],
    };
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y")];
    let sel = select(&graph, &catalog, &devices, "decode1", &buffers())
        .expect("select ok")
        .expect("selection");
    assert_eq!(sel.plans.len(), 1);
    assert_eq!(
        sel.plans[0].binds.len(),
        1,
        "first matching device VA must win over later duplicates, matching slice::iter().find()"
    );
    assert_eq!(sel.plans[0].binds[0].dst, Some(buffers().target.local));
}

#[test]
fn range_scanner_matches_windows_oracle_across_alignments_and_edge_cases() {
    let oracle = |blob: &[u8], lo: u64, hi: u64| -> Option<u64> {
        blob.windows(8).find_map(|w| {
            let v = u64::from_le_bytes(w.try_into().expect("eight bytes"));
            (v >= lo && v < hi).then_some(v)
        })
    };

    let ranges: &[(u64, u64)] = &[
        (0x0000_7f40_5000_0000, 0x0000_7f40_5020_0000), // typical high VA, non-zero anchor
        (0x0000_0000_0000_1000, 0x0000_0000_0000_2000), // low VA, mostly zero bytes
        (0x0000_0000_0000_0000, 0x0000_0000_0000_0001), // all-zero constant anchor
        (0x0000_0000_0000_0000, 0x0000_0000_0000_0000), // empty span
        (0x1000, 0x0fff),                               // inverted span
        (0xffff_ffff_ffff_ff00, u64::MAX),              // near u64::MAX
        (0x0000_0000_0000_0000, u64::MAX),              // full-width fallback (anchor = None)
    ];
    for &(lo, hi) in ranges {
        let scanner = RangeScanner::new(lo, hi);
        // Short blobs + every alignment 0..=17 including SWAR borrow-propagation
        // traps (`anchor_byte` followed by `anchor_byte ^ 1` in adjacent lanes).
        for len in 0..=32usize {
            let mut blob = vec![0u8; len];
            for (idx, b) in blob.iter_mut().enumerate() {
                *b = ((idx * 7) & 0xff) as u8;
            }
            assert_eq!(scanner.find_first(&blob), oracle(&blob, lo, hi));
        }
        if lo < hi {
            let mid = lo + (hi - lo) / 2;
            for target in [lo, mid, hi - 1] {
                for offset in 0..=17usize {
                    let mut blob = vec![0u8; offset + 24];
                    // Plant adjacent near-anchor bytes before the real match to
                    // exercise SWAR false-positive lane filtering in ascending order.
                    for (k, byte) in blob.iter_mut().enumerate().take(offset) {
                        *byte = if k % 2 == 0 {
                            ((lo >> 24) & 0xff) as u8
                        } else {
                            (((lo >> 24) & 0xff) as u8) ^ 1
                        };
                    }
                    blob[offset..offset + 8].copy_from_slice(&target.to_le_bytes());
                    if offset + 16 <= blob.len() {
                        blob[offset + 8..offset + 16].copy_from_slice(&lo.to_le_bytes());
                    }
                    assert_eq!(
                        scanner.find_first(&blob),
                        oracle(&blob, lo, hi),
                        "mismatch for range [{lo:#x}, {hi:#x}) target={target:#x} offset={offset}"
                    );
                }
            }
        }
    }
}

#[test]
fn covering_tails_monotonic_prefix_preserves_first_covering_bind() {
    // Two covering destination binds where the second has a SMALLER stop than
    // the first, followed by a third with a LARGER stop: a reference in the
    // overlap of bind 1 & bind 2 must still blame bind 1 (first-match order),
    // while a reference beyond bind 1 must blame bind 3.
    let out = 0x0000_7f40_5000_0000u64;
    let gathered = WORLD_ROW_BYTES; // 1 row
    let devices = vec![
        DeviceRange {
            name: "dev-src",
            va: 0x0000_7f00_0000_0000,
        },
        DeviceRange {
            name: "dev-out",
            va: out,
        },
    ];
    let catalog = vec![catalog("x_AllGatherHeadsLaunch_y"), catalog("tail_reader")];
    let make_graph = |tail_ptr: u64| Graph {
        records: vec![
            Record::Node(node(0, gather_args(1, out))),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            Record::Node(consumer(vec![out.to_le_bytes().to_vec()])),
            // Record 5: covering bind reaching out + 4 * WORLD_ROW_BYTES
            Record::Bind(Bind {
                src: "dev-src".into(),
                src_offset: 0,
                dst: "dev-out".into(),
                dst_offset: 0,
                size: 4 * gathered,
            }),
            // Record 6: smaller covering bind reaching out + 2 * WORLD_ROW_BYTES
            Record::Bind(Bind {
                src: "dev-src".into(),
                src_offset: 0,
                dst: "dev-out".into(),
                dst_offset: 0,
                size: 2 * gathered,
            }),
            // Record 7: larger covering bind reaching out + 6 * WORLD_ROW_BYTES
            Record::Bind(Bind {
                src: "dev-src".into(),
                src_offset: 0,
                dst: "dev-out".into(),
                dst_offset: 0,
                size: 6 * gathered,
            }),
            // Record 8: node naming a tail byte inside a TMA-like blob
            Record::Node(Node {
                catalog: 1,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: vec![{
                    let mut blob = vec![0u8; 32];
                    blob[11..19].copy_from_slice(&tail_ptr.to_le_bytes());
                    blob
                }],
                slots: Vec::new(),
            }),
        ],
    };

    // Inside both bind 5 and bind 6 -> must report bind 5.
    let err1 = select(
        &make_graph(out + gathered + 16),
        &catalog,
        &devices,
        "decode1",
        &buffers(),
    )
    .unwrap_err();
    match err1 {
        Refusal::BindTail(detail) => {
            assert_eq!(detail.bind, 5);
            assert_eq!(detail.reference.index, 8);
            assert_eq!(detail.reference.offset, Some(gathered + 16));
        }
        other => panic!("expected BindTail(bind=5), got {other:?}"),
    }

    // Past bind 5 but inside bind 7 -> must report bind 7.
    let err2 = select(
        &make_graph(out + 5 * gathered + 32),
        &catalog,
        &devices,
        "decode1",
        &buffers(),
    )
    .unwrap_err();
    match err2 {
        Refusal::BindTail(detail) => {
            assert_eq!(detail.bind, 7);
            assert_eq!(detail.reference.index, 8);
            assert_eq!(detail.reference.offset, Some(5 * gathered + 32));
        }
        other => panic!("expected BindTail(bind=7), got {other:?}"),
    }
}

#[rustfmt::skip]
mod logits;
