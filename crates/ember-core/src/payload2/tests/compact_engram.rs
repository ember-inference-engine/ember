//! Compact rank-local Engram staging tests (rc#46).

use super::*;

const COMPACT_WORLD: usize = 4;
/// The two-rank handoff fixture's packed-token capacity (`ple_hashes` is
/// `[4, 16]`); the synthetic compact buffers reuse it.
const COMPACT_TOKENS: u64 = 4;
const COMPACT_HEADS: u64 = 6;
const ENGRAM_PAYLOAD_ID: u8 = 0xE7;

/// One scheduler buffer with row-major strides derived from its shape.
fn engram_buffer(
    name: &str,
    dtype: &str,
    shape: Vec<u64>,
    element_bytes: u64,
    reference: Option<BufferReference>,
) -> Buffer {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1u64;
    for value in shape.iter().rev() {
        strides.push(stride);
        stride *= value;
    }
    strides.reverse();
    Buffer {
        name: name.to_string(),
        nbytes: shape.iter().product::<u64>() * element_bytes,
        dtype: dtype.to_string(),
        shape,
        strides,
        reference,
    }
}

/// A rank execution with one decode consumer and the five Engram buffers at
/// `heads` hash columns per position. The request ring and upstream's
/// advisory prefetch mailbox (hyperflare-inference #566: row ids, then count
/// and sequence words) belong to the fixture's mapped-host `host-requests`
/// allocation, the mailbox right after the ring.
fn engram_execution(heads: u64, tokens: u64) -> Execution {
    Execution {
        abi_version: 5,
        max_active: 1,
        input_frame_bytes: 0,
        buffers: vec![
            engram_buffer(
                "engram_14_weights",
                "uint8",
                vec![tokens * heads, 256],
                1,
                None,
            ),
            engram_buffer(
                "engram_14_scales",
                "uint8",
                vec![tokens * heads, 8],
                1,
                None,
            ),
            engram_buffer("engram_14_hashes", "int64", vec![tokens, heads], 8, None),
            engram_buffer(
                "engram_14_requests",
                "int64",
                vec![tokens * heads + 1],
                8,
                Some(BufferReference {
                    allocation: "host-requests".into(),
                    offset: Some(0),
                }),
            ),
            engram_buffer(
                "engram_14_prefetch",
                "int64",
                vec![tokens * heads + 2],
                8,
                Some(BufferReference {
                    allocation: "host-requests".into(),
                    offset: Some((tokens * heads + 1) * 8),
                }),
            ),
        ],
        graphs: vec![GraphExecution {
            name: "decode1".into(),
            kind: "decode".into(),
            sampling_mode: String::new(),
            batch_capacity: 1,
            token_capacity: tokens,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: None,
            draft_source: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }],
        tuning_graphs: Vec::new(),
        completion_token_capacity: 8,
    }
}

/// The Wave-6 table-14 catalog as the signed wire declares it, with synthetic
/// shard planes inside one synthetic payload descriptor. Returns the catalog
/// and the descriptor length that covers every plane.
fn wave6_t14_engram() -> (EngramWire, u64) {
    let (offsets, spans) = wave6_t14_layout();
    let rows: u64 = spans.iter().map(|span| span.1).sum();
    let total_weights: u64 = spans.iter().map(|span| span.1 * 256).sum();
    let total_scales: u64 = spans.iter().map(|span| span.1 * 8).sum();
    let mut weight_cursor = 0u64;
    let mut scale_cursor = total_weights;
    let mut shards = Vec::with_capacity(spans.len());
    for (rank, &(first_row, shard_rows)) in spans.iter().enumerate() {
        let weights = PayloadUse {
            slice: PayloadSlice {
                payload_id: vec![ENGRAM_PAYLOAD_ID; 32],
                offset: weight_cursor,
                nbytes: shard_rows * 256,
            },
            role: 1,
        };
        weight_cursor += shard_rows * 256;
        let scales = PayloadUse {
            slice: PayloadSlice {
                payload_id: vec![ENGRAM_PAYLOAD_ID; 32],
                offset: scale_cursor,
                nbytes: shard_rows * 8,
            },
            role: 1,
        };
        scale_cursor += shard_rows * 8;
        shards.push(EngramShardWire {
            rank: rank as u32,
            first_row,
            rows: shard_rows,
            weights: Some(weights),
            scales: Some(scales),
        });
    }
    let table = EngramTableWire {
        layer: 14,
        rows,
        embedding_width: 256,
        scale_block: 32,
        weights: None,
        scales: None,
        method: 1,
        orders: [[2u32; 8], [3; 8], [4; 8]].concat(),
        multipliers: vec![
            67716810739261,
            51510806800915,
            30921347202721,
            82619226485591,
        ],
        primes: WAVE6_T14_PRIMES.to_vec(),
        offsets: offsets.to_vec(),
        weight_buffer: "engram_14_weights".into(),
        scale_buffer: "engram_14_scales".into(),
        hash_buffer: "engram_14_hashes".into(),
        ready_event: "engram_14_ready".into(),
        encoding: 1,
        request_buffer: "engram_14_requests".into(),
        global_scale: 0.0,
        shards,
        prefetch_buffer: "engram_14_prefetch".into(),
    };
    (
        EngramWire {
            token_map: vec![0, 1],
            pad_token_id: 0,
            compressed_vocabulary: 99_092,
            tables: vec![table],
        },
        total_weights + total_scales,
    )
}

/// Plan one rank's view from the synthetic catalog and the rank execution.
fn compact_plan(engram: &EngramWire, rank: u32, execution: &Execution) -> Payload2Engram {
    let mut files = Vec::new();
    let mut steps = Vec::new();
    let mut offset = 0u64;
    super::parse::plan_engram(
        engram,
        rank,
        COMPACT_WORLD,
        Some(execution),
        &mut files,
        &mut steps,
        &mut offset,
    )
    .unwrap_or_else(|error| panic!("rank {rank} compact Engram plan: {error}"))
}

/// A four-rank payload-2 package whose planted Engram catalog is the Wave-6
/// table-14 geometry with rank-local compact buffers.
///
/// The package is the signed two-rank ABI5 handoff fixture; this test plants
/// four rank views (clones of its two) and a synthetic Engram wire catalog on
/// top, exactly as `each_rank_bounds_its_engram_row_ids_by_its_own_head_partition`
/// plants a catalog. Nothing is authenticated; `validate_engram_geometry` is
/// the non-authenticating plan path.
fn compact_world_package() -> (PathBuf, Payload2) {
    let (dir, path) = write(&fixture_file("abi5-ple-spec-tp2.safetensors"));
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let mut p2 = Payload2::open(&path, &layout, &mut file).unwrap();
    let execution = engram_execution(COMPACT_HEADS, COMPACT_TOKENS);
    let (engram, payload_len) = wave6_t14_engram();
    let templates = [p2.rank_views[0].clone(), p2.rank_views[1].clone()];
    let mut views = Vec::with_capacity(COMPACT_WORLD);
    for rank in 0..COMPACT_WORLD as u32 {
        let mut view = templates[rank as usize % templates.len()].clone();
        view.rank = rank;
        view.body.events.push("engram_14_ready".into());
        view.body.execution = Some(execution.clone());
        view.engram = Some(compact_plan(&engram, rank, &execution));
        views.push(view);
    }
    p2.rank_views = views;
    p2.selected_rank.events.push("engram_14_ready".into());
    p2.selected_rank.execution = Some(execution);
    p2.tensor_parallel = COMPACT_WORLD as u32;
    p2.rank_ids = (0..COMPACT_WORLD as u32).collect();
    p2.payload_len = payload_len;
    p2.engram_descriptors
        .insert(vec![ENGRAM_PAYLOAD_ID; 32], payload_len);
    p2.engram_wire = Some(engram);
    p2.engram = p2.rank_views[0].engram.clone();
    (dir, p2)
}

/// The rank-local compact declaration is admitted for every rank of the head
/// partition, its plan records six staged heads, and the owned columns are the
/// recipe's strided `range(rank, 24, 4)`.
#[test]
fn compact_six_head_package_is_admitted_and_planned_on_every_rank() {
    let (dir, p2) = compact_world_package();
    p2.validate_engram_geometry()
        .expect("the compact four-rank package is admitted");
    for rank in 0..COMPACT_WORLD as u32 {
        let planned = &p2.rank_views[rank as usize]
            .engram
            .as_ref()
            .expect("rank view Engram")
            .tables[0];
        assert_eq!(planned.staged_heads, Some(6), "rank {rank} plan");
        let owned: Vec<u32> = (rank..24).step_by(COMPACT_WORLD).collect();
        assert_eq!(planned.owned_columns(), owned, "rank {rank} ownership");
        let expected: Vec<usize> = owned.iter().map(|&column| column as usize).collect();

        let catalog = crate::engram::EngramCatalog::from_payload2(&p2, rank)
            .unwrap_or_else(|error| panic!("rank {rank} catalog: {error}"));
        let table = catalog.layer(14).expect("table 14");
        assert_eq!(table.heads(), 24, "canonical geometry is unchanged");
        assert_eq!(table.staged_heads(), 6);
        assert_eq!(table.staged_columns().collect::<Vec<_>>(), expected);
        assert!(table.is_compact());
        assert_eq!(table.selected.rank, rank);

        let hasher = table.hasher(&catalog).expect("compact hasher");
        assert_eq!(hasher.heads(), 6);
        let ids = hasher.row_ids(&[0, 1, 0, 1]).expect("hash");
        assert_eq!(ids.len(), 4 * 6);
        assert!(
            !ids.contains(&crate::engram::DEAD_ROW),
            "compact emits no unowned position"
        );
        for id in ids {
            assert!(
                id < table.selected.rows,
                "row {id} inside the selected span"
            );
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn packed_prefill_engram_consumers_use_the_shared_token_extent() {
    let (dir, mut p2) = compact_world_package();
    for (name, kind) in [
        ("packed_prefill2x4", "prefill"),
        ("terminal_packed_prefill2x4", "terminal_prefill"),
    ] {
        let graph = &mut p2.selected_rank.execution.as_mut().unwrap().graphs[0];
        graph.name = name.into();
        graph.kind = kind.into();
        graph.batch_capacity = 2;
        graph.packed_token_capacity = COMPACT_TOKENS;
        // This is the rank's only consumer. Skipping its name or counting
        // batch * token rows would both refuse the four-row Engram buffers.
        p2.validate_engram_geometry().unwrap();
    }
    // Compact packed-terminal-prefill-b{B}-w{W}-p{P} and packed-prefill-b{B}-w{W}-p{P}
    // (wide and narrow): batch=4, token=2, packed=4 (4 * 2 = 8 > 4) must validate
    // against `packed` (4).
    for (name, kind) in [
        ("packed-terminal-prefill-b4-w2-p4", "terminal_prefill"),
        (
            "narrow-packed-terminal-prefill-b4-w2-p4",
            "terminal_prefill",
        ),
        ("packed-prefill-b4-w2-p4", "prefill"),
        ("narrow-packed-prefill-b4-w2-p4", "prefill"),
    ] {
        let graph = &mut p2.selected_rank.execution.as_mut().unwrap().graphs[0];
        graph.name = name.into();
        graph.kind = kind.into();
        graph.batch_capacity = 4;
        graph.token_capacity = 2;
        graph.packed_token_capacity = COMPACT_TOKENS;
        p2.validate_engram_geometry().unwrap();
    }
    // The Engram-only plan checks siblings' own signed descriptors too; a
    // four-row hash buffer may not mask an eight-row graph on rank 3.
    let graph = &mut p2.rank_views[3].body.execution.as_mut().unwrap().graphs[0];
    graph.name = "packed_prefill2x8".into();
    graph.kind = "prefill".into();
    graph.batch_capacity = 2;
    graph.token_capacity = 8;
    graph.packed_token_capacity = COMPACT_TOKENS;
    let err = p2.validate_engram_geometry().unwrap_err();
    assert!(err.to_string().contains("packed_prefill2x8"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A declared width that is neither canonical nor `canonical / world` is
/// refused by name, not treated as either layout.
#[test]
fn compact_widths_outside_the_recipe_are_refused_by_name() {
    for width in [5u64, 12] {
        let (dir, mut p2) = compact_world_package();
        let execution = engram_execution(width, COMPACT_TOKENS);
        p2.selected_rank.execution = Some(execution.clone());
        p2.rank_views[0].body.execution = Some(execution);
        let engram = Payload2Engram {
            token_map: vec![0, 1],
            pad_token_id: 0,
            compressed_vocabulary: 99_092,
            tables: vec![wave6_table14_with(0, Some(width as usize))],
        };
        p2.engram = Some(engram.clone());
        p2.rank_views[0].engram = Some(engram);
        let error = p2
            .validate_engram_geometry()
            .expect_err("a width outside the recipe");
        let message = error.to_string();
        assert!(
            message.contains(&format!("declares {width} hash column(s)")),
            "{message}"
        );
        assert!(
            message.contains("stages exactly 6") || message.contains("stages 24"),
            "{message}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A sibling rank that declares a different hash width is refused even when
/// its own buffers are internally coherent.
#[test]
fn compact_sibling_ranks_must_agree_on_the_hash_width() {
    let (dir, mut p2) = compact_world_package();
    let engram = p2.engram_wire.as_ref().expect("wire catalog").clone();
    let full_execution = engram_execution(24, COMPACT_TOKENS);
    p2.rank_views[3].body.execution = Some(full_execution.clone());
    p2.rank_views[3].engram = Some(compact_plan(&engram, 3, &full_execution));
    let error = p2
        .validate_engram_geometry()
        .expect_err("rank 3 disagrees with rank 0");
    let message = error.to_string();
    assert!(
        message.contains("stages 6 hash column(s) on rank 0 but 24 on rank 3"),
        "{message}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// The compact acceptance matrix, exercised on the decision helper directly so
/// each named refusal is reachable without a package-shaped fixture.
#[test]
fn compact_staging_acceptance_matrix_is_fail_closed() {
    let (engram, _) = wave6_t14_engram();
    let wire = &engram.tables[0];
    let (_, spans) = wave6_t14_layout();
    let (first_row, rows) = spans[0];
    let total_rows: u64 = spans.iter().map(|span| span.1).sum();

    // Full and compact are the only accepted widths.
    assert_eq!(
        super::parse::engram_staging(wire, 0, first_row, rows, 4, Some(24))
            .expect("full")
            .heads,
        24
    );
    assert_eq!(
        super::parse::engram_staging(wire, 0, first_row, rows, 4, Some(6))
            .expect("compact")
            .heads,
        6
    );
    // A missing width cannot declare compact; it plans the canonical layout.
    assert_eq!(
        super::parse::engram_staging(wire, 0, first_row, rows, 4, None)
            .expect("unshaped")
            .heads,
        24
    );

    let error =
        super::parse::engram_staging(wire, 0, first_row, rows, 1, Some(6)).expect_err("world 1");
    assert!(error.to_string().contains("stages one rank"), "{error}");

    let mut unsharded = wire.clone();
    unsharded.shards.clear();
    let error = super::parse::engram_staging(&unsharded, 0, 0, total_rows, 4, Some(6))
        .expect_err("no shards");
    assert!(error.to_string().contains("carries no shards"), "{error}");

    let mut shared = wire.clone();
    shared.shards = vec![EngramShardWire {
        rank: 0,
        first_row: 0,
        rows: total_rows,
        weights: None,
        scales: None,
    }];
    let error = super::parse::engram_staging(&shared, 0, 0, total_rows, 4, Some(6))
        .expect_err("every head fits one span");
    assert!(error.to_string().contains("head-partitioned"), "{error}");

    let error = super::parse::engram_staging(wire, 0, first_row, rows, 5, Some(6))
        .expect_err("24 does not divide 5 ranks");
    assert!(
        error.to_string().contains("do not divide 5 ranks"),
        "{error}"
    );

    // Rank 0 owns heads 0, 4, 8, 12, 16, 20; ending the span before head 20's
    // offset leaves five owned columns while six are declared.
    let before_head_20 = WAVE6_T14_OFFSETS[20];
    let error = super::parse::engram_staging(wire, 0, 0, before_head_20, 4, Some(6))
        .expect_err("declared width disagrees with owned columns");
    assert!(
        error.to_string().contains("owns 5 canonical column(s)"),
        "{error}"
    );

    let mut no_mailbox = wire.clone();
    no_mailbox.request_buffer.clear();
    let error = super::parse::engram_staging(&no_mailbox, 0, first_row, rows, 4, Some(6))
        .expect_err("no request mailbox");
    assert!(error.to_string().contains("no request mailbox"), "{error}");
}

/// The resident-warm pass walks each catalog table's selected weight plane
/// (`resident::plan` compares that signed extent with the mapping length). A
/// compact table's extent is the rank-local sticky span, one quarter of the
/// canonical plane for this four-rank world — no code in the warm path reads a
/// canonical head count.
#[test]
fn compact_catalog_warm_extent_is_the_staged_weight_plane() {
    use crate::engram::EngramCatalog;

    let (dir, p2) = compact_world_package();
    let catalog = EngramCatalog::from_payload2(&p2, 1).expect("rank 1 compact catalog");
    let table = catalog.layer(14).expect("table 14");
    let (weight_row, scale_row) = table.row_geometry();
    assert_eq!(table.staged_heads(), 6);
    assert_eq!(table.weights.bytes, table.selected.rows * weight_row);
    assert_eq!(table.scales.bytes, table.selected.rows * scale_row);
    // A rank owns six of the twenty-four columns, so its warm extent is about
    // a quarter of the whole-table plane; the exact fraction follows the
    // checkpoint's uneven primes (rank 1 owns 96,004,134 of 384,016,682 rows).
    assert_eq!(table.rows, 384_016_682);
    assert_eq!(table.selected.rows, 96_004_134);
    let whole_table_bytes = table.rows * weight_row;
    assert!(table.weights.bytes < whole_table_bytes);
    assert!(table.weights.bytes > whole_table_bytes / 5);

    // `resident::plan` compares this signed wire extent with the mapping
    // length; for compact both are `selected_rows * 256`, not the canonical
    // 24-column plane.
    let wire = p2.engram_wire.as_ref().expect("wire catalog");
    let shard = wire.tables[0]
        .shards
        .iter()
        .find(|shard| shard.rank == 1)
        .expect("rank 1 shard");
    assert_eq!(
        shard.weights.as_ref().unwrap().slice.nbytes,
        table.weights.bytes
    );
    assert_eq!(
        shard.scales.as_ref().unwrap().slice.nbytes,
        table.scales.bytes
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// The compact width is serialized only when it is compact: a 24-head plan's
/// JSON is byte-identical to the pre-compact one.
#[test]
fn full_engram_plan_json_omits_the_compact_field() {
    let full = serde_json::to_value(wave6_table14(0)).expect("full plan JSON");
    assert!(
        full.get("staged_heads").is_none(),
        "full layout must not grow a staged_heads key: {full}"
    );
    let compact = serde_json::to_value(wave6_table14_with(0, Some(6))).expect("compact plan JSON");
    assert_eq!(compact["staged_heads"], 6);
}

/// One field mutation of the shared Engram binding walk. The selected rank and
/// every sibling view take the same path; a rewrite that checks only rank 0
/// fails the rank-1 case, and a rewrite that drops a binding rule fails the
/// selected case.
#[test]
fn engram_binding_mutations_are_refused_by_name() {
    fn refusal(mutate: impl FnOnce(&mut Payload2)) -> String {
        let (dir, mut p2) = compact_world_package();
        mutate(&mut p2);
        let message = p2
            .validate_engram_geometry()
            .expect_err("mutated Engram binding")
            .to_string();
        std::fs::remove_dir_all(dir).unwrap();
        message
    }

    let message = refusal(|p2| {
        p2.selected_rank
            .execution
            .as_mut()
            .unwrap()
            .buffers
            .retain(|buffer| buffer.name != "engram_14_weights");
    });
    assert!(
        message.contains(
            "Engram table 14 names weight buffer engram_14_weights which rank 0 does not declare"
        ),
        "{message}"
    );

    let message = refusal(|p2| p2.selected_rank.events.clear());
    assert!(
        message.contains("names readiness event engram_14_ready which rank 0 does not declare"),
        "{message}"
    );

    let message = refusal(|p2| {
        let execution = p2.selected_rank.execution.as_mut().unwrap();
        execution.graphs.clear();
    });
    assert!(
        message.contains("Engram catalog has no prefill/decode/speculative/mixed consumer"),
        "{message}"
    );

    let message = refusal(|p2| {
        let execution = p2.selected_rank.execution.as_mut().unwrap();
        execution.buffers[3].reference = Some(BufferReference {
            allocation: "absent-host".into(),
            offset: Some(0),
        });
    });
    assert!(
        message.contains("names allocation absent-host which rank 0 does not declare"),
        "{message}"
    );

    let message = refusal(|p2| {
        p2.engram.as_mut().unwrap().tables[0].staged_heads = Some(24);
    });
    assert!(
        message.contains("planned 24 staged head(s)") && message.contains("has shape"),
        "{message}"
    );

    let message = refusal(|p2| {
        let execution = p2.rank_views[1].body.execution.as_mut().unwrap();
        execution
            .buffers
            .retain(|buffer| buffer.name != "engram_14_weights");
    });
    assert!(
        message.contains(
            "rank 1 Engram table 14 names weight buffer engram_14_weights which the rank does not declare"
        ),
        "{message}"
    );

    let message = refusal(|p2| {
        p2.rank_views[1].body.execution.as_mut().unwrap().buffers[3].dtype = "uint8".into();
    });
    assert!(
        message.contains("request") && message.contains("int64"),
        "{message}"
    );
}

/// Upstream's `EngramTable.prefetch_buffer` (field 16, hyperflare-inference
/// #566) is a declared field: the reader carries the name, and a table without
/// it reads as empty — the advisory path is absent, not malformed.
#[test]
fn the_prefetch_field_is_read_from_the_wire() {
    use crate::pb::{put_msg, put_str, put_u64};
    let encode = |prefetch: Option<&str>| {
        let mut hash = Vec::new();
        put_u64(&mut hash, 1, 1);
        let mut table = Vec::new();
        put_u64(&mut table, 1, 14);
        put_msg(&mut table, 7, &hash);
        put_str(&mut table, 13, "engram_14_requests");
        if let Some(name) = prefetch {
            put_str(&mut table, 16, name);
        }
        let mut engram = Vec::new();
        put_msg(&mut engram, 4, &table);
        super::parse::parse_engram(&engram).expect("Engram wire")
    };
    let with = encode(Some("engram_14_prefetch"));
    assert_eq!(with.tables[0].prefetch_buffer, "engram_14_prefetch");
    assert_eq!(with.tables[0].request_buffer, "engram_14_requests");
    assert_eq!(encode(None).tables[0].prefetch_buffer, "");
}

/// A package carrying upstream's advisory prefetch mailbox is admitted and
/// planned exactly as the same package without it: same staged heads, owned
/// columns, selected span and row ids on every rank. Ember's Engram delivery
/// never reads the mailbox, so it must not narrow or change anything.
#[test]
fn an_advisory_prefetch_mailbox_changes_no_engram_plan() {
    /// Staged heads, staged columns, selected first row and rows, row ids.
    type RankPlan = (usize, Vec<usize>, u64, u64, Vec<u64>);
    fn plans(p2: &Payload2) -> Vec<RankPlan> {
        (0..COMPACT_WORLD as u32)
            .map(|rank| {
                let catalog = crate::engram::EngramCatalog::from_payload2(p2, rank)
                    .unwrap_or_else(|error| panic!("rank {rank} catalog: {error}"));
                let table = catalog.layer(14).expect("table 14");
                let ids = table
                    .hasher(&catalog)
                    .expect("hasher")
                    .row_ids(&[0, 1, 0, 1])
                    .expect("hash");
                (
                    table.staged_heads(),
                    table.staged_columns().collect(),
                    table.selected.first_row,
                    table.selected.rows,
                    ids,
                )
            })
            .collect()
    }

    let (dir, with) = compact_world_package();
    assert_eq!(
        with.engram_wire.as_ref().unwrap().tables[0].prefetch_buffer,
        "engram_14_prefetch"
    );
    with.validate_engram_geometry()
        .expect("the package with the advisory mailbox is admitted");

    let (dir_without, mut without) = compact_world_package();
    without.engram_wire.as_mut().unwrap().tables[0]
        .prefetch_buffer
        .clear();
    without
        .validate_engram_geometry()
        .expect("the package without it is admitted");
    assert_eq!(plans(&with), plans(&without));
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(dir_without).unwrap();
}

/// The graph writes the advisory mailbox, so a declaration that would let it
/// write outside its backing, or over another Engram binding, is refused by
/// name — upstream's own binding rules.
#[test]
fn prefetch_mailbox_mutations_are_refused_by_name() {
    fn refusal(mutate: impl FnOnce(&mut Payload2)) -> String {
        let (dir, mut p2) = compact_world_package();
        mutate(&mut p2);
        let message = p2
            .validate_engram_geometry()
            .expect_err("mutated prefetch mailbox")
            .to_string();
        std::fs::remove_dir_all(dir).unwrap();
        message
    }
    fn rank0(p2: &mut Payload2) -> &mut Execution {
        p2.selected_rank.execution.as_mut().unwrap()
    }
    let staged_rows = COMPACT_TOKENS * COMPACT_HEADS;

    let message = refusal(|p2| {
        p2.engram_wire.as_mut().unwrap().tables[0].prefetch_buffer = "engram_14_requests".into();
    });
    assert!(
        message.contains("Engram prefetch buffer engram_14_requests aliases another binding"),
        "{message}"
    );

    let message = refusal(|p2| {
        rank0(p2)
            .buffers
            .retain(|buffer| buffer.name != "engram_14_prefetch");
    });
    assert!(
        message.contains(
            "Engram table 14 names prefetch buffer engram_14_prefetch which rank 0 does not declare"
        ),
        "{message}"
    );

    for slots in [2, staged_rows + 3] {
        let message = refusal(|p2| {
            let reference = rank0(p2).buffers[4].reference.clone();
            rank0(p2).buffers[4] =
                engram_buffer("engram_14_prefetch", "int64", vec![slots], 8, reference);
        });
        assert!(
            message.contains("prefetch buffer engram_14_prefetch is int64")
                && message.contains(&format!("expected int64 [3..={}]", staged_rows + 2)),
            "{slots} slots: {message}"
        );
    }

    let message = refusal(|p2| {
        rank0(p2).buffers[4].reference = Some(BufferReference {
            allocation: "host-requests".into(),
            offset: Some(u64::MAX - 8),
        });
    });
    assert!(
        message.contains("Engram prefetch buffer engram_14_prefetch"),
        "{message}"
    );

    let message = refusal(|p2| rank0(p2).buffers[4].reference = None);
    assert!(
        message.contains("Engram prefetch buffer engram_14_prefetch has no backing allocation"),
        "{message}"
    );

    let message = refusal(|p2| {
        p2.rank_views[1].body.execution.as_mut().unwrap().buffers[4].reference =
            Some(BufferReference {
                allocation: "absent-host".into(),
                offset: Some(0),
            });
    });
    assert!(
        message.contains(
            "rank 1 Engram prefetch buffer engram_14_prefetch names allocation absent-host"
        ),
        "{message}"
    );
}

/// Package-controlled Engram row and token counts are multiplied by an
/// encoding stride or the staged head count. A hostile signed catalog that
/// overflows those products must be a named manifest refusal, not a debug
/// panic or a release wrap that lets a small plane authorize huge rows.
#[test]
fn overflowing_engram_row_products_are_refused_by_name() {
    let (dir, mut p2) = compact_world_package();
    p2.engram.as_mut().unwrap().tables[0].rows = u64::MAX;
    p2.engram_wire.as_mut().unwrap().tables[0].rows = u64::MAX;
    p2.engram_wire.as_mut().unwrap().tables[0].shards[0].rows = u64::MAX;
    let message = p2
        .validate_engram_geometry()
        .expect_err("overflowing shard rows")
        .to_string();
    assert!(
        message.contains("Engram table 14 partition 0 weights byte extent overflows u64"),
        "{message}"
    );
    std::fs::remove_dir_all(dir).unwrap();

    let unsharded = |p2: &mut Payload2| {
        let rows = p2.engram.as_ref().unwrap().tables[0].rows;
        let use_at = |offset: u64, nbytes: u64| PayloadUse {
            role: 1,
            slice: PayloadSlice {
                payload_id: vec![ENGRAM_PAYLOAD_ID; 32],
                offset,
                nbytes,
            },
        };
        let table = &mut p2.engram_wire.as_mut().unwrap().tables[0];
        table.shards.clear();
        table.weights = Some(use_at(0, rows * 256));
        table.scales = Some(use_at(rows * 256, rows * 8));
    };

    let (dir, mut p2) = compact_world_package();
    unsharded(&mut p2);
    p2.engram.as_mut().unwrap().tables[0].rows = u64::MAX;
    let message = p2
        .validate_engram_geometry()
        .expect_err("overflowing table rows")
        .to_string();
    assert!(
        message.contains("Engram table 14 weights byte extent overflows u64"),
        "{message}"
    );
    std::fs::remove_dir_all(dir).unwrap();

    let (dir, mut p2) = compact_world_package();
    unsharded(&mut p2);
    p2.engram.as_mut().unwrap().tables[0].selected_rows = u64::MAX;
    let message = p2
        .validate_engram_geometry()
        .expect_err("overflowing selected rows")
        .to_string();
    assert!(
        message.contains("Engram table 14 selected weights byte extent overflows u64"),
        "{message}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn overflowing_engram_token_head_products_are_refused_by_name() {
    let (dir, mut p2) = compact_world_package();
    p2.selected_rank
        .execution
        .as_mut()
        .unwrap()
        .graphs[0]
        .token_capacity = u64::MAX;
    let message = p2
        .validate_engram_geometry()
        .expect_err("overflowing token-by-head rows")
        .to_string();
    assert!(
        message.contains("Engram table 14 token-by-staged-head row count overflows u64"),
        "{message}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}
