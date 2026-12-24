//! Bit-exact parity tests and paired DSV4.1 contract-staging benchmarks for
//! [`CompiledContractCache`] and the compiled ladder, packed-prefill,
//! exact-resume, and single-rung upcast stagers.

use std::collections::HashSet;
use std::hint::black_box;
use std::time::Instant;

use ember_core::stage_contract::{indexing, SlotMask};
use sha2::{Digest, Sha256};

use super::*;

fn assert_report_eq(label: &str, a: &Report, b: &Report) {
    assert_eq!(a.graph, b.graph, "{label}: graph");
    assert_eq!(a.bytes, b.bytes, "{label}: bytes");
    assert_eq!(a.skipped, b.skipped, "{label}: skipped");
    assert_eq!(a.sample, b.sample, "{label}: sample");
    assert_eq!(a.pending_input, b.pending_input, "{label}: pending_input");
    assert_eq!(a.prompt_start, b.prompt_start, "{label}: prompt_start");
    assert_eq!(a.prompt_end, b.prompt_end, "{label}: prompt_end");
    assert_eq!(a.frame, b.frame, "{label}: frame");
    assert_eq!(a.sequence, b.sequence, "{label}: sequence");
    assert_eq!(a.boundary, b.boundary, "{label}: boundary");
}

fn assert_frame_eq(label: &str, a: &Frame, b: &Frame) {
    assert_eq!(a.launches, b.launches, "{label}: launches");
    assert_eq!(
        a.launch_streams, b.launch_streams,
        "{label}: launch_streams"
    );
    assert_eq!(a.host.len(), b.host.len(), "{label}: host len");
    assert_eq!(a.unresolved, b.unresolved, "{label}: unresolved");
    assert_eq!(a.writes.len(), b.writes.len(), "{label}: writes len");
    for (idx, (wa, wb)) in a.writes.iter().zip(b.writes.iter()).enumerate() {
        assert_eq!(wa.launch, wb.launch, "{label}: write[{idx}].launch");
        assert_eq!(wa.buffer, wb.buffer, "{label}: write[{idx}].buffer");
        assert_eq!(wa.offset, wb.offset, "{label}: write[{idx}].offset");
        assert_eq!(wa.alloc, wb.alloc, "{label}: write[{idx}].alloc");
        assert_eq!(wa.len, wb.len, "{label}: write[{idx}].len");
        assert_eq!(wa.data, wb.data, "{label}: write[{idx}].data");
        assert_eq!(wa.addr, wb.addr, "{label}: write[{idx}].addr");
        assert_eq!(
            wa.synchronous, wb.synchronous,
            "{label}: write[{idx}].synchronous"
        );
        assert_eq!(wa.stream, wb.stream, "{label}: write[{idx}].stream");
    }
}

fn assert_stage_parity(
    label: &str,
    uncompiled: &(Frame, Vec<Report>),
    compiled: &(Frame, Vec<Report>),
) {
    assert_frame_eq(label, &uncompiled.0, &compiled.0);
    assert_eq!(uncompiled.1.len(), compiled.1.len(), "{label}: reports len");
    for (idx, (ra, rb)) in uncompiled.1.iter().zip(compiled.1.iter()).enumerate() {
        assert_report_eq(&format!("{label}[{idx}]"), ra, rb);
    }
}

fn hash_frame_and_reports(h: &mut Sha256, frame: &Frame, reports: &[Report]) {
    h.update((frame.launches as u64).to_le_bytes());
    h.update((frame.writes.len() as u64).to_le_bytes());
    for w in &frame.writes {
        h.update((w.launch as u64).to_le_bytes());
        h.update((w.buffer.len() as u64).to_le_bytes());
        h.update(w.buffer.as_bytes());
        h.update(w.offset.to_le_bytes());
        if let Some(ref alloc) = w.alloc {
            h.update([1u8]);
            h.update((alloc.len() as u64).to_le_bytes());
            h.update(alloc.as_bytes());
        } else {
            h.update([0u8]);
        }
        h.update((w.len as u64).to_le_bytes());
        if let Some(ref data) = w.data {
            h.update([1u8]);
            h.update(data);
        } else {
            h.update([0u8]);
        }
        h.update(w.addr.to_le_bytes());
        h.update([u8::from(w.synchronous)]);
    }
    h.update((reports.len() as u64).to_le_bytes());
    for r in reports {
        h.update((r.graph.len() as u64).to_le_bytes());
        h.update(r.graph.as_bytes());
        h.update((r.bytes as u64).to_le_bytes());
        h.update((r.skipped.len() as u64).to_le_bytes());
        for s in &r.skipped {
            h.update((s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update([u8::from(r.sample), u8::from(r.pending_input)]);
        h.update((r.prompt_start as u64).to_le_bytes());
        h.update((r.prompt_end as u64).to_le_bytes());
        h.update((r.frame as u64).to_le_bytes());
        h.update(r.sequence.to_le_bytes());
        if let Some(boundary) = r.boundary {
            h.update([1u8]);
            h.update((boundary as u64).to_le_bytes());
        } else {
            h.update([0u8]);
        }
    }
}

fn digest_hex(h: Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Real committed 171-graph signed DSV4.1 terminal-prefill contract paired with
/// the real signed `gb202-manifest.bin` `LoadPlan` (augmented with any contract
/// buffers declared by the 171-graph model and a `narrow-resume16` graph if the
/// export predates embedded narrow-resume).
struct Dsv41Fixture {
    pkg: PackageContracts,
    plan: LoadPlan,
    packed_prefill_graph: String,
    encoder_prefill_graph: String,
    narrow_resume_graph: String,
    upcast_prefill_graph: String,
    restore_graph: String,
    snapshot_graph: String,
}

fn dsv41_terminal_171_fixture() -> Dsv41Fixture {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin"))
        .expect("read fixtures/gb202-manifest.bin");
    let man = ember_core::Manifest::parse(&raw).expect("parse gb202 manifest");
    let dir = man.directory().expect("gb202 directory");
    let mut plan = ember_core::LoadPlan::build(&dir).expect("build gb202 LoadPlan");

    let mut model = terminal_39dbfb93_contract();
    model.cache.page_tokens = 128;

    let concurrency = 64u64;
    let packed_cap = 4096u64;
    let page_cols = 512u64;
    let state_cols = 8u64;
    plan.concurrency = concurrency;

    let state_alloc = plan
        .allocations
        .first()
        .map(|a| a.name.clone())
        .unwrap_or_else(|| "state".to_string());
    if plan.allocations.is_empty() {
        plan.allocations.push(ember_core::plan::Allocation {
            name: state_alloc.clone(),
            va: 0x1000_0000,
            size: 1 << 30,
            declared: 1 << 30,
            storage: state_alloc.clone(),
            extents: 1,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        });
    }
    let mut next_offset = plan
        .buffers
        .iter()
        .filter(|b| b.device.as_deref() == Some(state_alloc.as_str()))
        .filter_map(|b| b.offset.map(|o| o.saturating_add(b.capacity)))
        .max()
        .unwrap_or(0);
    next_offset = (next_offset + 255) & !255;

    fn upsert_buf(
        buffers: &mut Vec<ember_core::plan::BufferBinding>,
        state_alloc: &str,
        next_offset: &mut u64,
        name: &str,
        dtype: &str,
        shape: Vec<u64>,
    ) {
        let width: u64 = match dtype {
            "int64" => 8,
            "int32" | "float32" => 4,
            _ => 1,
        };
        let cap = shape.iter().product::<u64>().saturating_mul(width);
        if let Some(existing) = buffers.iter_mut().find(|b| b.name == name) {
            existing.dtype = dtype.to_string();
            existing.shape = shape;
            existing.capacity = cap;
            if existing.device.is_none() {
                existing.device = Some(state_alloc.to_string());
            }
            if existing.offset.is_none() {
                existing.offset = Some(*next_offset);
                *next_offset += (cap + 255) & !255;
            }
        } else {
            let cur = *next_offset;
            *next_offset += (cap + 255) & !255;
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some(state_alloc.to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
        }
    }

    for (name, dtype, shape) in [
        ("token_ids", "int64", vec![packed_cap]),
        ("positions", "int64", vec![packed_cap, 3]),
        ("vision_token_indices", "int32", vec![packed_cap]),
        ("vision_feature_slot", "int32", vec![concurrency]),
        ("row_slot_ids", "int32", vec![concurrency]),
        ("row_generations", "int64", vec![concurrency]),
        ("query_lengths", "int32", vec![concurrency]),
        ("consumed_tokens", "int32", vec![concurrency]),
        ("sample_enabled", "int32", vec![concurrency]),
        ("live_rows", "int32", vec![1]),
        ("page_tables", "int32", vec![concurrency, page_cols]),
        ("request_state_rows", "int64", vec![concurrency, state_cols]),
        ("request_pending_token", "int64", vec![concurrency]),
        ("sampling_grammar_mask", "int32", vec![concurrency, 4096]),
        ("admission_grammar_mask", "int32", vec![concurrency, 4096]),
        ("admission_grammar_enabled", "int32", vec![concurrency]),
        ("frame_index", "int32", vec![1]),
        ("submission_sequence", "int64", vec![1]),
        ("completion_records", "int64", vec![2, concurrency, 16]),
        ("sampling_parameters", "float32", vec![6]),
    ] {
        upsert_buf(
            &mut plan.buffers,
            &state_alloc,
            &mut next_offset,
            name,
            dtype,
            shape,
        );
    }

    // Ensure every input buffer referenced by the 171 signed graphs exists in
    // `plan.buffers` with a realistic shape so no required input is skipped.
    let existing_names: HashSet<String> = plan.buffers.iter().map(|b| b.name.clone()).collect();
    let mut extra: Vec<(String, u64)> = Vec::new();
    let mut seen_extra = HashSet::new();
    for g in &model.graphs {
        for inp in &g.inputs {
            if !existing_names.contains(&inp.name) && seen_extra.insert(inp.name.clone()) {
                extra.push((inp.name.clone(), inp.indexing));
            }
        }
    }
    for (name, idx) in extra {
        let (dtype, shape) = match idx {
            indexing::PACKED_TOKEN => ("int64", vec![packed_cap]),
            indexing::REQUEST_ROW => ("int64", vec![concurrency, state_cols]),
            indexing::SUBMISSION_ROW | indexing::ACTIVE_ROW => ("int64", vec![concurrency]),
            _ => ("int64", vec![32]),
        };
        upsert_buf(
            &mut plan.buffers,
            &state_alloc,
            &mut next_offset,
            &name,
            dtype,
            shape,
        );
    }

    // Pad up to ~220 total buffer bindings like a shipped DSV4.1 package so
    // `plan.buffers` linear-scan costs match production.
    let mut pad_idx = 0usize;
    while plan.buffers.len() < 220 {
        let name = format!("aux_runtime_scratch_{pad_idx:03}");
        upsert_buf(
            &mut plan.buffers,
            &state_alloc,
            &mut next_offset,
            &name,
            "int64",
            vec![concurrency],
        );
        pad_idx += 1;
    }

    if let Some(alloc) = plan.allocations.first_mut() {
        alloc.size = alloc.size.max(next_offset + 4096);
        alloc.declared = alloc.declared.max(alloc.size);
    }

    // Ensure a RESUME graph suitable for multi-lane `resume_batch` exists.
    let narrow_resume_graph = if let Some(g) = model
        .graphs
        .iter()
        .find(|g| g.kind == kind::RESUME && g.name.contains("16"))
    {
        g.name.clone()
    } else {
        let make_input =
            |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
                name: name.to_string(),
                source,
                indexing: idx,
                value_offset: 0,
                padding,
                tensor: None,
            };
        model.graphs.push(ember_core::GraphContract {
            name: "narrow-resume16".to_string(),
            kind: kind::RESUME,
            state_rows_per_request: state_cols,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                make_input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
                make_input("row_generations", 3, indexing::SUBMISSION_ROW, 0),
                make_input("consumed_tokens", 19, indexing::SUBMISSION_ROW, 0),
                make_input("sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
                make_input("live_rows", 4, indexing::SCALAR, 0),
                make_input("page_tables", 14, indexing::REQUEST_ROW, -1),
                make_input("request_state_rows", 15, indexing::REQUEST_ROW, 0),
                make_input("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
                make_input("sampling_parameters", 23, indexing::SCALAR, 0),
                make_input("frame_index", 1, indexing::SCALAR, 0),
                make_input("submission_sequence", 1, indexing::SCALAR, 0),
            ],
        });
        "narrow-resume16".to_string()
    };

    if model.cache.page_tables.is_empty() {
        model
            .cache
            .page_tables
            .push(ember_core::contract::PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            });
    }

    let packed_prefill_graph = model
        .graphs
        .iter()
        .find(|g| g.name == "terminal_prefill4096")
        .or_else(|| {
            model
                .graphs
                .iter()
                .find(|g| g.kind == kind::TERMINAL_PREFILL)
        })
        .expect("terminal prefill graph in 171-graph contract")
        .name
        .clone();
    let encoder_prefill_graph = model
        .graphs
        .iter()
        .find(|g| g.name == "prefill4096")
        .or_else(|| model.graphs.iter().find(|g| g.kind == kind::PREFILL))
        .expect("encoder prefill graph in 171-graph contract")
        .name
        .clone();
    let upcast_prefill_graph = model
        .graphs
        .iter()
        .find(|g| g.name == "terminal_prefill1024")
        .map(|g| g.name.clone())
        .unwrap_or_else(|| packed_prefill_graph.clone());
    let restore_graph = model
        .graphs
        .iter()
        .find(|g| g.name == "restore1")
        .or_else(|| model.graphs.iter().find(|g| g.kind == kind::RESTORE))
        .expect("restore graph in 171-graph contract")
        .name
        .clone();
    let snapshot_graph = model
        .graphs
        .iter()
        .find(|g| g.name == "snapshot1")
        .or_else(|| model.graphs.iter().find(|g| g.kind == kind::SNAPSHOT))
        .expect("snapshot graph in 171-graph contract")
        .name
        .clone();

    let mut pkg = prefill_chunk_tests::package(Vec::new(), 131_072);
    pkg.path = std::path::PathBuf::from("dsv41-terminal-39dbfb93-test.safetensors");
    pkg.model = model;
    pkg.frontend.eos_token_ids = vec![1, 2];
    pkg.serving_page_tokens = 128;

    Dsv41Fixture {
        pkg,
        plan,
        packed_prefill_graph,
        encoder_prefill_graph,
        narrow_resume_graph,
        upcast_prefill_graph,
        restore_graph,
        snapshot_graph,
    }
}

fn make_pages(count: usize, base: i32) -> Vec<i32> {
    (0..count).map(|i| base + i as i32).collect()
}

#[test]
fn cp4_closing_window_keeps_its_graph_and_samples_only_the_final_token() {
    let mut f = dsv41_terminal_171_fixture();
    let mut terminal = f
        .pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == "terminal_prefill2048")
        .unwrap()
        .clone();
    let cp_name = "cp4_terminal_prefill2048";
    cp_name.clone_into(&mut terminal.name);
    f.pkg.model.graphs.push(terminal);
    let ids: Vec<u32> = (0..5633).collect();
    let pages = make_pages(45, 0);
    let placement = Placement {
        slot: 3,
        state_slot: 24,
        execution_rows: 8,
        page_base: 0,
        pages: &pages,
        backed_pages: Some(2048),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };
    let names = ["prefill4096", cp_name];
    let windows = [Some((0, 4096)), Some((4096, ids.len()))];
    let sampling = ember_core::stage::Sampling::default();
    let uncached = ladder(
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &sampling,
        &[],
        &windows,
        placement.clone(),
    )
    .unwrap();
    let cached = ladder_compiled(
        &mut CompiledContractCache::default(),
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &sampling,
        &[],
        &windows,
        placement,
    )
    .unwrap();
    assert_stage_parity(cp_name, &uncached, &cached);
    let [encoder, terminal] = cached.1.as_slice() else {
        panic!("expected one encoder and one CP4 terminal");
    };
    assert!(!encoder.sample);
    assert_eq!(terminal.graph, cp_name);
    assert!(terminal.sample);
    assert_eq!(
        (terminal.prompt_start, terminal.prompt_end),
        (4096, ids.len())
    );
}

#[test]
fn compiled_ladder_matches_uncompiled_bit_for_bit_on_171_graph_dsv41_contract() {
    let f = dsv41_terminal_171_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let mut cache = CompiledContractCache::default();

    // 1. Short 1-rung prompt (`init1 -> prefill128 -> snapshot1`), cold + warm.
    let short_ids: Vec<u32> = (100..196).collect();
    let short_pages = make_pages(4, 0);
    let short_names = ["init1", "prefill128", f.snapshot_graph.as_str()];
    let short_windows = [None, Some((0, short_ids.len())), None];
    let short_placement = Placement {
        slot: 3,
        state_slot: 24,
        execution_rows: 8,
        page_base: 0,
        pages: &short_pages,
        backed_pages: Some(2048),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };
    let expected_short = ladder(
        &f.pkg,
        &f.plan,
        &short_names,
        &short_ids,
        None,
        64,
        &sampling,
        &[],
        &short_windows,
        short_placement.clone(),
    )
    .expect("uncompiled short ladder");
    for pass in ["cold", "warm"] {
        let got = ladder_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            &short_names,
            &short_ids,
            None,
            64,
            &sampling,
            &[],
            &short_windows,
            short_placement.clone(),
        )
        .expect("compiled short ladder");
        assert_stage_parity(&format!("short_1rung_{pass}"), &expected_short, &got);
    }

    // 2. 64K 18-rung terminal-deferred DSV4.1 ladder.
    let prompt_64k: Vec<u32> = (0..65_536u32).map(|i| (i % 50_000) + 10).collect();
    let pages_64k = make_pages(514, 0);
    let mut names_64k: Vec<&str> = Vec::with_capacity(18);
    let mut windows_64k: Vec<Option<(usize, usize)>> = Vec::with_capacity(18);
    names_64k.push("init1");
    windows_64k.push(None);
    for chunk in 0..16 {
        names_64k.push(f.packed_prefill_graph.as_str());
        windows_64k.push(Some((chunk * 4096, (chunk + 1) * 4096)));
    }
    names_64k.push(f.snapshot_graph.as_str());
    windows_64k.push(None);
    let placement_64k = Placement {
        slot: 5,
        state_slot: 40,
        execution_rows: 8,
        page_base: 0,
        pages: &pages_64k,
        backed_pages: Some(4096),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: Some(0),
    };
    let expected_64k = ladder(
        &f.pkg,
        &f.plan,
        &names_64k,
        &prompt_64k,
        None,
        128,
        &sampling,
        &[],
        &windows_64k,
        placement_64k.clone(),
    )
    .expect("uncompiled 64k ladder");
    assert!(
        expected_64k
            .1
            .iter()
            .any(|r| r.graph == f.encoder_prefill_graph),
        "64k ladder should exercise terminal-prefill deferral into encoder chunks"
    );
    let got_64k = ladder_compiled(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names_64k,
        &prompt_64k,
        None,
        128,
        &sampling,
        &[],
        &windows_64k,
        placement_64k,
    )
    .expect("compiled 64k ladder");
    assert_stage_parity("ladder_64k_18rung_terminal", &expected_64k, &got_64k);

    // 3. Prefix-cache restore + 2-chunk suffix ladder.
    let prompt_8k: Vec<u32> = (0..8192u32).map(|i| (i % 30_000) + 7).collect();
    let pages_8k = make_pages(70, 128);
    let resume_hit = Resume {
        prefix_len: 4096,
        prefix_slot: 17,
        snapshot_slot: 22,
        generation: 9,
        page_base: 128,
    };
    let restore_names = [
        f.restore_graph.as_str(),
        f.upcast_prefill_graph.as_str(),
        f.upcast_prefill_graph.as_str(),
        f.snapshot_graph.as_str(),
    ];
    let restore_windows = [None, Some((4096, 6144)), Some((6144, 8192)), None];
    let restore_placement = Placement {
        slot: 7,
        state_slot: 56,
        execution_rows: 8,
        page_base: 128,
        pages: &pages_8k,
        backed_pages: Some(4096),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };
    let expected_restore = ladder_with_audio(
        &f.pkg,
        &f.plan,
        &restore_names,
        &prompt_8k,
        Some(resume_hit),
        64,
        &sampling,
        &[],
        None,
        &restore_windows,
        restore_placement.clone(),
    )
    .expect("uncompiled restore ladder");
    let got_restore = ladder_with_audio_compiled(
        &mut cache,
        &f.pkg,
        &f.plan,
        &restore_names,
        &prompt_8k,
        Some(resume_hit),
        64,
        &sampling,
        &[],
        None,
        &restore_windows,
        restore_placement.clone(),
    )
    .expect("compiled restore ladder");
    assert_stage_parity("restore_suffix_ladder", &expected_restore, &got_restore);

    // 4. Reply-continue `ladder_at_sequence_compiled` vs `ladder_at_sequence`.
    let rc_resume = Resume {
        prefix_len: 0,
        prefix_slot: 1,
        snapshot_slot: 19,
        generation: 14,
        page_base: 128,
    };
    let rc_names = [f.snapshot_graph.as_str()];
    let rc_windows = [Some((8192, 8192))];
    let expected_rc = ladder_at_sequence(
        &f.pkg,
        &f.plan,
        &rc_names,
        &prompt_8k,
        Some(rc_resume),
        1,
        &sampling,
        &rc_windows,
        restore_placement.clone(),
        77,
    )
    .expect("uncompiled reply-continue snapshot");
    let got_rc = ladder_at_sequence_compiled(
        &mut cache,
        &f.pkg,
        &f.plan,
        &rc_names,
        &prompt_8k,
        Some(rc_resume),
        1,
        &sampling,
        &rc_windows,
        restore_placement,
        77,
    )
    .expect("compiled reply-continue snapshot");
    assert_stage_parity("reply_continue_snapshot", &expected_rc, &got_rc);

    // 5. Grammar-constrained ladder parity (compiled vs uncompiled).
    let mut g_pkg = f.pkg.clone();
    let make_input = |name: &str, source: u64, idx: u64, padding: i64| ember_core::ContractInput {
        name: name.to_string(),
        source,
        indexing: idx,
        value_offset: 0,
        padding,
        tensor: None,
    };
    g_pkg.model.graphs.push(ember_core::GraphContract {
        name: "grammar_init1".to_string(),
        kind: kind::INIT,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            make_input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            make_input("admission_grammar_mask", 29, indexing::ACTIVE_ROW, 0),
            make_input("admission_grammar_enabled", 30, indexing::ACTIVE_ROW, 0),
        ],
    });
    g_pkg.model.graphs.push(ember_core::GraphContract {
        name: "grammar_prefill128".to_string(),
        kind: kind::TERMINAL_PREFILL,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            make_input("token_ids", 7, indexing::PACKED_TOKEN, 0),
            make_input("positions", 10, indexing::PACKED_TOKEN, 0),
            make_input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
            make_input("sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
            make_input("page_tables", 14, indexing::REQUEST_ROW, -1),
            make_input("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
        ],
    });
    let mask_words = vec![0x55AA_33CCu32; 4096];
    let g_names = ["grammar_init1", "grammar_prefill128"];
    let g_windows = [None, Some((0, short_ids.len()))];
    let expected_gram = ladder_with_grammar(
        &g_pkg,
        &f.plan,
        &g_names,
        &short_ids,
        None,
        32,
        &sampling,
        &[],
        &g_windows,
        short_placement.clone(),
        Some((&mask_words, true)),
    )
    .expect("uncompiled grammar ladder");
    let got_gram = plan::ladder_with_audio_and_grammar_impl(
        Some(&mut cache),
        &g_pkg,
        &f.plan,
        &g_names,
        &short_ids,
        None,
        32,
        &sampling,
        &[],
        None,
        &g_windows,
        short_placement,
        Some((&mask_words, true)),
        1,
    )
    .expect("compiled grammar ladder");
    assert_stage_parity("grammar_ladder", &expected_gram, &got_gram);
}

#[test]
fn compiled_batch_and_single_rung_match_uncompiled_bit_for_bit() {
    let f = dsv41_terminal_171_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let alt_sampling = ember_core::stage::Sampling {
        temperature: 0.25,
        top_p: 0.5,
        ..Default::default()
    };
    let eos = [1u32, 2u32];
    let mut cache = CompiledContractCache::default();

    let token_pool: Vec<Vec<u32>> = (0..36)
        .map(|i| (0..96u32).map(|t| 100 + (i as u32) * 100 + t).collect())
        .collect();
    let page_pool: Vec<Vec<i32>> = (0..36i32).map(|i| make_pages(6, i * 8)).collect();

    // 1. `prefill_batch_compiled` vs `prefill_batch`: C16 (inline stack lanes)
    // and C36 (heap lane fallback), sampling & non-sampling, permuted slots.
    for (lane_count, graph, sample_all, mask) in [
        (
            16usize,
            f.packed_prefill_graph.as_str(),
            true,
            SlotMask::EMPTY,
        ),
        (
            16usize,
            f.encoder_prefill_graph.as_str(),
            false,
            SlotMask::EMPTY,
        ),
        (
            36usize,
            f.packed_prefill_graph.as_str(),
            true,
            SlotMask::ALL,
        ),
    ] {
        let lanes: Vec<PrefillBatchLaneRef<'_>> = (0..lane_count)
            .map(|i| {
                let slot = ((i * 7 + 3) % 60) as i64;
                PrefillBatchLaneRef {
                    slot,
                    state_slot: slot * 8,
                    generation: 10 + i as i64,
                    consumed: (i as i64) * 128,
                    tokens: &token_pool[i],
                    pages: &page_pool[i],
                    sample: sample_all && (i % 3 != 0 || lane_count == 36),
                    sampling: &sampling,
                    budget: 256,
                    eos_count: eos.len(),
                }
            })
            .collect();
        let expected = prefill_batch(&f.pkg, &f.plan, graph, &lanes, &eos, 41, 8, mask)
            .expect("uncompiled prefill_batch");
        let got = prefill_batch_compiled(
            &mut cache, &f.pkg, &f.plan, graph, &lanes, &eos, 41, 8, mask,
        )
        .expect("compiled prefill_batch");
        assert_frame_eq(
            &format!("prefill_batch_{lane_count}_{graph}"),
            &expected.0,
            &got.0,
        );
        assert_report_eq(
            &format!("prefill_batch_{lane_count}_{graph}"),
            &expected.1,
            &got.1,
        );
    }

    // Error parity for `prefill_batch_compiled`: missing graph, wrong kind, empty lanes, zero-token lane.
    assert_eq!(
        prefill_batch(
            &f.pkg,
            &f.plan,
            "no_such_graph",
            &[],
            &eos,
            1,
            8,
            SlotMask::EMPTY
        )
        .unwrap_err()
        .to_string(),
        prefill_batch_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            "no_such_graph",
            &[],
            &eos,
            1,
            8,
            SlotMask::EMPTY,
        )
        .unwrap_err()
        .to_string()
    );
    assert_eq!(
        prefill_batch(
            &f.pkg,
            &f.plan,
            f.snapshot_graph.as_str(),
            &[],
            &eos,
            1,
            8,
            SlotMask::EMPTY
        )
        .unwrap_err()
        .to_string(),
        prefill_batch_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            f.snapshot_graph.as_str(),
            &[],
            &eos,
            1,
            8,
            SlotMask::EMPTY,
        )
        .unwrap_err()
        .to_string()
    );
    assert_eq!(
        prefill_batch(
            &f.pkg,
            &f.plan,
            f.packed_prefill_graph.as_str(),
            &[],
            &eos,
            1,
            8,
            SlotMask::EMPTY
        )
        .unwrap_err()
        .to_string(),
        prefill_batch_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            f.packed_prefill_graph.as_str(),
            &[],
            &eos,
            1,
            8,
            SlotMask::EMPTY,
        )
        .unwrap_err()
        .to_string()
    );

    // 2. `resume_batch_compiled` vs `resume_batch`: C16 (inline) & C36 (heap).
    for (lane_count, mask) in [(16usize, SlotMask::EMPTY), (36usize, SlotMask::ALL)] {
        let lanes: Vec<ResumeBatchLaneRef<'_>> = (0..lane_count)
            .map(|i| {
                let slot = ((i * 5 + 1) % 60) as i64;
                ResumeBatchLaneRef {
                    slot,
                    state_slot: slot * 8,
                    generation: 20 + i as i64,
                    consumed: 512 + (i as i64) * 64,
                    pages: &page_pool[i],
                    sampling: &sampling,
                    budget: 128,
                    eos_count: eos.len(),
                }
            })
            .collect();
        let expected = resume_batch(
            &f.pkg,
            &f.plan,
            f.narrow_resume_graph.as_str(),
            &lanes,
            &eos,
            55,
            8,
            mask,
        )
        .expect("uncompiled resume_batch");
        let got = resume_batch_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            f.narrow_resume_graph.as_str(),
            &lanes,
            &eos,
            55,
            8,
            mask,
        )
        .expect("compiled resume_batch");
        assert_frame_eq(&format!("resume_batch_{lane_count}"), &expected.0, &got.0);
        assert_report_eq(&format!("resume_batch_{lane_count}"), &expected.1, &got.1);
    }

    // Shared-sampling disagreement error parity on `resume_batch_compiled`
    // using a RESUME graph that explicitly binds a shared scalar sampler input.
    let mut shared_pkg = f.pkg.clone();
    shared_pkg.model.graphs.push(ember_core::GraphContract {
        name: "resume_shared_sampling16".to_string(),
        kind: kind::RESUME,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: vec![
            ember_core::ContractInput {
                name: "row_slot_ids".to_string(),
                source: 2,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ember_core::ContractInput {
                name: "sampling_parameters".to_string(),
                source: 23,
                indexing: indexing::SCALAR,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
        ],
    });
    let disagree = [
        ResumeBatchLaneRef {
            slot: 0,
            state_slot: 0,
            generation: 1,
            consumed: 256,
            pages: &page_pool[0],
            sampling: &sampling,
            budget: 64,
            eos_count: eos.len(),
        },
        ResumeBatchLaneRef {
            slot: 1,
            state_slot: 8,
            generation: 2,
            consumed: 256,
            pages: &page_pool[1],
            sampling: &alt_sampling,
            budget: 64,
            eos_count: eos.len(),
        },
    ];
    assert_eq!(
        resume_batch(
            &shared_pkg,
            &f.plan,
            "resume_shared_sampling16",
            &disagree,
            &eos,
            56,
            8,
            SlotMask::EMPTY
        )
        .unwrap_err()
        .to_string(),
        resume_batch_compiled(
            &mut cache,
            &shared_pkg,
            &f.plan,
            "resume_shared_sampling16",
            &disagree,
            &eos,
            56,
            8,
            SlotMask::EMPTY,
        )
        .unwrap_err()
        .to_string()
    );

    // 3. `prefill_single_rung_compiled` vs `prefill_single_rung`: sampling & non-sampling.
    let prompt_2k: Vec<u32> = (0..2048u32).map(|i| 50 + i).collect();
    let pages_2k = make_pages(18, 32);
    for (sample, graph, consumed) in [
        (true, f.upcast_prefill_graph.as_str(), 1024i64),
        (false, f.encoder_prefill_graph.as_str(), 0i64),
    ] {
        let lane = PrefillBatchLaneRef {
            slot: 9,
            state_slot: 72,
            generation: 33,
            consumed,
            tokens: &prompt_2k[consumed as usize..consumed as usize + 1024],
            pages: &pages_2k,
            sample,
            sampling: &sampling,
            budget: 128,
            eos_count: eos.len(),
        };
        let expected = prefill_single_rung(&f.pkg, &f.plan, graph, &lane, &prompt_2k, &eos, 88, 8)
            .expect("uncompiled prefill_single_rung");
        let got = prefill_single_rung_compiled(
            &mut cache, &f.pkg, &f.plan, graph, &lane, &prompt_2k, &eos, 88, 8,
        )
        .expect("compiled prefill_single_rung");
        assert_frame_eq(&format!("single_rung_{sample}"), &expected.0, &got.0);
        assert_report_eq(&format!("single_rung_{sample}"), &expected.1, &got.1);
    }
}

#[test]
fn coexec_terminal_prefill_stages_the_whole_sampling_window_on_all_single_rung_paths() {
    let mut f = dsv41_terminal_171_fixture();
    let mut cache = CompiledContractCache::default();
    let sampling = ember_core::stage::Sampling::default();
    let ids: Vec<u32> = (100..1636).collect();
    let pages = make_pages(16, 32);
    let eos = &f.pkg.frontend.eos_token_ids;
    for width in [256, 512, 1024] {
        for suffix in ["", "-no-mtp"] {
            let native = format!("terminal_prefill{width}{suffix}");
            let name = format!("coexec_{native}");
            let mut graph = f
                .pkg
                .model
                .graphs
                .iter()
                .find(|g| g.name == native)
                .unwrap()
                .clone();
            graph.name.clone_from(&name);
            f.pkg.model.graphs.push(graph);

            for rows in [TERMINAL_PREFILL_MIN_TOKENS, width] {
                let start = ids.len() - rows;
                let lane = PrefillBatchLaneRef {
                    slot: 5,
                    state_slot: 40,
                    generation: 17,
                    consumed: start as i64,
                    tokens: &ids[start..],
                    pages: &pages,
                    sample: true,
                    sampling: &sampling,
                    budget: 64,
                    eos_count: eos.len(),
                };
                let (expected, mut report) =
                    prefill_single_rung(&f.pkg, &f.plan, &native, &lane, &ids, eos, 37, 8).unwrap();
                assert!(report.sample && !report.pending_input && report.boundary.is_none());
                assert_eq!((report.prompt_start, report.prompt_end), (start, ids.len()));
                assert!(expected.writes.iter().any(|w| {
                    w.buffer == "request_pending_token"
                        && w.offset == 5 * 8
                        && w.data.as_deref() == Some(&[0xff; 8][..])
                }));
                report.graph.clone_from(&name);

                let (compiled, actual) = prefill_single_rung_compiled(
                    &mut cache, &f.pkg, &f.plan, &name, &lane, &ids, eos, 37, 8,
                )
                .unwrap();
                assert_frame_eq(&name, &expected, &compiled);
                assert_report_eq(&name, &report, &actual);
                let (frame, deferred, direct) = stage_single_prefill_rung_compiled_deferred(
                    &mut cache, &f.pkg, &f.plan, &name, &lane, &ids, eos, 37, 8,
                )
                .unwrap();
                assert!(direct && frame.writes.is_empty(), "{name}");
                assert_report_eq(&name, &report, &deferred);
            }
        }
    }

    // The shared token buffer is wider than the capture. Neither that spare
    // space nor a shorter non-sampling prefix permits a partial terminal run.
    for (rows, sample, remaining) in [
        (128, true, 0),
        (257, true, 0),
        (256, false, 0),
        (200, true, 1),
    ] {
        let start = ids.len() - rows - remaining;
        let lane = PrefillBatchLaneRef {
            slot: 5,
            state_slot: 40,
            generation: 17,
            consumed: start as i64,
            tokens: &ids[start..start + rows],
            pages: &pages,
            sample,
            sampling: &sampling,
            budget: 64,
            eos_count: eos.len(),
        };
        let name = "coexec_terminal_prefill256";
        assert!(stage_single_prefill_rung_compiled_deferred(
            &mut cache, &f.pkg, &f.plan, name, &lane, &ids, eos, 37, 8,
        )
        .is_err());
        assert!(prefill_single_rung_compiled(
            &mut cache, &f.pkg, &f.plan, name, &lane, &ids, eos, 37, 8,
        )
        .is_err());
    }
}

#[test]
fn compiled_contract_cache_invalidates_on_plan_mutation_and_swap() {
    let mut f = dsv41_terminal_171_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let eos = [1u32, 2u32];
    let mut cache = CompiledContractCache::default();
    let tokens: Vec<u32> = (10..138).collect();
    let pages = make_pages(4, 0);
    let lane = PrefillBatchLaneRef {
        slot: 2,
        state_slot: 16,
        generation: 4,
        consumed: 0,
        tokens: &tokens,
        pages: &pages,
        sample: true,
        sampling: &sampling,
        budget: 32,
        eos_count: eos.len(),
    };

    let base_out = prefill_single_rung_compiled(
        &mut cache,
        &f.pkg,
        &f.plan,
        f.upcast_prefill_graph.as_str(),
        &lane,
        &tokens,
        &eos,
        11,
        8,
    )
    .expect("initial compiled stage");
    let expected_base = prefill_single_rung(
        &f.pkg,
        &f.plan,
        f.upcast_prefill_graph.as_str(),
        &lane,
        &tokens,
        &eos,
        11,
        8,
    )
    .expect("initial uncompiled stage");
    assert_frame_eq("va_initial", &expected_base.0, &base_out.0);

    // Mutate allocation VA in place on the same `LoadPlan` object.
    f.plan.allocations[0].va = f.plan.allocations[0].va.wrapping_add(0x4000_0000);
    let mutated_out = prefill_single_rung_compiled(
        &mut cache,
        &f.pkg,
        &f.plan,
        f.upcast_prefill_graph.as_str(),
        &lane,
        &tokens,
        &eos,
        11,
        8,
    )
    .expect("post-mutation compiled stage");
    let expected_mutated = prefill_single_rung(
        &f.pkg,
        &f.plan,
        f.upcast_prefill_graph.as_str(),
        &lane,
        &tokens,
        &eos,
        11,
        8,
    )
    .expect("post-mutation uncompiled stage");
    assert_frame_eq("va_mutated_in_place", &expected_mutated.0, &mutated_out.0);
    assert_ne!(
        base_out.0.writes[0].addr, mutated_out.0.writes[0].addr,
        "allocation VA update must propagate through invalidated cache"
    );

    // Swap to a distinct cloned `LoadPlan` with shifted buffer offsets.
    let mut swapped_plan = f.plan.clone();
    for buf in &mut swapped_plan.buffers {
        if let Some(off) = buf.offset.as_mut() {
            *off += 4096;
        }
    }
    swapped_plan.allocations[0].size += 4096;
    let swapped_out = prefill_single_rung_compiled(
        &mut cache,
        &f.pkg,
        &swapped_plan,
        f.upcast_prefill_graph.as_str(),
        &lane,
        &tokens,
        &eos,
        11,
        8,
    )
    .expect("swapped plan compiled stage");
    let expected_swapped = prefill_single_rung(
        &f.pkg,
        &swapped_plan,
        f.upcast_prefill_graph.as_str(),
        &lane,
        &tokens,
        &eos,
        11,
        8,
    )
    .expect("swapped plan uncompiled stage");
    assert_frame_eq("plan_swapped", &expected_swapped.0, &swapped_out.0);
}

#[test]
fn cached_ladder_planners_match_uncached_bit_for_bit_on_171_graph_dsv41_contract() {
    let f = dsv41_terminal_171_fixture();
    let mut cache = CompiledContractCache::default();
    cache.ensure_ready(&f.pkg, &f.plan);

    // 1. `mtp_prefill_ladder_cached` + `mtp_ladder_closes_after_snapshot_cached`
    for (prompt_len, prefix_len, store_boundary, split) in [
        (96usize, 0usize, 0usize, 0usize),
        (8192, 0, 4096, 0),
        (8192, 0, 8192, 0),
        (8192, 0, 0, 2048),
        (8192, 4096, 0, 0),
        (8192, 4096, 6144, 0),
        (8192, 4096, 8192, 0),
        (8192, 8192, 8192, 0),
        (65_536, 0, 32_768, 0),
    ] {
        let expected = mtp_prefill_ladder(&f.pkg, prompt_len, prefix_len, store_boundary, split)
            .expect("uncached mtp_prefill_ladder");
        let got = mtp_prefill_ladder_cached(
            &mut cache,
            &f.pkg,
            &f.plan,
            prompt_len,
            prefix_len,
            store_boundary,
            split,
        )
        .expect("cached mtp_prefill_ladder");
        assert_eq!(
            expected, got,
            "mtp_prefill_ladder({prompt_len}, {prefix_len}, {store_boundary}, {split})"
        );
        assert_eq!(
            mtp_ladder_closes_after_snapshot(&f.pkg, &expected.0),
            mtp_ladder_closes_after_snapshot_cached(&cache, &f.pkg, &got.0),
            "mtp_ladder_closes_after_snapshot({prompt_len}, {prefix_len}, {store_boundary}, {split})"
        );
    }

    // 2. `default_ladder_publisher_cached`
    for (prompt_len, budget, split) in [(512usize, 16u32, 0usize), (8192, 32, 4096)] {
        let expected = default_ladder_publisher(&f.pkg, prompt_len, budget, split)
            .expect("uncached default_ladder_publisher");
        let got = default_ladder_publisher_cached(&cache, &f.pkg, prompt_len, budget, split)
            .expect("cached default_ladder_publisher");
        assert_eq!(
            expected, got,
            "default_ladder_publisher({prompt_len}, {budget}, {split})"
        );
    }

    // 3. `default_ladder_full_hit_cached`
    for decode in [false, true] {
        let expected = default_ladder_full_hit(&f.pkg, 16, decode).expect("uncached full_hit");
        let got = default_ladder_full_hit_cached(&cache, 16, decode).expect("cached full_hit");
        assert_eq!(expected, got, "default_ladder_full_hit(decode={decode})");
    }

    // 4. `default_ladder_split_cached` & `default_ladder_session_cached`
    for (prompt_len, budget, split) in [(512usize, 8u32, 0usize), (8192, 16, 4096)] {
        let expected =
            default_ladder_split(&f.pkg, prompt_len, budget, split).expect("uncached split");
        let got =
            default_ladder_split_cached(&cache, prompt_len, budget, split).expect("cached split");
        assert_eq!(
            expected, got,
            "default_ladder_split({prompt_len}, {budget}, {split})"
        );
    }

    for exact in [
        crate::serve::PrefixExact::Off,
        crate::serve::PrefixExact::Resume,
        crate::serve::PrefixExact::ResumeUnaligned,
        crate::serve::PrefixExact::Continue,
    ] {
        for (prompt_len, prefix_len, session_boundary) in [
            (91usize, 0usize, 0usize),
            (512, 0, 384),
            (16_381, 16_256, 16_256),
            (8192, 0, 8192),
            (8192, 4096, 6144),
            (8192, 4096, 8192),
        ] {
            let expected = default_ladder_session(
                &f.pkg,
                prompt_len,
                8,
                prefix_len,
                128,
                session_boundary,
                exact,
            )
            .expect("uncached session");
            let got = default_ladder_session_cached(
                &cache,
                &f.pkg,
                prompt_len,
                8,
                prefix_len,
                128,
                session_boundary,
                exact,
            )
            .expect("cached session");
            assert_eq!(
                expected, got,
                "default_ladder_session({prompt_len}, {prefix_len}, {session_boundary}, {exact:?})"
            );
        }
    }
}

fn run_dsv41_contract_stage_bench(compiled_mode: bool) {
    let f = dsv41_terminal_171_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let eos = [1u32, 2u32];
    let mut cache = CompiledContractCache::default();

    // Workload 1: 64K 18-rung terminal-deferred DSV4.1 ladder.
    let prompt_64k: Vec<u32> = (0..65_536u32).map(|i| (i % 50_000) + 10).collect();
    let pages_64k = make_pages(514, 0);
    let mut names_64k: Vec<&str> = Vec::with_capacity(18);
    let mut windows_64k: Vec<Option<(usize, usize)>> = Vec::with_capacity(18);
    names_64k.push("init1");
    windows_64k.push(None);
    for chunk in 0..16 {
        names_64k.push(f.packed_prefill_graph.as_str());
        windows_64k.push(Some((chunk * 4096, (chunk + 1) * 4096)));
    }
    names_64k.push(f.snapshot_graph.as_str());
    windows_64k.push(None);
    let placement_64k = Placement {
        slot: 5,
        state_slot: 40,
        execution_rows: 8,
        page_base: 0,
        pages: &pages_64k,
        backed_pages: Some(4096),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };

    // Workload 2: 8K 4-rung DSV4.1 prompt ladder.
    let prompt_8k: Vec<u32> = (0..8192u32).map(|i| (i % 30_000) + 10).collect();
    let pages_8k = make_pages(66, 0);
    let names_8k = [
        "init1",
        f.packed_prefill_graph.as_str(),
        f.packed_prefill_graph.as_str(),
        f.snapshot_graph.as_str(),
    ];
    let windows_8k = [None, Some((0, 4096)), Some((4096, 8192)), None];
    let placement_8k = Placement {
        slot: 2,
        state_slot: 16,
        execution_rows: 8,
        page_base: 0,
        pages: &pages_8k,
        backed_pages: Some(4096),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };

    // Workload 3: 32-lane reply-continue `snapshot1` burst (`ladder_at_sequence`).
    let rc_names = [f.snapshot_graph.as_str()];
    let rc_windows = [Some((8192, 8192))];

    // Workload 4: 16-lane packed prefill cohort (`prefill_batch`, 4096 tokens).
    let packed_tokens: Vec<Vec<u32>> = (0..16)
        .map(|i| (0..256u32).map(|t| 100 + (i as u32) * 300 + t).collect())
        .collect();
    let lane_pages: Vec<Vec<i32>> = (0..16i32).map(|i| make_pages(16, i * 16)).collect();
    let packed_lanes: Vec<PrefillBatchLaneRef<'_>> = (0..16)
        .map(|i| PrefillBatchLaneRef {
            slot: (i * 2) as i64,
            state_slot: (i * 16) as i64,
            generation: 10 + i as i64,
            consumed: 0,
            tokens: &packed_tokens[i],
            pages: &lane_pages[i],
            sample: true,
            sampling: &sampling,
            budget: 256,
            eos_count: eos.len(),
        })
        .collect();

    // Workload 5: 16-lane narrow exact-resume cohort (`resume_batch`, C16).
    let resume_lanes: Vec<ResumeBatchLaneRef<'_>> = (0..16)
        .map(|i| ResumeBatchLaneRef {
            slot: (i * 2) as i64,
            state_slot: (i * 16) as i64,
            generation: 20 + i as i64,
            consumed: 1024 + (i as i64) * 64,
            pages: &lane_pages[i],
            sampling: &sampling,
            budget: 256,
            eos_count: eos.len(),
        })
        .collect();

    // Workload 6: DP4-EP4 single-lane upcast prefill (`prefill_single_rung`, 1024 tokens).
    let upcast_lane = PrefillBatchLaneRef {
        slot: 6,
        state_slot: 48,
        generation: 12,
        consumed: 1024,
        tokens: &prompt_8k[1024..2048],
        pages: &pages_8k,
        sample: true,
        sampling: &sampling,
        budget: 256,
        eos_count: eos.len(),
    };

    // Prime compiled cache once (simulating steady-state serving after first boot call).
    if compiled_mode {
        let _ = ladder_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            &names_64k,
            &prompt_64k,
            None,
            128,
            &sampling,
            &[],
            &windows_64k,
            placement_64k.clone(),
        )
        .expect("prime 64k");
        let _ = prefill_batch_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            f.packed_prefill_graph.as_str(),
            &packed_lanes,
            &eos,
            1,
            8,
            SlotMask::EMPTY,
        )
        .expect("prime prefill_batch");
        let _ = resume_batch_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            f.narrow_resume_graph.as_str(),
            &resume_lanes,
            &eos,
            1,
            8,
            SlotMask::EMPTY,
        )
        .expect("prime resume_batch");
        let _ = prefill_single_rung_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            f.upcast_prefill_graph.as_str(),
            &upcast_lane,
            &prompt_8k,
            &eos,
            1,
            8,
        )
        .expect("prime single_rung");
    }

    // 1. dsv41_ladder_64k_18rung_terminal
    {
        let iters = 80usize;
        for _ in 0..8 {
            let res = if compiled_mode {
                ladder_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    &names_64k,
                    &prompt_64k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_64k,
                    placement_64k.clone(),
                )
            } else {
                ladder(
                    &f.pkg,
                    &f.plan,
                    &names_64k,
                    &prompt_64k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_64k,
                    placement_64k.clone(),
                )
            }
            .expect("warmup 64k");
            black_box(res);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let res = if compiled_mode {
                ladder_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    &names_64k,
                    &prompt_64k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_64k,
                    placement_64k.clone(),
                )
            } else {
                ladder(
                    &f.pkg,
                    &f.plan,
                    &names_64k,
                    &prompt_64k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_64k,
                    placement_64k.clone(),
                )
            }
            .expect("bench 64k");
            black_box(res);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let (frame, reports) = if compiled_mode {
            ladder_compiled(
                &mut cache,
                &f.pkg,
                &f.plan,
                &names_64k,
                &prompt_64k,
                None,
                128,
                &sampling,
                &[],
                &windows_64k,
                placement_64k.clone(),
            )
        } else {
            ladder(
                &f.pkg,
                &f.plan,
                &names_64k,
                &prompt_64k,
                None,
                128,
                &sampling,
                &[],
                &windows_64k,
                placement_64k,
            )
        }
        .expect("digest 64k");
        let mut h = Sha256::new();
        hash_frame_and_reports(&mut h, &frame, &reports);
        println!(
            "BENCH dsv41_ladder_64k_18rung_terminal {us:.3} {}",
            digest_hex(h)
        );
    }

    // 2. dsv41_ladder_8k_4rung_burst
    {
        let iters = 300usize;
        for _ in 0..20 {
            let res = if compiled_mode {
                ladder_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    &names_8k,
                    &prompt_8k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_8k,
                    placement_8k.clone(),
                )
            } else {
                ladder(
                    &f.pkg,
                    &f.plan,
                    &names_8k,
                    &prompt_8k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_8k,
                    placement_8k.clone(),
                )
            }
            .expect("warmup 8k");
            black_box(res);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let res = if compiled_mode {
                ladder_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    &names_8k,
                    &prompt_8k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_8k,
                    placement_8k.clone(),
                )
            } else {
                ladder(
                    &f.pkg,
                    &f.plan,
                    &names_8k,
                    &prompt_8k,
                    None,
                    128,
                    &sampling,
                    &[],
                    &windows_8k,
                    placement_8k.clone(),
                )
            }
            .expect("bench 8k");
            black_box(res);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let (frame, reports) = if compiled_mode {
            ladder_compiled(
                &mut cache,
                &f.pkg,
                &f.plan,
                &names_8k,
                &prompt_8k,
                None,
                128,
                &sampling,
                &[],
                &windows_8k,
                placement_8k.clone(),
            )
        } else {
            ladder(
                &f.pkg,
                &f.plan,
                &names_8k,
                &prompt_8k,
                None,
                128,
                &sampling,
                &[],
                &windows_8k,
                placement_8k,
            )
        }
        .expect("digest 8k");
        let mut h = Sha256::new();
        hash_frame_and_reports(&mut h, &frame, &reports);
        println!(
            "BENCH dsv41_ladder_8k_4rung_burst {us:.3} {}",
            digest_hex(h)
        );
    }

    // 3. dsv41_ladder_reply_continue_snapshot32
    {
        let iters = 120usize;
        let run_burst = |cache: &mut CompiledContractCache, digest: Option<&mut Sha256>| {
            let mut d = digest;
            for lane_i in 0..32i64 {
                let res_opt = Resume {
                    prefix_len: 0,
                    prefix_slot: 1,
                    snapshot_slot: 16 + lane_i,
                    generation: 100 + lane_i,
                    page_base: 0,
                };
                let pl = Placement {
                    slot: lane_i,
                    state_slot: lane_i * 8,
                    execution_rows: 8,
                    page_base: 0,
                    pages: &pages_8k,
                    backed_pages: Some(4096),
                    feature_slot: -1,
                    audio_feature_slot: -1,
                    eos_count: None,
                };
                let (frame, reports) = if compiled_mode {
                    ladder_at_sequence_compiled(
                        cache,
                        &f.pkg,
                        &f.plan,
                        &rc_names,
                        &prompt_8k,
                        Some(res_opt),
                        1,
                        &sampling,
                        &rc_windows,
                        pl,
                        100 + lane_i,
                    )
                } else {
                    ladder_at_sequence(
                        &f.pkg,
                        &f.plan,
                        &rc_names,
                        &prompt_8k,
                        Some(res_opt),
                        1,
                        &sampling,
                        &rc_windows,
                        pl,
                        100 + lane_i,
                    )
                }
                .expect("reply continue snapshot");
                if let Some(ref mut h) = d {
                    hash_frame_and_reports(h, &frame, &reports);
                } else {
                    black_box((frame, reports));
                }
            }
        };
        for _ in 0..10 {
            run_burst(&mut cache, None);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_burst(&mut cache, None);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let mut h = Sha256::new();
        run_burst(&mut cache, Some(&mut h));
        println!(
            "BENCH dsv41_ladder_reply_continue_snapshot32 {us:.3} {}",
            digest_hex(h)
        );
    }

    // 4. dsv41_prefill_batch_c16_packed
    {
        let iters = 400usize;
        for _ in 0..20 {
            let res = if compiled_mode {
                prefill_batch_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    f.packed_prefill_graph.as_str(),
                    &packed_lanes,
                    &eos,
                    41,
                    8,
                    SlotMask::EMPTY,
                )
            } else {
                prefill_batch(
                    &f.pkg,
                    &f.plan,
                    f.packed_prefill_graph.as_str(),
                    &packed_lanes,
                    &eos,
                    41,
                    8,
                    SlotMask::EMPTY,
                )
            }
            .expect("warmup prefill_batch");
            black_box(res);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let res = if compiled_mode {
                prefill_batch_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    f.packed_prefill_graph.as_str(),
                    &packed_lanes,
                    &eos,
                    41,
                    8,
                    SlotMask::EMPTY,
                )
            } else {
                prefill_batch(
                    &f.pkg,
                    &f.plan,
                    f.packed_prefill_graph.as_str(),
                    &packed_lanes,
                    &eos,
                    41,
                    8,
                    SlotMask::EMPTY,
                )
            }
            .expect("bench prefill_batch");
            black_box(res);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let (frame, report) = if compiled_mode {
            prefill_batch_compiled(
                &mut cache,
                &f.pkg,
                &f.plan,
                f.packed_prefill_graph.as_str(),
                &packed_lanes,
                &eos,
                41,
                8,
                SlotMask::EMPTY,
            )
        } else {
            prefill_batch(
                &f.pkg,
                &f.plan,
                f.packed_prefill_graph.as_str(),
                &packed_lanes,
                &eos,
                41,
                8,
                SlotMask::EMPTY,
            )
        }
        .expect("digest prefill_batch");
        let mut h = Sha256::new();
        hash_frame_and_reports(&mut h, &frame, std::slice::from_ref(&report));
        println!(
            "BENCH dsv41_prefill_batch_c16_packed {us:.3} {}",
            digest_hex(h)
        );
    }

    // 5. dsv41_resume_batch_c16_narrow
    {
        let iters = 800usize;
        for _ in 0..40 {
            let res = if compiled_mode {
                resume_batch_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    f.narrow_resume_graph.as_str(),
                    &resume_lanes,
                    &eos,
                    55,
                    8,
                    SlotMask::ALL,
                )
            } else {
                resume_batch(
                    &f.pkg,
                    &f.plan,
                    f.narrow_resume_graph.as_str(),
                    &resume_lanes,
                    &eos,
                    55,
                    8,
                    SlotMask::ALL,
                )
            }
            .expect("warmup resume_batch");
            black_box(res);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let res = if compiled_mode {
                resume_batch_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    f.narrow_resume_graph.as_str(),
                    &resume_lanes,
                    &eos,
                    55,
                    8,
                    SlotMask::ALL,
                )
            } else {
                resume_batch(
                    &f.pkg,
                    &f.plan,
                    f.narrow_resume_graph.as_str(),
                    &resume_lanes,
                    &eos,
                    55,
                    8,
                    SlotMask::ALL,
                )
            }
            .expect("bench resume_batch");
            black_box(res);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let (frame, report) = if compiled_mode {
            resume_batch_compiled(
                &mut cache,
                &f.pkg,
                &f.plan,
                f.narrow_resume_graph.as_str(),
                &resume_lanes,
                &eos,
                55,
                8,
                SlotMask::ALL,
            )
        } else {
            resume_batch(
                &f.pkg,
                &f.plan,
                f.narrow_resume_graph.as_str(),
                &resume_lanes,
                &eos,
                55,
                8,
                SlotMask::ALL,
            )
        }
        .expect("digest resume_batch");
        let mut h = Sha256::new();
        hash_frame_and_reports(&mut h, &frame, std::slice::from_ref(&report));
        println!(
            "BENCH dsv41_resume_batch_c16_narrow {us:.3} {}",
            digest_hex(h)
        );
    }

    // 6. dsv41_prefill_single_rung_upcast
    {
        let iters = 1500usize;
        for _ in 0..50 {
            let res = if compiled_mode {
                prefill_single_rung_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    f.upcast_prefill_graph.as_str(),
                    &upcast_lane,
                    &prompt_8k,
                    &eos,
                    88,
                    8,
                )
            } else {
                prefill_single_rung(
                    &f.pkg,
                    &f.plan,
                    f.upcast_prefill_graph.as_str(),
                    &upcast_lane,
                    &prompt_8k,
                    &eos,
                    88,
                    8,
                )
            }
            .expect("warmup single_rung");
            black_box(res);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let res = if compiled_mode {
                prefill_single_rung_compiled(
                    &mut cache,
                    &f.pkg,
                    &f.plan,
                    f.upcast_prefill_graph.as_str(),
                    &upcast_lane,
                    &prompt_8k,
                    &eos,
                    88,
                    8,
                )
            } else {
                prefill_single_rung(
                    &f.pkg,
                    &f.plan,
                    f.upcast_prefill_graph.as_str(),
                    &upcast_lane,
                    &prompt_8k,
                    &eos,
                    88,
                    8,
                )
            }
            .expect("bench single_rung");
            black_box(res);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let (frame, report) = if compiled_mode {
            prefill_single_rung_compiled(
                &mut cache,
                &f.pkg,
                &f.plan,
                f.upcast_prefill_graph.as_str(),
                &upcast_lane,
                &prompt_8k,
                &eos,
                88,
                8,
            )
        } else {
            prefill_single_rung(
                &f.pkg,
                &f.plan,
                f.upcast_prefill_graph.as_str(),
                &upcast_lane,
                &prompt_8k,
                &eos,
                88,
                8,
            )
        }
        .expect("digest single_rung");
        let mut h = Sha256::new();
        hash_frame_and_reports(&mut h, &frame, std::slice::from_ref(&report));
        println!(
            "BENCH dsv41_prefill_single_rung_upcast {us:.3} {}",
            digest_hex(h)
        );
    }

    // 7. dsv41_mtp_admit_plan_c32_burst (32 incoming DSV4.1 MTP request admissions
    // at DSV4.1's 4096-token prefill chunk cap)
    with_prefill_chunk_cap(Some(4096), || {
        let iters = 300usize;
        let shapes: [(usize, usize, usize, usize); 4] = [
            (8192, 0, 4096, 0),
            (8192, 4096, 8192, 0),
            (65_536, 0, 32_768, 0),
            (4096, 4096, 4096, 0),
        ];
        let run_burst = |cache: &mut CompiledContractCache, digest: Option<&mut Sha256>| {
            let mut d = digest;
            for i in 0..32usize {
                let (prompt_len, prefix_len, store_boundary, split) = shapes[i % shapes.len()];
                let (names, windows) = if compiled_mode {
                    mtp_prefill_ladder_cached(
                        cache,
                        &f.pkg,
                        &f.plan,
                        prompt_len,
                        prefix_len,
                        store_boundary,
                        split,
                    )
                } else {
                    mtp_prefill_ladder(&f.pkg, prompt_len, prefix_len, store_boundary, split)
                }
                .expect("mtp_prefill_ladder");
                let closes = if compiled_mode {
                    mtp_ladder_closes_after_snapshot_cached(cache, &f.pkg, &names)
                } else {
                    mtp_ladder_closes_after_snapshot(&f.pkg, &names)
                };
                if let Some(ref mut h) = d {
                    h.update((names.len() as u64).to_le_bytes());
                    for name in &names {
                        h.update((name.len() as u64).to_le_bytes());
                        h.update(name.as_bytes());
                    }
                    for w in &windows {
                        match *w {
                            Some((a, b)) => {
                                h.update([1u8]);
                                h.update((a as u64).to_le_bytes());
                                h.update((b as u64).to_le_bytes());
                            }
                            None => h.update([0u8]),
                        }
                    }
                    h.update([u8::from(closes)]);
                } else {
                    black_box((names, windows, closes));
                }
            }
        };
        for _ in 0..15 {
            run_burst(&mut cache, None);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_burst(&mut cache, None);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let mut h = Sha256::new();
        run_burst(&mut cache, Some(&mut h));
        println!(
            "BENCH dsv41_mtp_admit_plan_c32_burst {us:.3} {}",
            digest_hex(h)
        );
    });

    // 8. dsv41_session_plan_c32_burst (32 incoming DSV4.1 session-cache ladder plans
    // at DSV4.1's 4096-token prefill chunk cap)
    with_prefill_chunk_cap(Some(4096), || {
        let iters = 300usize;
        let shapes: [(usize, usize, usize, crate::serve::PrefixExact); 4] = [
            (8192, 0, 4096, crate::serve::PrefixExact::Off),
            (8192, 4096, 8192, crate::serve::PrefixExact::Continue),
            (65_536, 0, 32_768, crate::serve::PrefixExact::Resume),
            (4096, 2048, 3072, crate::serve::PrefixExact::Off),
        ];
        let run_burst = |cache: &mut CompiledContractCache, digest: Option<&mut Sha256>| {
            let mut d = digest;
            for i in 0..32usize {
                let (prompt_len, prefix_len, boundary, exact) = shapes[i % shapes.len()];
                let (names, windows) = if compiled_mode {
                    cache.ensure_ready(&f.pkg, &f.plan);
                    default_ladder_session_cached(
                        cache, &f.pkg, prompt_len, 1, prefix_len, 128, boundary, exact,
                    )
                } else {
                    default_ladder_session(&f.pkg, prompt_len, 1, prefix_len, 128, boundary, exact)
                }
                .expect("default_ladder_session");
                if let Some(ref mut h) = d {
                    h.update((names.len() as u64).to_le_bytes());
                    for name in &names {
                        h.update((name.len() as u64).to_le_bytes());
                        h.update(name.as_bytes());
                    }
                    for w in &windows {
                        match *w {
                            Some((a, b)) => {
                                h.update([1u8]);
                                h.update((a as u64).to_le_bytes());
                                h.update((b as u64).to_le_bytes());
                            }
                            None => h.update([0u8]),
                        }
                    }
                } else {
                    black_box((names, windows));
                }
            }
        };
        for _ in 0..15 {
            run_burst(&mut cache, None);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_burst(&mut cache, None);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let mut h = Sha256::new();
        run_burst(&mut cache, Some(&mut h));
        println!(
            "BENCH dsv41_session_plan_c32_burst {us:.3} {}",
            digest_hex(h)
        );
    });
}

#[test]
#[ignore]
fn dsv41_contract_stage_bench_baseline() {
    run_dsv41_contract_stage_bench(false);
}

#[test]
#[ignore]
fn dsv41_contract_stage_bench_candidate() {
    run_dsv41_contract_stage_bench(true);
}

#[test]
fn speculative_round_compiled_matches_uncompiled_on_dsv41_and_gb202() {
    let f = dsv41_terminal_171_fixture();
    let sampling = ember_core::stage::Sampling::default();
    let eos = [1u32, 2];
    let pages = make_pages(16, 0);
    let mut cache = CompiledContractCache::default();

    let spec_graphs: Vec<(String, usize)> = f
        .pkg
        .model
        .graphs
        .iter()
        .filter(|g| g.kind == kind::SPECULATIVE && !ember_core::is_narrow_graph_name(&g.name))
        .filter_map(|g| {
            let spec = ember_core::mtp::SpecGraph::from_any_name(&g.name)?.1;
            (spec.batch == 1).then(|| (g.name.clone(), spec.width))
        })
        .take(4)
        .collect();
    assert!(
        !spec_graphs.is_empty(),
        "expected >= 1 C=1 speculative graph in 171-graph DSV4.1 fixture"
    );

    for pass in 0..2 {
        for (graph, width) in &spec_graphs {
            for &skip_mask in &[SlotMask::EMPTY, SlotMask::bit(0)] {
                for &seq in &[1i64, 2, 7, 100] {
                    let lane = SpecStageLane {
                        row: 0,
                        slot: 0,
                        state_slot: 0,
                        generation: 3,
                        consumed: 256,
                        length: (*width).max(1),
                        pending: 42,
                        pages: &pages,
                        seed: 7,
                        top_k: 20,
                        eos_count: eos.len(),
                    };
                    let want = speculative_round_skip_resident_masks(
                        &f.pkg, &f.plan, graph, lane, seq, 64, &sampling, &eos, 8, skip_mask,
                    );
                    let got = speculative_round_compiled_skip_resident_masks(
                        &mut cache, &f.pkg, &f.plan, graph, lane, seq, 64, &sampling, &eos, 8,
                        skip_mask,
                    );
                    match (want, got) {
                        (Ok((wf, wr)), Ok((gf, gr))) => {
                            let label = format!("pass={pass} graph={graph} seq={seq}");
                            assert_frame_eq(&label, &wf, &gf);
                            assert_report_eq(&label, &wr, &gr);
                        }
                        (Err(we), Err(ge)) => {
                            assert_eq!(we.to_string(), ge.to_string());
                        }
                        (w, g) => panic!(
                            "parity mismatch on {graph} seq={seq}: want={:?} got={:?}",
                            w.err(),
                            g.err()
                        ),
                    }
                }
            }
        }
    }

    // Error parity: missing graph, non-speculative graph, and zero length.
    let dummy_lane = SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: 0,
        generation: 1,
        consumed: 8,
        length: 1,
        pending: 5,
        pages: &pages,
        seed: 0,
        top_k: 1,
        eos_count: 2,
    };
    assert!(speculative_round_compiled_skip_resident_masks(
        &mut cache,
        &f.pkg,
        &f.plan,
        "nonexistent_spec",
        dummy_lane,
        1,
        16,
        &sampling,
        &eos,
        8,
        SlotMask::EMPTY,
    )
    .is_err());
    assert!(speculative_round_compiled_skip_resident_masks(
        &mut cache,
        &f.pkg,
        &f.plan,
        "decode1",
        dummy_lane,
        1,
        16,
        &sampling,
        &eos,
        8,
        SlotMask::EMPTY,
    )
    .is_err());
    let zero_lane = SpecStageLane {
        length: 0,
        ..dummy_lane
    };
    assert!(speculative_round_compiled_skip_resident_masks(
        &mut cache,
        &f.pkg,
        &f.plan,
        &spec_graphs[0].0,
        zero_lane,
        1,
        16,
        &sampling,
        &eos,
        8,
        SlotMask::EMPTY,
    )
    .is_err());
}

#[test]
fn ladder_compiled_serving_elides_neutral_prompt_histogram_and_preserves_active_penalties() {
    let f = dsv41_terminal_171_fixture();
    let mut cache = CompiledContractCache::default();
    let ids: Vec<u32> = (100..260).collect();
    let pages = make_pages(4, 0);
    let names = ["init1", "prefill128", f.snapshot_graph.as_str()];
    let windows = [None, Some((0, ids.len())), None];
    let placement = Placement {
        slot: 3,
        state_slot: 24,
        execution_rows: 8,
        page_base: 0,
        pages: &pages,
        backed_pages: Some(2048),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };

    // 1. Neutral penalties + elision ON: `admission_histogram` (if declared) emits symbolic
    //    zero-fill (`data: None`, zero heap allocation/scatter), while every non-histogram write
    //    matches `ladder_compiled` bit-for-bit.
    let neutral = ember_core::stage::Sampling::default();
    assert!(!neutral.has_active_penalties());
    let (ref_frame, ref_reports) = ladder_compiled(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        placement.clone(),
    )
    .expect("ladder_compiled neutral");
    let (serving_frame, serving_reports) = ladder_compiled_serving(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        placement.clone(),
        true,
    )
    .expect("ladder_compiled_serving neutral");
    assert_eq!(serving_reports.len(), ref_reports.len());
    for (idx, (ra, rb)) in ref_reports.iter().zip(serving_reports.iter()).enumerate() {
        assert_report_eq(&format!("neutral_serving[{idx}]"), ra, rb);
    }
    assert_eq!(serving_frame.writes.len(), ref_frame.writes.len());
    let mut saw_hist = false;
    for (wa, wb) in ref_frame.writes.iter().zip(serving_frame.writes.iter()) {
        assert_eq!(wa.launch, wb.launch);
        assert_eq!(wa.buffer, wb.buffer);
        assert_eq!(wa.offset, wb.offset);
        assert_eq!(wa.len, wb.len);
        assert_eq!(wa.addr, wb.addr);
        if wb.launch == 0 && wb.buffer == "admission_histogram" {
            saw_hist = true;
            assert!(
                wa.data
                    .as_deref()
                    .is_some_and(|b| b.iter().any(|&x| x != 0)),
                "reference init1 must carry populated prompt token counts"
            );
            assert!(
                wb.data.is_none(),
                "neutral-penalty serving init must emit symbolic zero-fill (data: None)"
            );
        } else {
            let a_bytes = wa.data.clone().unwrap_or_else(|| vec![0u8; wa.len]);
            let b_bytes = wb.data.clone().unwrap_or_else(|| vec![0u8; wb.len]);
            assert_eq!(
                a_bytes, b_bytes,
                "non-histogram device bytes for {} diverged",
                wb.buffer
            );
        }
    }
    assert!(
        saw_hist,
        "171-graph DSV4.1 init1 must declare admission_histogram"
    );

    // 2. Neutral penalties + elision OFF (--deterministic): 100% bit-identical to `ladder_compiled`.
    let det = ladder_compiled_serving(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        placement.clone(),
        false,
    )
    .expect("ladder_compiled_serving deterministic");
    assert_stage_parity("neutral_deterministic", &(ref_frame, ref_reports), &det);

    // 3. Active penalties (repeat / presence / frequency) + elision ON: exact bit-identical histogram!
    let rep = ember_core::stage::Sampling {
        repeat_penalty: 1.15,
        ..Default::default()
    };
    let pres = ember_core::stage::Sampling {
        presence_penalty: 0.25,
        ..Default::default()
    };
    let freq = ember_core::stage::Sampling {
        frequency_penalty: 0.5,
        ..Default::default()
    };
    for (label, active) in [("repeat", rep), ("presence", pres), ("frequency", freq)] {
        assert!(active.has_active_penalties());
        let expected = ladder_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            &names,
            &ids,
            None,
            64,
            &active,
            &[],
            &windows,
            placement.clone(),
        )
        .expect("ladder_compiled active");
        let got = ladder_compiled_serving(
            &mut cache,
            &f.pkg,
            &f.plan,
            &names,
            &ids,
            None,
            64,
            &active,
            &[],
            &windows,
            placement.clone(),
            true,
        )
        .expect("ladder_compiled_serving active");
        assert_stage_parity(&format!("active_penalty_{label}"), &expected, &got);
        let hist = got
            .0
            .writes
            .iter()
            .find(|w| w.launch == 0 && w.buffer == "admission_histogram")
            .expect("active penalty admission_histogram");
        assert!(hist.data.is_some());
    }
}

#[test]
fn ladder_compiled_serving_deferred_matches_eager_reports_and_replays_bit_exact() {
    let f = dsv41_terminal_171_fixture();
    let mut cache = CompiledContractCache::default();
    let neutral = ember_core::stage::Sampling::default();
    let eos = f.pkg.frontend.eos_token_ids.clone();

    // 1. Cold multi-rung 12k prompt (`init1` -> `prefill4096` x2 -> `terminal_prefill4096` -> `snapshot`).
    let ids: Vec<u32> = (1000..13_288).collect();
    let pages = make_pages(128, 0);
    let names = [
        "init1",
        "prefill4096",
        "prefill4096",
        "terminal_prefill4096",
        f.snapshot_graph.as_str(),
    ];
    let windows = [
        None,
        Some((0, 4096)),
        Some((4096, 8192)),
        Some((8192, ids.len())),
        None,
    ];
    let placement = Placement {
        slot: 5,
        state_slot: 40,
        execution_rows: 8,
        page_base: 0,
        pages: &pages,
        backed_pages: Some(2048),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };

    let (eager_frame, eager_reports) = ladder_compiled_serving(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        placement.clone(),
        true,
    )
    .expect("eager ladder_compiled_serving");
    let (def_frame, def_local, def_reports) = ladder_compiled_serving_deferred(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        placement.clone(),
        true,
    )
    .expect("deferred ladder_compiled_serving_deferred");

    assert_eq!(def_frame.launches, eager_frame.launches);
    assert_eq!(def_reports.len(), eager_reports.len());
    for (idx, (ea, da)) in eager_reports.iter().zip(&def_reports).enumerate() {
        assert_report_eq(&format!("deferred_cold[{idx}]"), ea, da);
    }

    // Entire cold ladder emits ZERO FrameWrites: `init1` (launch 0) and `snapshot`
    // (launch 4) stay zero-materialization in `def_local`, while prefills (1..=3)
    // are deferred completely.
    assert!(
        def_frame.writes.is_empty(),
        "cold deferred ladder must emit 0 FrameWrites (got {})",
        def_frame.writes.len()
    );
    for keep_launch in [0usize, 4usize] {
        let eager_w: Vec<_> = eager_frame
            .writes
            .iter()
            .filter(|w| w.launch == keep_launch)
            .collect();
        let local_w = def_local
            .get(keep_launch)
            .unwrap_or_else(|| panic!("launch {keep_launch} must be stored in def_local"));
        assert!(!local_w.is_empty());
        // Zero heap-backed `Bytes` payloads for all non-`page_tables` local-state writes.
        for w in local_w {
            if w.buffer.as_ref() != "page_tables" {
                assert!(
                    !matches!(
                        w.payload,
                        ember_core::stage_contract::LocalWritePayload::Bytes(_)
                    ),
                    "launch {keep_launch} write {} unexpectedly heap-allocated Bytes",
                    w.buffer
                );
            }
        }
        let mat_w: Vec<_> = local_w
            .iter()
            .map(|w| super::deferred_local::materialize_local_write(keep_launch, w))
            .collect();
        assert_eq!(mat_w.len(), eager_w.len());
        for (wa, wb) in eager_w.iter().zip(mat_w.iter()) {
            assert_eq!(
                (wa.buffer.as_str(), wa.offset, wa.len, wa.addr),
                (wb.buffer.as_str(), wb.offset, wb.len, wb.addr),
                "local-state launch {keep_launch} write {} header diverged",
                wa.buffer
            );
            let ea_bytes = wa.data.clone().unwrap_or_else(|| vec![0u8; wa.len]);
            let db_bytes = wb.data.clone().unwrap_or_else(|| vec![0u8; wb.len]);
            assert_eq!(
                ea_bytes, db_bytes,
                "local-state launch {keep_launch} write {} payload diverged",
                wa.buffer
            );
        }
    }

    // Every `launch > 0` prefill/terminal_prefill rung must emit ZERO `FrameWrite`s at admission
    // AND replay bit-for-bit identically through `prefill_single_rung_compiled`.
    for (k, rep) in def_reports.iter().enumerate().take(4).skip(1) {
        assert_eq!(
            def_frame.writes.iter().filter(|w| w.launch == k).count(),
            0,
            "launch {k} ({}) must be deferred with 0 FrameWrites at admission",
            rep.graph
        );
        let lane = PrefillBatchLaneRef {
            slot: placement.slot,
            state_slot: placement.state_slot,
            generation: 1,
            tokens: &ids[rep.prompt_start..rep.prompt_end],
            consumed: rep.prompt_start as i64,
            pages: &pages,
            sampling: &neutral,
            budget: 64,
            eos_count: eos.len(),
            sample: rep.sample,
        };
        let (replayed_frame, replayed_rep) = prefill_single_rung_compiled(
            &mut cache,
            &f.pkg,
            &f.plan,
            &rep.graph,
            &lane,
            &ids,
            &eos,
            rep.sequence,
            placement.execution_rows,
        )
        .expect("replay deferred single prefill rung");
        assert_eq!(replayed_rep.bytes, rep.bytes);
        let eager_w: Vec<_> = eager_frame
            .writes
            .iter()
            .filter(|w| w.launch == k)
            .collect();
        assert_eq!(replayed_frame.writes.len(), eager_w.len());
        for (wa, wb) in eager_w.iter().zip(replayed_frame.writes.iter()) {
            assert_eq!(
                (wa.buffer.as_str(), wa.offset, wa.len, &wa.data, wa.addr),
                (wb.buffer.as_str(), wb.offset, wb.len, &wb.data, wb.addr),
                "replayed deferred launch {k} write {} diverged from eager ladder",
                wa.buffer
            );
        }
    }

    // 2. Launch 0 prefill (no leading init/restore) stays eager so prebuild_first_rung and
    //    launch-0 page-table fusion remain untouched.
    let single_names = ["terminal_prefill256"];
    let single_windows = [Some((0, 64))];
    let (single_frame, single_local, _) = ladder_compiled_serving_deferred(
        &mut cache,
        &f.pkg,
        &f.plan,
        &single_names,
        &ids[..64],
        None,
        32,
        &neutral,
        &[],
        &single_windows,
        placement.clone(),
        true,
    )
    .expect("launch-0 prefill stays eager");
    assert!(
        !single_frame.writes.is_empty(),
        "launch 0 prefill must never be deferred"
    );
    assert!(single_local.is_empty());

    // 3. Out-of-range slot (`can_stage_single_infallibly == false`) falls back cleanly to eager
    //    staging and matches `ladder_compiled_serving` bit-for-bit (including `report.skipped`).
    let mut bad_placement = placement.clone();
    bad_placement.slot = 10_000;
    let eager_oob = ladder_compiled_serving(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        bad_placement.clone(),
        true,
    )
    .expect("eager oob slot produces skipped reports");
    let (mut def_oob_frame, def_oob_local, def_oob_reports) = ladder_compiled_serving_deferred(
        &mut cache,
        &f.pkg,
        &f.plan,
        &names,
        &ids,
        None,
        64,
        &neutral,
        &[],
        &windows,
        bad_placement,
        true,
    )
    .expect("deferred oob slot falls back to eager cleanly");
    assert!(
        !def_oob_frame.writes.is_empty(),
        "out-of-range slot prefill rungs must fall back to eager FrameWrites rather than deferring"
    );
    // Combine materialized local launches + eager fallback writes in launch order and verify parity.
    // Normalize symbolic zero-fill writes (`data: None` from `plan_local_state` on `snapshot`)
    // against `eager`'s `plan_graph_skip_resident_masks` materialized zero buffers where needed.
    def_oob_frame.writes.extend(def_oob_local.materialize_all());
    def_oob_frame.writes.sort_by_key(|w| w.launch);
    for (ew, dw) in eager_oob
        .0
        .writes
        .iter()
        .zip(def_oob_frame.writes.iter_mut())
    {
        if ew.data.is_some() && dw.data.is_none() {
            dw.data = Some(vec![0u8; dw.len]);
        }
    }
    assert_stage_parity(
        "oob_slot_fallback",
        &eager_oob,
        &(def_oob_frame, def_oob_reports),
    );
}

#[test]
#[ignore = "CPU A/B microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_dsv41_deferred_direct_prefill_ladder_staging_ab() {
    let mut f = dsv41_terminal_171_fixture();
    // Live DSV4.1 exposes 2048 page-table columns (256k context @ 128 tok/page);
    // widen the fixture's `page_tables` row from 512 -> 2048 so 128k (`1024` pages)
    // stays within the signed single-request `page_tables` capacity.
    if let Some(end) = f
        .plan
        .buffers
        .iter()
        .filter_map(|b| b.offset.map(|o| o.saturating_add(b.capacity)))
        .max()
    {
        if let Some(pt) = f.plan.buffers.iter_mut().find(|b| b.name == "page_tables") {
            let rows = pt.shape.first().copied().unwrap_or(f.plan.concurrency);
            pt.shape = vec![rows, 2048];
            pt.capacity = rows * 2048 * 4;
            pt.offset = Some((end + 255) & !255);
        }
    }
    let mut cache_eager = CompiledContractCache::default();
    let mut cache_def = CompiledContractCache::default();
    let neutral = ember_core::stage::Sampling::default();

    // Workload A: 128k cold prompt (`init1` + 31x `prefill4096` + `terminal_prefill4096` + `snapshot`).
    let ids_128k: Vec<u32> = (0..131_072u32).map(|i| (i % 65_521) + 7).collect();
    let pages_128k = make_pages(1024, 0);
    let mut names_128k: Vec<&str> = Vec::with_capacity(34);
    let mut windows_128k: Vec<Option<(usize, usize)>> = Vec::with_capacity(34);
    names_128k.push("init1");
    windows_128k.push(None);
    for c in 0..31 {
        names_128k.push("prefill4096");
        windows_128k.push(Some((c * 4096, (c + 1) * 4096)));
    }
    names_128k.push("terminal_prefill4096");
    windows_128k.push(Some((31 * 4096, 32 * 4096)));
    names_128k.push(f.snapshot_graph.as_str());
    windows_128k.push(None);
    let placement_128k = Placement {
        slot: 0,
        state_slot: 0,
        execution_rows: 8,
        page_base: 0,
        pages: &pages_128k,
        backed_pages: Some(2048),
        feature_slot: -1,
        audio_feature_slot: -1,
        eos_count: None,
    };

    // Warm caches.
    let (ef, _) = ladder_compiled_serving(
        &mut cache_eager,
        &f.pkg,
        &f.plan,
        &names_128k,
        &ids_128k,
        None,
        64,
        &neutral,
        &[],
        &windows_128k,
        placement_128k.clone(),
        true,
    )
    .unwrap();
    let (df, dlocal, _) = ladder_compiled_serving_deferred(
        &mut cache_def,
        &f.pkg,
        &f.plan,
        &names_128k,
        &ids_128k,
        None,
        64,
        &neutral,
        &[],
        &windows_128k,
        placement_128k.clone(),
        true,
    )
    .unwrap();
    assert!(
        df.writes.is_empty(),
        "expected 0 FrameWrites on 128k cold ladder (got {})",
        df.writes.len()
    );
    let eager_heap_bytes: usize = ef
        .writes
        .iter()
        .map(|w| w.data.as_ref().map_or(0, Vec::len))
        .sum();
    let def_heap_bytes: usize = df
        .writes
        .iter()
        .map(|w| w.data.as_ref().map_or(0, Vec::len))
        .sum::<usize>()
        + dlocal.heap_payload_bytes();

    let iters_128k = 200;
    let t0 = Instant::now();
    for _ in 0..iters_128k {
        let res = ladder_compiled_serving(
            &mut cache_eager,
            &f.pkg,
            &f.plan,
            &names_128k,
            &ids_128k,
            None,
            64,
            &neutral,
            &[],
            &windows_128k,
            placement_128k.clone(),
            true,
        )
        .unwrap();
        black_box(res);
    }
    let eager_128k_us = t0.elapsed().as_secs_f64() * 1e6 / iters_128k as f64;
    let t1 = Instant::now();
    for _ in 0..iters_128k {
        let res = ladder_compiled_serving_deferred(
            &mut cache_def,
            &f.pkg,
            &f.plan,
            &names_128k,
            &ids_128k,
            None,
            64,
            &neutral,
            &[],
            &windows_128k,
            placement_128k.clone(),
            true,
        )
        .unwrap();
        black_box(res);
    }
    let def_128k_us = t1.elapsed().as_secs_f64() * 1e6 / iters_128k as f64;

    // Workload B: C16 arrival burst (`16 x (init1 + terminal_prefill512 + snapshot)`).
    let ids_512: Vec<u32> = (0..512u32).map(|i| i + 100).collect();
    let pages_512 = make_pages(8, 0);
    let names_512 = ["init1", "terminal_prefill512", f.snapshot_graph.as_str()];
    let windows_512 = [None, Some((0, 512)), None];
    let iters_c16 = 500;
    let t2 = Instant::now();
    for _ in 0..iters_c16 {
        for slot in 0..16i64 {
            let p = Placement {
                slot,
                state_slot: slot * 8,
                execution_rows: 8,
                page_base: 0,
                pages: &pages_512,
                backed_pages: Some(2048),
                feature_slot: -1,
                audio_feature_slot: -1,
                eos_count: None,
            };
            let res = ladder_compiled_serving(
                &mut cache_eager,
                &f.pkg,
                &f.plan,
                &names_512,
                &ids_512,
                None,
                64,
                &neutral,
                &[],
                &windows_512,
                p,
                true,
            )
            .unwrap();
            black_box(res);
        }
    }
    let eager_c16_us = t2.elapsed().as_secs_f64() * 1e6 / iters_c16 as f64;
    let t3 = Instant::now();
    for _ in 0..iters_c16 {
        for slot in 0..16i64 {
            let p = Placement {
                slot,
                state_slot: slot * 8,
                execution_rows: 8,
                page_base: 0,
                pages: &pages_512,
                backed_pages: Some(2048),
                feature_slot: -1,
                audio_feature_slot: -1,
                eos_count: None,
            };
            let res = ladder_compiled_serving_deferred(
                &mut cache_def,
                &f.pkg,
                &f.plan,
                &names_512,
                &ids_512,
                None,
                64,
                &neutral,
                &[],
                &windows_512,
                p,
                true,
            )
            .unwrap();
            black_box(res);
        }
    }
    let def_c16_us = t3.elapsed().as_secs_f64() * 1e6 / iters_c16 as f64;

    eprintln!(
        "128k cold ladder: eager={eager_128k_us:.1}us ({} FrameWrites, {} KiB heap) -> deferred={def_128k_us:.1}us ({} FrameWrites, {} local writes, {} KiB heap) => {:.2}x faster",
        ef.writes.len(),
        eager_heap_bytes / 1024,
        df.writes.len(),
        dlocal.write_count(),
        def_heap_bytes / 1024,
        eager_128k_us / def_128k_us
    );
    eprintln!(
        "C16 512-tok burst: eager={eager_c16_us:.1}us -> deferred={def_c16_us:.1}us => {:.2}x faster",
        eager_c16_us / def_c16_us
    );
}
