//! The audio ladder surface and its refusals. Moved out of `contract_stage.rs` unchanged.
use super::{
    audio_graph, decode_batch, decode_binds_shared_sampling, kind, validate_audio_graphs,
    validate_audio_request, BatchLane, DecodeStaging, PackageContracts,
};
use ember_core::contract::{ContractInput, GraphContract, ModelContract};
use ember_core::plan::BufferBinding;
use ember_core::{AudioCapacity, LoadPlan};

fn capacity() -> AudioCapacity {
    AudioCapacity {
        version: 1,
        feature_slots: 4,
        soft_tokens_per_request: 750,
        mel_frames_per_request: 2_999,
        mel_bins: 128,
        samples_per_request: 480_000,
        sample_rate: 16_000,
        soft_token_buckets: vec![64, 128, 256, 512, 750],
        audio_token: 258_881,
        boa_token: 256_000,
        eoa_token: 258_883,
    }
}

fn input(name: &str, indexing: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source: 40,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

fn audio_inputs() -> Vec<ContractInput> {
    vec![
        input("audio_input_features", 1),
        input("audio_input_features_mask", 1),
        input("audio_num_frames", 1),
        input("audio_token_indices", 4),
        input("audio_feature_slot", 1),
        input("audio_feature_offset", 1),
        input("audio_num_tokens", 1),
        input("audio_generation", 1),
    ]
}

fn graph(name: &str, kind: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: audio_inputs(),
    }
}

/// A graph with the given operation and no field-2 inputs: the shape
/// flarepack gives its audio towers.
fn bare(name: &str, kind: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    }
}

fn all_audio_graphs() -> Vec<GraphContract> {
    [64u64, 128, 256, 512, 750]
        .into_iter()
        .map(|cap| graph(&format!("audio{cap}"), 13))
        .collect()
}

fn audio_prefill() -> GraphContract {
    GraphContract {
        pending_token: None,
        name: "prefill64".to_string(),
        kind: 4,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            input("audio_token_indices", 4),
            input("audio_feature_slot", 1),
            input("audio_feature_offset", 1),
        ],
    }
}

fn package(graphs: Vec<GraphContract>, audio: Option<AudioCapacity>) -> PackageContracts {
    PackageContracts {
        path: "synthetic-audio.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio,
            graphs,
        },
        frontend: Default::default(),
        max_sequence_tokens: 2_048,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

/// The dense staging is Flare's dense staging: one state row per request,
/// not the catalogue-wide eight that the packed-speculative graphs declare.
///
/// Official Flare's live dense arm stages `request_state_rows`
/// `[1, 0 x 7]` at row 0 (Init, left in place by
/// `Prefill lanes [(0, 116)]`) and `[2, 0 x 7]` at row 1
/// (`Prefill lanes [(1, 1)]` and `[(1, 116)]`), in
/// `docs/receipts/state-row-stride-refutation-2026-11-09/logs/flare-dense-stage.log`.
/// The ticket's proposed `[1, 2, ..., 8]` block does not exist on the dense
/// path and does not fix row 0; this test pins the measured layout.
#[test]
fn dense_decode_stages_one_state_row_per_request_like_flare() {
    let mut dense = graph("decode2", 5);
    dense.state_rows_per_request = 1;
    dense.inputs = vec![ContractInput {
        name: "request_state_rows".to_string(),
        source: 15,
        indexing: 3,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }];
    let mut wide = graph("packed-speculative2x8", 8);
    wide.state_rows_per_request = 8;
    let pkg = package(vec![dense, wide], None);
    let mut plan = plan();
    plan.buffers = vec![BufferBinding {
        name: "request_state_rows".to_string(),
        capacity: 4 * 8 * 8,
        dtype: "int64".to_string(),
        shape: vec![4, 8],
        device: Some("device-5".to_string()),
        offset: Some(0),
        arena_selector: None,
    }];
    let lane = |slot: i64, state_slot: i64| BatchLane {
        slot,
        state_slot,
        generation: 1,
        consumed: 0,
        pending: 1,
        tokens: vec![1],
        pages: vec![0],
        sampling: ember_core::stage::Sampling::default(),
        budget: 1,
    };
    let (frame, _) = decode_batch(
        &pkg,
        &plan,
        "decode2",
        &[lane(0, 1), lane(1, 2)],
        &ember_core::stage::Sampling::default(),
        1,
        &[1],
        1,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the dense batch stages");
    let mut rows: Vec<(u64, Vec<i64>)> = frame
        .block(0)
        .into_iter()
        .filter(|w| w.buffer == "request_state_rows")
        .map(|w| {
            let words = w
                .data
                .as_deref()
                .expect("a staging write carries its bytes")
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect();
            (w.offset, words)
        })
        .collect();
    rows.sort_by_key(|(offset, _)| *offset);
    assert_eq!(rows.len(), 2, "one block per physical request row");
    assert_eq!(rows[0], (0, vec![1, 0, 0, 0, 0, 0, 0, 0]));
    assert_eq!(rows[1], (64, vec![2, 0, 0, 0, 0, 0, 0, 0]));

    // The batched dense arm stages the compact slot itself: compact row 0
    // writes state row 0 and row 1 writes state row 1, matching the
    // package `decodeN` attention's zero-based read of its state base.
    let (frame, _) = decode_batch(
        &pkg,
        &plan,
        "decode2",
        &[lane(0, 0), lane(1, 1)],
        &ember_core::stage::Sampling::default(),
        1,
        &[1],
        1,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the zero-based dense batch stages");
    let mut rows: Vec<(u64, Vec<i64>)> = frame
        .block(0)
        .into_iter()
        .filter(|w| w.buffer == "request_state_rows")
        .map(|w| {
            let words = w
                .data
                .as_deref()
                .expect("a staging write carries its bytes")
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect();
            (w.offset, words)
        })
        .collect();
    rows.sort_by_key(|(offset, _)| *offset);
    assert_eq!(rows[0], (0, vec![0, 0, 0, 0, 0, 0, 0, 0]));
    assert_eq!(rows[1], (64, vec![1, 0, 0, 0, 0, 0, 0, 0]));
}

/// A one-lane `decode1` exposes one compact row, so every per-request
/// block must be written at index 0 with the lane's own values.
///
/// The graph addresses `request_state_rows[0]` and `page_tables[0]` (the
/// measured `decode1` argument table), not the lane's physical slot. A
/// lane-1 launch staged at offset 64 therefore reads lane 0's state row and
/// page table. `DecodeStaging::CompactRow0` writes both at offset 0, while
/// `row_slot_ids[0]`, `row_generations[0]`, `query_lengths[0]` and
/// `live_rows` keep their existing compact-row addresses and the lane's
/// physical slot/value. `DecodeStaging::PhysicalSlot` remains the
/// multi-row `decodeN` layout and is asserted for contrast.
#[test]
fn per_lane_decode_stages_the_lane_own_values_at_compact_row_zero() {
    use ember_core::stage_contract::indexing::{REQUEST_ROW, SCALAR, SUBMISSION_ROW};

    let request = |name: &str, source: u64, indexing: u64, padding: i64| ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding,
        tensor: None,
    };
    let mut decode = graph("decode1", 5);
    decode.state_rows_per_request = 1;
    decode.inputs = vec![
        request("request_state_rows", 15, REQUEST_ROW, 0),
        request("page_tables", 14, REQUEST_ROW, 0),
        request("row_slot_ids", 2, SUBMISSION_ROW, -1),
        request("row_generations", 3, SUBMISSION_ROW, 0),
        request("query_lengths", 5, SUBMISSION_ROW, 0),
        request("live_rows", 4, SCALAR, 0),
    ];
    let pkg = package(vec![decode], None);
    let mut plan = plan();
    plan.buffers = vec![
        BufferBinding {
            name: "request_state_rows".to_string(),
            capacity: 4 * 8 * 8,
            dtype: "int64".to_string(),
            shape: vec![4, 8],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        },
        BufferBinding {
            name: "page_tables".to_string(),
            capacity: 4 * 16 * 4,
            dtype: "int32".to_string(),
            shape: vec![4, 16],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        },
        BufferBinding {
            name: "row_slot_ids".to_string(),
            capacity: 4 * 32 * 4,
            dtype: "int32".to_string(),
            shape: vec![4, 32],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        },
        BufferBinding {
            name: "row_generations".to_string(),
            capacity: 4 * 8 * 8,
            dtype: "int64".to_string(),
            shape: vec![4, 8],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        },
        BufferBinding {
            name: "query_lengths".to_string(),
            capacity: 4 * 8 * 4,
            dtype: "int32".to_string(),
            shape: vec![4, 8],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        },
        BufferBinding {
            name: "live_rows".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: vec![1],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        },
    ];
    let lane = |slot: i64| BatchLane {
        slot,
        state_slot: 1 + slot,
        generation: 3 + slot,
        consumed: 0,
        pending: 1,
        tokens: vec![1],
        pages: vec![10 + slot as i32, 7],
        sampling: ember_core::stage::Sampling::default(),
        budget: 1,
    };
    fn write<'a>(frame: &'a ember_core::Frame, name: &str) -> &'a ember_core::FrameWrite {
        frame
            .find(0, name)
            .unwrap_or_else(|| panic!("the per-lane decode stages {name}"))
    }
    let i64s = |data: Option<&[u8]>| -> Vec<i64> {
        data.expect("the staging write carries its bytes")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| i64::from_le_bytes(*chunk))
            .collect()
    };
    let i32s = |data: Option<&[u8]>| -> Vec<i32> {
        data.expect("the staging write carries its bytes")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i32::from_le_bytes(*chunk))
            .collect()
    };
    for slot in [0i64, 1] {
        for staging in [DecodeStaging::CompactRow0, DecodeStaging::PhysicalSlot] {
            let (frame, report) = decode_batch(
                &pkg,
                &plan,
                "decode1",
                &[lane(slot)],
                &ember_core::stage::Sampling::default(),
                1,
                &[1],
                1,
                staging,
                false,
            )
            .expect("the per-lane decode stages");
            assert_eq!(report.graph, "decode1");
            let row = match staging {
                DecodeStaging::CompactRow0 => 0,
                DecodeStaging::PhysicalSlot => slot as u64 * 64,
            };
            let state = write(&frame, "request_state_rows");
            assert_eq!(state.offset, row, "state block at {staging:?}");
            assert_eq!(
                i64s(state.data.as_deref())[..8],
                [1 + slot, 0, 0, 0, 0, 0, 0, 0],
                "the lane's own one-based state row, at {staging:?}"
            );
            let pages = write(&frame, "page_tables");
            assert_eq!(pages.offset, row, "page table at {staging:?}");
            assert_eq!(
                i32s(pages.data.as_deref())[..2],
                [10 + slot as i32, 7],
                "the lane's own pages, at {staging:?}"
            );
            let slots = write(&frame, "row_slot_ids");
            assert_eq!(slots.offset, 0);
            assert_eq!(i32s(slots.data.as_deref())[0], slot as i32);
            let generations = write(&frame, "row_generations");
            assert_eq!(generations.offset, 0);
            assert_eq!(i64s(generations.data.as_deref())[0], 3 + slot);
            let lengths = write(&frame, "query_lengths");
            assert_eq!(lengths.offset, 0);
            assert_eq!(i32s(lengths.data.as_deref())[0], 1);
            let live = write(&frame, "live_rows");
            assert_eq!(live.offset, 0);
            assert_eq!(i32s(live.data.as_deref()), vec![1]);
        }
    }
}

fn buffer(name: &str, dtype: &str, capacity: u64) -> BufferBinding {
    BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape: vec![capacity / if dtype == "int64" { 8 } else { 4 }],
        device: Some("device-5".to_string()),
        offset: Some(0),
        arena_selector: None,
    }
}

fn plan() -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: vec![ember_core::plan::Allocation {
            name: "device-5".to_string(),
            va: 0x1000_0000,
            size: 1 << 30,
            declared: 1 << 30,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 4,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            buffer("audio_input_features", "float32", 2_999 * 128 * 4),
            buffer("audio_input_features_mask", "int32", 2_999 * 4),
            buffer("audio_num_frames", "int32", 4),
            buffer("audio_num_tokens", "int32", 4),
            buffer("audio_feature_slot", "int32", 4),
            buffer("audio_feature_offset", "int32", 4),
            buffer("audio_generation", "int64", 8),
            buffer("audio_token_indices", "int32", 2_048 * 4),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

fn inputs(tokens: u32) -> ember_core::audio::AudioInputs {
    let mut feature_mask = vec![0; 2_999];
    for valid in feature_mask.iter_mut().take(9) {
        *valid = 1;
    }
    ember_core::audio::AudioInputs {
        features: vec![0.0; 2_999 * 128],
        feature_mask,
        num_frames: 9,
        num_tokens: tokens,
    }
}

#[test]
fn audio_buckets_are_smallest_cover_and_unknown_kinds_fail_by_name() {
    let pkg = package(
        vec![
            graph("audio64", 13),
            graph("audio128", 13),
            graph("audio750", 13),
        ],
        Some(capacity()),
    );
    assert_eq!(audio_graph(&pkg, 1).unwrap(), "audio64");
    assert_eq!(audio_graph(&pkg, 64).unwrap(), "audio64");
    assert_eq!(audio_graph(&pkg, 65).unwrap(), "audio128");
    assert_eq!(audio_graph(&pkg, 129).unwrap(), "audio750");
    assert!(audio_graph(&pkg, 751).is_err(), "no bucket may overrun");

    let wrong = package(vec![graph("audio64", 5)], Some(capacity()));
    let err = audio_graph(&wrong, 1).unwrap_err().to_string();
    assert!(
        err.contains("AUDIO (13)") && err.contains("audio64"),
        "{err}"
    );
}

#[test]
fn the_audio_tower_runs_after_admission_and_before_the_scattering_prefill() {
    let mut graphs = all_audio_graphs();
    graphs.extend([
        GraphContract {
            pending_token: None,
            name: "init1".to_string(),
            kind: 1,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        },
        GraphContract {
            pending_token: None,
            name: "prefill64".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        },
        GraphContract {
            pending_token: None,
            name: "decode1".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        },
    ]);
    let pkg = package(graphs, Some(capacity()));
    let audio = inputs(3);
    let names =
        super::default_ladder_with_media(&pkg, 4, 2, None, Some(&audio)).expect("ladder");
    assert_eq!(names[0], "init1");
    assert_eq!(names[1], "audio64");
    assert_eq!(names[2], "prefill64");
    assert!(!names.contains(&"audio750".to_string()));
    let text = super::default_ladder_with_media(&pkg, 4, 2, None, None).expect("text ladder");
    assert!(!text.iter().any(|name| name.starts_with("audio")));

    let mut no_init = all_audio_graphs();
    no_init.push(GraphContract {
        pending_token: None,
        name: "prefill64".to_string(),
        kind: 4,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    });
    let no_init = package(no_init, Some(capacity()));
    let names = super::default_ladder_with_media(&no_init, 4, 2, None, Some(&audio))
        .expect("ladder without admission");
    assert_eq!(names[0], "audio64", "the tower still precedes prefill");
}

/// B1: only the final prefill chunk samples. Init and intermediate chunks
/// leave `request_pending_token` untouched, so the serving loop must not
/// consult it there (a previous request's stop id could still be present).
#[test]
fn only_the_final_prefill_chunk_is_reported_as_sampling() {
    let pkg = package(
        vec![
            bare("init1", 1),
            bare("prefill64", 4),
            bare("prefill64", 4),
            bare("decode1", 5),
        ],
        None,
    );
    let ids = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let sampling = ember_core::stage::Sampling::default();
    let (_, reports) = super::ladder_with_audio(
        &pkg,
        &plan(),
        &["init1", "prefill64", "prefill64", "decode1"],
        &ids,
        None,
        2,
        &sampling,
        &[],
        None,
        &[None, Some((0, 4)), Some((4, 8)), None],
        super::Placement::default(),
    )
    .expect("the chunked ladder builds");
    assert_eq!(reports.len(), 4);
    assert!(!reports[0].sample, "init does not sample");
    assert!(
        !reports[1].sample,
        "an intermediate prefill does not sample"
    );
    assert!(
        reports[2].sample,
        "the final prefill publishes the first token"
    );
    assert!(reports[3].sample, "decode samples one token");
}

#[test]
fn the_tower_builds_a_frame_even_with_the_prefill_index_row_bound() {
    let mut graphs = all_audio_graphs();
    graphs.push(audio_prefill());
    let pkg = package(graphs, Some(capacity()));
    let ids = [256_000u32, 258_881, 258_881, 258_881, 258_883];
    let audio = inputs(3);
    let sampling = ember_core::stage::Sampling::default();
    let (frame, reports) = super::ladder_with_audio(
        &pkg,
        &plan(),
        &["audio64"],
        &ids,
        None,
        4,
        &sampling,
        &[],
        Some(&audio),
        &[None],
        super::Placement::default(),
    )
    .expect("the audio tower builds");
    assert_eq!(reports[0].graph, "audio64");
    assert!(reports[0].skipped.is_empty(), "{:?}", reports[0].skipped);
    assert!(frame
        .writes
        .iter()
        .any(|w| w.buffer == "audio_input_features"));

    let bad_slot = super::Placement {
        audio_feature_slot: 4,
        ..super::Placement::default()
    };
    let err = super::ladder_with_audio(
        &pkg,
        &plan(),
        &["audio64"],
        &ids,
        None,
        4,
        &sampling,
        &[],
        Some(&audio),
        &[None],
        bad_slot,
    )
    .expect_err("slot outside capacity is refused");
    assert!(err.to_string().contains("feature slot 4"), "{err}");
}

/// A package with audio-named graphs but no `AudioCapacity` must still load:
/// P2 carries five `audio64..750` records with kind `Decode` because the
/// upstream protocol has no audio operation, and every audio request is
/// refused by name before staging. The operation gate still applies once a
/// surface exists, so only a declared surface makes an audio graph's
/// operation a load-time error.
#[test]
fn audio_named_graphs_are_version_checked_only_with_a_surface() {
    let no_surface = package(vec![graph("audio64", 5), graph("decode1", 5)], None);
    validate_audio_graphs(&no_surface.model).expect("inert audio graphs load");

    let wrong_kind = package(vec![graph("audio64", 5)], Some(capacity()));
    let err = validate_audio_graphs(&wrong_kind.model).unwrap_err();
    assert!(err.to_string().contains("not AUDIO (13)"), "{err}");

    let declared = package(vec![graph("audio64", 13)], Some(capacity()));
    validate_audio_graphs(&declared.model).expect("a declared audio graph loads");
}

/// A text ladder must never choose an audio tower as its decode graph.
/// flarepack labels `audio64..750` kind `Decode`; `audio64` has twin key
/// `(64, 0)`, so it beats `decode128` and is the only *plain* decode in a
/// package that ships just `decode1-no-mtp`. Staging it would launch the
/// audio tower with no inputs and sample from it.
#[test]
fn a_text_ladder_never_selects_an_audio_record_as_decode() {
    for decode in ["decode128", "decode1-no-mtp"] {
        let pkg = package(
            vec![
                bare("init1", 1),
                bare("prefill64", 4),
                bare("snapshot1", 3),
                bare("restore1", 2),
                bare("audio64", 5),
                bare(decode, 5),
            ],
            None,
        );
        let ladder = super::default_ladder(&pkg, 4, 2).expect("text ladder");
        assert!(
            ladder.iter().all(|name| !name.starts_with("audio")),
            "{decode}: {ladder:?}"
        );
        assert!(
            ladder.iter().any(|name| name == decode),
            "{decode}: {ladder:?}"
        );

        let (split, _) = super::default_ladder_split(&pkg, 8, 2, 4).expect("split ladder");
        assert!(
            split.iter().all(|name| !name.starts_with("audio")),
            "{decode}: {split:?}"
        );
        assert!(
            split.iter().any(|name| name == decode),
            "{decode}: {split:?}"
        );

        let resume = super::default_ladder_resume(&pkg, 4, 8, 2, None).expect("resume ladder");
        assert!(
            resume.iter().all(|name| !name.starts_with("audio")),
            "{decode}: {resume:?}"
        );
        assert!(
            resume.iter().any(|name| name == decode),
            "{decode}: {resume:?}"
        );

        assert!(
            !decode_binds_shared_sampling(&pkg),
            "{decode} binds no shared sampling"
        );
    }
}

/// The load path, not just `validate_audio_graphs`, must accept P2. The
/// fixture is the exact model-contract envelope from the package; loading it
/// must keep all 52 graphs, carry no audio surface, and still pick a real
/// text decode for the ladder.
#[test]
fn the_p2_fixture_loads_and_never_decodes_with_an_audio_graph() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/flarepack-gemma4-audio-contract.bin"
    );
    let pkg =
        PackageContracts::load_tail_for_test(std::path::Path::new(fixture)).expect("P2 loads");
    assert_eq!(pkg.model.version, 1);
    assert_eq!(pkg.model.vocabulary, 262_144);
    assert_eq!(pkg.model.graphs.len(), 52);
    assert!(pkg.model.audio.is_none());
    assert_eq!(
        pkg.model
            .graphs
            .iter()
            .filter(|g| g.name.starts_with("audio"))
            .count(),
        5
    );
    let ladder = super::default_ladder(&pkg, 4, 2).expect("text ladder");
    assert!(
        ladder.iter().all(|name| !name.starts_with("audio")),
        "{ladder:?}"
    );
    assert!(ladder.iter().any(|name| name == "decode1"), "{ladder:?}");
}

/// A package with no complete speculative graph must serve the same dense
/// ladder with or without `--mtp`; the fallback in `plan_ladder` is not a
/// second planning path. This is the host half of the M1 dense-control
/// requirement; output parity still needs the GPU arm in `docs/92`.
#[test]
fn a_zero_speculative_graph_package_plans_the_same_dense_ladder() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/flarepack-qwen35-contract.bin"
    );
    let pkg = PackageContracts::load_tail_for_test(std::path::Path::new(fixture))
        .expect("qwen3.5 contract loads");
    assert!(
        pkg.model
            .graphs
            .iter()
            .all(|graph| graph.kind != kind::SPECULATIVE),
        "the fixture must have no speculative graph"
    );
    let dense = super::default_ladder(&pkg, 53, 8).expect("dense ladder");
    let fallback = super::default_ladder_with_images(&pkg, 53, 8, &[], None)
        .expect("no-MTP image path with an empty image list");
    assert_eq!(dense, fallback);
}

#[test]
fn audio_admission_rejects_surface_counts_and_buffer_mismatches() {
    let mut graphs = all_audio_graphs();
    graphs.push(audio_prefill());
    let pkg = package(graphs, Some(capacity()));
    let ids = [256_000u32, 258_881, 258_881, 258_881, 258_883, 7];
    validate_audio_request(&pkg, &plan(), &ids, &inputs(3)).expect("valid request");

    let err = validate_audio_request(&pkg, &plan(), &ids, &inputs(2)).unwrap_err();
    assert!(err.to_string().contains("token count mismatch"), "{err}");

    let no_eoa = [256_000u32, 258_881, 258_881, 258_881, 7];
    let err = validate_audio_request(&pkg, &plan(), &no_eoa, &inputs(3)).unwrap_err();
    assert!(err.to_string().contains("begin marker"), "{err}");

    let text_only = package(vec![graph("audio64", 13)], None);
    let err = validate_audio_request(&text_only, &plan(), &ids, &inputs(3)).unwrap_err();
    assert!(err.to_string().contains("no audio surface"), "{err}");

    let mut unknown = capacity();
    unknown.version = 2;
    let unknown_pkg = package(vec![graph("audio64", 13)], Some(unknown));
    let err = validate_audio_request(&unknown_pkg, &plan(), &ids, &inputs(3)).unwrap_err();
    assert!(
        err.to_string().contains("unknown AudioCapacity version"),
        "{err}"
    );

    let mut short = plan();
    short
        .buffers
        .iter_mut()
        .find(|b| b.name == "audio_input_features")
        .unwrap()
        .capacity -= 4;
    let err = validate_audio_request(&pkg, &short, &ids, &inputs(3)).unwrap_err();
    assert!(err.to_string().contains("audio_input_features"), "{err}");

    let mut no_binding_graphs = all_audio_graphs()
        .into_iter()
        .map(|graph| GraphContract {
            pending_token: None,
            inputs: audio_inputs().into_iter().take(7).collect(),
            ..graph
        })
        .collect::<Vec<_>>();
    no_binding_graphs.push(audio_prefill());
    let no_binding = package(no_binding_graphs, Some(capacity()));
    let err = validate_audio_request(&no_binding, &plan(), &ids, &inputs(3)).unwrap_err();
    assert!(err.to_string().contains("audio_generation"), "{err}");

    let mut no_scatter = all_audio_graphs();
    no_scatter.push(GraphContract {
        pending_token: None,
        inputs: vec![input("audio_feature_slot", 1)],
        ..audio_prefill()
    });
    let no_scatter = package(no_scatter, Some(capacity()));
    let err = validate_audio_request(&no_scatter, &plan(), &ids, &inputs(3)).unwrap_err();
    assert!(
        err.to_string().contains("prefill64")
            && err.to_string().contains("audio_token_indices"),
        "{err}"
    );
}
