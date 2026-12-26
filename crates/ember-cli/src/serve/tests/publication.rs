//! The `publication` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;

mod boot_seeded;
mod controls;
mod cost;
mod frames;
mod front_stamp;
mod incremental;
mod routes;
mod sink;
mod streaming;
pub(crate) use incremental::incremental_text_tokenizer;
pub(crate) use incremental::reasoning_stop_tokenizer;
pub(crate) use routes::batch_chat_reply;
pub(crate) use routes::has_cors_grant;
pub(crate) use routes::response_headers;
pub(crate) use streaming::streamed_content;

/// The prompt-array `max_tokens: 0` path builds its own request shape: it runs
/// through `run_completion_zero_group`, whose record must still name the
/// completions API, the requested zero budget and the stream flag instead of
/// falling back to the chat defaults.
#[test]
fn a_zero_budget_prompt_array_records_its_request_shape() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let dir = std::env::temp_dir().join(format!(
        "ember-zero-group-log-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("requests.jsonl");
    let mut serving = replay_serving(false, &tokens, false);
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-zero-group",
        )
        .expect("open request log"),
    ));
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "prompt": ["hi", "ho"],
                "max_tokens": 0,
                "stream": true,
                "temperature": 0.25,
                "stop": ["END"],
            }))
            .expect("a completions body"),
            String::new(),
            None,
        )
        .expect("a zero-budget prompt array");
    let reply = read_reply(client);
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    let text = std::fs::read_to_string(&path).expect("request log");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "one line per group request: {text}");
    let value: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON line");
    assert_eq!(value["api"], "completions");
    assert_eq!(value["max_tokens"], 0);
    assert_eq!(value["stream"], true);
    assert_eq!(value["temperature"], 0.25);
    assert_eq!(value["stop_sequences"], 1);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn request_log_uses_the_public_protocol_response_id() {
    let dir = std::env::temp_dir().join(format!(
        "ember-protocol-ids-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("requests.jsonl");
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &[ids[&'h']], true);
    serving.metrics.journal = Some(std::sync::Arc::new(
        journal::Journal::open_in(&dir).unwrap(),
    ));
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu",
        )
        .unwrap(),
    ));
    let mut public_ids = Vec::new();
    for (route, body) in [
        (
            "/v1/messages",
            serde_json::json!({"model": "replay-model", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/responses",
            serde_json::json!({"input": "hi", "max_output_tokens": 1}),
        ),
    ] {
        let reply = run_handle_request_with_headers(
            &mut serving,
            route,
            body,
            "anthropic-version: 2023-06-01\nx-request-id: not-an-envelope\n",
        );
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        public_ids.push(response_body(&reply)["id"].as_str().unwrap().to_owned());
    }
    let text = std::fs::read_to_string(&path).unwrap();
    drop(serving);
    let logged: Vec<_> = text
        .lines()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line).unwrap()["request_id"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(logged, public_ids);
    let mut captured = std::collections::BTreeMap::new();
    for segment in std::fs::read_dir(dir.join("ember-request-records")).unwrap() {
        let text = std::fs::read_to_string(segment.unwrap().path()).unwrap();
        for line in text.lines() {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            let kind = row["kind"].as_str().unwrap();
            if matches!(kind, "body" | "reply" | "request") {
                let id = row["data"]["request_id"].as_str().unwrap();
                *captured
                    .entry((kind.to_owned(), id.to_owned()))
                    .or_insert(0) += 1;
            }
        }
    }
    for id in public_ids {
        for kind in ["body", "reply", "request"] {
            assert_eq!(captured.remove(&(kind.to_owned(), id.clone())), Some(1));
        }
    }
    assert!(captured.is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

// ---- Production `Serving::handle_request` contract replay ---------------
//
// These tests do not call a projection helper. They build the real
// `Serving` (with no CUDA session), post a real HTTP body through
// `Serving::handle_request`, and let the production contract ingress,
// admission, `SingleRequestNonLogprobSink`, `chat_reply` and SSE terminal
// writers run over a loopback socket. Only the CUDA ladder is replaced by a
// deterministic token script, exactly as the existing CPU lane harness
// replaces stage/prepare/decode. Removing the production sink call site
// therefore fails these tests.

/// A tokenizer whose text tokens are single characters plus the Gemma 4
/// image/audio markers. One-character output tokens make every publication
/// boundary explicit, so a cross-token stop is genuinely cross-token.
pub(crate) fn replay_tokenizer() -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    replay_tokenizer_with_image_marker("<｜image｜>")
}

/// The live DSV41 checkpoint's added vocabulary: the declared placeholder id
/// 129264 is spelled `<｜deepseek_image｜>`, while the recipe fixture spells
/// the same id `<｜image｜>`. Serving must resolve the placeholder by the
/// contract's id, so a synthetic tokenizer that only carries the recipe
/// spelling cannot exercise the live package.
pub(crate) fn replay_live_dsv41_tokenizer(
) -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    replay_tokenizer_with_image_marker("<｜deepseek_image｜>")
}

fn replay_tokenizer_with_image_marker(
    image_marker: &str,
) -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    let mut vocab = serde_json::Map::new();
    let mut ids = std::collections::HashMap::new();
    let mut next = 1u32;
    for byte in 0x20u8..=0x7e {
        let ch = byte as char;
        let rendered = ch.to_string();
        let token = if ch == ' ' {
            "\u{2581}"
        } else {
            rendered.as_str()
        }
        .to_string();
        vocab.insert(token.clone(), serde_json::json!(next));
        ids.insert(ch, next);
        next += 1;
    }
    for (ch, token) in [('\n', "\n"), ('\r', "\r"), ('\t', "\t")] {
        vocab.insert(token.to_string(), serde_json::json!(next));
        ids.insert(ch, next);
        next += 1;
    }
    // The byte-fallback spelling of a symbol the char map does not carry.
    for byte in 0u16..=255 {
        vocab.insert(
            format!("<0x{byte:02X}>"),
            serde_json::json!(1000 + byte as u32),
        );
    }
    let mut added = vec![
        ("<|image>", 200u32),
        ("<|image|>", 201),
        ("<image|>", 202),
        ("<|turn>", 210),
        ("<turn|>", 211),
        ("<bos>", 212),
        ("<|audio>", 256_000),
        ("<|audio|>", 258_881),
        ("<audio|>", 258_883),
        // DeepSeek V4.1 markers; the internal image ids (129280..129283)
        // are produced by expansion, never tokenized from text.
        ("<｜begin▁of▁sentence｜>", 129_000),
        ("<｜User｜>", 129_001),
        ("<｜Assistant｜>", 129_002),
        ("<think>", 129_003),
        ("</think>", 129_004),
        // The two markers the DeepSeek-compatible Messages surface needs:
        // a system turn and the client's `latest_reminder` preamble.
        ("<｜System｜>", 129_005),
        ("<｜latest_reminder｜>", 129_006),
        // Literal replay IDs for a generated call and its next assistant turn.
        ("<｜end▁of▁sentence｜>", 129_008),
    ];
    added.push((image_marker, 129_264));
    let mut added_json: Vec<serde_json::Value> = added
        .iter()
        .map(|(content, id)| serde_json::json!({"id": id, "content": content, "special": true}))
        .collect();
    // The shipped DSML marker is an added token, not a hidden special token.
    added_json.push(serde_json::json!({"id": 128825, "content": "｜DSML｜", "special": false}));
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": added_json,
        "model": {"vocab": vocab, "merges": [], "byte_fallback": true},
        "normalizer": {"pattern": {"String": " "}, "content": "\u{2581}"}
    });
    (
        ember_core::Tokenizer::from_json(json.to_string().as_bytes()).expect("replay tokenizer"),
        ids,
    )
}

pub(crate) fn replay_input(
    name: &str,
    source: u64,
    indexing: u64,
) -> ember_core::contract::ContractInput {
    ember_core::contract::ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

/// A package contract with the Gemma 4 frontend and both media surfaces.
/// The audio side carries exactly the version-1 geometry and bindings
/// `contract_stage::validate_audio_request` requires.
pub(crate) fn replay_contracts(with_audio: bool) -> crate::contract_stage::PackageContracts {
    let graph = |name: &str, kind: u64, inputs: Vec<ember_core::contract::ContractInput>| {
        ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs,
        }
    };
    let mut graphs = vec![
        graph("init1", 1, Vec::new()),
        graph("prefill64", 4, Vec::new()),
        graph("decode1", 5, Vec::new()),
        graph("vision4096", 7, Vec::new()),
    ];
    let audio = if with_audio {
        let cap = ember_core::AudioCapacity {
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
        };
        let audio_inputs = || {
            [
                "audio_input_features_mask",
                "audio_num_frames",
                "audio_feature_slot",
                "audio_feature_offset",
                "audio_num_tokens",
                "audio_generation",
            ]
            .iter()
            .map(|name| replay_input(name, 40, 1))
            .chain(std::iter::once(replay_input("audio_input_features", 40, 1)))
            .collect::<Vec<_>>()
        };
        for bucket in [64, 128, 256, 512, 750] {
            graphs.push(graph(&format!("audio{bucket}"), 13, audio_inputs()));
        }
        // Every prefill of an audio package scatters the tower output.
        if let Some(prefill) = graphs.iter_mut().find(|g| g.name == "prefill64") {
            prefill.inputs = [
                "audio_token_indices",
                "audio_feature_slot",
                "audio_feature_offset",
            ]
            .iter()
            .map(|name| replay_input(name, 40, if *name == "audio_token_indices" { 4 } else { 1 }))
            .collect();
        }
        Some(cap)
    } else {
        None
    };
    crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/replay-package"),
        model: ember_core::ModelContract {
            version: 1,
            // Zero means "use the tokenizer's id bound"; the replay
            // tokenizer carries the 256k audio ids.
            vocabulary: 0,
            vision: ember_core::VisionCapacity {
                features_per_request: 4096,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![4096],
                feature_slots: 1,
            },
            cache: ember_core::CacheContract {
                page_tokens: 16,
                ..ember_core::CacheContract::default()
            },
            frontend: ember_core::FrontendContract {
                image_token: Some(201),
                assistant_marker: "<|turn>model\n".to_string(),
                ..ember_core::FrontendContract::default()
            },
            audio,
            graphs,
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 16,
        serving_concurrency: 1,
        serving_model_id: "replay-model".to_string(),
        serving_snapshots: 8,
        prefill_chunk_size: 0,
    }
}

/// A DSV41 contract with the layout-7 row-major profile and the declared
/// span. Reuses the replay graph names so the production ingress and sink
/// run unchanged; only the frontend and vision declaration are DSV41's.
pub(crate) fn replay_dsv41_contracts() -> crate::contract_stage::PackageContracts {
    let mut contracts = replay_contracts(false);
    contracts.model.vocabulary = 129_280;
    contracts.model.frontend.image_layout = Some(7);
    contracts.model.frontend.image_preparation = Some(7);
    contracts.model.frontend.image_token = Some(129_281);
    contracts.model.frontend.image_span = Some(ember_core::contract::ImageSpanContract {
        start_token: 129_280,
        end_token: 129_283,
        max_tokens: 1024,
        interior_tokens: vec![129_282],
        unscoped_tokens: Vec::new(),
    });
    contracts.model.vision = ember_core::VisionCapacity {
        features_per_request: 4096,
        max_images: 4,
        patches_per_feature: 9,
        patch_capacities: vec![576, 1152, 2304, 4608, 9216],
        feature_slots: 1,
    };
    contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("vision"));
    for capacity in [576u64, 1152, 2304, 4608, 9216] {
        contracts.model.graphs.push(ember_core::GraphContract {
            pending_token: None,
            name: format!("vision{capacity}"),
            kind: 7,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    }
    contracts.frontend = ember_core::FrontendSettings {
        image_placeholder_token: Some(129_264),
        image: Some(ember_core::contract::ImageSettings {
            deepseek_row_major: Some(ember_core::contract::DeepseekRowMajorImage {
                min_pixels: 3_136,
                max_tokens: 1024,
                max_width_height_ratio: None,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    contracts
}

/// The live package's image profile: the same declared span and placeholder
/// id as [`replay_dsv41_contracts`], with the checkpoint's real min-pixel lift
/// (`docs/349` §1.1: 295,936 px, not the tiny test value).
pub(crate) fn replay_dsv41_live_contracts() -> crate::contract_stage::PackageContracts {
    let mut contracts = replay_dsv41_contracts();
    contracts
        .frontend
        .image
        .as_mut()
        .expect("the DSV41 fixture declares an image profile")
        .deepseek_row_major
        .as_mut()
        .expect("the DSV41 fixture declares the row-major profile")
        .min_pixels = 295_936;
    contracts
}

pub(crate) fn replay_dsv41_serving(tokens: &[u32], stopped: bool) -> Serving {
    let mut serving = replay_serving(false, tokens, stopped);
    serving.contracts = replay_dsv41_contracts();
    serving.image_bounds =
        crate::contract_stage::image_bounds(&serving.contracts).expect("dsv41 image bounds");
    serving.image_geometry =
        crate::contract_stage::image_geometry(&serving.contracts).expect("dsv41 image geometry");
    serving.chat = crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(include_bytes!(
            "../../../../../fixtures/deepseek-encoder/deepseek_encoder.json"
        )),
    );
    assert!(serving.chat.supports_images());
    assert!(
        serving.chat.refusal().is_none(),
        "{:?}",
        serving.chat.refusal()
    );
    serving.render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: serving.chat.style,
        ..ember_core::RenderOptions::default()
    };
    serving
}

/// [`replay_dsv41_serving`] with the live checkpoint tokenizer's added-token
/// spellings. The declared placeholder id is the same 129264; only the
/// spelling differs, which is exactly the live package's shape.
pub(crate) fn replay_dsv41_live_serving(tokens: &[u32], stopped: bool) -> Serving {
    let mut serving = replay_dsv41_serving(tokens, stopped);
    serving.contracts = replay_dsv41_live_contracts();
    serving.image_bounds =
        crate::contract_stage::image_bounds(&serving.contracts).expect("live image bounds");
    serving.image_geometry =
        crate::contract_stage::image_geometry(&serving.contracts).expect("live image geometry");
    let (tokenizer, _ids) = replay_live_dsv41_tokenizer();
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving
}

/// The exact buffers `validate_audio_request` shape-checks.
pub(crate) fn replay_plan() -> ember_core::LoadPlan {
    let buffer = |name: &str, capacity: u64, dtype: &str| ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape: Vec::new(),
        device: None,
        offset: None,
        arena_selector: None,
    };
    let buffers = vec![
        buffer("audio_input_features", 2_999 * 128 * 4, "float32"),
        buffer("audio_input_features_mask", 2_999 * 4, "int32"),
        buffer("audio_num_frames", 4, "int32"),
        buffer("audio_feature_slot", 4, "int32"),
        buffer("audio_feature_offset", 4, "int32"),
        buffer("audio_num_tokens", 4, "int32"),
        buffer("audio_generation", 8, "int64"),
        buffer("audio_token_indices", 4096, "int32"),
    ];
    ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

/// The real serving state `handle_request` needs, with no CUDA session.
pub(crate) fn replay_serving(with_audio: bool, tokens: &[u32], stopped: bool) -> Serving {
    let contracts = replay_contracts(with_audio);
    let (tokenizer, _ids) = replay_tokenizer();
    let chat = crate::chat_frontend::ChatFrontend::select(None, "<|turn>model\n", None);
    assert!(chat.supports_images(), "replay frontend must admit media");
    assert!(chat.refusal().is_none(), "replay frontend must render");
    let render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: chat.style,
        ..ember_core::RenderOptions::default()
    };
    Serving {
        s: SessionSlot::empty(),
        capture: None,
        logprob_geometry: None,
        logprob_surface_error: None,
        prompt_logprob_surface: PromptLogprobSurface::Absent,
        logits_dump: None,
        grammar: None,
        contract: true,
        image_bounds: crate::contract_stage::image_bounds(&contracts).expect("replay image bounds"),
        image_geometry: crate::contract_stage::image_geometry(&contracts)
            .expect("replay image geometry"),
        audio_silence_rms: 0.0,
        contracts,
        namespace: "replay",
        model_id: "replay-model".to_string(),
        overlay: None,
        discovery_created: 0,
        max_tokens: 4096,
        page_table_reach: 0,
        sse_keepalive: std::time::Duration::ZERO,
        prefill_chunk: 128,
        prefill_batch: PrefillBatch::Auto,
        prefill_batches: Vec::new(),
        prefill_shared_sampling: false,
        cohort_logged: false,
        decode_attn: DecodeAttn::Auto,
        decode_step: DecodeStep::Package,
        decode_wave: DecodeWave::Serial,
        decode_exclude: DecodeExclusions::default(),
        decode_step_refusals: std::collections::BTreeSet::new(),
        lane_attn_available: false,
        feature_slots: FeatureSlotPool::new(1),
        defaults: Defaults {
            max_new_tokens: None,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            prefix_tokens: None,
        },
        cached: CachedRing::new(),
        resident_chain_index: ResidentChainIndex::new(),
        session_owners: SessionOwnershipIndex::new(),
        peer_block_cache: crate::dual_mode::peer_block_cache::DualModePeerBlockCache::default(),
        dual_mode_digests: crate::dual_mode::digest_cache::DualModeDigestCache::default(),
        slot_lo: 1,
        slot_hi: 8,
        next_slot: 1,
        snapshot_row_lo: 1,
        snapshot_pages: Vec::new(),
        reserved_snapshots: std::collections::BTreeSet::new(),
        generations: std::collections::HashMap::new(),
        last_admitted_epoch: std::collections::HashMap::new(),
        prefix_boot: None,
        prefix_hook: ServingPrefixHook::new(),
        cache_events: Default::default(),
        prefix_seq: 0,
        cache_epoch: std::time::Instant::now(),
        #[cfg(test)]
        // Newly stored prefixes are active. Time-sensitive eviction tests
        // advance this clock explicitly instead of aging while descheduled.
        cache_now_override: Some(1),
        ring_alloc_clock: 0,
        turn_clock: 0,
        reply_row_displacements: 0,
        page_tokens: 16,
        eos: Vec::new(),
        allow_ignore_eos: false,
        exact_resume: false,
        exact_continue: false,
        reply_continue: false,
        reply_continue_gate: crate::serve::reply_continue::ReplyContinueGate::default(),
        trailing_anchor_gate: crate::serve::cache::TrailingAnchorGate::default(),
        overflow: None,
        host_tier: crate::serve::host_tier::HostTier::new(false),
        allow_test_requests: false,
        greedy: false,
        api_keys: None,
        cors_origins: Vec::new(),
        files: std::sync::Arc::new(files::FileStore::default()),
        continuations: std::sync::Arc::new(continuations::ContinuationStore::default()),
        prefix_cache: false,
        session_cache: false,
        mtp: false,
        mtp_catalog: None,
        narrow_mtp_catalog: None,
        cp_decode_mtp_catalog: None,
        narrow_prefill_batches: Vec::new(),
        mtp_policy: crate::mtp_serve::VerificationPolicy::default(),
        mtp_costs: crate::mtp_serve::DenseFallbackPolicy::default(),
        mtp_acceptance: crate::mtp_serve::AcceptanceEstimate::default(),
        mtp_round_costs: crate::mtp_serve::RoundCosts::new(),
        mtp_calibration: None,
        measured_round_costs: crate::mtp_serve::RoundCosts::new(),
        spec_round: None,
        wide_round: None,
        legacy_round: None,
        fallback_round: false,
        projected_wide: None,
        graph_builds: 0,
        mtp_forecast_prior: (0..crate::mtp_serve::MAX_SPECULATIVE_DRAFTS)
            .map(|depth| 0.5f32.powi(depth as i32 + 1))
            .collect(),
        mtp_forecast_observed: false,
        mtp_confidence: false,
        mtp_split_enabled: false,
        packed_masks: None,
        wave_delivery: None,
        mtp_split_depth: Default::default(),
        last_split_round: None,
        crowded_pricing: None,
        spec_stage_us: 0,
        wave_upload: Default::default(),
        sa_upload: Default::default(),
        wide_p2p_hydrated_sources: std::collections::HashMap::new(),
        prefill_upload: Default::default(),
        prefill_upload_alt: Default::default(),
        local_state_burst: Default::default(),
        wave_resident: crate::serve::mtp::wave_upload::WaveResident::from_boot(false),
        spec_upload_us: 0,
        spec_upload_counts: Default::default(),
        spec_sync_us: 0,
        spec_read_us: 0,
        spec_build_us: 0,
        spec_launch_us: 0,
        spec_gate_us: 0,
        spec_wake_us: None,
        plan_board_wait_us: 0,
        plan_board_wake_us: 0,
        boundary_plan_us: 0,
        window_plan_us: 0,
        window_discards: 0,
        wide_stage: Default::default(),
        prefill_split: 64,
        max_batch: 1,
        decode_costs: crate::decode_cover::CoverCosts::new(),
        deterministic: false,
        diagnostic_forced_decode: false,
        state_block_rows: 1,
        step_log: None,
        step_timeline: None,
        timeline_gap: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        dp_ep_step_boundary_started: None,
        timeline_launch: std::cell::Cell::new(None),
        timeline_gate_ns: std::cell::Cell::new(0),
        timeline_events_ok: std::cell::Cell::new(false),
        retired_timeline_end: None,
        spec_timeline_event_pool: None,
        perf: DevicePerf::default(),
        pending_perf: None,
        event_pool: Vec::new(),
        dense_upload_arenas: Vec::new(),
        dense_upload_arena_failed: false,
        dense_resident: crate::serve::dense::DenseResident::from_boot(false, false),
        dense_zero_buf: Vec::new(),
        dense_disabled_grammar_mask: Vec::new(),
        mtp_upload_arena: None,
        mtp_upload_arena_failed: false,
        contract_stage: staging::PrefillStage::default(),
        trace_tokens: false,
        trace_batch: false,
        dense_launch_started: Vec::new(),
        decode_graph: Some("decode1".to_string()),
        decode_graph_arc: None,
        cached_prefetch_graph: None,
        cached_single_cover: None,
        dense_inflight: None,
        pending_page_scratch: None,
        spec_ready_at: None,
        spec_idle: IdleWindow::default(),
        round_publisher: Default::default(),
        round_trace: None,
        round_journal: Default::default(),
        census: None,
        round_lanes: 0,
        round_spec: false,
        round_prepared: None,
        planner_summary: None,
        dense_launch_graphs: std::collections::BTreeMap::new(),
        prepared_step_plan: None,
        spec_staged: None,
        spec_fenced: Vec::new(),
        spec_boundary_waits: SpecBoundaryWaits::default(),
        spec_inflight: false,
        spec_inflight_round: None,
        spec_queue: Default::default(),
        pending_page: None,
        wave_ahead: Default::default(),
        narrow_header_ahead: Default::default(),
        spec_upload_stream: None,
        spec_consumer_event: None,
        spec_upload_event: None,
        dual_mode_p2p_stream: None,
        dual_mode_phase1_event: None,
        wide_p2p_async: Default::default(),
        phase1_source_hold: Phase1SourceHold::default(),
        spec_frame_probe: std::collections::BTreeMap::new(),
        spec_next_step: None,
        spec_next_pool: std::collections::BTreeSet::new(),
        spec_boundary_prepares: 0,
        spec_post_sync_tail: PostSyncTail::default(),
        spec_prepared_step_used: false,
        spec_post_sync_start: None,
        spec_frames_built_during_flight: 0,
        spec_frames_built_after_sync: 0,
        spec_post_sync_reads: 0,
        spec_post_sync_launches: 0,
        retired_launches: Vec::new(),
        abandoned_launch: false,
        stop_disposition: false,
        launch_fingerprint: None,
        launch_gate_graph: None,
        current_plan: None,
        planned_prefill_slots: std::collections::BTreeSet::new(),
        prepared_joins: Vec::new(),
        join_preadmit: false,
        pre_admitting: false,
        generation: crate::launch_plan::UNTAGGED_GENERATION,
        gate_skew: None,
        #[cfg(test)]
        forced_admission_refusal: None,
        gate_entries: std::cell::Cell::new(0),
        rank: 0,
        world: false,
        #[cfg(test)]
        test_world: None,
        #[cfg(test)]
        prefix_refusal_log: Vec::new(),
        #[cfg(test)]
        join_cohorts: Vec::new(),
        #[cfg(test)]
        prefill_turns: Vec::new(),
        #[cfg(test)]
        packed_prefill_launches: Vec::new(),
        #[cfg(test)]
        deferred_drain_at: None,
        #[cfg(test)]
        scripted_decode: false,
        #[cfg(test)]
        scripted_dense_us: 0,
        scripted_sigint_at_step: None,
        #[cfg(test)]
        test_lookahead_session: None,
        plan_seq: 0,
        admission_mode: crate::continuous::AdmissionMode::Wave,
        admission_prefill_chunk: 1024,
        admission_join_active: false,
        world_join_pending: false,
        host_pacing_armed: false,
        host_restore_defer: false,
        suppress_host_candidate: false,
        decode_shared_sampling: false,
        dense_decode: true,
        submission: 0,
        backed: Some(BackedPages {
            pages: 64,
            page_bytes: 1024,
        }),
        kv_pool: None,
        hygiene: KvHygiene::Off,
        kv_planes: Vec::new(),
        warm_restart: None,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
        context_dead: false,
        engram_mode: crate::engram_delivery::EngramMode::Full,
        engram_delivery: None,
        metrics: Metrics::default(),
        self_test: None,
        self_test_window: crate::serve::self_test::Window::default(),
        metrics_snapshot: None,
        prefill_launches: 0,
        prefill_rung_costs: crate::launch_plan::PrefillCostTracker::default(),
        graph_uploads: 0,
        tokenizer: std::sync::Arc::new(tokenizer),
        native_schemas: std::sync::Arc::new(Default::default()),
        dp_ep_pre_prep_active: false,
        pending_resident_lookup: None,
        pending_local_chain: None,
        vram_busy_gate: None,
        prompt_tokens: crate::rank_group::installed()
            .map(|w| w.prompt_tokens())
            .unwrap_or_else(|| std::sync::Arc::new(std::sync::Mutex::new(Default::default()))),
        raw_body_cache: crate::rank_group::installed()
            .map(|w| w.raw_body_cache())
            .unwrap_or_else(|| std::sync::Arc::new(raw_body_cache::RawChatPrefixCache::new())),
        lane_witness: LaneWitnessTable::default(),
        model_defaults: ModelDefaults::default(),
        world_pages: None,
        built: std::collections::BTreeMap::new(),
        names: vec!["prefill64".to_string(), "decode1".to_string()],
        request_ready: false,
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::default()),
        template: ember_core::Frame::default(),
        stream: 0,
        readback_stream: 0,
        hash_va: None,
        table: None,
        cache: None,
        prefix: Vec::new(),
        prefix_tokens: None,
        render,
        chat,
        profile_seq: 0,
        pending_snapshot_probe: None,
        scripted: Some(ScriptedRun {
            tokens: tokens.to_vec(),
            stopped,
            seen_images: 0,
            seen_audio_tokens: 0,
            prefill_graphs: Vec::new(),
            stage_prefill: false,
            cache_boundary: 0,
            prefill_rows: Vec::new(),
            prefill_publications: Vec::new(),
            prefill_errors: Vec::new(),
            prefill_row_reads: Default::default(),
        }),
        plan_override: Some(replay_plan()),
        clear_probe: None,
        row_copy_probe: None,
    }
}

pub(crate) fn run_handle_request(
    serving: &mut Serving,
    path: &str,
    body: serde_json::Value,
) -> String {
    run_handle_request_with_headers(serving, path, body, "")
}

/// The production handler with a caller-chosen header block, used to drive
/// the world front's `X-Ember-Request-Stamp` without a world.
pub(crate) fn run_handle_request_with_headers(
    serving: &mut Serving,
    path: &str,
    body: serde_json::Value,
    headers: &str,
) -> String {
    let body = serde_json::to_vec(&body).expect("request json");
    run_handle_request_raw(serving, "POST", path, body, headers)
}

/// Drive the production handler with exact body bytes, method and header
/// block. `RequestReader` chunk framing is tested in `serve::front`; this
/// seam exercises content decoding and route/method decisions.
pub(crate) fn run_handle_request_raw(
    serving: &mut Serving,
    method: &str,
    path: &str,
    body: Vec<u8>,
    headers: &str,
) -> String {
    let (mut conn, client) = pair();
    serving
        .handle_request(
            &mut conn,
            method.to_string(),
            path.to_string(),
            body,
            headers.to_string(),
            None,
        )
        .expect("handle_request");
    drop(conn);
    read_reply(client)
}

pub(crate) fn response_body(reply: &str) -> serde_json::Value {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    serde_json::from_str(body).expect("a JSON body")
}

pub(crate) fn sse_frames(reply: &str) -> Vec<serde_json::Value> {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    body.split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("an SSE JSON frame"))
        .collect()
}

/// Parse a protocol stream's named SSE events, in publication order.
///
/// Anthropic and Responses frames carry both an `event:` name and a JSON
/// `data:` payload; unlike `sse_frames` the name is part of the shape a
/// client reads, so a test that orders two events needs it.
pub(crate) fn named_sse_events(reply: &str) -> Vec<(String, serde_json::Value)> {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    body.split("\n\n")
        .filter(|block| !block.trim().is_empty())
        .map(|block| {
            let mut event = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(name) = line.strip_prefix("event: ") {
                    event = Some(name.to_string());
                } else if let Some(payload) = line.strip_prefix("data: ") {
                    data = Some(payload.to_string());
                }
            }
            (
                event.expect("a named event"),
                serde_json::from_str(&data.expect("an event payload")).expect("event JSON"),
            )
        })
        .collect()
}

pub(crate) fn sse_content(frames: &[serde_json::Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// The legacy completions stream carries `choices[].text`, not chat's
/// `delta.content`; concatenate the per-choice delta text.
pub(crate) fn sse_completion_text(frames: &[serde_json::Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect()
}

pub(crate) fn sse_finish(frames: &[serde_json::Value]) -> Option<&str> {
    frames.iter().rev().find_map(|frame| {
        frame["choices"][0]["finish_reason"]
            .as_str()
            .filter(|reason| !reason.is_empty())
    })
}

/// Buffered and streamed bodies for one scripted production request. Both
/// runs use the same `Serving` and the same production `handle_request`.
pub(crate) fn handle_buffered_and_stream(
    serving: &mut Serving,
    path: &str,
    mut body: serde_json::Value,
) -> (
    serde_json::Value,
    String,
    Option<String>,
    Vec<serde_json::Value>,
) {
    let buffered = response_body(&run_handle_request(serving, path, body.clone()));
    body["stream"] = serde_json::json!(true);
    let streamed = run_handle_request(serving, path, body);
    let frames = sse_frames(&streamed);
    let content = sse_content(&frames);
    let finish = sse_finish(&frames).map(str::to_string);
    (buffered, content, finish, frames)
}
