//! Off-card serialized-boundary round-trip tests for unified dual-mode
//! DP4-EP4 + TP4-Attention (`narrow-*`) Payload-2 packages (`david/ember#998`
//! c101547 / c101552).
//!
//! Proves the exact consumer contract at the real signed Payload-2 wire
//! boundary:
//! 1. Signed `PreparationManifest.parameters` (`DeploymentBody` field 10 ->
//!    `PreparationManifest.parameters` field 8) carries the entire dual-mode
//!    `ParallelismContract` (`dp_ep`, `dp_ep_narrow_lanes`, codecs, layout,
//!    `ep_ping_pong`, `ep_hetero_recv_tokens`) with NO `parallelism` field on
//!    `ServingContract` protobuf (matching `heliopause`'s strict protobuf
//!    serializer).
//! 2. PR #25's exact 15-graph split + packed-grammar dual-mode subset
//!    (9 wide + 6 `narrow-*` graphs across 4 signed ranks) authenticates,
//!    passes `Payload2::preflight` / `preflight_for_rank`, and passes
//!    `crate::rank::graph::validate_graph_set` on every rank without
//!    `RankGraphError::SpeculativeName`.
//! 3. `S_SERVING_CONTRACT` defines no `parallelism` field and `Payload2::open`
//!    resolves `ParallelismContract` strictly from signed
//!    `DeploymentBody.preparation` (field 10), ignoring any unrecognized field
//!    on `ServingContract` — proving PR #25 can omit `server_config.parallelism`
//!    during native export while preserving full round-trip fidelity in Ember.
use super::*;

struct GraphSpec {
    name: &'static str,
    kind: &'static str,
    op: u64,
    batch: u64,
    tokens: u64,
    packed: u64,
    drafts: Option<u64>,
    confidence: u64,
    device_prefix: bool,
}

const PR25_SUBSET_GRAPHS: &[GraphSpec] = &[
    GraphSpec {
        name: "init1",
        kind: "init",
        op: 1,
        batch: 1,
        tokens: 1,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "restore1",
        kind: "restore",
        op: 2,
        batch: 1,
        tokens: 1,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "snapshot1",
        kind: "snapshot",
        op: 3,
        batch: 1,
        tokens: 1,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "prefill128",
        kind: "prefill",
        op: 4,
        batch: 1,
        tokens: 128,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "prefill2048",
        kind: "prefill",
        op: 4,
        batch: 1,
        tokens: 2048,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "terminal_prefill2048",
        kind: "terminal_prefill",
        op: crate::contract::TERMINAL_PREFILL,
        batch: 1,
        tokens: 2048,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "speculative1x1",
        kind: "speculative",
        op: 8,
        batch: 1,
        tokens: 1,
        packed: 1,
        drafts: Some(0),
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "packed-proposal1x8-drafts7",
        kind: "speculative",
        op: 8,
        batch: 1,
        tokens: 8,
        packed: 1,
        drafts: Some(7),
        confidence: 7,
        device_prefix: true,
    },
    GraphSpec {
        name: "packed-verify1x8-drafts7-tokens8",
        kind: "speculative",
        op: 8,
        batch: 1,
        tokens: 8,
        packed: 8,
        drafts: Some(7),
        confidence: 0,
        device_prefix: true,
    },
    GraphSpec {
        name: "narrow-prefill128",
        kind: "prefill",
        op: 4,
        batch: 1,
        tokens: 128,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "narrow-prefill2048",
        kind: "prefill",
        op: 4,
        batch: 1,
        tokens: 2048,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "narrow-terminal_prefill2048",
        kind: "terminal_prefill",
        op: crate::contract::TERMINAL_PREFILL,
        batch: 1,
        tokens: 2048,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "narrow-speculative1x1",
        kind: "speculative",
        op: 8,
        batch: 1,
        tokens: 1,
        packed: 1,
        drafts: Some(0),
        confidence: 0,
        device_prefix: false,
    },
    GraphSpec {
        name: "narrow-packed-proposal1x8-drafts7",
        kind: "speculative",
        op: 8,
        batch: 1,
        tokens: 8,
        packed: 1,
        drafts: Some(7),
        confidence: 7,
        device_prefix: true,
    },
    GraphSpec {
        name: "narrow-packed-verify1x8-drafts7-tokens8",
        kind: "speculative",
        op: 8,
        batch: 1,
        tokens: 8,
        packed: 8,
        drafts: Some(7),
        confidence: 0,
        device_prefix: true,
    },
];

fn prep_param_u64(key: &str, field: u32, val: u64) -> Vec<u8> {
    let mut oneof = Vec::new();
    put_u64(&mut oneof, field, val);
    let mut param = Vec::new();
    put_str(&mut param, 1, key);
    put_u64(&mut param, 2, 1);
    put_msg(&mut param, 3, &oneof);
    param
}

fn prep_param_str(key: &str, val: &str) -> Vec<u8> {
    let mut oneof = Vec::new();
    put_str(&mut oneof, 5, val);
    let mut param = Vec::new();
    put_str(&mut param, 1, key);
    put_u64(&mut param, 2, 1);
    put_msg(&mut param, 3, &oneof);
    param
}

fn buffer_msg(
    name: &str,
    nbytes: u64,
    dtype: &str,
    shape: &[u64],
    strides: &[u64],
    alloc: Option<(&str, Option<u64>)>,
) -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, 1, name);
    put_u64(&mut out, 2, nbytes);
    put_str(&mut out, 3, dtype);
    let mut packed_shape = Vec::new();
    for v in shape {
        crate::pb::put_varint(&mut packed_shape, *v);
    }
    put_bytes(&mut out, 4, &packed_shape);
    let mut packed_strides = Vec::new();
    for v in strides {
        crate::pb::put_varint(&mut packed_strides, *v);
    }
    put_bytes(&mut out, 5, &packed_strides);
    if let Some((a, off)) = alloc {
        let mut r = Vec::new();
        put_str(&mut r, 1, a);
        if let Some(o) = off {
            put_u64(&mut r, 2, o);
        }
        put_msg(&mut out, 6, &r);
    }
    out
}

fn build_dual_mode_signed_payload2(
    narrow_lanes: Option<u64>,
    inject_unknown_serving_contract_field: Option<(u32, &[u8])>,
    extra_graphs: &[GraphSpec],
    cp_group_and_max_tokens: Option<(u64, u64)>,
) -> Vec<u8> {
    let graphs = || PR25_SUBSET_GRAPHS.iter().chain(extra_graphs);
    const WORLD: usize = 4;
    let weights = vec![0xAAu8; 64];
    let weights_id = sha256(&weights);
    let asset = br#"{"model":"deepseek41"}"#.to_vec();
    let asset_id = sha256(&asset);

    let mut payload_tensors: Vec<(String, Vec<u8>)> = vec![
        ("weights.0".into(), weights.clone()),
        ("frontend.0".into(), asset.clone()),
    ];
    let mut location_rows: Vec<(Vec<u8>, String)> = vec![
        (weights_id.to_vec(), "weights.0".into()),
        (asset_id.to_vec(), "frontend.0".into()),
    ];
    let mut package_descriptors: Vec<Vec<u8>> = vec![
        descriptor(&weights_id, weights.len() as u64),
        descriptor(&asset_id, asset.len() as u64),
    ];

    let mut rank_bodies: Vec<Vec<u8>> = Vec::with_capacity(WORLD);
    for rank_idx in 0..WORLD {
        let plaintext = format!("dual-mode-rank-{rank_idx}-graph-payload").into_bytes();
        let compressed = zstd::encode_all(&plaintext[..], 1).unwrap();
        let chunk_hash = sha256(&compressed);
        let res_blob_id = sha256(&compressed);
        let tensor_name = format!("payloads.{rank_idx}");
        payload_tensors.push((tensor_name.clone(), compressed.clone()));
        location_rows.push((res_blob_id.to_vec(), tensor_name));
        package_descriptors.push(descriptor(&res_blob_id, compressed.len() as u64));

        // Resource 0: cubin, Resource 1: graph (globally unique resource_ids per rank).
        let mut cubin_res = Vec::new();
        put_u64(&mut cubin_res, 1, (rank_idx as u64) * 100 + 1);
        put_u64(&mut cubin_res, 2, 1);
        put_msg(
            &mut cubin_res,
            3,
            &slice(&res_blob_id, 0, compressed.len() as u64),
        );
        put_u64(&mut cubin_res, 4, plaintext.len() as u64);
        put_u64(&mut cubin_res, 5, MAX_CHUNK as u64);
        put_bytes(&mut cubin_res, 6, &chunk_hash);

        let mut graph_res = Vec::new();
        put_u64(&mut graph_res, 1, (rank_idx as u64) * 100 + 2);
        put_u64(&mut graph_res, 2, 2);
        put_msg(
            &mut graph_res,
            3,
            &slice(&res_blob_id, 0, compressed.len() as u64),
        );
        put_u64(&mut graph_res, 4, plaintext.len() as u64);
        put_u64(&mut graph_res, 5, MAX_CHUNK as u64);
        put_bytes(&mut graph_res, 6, &chunk_hash);

        let mut device_alloc = Vec::new();
        put_str(&mut device_alloc, 1, "device-0");
        put_u64(&mut device_alloc, 2, 64);
        put_u64(&mut device_alloc, 3, 256);
        put_u64(&mut device_alloc, 4, 0x1000);

        let mut cont_alloc = Vec::new();
        put_str(&mut cont_alloc, 1, "continuations");
        put_u64(&mut cont_alloc, 2, 0);
        put_u64(&mut cont_alloc, 3, 4096);
        put_u64(&mut cont_alloc, 4, 0x2000);
        let mut cont_sizing = Vec::new();
        put_u64(&mut cont_sizing, 1, 0);
        put_u64(&mut cont_sizing, 2, 64);
        put_u64(&mut cont_sizing, 3, 40);
        put_msg(&mut cont_alloc, 6, &cont_sizing);

        let mut kv_alloc = Vec::new();
        put_str(&mut kv_alloc, 1, "kv-0");
        put_u64(&mut kv_alloc, 2, 0);
        put_u64(&mut kv_alloc, 3, 4096);
        put_u64(&mut kv_alloc, 4, 0x3000);
        let mut kv_sizing = Vec::new();
        put_u64(&mut kv_sizing, 1, 1);
        put_u64(&mut kv_sizing, 2, 32);
        put_u64(&mut kv_sizing, 3, 100);
        put_msg(&mut kv_alloc, 6, &kv_sizing);

        let mut init = Vec::new();
        put_str(&mut init, 1, "device-0");
        put_u64(&mut init, 2, 0);
        put_msg(&mut init, 3, &payload_use_role(&weights_id, 0, 16, 1));

        let mut module = Vec::new();
        put_str(&mut module, 1, "ember");
        put_u64(&mut module, 2, 0);

        let mut function = Vec::new();
        put_str(&mut function, 1, "ember");
        put_str(&mut function, 2, "main_kernel");
        let mut params = Vec::new();
        crate::pb::put_varint(&mut params, 8);
        put_bytes(&mut function, 3, &params);

        let mut execution = Vec::new();
        put_u64(&mut execution, 1, 6); // ABI 6
        put_u64(&mut execution, 2, 64); // concurrency
        put_u64(&mut execution, 3, 4096); // input_frame_bytes
        put_msg(
            &mut execution,
            4,
            &buffer_msg(
                "frame_index",
                4,
                "int32",
                &[1],
                &[1],
                Some(("device-0", None)),
            ),
        );
        put_msg(
            &mut execution,
            4,
            &buffer_msg(
                "state_pool",
                64 * 5,
                "int8",
                &[64 * 5],
                &[1],
                Some(("continuations", Some(0))),
            ),
        );
        put_msg(
            &mut execution,
            4,
            &buffer_msg(
                "completion_records",
                2 * 64 * (16 + 8) * 8,
                "int64",
                &[2, 64, 24],
                &[64 * 24, 24, 1],
                None,
            ),
        );
        for spec in graphs() {
            let mut row = Vec::new();
            put_str(&mut row, 1, spec.name);
            put_str(&mut row, 2, spec.kind);
            put_str(&mut row, 3, "general");
            put_u64(&mut row, 4, spec.batch);
            put_u64(&mut row, 5, spec.tokens);
            let mut binding = Vec::new();
            put_str(&mut binding, 1, "frame_index");
            put_u64(&mut binding, 2, 0);
            put_u64(&mut binding, 3, 4);
            put_msg(&mut row, 6, &binding);
            if let Some(d) = spec.drafts {
                put_u64(&mut row, 7, d);
                put_u64(&mut row, 8, spec.tokens);
                put_u64(&mut row, 9, 1); // MTP
                put_u64(&mut row, 10, 1); // speculation_enabled = true
                put_u64(&mut row, 13, spec.packed);
                put_u64(&mut row, 14, spec.confidence);
            }
            put_msg(&mut execution, 5, &row);
        }
        put_u64(&mut execution, 7, 8); // completion_token_capacity = 8

        let mut rank = Vec::new();
        put_u64(&mut rank, 1, rank_idx as u64);
        put_str(&mut rank, 2, "dep-0");
        let mut reservation = Vec::new();
        put_u64(&mut reservation, 1, 0x1000);
        put_u64(&mut reservation, 2, 0x10000);
        put_msg(&mut rank, 4, &reservation);
        put_msg(&mut rank, 5, &device_alloc);
        put_msg(&mut rank, 5, &cont_alloc);
        put_msg(&mut rank, 5, &kv_alloc);
        put_msg(&mut rank, 6, &init);
        put_msg(&mut rank, 7, &descriptor(&weights_id, weights.len() as u64));
        put_msg(
            &mut rank,
            7,
            &descriptor(&res_blob_id, compressed.len() as u64),
        );
        put_msg(&mut rank, 8, &cubin_res);
        put_msg(&mut rank, 8, &graph_res);
        put_msg(&mut rank, 9, &module);
        put_msg(&mut rank, 10, &function);
        for spec in graphs() {
            let mut g = Vec::new();
            put_str(&mut g, 1, spec.name);
            put_u64(&mut g, 2, 1);
            put_u64(&mut g, 3, 1); // graph_res
            put_u64(&mut g, 4, 3);
            put_u64(&mut g, 5, 2);
            put_msg(&mut rank, 11, &g);
        }
        put_msg(&mut rank, 14, &execution);
        rank_bodies.push(rank);
    }

    // ---- ModelContract (contract 3) ---------------------------------
    let mut model_contract = Vec::new();
    put_u64(&mut model_contract, 1, 3);
    put_u64(&mut model_contract, 2, 129_280);
    let mut cache = Vec::new();
    put_u64(&mut cache, 1, 128);
    put_msg(&mut model_contract, 5, &cache);
    for spec in graphs() {
        let mut cg = Vec::new();
        put_str(&mut cg, 1, spec.name);
        let mut inp = Vec::new();
        put_str(&mut inp, 1, "frame_index");
        put_u64(&mut inp, 2, 2);
        put_msg(&mut cg, 2, &inp);
        if spec.device_prefix {
            let mut pl = Vec::new();
            put_str(&mut pl, 1, crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER);
            put_u64(&mut pl, 2, crate::contract::SPECULATIVE_PREFIX_LIMIT);
            put_msg(&mut cg, 2, &pl);
        }
        if spec.op == 8 {
            let mut view = Vec::new();
            put_str(&mut view, 1, "draft_cursor");
            let mut cursor = Vec::new();
            put_msg(&mut cursor, 1, &view);
            put_msg(&mut cg, 5, &cursor);
        }
        put_u64(&mut cg, 8, spec.op);
        put_msg(&mut model_contract, 6, &cg);
    }

    // ---- ServingContract (strict protobuf, NO parallelism field) ----
    let mut serving_contract = Vec::new();
    put_str(
        &mut serving_contract,
        1,
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    );
    put_str(&mut serving_contract, 2, "dual-mode-pr25-boundary");
    put_msg(&mut serving_contract, 3, &model_contract);
    put_u64(&mut serving_contract, 5, 2048);
    put_u64(&mut serving_contract, 6, 64);
    put_u64(&mut serving_contract, 7, 16);
    put_u64(&mut serving_contract, 8, 4);
    put_u64(&mut serving_contract, 9, 128);
    let mut spec_widths = Vec::new();
    crate::pb::put_varint(&mut spec_widths, 1);
    crate::pb::put_varint(&mut spec_widths, 8);
    put_bytes(&mut serving_contract, 11, &spec_widths);
    put_str(&mut serving_contract, 14, "mtp");
    put_u64(&mut serving_contract, 24, 8);
    if let Some((field_no, payload)) = inject_unknown_serving_contract_field {
        put_bytes(&mut serving_contract, field_no, payload);
    }

    // ---- Signed PreparationManifest (DeploymentBody field 10) -------
    let mut preparation = Vec::new();
    put_u64(&mut preparation, 1, 1);
    put_msg(
        &mut preparation,
        8,
        &prep_param_u64("tensor_parallel", 3, WORLD as u64),
    );
    if let Some(lanes) = narrow_lanes {
        for param in [
            prep_param_u64("dp_ep", 1, 1),
            prep_param_str("ep_dispatch_codec", "mxfp8"),
            prep_param_str("ep_combine_codec", "mxfp8"),
            prep_param_str("ep_expert_layout", "interleaved"),
            prep_param_u64("ep_ping_pong", 1, 1),
            prep_param_u64("ep_hetero_recv_tokens", 3, 128),
            prep_param_u64("dp_ep_narrow_lanes", 3, lanes),
        ] {
            put_msg(&mut preparation, 8, &param);
        }
    }

    if let Some((group, max_tokens)) = cp_group_and_max_tokens {
        let mut elem = Vec::new();
        put_u64(&mut elem, 3, group);
        let mut list = Vec::new();
        put_msg(&mut list, 1, &elem);
        let mut value = Vec::new();
        put_msg(&mut value, 6, &list);
        let mut groups = Vec::new();
        put_str(&mut groups, 1, "dp_ep_cp_group_sizes");
        put_u64(&mut groups, 2, 1);
        put_msg(&mut groups, 3, &value);
        for param in [
            prep_param_u64("dp_ep_cp_prefill", 1, 1),
            prep_param_u64("ep_cp_prefill_max_tokens", 3, max_tokens),
            groups,
        ] {
            put_msg(&mut preparation, 8, &param);
        }
    }

    // ---- DeploymentBody ---------------------------------------------
    let mut deployment = Vec::new();
    put_str(&mut deployment, 1, "dep-0");
    put_bytes(&mut deployment, 2, &[12, 0]);
    put_u64(&mut deployment, 3, WORLD as u64);
    put_msg(&mut deployment, 4, &serving_contract);
    put_msg(
        &mut deployment,
        8,
        &descriptor(&weights_id, weights.len() as u64),
    );
    for (rank_idx, body) in rank_bodies.iter().enumerate() {
        let mut rc = Vec::new();
        put_u64(&mut rc, 1, rank_idx as u64);
        put_bytes(&mut rc, 2, &sha256(body));
        put_msg(&mut deployment, 9, &rc);
    }
    put_msg(&mut deployment, 10, &preparation);

    // ---- PackageBody & Envelope -------------------------------------
    let mut package = Vec::new();
    put_u64(&mut package, 1, 2);
    put_bytes(&mut package, 2, &digest(9));
    put_str(&mut package, 3, "deepseek-ai/DeepSeek-V4.1-Flash-1017");
    put_str(&mut package, 4, "sm_120a");
    let mut publisher = Vec::new();
    put_str(&mut publisher, 1, "tester");
    put_str(&mut publisher, 2, "https://huggingface.co/tester/model");
    put_msg(&mut package, 5, &publisher);
    let mut frontend = Vec::new();
    let mut tokenizer = Vec::new();
    put_str(&mut tokenizer, 2, "</s>");
    put_msg(&mut frontend, 1, &tokenizer);
    let mut eos = Vec::new();
    crate::pb::put_varint(&mut eos, 1);
    put_bytes(&mut frontend, 3, &eos);
    put_msg(&mut package, 6, &frontend);
    put_msg(&mut package, 7, &Vec::new());
    for desc in &package_descriptors {
        put_msg(&mut package, 8, desc);
    }
    let mut asset_msg = Vec::new();
    put_str(&mut asset_msg, 1, "tokenizer");
    put_msg(
        &mut asset_msg,
        2,
        &payload_use_role(&asset_id, 0, asset.len() as u64, 6),
    );
    put_bytes(&mut asset_msg, 3, &sha256(&asset));
    put_msg(&mut package, 9, &asset_msg);
    let mut dep_commit = Vec::new();
    put_str(&mut dep_commit, 1, "dep-0");
    put_bytes(&mut dep_commit, 2, &sha256(&deployment));
    put_msg(&mut package, 10, &dep_commit);

    let package_id = digest(9);
    let signer = signer_fingerprint();
    let mut envelope = Vec::new();
    put_u64(&mut envelope, 1, 2);
    put_bytes(&mut envelope, 2, &package_id);
    put_bytes(&mut envelope, 3, &signer);
    put_msg(&mut envelope, 4, &package);
    put_bytes(
        &mut envelope,
        5,
        &sign_body(&package_id, &signer, 1, 0, 0, &package),
    );
    let mut signed_dep = Vec::new();
    put_u64(&mut signed_dep, 1, 0);
    put_msg(&mut signed_dep, 2, &deployment);
    put_bytes(
        &mut signed_dep,
        3,
        &sign_body(&package_id, &signer, 2, 0, 0, &deployment),
    );
    put_msg(&mut envelope, 6, &signed_dep);
    for (rank_idx, body) in rank_bodies.iter().enumerate() {
        let mut sr = Vec::new();
        put_u64(&mut sr, 1, 0);
        put_u64(&mut sr, 2, rank_idx as u64);
        put_msg(&mut sr, 3, body);
        put_bytes(
            &mut sr,
            4,
            &sign_body(&package_id, &signer, 3, 0, rank_idx as u32, body),
        );
        put_msg(&mut envelope, 7, &sr);
    }

    let mut locations = Vec::new();
    put_u64(&mut locations, 1, 2);
    for (id, tensor) in &location_rows {
        let mut loc = Vec::new();
        put_bytes(&mut loc, 1, id);
        put_str(&mut loc, 3, tensor);
        put_msg(&mut locations, 2, &loc);
    }
    build_container(&envelope, &locations, None, &payload_tensors)
}

#[test]
fn dual_mode_signed_payload2_round_trips_preparation_manifest_without_server_config_parallelism() {
    let bytes = build_dual_mode_signed_payload2(Some(24), None, &[], None);
    let (dir, path) = write(&bytes);
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let p2 = Payload2::open(&path, &layout, &mut file)
        .expect("signed dual-mode package with PreparationManifest-only metadata must open");

    assert_eq!(p2.authenticate(&builder_publisher_key()).unwrap(), 6);
    assert_eq!(p2.world(), 4);
    assert!(p2.parallelism.is_dp_ep());
    assert!(p2.parallelism.supports_narrow_mode());
    assert_eq!(p2.parallelism.narrow_max_lanes(), 24);
    assert_eq!(p2.parallelism.ep_dispatch_codec, crate::EpCodec::Mxfp8);
    assert_eq!(p2.parallelism.ep_combine_codec, crate::EpCodec::Mxfp8);
    assert_eq!(
        p2.parallelism.ep_expert_layout,
        crate::EpExpertLayout::Interleaved
    );
    assert!(p2.parallelism.ep_ping_pong);
    assert_eq!(p2.parallelism.ep_hetero_recv_tokens, 128);

    p2.preflight().expect("rank-0 preflight must pass");
    let names: Vec<&str> = PR25_SUBSET_GRAPHS.iter().map(|g| g.name).collect();
    for rank in 0..4u32 {
        p2.preflight_for_rank(rank)
            .unwrap_or_else(|e| panic!("rank {rank} preflight failed: {e}"));
        let view = p2.rank_view(rank).unwrap();
        assert_eq!(view.directory.graphs.len(), PR25_SUBSET_GRAPHS.len());
        let unserved = unserved_graphs(&view.directory, &p2.contract);
        assert!(
            unserved.is_empty(),
            "all narrow-* graphs follow the served logical-family path on rank {rank}: {unserved:?}"
        );

        let rank_graphs: Vec<crate::rank::RankGraph> = p2
            .read_rank_graphs_direct(rank, &names, 1)
            .unwrap()
            .into_iter()
            .map(|item| item.unwrap().unwrap())
            .collect();
        crate::rank::graph::validate_graph_set(
            rank as usize,
            &rank_graphs,
            Some(&view.graphs),
            view.speculation.as_ref(),
        )
        .unwrap_or_else(|e| panic!("rank {rank} validate_graph_set failed: {e}"));
    }

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn signed_cp4_terminal_prefill_requires_four_ranks_and_global_capacity() {
    let terminal = [GraphSpec {
        name: "cp4_terminal_prefill4096",
        kind: "terminal_prefill",
        op: crate::contract::TERMINAL_PREFILL,
        batch: 1,
        tokens: 4096,
        packed: 0,
        drafts: None,
        confidence: 0,
        device_prefix: false,
    }];
    for cp in [None, Some((2, 4096)), Some((4, 2048)), Some((4, 4096))] {
        let bytes = build_dual_mode_signed_payload2(Some(24), None, &terminal, cp);
        let (dir, path) = write(&bytes);
        let mut file = File::open(&path).unwrap();
        let layout = container::read_header(&mut file).unwrap();
        let p2 = Payload2::open(&path, &layout, &mut file).unwrap();
        let result = p2.authenticate(&builder_publisher_key());
        if cp == Some((4, 4096)) {
            result.unwrap();
            for rank in 0..4 {
                p2.preflight_for_rank(rank).unwrap();
            }
            let model = p2.model_contract().unwrap();
            let graph = model
                .graphs
                .iter()
                .find(|g| g.name == terminal[0].name)
                .unwrap();
            assert_eq!(graph.kind, crate::contract::TERMINAL_PREFILL);
        } else {
            let err = result.unwrap_err();
            assert!(
                err.to_string().contains("requires signed CP4"),
                "{cp:?}: {err}"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn serving_contract_has_no_parallelism_field_and_preparation_manifest_is_sole_wire_authority() {
    assert!(
        !schema::S_SERVING_CONTRACT
            .fields
            .iter()
            .any(|field| field.name == "parallelism"),
        "ServingContract protobuf defines no parallelism field; signed PreparationManifest.parameters is the sole wire carrier"
    );

    // A package whose ServingContract carries an unknown field (simulating an
    // out-of-schema parallelism blob) while omitting PreparationManifest dp_ep
    // parameters is NOT promoted to DP-EP or dual-mode: Payload2 ignores
    // unknown ServingContract fields and resolves parallelism strictly from
    // signed DeploymentBody.preparation (field 10).
    let bytes = build_dual_mode_signed_payload2(
        None,
        Some((99, br#"{"dp_ep":true,"dp_ep_narrow_lanes":24}"#)),
        &[],
        None,
    );
    let (dir, path) = write(&bytes);
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let p2 = Payload2::open(&path, &layout, &mut file).unwrap();
    assert_eq!(p2.authenticate(&builder_publisher_key()).unwrap(), 6);
    assert!(!p2.parallelism.is_dp_ep());
    assert!(!p2.parallelism.supports_narrow_mode());
    assert_eq!(p2.parallelism, crate::ParallelismContract::tp_default(4));
    std::fs::remove_dir_all(dir).unwrap();
}
