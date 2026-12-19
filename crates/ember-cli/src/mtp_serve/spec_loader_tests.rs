//! Real Format-6 / Payload-2 Ed25519-signed loader round-trip tests for
//! [`super::SpeculativeCatalog`] (loaded from `spec.rs` via `#[path]`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ed25519_dalek::{Signer as _, SigningKey};
use ember_core::contract::ContractInput;
use ember_core::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};
use sha2::Digest as _;

use super::validate_load_plan_index_tests::make_abi6_split_inputs;
use super::{
    LoadPlan, PackageEligibility, SpecPackageFacts, SpecRefusal, SpeculativeCatalog,
    SPECULATIVE_KIND,
};
use crate::mtp_serve::VerificationPolicy;

/// Removes its backing directory on drop so failing assertions never leave
/// stale `.safetensors` test artifacts behind in `std::env::temp_dir()`.
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let base = std::env::temp_dir();
        for _ in 0..1024 {
            let seq = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("{prefix}-{pid}-{nanos}-{seq}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create temp test dir {}: {err}", dir.display()),
            }
        }
        panic!("failed to allocate unique temp test dir for prefix {prefix}");
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Build a genuine signed Format-6 / Payload-2 `.safetensors` container carrying
/// Export 2+ `D=5 / W=6` wide + narrow split speculative graphs so tests exercise
/// the real `Package::open` -> `verify_serving` -> `metadata_of` -> `model_contract`
/// -> `LoadPlan::build` -> `SpecPackageFacts::from_metadata` -> `SpeculativeCatalog`
/// boot loader pipeline end to end.
fn build_signed_export2_d5_w6_payload2(
    completion_capacity: u64,
    speculative_token_capacity: u64,
    declared_widths: &[u64],
) -> (Vec<u8>, [u8; 32]) {
    let sha256 = |data: &[u8]| -> [u8; 32] { sha2::Sha256::digest(data).into() };
    let zigzag = |v: i64| -> u64 { ((v << 1) ^ (v >> 63)) as u64 };
    let signing_key = SigningKey::from_bytes(&[0x5Au8; 32]);
    let pub_key = signing_key.verifying_key().to_bytes();
    let signer = sha256(&pub_key);
    let package_id = [0x6Bu8; 32];
    let sign_body = |kind: u32, first: u32, second: u32, body: &[u8]| -> Vec<u8> {
        signing_key
            .sign(&ember_core::crypto::signature_message_v5(
                &package_id,
                &signer,
                kind,
                first,
                second,
                body,
            ))
            .to_bytes()
            .to_vec()
    };
    let slice_msg = |id: &[u8], offset: u64, nbytes: u64| -> Vec<u8> {
        let mut out = Vec::new();
        put_bytes(&mut out, 1, id);
        put_u64(&mut out, 2, offset);
        put_u64(&mut out, 3, nbytes);
        out
    };
    let payload_use_role = |id: &[u8], offset: u64, nbytes: u64, role: u64| -> Vec<u8> {
        let mut out = Vec::new();
        put_msg(&mut out, 1, &slice_msg(id, offset, nbytes));
        put_u64(&mut out, 2, role);
        out
    };
    let descriptor = |id: &[u8], nbytes: u64| -> Vec<u8> {
        let mut out = Vec::new();
        put_bytes(&mut out, 1, id);
        put_u64(&mut out, 2, nbytes);
        out
    };
    let buffer_msg = |name: &str,
                      nbytes: u64,
                      dtype: &str,
                      shape: &[u64],
                      strides: &[u64],
                      alloc: Option<(&str, Option<u64>)>|
     -> Vec<u8> {
        let mut out = Vec::new();
        put_str(&mut out, 1, name);
        put_u64(&mut out, 2, nbytes);
        put_str(&mut out, 3, dtype);
        let mut packed_shape = Vec::new();
        for &v in shape {
            put_varint(&mut packed_shape, v);
        }
        put_bytes(&mut out, 4, &packed_shape);
        let mut packed_strides = Vec::new();
        for &v in strides {
            put_varint(&mut packed_strides, v);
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
    };

    struct SpecRow {
        name: &'static str,
        batch: u64,
        width: u64,
        drafts: u64,
        packed: u64,
        confidence: u64,
        state_rows: u64,
        device_prefix: bool,
    }
    let rows = [
        SpecRow {
            name: "speculative1x1",
            batch: 1,
            width: 1,
            drafts: 0,
            packed: 1,
            confidence: 0,
            state_rows: 1,
            device_prefix: true,
        },
        SpecRow {
            name: "packed-proposal64x6-drafts5",
            batch: 64,
            width: 6,
            drafts: 5,
            packed: 64,
            confidence: 5,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "packed-verify64x6-drafts5-tokens128",
            batch: 64,
            width: 6,
            drafts: 5,
            packed: 128,
            confidence: 0,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "packed-verify64x6-drafts5-tokens256",
            batch: 64,
            width: 6,
            drafts: 5,
            packed: 256,
            confidence: 0,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "packed-verify64x6-drafts5-tokens384",
            batch: 64,
            width: 6,
            drafts: 5,
            packed: 384,
            confidence: 0,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "narrow-speculative1x1",
            batch: 1,
            width: 1,
            drafts: 0,
            packed: 1,
            confidence: 0,
            state_rows: 1,
            device_prefix: true,
        },
        SpecRow {
            name: "narrow-packed-proposal24x6-drafts5",
            batch: 24,
            width: 6,
            drafts: 5,
            packed: 24,
            confidence: 5,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "narrow-packed-verify24x6-drafts5-tokens48",
            batch: 24,
            width: 6,
            drafts: 5,
            packed: 48,
            confidence: 0,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "narrow-packed-verify24x6-drafts5-tokens96",
            batch: 24,
            width: 6,
            drafts: 5,
            packed: 96,
            confidence: 0,
            state_rows: 6,
            device_prefix: true,
        },
        SpecRow {
            name: "narrow-packed-verify24x6-drafts5-tokens144",
            batch: 24,
            width: 6,
            drafts: 5,
            packed: 144,
            confidence: 0,
            state_rows: 6,
            device_prefix: true,
        },
    ];

    let weights = vec![0xAAu8; 64];
    let weights_id = sha256(&weights);
    let asset = br#"{"model":"deepseek41-export2-d5"}"#.to_vec();
    let asset_id = sha256(&asset);
    let plaintext = b"export2-d5-w6-rank0-graph-payload".to_vec();
    let compressed = zstd::encode_all(&plaintext[..], 1).unwrap();
    let res_blob_id = sha256(&compressed);

    let payload_tensors = vec![
        ("weights.0".to_string(), weights.clone()),
        ("frontend.0".to_string(), asset.clone()),
        ("payloads.0".to_string(), compressed.clone()),
    ];
    let location_rows = vec![
        (weights_id.to_vec(), "weights.0".to_string()),
        (asset_id.to_vec(), "frontend.0".to_string()),
        (res_blob_id.to_vec(), "payloads.0".to_string()),
    ];
    let package_descriptors = vec![
        descriptor(&weights_id, weights.len() as u64),
        descriptor(&asset_id, asset.len() as u64),
        descriptor(&res_blob_id, compressed.len() as u64),
    ];

    let mut cubin_res = Vec::new();
    put_u64(&mut cubin_res, 1, 1);
    put_u64(&mut cubin_res, 2, 1);
    put_msg(
        &mut cubin_res,
        3,
        &slice_msg(&res_blob_id, 0, compressed.len() as u64),
    );
    put_u64(&mut cubin_res, 4, plaintext.len() as u64);
    put_u64(&mut cubin_res, 5, 4 << 20);
    put_bytes(&mut cubin_res, 6, &res_blob_id);

    let mut graph_res = Vec::new();
    put_u64(&mut graph_res, 1, 2);
    put_u64(&mut graph_res, 2, 2);
    put_msg(
        &mut graph_res,
        3,
        &slice_msg(&res_blob_id, 0, compressed.len() as u64),
    );
    put_u64(&mut graph_res, 4, plaintext.len() as u64);
    put_u64(&mut graph_res, 5, 4 << 20);
    put_bytes(&mut graph_res, 6, &res_blob_id);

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
    put_u64(&mut cont_sizing, 3, 512);
    put_msg(&mut cont_alloc, 6, &cont_sizing);

    let mut kv_alloc = Vec::new();
    put_str(&mut kv_alloc, 1, "kv-0");
    put_u64(&mut kv_alloc, 2, 0);
    put_u64(&mut kv_alloc, 3, 4096);
    put_u64(&mut kv_alloc, 4, 0x3000);
    let mut kv_sizing = Vec::new();
    put_u64(&mut kv_sizing, 1, 1);
    put_u64(&mut kv_sizing, 2, 32);
    put_u64(&mut kv_sizing, 3, 256);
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
    put_varint(&mut params, 8);
    put_bytes(&mut function, 3, &params);

    let slots = 64u64;
    let comp_words = 16 + completion_capacity;
    let mut execution = Vec::new();
    put_u64(&mut execution, 1, 6); // ABI 6
    put_u64(&mut execution, 2, slots);
    put_u64(&mut execution, 3, 4096);
    for (name, dtype, shape, strides, alloc) in [
        (
            "request_state_rows",
            "int64",
            &[slots, 6][..],
            &[6, 1][..],
            None,
        ),
        ("row_slot_ids", "int32", &[slots][..], &[1][..], None),
        ("row_generations", "int32", &[slots][..], &[1][..], None),
        ("live_rows", "int32", &[1][..], &[1][..], None),
        ("sample_enabled", "int32", &[slots][..], &[1][..], None),
        (
            "sampling_grammar_mask",
            "int32",
            &[slots, 16][..],
            &[16, 1][..],
            None,
        ),
        ("page_tables", "int32", &[slots, 16][..], &[16, 1][..], None),
        (
            "speculative_prefix_limits",
            "int32",
            &[slots][..],
            &[1][..],
            None,
        ),
        (
            "copy_token_ids",
            "int32",
            &[slots, 8][..],
            &[8, 1][..],
            None,
        ),
        ("copy_token_count", "int32", &[slots][..], &[1][..], None),
        (
            "copy_expected_consumed",
            "int32",
            &[slots][..],
            &[1][..],
            None,
        ),
        ("copy_generation", "int32", &[slots][..], &[1][..], None),
        (
            "completion_records",
            "int64",
            &[2, slots, comp_words][..],
            &[slots * comp_words, comp_words, 1][..],
            None,
        ),
        (
            "proposal_confidence",
            "float32",
            &[2, slots, 5][..],
            &[slots * 5, 5, 1][..],
            None,
        ),
        (
            "state_pool",
            "int8",
            &[slots * 6][..],
            &[1][..],
            Some(("continuations", Some(0))),
        ),
    ] {
        let elem_bytes = if dtype == "int64" {
            8
        } else if dtype == "int8" {
            1
        } else {
            4
        };
        let nbytes = shape.iter().product::<u64>() * elem_bytes;
        put_msg(
            &mut execution,
            4,
            &buffer_msg(name, nbytes, dtype, shape, strides, alloc),
        );
    }
    for spec in &rows {
        let mut row = Vec::new();
        put_str(&mut row, 1, spec.name);
        put_str(&mut row, 2, "speculative");
        put_str(&mut row, 3, "general");
        put_u64(&mut row, 4, spec.batch);
        put_u64(&mut row, 5, spec.width);
        let mut binding = Vec::new();
        put_str(&mut binding, 1, "live_rows");
        put_u64(&mut binding, 2, 0);
        put_u64(&mut binding, 3, 4);
        put_msg(&mut row, 6, &binding);
        put_u64(&mut row, 7, spec.drafts);
        put_u64(&mut row, 8, spec.width);
        put_u64(&mut row, 9, 1);
        put_u64(&mut row, 10, 1);
        put_u64(&mut row, 13, spec.packed);
        put_u64(&mut row, 14, spec.confidence);
        put_msg(&mut execution, 5, &row);
    }
    put_u64(&mut execution, 7, completion_capacity);

    let mut rank = Vec::new();
    put_u64(&mut rank, 1, 0);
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
    for spec in &rows {
        let mut g = Vec::new();
        put_str(&mut g, 1, spec.name);
        put_u64(&mut g, 2, 1);
        put_u64(&mut g, 3, 1);
        put_u64(&mut g, 4, 3);
        put_u64(&mut g, 5, 2);
        put_msg(&mut rank, 11, &g);
    }
    put_msg(&mut rank, 14, &execution);

    let abi6_inputs: Vec<ContractInput> = make_abi6_split_inputs();
    let mut model_contract = Vec::new();
    put_u64(&mut model_contract, 1, 3);
    put_u64(&mut model_contract, 2, 129_280);
    let mut cache = Vec::new();
    put_u64(&mut cache, 1, 128);
    let mut region = Vec::new();
    put_u64(&mut region, 1, 1);
    put_msg(&mut cache, 2, &region);
    let mut pt_view = Vec::new();
    put_str(&mut pt_view, 1, "page_tables");
    put_u64(&mut pt_view, 2, 0);
    put_msg(&mut cache, 3, &pt_view);
    put_msg(&mut model_contract, 5, &cache);
    for spec in &rows {
        let mut cg = Vec::new();
        put_str(&mut cg, 1, spec.name);
        for input in &abi6_inputs {
            if input.name == "speculative_prefix_limits" && !spec.device_prefix {
                continue;
            }
            let mut inp = Vec::new();
            put_str(&mut inp, 1, &input.name);
            put_u64(&mut inp, 2, input.source);
            put_u64(&mut inp, 3, input.indexing);
            if input.value_offset != 0 {
                put_u64(&mut inp, 4, zigzag(input.value_offset));
            }
            if input.padding != 0 {
                put_u64(&mut inp, 5, zigzag(input.padding));
            }
            put_msg(&mut cg, 2, &inp);
        }
        put_u64(&mut cg, 4, spec.state_rows);
        let mut view = Vec::new();
        put_str(&mut view, 1, "draft_cursor");
        let mut cursor = Vec::new();
        put_msg(&mut cursor, 1, &view);
        put_u64(&mut cursor, 2, 0);
        put_msg(&mut cg, 5, &cursor);
        put_u64(&mut cg, 8, SPECULATIVE_KIND);
        put_msg(&mut model_contract, 6, &cg);
    }

    let mut serving_contract = Vec::new();
    put_str(
        &mut serving_contract,
        1,
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    );
    put_str(&mut serving_contract, 2, &"a".repeat(64));
    put_msg(&mut serving_contract, 3, &model_contract);
    put_u64(&mut serving_contract, 5, 2048);
    put_u64(&mut serving_contract, 6, slots);
    put_u64(&mut serving_contract, 7, 512);
    put_u64(&mut serving_contract, 8, 256);
    put_u64(&mut serving_contract, 9, 128);
    let mut spec_widths = Vec::new();
    for &w in declared_widths {
        put_varint(&mut spec_widths, w);
    }
    put_bytes(&mut serving_contract, 11, &spec_widths);
    put_str(&mut serving_contract, 14, "mtp");
    put_u64(&mut serving_contract, 24, speculative_token_capacity);

    let mut deployment = Vec::new();
    put_str(&mut deployment, 1, "dep-0");
    put_bytes(&mut deployment, 2, &[12, 0]);
    put_u64(&mut deployment, 3, 1);
    put_msg(&mut deployment, 4, &serving_contract);
    put_msg(
        &mut deployment,
        8,
        &descriptor(&weights_id, weights.len() as u64),
    );
    let mut rc = Vec::new();
    put_u64(&mut rc, 1, 0);
    put_bytes(&mut rc, 2, &sha256(&rank));
    put_msg(&mut deployment, 9, &rc);

    let mut package = Vec::new();
    put_u64(&mut package, 1, 2);
    put_bytes(&mut package, 2, &package_id);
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
    put_varint(&mut eos, 1);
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

    let mut envelope = Vec::new();
    put_u64(&mut envelope, 1, 2);
    put_bytes(&mut envelope, 2, &package_id);
    put_bytes(&mut envelope, 3, &signer);
    put_msg(&mut envelope, 4, &package);
    put_bytes(&mut envelope, 5, &sign_body(1, 0, 0, &package));
    let mut signed_dep = Vec::new();
    put_u64(&mut signed_dep, 1, 0);
    put_msg(&mut signed_dep, 2, &deployment);
    put_bytes(&mut signed_dep, 3, &sign_body(2, 0, 0, &deployment));
    put_msg(&mut envelope, 6, &signed_dep);
    let mut signed_rank = Vec::new();
    put_u64(&mut signed_rank, 1, 0);
    put_u64(&mut signed_rank, 2, 0);
    put_msg(&mut signed_rank, 3, &rank);
    put_bytes(&mut signed_rank, 4, &sign_body(3, 0, 0, &rank));
    put_msg(&mut envelope, 7, &signed_rank);

    let mut locations = Vec::new();
    put_u64(&mut locations, 1, 2);
    for (id, tensor) in &location_rows {
        let mut loc = Vec::new();
        put_bytes(&mut loc, 1, id);
        put_str(&mut loc, 3, tensor);
        put_msg(&mut locations, 2, &loc);
    }
    let mut header = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "format".into(),
        serde_json::Value::String("flare-payload".into()),
    );
    header.insert("__metadata__".into(), serde_json::Value::Object(metadata));
    let mut data = Vec::new();
    let add_tensor = |name: &str,
                      bytes: &[u8],
                      header: &mut serde_json::Map<String, serde_json::Value>,
                      data: &mut Vec<u8>| {
        let start = data.len() as u64;
        data.extend_from_slice(bytes);
        let end = data.len() as u64;
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "U8",
                "shape": [bytes.len()],
                "data_offsets": [start, end],
            }),
        );
    };
    add_tensor(
        ember_core::payload2::MANIFEST,
        &envelope,
        &mut header,
        &mut data,
    );
    add_tensor(
        ember_core::payload2::LOCATIONS,
        &locations,
        &mut header,
        &mut data,
    );
    for (name, bytes) in &payload_tensors {
        add_tensor(name, bytes, &mut header, &mut data);
    }
    let header_bytes = serde_json::to_vec(&header).expect("safetensors header JSON");
    let mut bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&data);
    (bytes, pub_key)
}

#[test]
fn export2_d5_w6_signed_payload2_package_round_trips_through_real_loader_and_validates() {
    let dir = TempDirGuard::new("ember-export2-d5-w6-loader-test");

    let open_and_verify =
        |file: &str, completion_capacity: u64, speculative_token_capacity: u64, widths: &[u64]| {
            let (bytes, pub_key) = build_signed_export2_d5_w6_payload2(
                completion_capacity,
                speculative_token_capacity,
                widths,
            );
            let path = dir.path().join(file);
            std::fs::write(&path, &bytes).expect("write signed payload2 fixture");
            let mut pkg = ember_core::Package::open(&path).expect("Package::open");
            let raw = pkg.manifest_raw.clone();
            let verify_res = pkg.verify_serving(&pub_key);
            let _ = std::fs::remove_file(&path);
            verify_res.map(|()| {
                let meta = pkg.metadata_of(&raw).expect("metadata_of");
                let model = meta.model_contract().expect("model_contract");
                let directory = meta.directory().expect("directory");
                let plan = LoadPlan::build(&directory).expect("LoadPlan::build");
                let facts = SpecPackageFacts::from_metadata(&meta, 129_280);
                let wide = SpeculativeCatalog::validate_package(&model, &plan, &facts);
                let narrow = SpeculativeCatalog::validate_package_narrow(&model, &plan, &facts);
                (facts, wide, narrow)
            })
        };

    // 1. Positive Export 2+ D=5 / W=6 signed Payload-2 package through real loader.
    let (facts, wide_res, narrow_res) =
        open_and_verify("export2-d5-w6-ok.safetensors", 6, 384, &[1, 6])
            .expect("Ed25519 serving verification for valid D=5/W=6 package");
    assert_eq!(facts.execution_abi, Some(6));
    assert_eq!(facts.declared_widths, vec![1, 6]);
    assert_eq!(facts.completion_capacity, 6);
    assert_eq!(facts.token_capacity, 384);
    assert_eq!(facts.proposal_source, "mtp");
    let wide = match wide_res {
        Ok(PackageEligibility::Eligible(c)) => c,
        other => {
            panic!("expected wide D=5/W=6 eligible catalog from real loader, got {other:?}")
        }
    };
    assert!(wide.has_split());
    assert_eq!(wide.max_width(), 6);
    assert_eq!(wide.execution_rows(), 6);
    let policy = VerificationPolicy::for_catalog(&wide);
    assert_eq!(policy.draft_tokens, 5);
    assert_eq!(policy.max_verification_tokens, 384);
    let prop = wide
        .split_proposal_for(64, 6, 5)
        .expect("loader-derived B=64 W=6 D=5 proposal");
    let (verifiers, all_dp) = wide
        .split_verifiers_slice_for(prop, 128, 384)
        .expect("loader-derived W=6 D=5 verifier slice");
    assert!(all_dp);
    let packeds: Vec<usize> = verifiers.iter().map(|g| g.graph.packed).collect();
    assert_eq!(packeds, vec![128, 256, 384]);

    let narrow = match narrow_res {
        Ok(PackageEligibility::Eligible(c)) => c,
        other => {
            panic!("expected narrow D=5/W=6 eligible catalog from real loader, got {other:?}")
        }
    };
    assert_eq!(narrow.max_width(), 6);
    assert_eq!(narrow.execution_rows(), 6);
    assert_eq!(narrow.split_proposals().len(), 1);
    assert_eq!(narrow.split_verifiers().len(), 3);

    // 2. Fail-closed inside Package::verify_serving when Execution.completion_token_capacity = 5 < W = 6.
    let bad_comp_err = open_and_verify("export2-d5-w6-bad-comp.safetensors", 5, 384, &[1, 6])
        .expect_err("Package::verify_serving must refuse completion_token_capacity = 5 < W = 6");
    assert!(
        bad_comp_err
            .to_string()
            .contains("completion_token_capacity is 5"),
        "unexpected error: {bad_comp_err}"
    );

    // 3. Fail-closed inside SpeculativeCatalog::validate_package when
    // ServingContract.speculative_token_capacity = 256 < max packed verifier 384.
    let (low_cap_facts, low_cap_wide, _) =
        open_and_verify("export2-d5-w6-bad-tokcap.safetensors", 6, 256, &[1, 6])
            .expect("Ed25519 serving verification passes before catalog capacity check");
    assert_eq!(low_cap_facts.token_capacity, 256);
    match low_cap_wide {
        Err(SpecRefusal::WrongWidth {
            width: 6, detail, ..
        }) => {
            assert_eq!(
                detail,
                "the graph reserves 384 packed rows but ServingContract.speculative_token_capacity is 256"
            );
        }
        other => panic!("expected WrongWidth for speculative_token_capacity, got {other:?}"),
    }

    // 4. Fail-closed inside SpeculativeCatalog::validate_package when
    // ServingContract.speculative_widths omits W = 6.
    let (bad_width_facts, bad_width_wide, _) =
        open_and_verify("export2-d5-w6-bad-widths.safetensors", 6, 384, &[1, 8])
            .expect("Ed25519 serving verification passes before catalog width check");
    assert_eq!(bad_width_facts.declared_widths, vec![1, 8]);
    match bad_width_wide {
        Err(SpecRefusal::WrongWidth {
            width: 6, detail, ..
        }) => {
            assert_eq!(detail, "the graph width is not in the signed widths");
        }
        other => panic!("expected WrongWidth for omitted width 6, got {other:?}"),
    }
}
