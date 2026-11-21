//! Payload-2 contract loading. Moved out of `contract_stage.rs` unchanged.
use super::{default_ladder, payload2, PackageContracts};
use ember_core::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};

fn graph(name: &str, kind: u64) -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, 1, name);
    let mut input = Vec::new();
    put_str(&mut input, 1, "frame_index");
    put_u64(&mut input, 2, 2); // ValueSource::REQUEST_SLOT
    put_u64(&mut input, 3, 3); // InputIndexing::REQUEST_ROW
    put_msg(&mut out, 2, &input);
    put_u64(&mut out, 4, 1);
    put_u64(&mut out, 8, kind);
    out
}

fn model_contract(graphs: &[Vec<u8>], version: u64) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, version);
    put_u64(&mut out, 2, 262_144);
    for graph in graphs {
        put_msg(&mut out, 6, graph);
    }
    out
}

fn serving_contract(model: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, 1, "test/payload2");
    put_str(&mut out, 2, "identity");
    put_msg(&mut out, 3, model);
    put_u64(&mut out, 4, 131_072);
    put_u64(&mut out, 5, 4_096);
    put_u64(&mut out, 6, 2); // pages
    put_u64(&mut out, 7, 2); // state_rows
    put_u64(&mut out, 8, 1); // snapshots
    put_u64(&mut out, 9, 128); // page_tokens
    out
}

fn package(graphs: &[Vec<u8>]) -> Vec<u8> {
    let model = model_contract(graphs, 3);
    let serving = serving_contract(&model);

    let mut deployment = Vec::new();
    put_str(&mut deployment, 1, "dep-0");
    let mut arch = Vec::new();
    put_varint(&mut arch, 12);
    put_varint(&mut arch, 0);
    put_bytes(&mut deployment, 2, &arch);
    put_u64(&mut deployment, 3, 1);
    put_msg(&mut deployment, 4, &serving);

    let mut rank = Vec::new();
    put_u64(&mut rank, 1, 0);
    put_str(&mut rank, 2, "dep-0");
    let mut execution = Vec::new();
    put_u64(&mut execution, 1, 5);
    put_u64(&mut execution, 2, 1);
    put_u64(&mut execution, 3, 8);
    put_msg(&mut rank, 14, &execution);

    let mut body = Vec::new();
    put_u64(&mut body, 1, 2);
    put_bytes(&mut body, 2, &[4u8; 32]);
    put_str(&mut body, 3, "test/payload2");
    put_str(&mut body, 4, "gb10");
    let mut publisher = Vec::new();
    put_str(&mut publisher, 1, "tester");
    put_str(&mut publisher, 2, "https://huggingface.co/tester/model");
    put_msg(&mut body, 5, &publisher);
    put_msg(&mut body, 6, &[]);
    put_msg(&mut body, 7, &[]);
    let mut commitment = Vec::new();
    put_str(&mut commitment, 1, "dep-0");
    put_bytes(&mut commitment, 2, &[7u8; 32]);
    put_msg(&mut body, 10, &commitment);

    let mut envelope = Vec::new();
    put_u64(&mut envelope, 1, 2);
    put_bytes(&mut envelope, 2, &[4u8; 32]);
    put_bytes(&mut envelope, 3, &[5u8; 32]);
    put_msg(&mut envelope, 4, &body);
    let mut signed_deployment = Vec::new();
    put_u64(&mut signed_deployment, 1, 0);
    put_msg(&mut signed_deployment, 2, &deployment);
    put_msg(&mut envelope, 6, &signed_deployment);
    let mut signed_rank = Vec::new();
    put_u64(&mut signed_rank, 1, 0);
    put_u64(&mut signed_rank, 2, 0);
    put_msg(&mut signed_rank, 3, &rank);
    put_msg(&mut envelope, 7, &signed_rank);

    let mut locations = Vec::new();
    put_u64(&mut locations, 1, 2);
    ember_core::payload2::build_container(&envelope, &locations, None, &[])
}

fn write(bytes: &[u8]) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "ember-p2-contract-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn a_payload2_package_stages_from_its_signed_contract() {
    let graphs = vec![
        graph("init1", 1),
        graph("prefill128", 4),
        graph("snapshot1", 3),
        graph("decode1", 5),
    ];
    let path = write(&package(&graphs));
    assert!(payload2(&path).is_some(), "carrier detection");

    let pkg = ember_core::Package::open(&path).unwrap();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).unwrap();
    let contracts = PackageContracts::load_signed(&path, &meta).unwrap();
    assert_eq!(contracts.model.version, 3);
    assert_eq!(
        contracts
            .model
            .graphs
            .iter()
            .map(|g| (g.name.as_str(), g.kind))
            .collect::<Vec<_>>(),
        vec![
            ("init1", 1),
            ("prefill128", 4),
            ("snapshot1", 3),
            ("decode1", 5)
        ]
    );
    assert_eq!(contracts.serving_page_tokens, 128);
    assert_eq!(contracts.max_sequence_tokens, 131_072);
    assert_eq!(contracts.serving_model_id, "test/payload2");

    assert_eq!(
        default_ladder(&contracts, 23, 1).unwrap(),
        vec!["init1", "prefill128", "snapshot1"]
    );
    assert_eq!(
        default_ladder(&contracts, 23, 2).unwrap(),
        vec!["init1", "prefill128", "snapshot1", "decode1", "snapshot1"]
    );

    if let Some(parent) = path.parent() {
        let _ = std::fs::remove_dir_all(parent);
    }
}

/// The DSV41 shape on the payload-2 carrier: the rank's frontend block
/// carries `frontend_eos = [1]`, the sampling block carries the model's
/// own defaults, and the deployment's serving contract declares the
/// 1,048,576-token window. `read_model_defaults` reads exactly these.
#[test]
fn a_payload2_package_carries_the_dsv41_facts_shape() {
    let graphs = vec![
        graph("init1", 1),
        graph("prefill128", 4),
        graph("snapshot1", 3),
        graph("decode1", 5),
    ];
    let model = model_contract(&graphs, 3);
    let mut serving = serving_contract(&model);
    // Replace the declared window (field 4) with DSV41's 1M context.
    serving.clear();
    put_str(&mut serving, 1, "test/payload2");
    put_str(&mut serving, 2, "identity");
    put_msg(&mut serving, 3, &model);
    put_u64(&mut serving, 4, 1_048_576);
    put_u64(&mut serving, 5, 4_096);
    put_u64(&mut serving, 6, 2);
    put_u64(&mut serving, 7, 2);
    put_u64(&mut serving, 8, 1);
    put_u64(&mut serving, 9, 128);

    let mut frontend = Vec::new();
    let mut eos = Vec::new();
    put_varint(&mut eos, 1u64);
    put_bytes(&mut frontend, 3, &eos);
    let mut sampling = Vec::new();
    ember_core::pb::put_f32(&mut sampling, 2, 0.3);
    // `DefaultSamplingParameters.top_k` is an int32; -1 is the keep-all
    // sentinel and travels as a sign-extended varint.
    ember_core::pb::put_u64(&mut sampling, 3, u64::MAX);
    ember_core::pb::put_f32(&mut sampling, 4, 0.8);
    ember_core::pb::put_f32(&mut sampling, 5, 0.05);
    ember_core::pb::put_f32(&mut sampling, 6, 1.1);
    ember_core::pb::put_f32(&mut sampling, 7, 0.1);
    ember_core::pb::put_f32(&mut sampling, 8, -0.1);
    let mut ranges = Vec::new();
    let mut top_p = Vec::new();
    ember_core::pb::put_f32(&mut top_p, 1, 0.8);
    ember_core::pb::put_f32(&mut top_p, 2, 0.95);
    ember_core::pb::put_msg(&mut ranges, 3, &top_p);
    let mut repetition = Vec::new();
    ember_core::pb::put_f32(&mut repetition, 1, 1.0);
    ember_core::pb::put_f32(&mut repetition, 2, 1.2);
    ember_core::pb::put_msg(&mut ranges, 5, &repetition);
    ember_core::pb::put_msg(&mut sampling, 9, &ranges);

    let bytes = {
        let mut deployment = Vec::new();
        put_str(&mut deployment, 1, "dep-0");
        let mut arch = Vec::new();
        put_varint(&mut arch, 12);
        put_varint(&mut arch, 0);
        put_bytes(&mut deployment, 2, &arch);
        put_u64(&mut deployment, 3, 1);
        put_msg(&mut deployment, 4, &serving);

        let mut rank = Vec::new();
        put_u64(&mut rank, 1, 0);
        put_str(&mut rank, 2, "dep-0");
        let mut execution = Vec::new();
        put_u64(&mut execution, 1, 5);
        put_u64(&mut execution, 2, 1);
        put_u64(&mut execution, 3, 8);
        put_msg(&mut rank, 14, &execution);

        let mut body = Vec::new();
        put_u64(&mut body, 1, 2);
        put_bytes(&mut body, 2, &[4u8; 32]);
        put_str(&mut body, 3, "test/payload2");
        put_str(&mut body, 4, "gb10");
        let mut publisher = Vec::new();
        put_str(&mut publisher, 1, "tester");
        put_str(&mut publisher, 2, "https://huggingface.co/tester/model");
        put_msg(&mut body, 5, &publisher);
        put_msg(&mut body, 6, &frontend);
        put_msg(&mut body, 7, &sampling);
        let mut commitment = Vec::new();
        put_str(&mut commitment, 1, "dep-0");
        put_bytes(&mut commitment, 2, &[7u8; 32]);
        put_msg(&mut body, 10, &commitment);

        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, 2);
        put_bytes(&mut envelope, 2, &[4u8; 32]);
        put_bytes(&mut envelope, 3, &[5u8; 32]);
        put_msg(&mut envelope, 4, &body);
        let mut signed_deployment = Vec::new();
        put_u64(&mut signed_deployment, 1, 0);
        put_msg(&mut signed_deployment, 2, &deployment);
        put_msg(&mut envelope, 6, &signed_deployment);
        let mut signed_rank = Vec::new();
        put_u64(&mut signed_rank, 1, 0);
        put_u64(&mut signed_rank, 2, 0);
        put_msg(&mut signed_rank, 3, &rank);
        put_msg(&mut envelope, 7, &signed_rank);

        let mut locations = Vec::new();
        put_u64(&mut locations, 1, 2);
        ember_core::payload2::build_container(&envelope, &locations, None, &[])
    };

    let path = write(&bytes);
    assert!(payload2(&path).is_some(), "carrier detection");
    let facts = payload2(&path).unwrap().facts();
    assert_eq!(facts.info.tokens.unwrap().eos_ids, vec![1]);
    let sampling = facts.info.sampling.expect("the sampling block");
    assert_eq!(sampling.temperature, 0.3);
    assert_eq!(sampling.top_k, -1, "payload-2 decodes the signed int32");
    assert_eq!(sampling.top_p, 0.8);
    assert_eq!(sampling.presence_penalty, 0.1);
    assert_eq!(sampling.frequency_penalty, -0.1);
    assert_eq!(
        sampling.ranges.top_p,
        Some(ember_core::SamplingRange {
            min: 0.8,
            max: 0.95
        })
    );
    assert_eq!(
        sampling.ranges.repetition_penalty,
        Some(ember_core::SamplingRange { min: 1.0, max: 1.2 })
    );
    let pkg = ember_core::Package::open(&path).unwrap();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).unwrap();
    let contracts = PackageContracts::load_signed(&path, &meta).unwrap();
    assert_eq!(contracts.max_sequence_tokens, 1_048_576);
    assert_eq!(contracts.eos_ids(), vec![1]);

    if let Some(parent) = path.parent() {
        let _ = std::fs::remove_dir_all(parent);
    }
}
