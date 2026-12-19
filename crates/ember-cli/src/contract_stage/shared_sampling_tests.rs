//! Shared sampling inputs and mixed-setting refusal.
use super::{
    decode_binds_shared_sampling, shared_sampling_conflict, shared_sampling_inputs, BatchLane,
    PackageContracts,
};
use ember_core::contract::ContractInput;
use ember_core::stage::Sampling;
use ember_core::GraphContract;

fn graph(inputs: &[(&str, u64)]) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: "decode1".to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: inputs
            .iter()
            .map(|(name, source)| ContractInput {
                name: name.to_string(),
                source: *source,
                indexing: 1,
                value_offset: 0,
                padding: 0,
                tensor: None,
            })
            .collect(),
    }
}

fn lane(temperature: f32, budget: u32) -> BatchLane {
    BatchLane {
        slot: 0,
        state_slot: 1,
        generation: 1,
        consumed: 8,
        pending: -1,
        tokens: vec![1],
        pages: vec![0],
        sampling: Sampling {
            temperature,
            ..Sampling::default()
        },
        budget,
    }
}

/// The store's own decode contracts bind none of the shared sampling sources -
/// `sample_enabled`, pages and state rows are per lane - so a batch on them never
/// trips the refusal. This is the shape every flarepack package declares today.
#[test]
fn a_decode_graph_without_sampling_inputs_has_none() {
    let contract = graph(&[
        ("sample_enabled", 6),
        ("page_tables", 14),
        ("pending_token_ids", 9),
    ]);
    assert!(shared_sampling_inputs(&contract).is_empty());
    let mixed = vec![lane(0.1, 8), lane(0.9, 4)];
    assert!(
        shared_sampling_conflict(&contract, &mixed).is_none(),
        "without a shared sampling input the lanes carry their own settings"
    );
}

/// A decode graph that binds an admission-style block stages one value for the
/// whole submission, so disagreeing lanes must conflict - naming the buffers so
/// the refusal says which inputs made the batch unstaged.
#[test]
fn mixed_lanes_on_a_shared_sampling_graph_conflict() {
    let contract = graph(&[
        ("admission_parameters", 23),
        ("admission_top_k", 24),
        ("admission_max_new_tokens", 25),
    ]);
    assert_eq!(
        shared_sampling_inputs(&contract),
        vec!["admission_parameters", "admission_max_new_tokens"]
    );
    let message = shared_sampling_conflict(&contract, &[lane(0.1, 8), lane(0.9, 8)])
        .expect("a temperature difference must conflict");
    assert!(message.contains("decode1"), "{message}");
    assert!(message.contains("admission_parameters"), "{message}");
    assert!(
        shared_sampling_conflict(&contract, &[lane(0.7, 8), lane(0.7, 4)]).is_some(),
        "a budget difference alone must conflict too"
    );
}

/// One shared write is every lane's own value when they all agreed, so an
/// agreeing batch stays stageable on a shared-sampling graph.
#[test]
fn agreeing_lanes_never_conflict() {
    let contract = graph(&[("admission_parameters", 23)]);
    assert!(shared_sampling_conflict(&contract, &[lane(0.7, 8), lane(0.7, 8)]).is_none());
    // A single lane is never mixed.
    assert!(shared_sampling_conflict(&contract, &[lane(0.7, 8)]).is_none());
    // The seed is not staged (the official runtime seeds per slot), so a
    // seed-only difference still shares the one staged value.
    let mut seeded = lane(0.7, 8);
    seeded.sampling.seed = 7;
    let mut other_seed = lane(0.7, 8);
    other_seed.sampling.seed = 402;
    assert!(
        shared_sampling_conflict(&contract, &[seeded, other_seed]).is_none(),
        "a differing seed must not conflict on a shared-sampling graph"
    );
}

fn package(graphs: Vec<GraphContract>) -> PackageContracts {
    PackageContracts {
        path: "synthetic.safetensors".into(),
        model: ember_core::ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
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

fn speculative(name: &str, inputs: &[(&str, u64)]) -> GraphContract {
    GraphContract {
        name: name.to_string(),
        kind: 8,
        ..graph(inputs)
    }
}

/// A speculative-only export (`1a828e72`) declares no `decodeN`; its batched
/// steps run on the speculative graphs, which bind no shared sampling block.
/// Answering `true` there refused every mixed-settings agent turn at C4 with
/// `unsupported_mixed_settings` (#998 c51735).
#[test]
fn a_speculative_only_package_answers_for_its_speculative_graphs() {
    let per_lane = [("sample_enabled", 6), ("page_tables", 14)];
    assert!(!decode_binds_shared_sampling(&package(vec![
        speculative("speculativeBx1", &per_lane),
        speculative("speculativeBx8", &per_lane),
    ])));
    assert!(
        decode_binds_shared_sampling(&package(vec![
            speculative("speculativeBx1", &per_lane),
            speculative("speculativeBx8", &[("admission_parameters", 23)]),
        ])),
        "one speculative graph staging a shared block keeps the refusal"
    );
    assert!(
        decode_binds_shared_sampling(&package(Vec::new())),
        "a package with nothing to batch keeps the safe answer"
    );
    // A dense decode graph still decides, whatever the speculative graphs bind.
    assert!(!decode_binds_shared_sampling(&package(vec![
        graph(&per_lane),
        speculative("speculativeBx8", &[("admission_parameters", 23)]),
    ])));
}
