//! The upstream Flare contract at `90b5c6d3`, pinned next to Ember's audio
//! dialect.
//!
//! The fixture is a verbatim excerpt of upstream's
//! `helios/proto/runtime_package.proto`. At that commit `GraphOperation` has no
//! audio value and reserves 13, `ValueSource` stops at 40
//! (`SPECULATIVE_PREFIX_LIMIT`), and `ModelContract` ends at field 7. Ember's
//! audio package uses 13, 40 and `ModelContract.f8`, so upstream refuses the
//! package at `Prepare model` with `unsupported GraphOperation` before any GPU
//! work. The upstream unit test
//! `runtime_package::protobuf::tests::unified_generation_rejects_removed_operations_and_preserves_geometry`
//! asserts the same boundary; `/artifacts/m16/upstream-refusal-test.log` is the
//! run at the pinned commit.

use ember_core::contract::{kind_name, ContractInput};
use ember_core::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};

const UPSTREAM: &str = include_str!("../../../fixtures/upstream-90b5c6d3-contract.proto.txt");

/// `NAME = N;` entries of one proto enum, in source order.
fn enum_assignments<'a>(proto: &'a str, name: &str) -> Vec<(&'a str, u64)> {
    let header = format!("enum {name} {{");
    let start = proto
        .find(&header)
        .unwrap_or_else(|| panic!("fixture has no enum {name}"));
    let body = &proto[start + header.len()..];
    let end = body
        .find("\n}")
        .unwrap_or_else(|| panic!("enum {name} is unclosed"));
    body[..end]
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") || line.starts_with("reserved") {
                return None;
            }
            let (name, value) = line.split_once('=')?;
            let value = value.trim().trim_end_matches(';').parse().ok()?;
            Some((name.trim(), value))
        })
        .collect()
}

/// Numeric numbers on the enum's `reserved ...;` line.
fn reserved_numbers(proto: &str, name: &str) -> Vec<u64> {
    let header = format!("enum {name} {{");
    let start = proto
        .find(&header)
        .unwrap_or_else(|| panic!("fixture has no enum {name}"));
    let body = &proto[start..];
    let end = body
        .find("\n}")
        .unwrap_or_else(|| panic!("enum {name} is unclosed"));
    body[..end]
        .lines()
        .find(|line| line.trim_start().starts_with("reserved ") && line.contains(','))
        .unwrap_or_else(|| panic!("enum {name} has no numeric reserved line"))
        .split_once("reserved ")
        .expect("reserved prefix")
        .1
        .split(',')
        .filter_map(|part| part.trim().trim_end_matches(';').parse().ok())
        .collect()
}

/// `TYPE field = N;` entries of one proto message, in source order.
fn message_fields<'a>(proto: &'a str, name: &str) -> Vec<(&'a str, u64)> {
    let header = format!("message {name} {{");
    let start = proto
        .find(&header)
        .unwrap_or_else(|| panic!("fixture has no message {name}"));
    let body = &proto[start + header.len()..];
    let end = body
        .find("\n}")
        .unwrap_or_else(|| panic!("message {name} is unclosed"));
    body[..end]
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") {
                return None;
            }
            let (decl, value) = line.split_once('=')?;
            let value = value.trim().trim_end_matches(';').parse().ok()?;
            let field = decl.split_whitespace().last()?;
            Some((field, value))
        })
        .collect()
}

fn audio_capacity() -> Vec<u8> {
    let mut buckets = Vec::new();
    for capacity in [64u64, 128, 256, 512, 750] {
        put_varint(&mut buckets, capacity);
    }
    let mut audio = Vec::new();
    for (field, value) in [
        (1, 1),
        (2, 4),
        (3, 750),
        (4, 2_999),
        (5, 128),
        (6, 480_000),
        (7, 16_000),
    ] {
        put_u64(&mut audio, field, value);
    }
    put_bytes(&mut audio, 8, &buckets);
    put_u64(&mut audio, 9, 258_881);
    put_u64(&mut audio, 10, 256_000);
    put_u64(&mut audio, 11, 258_883);
    audio
}

fn graph(name: &str, inputs: &[(&str, u64, u64)]) -> Vec<u8> {
    let mut body = Vec::new();
    put_str(&mut body, 1, name);
    for (buffer, source, indexing) in inputs {
        let mut input = Vec::new();
        put_str(&mut input, 1, buffer);
        put_u64(&mut input, 2, *source);
        put_u64(&mut input, 3, *indexing);
        put_msg(&mut body, 2, &input);
    }
    put_u64(&mut body, 8, 13);
    body
}

#[test]
fn upstream_90b5c6d3_has_no_audio_operation_source_or_surface() {
    let operations = enum_assignments(UPSTREAM, "GraphOperation");
    assert_eq!(
        operations
            .iter()
            .map(|(_, value)| *value)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12],
        "upstream GraphOperation values at 90b5c6d3"
    );
    assert!(
        operations.iter().all(|(name, _)| !name.contains("AUDIO")),
        "upstream must have no audio operation"
    );
    assert!(
        reserved_numbers(UPSTREAM, "GraphOperation").contains(&13),
        "upstream reserves GraphOperation 13"
    );

    let sources = enum_assignments(UPSTREAM, "ValueSource");
    assert_eq!(
        sources
            .iter()
            .find(|(_, value)| *value == 40)
            .map(|(name, _)| *name),
        Some("SPECULATIVE_PREFIX_LIMIT"),
        "upstream 40 is the speculative prefix limit"
    );
    assert!(
        sources.iter().all(|(_, value)| *value <= 40),
        "upstream has no audio ValueSource"
    );

    let fields = message_fields(UPSTREAM, "ModelContract");
    assert_eq!(
        fields.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 6, 7],
        "upstream ModelContract fields at 90b5c6d3"
    );
    assert!(
        fields.iter().all(|(name, _)| *name != "audio"),
        "upstream ModelContract has no audio field"
    );

    // Ember's half of the divergence: these are the values the audio package
    // writes (docs/71 §Contract; flarepack#57).
    assert_eq!(kind_name(13), "Audio");
    let binding = ContractInput {
        name: "audio_input_features".into(),
        source: 40,
        indexing: 1,
        value_offset: 0,
        padding: 0,
        tensor: None,
    };
    assert_eq!(binding.source_name(), "AudioTensor");
}

#[test]
fn a_kind_13_audio_contract_parses_in_ember_but_uses_upstream_reserved_numbers() {
    let mut envelope = Vec::new();
    put_u64(&mut envelope, 1, 2); // ModelContract v2, the audio package's version
    put_u64(&mut envelope, 2, 262_144);
    put_u64(&mut envelope, 3, 262_144);
    put_msg(&mut envelope, 4, &[]);
    put_msg(&mut envelope, 5, &[]);
    put_msg(&mut envelope, 7, &[]);
    put_msg(&mut envelope, 8, &audio_capacity());
    put_msg(
        &mut envelope,
        6,
        &graph(
            "audio128",
            &[
                ("audio_input_features", 40, 1),
                ("audio_input_features_mask", 40, 1),
                ("audio_num_frames", 40, 1),
                ("audio_feature_slot", 40, 1),
                ("audio_feature_offset", 40, 1),
                ("audio_num_tokens", 40, 1),
                ("audio_generation", 40, 1),
            ],
        ),
    );

    let contract = ember_core::parse_model_contract(&envelope).expect("ember model contract");
    assert_eq!(contract.version, 2);
    let audio = contract.audio.expect("audio surface");
    assert_eq!(audio.version, 1);
    assert_eq!(audio.feature_slots, 4);
    assert_eq!(audio.soft_tokens_per_request, 750);
    assert_eq!(audio.mel_frames_per_request, 2_999);
    assert_eq!(audio.mel_bins, 128);
    assert_eq!(audio.samples_per_request, 480_000);
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.soft_token_buckets, [64, 128, 256, 512, 750]);
    assert_eq!(audio.audio_token, 258_881);
    assert_eq!(audio.boa_token, 256_000);
    assert_eq!(audio.eoa_token, 258_883);

    let graph = &contract.graphs[0];
    assert_eq!(graph.name, "audio128");
    assert_eq!(graph.kind, 13);
    assert_eq!(graph.inputs.len(), 7);
    assert!(graph.inputs.iter().all(|input| input.source == 40));
    assert!(graph.inputs.iter().all(|input| input.indexing == 1));

    // The exact wire numbers Ember writes are the numbers upstream reserves or
    // assigns to a different value, and field 8 is not in upstream's message.
    let upstream_operations = enum_assignments(UPSTREAM, "GraphOperation");
    assert!(
        upstream_operations
            .iter()
            .all(|(_, value)| *value != graph.kind),
        "GraphOperation 13 is absent upstream"
    );
    assert!(reserved_numbers(UPSTREAM, "GraphOperation").contains(&graph.kind));
    let upstream_sources = enum_assignments(UPSTREAM, "ValueSource");
    assert_eq!(
        upstream_sources
            .iter()
            .find(|(_, value)| *value == 40)
            .map(|(name, _)| *name),
        Some("SPECULATIVE_PREFIX_LIMIT"),
        "Ember's AudioTensor 40 is upstream's SpeculativePrefixLimit"
    );
    assert!(
        message_fields(UPSTREAM, "ModelContract")
            .iter()
            .all(|(_, value)| *value != 8),
        "ModelContract 8 is absent upstream"
    );
}
