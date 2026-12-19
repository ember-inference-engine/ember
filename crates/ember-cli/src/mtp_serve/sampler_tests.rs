//! The compiled speculative verifier's sampling surface.
//!
//! `fixtures/wave6-spec-reject/markers.json` carries the exact protobuf record
//! frames (ordinal, source frame and digest) for the Wave-6 target verifier's
//! `_score_tiles` and `_complete_block` nodes, plus the gathered `_scores` node
//! from a dense frame as the negative control. The signed catalogue rows that
//! resolve those record indices are checked in beside them, so the tests parse
//! the real records with `Graph::parse` and never depend on the full graph
//! fixtures.
use super::*;
use ember_core::{CatalogRow, Graph};
use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/wave6-spec-reject/markers.json"
);
const PACKED_ONE: &str = "packed-speculative1x8-drafts7-tokens8";
/// The Wave-6 package's signed four-rank vocabulary.
const WAVE6_VOCABULARY: u64 = 129_280;

fn fixture() -> Value {
    let text = std::fs::read_to_string(FIXTURE).expect("the marker fixture");
    serde_json::from_str(&text).expect("valid marker JSON")
}

/// The checked-in catalogue rows, indexed by their signed row number.
fn catalog(fixture: &Value) -> Vec<CatalogRow> {
    let rows = fixture["catalog"].as_array().expect("catalogue rows");
    let widest = rows
        .iter()
        .map(|row| row["index"].as_u64().expect("a catalogue index") as usize)
        .max()
        .expect("at least one catalogue row");
    let mut catalog = vec![
        CatalogRow {
            module: String::new(),
            function: String::new(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        };
        widest + 1
    ];
    for row in rows {
        let index = row["index"].as_u64().expect("a catalogue index") as usize;
        catalog[index] = CatalogRow {
            module: row["module"].as_str().expect("a module").to_string(),
            function: row["function"].as_str().expect("a function").to_string(),
            kinds: row["kinds"]
                .as_array()
                .expect("argument widths")
                .iter()
                .map(|width| width.as_u64().expect("a width") as u32)
                .collect(),
            attrs: Vec::new(),
        };
    }
    catalog
}

/// Rebuild a `Graph` from the exact record frames selected by
/// `(source frame, record ordinal)`.
fn graph(fixture: &Value, selection: &[(&str, u64)]) -> Graph {
    let records = fixture["records"].as_array().expect("record frames");
    let mut bytes = Vec::new();
    for (frame, ordinal) in selection {
        let record = records
            .iter()
            .find(|record| {
                record["frame"].as_str() == Some(frame)
                    && record["ordinal"].as_u64() == Some(*ordinal)
            })
            .unwrap_or_else(|| panic!("no record {frame}:{ordinal} in the fixture"));
        bytes.extend_from_slice(&hex::decode(record["frame_hex"].as_str().unwrap()).unwrap());
    }
    Graph::parse(&bytes).expect("the selected frames form a graph")
}

fn sampling(top_k: i32, top_p: f32, min_p: f32) -> ember_core::stage::Sampling {
    ember_core::stage::Sampling {
        temperature: 1.0,
        top_k,
        top_p,
        min_p,
        ..ember_core::stage::Sampling::default()
    }
}

#[test]
fn the_verified_packed_one_frame_selects_the_vocabulary_parallel_verifier() {
    let fixture = fixture();
    assert_eq!(
        fixture["source"]["frames"][PACKED_ONE]["decompressed_sha256"].as_str(),
        Some("f4894c514ce1053a30216ef7b2b433c9b27160d7165e6fdcbaa6989e1db08953")
    );
    let graph = graph(&fixture, &[(PACKED_ONE, 118), (PACKED_ONE, 1280)]);
    let detected = spec_sampler_from_frame(&graph, &catalog(&fixture))
        .expect("the target pair resolves against the signed catalogue");
    assert_eq!(detected, SpecSampler::VocabularyUnfiltered);
}

/// A pure gathered frame is the negative control: it launches `_scores` and
/// neither target marker, even though the catalogue carries marker rows for
/// unrelated graphs. A frame that launches both the gathered sampler and the
/// target pair is still positive for the restricted verifier.
#[test]
fn a_pure_gathered_frame_is_not_vocabulary_parallel() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    let gathered = graph(&fixture, &[("decode1", 1182)]);
    let detected =
        spec_sampler_from_frame(&gathered, &catalog).expect("the gathered frame resolves");
    assert_eq!(detected, SpecSampler::GatheredLogits);

    let both = graph(
        &fixture,
        &[(PACKED_ONE, 118), (PACKED_ONE, 1280), ("decode1", 1182)],
    );
    assert_eq!(
        spec_sampler_from_frame(&both, &catalog).expect("the mixed frame resolves"),
        SpecSampler::VocabularyUnfiltered,
        "a positive target pair is not overridden by a generic gathered consumer"
    );

    let catalog = packed_device_catalog(&[PACKED_ONE]).with_sampler(detected);
    for (top_k, top_p, min_p) in [(1, 0.95, 0.1), (20, 1.0, 0.0), (-1, 0.9, 0.0)] {
        assert!(
            catalog.supports_sampling(&sampling(top_k, top_p, min_p), WAVE6_VOCABULARY),
            "a gathered-logit verifier supports filters"
        );
    }
}

/// One half of the target pair is not enough, and a frame that names a
/// catalogue row outside the verified rank catalogue is an error, not a
/// silent "gathered" answer.
#[test]
fn the_target_pair_is_required_and_catalogue_mapping_errors_propagate() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    for selection in [
        [(PACKED_ONE, 118)],  // `_score_tiles` alone
        [(PACKED_ONE, 1280)], // `_complete_block` alone
    ] {
        let graph = graph(&fixture, &selection);
        assert_eq!(
            spec_sampler_from_frame(&graph, &catalog).unwrap(),
            SpecSampler::GatheredLogits
        );
    }

    let complete = graph(&fixture, &[(PACKED_ONE, 1280)]);
    let truncated = &catalog[..8201];
    let error = spec_sampler_from_frame(&complete, truncated).unwrap_err();
    assert!(
        error.to_string().contains("8201"),
        "the refusal names the missing signed row: {error}"
    );
}

/// A vocabulary-parallel verifier without the target cutoff accepts only the unfiltered distribution:
/// the package's standard defaults, `top_k <= 0`/`top_k >= V` and exact
/// `top_p = 1`, `min_p = 0`. `top_k` inside `(0, V)` and every other filter is
/// refused, including `--greedy`'s `top_k = 1` triple.
#[test]
fn a_whole_vocabulary_verifier_supports_only_the_unfiltered_distribution() {
    let fixture = fixture();
    let detected = spec_sampler_from_frame(
        &graph(&fixture, &[(PACKED_ONE, 118), (PACKED_ONE, 1280)]),
        &catalog(&fixture),
    )
    .expect("the target pair resolves");
    let catalog = packed_device_catalog(&[PACKED_ONE]).with_sampler(detected);

    // Standard Wave-6 defaults: temperature 1.0, top_p 1.0, top_k disabled,
    // min_p 0.
    assert!(catalog.supports_sampling(&sampling(-1, 1.0, 0.0), WAVE6_VOCABULARY));
    assert!(catalog.supports_sampling(&sampling(0, 1.0, 0.0), WAVE6_VOCABULARY));

    // The top_k boundary: (0, V) is refused; V and above keep every token.
    assert!(!catalog.supports_sampling(&sampling(1, 1.0, 0.0), WAVE6_VOCABULARY));
    assert!(!catalog.supports_sampling(
        &sampling(WAVE6_VOCABULARY as i32 - 1, 1.0, 0.0),
        WAVE6_VOCABULARY
    ));
    assert!(catalog.supports_sampling(
        &sampling(WAVE6_VOCABULARY as i32, 1.0, 0.0),
        WAVE6_VOCABULARY
    ));
    assert!(catalog.supports_sampling(&sampling(i32::MAX, 1.0, 0.0), WAVE6_VOCABULARY));

    // `--greedy` stages top_k = 1 with a positive temperature: the temperature
    // is not itself a filter, the top_k is.
    let mut greedy = sampling(1, 1.0, 0.0);
    greedy.temperature = 0.01;
    assert!(!catalog.supports_sampling(&greedy, WAVE6_VOCABULARY));

    // The other two filters.
    assert!(!catalog.supports_sampling(&sampling(-1, 0.95, 0.0), WAVE6_VOCABULARY));
    assert!(!catalog.supports_sampling(&sampling(-1, 0.999, 0.0), WAVE6_VOCABULARY));
    assert!(!catalog.supports_sampling(&sampling(-1, f32::NAN, 0.0), WAVE6_VOCABULARY));
    assert!(!catalog.supports_sampling(&sampling(-1, 1.0, 0.05), WAVE6_VOCABULARY));
    assert!(!catalog.supports_sampling(&sampling(-1, 1.0, f32::NAN), WAVE6_VOCABULARY));
}

#[test]
fn the_target_pair_must_launch_the_exact_filter_cutoff_in_the_same_frame() {
    let fixture = fixture();
    let mut rows = catalog(&fixture);
    let pair = [(PACKED_ONE, 118), (PACKED_ONE, 1280)];
    let target = graph(&fixture, &pair);
    let third = ("decode1", 1182);
    let extra = graph(&fixture, &[third]);
    let combined = graph(&fixture, &[pair[0], third, pair[1]]);
    // Model a filter launch by substituting the catalogue name of a third
    // fixture node; the signed Wave-6 frame itself has no such launch.
    let index = extra.nodes().next().unwrap().catalog as usize;
    rows[index].function = "_vocabulary_filter_cutoff_draft".to_string();
    assert_eq!(
        spec_sampler_from_frame(&combined, &rows).unwrap(),
        SpecSampler::VocabularyUnfiltered
    );
    rows[index].function = "_vocabulary_filter_cutoff".to_string();
    assert_eq!(
        spec_sampler_from_frame(&target, &rows).unwrap(),
        SpecSampler::VocabularyUnfiltered
    );
    for missing_pair in [
        extra,
        graph(&fixture, &[pair[0], third]),
        graph(&fixture, &[third, pair[1]]),
    ] {
        assert!(spec_sampler_from_frame(&missing_pair, &rows).is_err());
    }
    let sampler = spec_sampler_from_frame(&combined, &rows).unwrap();
    assert_eq!(sampler, SpecSampler::VocabularyFiltered);
    let catalog = packed_device_catalog(&[PACKED_ONE]).with_sampler(sampler);
    assert!(
        catalog.vocabulary_parallel(),
        "retains the wide verifier family"
    );
    for (k, p, min) in [(20, 1.0, 0.0), (-1, 0.9, 0.0), (0, 1.0, 0.1), (3, 0.8, 0.1)] {
        assert!(catalog.supports_sampling(&sampling(k, p, min), WAVE6_VOCABULARY));
    }
}

#[test]
fn every_reachable_rung_must_support_filtered_vocabulary_sampling() {
    use SpecSampler::{GatheredLogits, VocabularyFiltered, VocabularyUnfiltered};
    let narrow = "speculative1x1";
    let catalog = packed_device_catalog(&[PACKED_ONE, narrow]);
    for (packed, continuation, expected) in [
        (VocabularyFiltered, VocabularyFiltered, VocabularyFiltered),
        (
            VocabularyFiltered,
            VocabularyUnfiltered,
            VocabularyUnfiltered,
        ),
        (
            VocabularyUnfiltered,
            VocabularyFiltered,
            VocabularyUnfiltered,
        ),
        (VocabularyFiltered, GatheredLogits, VocabularyUnfiltered),
        (GatheredLogits, VocabularyFiltered, VocabularyUnfiltered),
        (GatheredLogits, GatheredLogits, GatheredLogits),
    ] {
        let sampler = catalog
            .classify_sampler(|name| match name {
                PACKED_ONE => Ok(packed),
                n if n == narrow => Ok(continuation),
                _ => panic!("unexpected rung {name}"),
            })
            .unwrap();
        assert_eq!(sampler, expected);
    }
    let error = catalog
        .classify_sampler(|name| {
            if name == narrow {
                anyhow::bail!("unreadable continuation");
            }
            Ok(VocabularyFiltered)
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "unreadable continuation");
}

#[test]
fn spec_sampler_from_blob_and_parallel_batch_match_reference_and_error_precedence() {
    let fixture = fixture();
    let mut rows = catalog(&fixture);
    let pair = [(PACKED_ONE, 118), (PACKED_ONE, 1280)];
    let third = ("decode1", 1182);

    let raw_bytes = |selection: &[(&str, u64)]| -> Vec<u8> {
        let records = fixture["records"].as_array().expect("record frames");
        let mut bytes = Vec::new();
        for (frame, ordinal) in selection {
            let record = records
                .iter()
                .find(|record| {
                    record["frame"].as_str() == Some(frame)
                        && record["ordinal"].as_u64() == Some(*ordinal)
                })
                .unwrap_or_else(|| panic!("no record {frame}:{ordinal} in the fixture"));
            bytes.extend_from_slice(&hex::decode(record["frame_hex"].as_str().unwrap()).unwrap());
        }
        bytes
    };

    let pair_blob = raw_bytes(&pair);
    let third_blob = raw_bytes(&[third]);
    let combined_blob = raw_bytes(&[pair[0], third, pair[1]]);
    let single_tile_blob = raw_bytes(&[pair[0]]);

    // 1. Exact classification parity across unfiltered, gathered, and filtered cases.
    let base_tags = SpecCatalogTags::from_catalog(&rows);
    for (label, blob, declared) in [
        ("unfiltered_pair", &pair_blob, 2u64),
        ("gathered_third", &third_blob, 1u64),
        ("single_tile_only", &single_tile_blob, 0u64),
        ("combined_without_cutoff", &combined_blob, 3u64),
    ] {
        let parsed = Graph::parse(blob).expect(label);
        let expected = spec_sampler_from_frame(&parsed, &rows).expect(label);
        let fast = spec_sampler_from_blob(blob, label, declared, &base_tags).expect(label);
        assert_eq!(fast, expected, "classification mismatch for {label}");
    }

    let extra = Graph::parse(&third_blob).unwrap();
    let third_cat = extra.nodes().next().unwrap().catalog as usize;
    rows[third_cat].function = VOCABULARY_FILTER_CUTOFF.to_string();
    let cutoff_tags = SpecCatalogTags::from_catalog(&rows);
    assert_eq!(
        spec_sampler_from_blob(&combined_blob, "filtered", 3, &cutoff_tags).unwrap(),
        SpecSampler::VocabularyFiltered
    );

    // 2. Orphan cutoff error parity.
    let orphan_err = spec_sampler_from_blob(&third_blob, "orphan", 1, &cutoff_tags).unwrap_err();
    assert!(
        format!("{orphan_err:#}")
            .contains("vocabulary filter cutoff launched without its target verifier"),
        "unexpected orphan cutoff error: {orphan_err:#}"
    );

    // 3. Empty graph -> no kernel nodes error.
    let empty_err = spec_sampler_from_blob(&[], "empty", 0, &cutoff_tags).unwrap_err();
    assert!(
        format!("{empty_err:#}").contains("the selected speculative graph has no kernel nodes"),
        "unexpected empty error: {empty_err:#}"
    );

    // 4. Error precedence:
    //    (a) Corrupt blob fails at parse stage BEFORE declared-record mismatch or OOB catalog.
    let mut corrupt_with_oob = raw_bytes(&[pair[1]]);
    corrupt_with_oob.push(0xff); // trailing byte
    let truncated_tags = SpecCatalogTags::from_catalog(&rows[..8201]);
    let corrupt_err =
        spec_sampler_from_blob(&corrupt_with_oob, "corrupt_g", 99, &truncated_tags).unwrap_err();
    let corrupt_chain = format!("{corrupt_err:#}");
    assert!(
        corrupt_chain.contains("reading the verified rank-0 speculative graph corrupt_g")
            && corrupt_chain.contains("trailing bytes"),
        "parse error must precede declared count & catalog OOB: {corrupt_chain}"
    );

    //    (b) Declared record-count mismatch fails BEFORE OOB catalog.
    let count_err =
        spec_sampler_from_blob(&raw_bytes(&[pair[1]]), "count_g", 99, &truncated_tags).unwrap_err();
    let count_msg = format!("{count_err:#}");
    assert!(
        count_msg.contains("has 1 record(s) but its signed row declares 99"),
        "record-count mismatch must precede catalog OOB: {count_msg}"
    );

    //    (c) Out-of-range catalog fails with the exact row index & count.
    let oob_err =
        spec_sampler_from_blob(&raw_bytes(&[pair[1]]), "oob_g", 1, &truncated_tags).unwrap_err();
    let oob_chain = format!("{oob_err:#}");
    assert!(
        oob_chain.contains("resolving the verified rank-0 frame oob_g against its catalogue")
            && oob_chain.contains(
                "kernel catalogue index 8201 is outside the verified rank catalogue (8201 rows)"
            ),
        "unexpected OOB error: {oob_chain}"
    );

    // 5. Parallel batch scan preserves exact input order across mixed Ok/Err slots.
    let batch = vec![
        ("g0", 3u64, Ok(combined_blob.clone())),
        ("g1", 2u64, Ok(pair_blob.clone())),
        (
            "g2",
            1u64,
            Err(ember_core::Error::Graph("missing blob".into())),
        ),
        ("g3", 3u64, Ok(combined_blob.clone())),
        ("g4", 1u64, Ok(single_tile_blob.clone())),
    ];
    let results = scan_spec_sampler_blobs_parallel(batch, &cutoff_tags);
    assert_eq!(results.len(), 5);
    assert_eq!(
        results[0].as_ref().unwrap(),
        &SpecSampler::VocabularyFiltered
    );
    assert_eq!(
        results[1].as_ref().unwrap(),
        &SpecSampler::VocabularyUnfiltered
    );
    assert!(format!("{:#}", results[2].as_ref().unwrap_err()).contains("missing blob"));
    assert_eq!(
        results[3].as_ref().unwrap(),
        &SpecSampler::VocabularyFiltered
    );
    assert_eq!(results[4].as_ref().unwrap(), &SpecSampler::GatheredLogits);
}

#[test]
fn classify_sampler_batched_preserves_short_circuit_chunks_and_error_precedence() {
    use SpecSampler::{GatheredLogits, VocabularyFiltered, VocabularyUnfiltered};

    let names = [
        "speculative1x1",
        "speculative2x1",
        "speculative4x1",
        "speculative8x1",
        "speculative16x1",
        PACKED_ONE,
    ];
    let catalog = packed_device_catalog(&names);

    // 1. Primary frame unfiltered -> single 1-graph batch, never touches remaining rungs.
    let mut batches: Vec<Vec<String>> = Vec::new();
    let res = catalog
        .classify_sampler_batched(2, |chunk| {
            batches.push(chunk.iter().map(|s| (*s).to_string()).collect());
            Ok(chunk.iter().map(|_| Ok(VocabularyUnfiltered)).collect())
        })
        .unwrap();
    assert_eq!(res, VocabularyUnfiltered);
    assert_eq!(batches, vec![vec![PACKED_ONE.to_string()]]);

    // 2. All filtered -> inspects first alone, then remaining 5 in chunks [2, 2, 1].
    batches.clear();
    let res = catalog
        .classify_sampler_batched(2, |chunk| {
            batches.push(chunk.iter().map(|s| (*s).to_string()).collect());
            Ok(chunk.iter().map(|_| Ok(VocabularyFiltered)).collect())
        })
        .unwrap();
    assert_eq!(res, VocabularyFiltered);
    assert_eq!(
        batches.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![1, 2, 2, 1]
    );

    // 3. Mismatch at slot 0 of chunk 1 suppresses an error at slot 1 of the same chunk
    //    and skips chunk 2 completely (exact sequential `classify_sampler` parity).
    batches.clear();
    let res = catalog
        .classify_sampler_batched(2, |chunk| {
            batches.push(chunk.iter().map(|s| (*s).to_string()).collect());
            Ok(chunk
                .iter()
                .map(|&name| match name {
                    PACKED_ONE => Ok(VocabularyFiltered),
                    "speculative1x1" => Ok(GatheredLogits),
                    "speculative2x1" => Err(anyhow::anyhow!("must be suppressed by early exit")),
                    _ => panic!("later chunk should never be requested"),
                })
                .collect())
        })
        .unwrap();
    assert_eq!(res, VocabularyUnfiltered);
    assert_eq!(batches.len(), 2);

    // 4. Lowest-index error wins when multiple slots in the same chunk fail.
    let err = catalog
        .classify_sampler_batched(3, |chunk| {
            Ok(chunk
                .iter()
                .map(|&name| match name {
                    PACKED_ONE => Ok(VocabularyFiltered),
                    "speculative1x1" => Ok(VocabularyFiltered),
                    "speculative2x1" => Err(anyhow::anyhow!("first failure")),
                    "speculative4x1" => Err(anyhow::anyhow!("second failure")),
                    _ => Ok(VocabularyFiltered),
                })
                .collect())
        })
        .unwrap_err();
    assert_eq!(err.to_string(), "first failure");
}
