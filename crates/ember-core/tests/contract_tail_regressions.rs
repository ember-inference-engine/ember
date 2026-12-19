//! FIX-EMBER-212-R3 standalone regressions.
//!
//! Runs unchanged against parent `b594946` and the repaired head. It covers the
//! two R2 F1 blockers (truncated/malformed known fields and tail field-order
//! independence with duplicate merge) plus the F2 official spaced DSML literal.

use ember_core::parse_model_contract;
use ember_core::tool_parser::{parse_native, NativeToolFormat, ParserConfig};

const ENV_VERSION: &[u8] = &[0x08, 0x01];
const ENV_VOCABULARY: &[u8] = &[0x10, 0x05];
const ENV_GRAPH: &[u8] = &[
    0x32, 0x0c, // field 6, a 12-byte GraphContract
    0x0a, 0x01, b'g', // name
    0x12, 0x05, 0x0a, 0x01, b'x', 0x10, 0x01, // input `x` <- Constant(1)
    0x40, 0x05, // DECODE
];
const ENV_FRONTEND: &[u8] = &[
    0x3a, 0x0a, // field 7, a 10-byte FrontendContract
    0x18, 0x01, // image_preparation 1
    0x20, 0x01, // image_layout 1
    0x30, 0x03, // position_dimensions 3
    0x3a, 0x02, b'a', b'\n', // assistant_marker
];

/// The exact official DeepSeek 4.1 spelling (`tag_separator = " "`).
const OFFICIAL_DSML_ONE: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";

fn envelope(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

fn assert_ticket_envelope(bytes: &[u8]) {
    let got = parse_model_contract(bytes).expect("model contract");
    assert_eq!(got.version, 1);
    assert_eq!(got.vocabulary, 5);
    assert_eq!(got.graphs.len(), 1, "one graph");
    assert_eq!(got.graphs[0].name, "g");
    assert_eq!(got.graphs[0].kind, 5, "DECODE");
    assert_eq!(got.graphs[0].inputs.len(), 1);
    assert_eq!(got.graphs[0].inputs[0].name, "x");
    assert_eq!(got.frontend.position_dimensions, 3);
    assert_eq!(got.frontend.assistant_marker, "a\n");
    assert_eq!(got.frontend.image_preparation, Some(1));
    assert_eq!(got.frontend.image_layout, Some(1));
}

#[test]
fn truncated_envelope_is_a_typed_refusal() {
    let complete = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
    assert_eq!(complete.len(), 30);
    // The review's exact 29-byte case (last frontend byte removed).
    assert!(
        parse_model_contract(&complete[..29]).is_none(),
        "29-byte truncated envelope must not default the frontend"
    );
    for cut in 1..ENV_FRONTEND.len() {
        assert!(
            parse_model_contract(&complete[..complete.len() - cut]).is_none(),
            "frontend truncated by {cut} byte(s) must be refused"
        );
    }
    let mut tail = b"\xfftruncated".to_vec();
    tail.extend_from_slice(&complete[..29]);
    assert!(
        parse_model_contract(&tail).is_none(),
        "the same truncation in a tail must be refused"
    );
}

#[test]
fn every_known_field_truncation_is_refused() {
    const PREFIX: &[u8] = b"\xffknown-field-tail";
    let complete = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
    let truncated: [&[u8]; 8] = [
        &[0x08, 0x80],
        &[0x10, 0x80],
        &[0x18, 0x80],
        &[0x22, 0x05, 0x08],
        &[0x2a, 0x05, 0x08],
        &[0x32, 0x05, 0x0a],
        &[0x3a, 0x05, 0x08],
        &[0x42, 0x05, 0x08],
    ];
    for trailer in truncated {
        let mut bytes = PREFIX.to_vec();
        bytes.extend_from_slice(&complete);
        bytes.extend_from_slice(trailer);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "truncated known field {trailer:02x?} must be refused"
        );
    }
    let malformed: [&[u8]; 5] = [
        &[0x22, 0x02, 0x0f, 0x01],
        &[0x2a, 0x02, 0x0f, 0x01],
        &[0x32, 0x02, 0xff, 0xff],
        &[0x3a, 0x02, 0x0f, 0x01],
        &[0x42, 0x02, 0x0f, 0x01],
    ];
    for trailer in malformed {
        let mut bytes = PREFIX.to_vec();
        bytes.extend_from_slice(&complete);
        bytes.extend_from_slice(trailer);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "malformed known field {trailer:02x?} must be refused"
        );
    }
}

#[test]
fn tail_permutations_are_field_order_independent() {
    const PREFIX: &[u8] = b"\xffpermutation-tail";
    let fields: [&[u8]; 4] = [ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND];
    let mut seen = 0;
    for a in 0..4 {
        for b in 0..4 {
            if b == a {
                continue;
            }
            for c in 0..4 {
                if c == a || c == b {
                    continue;
                }
                for d in 0..4 {
                    if d == a || d == b || d == c {
                        continue;
                    }
                    let order = [a, b, c, d];
                    let mut bytes = PREFIX.to_vec();
                    for index in order {
                        bytes.extend_from_slice(fields[index]);
                    }
                    assert_ticket_envelope(&bytes);
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(seen, 24, "all 1,2,6,7 permutations in a tail");
}

#[test]
fn duplicate_tail_frontends_merge() {
    let first = [0x3a, 0x07, 0x3a, 0x05, b'f', b'i', b'r', b's', b't'];
    let second = [0x3a, 0x02, 0x30, 0x07];
    for (label, parts) in [
        (
            "both before the run",
            envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, &second, ENV_GRAPH]),
        ),
        (
            "one on each side",
            envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, ENV_GRAPH, &second]),
        ),
    ] {
        let mut bytes = b"\xffduplicate-tail".to_vec();
        bytes.extend_from_slice(&parts);
        let got = parse_model_contract(&bytes)
            .unwrap_or_else(|| panic!("{label}: duplicate tail refused"));
        assert_eq!(got.frontend.assistant_marker, "first", "{label}");
        assert_eq!(got.frontend.position_dimensions, 7, "{label}");
        assert_eq!(got.frontend.image_preparation, None, "{label}");
    }
}

#[test]
fn official_spaced_dsml_literal_is_one_call() {
    let config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".to_owned(),
    });
    let output = parse_native(config, OFFICIAL_DSML_ONE).expect("official literal");
    assert_eq!(output.content, None, "no content fallback: {output:?}");
    assert_eq!(output.reasoning, None, "{output:?}");
    assert_eq!(output.calls.len(), 1, "{output:?}");
    assert_eq!(output.calls[0].name, "lookup");
    assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
}

// ---------------------------------------------------------------- R5 (R4 B1/B2)

const UNKNOWN_ENVELOPE_FIELD: &[u8] = &[0x7a, 0x02, 0x08, 0x01];
const TRUNCATED_FIELDS: [&[u8]; 8] = [
    &[0x08, 0x80],
    &[0x10, 0x80],
    &[0x18, 0x80],
    &[0x22, 0x05, 0x08],
    &[0x2a, 0x05, 0x08],
    &[0x32, 0x05, 0x0a],
    &[0x3a, 0x05, 0x08],
    &[0x42, 0x05, 0x08],
];
const MALFORMED_FIELDS: [&[u8]; 8] = [
    &[0x0a, 0x02, 0x0f, 0x01],
    &[0x12, 0x02, 0x0f, 0x01],
    &[0x1a, 0x02, 0x0f, 0x01],
    &[0x22, 0x02, 0x0f, 0x01],
    &[0x2a, 0x02, 0x0f, 0x01],
    &[0x32, 0x02, 0x0f, 0x01],
    &[0x3a, 0x02, 0x0f, 0x01],
    &[0x42, 0x02, 0x0f, 0x01],
];

/// R4 B1 geometry 1: a complete unknown field must not end the forward scan
/// before a truncated known field is examined. Official prost 0.14.4 on the
/// exact 26 bytes returns `BufferUnderflow`, so this must be a refusal.
#[test]
fn an_unknown_field_does_not_hide_a_truncated_field_after_it() {
    let repro = [
        0x08, 0x01, 0x10, 0x05, 0x32, 0x0c, 0x0a, 0x01, b'g', 0x12, 0x05, 0x0a, 0x01, 0x78, 0x10,
        0x01, 0x40, 0x05, 0x7a, 0x02, 0x08, 0x01, 0x3a, 0x0a, 0x18, 0x01,
    ];
    assert_eq!(repro.len(), 26);
    assert!(
        parse_model_contract(&repro).is_none(),
        "the 26-byte review repro must be refused"
    );
    for (label, bad) in TRUNCATED_FIELDS
        .iter()
        .chain(MALFORMED_FIELDS.iter())
        .enumerate()
    {
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_GRAPH,
            UNKNOWN_ENVELOPE_FIELD,
            bad,
            ENV_FRONTEND,
        ]);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "field case {label} after an unknown field must be refused"
        );
    }
}

/// R4 B1 geometry 2: a truncated or invalid field before the graph is part of
/// the envelope, never an opaque prefix. Official prost on the 19-byte repro
/// returns `BufferUnderflow`; the `3a 80` and `7f 00` variants return
/// `BufferUnderflow` and `InvalidWireType`.
#[test]
fn a_truncated_field_before_the_graph_is_not_a_prefix() {
    let repro = [
        0x3a, 0x32, 0x0c, 0x0a, 0x01, b'g', 0x12, 0x05, 0x0a, 0x01, 0x78, 0x10, 0x01, 0x40, 0x05,
        0x08, 0x01, 0x10, 0x05,
    ];
    assert_eq!(repro.len(), 19);
    assert!(
        parse_model_contract(&repro).is_none(),
        "the 19-byte review repro must be refused"
    );
    for bad in [&[0x3a, 0x80][..], &[0x7f, 0x00], &[0x00], &[0x0f]] {
        let mut bytes = bad.to_vec();
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_VERSION);
        bytes.extend_from_slice(ENV_VOCABULARY);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "pre-graph bytes {bad:02x?} cannot be an opaque prefix"
        );
    }
    for (label, bad) in TRUNCATED_FIELDS
        .iter()
        .chain(MALFORMED_FIELDS.iter())
        .enumerate()
    {
        let mut bytes = bad.to_vec();
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_VERSION);
        bytes.extend_from_slice(ENV_VOCABULARY);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "field case {label} before the graph"
        );
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            UNKNOWN_ENVELOPE_FIELD,
            bad,
            ENV_GRAPH,
        ]);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "field case {label} before the graph behind an unknown field"
        );
    }
}

/// R4 B2: a malformed byte sequence after the envelope is a file-tail suffix.
/// The R4 head refused all 24 orders because the forward scan treated the
/// suffix byte as a truncated field.
#[test]
fn an_opaque_suffix_does_not_end_the_contract() {
    let fields = [ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND];
    let mut seen = 0;
    for a in 0..4 {
        for b in 0..4 {
            if b == a {
                continue;
            }
            for c in 0..4 {
                if c == a || c == b {
                    continue;
                }
                for d in 0..4 {
                    if d == a || d == b || d == c {
                        continue;
                    }
                    let mut bytes = Vec::new();
                    for index in [a, b, c, d] {
                        bytes.extend_from_slice(fields[index]);
                    }
                    bytes.extend_from_slice(b"\xffsuffix");
                    assert_ticket_envelope(&bytes);
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(seen, 24, "all 1,2,6,7 orders with a malformed suffix");

    let mut bytes = b"\xffpermutation-tail".to_vec();
    bytes.extend_from_slice(ENV_VERSION);
    bytes.extend_from_slice(ENV_VOCABULARY);
    bytes.extend_from_slice(ENV_GRAPH);
    bytes.extend_from_slice(ENV_FRONTEND);
    bytes.extend_from_slice(b"\xffsuffix");
    assert_ticket_envelope(&bytes);

    // The R2 "invalid wire type 7 after the graph" case is a one-byte key
    // (`0f`), a field the official binding rejects; it must stay refused.
    for parts in [
        envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x0f, 0x01]]),
        envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_GRAPH,
            &[0x0f, 0x01],
            ENV_FRONTEND,
        ]),
    ] {
        assert!(
            parse_model_contract(&parts).is_none(),
            "invalid wire type 7 after the graph must be refused"
        );
    }
}

/// R4 B2: an unknown field between the graph and the frontend (and between a
/// pre-graph frontend and the graph) is skipped. Ending the span at an unknown
/// field replaced a present field 7 with its default.
#[test]
fn an_unknown_field_inside_the_tail_keeps_the_frontend() {
    for parts in [
        envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_GRAPH,
            UNKNOWN_ENVELOPE_FIELD,
            ENV_FRONTEND,
        ]),
        envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            UNKNOWN_ENVELOPE_FIELD,
            ENV_GRAPH,
        ]),
    ] {
        assert_ticket_envelope(&parts);
        let mut bytes = b"\xffunknown-tail".to_vec();
        bytes.extend_from_slice(&parts);
        assert_ticket_envelope(&bytes);
    }
}
