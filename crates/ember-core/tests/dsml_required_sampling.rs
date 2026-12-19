use ember_core::tokenizer::Tokenizer;
use ember_core::tool_parser::{DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig};
use serde_json::json;

fn config(schema: serde_json::Value) -> ParserConfig {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["read".into()]);
    config.schemas = Some(
        [("read".into(), schema)]
            .into_iter()
            .collect::<serde_json::Map<_, _>>()
            .into(),
    );
    config
}

fn parser(schema: serde_json::Value) -> NativeParser {
    NativeParser::new_mask_only(config(schema))
}

fn vocabulary() -> Tokenizer {
    Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{
        "<":0,"</":1,"/":2,"Ġ</":3,"Â":4,"ł</":5,"ł<":6,"Ġinvoke>":7,
        "invoke>":8,"invoke>junk":9,"invoke!":10,"inv":11,"oke>":12,"stop":13,
        "parameter":15,"Ġparameter":16,"para":17,"meter":18,"met!":19,
        "meterĠname='limit'>":20
    }},"added_tokens":[{"id":14,"content":"｜DSML｜","special":false}]}"#
            .as_bytes(),
    )
    .unwrap()
}

const READ: &str = "<｜DSML｜calls><｜DSML｜invoke name='read'>";

#[test]
fn min_properties_counts_distinct_keys_including_the_uncommitted_value() {
    let tok = vocabulary();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let schema = json!({"type":"object","minProperties":2});
    let path = "<｜DSML｜parameter name='path'>file</｜DSML｜parameter>";
    let other = "<｜DSML｜parameter name='i'>1</｜DSML｜parameter>";
    let mut empty = parser(schema.clone());
    empty.feed(READ).unwrap();
    let mut row = [u32::MAX];
    vocab.write_mask(&empty, &[], &[13], &mut row);
    assert_eq!(row[0] & (1 << 1), 0, "cannot close with no arguments");
    assert_ne!(row[0] & 1, 0, "can start a parameter");

    for (second, closes) in [("", false), (path, false), (other, true)] {
        let mut state = parser(schema.clone());
        state.feed(&format!("{READ}{path}{second}</")).unwrap();
        let mut rows = [0; 4];
        vocab
            .write_draft_masks(&state, &[], &[13], &[14, 11, 12], &mut rows, 1)
            .unwrap();
        assert_ne!(rows[1] & (1 << 10), 0, "nonstructural follower");
        assert_eq!(rows[1] & (1 << 8) != 0, closes, "whole invoke close");
        assert_eq!(rows[2] & (1 << 12) != 0, closes, "split invoke close");
        if !closes {
            assert_eq!(rows[3], u32::MAX, "unreachable bonus row");
        }
    }
}

#[test]
fn missing_key_blocks_empty_call_but_not_parameter_opener() {
    let tok = vocabulary();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut state = parser(json!({"type":"object","required":["path","i"]}));
    state.feed(READ).unwrap();
    for (drafts, keep, veto) in [
        (&[][..], 0, 1),
        (&[][..], 0, 3),
        (&[0][..], 14, 2),
        (&[4][..], 6, 5),
    ] {
        let mut rows = vec![0; drafts.len() + 1];
        vocab
            .write_draft_masks(&state, &[], &[13], drafts, &mut rows, 1)
            .unwrap();
        let last = rows.last().unwrap();
        assert_ne!(last & (1 << keep), 0);
        assert_eq!(last & (1 << veto), 0);
    }
}

#[test]
fn only_a_confirmed_invoke_close_requires_complete_keys_and_a_legal_tail() {
    let tok = vocabulary();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let required = json!({"type":"object","required":["path","i"]});
    let path = "<｜DSML｜parameter name='path'>file</｜DSML｜parameter>";
    let key = "<｜DSML｜parameter name='i'>1</｜DSML｜parameter>";
    for (before, schema, closes, allows_junk) in [
        (format!("{READ}{path}"), required.clone(), false, false),
        (format!("{READ}{path}{key}"), required.clone(), true, false),
        (format!("{READ}{key}{path}"), required, true, false),
        (
            format!("{READ}{path}"),
            json!({"type":"object"}),
            true,
            false,
        ),
        (
            format!("<｜DSML｜invoke name='read'>{path}"),
            json!({"type":"object"}),
            true,
            true,
        ),
        (
            format!("{READ}{path}"),
            json!({"type":"object", "properties":{"child":{"required":["i"]}}}),
            true,
            false,
        ),
        (
            format!("{READ}<｜DSML｜parameter name='path'>literal"),
            json!({"type":"object","required":["i"]}),
            true,
            true,
        ),
    ] {
        let mut state = parser(schema);
        state.feed(&before).unwrap();
        // Whitespace and a close prefix remain possible literal value text.
        state.feed(" \n</").unwrap();
        let mut rows = [0; 4];
        vocab
            .write_draft_masks(&state, &[], &[13], &[14, 11, 12], &mut rows, 1)
            .unwrap();
        assert_eq!(
            rows[1] & (1 << 9) != 0,
            allows_junk,
            "{before}: invoke>junk"
        );
        for id in [7, 8] {
            assert_eq!(rows[1] & (1 << id) != 0, closes, "{before}: id={id}");
        }
        assert_ne!(rows[1] & (1 << 10), 0, "literal follower");
        assert_eq!(rows[2] & (1 << 12) != 0, closes);
        if !closes {
            assert_eq!(rows[3], u32::MAX, "rejected draft has no successor");
        }
    }
}

#[test]
fn exhausted_schema_rejects_a_sibling_only_when_it_stops_being_literal() {
    let tok = vocabulary();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let closed = json!({
        "type":"object","properties":{"path":{},"i":{}},
        "required":["path","i"],"additionalProperties":false
    });
    let path = "<｜DSML｜parameter name='path'>file</｜DSML｜parameter>";
    let index = "<｜DSML｜parameter name='i'>1</｜DSML｜parameter>";
    for (extra, strict, exhausted) in [
        (json!({}), true, true),
        (json!({}), false, false),
        (json!({"additionalProperties":true}), true, false),
        (json!({"patternProperties":{"^x":{}}}), true, false),
        (json!({"$ref":"#/$defs/args"}), true, false),
        (json!({"required":["path","i","missing"]}), true, false),
        (json!({"minProperties":3}), true, false),
        (
            json!({"properties":{"path":{},"i":{},"limit":{}}}),
            true,
            false,
        ),
    ] {
        let mut schema = closed.clone();
        schema
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let mut config = config(schema);
        config.reject_duplicate_parameters = strict;
        for invoke in [READ, "<｜DSML｜invoke name='read'>"] {
            let mut state = NativeParser::new_mask_only(config.clone());
            state.feed(&format!("{invoke}{path}{index}\n<")).unwrap();
            let mut rows = [0; 4];
            vocab
                .write_draft_masks(&state, &[], &[13], &[14, 17, 18], &mut rows, 1)
                .unwrap();
            assert_ne!(
                rows[0] & (1 << 14),
                0,
                "the added marker can still be literal"
            );
            assert_ne!(rows[1] & (1 << 17), 0, "para can still diverge");
            for id in [15, 16] {
                assert_eq!(rows[1] & (1 << id) == 0, exhausted, "id {id}");
            }
            for id in [18, 20] {
                assert_eq!(rows[2] & (1 << id) == 0, exhausted, "id {id}");
            }
            assert_ne!(rows[2] & (1 << 19), 0, "paramet! stays value text");
            if exhausted {
                assert_eq!(rows[3], u32::MAX, "unreachable bonus");
            }
        }
    }
}

#[test]
fn empty_closed_schema_preserves_the_slash_in_the_invoke_gap() {
    let tok = vocabulary();
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (schema, exhausted) in [
        (json!({"type":"object","additionalProperties":false}), true),
        (
            json!({"type":"object","properties":{},"additionalProperties":false}),
            true,
        ),
        (json!({"type":"object","properties":{}}), false),
    ] {
        let mut state = parser(schema);
        state.feed(READ).unwrap();
        let mut rows = [0; 3];
        vocab
            .write_draft_masks(&state, &[], &[], &[0, 14], &mut rows, 1)
            .unwrap();
        assert_ne!(rows[1] & (1 << 2), 0);
        assert_eq!(rows[1] & (1 << 14) == 0, exhausted);
        if exhausted {
            assert_eq!(rows[2], u32::MAX);
            state.feed_kind("<", false).unwrap();
            let mut row = [1 << 14];
            vocab.write_mask(&state, &[], &[], &mut row);
            assert_eq!(row[0], 1 << 14, "upstream masked the only slash");
        }
    }
}
