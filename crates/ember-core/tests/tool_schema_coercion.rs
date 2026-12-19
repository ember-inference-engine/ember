//! The schema-guided parameter conversion is Ember's own JSON-Schema layer.
//!
//! `tool_schema_coercion.json` records the wire answers of the pre-rewrite
//! parser at upstream `c364ef52` for 22 schema shapes crossed with the scalar,
//! nested, numeric-overflow, and malformed-JSON values the model actually
//! emits. The table is a regression pin, not a model of the implementation:
//! both tests replay it through the public parser, and the second one feeds
//! each frame one `char` at a time so a streaming/buffered disagreement cannot
//! hide behind the whole-text path.

use ember_core::tool_parser::{
    parse_native, NativeEvent, NativeParser, NativeToolFormat, ParserConfig,
};
use serde_json::{json, Map, Value};
use std::path::Path;

fn config(schema: &Value) -> ParserConfig {
    let mut properties = Map::new();
    properties.insert("value".to_owned(), schema.clone());
    let mut schemas = Map::new();
    schemas.insert(
        "probe".to_owned(),
        json!({"type": "object", "properties": properties}),
    );
    let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
        wrapping_newlines: true,
        terminal_markers: vec![],
    });
    config.declared_tools = Some(vec!["probe".to_owned()]);
    config.schemas = Some(schemas.into());
    config
}

fn frame(raw: &str) -> String {
    format!(
        "<tool_call>\n<function=probe>\n<parameter=value>\n{raw}\n</parameter>\n</function>\n</tool_call>"
    )
}

fn cases() -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tool_schema_coercion.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).expect("recorded schema table is JSON")
}

fn anomaly_name(anomaly: Option<ember_core::tool_parser::NativeAnomaly>) -> Option<String> {
    anomaly.map(|anomaly| format!("{anomaly:?}"))
}

#[test]
fn recorded_schema_wire_table_is_reproduced() {
    for case in cases() {
        let schema = &case["schema"];
        let raw = case["raw"].as_str().expect("raw text");
        let expected = case["arguments"].as_str().expect("recorded arguments");
        let expected_anomaly = case["anomaly"].as_str().map(str::to_owned);
        let parsed = parse_native(config(schema), &frame(raw))
            .unwrap_or_else(|error| panic!("{schema} / {raw:?}: {error:?}"));
        assert_eq!(
            parsed.calls[0].arguments, expected,
            "{schema} / {raw:?}: arguments"
        );
        assert_eq!(
            anomaly_name(parsed.anomaly),
            expected_anomaly,
            "{schema} / {raw:?}: anomaly"
        );
    }
}

#[test]
fn recorded_schema_wire_table_streams_one_char_at_a_time() {
    for case in cases() {
        let schema = &case["schema"];
        let raw = case["raw"].as_str().expect("raw text");
        let expected = case["arguments"].as_str().expect("recorded arguments");
        let expected_anomaly = case["anomaly"].as_str().map(str::to_owned);
        let text = frame(raw);
        let mut parser = NativeParser::new(config(schema));
        let mut streamed = String::new();
        for ch in text.chars() {
            let mut buffer = [0u8; 4];
            for event in parser
                .feed(ch.encode_utf8(&mut buffer))
                .unwrap_or_else(|error| panic!("{schema} / {raw:?}: {error:?}"))
            {
                if let NativeEvent::ToolArguments { delta, .. } = event {
                    streamed.push_str(&delta);
                }
            }
        }
        let parsed = parser
            .finish()
            .unwrap_or_else(|error| panic!("{schema} / {raw:?}: {error:?}"));
        assert_eq!(streamed, expected, "{schema} / {raw:?}: argument deltas");
        assert_eq!(
            parsed.calls[0].arguments, expected,
            "{schema} / {raw:?}: buffered close"
        );
        assert_eq!(
            anomaly_name(parsed.anomaly),
            expected_anomaly,
            "{schema} / {raw:?}: anomaly"
        );
    }
}

/// A property with no declared `type` (an empty node, an `enum`-only node, or
/// `"type": []`) stays on the schema-free conversion. This is the rule that
/// keeps a production schema map from stringifying values it says nothing
/// about, and it must hold for every raw text independently of the recorded
/// cross-product above.
#[test]
fn untyped_properties_keep_the_schema_free_answer() {
    let raws = [
        "true",
        "1",
        "+1",
        "1.5",
        "1e999",
        "01",
        "null",
        "hello",
        "{\"a\":null,\"b\":\"true\"}",
        "[true,false,true]",
        " 42 ",
    ];
    for schema in [
        json!({}),
        json!({"enum": [1, "a", true, null]}),
        json!({"type": [], "enum": [true]}),
        json!({"description": "no type here"}),
    ] {
        for raw in raws {
            let framed = frame(raw);
            let typed = parse_native(config(&schema), &framed).expect("schema parse");
            let schema_free = parse_native(
                {
                    let mut free = ParserConfig::new(NativeToolFormat::QwenCoder {
                        wrapping_newlines: true,
                        terminal_markers: vec![],
                    });
                    free.declared_tools = Some(vec!["probe".to_owned()]);
                    free
                },
                &framed,
            )
            .expect("schema-free parse");
            assert_eq!(
                typed.calls[0].arguments, schema_free.calls[0].arguments,
                "{schema} / {raw:?}"
            );
            assert_eq!(
                typed.anomaly, schema_free.anomaly,
                "{schema} / {raw:?}: anomaly"
            );
        }
    }
}
