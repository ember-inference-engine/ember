//! The three C256 warm failures in the C64 ladder receipt emitted
//! `parameter name="command"` twice in one call. The reference encoder rejects
//! that frame, so the turn failed. This replays the recorded token ids against
//! the closed schemas the request declared and checks that the target mask
//! vetoes the second key before the sampler can pick it. The veto is the
//! repeated-key rule; it survives with the closed-key hook disabled, so the
//! receipt's losses are unconstrained decode on the fused package (which has no
//! tool-frame mask at all), not a rule gap
//! (`docs/1183-fused-spec-window-grammar.md`).

use ember_core::tokenizer::Tokenizer;
use ember_core::tool_parser::{NativeParser, NativeToolFormat, ParserConfig};
use serde_json::Value;
use std::fs::File;
use std::sync::Arc;

fn recipe_tokenizer() -> Tokenizer {
    let file = File::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/deepseek-recipe/tokenizer.json.zst"
    ))
    .unwrap();
    Tokenizer::from_json(&zstd::decode_all(file).unwrap()).unwrap()
}

#[test]
fn the_recorded_duplicate_command_key_is_vetoed_by_the_target_mask() {
    let tok = recipe_tokenizer();
    let fixture: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/dp4ep4-c64-c256-warm-failures.json"
    )))
    .unwrap();
    let tools = fixture["tools"].as_object().unwrap();
    let mut schemas = serde_json::Map::new();
    for (name, parameters) in tools {
        schemas.insert(name.clone(), parameters.clone());
    }
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(tools.keys().cloned().collect());
    config.schemas = Some(Arc::new(schemas));
    config.reject_duplicate_parameters = true;
    config.starts_in_reasoning = true;

    for record in fixture["records"].as_array().unwrap() {
        let session = record["session"].as_str().unwrap();
        let raw = record["raw_completion"].as_str().unwrap();
        let ids: Vec<u32> = record["generated_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(
            tok.decode(&ids).unwrap(),
            raw,
            "{session}: the fixture tokenizer is not the package's"
        );
        let second = raw.match_indices("parameter name=\"command\"").nth(1);
        let (second_open, _) = second.unwrap_or_else(|| panic!("{session}: no second key"));
        let mut parser = NativeParser::new(config.clone());
        let mut offset = 0usize;
        let mut veto = None;
        for &id in &ids {
            let bytes = tok.token_bytes_slice(id).unwrap();
            let added = tok.is_added(id);
            if !parser.dsml_allows_piece(bytes, added) {
                veto = Some((offset, String::from_utf8_lossy(bytes).into_owned()));
                break;
            }
            parser
                .feed_kind(&String::from_utf8_lossy(bytes), added)
                .unwrap();
            offset += bytes.len();
        }
        let (at, piece) = veto.unwrap_or_else(|| {
            panic!("{session}: the mask allowed the duplicate key at byte {second_open}")
        });
        assert!(
            at > second_open,
            "{session}: veto at {at} precedes the second key at {second_open} ({piece:?})"
        );
        let typed = &raw[second_open + "parameter name=\"".len()..at];
        assert!(
            "command".starts_with(typed),
            "{session}: veto at {at} is outside the second key ({typed:?})"
        );
    }
}
