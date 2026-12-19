use ember_core::tool_parser::{DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig};
use ember_core::Tokenizer;

#[test]
fn forced_invoke_header_end_checks_the_rest_of_the_token() {
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{
            ">>":0,">Ġ":1,"><":2,">":3,"'>>":4,"'>":5,"\">>":6,"\">":7,
            "invokeĠname='respond'>>":8,"invokeĠname='respond'><":9,
            "stop":10
        }}}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let parser = |forced: bool| {
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.declared_tools = Some(vec!["respond".into()]);
        config.starts_in_tool_calls = forced;
        config.require_call = forced;
        NativeParser::new(config)
    };
    let stops = &[10];
    for (prefix, bad, good) in [
        ("<｜DSML｜ invoke name='respond'", 0, 2),
        ("<｜DSML｜ invoke name='respond", 4, 5),
        ("<｜DSML｜ invoke name=\"respond", 6, 7),
        ("<｜DSML｜ ", 8, 9),
    ] {
        let mut state = parser(true);
        state.feed(prefix).unwrap();
        let mut rows = [0; 2];
        vocab
            .write_draft_masks(&state, &[], stops, &[bad], &mut rows, 1)
            .unwrap();
        assert_eq!(rows[0] & (1 << bad), 0, "{prefix}");
        assert_ne!(rows[0] & (1 << good), 0, "{prefix}");
        assert_eq!(rows[1], u32::MAX, "rejected draft has no successor");
        let feed = |id| {
            let piece = std::str::from_utf8(tok.token_bytes_slice(id).unwrap()).unwrap();
            state.clone().feed_kind(piece, false)
        };
        assert!(feed(bad).is_err());
        assert!(feed(good).is_ok());
    }

    // The same bytes after a parameter header start its value. An unknown
    // auto invoke is quoted content; it does not enter the invoke-body gap.
    for (forced, prefix) in [
        (
            true,
            "<｜DSML｜ invoke name='respond'><｜DSML｜ parameter name='x'",
        ),
        (false, "<｜DSML｜ calls><｜DSML｜ invoke name='other'"),
    ] {
        let mut state = parser(forced);
        state.feed(prefix).unwrap();
        let mut row = [u32::MAX];
        vocab.write_mask(&state, &[], stops, &mut row);
        assert_ne!(row[0] & 1, 0, "{prefix}");
        state.feed_kind(">>", false).unwrap();
    }
}

#[test]
fn invoke_header_close_resolves_pending_utf8_before_checking_attributes() {
    // Byte-BPE: Â = C2, ł = A0. Together they decode to a nonbreaking space.
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"Â":0,">":1,"ł>":2,"¡>":3,"stop":4}},
            "added_tokens":[{"id":5,"content":">\n","special":false}]}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    for forced in [true, false] {
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.declared_tools = Some(vec!["respond".into()]);
        config.starts_in_tool_calls = forced;
        config.require_call = forced;
        let mut state = NativeParser::new(config);
        if !forced {
            state
                .feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'></｜DSML｜ invoke>")
                .unwrap();
        }
        state.feed("<｜DSML｜ invoke name='respond'").unwrap();
        let publish = |ids: &[u32]| {
            let mut parser = state.clone();
            for segment in tok.decode_segments(ids).unwrap() {
                parser.feed_kind(&segment.text, segment.added)?;
            }
            parser.feed("</｜DSML｜ invoke></｜DSML｜ calls>")?;
            parser.finish()
        };
        for (candidate, clean, pending) in [
            (1, true, false),  // C2 followed by `>` emits a stray U+FFFD
            (2, false, true),  // only C2 A0 is whitespace
            (3, false, false), // C2 A1 is not whitespace
            (5, true, false),  // the added token flushes C2 as U+FFFD
        ] {
            let drafts = [0, candidate];
            let mut rows = [0; 3];
            vocab
                .write_draft_masks(&state, &[], &[4], &drafts, &mut rows, 1)
                .unwrap();
            assert_eq!(publish(&[candidate]).is_ok(), clean);
            assert_eq!(publish(&drafts).is_ok(), pending);
            assert_eq!(rows[0] & (1 << candidate) != 0, clean);
            assert_eq!(rows[1] & (1 << candidate) != 0, pending);
            assert_eq!(rows[2] & (1 << 4) == 0, pending);
        }
    }
}

#[test]
fn merged_empty_invoke_respects_the_same_requirements_as_a_separate_close() {
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"Ġname='read'></":0,"ad'>Ġ</":1,"></":2,
            ">":3,"</":4,"><":5,"invokeĠname='read'></":6,"'":7,"ad'>":8}}}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (schema, empty_ok) in [
        (
            serde_json::json!({"type":"object","required":["path"]}),
            false,
        ),
        (
            serde_json::json!({"type":"object","minProperties":1}),
            false,
        ),
        (serde_json::json!({"type":"object","required":[]}), true),
        (
            serde_json::json!({"type":"object","properties":{"x":{"required":["p"]}}}),
            true,
        ),
    ] {
        let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.starts_in_tool_calls = true;
        cfg.require_call = true;
        cfg.declared_tools = Some(vec!["read".into()]);
        cfg.schemas = Some(std::sync::Arc::new(
            [("read".into(), schema)].into_iter().collect(),
        ));
        for (held, merged) in [
            ("<｜DSML｜ ", 6),
            ("<｜DSML｜invoke", 0),
            ("<｜DSML｜invoke name='re", 1),
            ("<｜DSML｜invoke name='read'", 2),
        ] {
            let mut p = NativeParser::new(cfg.clone());
            p.feed(held).unwrap();
            let mut row = [u32::MAX];
            vocab.write_mask(&p, &[], &[], &mut row);
            assert_eq!(row[0] & (1 << merged) != 0, empty_ok, "{held}");
        }
        let mut p = NativeParser::new(cfg);
        p.feed("<｜DSML｜invoke name='read").unwrap();
        let mut rows = [0; 4];
        vocab
            .write_draft_masks(&p, &[], &[], &[7, 3, 4], &mut rows, 1)
            .unwrap();
        assert_eq!(rows[1] & (1 << 2) != 0, empty_ok);
        assert_eq!(rows[2] & (1 << 4) != 0, empty_ok);
        assert_ne!(rows[1] & (1 << 5), 0, "a parameter can still follow ><");
    }
}
