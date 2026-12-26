use super::*;

fn dsml_format(sep: &str) -> NativeToolFormat {
    NativeToolFormat::Dsml {
        tag_separator: sep.to_owned(),
    }
}

#[test]
fn dsml_held_parameter_header_keeps_quoted_and_recovery_closes_distinct() {
    let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
    parser
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter")
        .unwrap();
    // The first `>` is quoted. The opening tag has no `>` of its own,
    // so only the provenance-matched parameter close can end the header.
    for piece in [" name=\"p", ">q\"", " string=\"true\"", "value</"] {
        assert!(parser.feed_kind(piece, false).unwrap().is_empty());
    }
    assert!(parser.feed_kind("｜DSML｜", true).unwrap().is_empty());
    parser.feed_kind(" parameter>", false).unwrap();
    parser.feed("</｜DSML｜ invoke></｜DSML｜ calls>").unwrap();
    let out = parser.finish().unwrap();
    assert_eq!(out.calls[0].arguments, r#"{"p>q": "value"}"#);
}

#[test]
fn dsml_short_publication_keeps_pending_body_and_scalar_boundaries() {
    let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
    let opener = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
                  <｜DSML｜ parameter name=\"cmd\" string=\"true\">";
    // A non-coalesced feed holds a partial body. The next short feed
    // must include it, not bypass it on the strength of its own length.
    parser.feed(&format!("{opener}held")).unwrap();
    let fragments = |events: Vec<NativeEvent>| {
        events
            .into_iter()
            .map(|event| match event {
                NativeEvent::ToolArguments { delta, .. } => delta,
                other => panic!("unexpected {other:?}"),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        fragments(parser.feed_coalesced("\né").unwrap()),
        ["held\\né"]
    );
    let at_cap = "é".repeat(STRING_FRAGMENT_CHARS / 2);
    assert_eq!(fragments(parser.feed_coalesced(&at_cap).unwrap()), [at_cap]);
    let over = "🙂".repeat(STRING_FRAGMENT_CHARS + 1);
    assert_eq!(
        fragments(parser.feed_coalesced(&over).unwrap()),
        ["🙂".repeat(STRING_FRAGMENT_CHARS), "🙂".into()]
    );
}

#[test]
fn dsml_argument_events_preserve_escaped_keys_and_typed_value_boundaries() {
    let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
    let events = parser
        .feed_coalesced(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
             <｜DSML｜ parameter name='a\"\\é' string=\"true\">x</｜DSML｜ parameter>\
             <｜DSML｜ parameter name=\"n\" string=\"false\">[1, 2]</｜DSML｜ parameter>\
             </｜DSML｜ invoke></｜DSML｜ calls>",
        )
        .unwrap();
    let deltas: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            NativeEvent::ToolArguments { index: 0, delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        deltas,
        [
            "{",
            "\"a\\\"\\\\é\": ",
            "\"",
            "x",
            "\"",
            ", \"n\": ",
            "[1,2]",
            "}"
        ]
    );
    assert_eq!(parser.finish().unwrap().calls[0].arguments, deltas.concat());
}

#[test]
fn recycled_dsml_publication_keeps_fragments_and_pending_bytes_separate() {
    let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
    let mut events = parser
        .feed_coalesced(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
         <｜DSML｜ parameter name=\"cmd\" string=\"true\">abcdefgh",
        )
        .unwrap();
    let Some(NativeEvent::ToolArguments { delta, .. }) = events.last() else {
        panic!("missing first string fragment");
    };
    let storage = delta.as_ptr();
    parser.recycle_publication(&mut events);
    assert!(events.is_empty());
    parser.feed_coalesced_into("\"\n", &mut events).unwrap();
    let [NativeEvent::ToolArguments { delta, .. }] = events.as_slice() else {
        panic!("expected one escaped string fragment");
    };
    assert_eq!(delta, "\\\"\\n");
    assert_eq!(delta.as_ptr(), storage);
    parser.recycle_publication(&mut events);
    // A non-coalesced feed now uses the body as a real (nonempty)
    // partial fragment. Recycling must never overwrite such text.
    parser.feed("held").unwrap();
    parser.feed_coalesced_into("é", &mut events).unwrap();
    assert!(matches!(&events[..], [NativeEvent::ToolArguments { delta, .. }] if delta == "heldé"));
    parser.recycle_publication(&mut events);
    parser
        .feed_coalesced_into(
            "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            &mut events,
        )
        .unwrap();
    assert_eq!(
        parser.finish().unwrap().calls[0].arguments,
        "{\"cmd\": \"abcdefgh\\\"\\nheldé\"}"
    );
}

#[test]
fn escape_json_string_body_matches_serde_json_across_ascii_and_unicode() {
    for b in 0u8..=0x7f {
        let s = (b as char).to_string();
        let quoted = serde_json::to_string(&s).unwrap();
        let want = &quoted[1..quoted.len() - 1];
        assert_eq!(escape_json_string_body(&s), want, "byte {b:#04x}");
        assert_eq!(json_string_body_len(&s), want.len(), "len byte {b:#04x}");
    }
    let mixed = "line1\n\t\"quote\"\\slash\x00\x08\x0c\x1f｜DSML｜\u{2028}\u{2029}🦀";
    let quoted = serde_json::to_string(mixed).unwrap();
    let want = &quoted[1..quoted.len() - 1];
    assert_eq!(escape_json_string_body(mixed), want);
    assert_eq!(json_string_body_len(mixed), want.len());
}

#[test]
fn parse_native_matches_streaming_feed_including_bounds() {
    let mut text = String::from("<think>plan <x> & \"y\"</think>\n\nHello <world>!\n");
    text.push_str("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n");
    text.push_str("<｜DSML｜ parameter name=\"code\" string=\"true\">");
    for i in 0..80 {
        text.push_str(&format!("if a < b && c != \"{i}\" {{ ok(); }}\n"));
    }
    text.push_str("</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");

    let make_cfg = |limit: Option<usize>| {
        let mut cfg = ParserConfig::new(dsml_format(" "));
        cfg.declared_tools = Some(vec!["lookup".to_owned()]);
        cfg.max_call_bytes = limit;
        cfg
    };

    let buffered = parse_native(make_cfg(None), &text).unwrap();
    let mut streamed = NativeParser::new(make_cfg(None));
    let mut events = Vec::new();
    for ch in text.chars() {
        let mut buf = [0u8; 4];
        events.extend(streamed.feed(ch.encode_utf8(&mut buf)).unwrap());
    }
    let (tail, streamed_out) = streamed.finish_with_events().unwrap();
    events.extend(tail);
    assert_eq!(buffered, streamed_out);
    assert!(!events.is_empty());

    let buf_err = parse_native(make_cfg(Some(128)), &text).unwrap_err();
    let mut p = NativeParser::new(make_cfg(Some(128)));
    let stream_err = p.feed(&text).unwrap_err();
    assert_eq!(buf_err, stream_err);
}

#[test]
fn find_marker_and_safe_prefix_len_handle_lt_runs_and_provenance() {
    let mut s = "x < y < z ".repeat(30);
    s.push_str("<｜DSML｜ calls>");
    let kinds = vec![Provenance::Either; s.len()];
    let hit = find_marker(&s, &kinds, DSML_TEXT_MARKERS).unwrap();
    assert_eq!(hit.0, 300);
    assert_eq!(hit.1, "<｜DSML｜ calls>".len());

    let fake = "<｜DSML｜ calls> plain ";
    let real = "<｜DSML｜ calls>";
    let combined = format!("{fake}{real}");
    let mut prov = vec![Provenance::Plain; combined.len()];
    let dsml_at = fake.len() + 1;
    for slot in &mut prov[dsml_at..dsml_at + DSML_TOKEN.len()] {
        *slot = Provenance::Added;
    }
    let hit = find_marker(&combined, &prov, DSML_TEXT_MARKERS).unwrap();
    assert_eq!(hit.0, fake.len());

    let tail = format!("{}<<｜DSML", "abc < def ".repeat(40));
    let kinds = vec![Provenance::Either; tail.len()];
    let safe = safe_prefix_len(&tail, &kinds, DSML_TEXT_MARKERS);
    assert_eq!(&tail[safe..], "<｜DSML");
}

#[test]
fn marker_provenance_checks_every_scalar_of_partial_and_complete_tags() {
    use Provenance::{Added, Either, Plain};
    for (marker, special) in [
        ("<tool_call>", 0..0),
        ("<think>", 0..7),
        ("</think>", 0..8),
        ("<｜DSML｜ invoke", 1..1 + DSML_TOKEN.len()),
        ("</｜DSML｜ parameter>", 2..2 + DSML_TOKEN.len()),
    ] {
        for (at, ch) in marker.char_indices() {
            for kind in [Plain, Added, Either] {
                let mut kinds = vec![Either; marker.len()];
                kinds[at..at + ch.len_utf8()].fill(kind);
                let fits = kind == Either || (kind == Added) == special.contains(&at);
                assert_eq!(marker_matches(&kinds, 0, marker), fits, "{marker}@{at}");
                for (end, _) in marker.char_indices() {
                    assert_eq!(
                        partial_marker_fits(&kinds[..end], &marker[..end], 0, marker),
                        end <= at || fits,
                        "{marker}@{at} prefix={end}"
                    );
                }
            }
        }
    }
}

#[test]
fn buf_cursor_and_single_pass_markers_match_streaming_on_large_payloads() {
    // Large DSML call (> 4 KiB to exercise BufCursor compaction, single-pass
    // find_either_marker, and bounded find_marker_up_to in step_dsml_invoke).
    let mut dsml = String::from("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"batch\">\n");
    for i in 0..160usize {
        dsml.push_str(&format!(
            "<｜DSML｜ parameter name=\"k{i}\" string=\"true\">seg {i}: a < b && c > d \"q\"</｜DSML｜ parameter>\n"
        ));
    }
    dsml.push_str("</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    assert!(dsml.len() > 8192);

    let mut cfg = ParserConfig::new(dsml_format(" "));
    cfg.declared_tools = Some(vec!["batch".to_owned()]);
    let whole = parse_native(cfg.clone(), &dsml).expect("whole dsml");
    let mut streamed = NativeParser::new(cfg);
    let mut idx = 0usize;
    while idx < dsml.len() {
        let mut end = (idx + 7).min(dsml.len());
        while end < dsml.len() && !dsml.is_char_boundary(end) {
            end += 1;
        }
        streamed.feed(&dsml[idx..end]).expect("chunk dsml");
        idx = end;
    }
    let chunked = streamed.finish().expect("finish dsml");
    assert_eq!(whole, chunked);

    // Large QwenCoder call (> 4 KiB) verifying BufCursor parity.
    let mut qwen = String::from("<tool_call>\n<function=lookup>\n");
    for i in 0..160usize {
        qwen.push_str(&format!(
            "<parameter=p{i}>val_{i}_0123456789_abcdefghij</parameter>\n"
        ));
    }
    qwen.push_str("</function>\n</tool_call>");
    assert!(qwen.len() > 8192);

    let mut qcfg = ParserConfig::new(NativeToolFormat::QwenCoder {
        wrapping_newlines: true,
        terminal_markers: vec!["<tool_call>".to_owned()],
    });
    qcfg.declared_tools = Some(vec!["lookup".to_owned()]);
    let q_whole = parse_native(qcfg.clone(), &qwen).expect("whole qwen");
    let mut q_streamed = NativeParser::new(qcfg);
    for chunk in qwen.as_bytes().chunks(11) {
        q_streamed
            .feed(std::str::from_utf8(chunk).expect("ascii"))
            .expect("chunk qwen");
    }
    assert_eq!(q_whole, q_streamed.finish().expect("finish qwen"));
}

#[test]
fn find_either_marker_and_find_marker_up_to_preserve_tie_breaking_and_bounds() {
    let s = "012<ab>78<abc>def";
    let kinds = vec![Provenance::Either; s.len()];
    // Exact tie at offset 3: `first` wins (`left.0 <= right.0`), choosing longest in `first`.
    assert_eq!(
        find_either_marker(s, &kinds, &["<a", "<ab>"], &["<ab>"]),
        Some((3, 4, true))
    );
    // `second` earlier than `first`: `second` wins.
    assert_eq!(
        find_either_marker(s, &kinds, &["<abc>"], &["<ab>"]),
        Some((3, 4, false))
    );
    // Empty lists.
    assert_eq!(
        find_either_marker(s, &kinds, &[], &["<abc>"]),
        Some((9, 5, false))
    );
    assert_eq!(
        find_either_marker(s, &kinds, &["<abc>"], &[]),
        Some((9, 5, true))
    );
    // Bounded search: exact max_start boundary includes 9, excludes at 8.
    assert_eq!(find_marker_up_to(s, &kinds, &["<abc>"], 8), None);
    assert_eq!(find_marker_up_to(s, &kinds, &["<abc>"], 9), Some((9, 5, 0)));
    // Non-'<' fallback respects tie-breaking and earliest match.
    let plain = "xx alphabet beta";
    let pkinds = vec![Provenance::Either; plain.len()];
    assert_eq!(
        find_either_marker(plain, &pkinds, &["alpha", "alphabet"], &["alpha"]),
        Some((3, 8, true))
    );
    assert_eq!(
        find_either_marker(plain, &pkinds, &["beta"], &["alpha"]),
        Some((3, 5, false))
    );
    assert_eq!(find_marker_up_to(plain, &pkinds, &["beta"], 11), None);
    assert_eq!(
        find_marker_up_to(plain, &pkinds, &["beta"], 12),
        Some((12, 4, 0))
    );
}

#[test]
fn lazy_decode_and_in_place_coerce_match_reference_across_edge_cases() {
    fn ref_decode(types: SchemaTypes, raw: &str) -> Value {
        let parsed = serde_json::from_str::<Value>(raw).ok();
        if types.has(SchemaTypes::NULL) && raw.eq_ignore_ascii_case("null") {
            return Value::Null;
        }
        if types.has(SchemaTypes::INTEGER) {
            if let Some(value) = json_integer(raw) {
                return value;
            }
        }
        if types.has(SchemaTypes::NUMBER) {
            if let Some(value) = parsed
                .as_ref()
                .filter(|value| value.is_number())
                .cloned()
                .or_else(|| json_integer(raw))
                .or_else(|| json_real(raw))
            {
                return value;
            }
        }
        if types.has(SchemaTypes::BOOLEAN) {
            if let Some(value) = json_boolean(raw) {
                return value;
            }
        }
        if types.has(SchemaTypes::OBJECT) || types.has(SchemaTypes::ARRAY) {
            if let Some(value) = parsed.clone() {
                return value;
            }
        }
        if types.has(SchemaTypes::STRING) {
            return Value::String(raw.to_owned());
        }
        parsed.unwrap_or_else(|| Value::String(raw.to_owned()))
    }

    fn ref_coerce(node: &Value, raw: &str) -> Value {
        let ps = ParameterSchema { node };
        let mut value = ref_decode(ps.types(), raw);
        if let Value::Object(fields) = &mut value {
            if let Some(properties) = node.get("properties").and_then(Value::as_object) {
                for (key, field) in fields.iter_mut() {
                    let Some(child) = properties.get(key) else {
                        continue;
                    };
                    let text = match &*field {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    *field = ref_coerce(child, &text);
                }
            }
        } else if let Value::Array(items) = &mut value {
            if let Some(child) = node.get("items").filter(|n| n.is_object()) {
                for item in items.iter_mut() {
                    let text = match &*item {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    *item = ref_coerce(child, &text);
                }
            }
        }
        value
    }

    let schemas = [
        serde_json::json!({"type": "string"}),
        serde_json::json!({"type": "integer"}),
        serde_json::json!({"type": "number"}),
        serde_json::json!({"type": "boolean"}),
        serde_json::json!({"type": "null"}),
        serde_json::json!({"type": ["null", "string"]}),
        serde_json::json!({"type": ["integer", "string"]}),
        serde_json::json!({"type": ["number", "string"]}),
        serde_json::json!({"type": ["boolean", "string"]}),
        serde_json::json!({"type": ["object", "string"]}),
        serde_json::json!({}),
    ];
    let inputs = [
        "null",
        "NULL",
        "true",
        "FALSE",
        "0",
        "1",
        "-42",
        " 3.25 ",
        "1.5",
        "18446744073709551615",
        "{\"k\":\"v\",\"n\":1}",
        "[1,2,3]",
        "plain text",
        "1e999",
    ];
    for schema in &schemas {
        let ps = ParameterSchema { node: schema };
        for raw in inputs {
            assert_eq!(
                ps.coerce(raw),
                ref_coerce(schema, raw),
                "schema={schema} raw={raw:?}"
            );
        }
    }

    let nested_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "str_from_null": {"type": "string"},
            "str_from_bool": {"type": "string"},
            "str_from_num": {"type": "string"},
            "str_from_obj": {"type": "string"},
            "str_from_arr": {"type": "string"},
            "bool_from_one": {"type": "boolean"},
            "bool_from_zero": {"type": "boolean"},
            "int_from_float": {"type": ["integer", "string"]},
            "null_or_str_null": {"type": ["null", "string"]},
            "null_or_str_text": {"type": ["null", "string"]},
            "untyped": {},
            "deep": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tag": {"type": "string"},
                                "flag": {"type": "boolean"},
                                "count": {"type": "integer"},
                                "weight": {"type": "number"}
                            }
                        }
                    }
                }
            }
        }
    });
    let raw_nested = serde_json::json!({
        "str_from_null": null,
        "str_from_bool": true,
        "str_from_num": 42,
        "str_from_obj": {"a": 1},
        "str_from_arr": [1, 2],
        "bool_from_one": 1,
        "bool_from_zero": 0,
        "int_from_float": 1.5,
        "null_or_str_null": "null",
        "null_or_str_text": "keep",
        "untyped": {"x": null},
        "deep": {
            "items": [
                {"tag": null, "flag": 1, "count": "7", "weight": 0.5},
                {"tag": "ok", "flag": false, "count": 9, "weight": "2.25"}
            ]
        }
    })
    .to_string();
    assert_eq!(
        ParameterSchema {
            node: &nested_schema
        }
        .coerce(&raw_nested),
        ref_coerce(&nested_schema, &raw_nested)
    );
}

#[test]
fn mask_arguments_len_matches_dsml_and_compact_serializers_for_all_value_kinds() {
    let mut real = Map::new();
    let dsml = NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    };
    let qwen = NativeToolFormat::QwenCoder {
        wrapping_newlines: true,
        terminal_markers: Vec::new(),
    };
    assert_eq!(
        mask_arguments_len(&dsml, &real),
        dsml_arguments(&real, 0).len()
    );
    assert_eq!(
        mask_arguments_len(&qwen, &real),
        serde_json::to_string(&real).unwrap().len()
    );

    let entries: [(&str, Value); 8] = [
        ("plain", Value::String("hello world".into())),
        (
            "esc\"key\\k\n",
            Value::String("a\"b\\c\n\t\r\x08\x0c\x01日本語".into()),
        ),
        ("n", Value::Null),
        ("t", Value::Bool(true)),
        ("f", Value::Bool(false)),
        ("num", serde_json::json!(-42.5)),
        ("arr", serde_json::json!([1, "two", {"k": true}, null])),
        ("obj", serde_json::json!({"nested": [10, 20], "s": "x\"y"})),
    ];
    let mut mask_map = Map::new();
    for (k, v) in entries {
        mask_map.insert(
            k.to_owned(),
            Value::Number((json_value_len(&v) as u64).into()),
        );
        real.insert(k.to_owned(), v);
        assert_eq!(
            mask_arguments_len(&dsml, &mask_map),
            dsml_arguments(&real, 0).len(),
            "DSML length mismatch after key {k:?}"
        );
        assert_eq!(
            mask_arguments_len(&qwen, &mask_map),
            serde_json::to_string(&real).unwrap().len(),
            "compact length mismatch after key {k:?}"
        );
    }
}

#[test]
fn mask_only_parser_and_trial_clone_match_full_parser_every_transition_and_bound() {
    let mut schemas = Map::new();
    schemas.insert(
        "write_file".to_owned(),
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "meta": {"type": "object"},
                "mixed": {"type": ["object", "string"]}
            }
        }),
    );
    let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    cfg.starts_in_reasoning = true;
    cfg.declared_tools = Some(vec!["write_file".to_owned()]);
    cfg.schemas = Some(Arc::new(schemas));
    cfg.max_call_bytes = Some(256 * 1024);
    cfg.max_arguments_bytes = 256 * 1024;
    let cfg = Arc::new(cfg);

    let big_reasoning = "reasoning trace line with symbols <> and utf8 日本語\n".repeat(160);
    let big_prose = "explanatory prose paragraph before calls.\n".repeat(120);
    let big_code = "fn sample() { println!(\"hi\\n\\t\x01日本語\"); }\n".repeat(200);
    let chunks: Vec<(&str, bool)> = vec![
        (&big_reasoning, false),
        ("</think>", true),
        (&big_prose, false),
        ("<", false),
        ("｜DSML｜", true),
        ("function_calls>\n<", false),
        ("｜DSML｜", true),
        ("invoke name=\"write_file\">\n<", false),
        ("｜DSML｜", true),
        (
            "parameter name=\"path\" string=\"true\">src/lib.rs</",
            false,
        ),
        ("｜DSML｜", true),
        ("parameter>\n<", false),
        ("｜DSML｜", true),
        ("parameter name=\"content\" string=\"true\">", false),
        (&big_code[..4096], false),
        (&big_code[4096..], false),
        ("</", false),
        ("｜DSML｜", true),
        ("parameter>\n<", false),
        ("｜DSML｜", true),
        (
            "parameter name=\"meta\" string=\"false\">{\"lines\": 200, \"ok\": true}</",
            false,
        ),
        ("｜DSML｜", true),
        ("parameter>\n<", false),
        ("｜DSML｜", true),
        (
            "parameter name=\"mixed\" string=\"true\">\"quoted\"</",
            false,
        ),
        ("｜DSML｜", true),
        ("parameter>\n</", false),
        ("｜DSML｜", true),
        ("invoke>\n<", false),
        ("｜DSML｜", true),
        ("invoke name=\"write_file\">\n<", false),
        ("｜DSML｜", true),
        (
            "parameter name=\"path\" string=\"true\">src/main.rs</",
            false,
        ),
        ("｜DSML｜", true),
        ("parameter>\n</", false),
        ("｜DSML｜", true),
        ("invoke>\n</", false),
        ("｜DSML｜", true),
        ("function_calls>", false),
    ];

    let mut full = NativeParser::new(Arc::clone(&cfg));
    full.emit_mode = EmitMode::Discard;
    let mut mask = NativeParser::new_mask_only(Arc::clone(&cfg));

    for (step, &(piece, added)) in chunks.iter().enumerate() {
        let r_full = full.feed_kind(piece, added);
        let r_mask = mask.feed_kind(piece, added);
        assert_eq!(r_full.is_ok(), r_mask.is_ok(), "step {step}");
        assert_eq!(full.mode, mask.mode, "mode mismatch at step {step}");
        assert_eq!(
            full.dsml_frame_open(),
            mask.dsml_frame_open(),
            "step {step}"
        );
        assert_eq!(
            full.has_unfinished_call(),
            mask.has_unfinished_call(),
            "step {step}"
        );
        assert_eq!(
            full.raw_len(),
            mask.raw_len(),
            "raw_len mismatch at step {step}"
        );
        assert!(
            mask.content.is_empty(),
            "mask_only must never retain content"
        );
        assert!(
            mask.reasoning.is_empty(),
            "mask_only must never retain reasoning"
        );
        assert!(
            mask.calls.len() <= 2,
            "mask_only must collapse closed calls"
        );

        if let (Some(fc), Some(mc)) = (full.calls.last(), mask.calls.last()) {
            assert_eq!(fc.ended, mc.ended, "ended mismatch at step {step}");
            if fc.ended {
                assert!(
                    fc.args.is_empty(),
                    "ended call retained args at step {step}"
                );
            } else {
                assert_eq!(fc.streamed, mc.streamed, "streamed mismatch at step {step}");
                assert_eq!(
                    fc.args.keys().collect::<Vec<_>>(),
                    mc.args.keys().collect::<Vec<_>>(),
                    "args keys mismatch at step {step}"
                );
            }
        }
        if mask.value_output.as_ref().is_some_and(|out| out.elide_raw) {
            assert!(
                mask.raw.is_empty(),
                "elided string raw must stay empty at step {step}"
            );
        }

        // Fork trial clones from BOTH full and mask parsers and verify
        // identical grammar/bound behavior across the remaining suffix.
        let mut trial_full = full.clone_for_mask_trial();
        let mut trial_mask = mask.clone_for_mask_trial();
        assert!(trial_full.content.is_empty() && trial_full.reasoning.is_empty());
        assert!(trial_full.calls.len() <= 1);
        if trial_full
            .value_output
            .as_ref()
            .is_some_and(|out| out.elide_raw)
        {
            assert!(trial_full.raw.is_empty());
        }
        let mut ref_clone = full.clone();
        for &(tail_piece, tail_added) in &chunks[step + 1..] {
            let a = ref_clone.feed_kind(tail_piece, tail_added);
            let b = trial_full.feed_kind(tail_piece, tail_added);
            let c = trial_mask.feed_kind(tail_piece, tail_added);
            assert_eq!(a.is_ok(), b.is_ok(), "trial_full diverged from step {step}");
            assert_eq!(a.is_ok(), c.is_ok(), "trial_mask diverged from step {step}");
            assert_eq!(ref_clone.dsml_frame_open(), trial_full.dsml_frame_open());
            assert_eq!(ref_clone.dsml_frame_open(), trial_mask.dsml_frame_open());
        }
    }
}

#[test]
fn mask_close_charges_the_final_object_after_a_dsml_key_overwrite() {
    let text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">\
        <｜DSML｜ parameter name=\"x\" string=\"true\">first</｜DSML｜ parameter>\
        <｜DSML｜ parameter name=\"x\" string=\"true\">b</｜DSML｜ parameter>\
        </｜DSML｜ invoke></｜DSML｜ calls>";
    let bytes = r#"{"x": "b"}"#.len();
    for (limit, accepted) in [(bytes, true), (bytes - 1, false)] {
        let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.reject_duplicate_parameters = false;
        cfg.max_arguments_bytes = limit;
        let mut full = NativeParser::new(cfg.clone());
        let mut mask = NativeParser::new_mask_only(cfg);
        assert_eq!(full.feed(text).is_ok(), accepted);
        assert_eq!(mask.feed(text).is_ok(), accepted);
    }
}

#[test]
fn mask_only_enforces_exact_max_arguments_bytes_and_max_call_bytes_boundaries() {
    let make_cfg = |max_args: usize, max_call: Option<usize>, reject_dups: bool| {
        let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.declared_tools = Some(vec!["run".to_owned()]);
        cfg.max_arguments_bytes = max_args;
        cfg.max_call_bytes = max_call;
        cfg.reject_duplicate_parameters = reject_dups;
        Arc::new(cfg)
    };

    // Payload with escaped quotes/newlines crossing 64-char fragment cadence
    // plus a second typed parameter and a duplicate-key overwrite case.
    let body = "a\"b\\c\n".repeat(15); // 90 raw bytes, 135 escaped JSON bytes
    let pieces: Vec<(&str, bool)> = vec![
        ("<", false),
        ("｜DSML｜", true),
        ("function_calls><", false),
        ("｜DSML｜", true),
        ("invoke name=\"run\"><", false),
        ("｜DSML｜", true),
        ("parameter name=\"cmd\" string=\"true\">", false),
        (&body[..30], false),
        (&body[30..70], false),
        (&body[70..], false),
        ("</", false),
        ("｜DSML｜", true),
        ("parameter><", false),
        ("｜DSML｜", true),
        ("parameter name=\"n\" string=\"false\">[1,2,3]</", false),
        ("｜DSML｜", true),
        ("parameter></", false),
        ("｜DSML｜", true),
        ("invoke></", false),
        ("｜DSML｜", true),
        ("function_calls>", false),
    ];

    // Exact serialized DSML arguments length:
    // `{"cmd": "` + 135 + `", "n": [1,2,3]}` = 9 + 135 + 15 = 159 bytes;
    // call name `"run"` is 3 bytes -> total call bytes = 162.
    for &(max_args, max_call) in &[
        (159, Some(162)),
        (158, Some(162)),
        (159, Some(161)),
        (89, None),
        (90, Some(120)),
        (200, Some(95)),
    ] {
        let cfg = make_cfg(max_args, max_call, true);
        let mut full = NativeParser::new(Arc::clone(&cfg));
        full.emit_mode = EmitMode::Discard;
        let mut mask = NativeParser::new_mask_only(Arc::clone(&cfg));
        let mut trial_from_mid = None;
        let mut full_from_mid = None;

        for (i, &(p, added)) in pieces.iter().enumerate() {
            let rf = full.feed_kind(p, added);
            let rm = mask.feed_kind(p, added);
            assert_eq!(
                rf.is_ok(),
                rm.is_ok(),
                "max_args={max_args} max_call={max_call:?} diverged at piece {i}: full={rf:?} mask={rm:?}"
            );
            if i == 8 && rf.is_ok() {
                trial_from_mid = Some(full.clone_for_mask_trial());
                full_from_mid = Some(full.clone());
            } else if let (Some(ref mut tf), Some(ref mut fm)) =
                (&mut trial_from_mid, &mut full_from_mid)
            {
                assert_eq!(
                    fm.feed_kind(p, added).is_ok(),
                    tf.feed_kind(p, added).is_ok(),
                    "mid-call trial_clone diverged at piece {i} (max_args={max_args} max_call={max_call:?})"
                );
            }
        }
    }

    // Verify allow_parallel=false discards a second call identically after
    // mask_only collapses the first closed call to its ended tombstone.
    let mut no_par = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    no_par.declared_tools = Some(vec!["run".to_owned()]);
    no_par.allow_parallel = false;
    let no_par = Arc::new(no_par);
    let two_calls = "<｜DSML｜function_calls>\
        <｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"a\" string=\"true\">1</｜DSML｜parameter></｜DSML｜invoke>\
        <｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"b\" string=\"true\">2</｜DSML｜parameter></｜DSML｜invoke>\
        </｜DSML｜function_calls>";
    let mut full = NativeParser::new(Arc::clone(&no_par));
    full.emit_mode = EmitMode::Discard;
    let mut mask = NativeParser::new_mask_only(no_par);
    full.feed(two_calls).unwrap();
    mask.feed(two_calls).unwrap();
    assert_eq!(full.mode, mask.mode);
    assert_eq!(mask.mode, Mode::Discard);
}
