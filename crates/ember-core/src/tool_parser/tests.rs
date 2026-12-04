    use super::*;
    use crate::tokenizer::{DecodedSegment, Tokenizer};
    use serde_json::Value;

    /// The exact official DeepSeek 4.1 spelling (`tag_separator = " "`): the
    /// outer frame is `<｜DSML｜ calls>`, and every nested tag carries the same
    /// separator, as helios emits it and the official parser tests pin it.
    const OFFICIAL_DSML_ONE: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// Two parallel official-spelled invokes in one outer frame, with a string
    /// and a typed scalar value.
    const OFFICIAL_DSML_TWO: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"lookup\">\
        <｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// The legacy unspaced spelling of the same one-call frame.
    const LEGACY_DSML_ONE: &str = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
        <｜DSML｜parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\
        </｜DSML｜invoke></｜DSML｜tool_calls>";

    fn dsml_format(tag_separator: &str) -> NativeToolFormat {
        NativeToolFormat::Dsml {
            tag_separator: tag_separator.to_owned(),
        }
    }

    fn parse_chunks(
        config: &ParserConfig,
        chunks: &[&str],
    ) -> (Vec<NativeEvent>, Result<ParsedOutput, NativeParseError>) {
        let mut parser = NativeParser::new(config.clone());
        let mut events = Vec::new();
        for chunk in chunks {
            match parser.feed(chunk) {
                Ok(mut produced) => events.append(&mut produced),
                Err(error) => return (events, Err(error)),
            }
        }
        (events, parser.finish())
    }

    #[test]
    fn dsml_official_spaced_literal_parses_one_call() {
        let output = parse_native(ParserConfig::new(dsml_format(" ")), OFFICIAL_DSML_ONE)
            .expect("official literal");
        assert_eq!(output.content, None, "no content fallback: {output:?}");
        assert_eq!(output.reasoning, None, "{output:?}");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
    }

    /// The fleet's format-example fault: a model writing the DSML grammar in
    /// prose, with placeholders for the name, then a real call. The example is
    /// content verbatim; the real call is a call.
    #[test]
    fn an_example_frame_with_an_undeclared_name_is_text_before_real_calls() {
        const EXAMPLE: &str = "The format is:\n\n```\n\
            <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"NAME\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>\n```\n\n";
        const REAL: &str = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"lookup\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let text = format!("{EXAMPLE}{REAL}");
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".to_owned(), "compute".to_owned()]);
        let (baseline_events, baseline_result) = parse_chunks(&config, &[&text]);
        let output = baseline_result.expect("the example is text and the real call parses");
        assert_eq!(output.content.as_deref(), Some(EXAMPLE), "verbatim example");
        assert_eq!(
            output.calls,
            vec![ParsedCall {
                name: "lookup".to_owned(),
                arguments: "{\"query\": \"café\"}".to_owned(),
            }],
            "the real call is a call"
        );
        assert_eq!(output.anomaly, Some(NativeAnomaly::UndeclaredFrameAsText));

        // Every UTF-8 split must produce the same events and the same answer.
        for split in 1..text.len() {
            if !text.is_char_boundary(split) {
                continue;
            }
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result
                    .as_ref()
                    .unwrap_or_else(|error| panic!("{split}: {error:?}")),
                &output,
                "{split}: final stream"
            );
            assert_eq!(events, baseline_events, "{split}: event stream");
        }
    }

    /// The fatal shape: an example invoke that never closes, then a real
    /// call. The later outer opener starts a fresh frame instead of being
    /// swallowed by the example's text mode.
    #[test]
    fn an_unclosed_example_invoke_does_not_swallow_the_real_call() {
        let text = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"NAME\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">x\n\
            <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"lookup\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        let output = parse_native(config.clone(), text).expect("unclosed example then call");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        let content = output.content.clone().expect("the example is content");
        assert!(content.contains("name=\"NAME\""), "{content:?}");
        assert!(
            !content.contains("name=\"lookup\""),
            "the real frame is not text: {content:?}"
        );
        for split in 1..text.len() {
            if !text.is_char_boundary(split) {
                continue;
            }
            let (_, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result.unwrap_or_else(|error| panic!("{split}: {error:?}")),
                output,
                "{split}: final stream"
            );
        }
    }

    /// An outer opener written inside a string value of an undeclared example
    /// invoke is that value's text, not a fresh frame: the example invoke
    /// closes normally and the later declared invoke is still a call. This is
    /// the closed counterpart of the unclosed-example rule above; the outer
    /// open must not swallow the real call just because it appears before the
    /// example's invoke close.
    #[test]
    fn an_outer_open_inside_a_closed_example_value_does_not_end_the_example() {
        let text = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"NAME\">\n\
            <｜DSML｜ parameter name=\"q\" string=\"true\">The shape is <｜DSML｜ calls> like this</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"lookup\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
        let output = baseline_result.expect("closed example then call");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        let content = output.content.clone().expect("the example is content");
        assert!(content.contains("name=\"NAME\""), "{content:?}");
        assert!(
            content.contains("The shape is <｜DSML｜ calls> like this"),
            "the outer open inside the value is content: {content:?}"
        );
        assert!(
            !content.contains("name=\"lookup\""),
            "the real frame is not text: {content:?}"
        );
        for split in 1..text.len() {
            if !text.is_char_boundary(split) {
                continue;
            }
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result.unwrap_or_else(|error| panic!("{split}: {error:?}")),
                output,
                "{split}: final stream"
            );
            assert_eq!(events, baseline_events, "{split}: event stream");
        }
    }

    /// The example and the real call can share one outer frame: the undeclared
    /// invoke is text, the later declared invoke is a call, and the outer open
    /// is republished because it belongs to the example.
    #[test]
    fn an_undeclared_invoke_and_a_declared_invoke_in_one_frame() {
        let text = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"{tool}\">\n\
            <｜DSML｜ parameter name=\"a\" string=\"true\">b</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"lookup\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        let output = parse_native(config.clone(), text).expect("mixed frame");
        let content = output.content.clone().expect("the example is content");
        assert!(content.starts_with("<｜DSML｜ calls>"), "{content:?}");
        assert!(content.contains("name=\"{tool}\""), "{content:?}");
        assert!(content.contains("</｜DSML｜ invoke>"), "{content:?}");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.anomaly, Some(NativeAnomaly::UndeclaredFrameAsText));

        for split in 1..text.len() {
            if !text.is_char_boundary(split) {
                continue;
            }
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            let chunked = result.unwrap_or_else(|error| panic!("{split}: {error:?}"));
            assert_eq!(chunked, output, "{split}: final stream");
            let mut whole = vec![];
            let (whole_events, _) = parse_chunks(&config, &[text]);
            whole.extend(whole_events);
            assert_eq!(events, whole, "{split}: event stream");
        }
    }

    /// A complete frame naming an undeclared tool is text in every native
    /// grammar, with no call and the counter's anomaly.
    #[test]
    fn a_complete_undeclared_frame_is_text_in_every_grammar() {
        let cases = [
            (
                NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    terminal_markers: vec![],
                },
                "<tool_call>\n<function=NAME>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>NAME<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>",
            ),
            (
                NativeToolFormat::Dsml {
                    tag_separator: " ".to_owned(),
                },
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"NAME\"><｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            ),
        ];
        for (format, text) in cases {
            let mut config = ParserConfig::new(format);
            config.declared_tools = Some(vec!["lookup".to_owned()]);
            let output = parse_native(config, text).expect("an undeclared frame is text");
            assert!(output.calls.is_empty(), "{text}: {output:?}");
            assert_eq!(output.content.as_deref(), Some(text), "{text}");
            assert_eq!(
                output.anomaly,
                Some(NativeAnomaly::UndeclaredFrameAsText),
                "{text}"
            );
        }
    }

    /// A frame that names a declared tool and then breaks the grammar is still
    /// a malformed frame error; the undeclared rule must not hide it.
    #[test]
    fn a_malformed_frame_naming_a_declared_tool_is_an_error() {
        let cases = [
            (
                NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    terminal_markers: vec![],
                },
                "<tool_call>\n<function=lookup>\n<function=lookup>\n</function>\n</tool_call>",
            ),
            (
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>query</arg_key><arg_value>x</arg_key></tool_call>",
            ),
            (
                NativeToolFormat::Dsml {
                    tag_separator: " ".to_owned(),
                },
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\" name=\"compute\"></｜DSML｜ invoke></｜DSML｜ calls>",
            ),
        ];
        for (format, text) in cases {
            let mut config = ParserConfig::new(format);
            config.declared_tools = Some(vec!["lookup".to_owned()]);
            let error = parse_native(config, text).expect_err("declared malformed frame");
            assert!(
                error.message == AMBIGUOUS
                    || error.message == CONTRADICTORY
                    || error.message == INCOMPLETE,
                "{text}: {:?}",
                error.message
            );
        }
    }

    #[test]
    fn dsml_both_spellings_parse_with_either_declared_separator() {
        let expected = ParsedCall {
            name: "lookup".to_owned(),
            arguments: "{\"city\": \"東京\"}".to_owned(),
        };
        for separator in ["", " "] {
            let config = ParserConfig::new(dsml_format(separator));
            for literal in [OFFICIAL_DSML_ONE, LEGACY_DSML_ONE] {
                let output = parse_native(config.clone(), literal)
                    .unwrap_or_else(|error| panic!("{separator:?} {literal:?}: {error:?}"));
                assert_eq!(output.content, None, "{separator:?} {literal:?}");
                assert_eq!(
                    output.calls,
                    vec![expected.clone()],
                    "{separator:?} {literal:?}"
                );
            }
        }
    }

    #[test]
    fn dsml_official_literal_matches_at_every_split() {
        for separator in ["", " "] {
            let config = ParserConfig::new(dsml_format(separator));
            let (baseline_events, baseline_result) = parse_chunks(&config, &[OFFICIAL_DSML_TWO]);
            let baseline = baseline_result.expect("official literal baseline");
            assert_eq!(baseline.calls.len(), 2, "{baseline:?}");
            assert_eq!(baseline.content, None, "{baseline:?}");
            let splits = OFFICIAL_DSML_TWO
                .char_indices()
                .map(|(index, _)| index)
                .filter(|index| *index > 0)
                .chain([OFFICIAL_DSML_TWO.len()]);
            for split in splits {
                let label = format!("{separator:?} split at {split}");
                let (events, result) = parse_chunks(
                    &config,
                    &[&OFFICIAL_DSML_TWO[..split], &OFFICIAL_DSML_TWO[split..]],
                );
                assert_eq!(
                    result.as_ref().expect(&label),
                    &baseline,
                    "{label}: parsed output"
                );
                assert_eq!(events, baseline_events, "{label}: event stream");
            }
        }
    }

    #[test]
    fn dsml_official_buffered_and_incremental_arguments_agree() {
        let config = ParserConfig::new(dsml_format(" "));
        let buffered = parse_native(config.clone(), OFFICIAL_DSML_TWO).expect("buffered parse");
        assert_eq!(
            buffered
                .calls
                .iter()
                .map(|call| call.arguments.as_str())
                .collect::<Vec<_>>(),
            ["{\"city\": \"東京\"}", "{\"n\": 3}"]
        );
        let splits: Vec<usize> = OFFICIAL_DSML_TWO
            .char_indices()
            .map(|(index, _)| index)
            .skip(2)
            .step_by(5)
            .chain([OFFICIAL_DSML_TWO.len()])
            .collect();
        let mut starts = vec![0usize];
        starts.extend(splits);
        starts.dedup();
        let chunks: Vec<&str> = starts
            .windows(2)
            .map(|pair| &OFFICIAL_DSML_TWO[pair[0]..pair[1]])
            .collect();
        let (events, result) = parse_chunks(&config, &chunks);
        assert_eq!(result.expect("incremental parse"), buffered);
        let mut fragments = vec![String::new(); buffered.calls.len()];
        for event in events {
            if let NativeEvent::ToolArguments { index, delta } = event {
                fragments[index].push_str(&delta);
            }
        }
        for (index, call) in buffered.calls.iter().enumerate() {
            assert_eq!(fragments[index], call.arguments, "call {index} deltas");
        }
    }

    #[test]
    fn dsml_mixed_spellings_parse_within_one_frame() {
        let text = "<｜DSML｜ calls><｜DSML｜invoke name=\"lookup\">\
            <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\
            </｜DSML｜ invoke><｜DSML｜ invoke name=\"lookup\">\
            <｜DSML｜parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\
            </｜DSML｜invoke></｜DSML｜ calls>";
        let output =
            parse_native(ParserConfig::new(dsml_format("")), text).expect("mixed spellings");
        assert_eq!(output.content, None, "{output:?}");
        assert_eq!(output.calls.len(), 2, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
        assert_eq!(output.calls[1].arguments, "{\"n\": 3}");
    }

    #[test]
    fn dsml_official_parallel_calls_have_contiguous_indices() {
        let (events, result) =
            parse_chunks(&ParserConfig::new(dsml_format(" ")), &[OFFICIAL_DSML_TWO]);
        let output = result.expect("parallel parse");
        assert_eq!(output.content, None, "{output:?}");
        assert_eq!(output.calls.len(), 2, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[1].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");
        assert_eq!(output.calls[1].arguments, "{\"n\": 3}");
        let indices = |pick: fn(&NativeEvent) -> Option<usize>| -> Vec<usize> {
            events.iter().filter_map(pick).collect()
        };
        assert_eq!(
            indices(|event| match event {
                NativeEvent::ToolBegin { index, .. } => Some(*index),
                _ => None,
            }),
            [0, 1]
        );
        assert_eq!(
            indices(|event| match event {
                NativeEvent::ToolEnd { index } => Some(*index),
                _ => None,
            }),
            [0, 1]
        );
    }

    #[test]
    fn dsml_malformed_official_frames_fail_closed() {
        let open = "<｜DSML｜ calls>";
        let close = "</｜DSML｜ calls>";
        let invoke = "<｜DSML｜ invoke name=\"lookup\">";
        let invoke_end = "</｜DSML｜ invoke>";
        let parameter = "<｜DSML｜ parameter name=\"n\" string=\"false\">3";
        let parameter_end = "</｜DSML｜ parameter>";

        // An opener that is not structurally followed by an invoke of a
        // declared tool is text. No declared list is set,
        // so a complete invoke is a call.
        for text in [
            format!("{open}{close}"),
            format!("{open}<｜DSML｜ invoke name=\"\">{invoke_end}{close}"),
            format!("{open}<｜DSML｜ invoke name=\"lookup\""),
        ] {
            let output = parse_native(ParserConfig::new(dsml_format(" ")), &text)
                .unwrap_or_else(|error| panic!("{text:?}: {error:?}"));
            assert!(output.calls.is_empty(), "{text:?}: {output:?}");
            assert_eq!(output.content.as_deref(), Some(text.as_str()), "{text:?}");
            assert_eq!(
                output.anomaly,
                Some(NativeAnomaly::UnstructuredFrameAsText),
                "{text:?}"
            );
        }

        // Prose after the opener: the whole element is text, even when a
        // well-formed invoke appears later inside it. The frame never began.
        let text = format!("{open}oops{invoke}{invoke_end}{close}");
        let output = parse_native(ParserConfig::new(dsml_format(" ")), &text)
            .expect("prose after the opener is text");
        assert!(output.calls.is_empty(), "{output:?}");
        assert_eq!(output.content.as_deref(), Some(text.as_str()));

        // A declared call frame that then breaks the grammar is still an
        // explicit error.
        let cases = [
            (
                "invoke without its close",
                format!("{open}{invoke}{parameter}{parameter_end}{close}"),
            ),
            (
                "frame without its close",
                format!("{open}{invoke}{parameter}{parameter_end}{invoke_end}"),
            ),
            (
                "parameter without its close",
                format!("{open}{invoke}{parameter}"),
            ),
            (
                "contradictory name attributes",
                format!("{open}<｜DSML｜ invoke name=\"a\" name=\"b\">{invoke_end}{close}"),
            ),
            (
                "unclosed legacy frame",
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">".to_owned(),
            ),
        ];
        for (label, text) in cases {
            for separator in ["", " "] {
                let error = parse_native(ParserConfig::new(dsml_format(separator)), &text)
                    .expect_err(label);
                assert!(
                    matches!(error.stage, NativeStage::Emit | NativeStage::Finish),
                    "{label}: {error:?}"
                );
                assert!(!error.message.is_empty(), "{label}");
            }
        }
    }

    #[test]
    fn qwen_wrapping_newlines_can_be_disabled() {
        let text = "<tool_call>\n<function=lookup>\n<parameter=query>\ncafé 世界\n\
        </parameter>\n</function>\n</tool_call>";
        let wrapped = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            }),
            text,
        )
        .unwrap();
        assert_eq!(wrapped.calls[0].arguments, "{\"query\":\"café 世界\"}");
        let raw = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: false,
                terminal_markers: vec![],
            }),
            text,
        )
        .unwrap();
        assert_eq!(raw.calls[0].arguments, "{\"query\":\"\\ncafé 世界\\n\"}");
    }

    /// The leading and trailing wrapping newlines are independent. A value
    /// that arrives without the opening newline still loses the one before
    /// `</parameter>`, in the buffered arguments and the streamed deltas alike.
    #[test]
    fn qwen_drops_a_trailing_wrap_without_a_leading_one() {
        let config = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        });
        let text = "<tool_call>\n<function=lookup>\n<parameter=query>hello\n\
                    </parameter>\n</function>\n</tool_call>";
        let expected = r#"{"query":"hello"}"#;
        let concatenated = |events: &[NativeEvent]| {
            let mut arguments = String::new();
            for event in events {
                if let NativeEvent::ToolArguments { delta, .. } = event {
                    arguments.push_str(delta);
                }
            }
            arguments
        };
        let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
        let baseline = baseline_result.expect("buffered parse");
        assert_eq!(baseline.calls[0].arguments, expected);
        assert_eq!(concatenated(&baseline_events), expected);

        let boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        for split in boundaries
            .into_iter()
            .filter(|at| *at > 0 && *at < text.len())
        {
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            let output = result.expect("split parse");
            assert_eq!(
                output.calls[0].arguments, expected,
                "split at {split}: arguments"
            );
            assert_eq!(events, baseline_events, "split at {split}: event stream");
        }
    }

    /// Accepting RC1 integration: the tools schema declares `nullable` as
    /// `{"type":"string"}`. The model emits `null` for it inside a nested
    /// object; the official schema-guided converter returns the JSON string
    /// `"null"`, not JSON null. This regression fails on the parent parser
    /// (which JSON-decodes the nested object verbatim) and must stream the same
    /// converted arguments at every split.
    #[test]
    fn schema_guides_nested_string_typed_null_and_streams_identically() {
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "compute".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "expr": {"type": "string"},
                    "options": {
                        "type": "object",
                        "properties": {
                            "scale": {"type": "number"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "nullable": {"type": "string"}
                        },
                        "required": ["scale"]
                    }
                },
                "required": ["expr"]
            }),
        );
        let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".to_owned()],
        });
        config.declared_tools = Some(vec!["compute".to_owned()]);
        config.schemas = Some(schemas);
        let text = "<tool_call>\n<function=compute>\n<parameter=expr>\n2+3\n</parameter>\n\
                    <parameter=options>\n{\"scale\": 1.5, \"tags\": [\"a\", \"b\"], \
                    \"nullable\": null}\n</parameter>\n</function>\n</tool_call>";
        let expected =
            r#"{"expr":"2+3","options":{"scale":1.5,"tags":["a","b"],"nullable":"null"}}"#;
        let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
        let baseline = baseline_result.expect("buffered parse");
        assert_eq!(baseline.calls[0].arguments, expected, "buffered arguments");

        let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        boundaries.push(text.len());
        for split in boundaries
            .iter()
            .copied()
            .filter(|at| *at > 0 && *at < text.len())
        {
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result.expect("split parse").calls[0].arguments,
                expected,
                "split at {split} arguments"
            );
            assert_eq!(events, baseline_events, "split at {split} events");
        }

        // A top-level string parameter has the same rule.
        let mut scalar = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        });
        scalar.declared_tools = Some(vec!["echo".to_owned()]);
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "echo".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {"text": {"type": "string"}}
            }),
        );
        scalar.schemas = Some(schemas);
        let output = parse_native(
            scalar,
            "<tool_call>\n<function=echo>\n<parameter=text>\nnull\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("top-level string parse");
        assert_eq!(output.calls[0].arguments, r#"{"text":"null"}"#);
    }

    /// A property with no declared `type` (or an empty schema)
    /// keeps the historical typed-value heuristic. JSON numbers, booleans,
    /// nulls, objects and arrays must not be coerced to their string spelling
    /// just because the request carries a production schema map.
    #[test]
    fn untyped_schema_properties_keep_the_historical_typed_values() {
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "lookup".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "integer": {},
                    "fraction": {},
                    "boolean": {},
                    "nothing": {},
                    "object": {},
                    "array": {},
                    "text": {}
                }
            }),
        );
        let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".to_owned()],
        });
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        config.schemas = Some(schemas);
        let text = "<tool_call>\n<function=lookup>\n\
                    <parameter=integer>\n42\n</parameter>\n\
                    <parameter=fraction>\n1.5\n</parameter>\n\
                    <parameter=boolean>\ntrue\n</parameter>\n\
                    <parameter=nothing>\nnull\n</parameter>\n\
                    <parameter=object>\n{\"a\":[1,true,null]}\n</parameter>\n\
                    <parameter=array>\n[1,true,null]\n</parameter>\n\
                    <parameter=text>\nhello\n</parameter>\n\
                    </function>\n</tool_call>";
        let expected = r#"{"integer":42,"fraction":1.5,"boolean":true,"nothing":null,"object":{"a":[1,true,null]},"array":[1,true,null],"text":"hello"}"#;
        let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
        let baseline = baseline_result.expect("buffered parse");
        assert_eq!(baseline.calls[0].arguments, expected, "buffered arguments");

        let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        boundaries.push(text.len());
        for split in boundaries
            .iter()
            .copied()
            .filter(|at| *at > 0 && *at < text.len())
        {
            let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(
                result.expect("split parse").calls[0].arguments,
                expected,
                "split at {split} arguments"
            );
            assert_eq!(events, baseline_events, "split at {split} events");
        }

        // An absent production schema entry is the same historical path.
        let mut absent = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        });
        absent.declared_tools = Some(vec!["echo".to_owned()]);
        let mut schemas = serde_json::Map::new();
        schemas.insert("echo".to_owned(), serde_json::json!({"type": "object"}));
        absent.schemas = Some(schemas);
        let output = parse_native(
            absent,
            "<tool_call>\n<function=echo>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("untyped top-level parse");
        assert_eq!(output.calls[0].arguments, r#"{"value":42}"#);
    }

    #[test]
    fn typed_values_and_literal_strings() {
        let text = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n\
                    <parameter=n>\n42\n</parameter>\n\
                    <parameter=flag>\ntrue\n</parameter>\n\
                    <parameter=nothing>\nnull\n</parameter>\n</function>\n</tool_call>";
        let format = NativeToolFormat::QwenCoder { wrapping_newlines: true, terminal_markers: vec![] };
        let output = parse_native(ParserConfig::new(format), text).unwrap();
        assert_eq!(output.calls[0].arguments, r#"{"query":"x","n":42,"flag":true,"nothing":null}"#);

        let literal = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
                       <｜DSML｜parameter name=\"data\" string=\"true\">{\"a\":1}\
                       </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let output = parse_native(
            ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: String::new(),
            }),
            literal,
        )
        .unwrap();
        assert_eq!(output.calls[0].arguments, "{\"data\": \"{\\\"a\\\":1}\"}");

        let typed = literal.replace(" string=\"true\"", "");
        let output = parse_native(
            ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: String::new(),
            }),
            &typed,
        )
        .unwrap();
        assert_eq!(output.calls[0].arguments, "{\"data\": {\"a\":1}}");
    }

    /// A value that announced itself as JSON and then failed to parse is the
    /// model's argument text, not a server error. The reference non-strict
    /// parser keeps the raw text as a string; the turn is recorded as
    /// `MalformedArguments`.
    #[test]
    fn malformed_json_looking_arguments_keep_their_raw_text() {
        let cases: &[(NativeToolFormat, String, &str)] = &[
            (
                NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    terminal_markers: vec![],
                },
                "<tool_call>\n<function=lookup>\n<parameter=query>\n{\"a\":\
                 \n</parameter>\n</function>\n</tool_call>"
                    .to_owned(),
                r#"{"query":"{\"a\":"}"#,
            ),
            (
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>query</arg_key>\
                 <arg_value>{\"a\":</arg_value></tool_call>"
                    .to_owned(),
                r#"{"query":"{\"a\":"}"#,
            ),
            (
                NativeToolFormat::Dsml {
                    tag_separator: String::new(),
                },
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
                 <｜DSML｜parameter name=\"query\">{\"a\":\
                 </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
                    .to_owned(),
                "{\"query\": \"{\\\"a\\\":\"}",
            ),
        ];
        for (format, text, expected) in cases {
            let output =
                parse_native(ParserConfig::new(format.clone()), text).expect("passed through");
            assert_eq!(output.calls[0].name, "lookup");
            assert_eq!(output.calls[0].arguments, *expected, "{format:?}");
            assert_eq!(
                output.anomaly,
                Some(NativeAnomaly::MalformedArguments),
                "{format:?}"
            );
            let argument: Value =
                serde_json::from_str(&output.calls[0].arguments).expect("arguments stay JSON");
            assert!(argument.is_object());
        }
    }

    /// A truncated frame is still open, which is what a capped lane reads to
    /// report the partial call it published.
    #[test]
    fn an_open_call_is_reported_at_a_cap() {
        let format = NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        };
        let mut parser = NativeParser::new(ParserConfig::new(format.clone()));
        parser
            .feed("<tool_call>\n<function=lookup>\n<parameter=query>\nx")
            .expect("a prefix is not an error");
        assert!(parser.has_open_call());
        assert!(!parser.is_complete());
        assert_eq!(parser.anomaly(), None);

        let mut complete = NativeParser::new(ParserConfig::new(format));
        complete
            .feed(qwen_one_call_for_test())
            .expect("complete call");
        assert!(!complete.has_open_call());
    }

    fn qwen_one_call_for_test() -> &'static str {
        "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
    }

    /// A value's streamed JSON and the buffered argument string are one
    /// contract. The earlier fixture committed a string at the trailing space
    /// (`"42 "`), then close re-parsed the raw bytes as the number 42, so SSE
    /// and buffered disagreed. Scalar whitespace controls cover number, bool,
    /// null and string values in both probe grammars, at every split.
    #[test]
    fn scalar_whitespace_streams_exactly_the_buffered_arguments() {
        let qwen = NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        };
        let cases: &[(&str, NativeToolFormat, &str, &str)] = &[
            (
                "exact",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n42 \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":"42 "}"#,
            ),
            (
                "qwen number control",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>",
                r#"{"n":42}"#,
            ),
            (
                "qwen trailing tab",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n42\t\n</parameter>\n</function>\n</tool_call>",
                "{\"n\":\"42\\t\"}",
            ),
            (
                "qwen boolean whitespace",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\ntrue \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":"true "}"#,
            ),
            (
                "qwen null whitespace",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\nnull \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":"null "}"#,
            ),
            (
                "qwen string whitespace",
                qwen.clone(),
                "<tool_call>\n<function=lookup>\n<parameter=n>\n 42 \n</parameter>\n</function>\n</tool_call>",
                r#"{"n":" 42 "}"#,
            ),
            (
                "glm number control",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>42</arg_value></tool_call>",
                r#"{"n":42}"#,
            ),
            (
                "glm number whitespace",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>42 </arg_value></tool_call>",
                r#"{"n":"42 "}"#,
            ),
            (
                "glm boolean whitespace",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>true </arg_value></tool_call>",
                r#"{"n":"true "}"#,
            ),
            (
                "glm null whitespace",
                NativeToolFormat::GlmArgumentTags,
                "<tool_call>lookup<arg_key>n</arg_key><arg_value>null </arg_value></tool_call>",
                r#"{"n":"null "}"#,
            ),
        ];

        for (label, native_format, text, expected) in cases {
            let config = ParserConfig::new(native_format.clone());
            let (baseline_events, baseline_result) = parse_chunks(&config, &[text]);
            let baseline = baseline_result.unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert_eq!(baseline.calls.len(), 1, "{label}");
            assert_eq!(baseline.calls[0].arguments, *expected, "{label}: buffered");

            let concatenated = |events: &[NativeEvent]| {
                let mut arguments = String::new();
                for event in events {
                    if let NativeEvent::ToolArguments { delta, .. } = event {
                        arguments.push_str(delta);
                    }
                }
                arguments
            };
            assert_eq!(
                concatenated(&baseline_events),
                *expected,
                "{label}: whole-text SSE reconstruction"
            );

            for split in 1..text.len() {
                if !text.is_char_boundary(split) {
                    continue;
                }
                let split_label = format!("{label}@{split}");
                let (events, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
                assert_eq!(
                    result
                        .as_ref()
                        .unwrap_or_else(|error| panic!("{split_label}: {error:?}")),
                    &baseline,
                    "{split_label}: output"
                );
                assert_eq!(events, baseline_events, "{split_label}: event stream");
                assert_eq!(
                    concatenated(&events),
                    *expected,
                    "{split_label}: SSE reconstruction"
                );
            }

            let mut boundaries = vec![0usize];
            boundaries.extend(text.char_indices().map(|(index, _)| index).skip(1));
            boundaries.push(text.len());
            let chunks: Vec<&str> = boundaries
                .windows(2)
                .map(|pair| &text[pair[0]..pair[1]])
                .collect();
            let (events, result) = parse_chunks(&config, &chunks);
            assert_eq!(
                result.unwrap_or_else(|error| panic!("{label}: char chunks: {error:?}")),
                baseline,
                "{label}: char-by-char output"
            );
            assert_eq!(events, baseline_events, "{label}: char-by-char stream");
        }
    }

    #[test]
    fn name_parallel_choice_and_required_failures() {
        let format = NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        };
        let multi = "<tool_call>\n<function=lookup>\n<parameter=query>\na\n</parameter>\n\
                     </function>\n</tool_call>\n\
                     <tool_call>\n<function=compute>\n<parameter=expression>\n1+1\n\
                     </parameter>\n</function>\n</tool_call>";
        let all = parse_native(ParserConfig::new(format.clone()), multi).expect("parallel calls");
        assert!(all.calls.len() > 1, "the fixture has several calls");
        let mut config = ParserConfig::new(format.clone());
        config.allow_parallel = false;
        let mut parser = NativeParser::new(config.clone());
        parser.feed(multi).expect("a second call is not an error");
        assert!(parser.is_complete());
        let first = parse_native(config, multi).expect("one call");
        assert_eq!(first.calls, all.calls[..1]);

        let one = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n\
        </function>\n</tool_call>";
        // Auto publishes an undeclared frame as the model's text, not a
        // call; a forced choice still refuses it.
        let mut config = ParserConfig::new(format.clone());
        config.declared_tools = Some(vec!["compute".to_owned()]);
        let passed = parse_native(config.clone(), one).expect("auto publishes the frame as text");
        assert!(passed.calls.is_empty(), "an undeclared name is not a call");
        assert_eq!(passed.content.as_deref(), Some(one));
        assert_eq!(passed.anomaly, Some(NativeAnomaly::UndeclaredFrameAsText));
        config.require_call = true;
        let error = parse_native(config, one).unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains("undeclared tool lookup"));

        let compute = "<tool_call>\n<function=compute>\n<parameter=expression>\n1+1\n\
        </parameter>\n</function>\n</tool_call>";
        let mut config = ParserConfig::new(format);
        config.selected_tool = Some("lookup".to_owned());
        let error = parse_native(config, compute).unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains("tool_choice selects compute"));

        let mut config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        config.require_call = true;
        let error = parse_native(config, "plain answer").unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains(REQUIRED));

        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".to_owned(),
        });
        config.selected_tool = Some("lookup".to_owned());
        let error = parse_native(config, "").unwrap_err();
        assert_eq!(error.stage, NativeStage::Finish);
        assert!(error.message.contains(REQUIRED));
    }

    fn forced_dsml(require: bool) -> ParserConfig {
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".to_owned(),
        });
        config.declared_tools = Some(vec!["get_weather".to_owned()]);
        config.require_call = require;
        config.starts_in_tool_calls = true;
        config
    }

    /// The live 2f5e650a failure: the prompt ended with `<｜DSML｜ calls>`, so
    /// the model's output starts at the invoke. It must parse as a call, not as
    /// content that then fails the required choice.
    #[test]
    fn a_forced_call_block_parses_the_continuation() {
        let text = "<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter \
                    name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n\
                    </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let config = forced_dsml(true);
        let whole = parse_native(config.clone(), text).expect("the forced call parses");
        assert_eq!(
            whole.calls,
            vec![ParsedCall {
                name: "get_weather".to_owned(),
                arguments: "{\"location\": \"Beijing\"}".to_owned(),
            }]
        );
        assert_eq!(whole.content, None);
        let chunks: Vec<String> = text.chars().map(String::from).collect();
        let chunks: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let (events, result) = parse_chunks(&config, &chunks);
        assert_eq!(result.expect("char-by-char"), whole);
        let streamed: String = events
            .iter()
            .filter_map(|event| match event {
                NativeEvent::ToolArguments { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed, whole.calls[0].arguments);
        // Without the prompt-opened frame the same bytes are a bare invoke;
        // round 2 makes a declared bare invoke a call, not prose.
        let mut unforced = config;
        unforced.starts_in_tool_calls = false;
        let bare = parse_native(unforced, text).expect("a declared bare invoke is a call");
        assert_eq!(bare.calls, whole.calls);
        assert_eq!(bare.content, None);
    }

    #[test]
    fn a_forced_call_block_without_an_invoke_is_an_unsatisfied_choice() {
        for text in ["", "</｜DSML｜ calls>", "  \n"] {
            let error = parse_native(forced_dsml(true), text).unwrap_err();
            assert_eq!(error.stage, NativeStage::Finish, "{text:?}");
            assert!(
                error.message.contains(REQUIRED),
                "{text:?}: {}",
                error.message
            );
        }
    }

    #[test]
    fn a_non_json_literal_value_is_kept_as_its_text() {
        let call = |value: &str| {
            format!(
                "<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"v\" \
                 string=\"false\">{value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
            )
        };
        for (value, expected) in [
            ("{not json", "{\"v\": \"{not json\"}"),
            ("False", "{\"v\": \"False\"}"),
            ("1, 2", "{\"v\": \"1, 2\"}"),
            ("42", "{\"v\": 42}"),
            ("[true, {\"a\": null}]", "{\"v\": [true,{\"a\":null}]}"),
        ] {
            let output = parse_native(forced_dsml(false), &call(value))
                .unwrap_or_else(|error| panic!("{value}: {error:?}"));
            assert_eq!(output.calls[0].arguments, expected, "{value}");
        }
        for (depth, typed) in [(126, true), (127, false), (200, false)] {
            let value = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            let output = parse_native(forced_dsml(false), &call(&value)).expect("deep value");
            let arguments: Value = serde_json::from_str(&output.calls[0].arguments).unwrap();
            assert_eq!(arguments["v"].is_array(), typed, "depth {depth}");
            assert_eq!(arguments["v"].is_string(), !typed, "depth {depth}");
        }
    }

    #[test]
    fn the_call_bound_counts_the_name_and_the_whole_object() {
        let call = |value: &str| {
            format!(
                "<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"v\" \
                 string=\"true\">{value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
            )
        };
        let mut config = forced_dsml(true);
        config.max_call_bytes = Some(DSML_MAX_CALL_BYTES);
        let overhead = "get_weather".len() + "{\"v\": \"\"}".len();
        let at = "x".repeat(DSML_MAX_CALL_BYTES - overhead);
        let output = parse_native(config.clone(), &call(&at)).expect("exactly the bound");
        assert_eq!(
            "get_weather".len() + output.calls[0].arguments.len(),
            DSML_MAX_CALL_BYTES
        );
        let over = format!("{at}x");
        let error = parse_native(config.clone(), &call(&over)).unwrap_err();
        assert!(
            error.message.contains("1 MiB call bound"),
            "{}",
            error.message
        );
        // The bound trips while the value streams, before its close.
        let mut parser = NativeParser::new(config);
        parser
            .feed("<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"v\" string=\"true\">")
            .expect("prefix");
        let mut tripped = None;
        for _ in 0..3 {
            if let Err(error) = parser.feed(&"y".repeat(DSML_MAX_CALL_BYTES / 2)) {
                tripped = Some(error);
                break;
            }
        }
        let error = tripped.expect("the bound trips while streaming");
        assert_eq!(error.stage, NativeStage::Emit);
    }

    #[test]
    fn argument_bound_is_enforced_at_eight_mib() {
        let big = "x".repeat(DEFAULT_MAX_ARGUMENTS_BYTES + 1);
        let text = format!(
            "<tool_call><function=lookup><parameter=query>{big}</parameter></function></tool_call>"
        );
        let error = parse_native(
            ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            }),
            &text,
        )
        .unwrap_err();
        assert!(error.message.contains(OVER_BOUND), "{}", error.message);
    }

    #[test]
    fn large_argument_values_stream_before_the_parameter_close() {
        let value: String = "abcdefghij".repeat(20_000);
        let prefix = "<tool_call>\n<function=lookup>\n<parameter=query>\n";
        let suffix = "\n</parameter>\n</function>\n</tool_call>";
        let mut parser = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        let mut pre_close = Vec::new();
        pre_close.extend(parser.feed(prefix).expect("prefix"));
        for chunk in value.as_bytes().chunks(97) {
            let chunk = std::str::from_utf8(chunk).expect("ascii chunks");
            pre_close.extend(parser.feed(chunk).expect("value chunk"));
        }
        let deltas: Vec<&str> = pre_close
            .iter()
            .filter_map(|event| match event {
                NativeEvent::ToolArguments { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            deltas.len() > 2,
            "a large value publishes many append-only fragments before close"
        );
        assert!(
            deltas.iter().any(|delta| delta.contains("abcdefgh")),
            "value bytes are published before </parameter>: {deltas:?}"
        );
        let largest = deltas.iter().map(|delta| delta.len()).max().unwrap_or(0);
        assert!(
            largest <= 128,
            "no terminal-only interior blob: largest pre-close fragment {largest}"
        );

        let mut all = pre_close;
        all.extend(parser.feed(suffix).expect("suffix"));
        let output = parser.finish().expect("complete call");
        let mut reconstructed = String::new();
        let mut post_close_largest = 0usize;
        for event in all {
            if let NativeEvent::ToolArguments { delta, .. } = event {
                post_close_largest = post_close_largest.max(delta.len());
                reconstructed.push_str(&delta);
            }
        }
        assert_eq!(reconstructed, output.calls[0].arguments);
        let expected = format!("{{\"query\":\"{value}\"}}");
        assert_eq!(reconstructed, expected);
        assert!(
            post_close_largest <= 128,
            "the close is not a serialized whole-map blob: {post_close_largest}"
        );
    }

    #[test]
    fn argument_bound_is_enforced_while_accumulating() {
        let mut parser = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        parser
            .feed("<tool_call>\n<function=lookup>\n<parameter=query>\n")
            .expect("prefix");
        let error = parser
            .feed(&"x".repeat(DEFAULT_MAX_ARGUMENTS_BYTES + 1))
            .expect_err("the bound trips before the parameter closes");
        assert!(error.message.contains(OVER_BOUND), "{}", error.message);
    }

    #[test]
    fn parse_native_matches_incremental() {
        let text = "<tool_call>lookup<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>";
        let config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        let buffered = parse_native(config.clone(), text).unwrap();
        let (_, incremental) = parse_chunks(&config, &[&text[..5], &text[5..17], &text[17..]]);
        assert_eq!(incremental.unwrap(), buffered);
    }

    /// A deterministic 20,000-case frame fuzz. The same bytes must produce the
    /// same parsed call or typed error whether they arrive whole or split at
    /// random UTF-8 boundaries; no input may panic. This mirrors the earlier check's
    /// parser fuzz without a request-time dependency.
    #[test]
    fn random_frame_fuzz_matches_whole_and_chunked_parsers() {
        const PIECES: &[&str] = &[
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<parameter=",
            "</parameter>",
            "lookup",
            "n>",
            "42 ",
            "true ",
            "null ",
            "\n",
            " ",
            "x",
            "é",
            "😀",
            "{",
            "}",
            "[",
            "]",
            "\"",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "<think>",
            "</think>",
            "<｜DSML｜tool_calls>",
            "</｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"lookup\">",
            "</｜DSML｜invoke>",
            "<｜DSML｜parameter name=\"n\">",
            "</｜DSML｜parameter>",
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"lookup\">",
            "</｜DSML｜ invoke>",
            "<｜DSML｜ parameter name=\"n\">",
            "</｜DSML｜ parameter>",
        ];
        let formats = [
            NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            },
            NativeToolFormat::GlmArgumentTags,
            NativeToolFormat::Dsml {
                tag_separator: String::new(),
            },
            NativeToolFormat::Dsml {
                tag_separator: " ".to_owned(),
            },
        ];
        let mut state = 0x1962_0290_6c63_6f64u64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as usize) % bound
        };
        for case in 0..20_000 {
            let pieces = 1 + next(18);
            let mut text = String::new();
            for _ in 0..pieces {
                text.push_str(PIECES[next(PIECES.len())]);
            }
            let config = ParserConfig::new(formats[next(formats.len())].clone());
            let whole = parse_native(config.clone(), &text);
            let (whole_events, whole_result) = parse_chunks(&config, &[&text]);

            let mut boundaries = vec![0usize];
            let mut offset = 0usize;
            while offset < text.len() {
                offset = (offset + 1 + next(17)).min(text.len());
                while !text.is_char_boundary(offset) {
                    offset += 1;
                }
                boundaries.push(offset);
            }
            if boundaries.last() != Some(&text.len()) {
                boundaries.push(text.len());
            }
            let chunks: Vec<&str> = boundaries
                .windows(2)
                .map(|pair| &text[pair[0]..pair[1]])
                .collect();
            let (chunk_events, chunk_result) = parse_chunks(&config, &chunks);

            assert_eq!(
                whole_result, chunk_result,
                "case {case}: whole vs chunked result for {text:?} in {chunks:?}"
            );
            assert_eq!(
                whole, chunk_result,
                "case {case}: parse_native vs incremental for {text:?}"
            );
            // An error poisons the feed that saw it and discards that feed's
            // private event vector, so only successful parses have a stable
            // published prefix to compare.
            if whole_result.is_ok() {
                assert_eq!(
                    whole_events, chunk_events,
                    "case {case}: whole vs chunked events for {text:?} in {chunks:?}"
                );
            }
        }
    }

    #[test]
    fn a_held_marker_prefix_is_not_complete() {
        let mut parser = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        parser.feed("hello ").unwrap();
        assert!(parser.is_complete(), "ordinary text is flushed");
        parser.feed("<tool").unwrap();
        assert!(
            !parser.is_complete(),
            "a held marker prefix would be lost by a streaming success"
        );
    }

    /// Two lanes never share a partial frame, a parser error or a call. A
    /// cancelled/short lane left dangling must not change the sibling's output.
    #[test]
    fn parsers_are_lane_local() {
        let mut left = NativeParser::new(ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        }));
        let mut right = NativeParser::new(ParserConfig::new(NativeToolFormat::GlmArgumentTags));
        // The left lane stops inside an argument; the right lane completes a
        // different grammar to a different call.
        left.feed("<tool_call>\n<function=lookup>\n<parameter=query>\npartial")
            .unwrap();
        let events = right
            .feed("<tool_call>compute<arg_key>expression</arg_key><arg_value>1+1</arg_value></tool_call>")
            .unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            NativeEvent::ToolBegin { name, .. } if name == "compute"
        )));
        let right = right.finish().expect("right lane call");
        assert_eq!(right.calls.len(), 1);
        assert_eq!(right.calls[0].name, "compute");
        assert_eq!(right.calls[0].arguments, r#"{"expression":"1+1"}"#);
        let left = left.finish().expect_err("left lane is incomplete");
        assert!(left.message.contains(INCOMPLETE));
    }

    /// Defect A: `list_files.recursive` is declared `{"type":"boolean"}`, but
    /// the model may emit `True`. The Probe kind used to publish the leading
    /// bytes as a JSON string before close, and a published String could not be
    /// retyped, so Ember answered `"True"` where the pinned reference answers
    /// `true`. Explicitly typed non-string scalars are buffered until the
    /// parameter close, where the schema conversion runs on the same text the
    /// reference converts. Streamed and buffered arguments agree at every
    /// chunk boundary.
    #[test]
    fn schema_guides_boolean_scalars_like_the_reference_in_both_wire_forms() {
        fn list_files(property: Value) -> ParserConfig {
            let mut schemas = serde_json::Map::new();
            schemas.insert(
                "list_files".to_owned(),
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "recursive": property,
                        "options": {
                            "type": "object",
                            "properties": {
                                "flag": {"type": "boolean"},
                                "count": {"type": "integer"},
                                "label": {"type": "string"}
                            }
                        },
                        "tags": {"type": "array", "items": {"type": "boolean"}}
                    }
                }),
            );
            let mut config = ParserConfig::new(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            });
            config.declared_tools = Some(vec!["list_files".to_owned()]);
            config.schemas = Some(schemas);
            config
        }

        fn text(parameter: &str, value: &str) -> String {
            format!(
                "<tool_call>\n<function=list_files>\n<parameter={parameter}>\n{value}\n\
                 </parameter>\n</function>\n</tool_call>"
            )
        }

        fn check(config: &ParserConfig, text: &str, expected: &str, label: &str) {
            let (baseline_events, baseline_result) = parse_chunks(config, &[text]);
            let baseline = baseline_result
                .unwrap_or_else(|error| panic!("{label}: buffered parse failed: {error:?}"));
            assert_eq!(
                baseline.calls[0].arguments, expected,
                "{label}: buffered arguments"
            );

            let boundaries: Vec<usize> = text
                .char_indices()
                .map(|(index, _)| index)
                .chain(std::iter::once(text.len()))
                .filter(|at| *at > 0 && *at < text.len())
                .collect();
            for split in boundaries {
                let (events, result) = parse_chunks(config, &[&text[..split], &text[split..]]);
                let parsed = result.unwrap_or_else(|error| {
                    panic!("{label}@{split}: split parse failed: {error:?}")
                });
                assert_eq!(
                    parsed.calls[0].arguments, expected,
                    "{label}@{split}: split arguments"
                );
                assert_eq!(events, baseline_events, "{label}@{split}: split events");
            }

            let chars: Vec<&str> = text
                .char_indices()
                .map(|(index, ch)| &text[index..index + ch.len_utf8()])
                .collect();
            let (events, result) = parse_chunks(config, &chars);
            let parsed =
                result.unwrap_or_else(|error| panic!("{label}@chars: parse failed: {error:?}"));
            assert_eq!(
                parsed.calls[0].arguments, expected,
                "{label}@chars: arguments"
            );
            assert_eq!(events, baseline_events, "{label}@chars: events");
        }

        // The declared boolean schema is the wire form the model contradicts
        // with its own spelling; the pinned reference still answers `true`.
        let boolean = list_files(serde_json::json!({"type": "boolean"}));
        for (value, expected) in [
            ("true", r#"{"recursive":true}"#),
            ("false", r#"{"recursive":false}"#),
            ("True", r#"{"recursive":true}"#),
            ("TRUE", r#"{"recursive":true}"#),
            ("tRuE", r#"{"recursive":true}"#),
            ("False", r#"{"recursive":false}"#),
            ("FALSE", r#"{"recursive":false}"#),
            ("1", r#"{"recursive":true}"#),
            ("0", r#"{"recursive":false}"#),
            (" true ", r#"{"recursive":true}"#),
            ("yes", r#"{"recursive":"yes"}"#),
            ("2", r#"{"recursive":2}"#),
            ("null", r#"{"recursive":null}"#),
        ] {
            check(&boolean, &text("recursive", value), expected, value);
        }

        check(
            &boolean,
            &text("options", r#"{"flag":true,"count":3,"label":"x"}"#),
            r#"{"options":{"flag":true,"count":3,"label":"x"}}"#,
            "options",
        );
        check(
            &boolean,
            &text("tags", "[true,false,true]"),
            r#"{"tags":[true,false,true]}"#,
            "tags",
        );

        // A string-typed property keeps its raw text, including the literal
        // tokens `null` and an uppercase `True`.
        let string = list_files(serde_json::json!({"type": "string"}));
        for (value, expected) in [
            ("null", r#"{"recursive":"null"}"#),
            ("True", r#"{"recursive":"True"}"#),
        ] {
            check(&string, &text("recursive", value), expected, value);
        }
    }

    fn segment(text: &str, added: bool) -> DecodedSegment {
        DecodedSegment {
            text: text.to_owned(),
            added,
        }
    }

    /// Split `text` at every `｜DSML｜` occurrence: the marker becomes one
    /// added-token segment and everything between stays plain BPE output.
    fn dsml_added_segments(text: &str) -> Vec<DecodedSegment> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(pos) = rest.find(DSML_TOKEN) {
            if pos > 0 {
                out.push(segment(&rest[..pos], false));
            }
            out.push(segment(DSML_TOKEN, true));
            rest = &rest[pos + DSML_TOKEN.len()..];
        }
        if !rest.is_empty() {
            out.push(segment(rest, false));
        }
        out
    }

    /// A toy byte-level BPE tokenizer: one id per printable scalar, the
    /// byte-level space marker, and the added control tokens. It lets
    /// `parse_native_tokens` be tested against the provenance that
    /// `Tokenizer::decode_segments` reports without shipping a model file.
    fn provenance_tokenizer() -> (Tokenizer, std::collections::HashMap<String, u32>) {
        let mut vocab = serde_json::Map::new();
        let mut by_text = std::collections::HashMap::new();
        let mut next = 0u32;
        for ch in (0x21u8..=0x7e).map(char::from) {
            vocab.insert(ch.to_string(), Value::from(next));
            by_text.insert(ch.to_string(), next);
            next += 1;
        }
        // Byte-level BPE stores a space as U+0120; it decodes back to ` `.
        vocab.insert("\u{0120}".to_owned(), Value::from(next));
        by_text.insert(" ".to_owned(), next);
        next += 1;
        for ch in ['東', '京'] {
            vocab.insert(ch.to_string(), Value::from(next));
            by_text.insert(ch.to_string(), next);
            next += 1;
        }
        let added = [
            ("<think>", 1000u32),
            ("</think>", 1001u32),
            (DSML_TOKEN, 1002u32),
        ];
        for (text, id) in added {
            by_text.insert(text.to_owned(), id);
        }
        let added_json: Vec<Value> = added
            .iter()
            .map(|(text, id)| serde_json::json!({"id": id, "content": text, "special": false}))
            .collect();
        let json = serde_json::json!({
            "added_tokens": added_json,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "pre_tokenizer": null,
        });
        let tokenizer =
            Tokenizer::from_json(&serde_json::to_vec(&json).expect("json")).expect("tokenizer");
        (tokenizer, by_text)
    }

    /// Build ids the way the tokenizer's raw-text scan would: a whole added
    /// marker wins over its scalars, everything else is one scalar per id.
    fn token_ids(by_text: &std::collections::HashMap<String, u32>, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut marker_hit = false;
            for marker in ["</think>", "<think>", DSML_TOKEN] {
                if let Some(tail) = rest.strip_prefix(marker) {
                    ids.push(*by_text.get(marker).expect("added marker"));
                    rest = tail;
                    marker_hit = true;
                    break;
                }
            }
            if marker_hit {
                continue;
            }
            let ch = rest.chars().next().expect("non-empty");
            let piece = &rest[..ch.len_utf8()];
            ids.push(*by_text.get(piece).expect("scalar in toy vocabulary"));
            rest = &rest[ch.len_utf8()..];
        }
        ids
    }

    #[test]
    fn plain_token_markers_are_content() {
        let config = ParserConfig::new(dsml_format(" "));
        let text = "Literal </think> and ｜DSML｜";
        let segments = [
            segment("Literal ", false),
            segment("</think>", false),
            segment(" and ", false),
            segment(DSML_TOKEN, false),
        ];
        let mut parser = NativeParser::new(config.clone());
        let mut content = String::new();
        for piece in &segments {
            for event in parser.feed_kind(&piece.text, piece.added).expect("feed") {
                match event {
                    NativeEvent::Content(delta) => content.push_str(&delta),
                    other => panic!("plain-token marker produced {other:?}"),
                }
            }
        }
        assert_eq!(content, text, "every byte stays content");
        let output = parser.finish().expect("finish");
        assert_eq!(output.content.as_deref(), Some(text));
        assert_eq!(output.reasoning, None);
        assert!(output.calls.is_empty(), "{output:?}");

        let whole = parse_native_segments(config, &[segment(text, false)]).expect("whole");
        assert_eq!(whole, output, "chunked and whole plain feeds agree");
    }

    #[test]
    fn finish_with_events_flushes_a_held_marker_prefix_as_content() {
        let config = ParserConfig::new(dsml_format(" "));
        let mut parser = NativeParser::new(config.clone());
        assert!(parser
            .feed("<thi")
            .expect("feed holds the prefix")
            .is_empty());
        let (events, output) = parser.finish_with_events().expect("finish");
        assert_eq!(events, vec![NativeEvent::Content("<thi".to_owned())]);
        assert_eq!(output.content.as_deref(), Some("<thi"));
        assert_eq!(output.reasoning, None);

        let mut whole = NativeParser::new(config);
        let mut text = String::new();
        for event in whole.feed("text<thi").expect("feed") {
            if let NativeEvent::Content(delta) = event {
                text.push_str(&delta);
            }
        }
        assert_eq!(text, "text<thi");
        let (events, output) = whole.finish_with_events().expect("finish");
        assert!(events.is_empty(), "the whole prefix was already emitted");
        assert_eq!(output.content.as_deref(), Some("text<thi"));
    }

    #[test]
    fn finish_with_events_flushes_held_reasoning_without_a_final_output_override() {
        let config = ParserConfig::new(dsml_format(" ")).starts_in_reasoning();
        let mut parser = NativeParser::new(config);
        let mut text = String::new();
        for event in parser.feed("why</think").expect("feed") {
            if let NativeEvent::Reasoning(delta) = event {
                text.push_str(&delta);
            }
        }
        assert_eq!(text, "why");
        let (events, output) = parser.finish_with_events().expect("finish");
        assert_eq!(
            events,
            vec![NativeEvent::Reasoning("</think".to_owned())],
            "the held close prefix is the only final event"
        );
        assert_eq!(output.reasoning.as_deref(), Some("why</think"));
        assert_eq!(output.content, None);
    }

    #[test]
    fn added_think_tokens_are_control() {
        let config = ParserConfig::new(dsml_format(" "));
        let output = parse_native_segments(
            config.clone(),
            &[
                segment("<think>", true),
                segment("why", false),
                segment("</think>", true),
                segment("answer", false),
            ],
        )
        .expect("added think");
        assert_eq!(output.reasoning.as_deref(), Some("why"));
        assert_eq!(output.content.as_deref(), Some("answer"));
        assert!(output.calls.is_empty(), "{output:?}");

        let text = "<think>why</think>answer";
        let plain = parse_native_segments(config, &[segment(text, false)]).expect("plain think");
        assert_eq!(plain.reasoning, None);
        assert_eq!(plain.content.as_deref(), Some(text));
        assert!(plain.calls.is_empty(), "{plain:?}");
    }

    #[test]
    fn dsml_markers_need_the_added_token() {
        let config = ParserConfig::new(dsml_format(" "));
        let output = parse_native_segments(config.clone(), &dsml_added_segments(OFFICIAL_DSML_ONE))
            .expect("added markers");
        assert_eq!(output.content, None, "{output:?}");
        assert_eq!(output.reasoning, None, "{output:?}");
        assert_eq!(output.calls.len(), 1, "{output:?}");
        assert_eq!(output.calls[0].name, "lookup");
        assert_eq!(output.calls[0].arguments, "{\"city\": \"東京\"}");

        let plain =
            parse_native_segments(config, &[segment(OFFICIAL_DSML_ONE, false)]).expect("plain");
        assert_eq!(plain.content.as_deref(), Some(OFFICIAL_DSML_ONE));
        assert!(plain.calls.is_empty(), "{plain:?}");
    }

    #[test]
    fn parse_native_tokens_decodes_provenance() {
        let (tokenizer, by_text) = provenance_tokenizer();
        let text = "<think>look</think><｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                    <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\
                    </｜DSML｜ invoke></｜DSML｜ calls>";
        let ids = token_ids(&by_text, text);
        let config = ParserConfig::new(dsml_format(" "));

        let whole = parse_native_tokens(config.clone(), &tokenizer, &ids).expect("tokens");
        assert_eq!(whole.reasoning.as_deref(), Some("look"));
        assert_eq!(whole.content, None, "{whole:?}");
        assert_eq!(whole.calls.len(), 1, "{whole:?}");
        assert_eq!(whole.calls[0].name, "lookup");
        assert_eq!(whole.calls[0].arguments, "{\"city\": \"東京\"}");

        let segments = tokenizer.decode_segments(&ids).expect("segments");
        assert!(
            segments.iter().filter(|piece| piece.added).count() > 1,
            "the stream must carry several added-token pieces: {segments:?}"
        );
        assert_eq!(
            parse_native_segments(config.clone(), &segments).expect("segments"),
            whole,
            "whole-stream decode agrees"
        );

        let mut per_token = NativeParser::new(config);
        for id in &ids {
            for piece in tokenizer
                .decode_segments(std::slice::from_ref(id))
                .expect("one token")
            {
                per_token.feed_kind(&piece.text, piece.added).expect("feed");
            }
        }
        assert_eq!(
            per_token.finish().expect("finish"),
            whole,
            "one-token-per-chunk agrees"
        );
    }

    #[test]
    fn repeated_parameter_never_completes_an_ambiguous_call() {
        let prefix = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                      <｜DSML｜ parameter name=\"city\" string=\"true\">A</｜DSML｜ parameter>";
        let suffix = "<｜DSML｜ parameter name=\"city\" string=\"true\">B</｜DSML｜ parameter>\
                      </｜DSML｜ invoke></｜DSML｜ calls>";
        let mut config = ParserConfig::new(dsml_format(" "));
        config.reject_duplicate_parameters = true;
        let mut parser = NativeParser::new(config.clone());
        let published = parser.feed_coalesced(prefix).expect("first argument is valid");
        assert!(!published.iter().any(|event| matches!(event, NativeEvent::ToolEnd { .. })));
        let failure = parser.feed_coalesced(suffix).expect_err("duplicate argument");
        assert!(failure.is_duplicate_parameter());
        assert_eq!(parse_native(config, &format!("{prefix}{suffix}")), Err(failure));
    }

    #[test]
    fn dsml_arguments_use_reference_spacing() {
        let text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                    <｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\
                    <｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\
                    </｜DSML｜ invoke></｜DSML｜ calls>";
        for separator in ["", " "] {
            let config = ParserConfig::new(dsml_format(separator));
            let (events, result) = parse_chunks(&config, &[text]);
            let output = result.expect("spaced DSML");
            assert_eq!(
                output.calls[0].arguments, "{\"city\": \"東京\", \"n\": 3}",
                "{separator:?}"
            );
            let mut fragments = String::new();
            for event in events {
                if let NativeEvent::ToolArguments { delta, .. } = event {
                    fragments.push_str(&delta);
                }
            }
            assert_eq!(
                fragments, output.calls[0].arguments,
                "{separator:?}: streamed fragments match the call"
            );
        }

        // Only the top level is spaced; nested JSON keeps its compact form.
        let nested = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\">\
                      <｜DSML｜parameter name=\"data\">{\"a\":[1,true,null],\"b\":{\"c\":\"d\"}}\
                      </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let output = parse_native(ParserConfig::new(dsml_format("")), nested).unwrap();
        assert_eq!(
            output.calls[0].arguments,
            "{\"data\": {\"a\":[1,true,null],\"b\":{\"c\":\"d\"}}}"
        );
    }

    #[test]
    fn starts_in_reasoning_consumes_a_leading_close() {
        let config = ParserConfig::new(dsml_format(" ")).starts_in_reasoning();
        let output = parse_native_segments(
            config,
            &[
                segment("step by step", false),
                segment("</think>", true),
                segment("\nanswer", false),
            ],
        )
        .expect("reasoning start");
        assert_eq!(output.reasoning.as_deref(), Some("step by step"));
        assert_eq!(output.content.as_deref(), Some("answer"));
        assert!(output.calls.is_empty(), "{output:?}");

        // Without the flag the same stream starts as ordinary text.
        let text = "step by step</think>\nanswer";
        let plain =
            parse_native_segments(ParserConfig::new(dsml_format(" ")), &[segment(text, false)])
                .expect("default start");
        assert_eq!(plain.reasoning, None);
        assert_eq!(plain.content.as_deref(), Some(text));
    }

#[test]
fn feed_coalesced_matches_feed_and_coalesces_content_and_reasoning() {
    let mut config = ParserConfig::new(dsml_format(" "));
    config.declared_tools = Some(vec!["lookup".into()]);
    let sample = "<think>checking the repository state</think>\n\
            Here is the full prose summary before calling a tool.\n\
            <｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
            <｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>";

    let mut per_char = NativeParser::new(config.clone());
    let mut coalesced = NativeParser::new(config);
    let ev_char = per_char.feed(sample).expect("per-char feed");
    let ev_coal = coalesced.feed_coalesced(sample).expect("coalesced feed");

    let content_events_char = ev_char
        .iter()
        .filter(|e| matches!(e, NativeEvent::Content(_)))
        .count();
    let content_events_coal = ev_coal
        .iter()
        .filter(|e| matches!(e, NativeEvent::Content(_)))
        .count();
    assert!(
        content_events_char > 40,
        "per-char feed emits one event per scalar ({content_events_char})"
    );
    assert_eq!(
        content_events_coal, 1,
        "coalesced feed emits one event for the contiguous prose run"
    );

    let collect = |events: &[NativeEvent]| -> (String, String, Vec<(usize, String)>, String) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut begins = Vec::new();
        let mut args = String::new();
        for ev in events {
            match ev {
                NativeEvent::Reasoning(s) => reasoning.push_str(s),
                NativeEvent::Content(s) => content.push_str(s),
                NativeEvent::ToolBegin { index, name } => begins.push((*index, name.clone())),
                NativeEvent::ToolArguments { delta, .. } => args.push_str(delta),
                NativeEvent::ToolEnd { .. } => {}
            }
        }
        (reasoning, content, begins, args)
    };
    assert_eq!(collect(&ev_char), collect(&ev_coal));
    assert_eq!(
        per_char.finish().expect("finish per-char"),
        coalesced.finish().expect("finish coalesced")
    );
}
