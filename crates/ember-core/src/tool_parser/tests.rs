//! The `tool_parser` tests, moved out of `tool_parser.rs` unchanged.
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

    #[test]
    fn dsml_invoke_requires_a_marker_at_first_nonwhitespace_byte() {
        let in_invoke = || {
            let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
            parser
                .feed("<｜DSML｜ calls><｜DSML｜ invoke name=\"f\">\u{2003}")
                .unwrap();
            parser
        };

        for separator in [" ", ""] {
            let mut parser = in_invoke();
            for (piece, added) in [
                ("<", false),
                (DSML_TOKEN, true),
                (separator, false),
                ("parameter name=\"n\">1", false),
                ("</", false),
                (DSML_TOKEN, true),
                (" parameter>\n<", false),
                ("/", false),
                (DSML_TOKEN, true),
                (separator, false),
                ("invoke>", false),
            ] {
                parser.feed_kind(piece, added).unwrap();
            }
            parser.feed("</｜DSML｜ calls>").unwrap();
            assert_eq!(parser.finish().unwrap().calls[0].arguments, "{\"n\": 1}");
        }

        for tail in ["x<", "x</｜DSML｜ invoke>", "<</｜DSML｜ invoke>"] {
            assert_eq!(
                in_invoke().feed(tail).unwrap_err(),
                NativeParseError::emit(AMBIGUOUS)
            );
        }
        for lead in ["<", "</"] {
            let mut parser = in_invoke();
            parser.feed_kind(lead, false).unwrap();
            assert_eq!(
                parser.feed_kind(DSML_TOKEN, false).unwrap_err(),
                NativeParseError::emit(AMBIGUOUS)
            );
        }
    }

    fn corpus_rows() -> Vec<Value> {
        let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/toolcall-conformance/expected-events.json");
        let text = std::fs::read_to_string(&corpus)
            .unwrap_or_else(|e| panic!("read {}: {e}", corpus.display()));
        let document: Value = serde_json::from_str(&text).expect("corpus is JSON");
        document["rows"].as_array().expect("corpus rows").clone()
    }

    fn corpus_row(case: &str, family: &str) -> Value {
        corpus_rows()
            .into_iter()
            .find(|row| row["case_id"] == case && row["family"] == family)
            .unwrap_or_else(|| panic!("missing corpus row {case}/{family}"))
    }

    fn family_format(family: &str) -> Option<NativeToolFormat> {
        match family {
            "qwen38-27b" | "qwen38-flash-next" => Some(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".to_owned()],
            }),
            "glm53-nvfp4" => Some(NativeToolFormat::GlmArgumentTags),
            "deepseek-v41-x4t" => Some(NativeToolFormat::Dsml {
                tag_separator: String::new(),
            }),
            _ => None,
        }
    }

    #[derive(Clone, Debug)]
    enum Expected {
        Calls {
            content: Option<String>,
            reasoning: Option<String>,
            calls: Vec<(String, String)>,
        },
        Error {
            stage: NativeStage,
            phrase: String,
        },
    }

    /// The reference DSML top-level argument form: `", "` between members
    /// and `": "` after each key, with each value as compact JSON. Used only
    /// to derive the expected corpus string, never by the parser.
    fn reference_spaced_arguments(map: &serde_json::Map<String, Value>) -> String {
        let mut out = String::from("{");
        for (index, (key, value)) in map.iter().enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            out.push_str(&serde_json::to_string(key).expect("string key"));
            out.push_str(": ");
            out.push_str(&serde_json::to_string(value).expect("json value"));
        }
        out.push('}');
        out
    }

    fn expected_from_bar(bar: &Value) -> Expected {
        if bar["kind"] == "error" {
            let stage = match bar["stage"].as_str() {
                Some("emit") => NativeStage::Emit,
                _ => NativeStage::Finish,
            };
            return Expected::Error {
                stage,
                phrase: bar["message_contains"].as_str().unwrap_or("").to_owned(),
            };
        }
        let message = &bar["message"];
        let calls = message["tool_calls"]
            .as_array()
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| {
                        (
                            call["function"]["name"].as_str().unwrap_or("").to_owned(),
                            call["function"]["arguments"]
                                .as_str()
                                .unwrap_or("")
                                .to_owned(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        Expected::Calls {
            content: message["content"].as_str().map(str::to_owned),
            reasoning: message["reasoning_content"].as_str().map(str::to_owned),
            calls,
        }
    }

    struct Fixture {
        label: String,
        config: ParserConfig,
        text: String,
        expected: Expected,
    }

    const TARGET_CASES: [&str; 37] = [
        "TC-007", "TC-010", "TC-011", "TC-012", "TC-013", "TC-014", "TC-015", "TC-016", "TC-019",
        "TC-020", "TC-021", "TC-022", "TC-023", "TC-024", "TC-025", "TC-026", "TC-030", "TC-031",
        "TC-032", "TC-033", "TC-034", "TC-035", "TC-039", "TC-040", "TC-050", "TC-051", "TC-052",
        "TC-053", "TC-054", "TC-055", "TC-056", "TC-060", "TC-061", "TC-062", "TC-063", "TC-064",
        "TC-065",
    ];

    fn fixtures() -> Vec<Fixture> {
        let mut fixtures = Vec::new();
        for case in TARGET_CASES {
            if case == "TC-024" {
                // Duplicate declarations are rejected before inference; there
                // is no generated text for the parser to consume.
                continue;
            }
            for family in ["qwen38-27b", "glm53-nvfp4", "deepseek-v41-x4t"] {
                let row = corpus_row(case, family);
                let Some(format) = family_format(family) else {
                    continue;
                };
                let mut config = ParserConfig::new(format);
                config.declared_tools = Some(vec![
                    "lookup".to_owned(),
                    "compute".to_owned(),
                    "echo".to_owned(),
                ]);
                let mut expected = expected_from_bar(&row["bar"]);
                if family == "deepseek-v41-x4t" {
                    // The frozen corpus records compact argument strings. The
                    // reference DSML encoder spaces the top level of the
                    // arguments object. This formatter is independent of
                    // `dsml_arguments`, the writer under test: it derives the
                    // expected bytes from the frozen object only.
                    if let Expected::Calls { calls, .. } = &mut expected {
                        for (_, arguments) in calls {
                            if let Ok(Value::Object(map)) = serde_json::from_str(arguments) {
                                *arguments = reference_spaced_arguments(&map);
                            }
                        }
                    }
                }
                let mut text = row["fixture"]["text"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_default();

                match case {
                    "TC-007" if text.is_empty() => {
                        text = "<think>why</think>\n\n<｜DSML｜tool_calls>\
                                <｜DSML｜invoke name=\"lookup\">\
                                <｜DSML｜parameter name=\"query\" string=\"true\">café\
                                </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
                            .to_owned();
                    }
                    "TC-023" => {
                        // The frozen bar records the older official error.
                        // Official #333 discards the second call instead and
                        // completes with the first one (`helios/src/server/
                        // protocol/encode.rs:505-508`).
                        config.allow_parallel = false;
                        let arguments = if family == "deepseek-v41-x4t" {
                            "{\"query\": \"a\"}"
                        } else {
                            "{\"query\":\"a\"}"
                        };
                        expected = Expected::Calls {
                            content: None,
                            reasoning: None,
                            calls: vec![("lookup".to_owned(), arguments.to_owned())],
                        };
                    }
                    "TC-025" => config.require_call = true,
                    "TC-026" => config.selected_tool = Some("lookup".to_owned()),
                    "TC-031" => {
                        // Ember's rule (docs/1147): under `auto` a complete
                        // frame naming an undeclared tool is the model's text,
                        // verbatim, not a call. The reference publishes the
                        // call; the frozen bar rejects it. Both are overtaken
                        // because this exact case is the fleet's format-example
                        // fault.
                        expected = Expected::Calls {
                            content: Some(text.clone()),
                            reasoning: None,
                            calls: vec![],
                        };
                    }
                    "TC-032" => config.require_call = true,
                    "TC-033" | "TC-040" => {
                        // A JSON-looking value that does not parse is kept as
                        // a string of its raw text, not an error (official
                        // #359 for DSML, `helios/src/output/dsml.rs:48-61`;
                        // the API says generated arguments may not be valid
                        // JSON). The frozen bar predates it.
                        let spaced = family == "deepseek-v41-x4t";
                        expected = Expected::Calls {
                            content: None,
                            reasoning: None,
                            calls: vec![(
                                "lookup".to_owned(),
                                if spaced {
                                    "{\"data\": \"{\\\"a\\\":\"}"
                                } else {
                                    "{\"data\":\"{\\\"a\\\":\"}"
                                }
                                .to_owned(),
                            )],
                        };
                    }
                    "TC-054" => {
                        // Cancellation is a serving-layer decision; the parser
                        // only ever sees a prefix from which no call completes.
                        expected = Expected::Error {
                            stage: NativeStage::Finish,
                            phrase: INCOMPLETE.to_owned(),
                        };
                    }
                    "TC-062" => {
                        text = text.strip_suffix("DONE").unwrap_or(&text).to_owned();
                    }
                    "TC-063" => {
                        text = text.split("DONE").next().unwrap_or("").to_owned();
                    }
                    "TC-065" => {
                        expected = Expected::Error {
                            stage: NativeStage::Finish,
                            phrase: INCOMPLETE.to_owned(),
                        };
                    }
                    _ => {}
                }

                fixtures.push(Fixture {
                    label: format!("{case}/{family}"),
                    config,
                    text,
                    expected,
                });
            }
        }
        fixtures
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

    fn verify(expected: &Expected, result: &Result<ParsedOutput, NativeParseError>, label: &str) {
        match expected {
            Expected::Calls {
                content,
                reasoning,
                calls,
            } => {
                let output = result
                    .as_ref()
                    .unwrap_or_else(|error| panic!("{label}: unexpected error {error:?}"));
                assert_eq!(&output.content, content, "{label}: content");
                assert_eq!(&output.reasoning, reasoning, "{label}: reasoning");
                let observed: Vec<(String, String)> = output
                    .calls
                    .iter()
                    .map(|call| (call.name.clone(), call.arguments.clone()))
                    .collect();
                assert_eq!(&observed, calls, "{label}: calls");
            }
            Expected::Error { stage, phrase } => {
                let error = result
                    .as_ref()
                    .expect_err(&format!("{label}: expected error {phrase}"));
                assert_eq!(&error.stage, stage, "{label}: error stage");
                assert!(
                    error.message.contains(phrase),
                    "{label}: {:?} should contain {phrase:?}",
                    error.message
                );
            }
        }
    }

    #[test]
    fn corpus_fixtures_match_at_every_split() {
        let fixtures = fixtures();
        assert!(fixtures.len() >= 100, "expected the corpus matrix");
        for fixture in fixtures {
            let (baseline_events, baseline_result) =
                parse_chunks(&fixture.config, &[&fixture.text]);
            verify(&fixture.expected, &baseline_result, &fixture.label);

            let baseline_output = baseline_result.as_ref().ok().cloned();
            for split in 1..fixture.text.len() {
                if !fixture.text.is_char_boundary(split) {
                    continue;
                }
                let label = format!("{}@{split}", fixture.label);
                let (events, result) = parse_chunks(
                    &fixture.config,
                    &[&fixture.text[..split], &fixture.text[split..]],
                );
                verify(&fixture.expected, &result, &label);
                if let Some(expected) = &baseline_output {
                    assert_eq!(result.as_ref().unwrap(), expected, "{label}: final output");
                    assert_eq!(events, baseline_events, "{label}: event stream");
                }
            }
        }
    }

    #[test]
    fn argument_events_concatenate_to_arguments() {
        for (family, cases) in [
            ("qwen38-27b", ["TC-010", "TC-011", "TC-013", "TC-014"]),
            ("glm53-nvfp4", ["TC-010", "TC-011", "TC-013", "TC-014"]),
            ("deepseek-v41-x4t", ["TC-010", "TC-011", "TC-013", "TC-014"]),
        ] {
            let format = family_format(family).unwrap();
            for case in cases {
                let row = corpus_row(case, family);
                let text = row["fixture"]["text"].as_str().unwrap();
                let (events, result) = parse_chunks(&ParserConfig::new(format.clone()), &[text]);
                let output = result.unwrap();
                let mut fragments = vec![String::new(); output.calls.len()];
                for event in events {
                    if let NativeEvent::ToolArguments { index, delta } = event {
                        fragments[index].push_str(&delta);
                    }
                }
                for (index, call) in output.calls.iter().enumerate() {
                    assert_eq!(
                        fragments[index], call.arguments,
                        "{case}/{family}: call {index} argument concatenation"
                    );
                }
            }
        }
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

    #[test]
    fn dsml_malformed_invoke_headers_keep_their_original_bytes_at_every_split() {
        // Exercise a bare example, the opening invoke of a frame, and another
        // invoke after that frame's opener has already been published as text.
        let bad = "<｜DSML｜ invoke note='a>b' name='未定' broken></｜DSML｜ invoke>";
        let example = format!("{bad}<｜DSML｜ calls>\n{bad}\n{bad}</｜DSML｜ calls>");
        let text = format!("{example}<｜DSML｜ invoke name='run'></｜DSML｜ invoke>");
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["run".to_owned()]);

        let (events, result) = parse_chunks(&config, &[&text]);
        let output = result.unwrap();
        assert_eq!(output.content.as_deref(), Some(example.as_str()));
        assert_eq!(output.calls.len(), 1);
        assert_eq!(output.calls[0].name, "run");
        assert_eq!(output.anomaly, Some(NativeAnomaly::UndeclaredFrameAsText));
        for (split, _) in text.char_indices() {
            let (chunked, result) = parse_chunks(&config, &[&text[..split], &text[split..]]);
            assert_eq!(result.unwrap(), output, "split {split}");
            assert_eq!(chunked, events, "split {split}");
        }
        let error = parse_native(config, &bad.replace("未定", "run")).unwrap_err();
        assert_eq!(error.stage, NativeStage::Emit);
        assert_eq!(error.message, AMBIGUOUS);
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

    /// CPU replay of the fleet's failure bundles through the rule under test.
    /// Set `TOOL_FRAME_BUNDLES` to the directory of `failure-*.json.gz`
    /// files (the builder's `<internal-path>/receipts/fleet-state-20261128/capture`
    /// or any copy). The bundle's raw completion is text, so this replay cannot
    /// recover token provenance; it is the upper bound the builder's token-id
    /// replay can refine. Ignored by default because the bundles stay on the
    /// builder host.
    #[test]
    #[ignore = "replays real failure bundles on CPU; set TOOL_FRAME_BUNDLES"]
    fn replay_tool_frame_bundles() {
        use std::io::Read;

        let dir = std::env::var("TOOL_FRAME_BUNDLES")
            .expect("set TOOL_FRAME_BUNDLES to a failure-bundle directory");
        let mut paths: Vec<_> = std::fs::read_dir(&dir)
            .unwrap_or_else(|error| panic!("read {dir}: {error}"))
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("failure-") && name.ends_with(".json.gz"))
            })
            .collect();
        paths.sort();
        assert!(!paths.is_empty(), "no failure-*.json.gz under {dir}");

        let (mut calls, mut text, mut structural, mut errors, mut other) = (0, 0, 0, 0, 0);
        for path in paths {
            let file = std::fs::File::open(&path).expect("bundle");
            let mut decoder = flate2::read::GzDecoder::new(file);
            let mut json = String::new();
            decoder.read_to_string(&mut json).expect("decompress");
            let trace: Value = serde_json::from_str(&json).expect("trace JSON");
            let raw = trace["source"]["raw_completion"]
                .as_str()
                .unwrap_or_else(|| panic!("{}: no raw completion", path.display()));
            let request = &trace["request"];
            let names: Vec<String> = request["tools"]
                .as_array()
                .map(|tools| {
                    tools
                        .iter()
                        .filter_map(|tool| tool["function"]["name"].as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let choice = request["tool_choice"].as_str().unwrap_or("auto");
            let mut config = ParserConfig::new(dsml_format(" "));
            config.declared_tools = Some(names);
            config.require_call = choice == "required";
            config.selected_tool = request["tool_choice"]["function"]["name"]
                .as_str()
                .map(str::to_owned);
            config.starts_in_tool_calls = config.require_call || config.selected_tool.is_some();
            config.max_call_bytes = Some(DSML_MAX_CALL_BYTES);
            let classify = |output: &ParsedOutput| {
                if !output.calls.is_empty() {
                    format!(
                        "tool_calls {:?}",
                        output.calls.iter().map(|c| &c.name).collect::<Vec<_>>()
                    )
                } else if output.anomaly == Some(NativeAnomaly::UndeclaredFrameAsText) {
                    "text(undeclared)".to_owned()
                } else if output.anomaly == Some(NativeAnomaly::UnstructuredFrameAsText) {
                    "text(structural)".to_owned()
                } else {
                    format!("stop content={:?}", output.content.as_deref().map(str::len))
                }
            };
            let mut count = |kind: &str| match kind {
                kind if kind.starts_with("tool_calls") => calls += 1,
                "text(undeclared)" => text += 1,
                "text(structural)" => structural += 1,
                _ => other += 1,
            };
            match parse_native(config.clone(), raw) {
                Ok(output) => {
                    let kind = classify(&output);
                    count(&kind);
                    // The serving projection starts the parser after the
                    // shared reasoning close; a tool marker before it is an
                    // example, not the parse start (`native_view`).
                    let projected = crate::reasoning::reasoning_close(raw)
                        .map(|close| &raw[close.end()..])
                        .unwrap_or(raw);
                    let projection = if std::ptr::eq(projected, raw) {
                        None
                    } else {
                        parse_native(config, projected)
                            .ok()
                            .map(|out| classify(&out))
                    };
                    match projection {
                        Some(projection) => {
                            println!("{}: {kind} projected: {projection}", path.display())
                        }
                        None => println!("{}: {kind}", path.display()),
                    }
                }
                Err(error) => {
                    errors += 1;
                    println!(
                        "{}: error {} {:?}",
                        path.display(),
                        error.stage as u8,
                        error.message
                    );
                }
            }
        }
        println!(
            "SUMMARY bundles={} normal_calls={calls} normal_text_undeclared={text} normal_text_structural={structural} other_normal={other} errors={errors}",
            calls + text + structural + errors + other
        );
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
        // declared tool is text (round 2 of #1147). No declared list is set,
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
        let row = corpus_row("TC-011", "qwen38-27b");
        let text = row["fixture"]["text"].as_str().unwrap();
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
        config.schemas = Some(schemas.into());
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
        scalar.schemas = Some(schemas.into());
        let output = parse_native(
            scalar,
            "<tool_call>\n<function=echo>\n<parameter=text>\nnull\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("top-level string parse");
        assert_eq!(output.calls[0].arguments, r#"{"text":"null"}"#);
    }

    /// Review 2114 B1: a property with no declared `type` (or an empty schema)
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
        config.schemas = Some(schemas.into());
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
        absent.schemas = Some(schemas.into());
        let output = parse_native(
            absent,
            "<tool_call>\n<function=echo>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("untyped top-level parse");
        assert_eq!(output.calls[0].arguments, r#"{"value":42}"#);
    }

    #[test]
    fn typed_values_and_literal_strings() {
        for (family, expected) in [
            (
                "qwen38-27b",
                "{\"query\":\"x\",\"n\":42,\"flag\":true,\"nothing\":null}",
            ),
            (
                "glm53-nvfp4",
                "{\"query\":\"x\",\"n\":42,\"flag\":true,\"nothing\":null}",
            ),
            (
                "deepseek-v41-x4t",
                "{\"query\": \"x\", \"n\": 42, \"flag\": true, \"nothing\": null}",
            ),
        ] {
            let row = corpus_row("TC-015", family);
            let text = row["fixture"]["text"].as_str().unwrap();
            let output =
                parse_native(ParserConfig::new(family_format(family).unwrap()), text).unwrap();
            assert_eq!(output.calls[0].arguments, expected);
        }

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
    /// contract. The review fixture committed a string at the trailing space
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
                "review-2029 exact",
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
        let multi = corpus_row("TC-020", "qwen38-27b");
        let multi = multi["fixture"]["text"].as_str().unwrap();
        let all = parse_native(ParserConfig::new(format.clone()), multi).expect("parallel calls");
        assert!(all.calls.len() > 1, "the fixture has several calls");
        let mut config = ParserConfig::new(format.clone());
        config.allow_parallel = false;
        // #333: the second call is discarded and the first one is the result.
        let mut parser = NativeParser::new(config.clone());
        parser.feed(multi).expect("a second call is not an error");
        assert!(parser.is_complete());
        let first = parse_native(config, multi).expect("one call");
        assert_eq!(first.calls, all.calls[..1]);

        let one = corpus_row("TC-011", "qwen38-27b");
        let one = one["fixture"]["text"].as_str().unwrap();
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

        let compute = corpus_row("TC-026", "qwen38-27b");
        let compute = compute["fixture"]["text"].as_str().unwrap();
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

    /// #359: a `string="false"` value that is not one JSON value is kept as a
    /// string of its raw text; a valid one keeps its JSON type.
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
        // #364: a value may nest 126 levels; 127 or more is not a value.
        for (depth, typed) in [(126, true), (127, false), (200, false)] {
            let value = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            let output = parse_native(forced_dsml(false), &call(&value)).expect("deep value");
            let arguments: Value = serde_json::from_str(&output.calls[0].arguments).unwrap();
            assert_eq!(arguments["v"].is_array(), typed, "depth {depth}");
            assert_eq!(arguments["v"].is_string(), !typed, "depth {depth}");
        }
    }

    /// #364: the 1 MiB bound covers the name plus the whole argument object.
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
        let row = corpus_row("TC-013", "glm53-nvfp4");
        let text = row["fixture"]["text"].as_str().unwrap();
        let config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        let buffered = parse_native(config.clone(), text).unwrap();
        let (_, incremental) = parse_chunks(&config, &[&text[..5], &text[5..17], &text[17..]]);
        assert_eq!(incremental.unwrap(), buffered);
    }

    /// A deterministic 20,000-case frame fuzz. The same bytes must produce the
    /// same parsed call or typed error whether they arrive whole or split at
    /// random UTF-8 boundaries; no input may panic. This mirrors the review's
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
            config.schemas = Some(schemas.into());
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
        let mut published = Vec::new();
        parser.feed_coalesced_into(prefix, &mut published).expect("first argument is valid");
        assert!(!published.is_empty());
        assert!(!published.iter().any(|event| matches!(event, NativeEvent::ToolEnd { .. })));
        let failure = parser.feed_coalesced_into(suffix, &mut published).expect_err("duplicate argument");
        assert!(published.is_empty(), "a refused feed leaves no publishable events");
        assert!(failure.is_duplicate_parameter());
        assert_eq!(parse_native(config, &format!("{prefix}{suffix}")), Err(failure));
    }

    #[test]
    fn dsml_string_flag_keeps_published_text_even_when_the_schema_wants_a_number() {
        let mut config = ParserConfig::new(dsml_format(" "));
        config.schemas = Some(
            serde_json::Map::from_iter([(
                "lookup".to_owned(),
                serde_json::json!({"properties":{"id":{"type":"integer"}}}),
            )])
            .into(),
        );
        let (events, result) = parse_chunks(
            &config,
            &[
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                 <｜DSML｜ parameter name=\"id\" string=\"true\">12",
                "3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            ],
        );
        let expected = r#"{"id": "123"}"#;
        assert_eq!(result.unwrap().calls[0].arguments, expected);
        let mut streamed = String::new();
        for event in events {
            if let NativeEvent::ToolArguments { delta, .. } = event {
                streamed.push_str(&delta);
            }
        }
        assert_eq!(streamed, expected);
    }

    #[test]
    fn dsml_close_sizes_escaped_arguments_without_reserving_overwritten_bytes() {
        let body = "行\"\\\n".repeat(128);
        let parameter = "<｜DSML｜ parameter name=\"src\" string=\"true\">";
        let close = "</｜DSML｜ parameter>";
        for overwrite in [false, true] {
            let mut parser = NativeParser::new(ParserConfig::new(dsml_format(" ")));
            parser
                .feed("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">")
                .unwrap();
            parser.feed(&format!("{parameter}{body}{close}")).unwrap();
            if overwrite {
                parser.feed(&format!("{parameter}x{close}")).unwrap();
            }
            parser
                .feed("</｜DSML｜ invoke></｜DSML｜ calls>")
                .unwrap();
            let output = parser.finish().unwrap();
            let arguments = &output.calls[0].arguments;
            let retained = if overwrite { "x" } else { &body };
            assert_eq!(
                arguments,
                &format!("{{\"src\": {}}}", serde_json::to_string(retained).unwrap())
            );
            if overwrite {
                assert!(
                    arguments.capacity() < body.len(),
                    "retained allocation for a discarded value"
                );
            }
        }
    }

    #[test]
    fn dsml_quoted_literal_matches_streamed_arguments() {
        let mut config = ParserConfig::new(dsml_format(" "));
        config.schemas = Some(
            serde_json::Map::from_iter([(
                "lookup".to_owned(),
                serde_json::json!({"properties": {"city": {"type": ["object", "string"]}}}),
            )])
            .into(),
        );
        // Identical value bytes: only the DSML flag decides whether the
        // quotes belong to the city name or delimit a JSON string.
        for (flag, expected) in [
            ("true", r#"{"city": "\"東京\""}"#),
            ("false", r#"{"city": "東京"}"#),
        ] {
            let text = OFFICIAL_DSML_ONE
                .replace("string=\"true\"", &format!("string=\"{flag}\""))
                .replace("東京", "\"東京\"");
            let segments = dsml_added_segments(&text);
            let mut parser = NativeParser::new(config.clone());
            let mut streamed = String::new();
            let mut events = Vec::new();
            for segment in &segments {
                parser
                    .feed_coalesced_segments_into(
                        std::iter::once((segment.text.as_str(), segment.added)),
                        &mut events,
                    )
                    .unwrap();
                for event in events.drain(..) {
                    if let NativeEvent::ToolArguments { delta, .. } = event {
                        streamed.push_str(&delta);
                    }
                }
            }
            assert_eq!(streamed, expected, "streamed string={flag}");
            let buffered = parse_native_segments(config.clone(), &segments).unwrap();
            assert_eq!(
                buffered.calls[0].arguments, expected,
                "buffered string={flag}"
            );
            // The sampler's mask-only parse charges the same serialized
            // argument bytes as the buffered call at its size boundary.
            for (limit, accepted) in [(expected.len(), true), (expected.len() - 1, false)] {
                let mut bounded = config.clone();
                bounded.max_arguments_bytes = limit;
                let mut mask = NativeParser::new_mask_only(bounded.clone());
                let result = segments.iter().try_for_each(|s| {
                    mask.feed_kind(&s.text, s.added).map(|_| ())
                });
                assert_eq!(result.is_ok(), accepted, "mask string={flag}, limit={limit}");
                assert_eq!(
                    parse_native_segments(bounded, &segments).is_ok(),
                    accepted,
                    "buffered string={flag}, limit={limit}"
                );
            }
        }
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

    /// The publication sink recycles event payload buffers. Reuse must never
    /// leak, truncate or duplicate a published byte: every chunking of one
    /// complete DSML turn has to publish the same channels and arguments.
    #[test]
    fn recycled_publication_payloads_keep_every_streamed_byte() {
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".into(), "compute".into()]);
        let marker = "\u{ff5c}\u{200b}DSML\u{ff5c}";
        let text = format!(
            "<think>check the repository state</think>\n\
             Before the calls: prose 東京.\n\
             <{marker} calls><{marker} invoke name=\"lookup\">\
             <{marker} parameter name=\"city\" string=\"true\">Tokyo 東京 😀</{marker} parameter>\
             <{marker} parameter name=\"limit\" string=\"false\">12</{marker} parameter>\
             </{marker} invoke><{marker} invoke name=\"compute\">\
             <{marker} parameter name=\"expression\" string=\"true\">1+1</{marker} parameter>\
             </{marker} invoke></{marker} calls>"
        );
        let whole = parse_native(config.clone(), &text).expect("whole DSML turn");
        for step in [1usize, 5, 17, 128] {
            let mut parser = NativeParser::new(config.clone());
            let mut events = Vec::new();
            let (mut reasoning, mut content) = (String::new(), String::new());
            let mut names = Vec::new();
            let mut arguments = std::collections::BTreeMap::<usize, String>::new();
            let mut offset = 0usize;
            while offset < text.len() {
                let mut end = (offset + step).min(text.len());
                while !text.is_char_boundary(end) {
                    end += 1;
                }
                parser
                    .feed_coalesced_into(&text[offset..end], &mut events)
                    .expect("streamed DSML feed");
                for event in &events {
                    match event {
                        NativeEvent::Reasoning(piece) => reasoning.push_str(piece),
                        NativeEvent::Content(piece) => content.push_str(piece),
                        NativeEvent::ToolBegin { name, .. } => names.push(name.clone()),
                        NativeEvent::ToolArguments { index, delta } => {
                            arguments.entry(*index).or_default().push_str(delta);
                        }
                        NativeEvent::ToolEnd { .. } => {}
                    }
                }
                parser.recycle_publication(&mut events);
                offset = end;
            }
            parser
                .flush_final_text(&mut events)
                .expect("streamed DSML flush");
            for event in &events {
                match event {
                    NativeEvent::Reasoning(piece) => reasoning.push_str(piece),
                    NativeEvent::Content(piece) => content.push_str(piece),
                    NativeEvent::ToolBegin { name, .. } => names.push(name.clone()),
                    NativeEvent::ToolArguments { index, delta } => {
                        arguments.entry(*index).or_default().push_str(delta);
                    }
                    NativeEvent::ToolEnd { .. } => {}
                }
            }
            parser.recycle_publication(&mut events);
            let output = parser.finish().expect("streamed DSML finish");
            assert_eq!(
                reasoning,
                output.reasoning.as_deref().unwrap_or_default(),
                "step {step}: reasoning"
            );
            assert_eq!(
                content,
                output.content.as_deref().unwrap_or_default(),
                "step {step}: content"
            );
            assert_eq!(
                names,
                output
                    .calls
                    .iter()
                    .map(|call| call.name.clone())
                    .collect::<Vec<_>>(),
                "step {step}: call names"
            );
            for (index, call) in output.calls.iter().enumerate() {
                assert_eq!(
                    arguments.get(&index).map(String::as_str).unwrap_or(""),
                    call.arguments,
                    "step {step}: call {index} arguments"
                );
            }
            assert_eq!(
                output,
                whole,
                "step {step}: the streamed turn equals a whole parse"
            );
        }
    }

    fn parse_chunked_with_max_buf(
        config: ParserConfig,
        text: &str,
        step: usize,
    ) -> (Result<ParsedOutput, NativeParseError>, usize) {
        let mut parser = NativeParser::new(config);
        let mut max_buf = 0usize;
        let mut offset = 0usize;
        while offset < text.len() {
            let mut end = (offset + step).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            if let Err(err) = parser.feed(&text[offset..end]) {
                return (Err(err), max_buf.max(parser.buf.len()));
            }
            max_buf = max_buf.max(parser.buf.len());
            offset = end;
        }
        (parser.finish(), max_buf)
    }

    #[test]
    fn dsml_text_frame_unterminated_invoke_respects_lookahead_bound_across_splits() {
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        config.max_call_bytes = Some(96);

        // First undeclared invoke turns the outer frame into `frame_text = true`
        // (`step_dsml_text_frame`). A subsequent unterminated invoke opener
        // exceeding `max_call_bytes` must flush boundedly as text and still
        // close the outer frame so a following real call parses cleanly.
        let long_junk = "x".repeat(2048);
        let text = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fake\"></｜DSML｜ invoke>\
             <｜DSML｜ invoke name=\"nope\" attr=\"{long_junk}</｜DSML｜ calls>\
             <｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
             <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\
             </｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let whole = parse_native(config.clone(), &text).expect("whole text-frame parse");
        assert_eq!(whole.calls.len(), 1);
        assert_eq!(whole.calls[0].name, "lookup");
        assert_eq!(whole.calls[0].arguments, r#"{"city": "Paris"}"#);
        assert!(whole
            .content
            .as_deref()
            .is_some_and(|c| c.contains(&long_junk)));

        for step in [1usize, 3, 7, 19, 64] {
            let (res, max_buf) = parse_chunked_with_max_buf(config.clone(), &text, step);
            let streamed = res.expect("chunked text-frame parse");
            assert_eq!(streamed, whole, "step {step}: chunk parity");
            assert!(
                max_buf <= 96 + step + 32,
                "step {step}: step_dsml_text_frame must bound buf (got {max_buf})"
            );
        }
    }

    #[test]
    fn dsml_text_invoke_nested_outer_respects_lookahead_bound_across_splits() {
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        config.max_call_bytes = Some(96);

        // Inside an undeclared invoke (`Mode::DsmlTextInvoke`), an outer opener
        // followed by prose (including `<` in Rust code) exceeding
        // `dsml_lookahead_bound()` must flush boundedly as content without
        // waiting indefinitely or growing `self.buf` unboundedly.
        let filler = "Vec<T> && a < b; ".repeat(200);
        let text = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fake\">\
             <｜DSML｜ calls>{filler}</｜DSML｜ invoke></｜DSML｜ calls>\
             <｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
             <｜DSML｜ parameter name=\"q\" string=\"true\">ok</｜DSML｜ parameter>\
             </｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let whole = parse_native(config.clone(), &text).expect("whole text-invoke parse");
        assert_eq!(whole.calls.len(), 1);
        assert_eq!(whole.calls[0].name, "lookup");
        assert!(whole.content.as_deref().is_some_and(|c| c.contains(&filler)));

        for step in [1usize, 3, 7, 19, 64] {
            let (res, max_buf) = parse_chunked_with_max_buf(config.clone(), &text, step);
            let streamed = res.expect("chunked text-invoke parse");
            assert_eq!(streamed, whole, "step {step}: chunk parity");
            assert!(
                max_buf <= 96 + step + 32,
                "step {step}: step_dsml_text_invoke must bound buf (got {max_buf})"
            );
        }

        // Sweep tiny bounds around the opener length and exact marker offset to
        // verify chunk-boundary invariance at every boundary.
        let opener = "<｜DSML｜ calls>";
        let pad = "a".repeat(20);
        let boundary_text = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fake\">{opener}{pad}\
             <｜DSML｜ invoke name=\"lookup\">\
             <｜DSML｜ parameter name=\"k\" string=\"true\">v</｜DSML｜ parameter>\
             </｜DSML｜ invoke></｜DSML｜ calls>"
        );
        for bound in [
            0usize,
            1,
            opener.len() - 1,
            opener.len(),
            opener.len() + 1,
            opener.len() + pad.len() - 1,
            opener.len() + pad.len(),
            opener.len() + pad.len() + 1,
            128,
        ] {
            let mut cfg = config.clone();
            cfg.max_call_bytes = Some(bound);
            let whole_b = parse_native(cfg.clone(), &boundary_text);
            for step in [1usize, 3, 11] {
                let (streamed_b, _) =
                    parse_chunked_with_max_buf(cfg.clone(), &boundary_text, step);
                assert_eq!(
                    streamed_b, whole_b,
                    "bound {bound}, step {step}: whole vs chunked parity"
                );
            }
        }
    }

    #[test]
    fn dsml_value_held_inner_header_preserves_exact_bounds_and_parity() {
        let mut config = ParserConfig::new(dsml_format(" "));
        config.declared_tools = Some(vec!["write".to_owned()]);
        config.max_arguments_bytes = 2048;

        // 1) Long inner `<｜DSML｜ parameter ...>` inside a string value
        //    exercises the `Mode::DsmlValue` `held_until_gt` fast-path and
        //    still produces bit-exact output across small chunk steps.
        let inner_attr = "a".repeat(1500);
        let valid = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"write\">\
             <｜DSML｜ parameter name=\"body\" string=\"true\">\
             <｜DSML｜ parameter name=\"{inner_attr}\">nested</｜DSML｜ parameter>\
             </｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let whole = parse_native(config.clone(), &valid).expect("valid nested dsml value");
        assert_eq!(whole.calls.len(), 1);
        for step in [1usize, 4, 17] {
            let (res, _) = parse_chunked_with_max_buf(config.clone(), &valid, step);
            assert_eq!(
                res.expect("chunked nested dsml value"),
                whole,
                "step {step}: parity"
            );
        }

        // 2) Unterminated inner `<｜DSML｜ invoke ...` exceeding
        //    `max_arguments_bytes` still fails with `OVER_BOUND` identically in
        //    whole and chunked parses.
        let over_attr = "b".repeat(2049);
        let over = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"write\">\
             <｜DSML｜ parameter name=\"body\" string=\"true\">\
             <｜DSML｜ invoke name=\"{over_attr}\
             </｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let whole_err = parse_native(config.clone(), &over).expect_err("over bound");
        assert_eq!(whole_err.message, OVER_BOUND);
        for step in [1usize, 4, 17] {
            let (res, _) = parse_chunked_with_max_buf(config.clone(), &over, step);
            let err = res.expect_err("chunked over bound");
            assert_eq!(err.message, OVER_BOUND, "step {step}: exact OVER_BOUND");
        }
    }

    #[test]
    fn glm_args_malformed_prose_drains_bounded_and_preserves_error_kinds() {
        let mut config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        config.declared_tools = Some(vec!["lookup".to_owned()]);
        let prose = "unexpected prose token ".repeat(1500);
        let prefix = "<tool_call>lookup<arg_key>q</arg_key><arg_value>1</arg_value>";

        for (tail, expected) in [
            ("</tool_call>", CONTRADICTORY),
            ("<arg_key>b</arg_key>", AMBIGUOUS),
            ("</arg_value>", AMBIGUOUS),
            ("</arg_key>", AMBIGUOUS),
            ("", INCOMPLETE),
        ] {
            let text = format!("{prefix}{prose}{tail}");
            let whole_err = parse_native(config.clone(), &text).expect_err("malformed glm args");
            assert_eq!(whole_err.message, expected, "tail {tail:?}: whole error");

            for step in [3usize, 8, 64] {
                let (res, max_buf) = parse_chunked_with_max_buf(config.clone(), &text, step);
                let err = res.expect_err("chunked malformed glm args");
                assert_eq!(err.message, expected, "tail {tail:?} step {step}: error");
                assert!(
                    max_buf <= "</tool_call>".len() + step,
                    "tail {tail:?} step {step}: GlmArgs must keep buf O(1) (got {max_buf})"
                );
            }
        }
    }

    #[test]
    fn qwen_and_dsml_held_headers_preserve_chunk_parity() {
        let long_name = "x".repeat(512);

        // Qwen: undeclared long function header + trailing declared call with long param name.
        let mut qcfg = ParserConfig::new(NativeToolFormat::QwenCoder {
            wrapping_newlines: false,
            terminal_markers: Vec::new(),
        });
        qcfg.declared_tools = Some(vec!["lookup".to_owned()]);
        let qtext = format!(
            "<tool_call><function=fake_{long_name}></function>\
             <function=lookup><parameter=key_{long_name}>val</parameter></function></tool_call>"
        );
        let qwhole = parse_native(qcfg.clone(), &qtext).expect("whole qwen");
        assert_eq!(qwhole.calls.len(), 1);
        for step in [1usize, 3, 17] {
            let (res, _) = parse_chunked_with_max_buf(qcfg.clone(), &qtext, step);
            assert_eq!(res.expect("chunked qwen"), qwhole, "qwen step {step}");
        }

        // DSML: bare invoke with long attribute list + framed invoke with long attribute list.
        let mut dcfg = ParserConfig::new(dsml_format(" "));
        dcfg.declared_tools = Some(vec!["lookup".to_owned()]);
        let dtext = format!(
            "<｜DSML｜ invoke extra=\"{long_name}\" name=\"lookup\">\
             <｜DSML｜ parameter name=\"k\" string=\"true\">1</｜DSML｜ parameter>\
             </｜DSML｜ invoke>\
             <｜DSML｜ calls><｜DSML｜ invoke extra=\"{long_name}\" name=\"lookup\">\
             <｜DSML｜ parameter name=\"k\" string=\"true\">2</｜DSML｜ parameter>\
             </｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let dwhole = parse_native(dcfg.clone(), &dtext).expect("whole dsml");
        assert_eq!(dwhole.calls.len(), 2);
        for step in [1usize, 3, 17] {
            let (res, _) = parse_chunked_with_max_buf(dcfg.clone(), &dtext, step);
            assert_eq!(res.expect("chunked dsml"), dwhole, "dsml step {step}");
        }
    }
