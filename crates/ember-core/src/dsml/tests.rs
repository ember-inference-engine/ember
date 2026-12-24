//! The `dsml` tests, moved out of `dsml.rs` unchanged.
    use super::*;

    fn vendor(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vendor/deepseek-encoder/tests")
            .join(name);
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    }

    fn vector(index: u32) -> (Case, String) {
        let doc: Json = serde_json::from_str(&vendor(&format!("test_input_{index}.json"))).unwrap();
        let case = Case::from_vector(&doc, " ").unwrap();
        let output = vendor(&format!("test_output_{index}.txt"));
        (case, output)
    }

    #[test]
    fn official_vectors_render_byte_for_byte() {
        for index in 1..=5 {
            let (case, want) = vector(index);
            let got = DsmlEncoder::default().render_case(&case).unwrap();
            if got != want {
                eprintln!("--- vector {index} want ---\n{want}\n--- got ---\n{got}");
            }
            assert_eq!(got, want, "official vector {index} differs");
        }
    }

    fn golden(case: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/chat_goldens/dsv41")
            .join(format!("{case}.txt"));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    }

    fn weather_tool() -> Json {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city — 天気. <b> & 'x'",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name, e.g. Zürich 😀"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["location"]
                }
            }
        })
    }

    #[test]
    fn successive_tool_menus_preserve_schema_order_and_control_offsets() {
        let encoder = DsmlEncoder::default();
        let opts = RenderOptions::default();
        for schema in [r#"{"a":0.0,"b":1}"#, r#"{"b":1,"a":0.0}"#, r#"{"b":1,"a":-0.0}"#] {
            let mut tool = weather_tool();
            tool["function"]["parameters"] = serde_json::from_str(schema).unwrap();
            let menu = [tool];
            for system in ["short", "longer system message", "offset on cache hit"] {
                let messages = [Message::system(system), Message::user("weather?")];
                let fresh = DsmlEncoder::default().render_prompt(&messages, Some(&menu), &opts).unwrap();
                let reused = encoder.render_prompt(&messages, Some(&menu), &opts).unwrap();
                assert_eq!(reused, fresh);
            }
        }
        assert!(encoder.render_prompt(&[Message::user("x")], Some(&[Json::Null]), &opts).is_err());
    }

    #[test]
    fn prepared_tool_menu_survives_concurrent_replacement() {
        let encoder = DsmlEncoder::default();
        let menu = [weather_tool()];
        let mut other = menu.clone();
        other[0]["function"]["name"] = Json::from("another_function");
        let render = |tools: &[Json]| {
            let mut block = Out::default();
            encoder.append_serving_tools(&mut block, encoder.prepare_serving_tools(tools)).unwrap();
            block
        };
        let expected = render(&menu);
        render(&menu);

        // Interleave another render after the hit sized its destination but
        // before it copied the block. Neither the mutex nor the slot is pinned.
        let prepared = encoder.prepare_serving_tools(&menu);
        assert!(matches!(&prepared, ServingMenu::Cached(_)));
        render(&other);
        render(&other);
        assert!(matches!(encoder.prepare_serving_tools(&other), ServingMenu::Cached(_)));

        let mut actual = Out::default();
        encoder.append_serving_tools(&mut actual, prepared).unwrap();
        assert_eq!(actual.text, expected.text);
        assert_eq!(actual.special_ranges, expected.special_ranges);
    }

    /// One golden case in ember's serving shape, mirroring the oracle's case
    /// definitions in `tools/chat-goldens/generate.py` one for one.
    struct Serving {
        messages: Vec<Message>,
        tools: Option<Vec<Json>>,
        opts: crate::chat::RenderOptions,
    }

    fn serving(case: &str) -> Serving {
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        // The golden corpus pins the official chat-mode cases explicitly; the
        // `think` cases below opt back in. Serving's default is thinking (see
        // `the_serving_default_is_thinking_and_explicit_chat_stays_chat`).
        opts.enable_thinking = Some(false);
        let mut think = || {
            opts.enable_thinking = Some(true);
        };
        match case {
            "plain" => Serving {
                messages: vec![Message::user("Hello there!")],
                tools: None,
                opts,
            },
            "system" => {
                think();
                Serving {
                    messages: vec![
                        Message::system("You are a helpful assistant."),
                        Message::user("What is 2+2?"),
                    ],
                    tools: None,
                    opts,
                }
            }
            "assistant_reasoning" => {
                think();
                let mut reply = Message::assistant("The Moon pulls the oceans.");
                reply.reasoning = Some("Tides come from gravity.".into());
                Serving {
                    messages: vec![
                        Message::user("Explain tides."),
                        reply,
                        Message::user("And the Sun?"),
                    ],
                    tools: None,
                    opts,
                }
            }
            "tool_history" => {
                think();
                let mut call = Message::assistant("");
                call.tool_calls = vec![crate::chat::ToolCallMessage {
                    id: Some("call_1".into()),
                    name: "get_weather".into(),
                    arguments: serde_json::json!({
                        "location": "Zürich",
                        "unit": "celsius",
                        "note": "emoji 😀 <tag> & 'quote'"
                    }),
                }];
                let mut result = Message::user("{\"temp\": 21, \"sky\": \"晴れ\"}");
                result.role = "tool".into();
                result.tool_call_id = Some("call_1".into());
                Serving {
                    messages: vec![Message::user("What's the weather in Zürich?"), call, result],
                    tools: None,
                    opts,
                }
            }
            "tools_prompt" => {
                think();
                Serving {
                    messages: vec![
                        Message::system("You are a helpful assistant."),
                        Message::user("What's the weather?"),
                    ],
                    tools: Some(vec![weather_tool()]),
                    opts,
                }
            }
            "empty_tools" => Serving {
                messages: vec![Message::user("What's the weather?")],
                tools: Some(Vec::new()),
                opts,
            },
            "image_prompt" => Serving {
                messages: vec![Message::user(
                    "See this:\u{0}EMBER_IMAGE_0\u{0}and that:\u{0}EMBER_IMAGE_1\u{0}what are they?",
                )],
                tools: None,
                opts,
            },
            other => panic!("unknown dsml golden case {other}"),
        }
    }

    /// The no-op fast path must render exactly the transformed path's bytes.
    /// The gate is the post-transform identity, not the fixture: the ordinary
    /// serving shapes take the fast path, while a tool turn, two adjacent user
    /// turns and structured content take the full path.
    ///
    /// This fails before the change because `run_transformed` and
    /// `needs_preprocessing` do not exist; the golden test
    /// `renders_the_serving_prompt_like_the_goldens` remains the byte gate for
    /// both paths.
    #[test]
    fn a_serving_fast_path_renders_the_transformed_path_byte_for_byte() {
        let encoder = DsmlEncoder::default();
        for case in [
            "plain",
            "system",
            "assistant_reasoning",
            "tools_prompt",
            "empty_tools",
            "image_prompt",
        ] {
            let spec = serving(case);
            let spec_case =
                Case::from_serving(&spec.messages, spec.tools.as_deref(), &spec.opts, " ").unwrap();
            let reference = encoder
                .run_transformed(&spec_case)
                .unwrap_or_else(|error| panic!("{case}: transformed: {error}"));
            let got = encoder
                .render_prompt(&spec.messages, spec.tools.as_deref(), &spec.opts)
                .unwrap_or_else(|error| panic!("{case}: rendered: {error}"));
            assert_eq!(got, reference, "{case}: the fast path differs");
        }

        let plain = serving("plain");
        assert!(!needs_preprocessing(
            &Case::from_serving(&plain.messages, None, &plain.opts, " ").unwrap()
        ));
        let tool = serving("tool_history");
        assert!(needs_preprocessing(
            &Case::from_serving(&tool.messages, None, &tool.opts, " ").unwrap()
        ));
        let merged = vec![Message::user("one"), Message::user("two")];
        assert!(needs_preprocessing(
            &Case::from_serving(&merged, None, &plain.opts, " ").unwrap()
        ));
        let structured = vec![DsmlMessage {
            role: "user".into(),
            content: Content::Blocks(vec![Block::Text("one".into())]),
            ..DsmlMessage::default()
        }];
        assert!(needs_preprocessing(&Case {
            messages: structured,
            recipe_serving: true,
            ..Case::default()
        }));
    }

    #[test]
    fn renders_the_serving_prompt_like_the_goldens() {
        for case in [
            "plain",
            "system",
            "assistant_reasoning",
            "tool_history",
            "tools_prompt",
            "empty_tools",
            "image_prompt",
        ] {
            let spec = serving(case);
            let encoder = DsmlEncoder::default();
            let mut got = encoder
                .render(&spec.messages, spec.tools.as_deref(), &spec.opts)
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            if case == "image_prompt" {
                // The serving path swaps each sentinel for the family's
                // image block after rendering; the golden pins the result.
                for index in 0..2 {
                    let placeholder = crate::chat::image_placeholder(index);
                    let (block, _) = crate::chat::image_block(crate::chat::ChatFormat::DeepSeek, 0);
                    got = got.replace(&placeholder, &block);
                }
            }
            let want = golden(case);
            if got != want {
                eprintln!("--- {case} want ---\n{want}\n--- got ---\n{got}");
            }
            assert_eq!(got, want, "golden case {case} differs");
        }
    }

    /// The serving encoder writes the official `<｜image｜>` marker; only the
    /// full vendored `encoding.py` vectors keep the legacy
    /// `<｜deepseek_image｜>` spelling. The HTTP route also substitutes the
    /// marker for the checkpoint id, but the encoder API is reachable on its
    /// own, so the spelling must be right there too.
    #[test]
    fn the_serving_encoder_spells_the_official_image_marker() {
        let case = Case {
            messages: vec![DsmlMessage {
                role: "user".into(),
                content: Content::Blocks(vec![
                    Block::Text("look:".into()),
                    Block::Image {
                        url: "data:image/png;base64,AAAA".into(),
                    },
                ]),
                ..DsmlMessage::default()
            }],
            ..Case::default()
        };
        let encoder = DsmlEncoder::default();
        let mut serving = case.clone();
        serving.recipe_serving = true;
        let rendered = encoder.render_case(&serving).unwrap();
        assert!(
            rendered.contains("<｜image｜>"),
            "serving writes the official marker: {rendered:?}"
        );
        assert!(
            !rendered.contains("<｜deepseek_image｜>"),
            "serving does not write the legacy marker: {rendered:?}"
        );
        let rendered = encoder.render_case(&case).unwrap();
        assert!(
            rendered.contains("<｜deepseek_image｜>"),
            "the vendored vectors keep their byte-for-byte spelling: {rendered:?}"
        );
    }

    /// The serving default is the official runtime's thinking mode; an
    /// explicit control still selects chat. This is the regression that keeps
    /// the encoder from silently rendering `</think>` (a thinking-closed prompt)
    /// when a client sends no switch, which is what the GSM8K harness does.
    #[test]
    fn the_serving_default_is_thinking_and_explicit_chat_stays_chat() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        let messages = [Message::user("Hello there!")];
        let thinking = encoder.render(&messages, None, &opts).unwrap();
        assert_eq!(
            thinking,
            concat!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ",
                "(range 1-100, the higher the value, the more thorough the reasoning)",
                "\n\n<｜User｜>Hello there!<｜Assistant｜><think>"
            )
        );
        let chat = crate::chat::RenderOptions {
            enable_thinking: Some(false),
            ..opts.clone()
        };
        let rendered = encoder.render(&messages, None, &chat).unwrap();
        assert_eq!(rendered, golden("plain"));
        let explicit = crate::chat::RenderOptions {
            enable_thinking: Some(true),
            ..opts.clone()
        };
        assert_eq!(
            encoder.render(&messages, None, &explicit).unwrap(),
            thinking
        );
    }

    #[test]
    fn official_vector_goldens_match_the_corpus() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/chat_goldens/dsv41");
        for index in 1..=5 {
            let input =
                std::fs::read_to_string(dir.join(format!("official_{index}.json"))).unwrap();
            let doc: Json = serde_json::from_str(&input).unwrap();
            let case = Case::from_vector(&doc, " ").unwrap();
            let got = DsmlEncoder::default().render_case(&case).unwrap();
            let want = std::fs::read_to_string(dir.join(format!("official_{index}.txt"))).unwrap();
            assert_eq!(got, want, "official vector {index} differs from the corpus");
        }
    }

    #[test]
    fn the_asset_document_is_schema_valid() {
        let doc: Json = serde_json::from_str(include_str!(
            "../../../../fixtures/deepseek-encoder/deepseek_encoder.json"
        ))
        .unwrap();
        let encoder = DsmlEncoder::from_asset_doc(&doc).unwrap();
        assert_eq!(encoder.tag_separator(), " ");
        assert_eq!(
            encoder.tag_separator(),
            DsmlEncoder::default().tag_separator()
        );
    }

    /// The raw-export fallback must be the exact document `flarepack
    /// dsv41-encoder` writes: 303 bytes, sha256 `c992bb5f…`. The fixture is
    /// the packager's canonical output, so a change to either the constant or
    /// the fixture fails here instead of silently changing the prompt format.
    #[test]
    fn the_builtin_encoder_document_equals_the_packager_asset() {
        assert_eq!(BUILTIN_ENCODER_ASSET.len(), BUILTIN_ENCODER_ASSET_LEN);
        assert_eq!(
            hex::encode(crate::crypto::sha256(BUILTIN_ENCODER_ASSET)),
            BUILTIN_ENCODER_ASSET_SHA256
        );
        assert_eq!(
            BUILTIN_ENCODER_ASSET,
            include_bytes!("../../../../fixtures/deepseek-encoder/deepseek_encoder.official.json")
        );
        let encoder = DsmlEncoder::from_builtin_asset();
        assert_eq!(encoder.tag_separator(), " ");
    }

    #[test]
    fn an_asset_document_with_drifted_keys_or_pins_refuses() {
        let bad = serde_json::json!({
            "schema": "deepseek-encoder/2",
            "encoder": "deepseek-v4.1",
            "chat_template": "<｜Assistant｜>"
        });
        let err = DsmlEncoder::from_asset_doc(&bad).unwrap_err().to_string();
        assert!(err.contains("unknown key"), "{err}");
        let wrong_pin = serde_json::json!({
            "schema": "deepseek-encoder/2",
            "encoder": "deepseek-v4.1",
            "reference_sha256": &"0".repeat(64),
        });
        let err = DsmlEncoder::from_asset_doc(&wrong_pin)
            .unwrap_err()
            .to_string();
        assert!(err.contains("drifted"), "{err}");
        let wrong_id = serde_json::json!({
            "schema": "deepseek-encoder/2",
            "encoder": "deepseek-v3",
        });
        let err = DsmlEncoder::from_asset_doc(&wrong_id)
            .unwrap_err()
            .to_string();
        assert!(err.contains("deepseek-v4.1"), "{err}");
        let wrong_schema = serde_json::json!({"schema": "deepseek-encoder/9"});
        let err = DsmlEncoder::from_asset_doc(&wrong_schema)
            .unwrap_err()
            .to_string();
        assert!(err.contains("deepseek-encoder/2"), "{err}");
    }

    #[test]
    fn tools_without_a_leading_system_message_insert_an_empty_system_turn() {
        let opts = crate::chat::RenderOptions::default();
        let rendered = DsmlEncoder::default()
            .render(
                &[Message::user("What's the weather?")],
                Some(&[weather_tool()]),
                &opts,
            )
            .unwrap();
        assert!(
            rendered.starts_with(concat!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ",
                "(range 1-100, the higher the value, the more thorough the reasoning)\n\n\n\n## Tools\n"
            )),
            "{rendered}"
        );
    }

    #[test]
    fn a_user_supplied_image_marker_is_plain_text_when_serving() {
        let opts = crate::chat::RenderOptions::default();
        let rendered = DsmlEncoder::default()
            .render(
                &[Message::user(
                    "look: <｜deepseek_image｜> and <｜image｜> literally",
                )],
                None,
                &opts,
            )
            .unwrap();
        // The official encoder pushes user text as plain text, so the marker
        // spelling survives verbatim and is encoded without the added
        // vocabulary (asserted by the golden row). It is not a control token.
        assert!(rendered.contains("<｜deepseek_image｜>"), "{rendered}");
        assert!(rendered.contains("<｜image｜>"), "{rendered}");
    }

    #[test]
    fn the_reference_vector_still_refuses_a_user_supplied_image_marker() {
        let case = Case::from_vector(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "look: <｜deepseek_image｜>"}],
                "thinking_mode": "chat"
            }),
            " ",
        )
        .expect("vector");
        let err = DsmlEncoder::default()
            .render_case(&case)
            .unwrap_err()
            .to_string();
        assert!(err.contains("image special token"), "{err}");
        // The error must not quote the control spelling it refused.
        assert!(!err.contains("<｜deepseek_image｜>"), "{err}");
        assert!(!err.contains("<｜image｜>"), "{err}");
    }

    /// A continuation that starts from a proven prefix must render the same
    /// bytes as the full conversation, at every message boundary of every
    /// serving golden shape that takes the identity path.
    #[test]
    fn a_continuation_renders_the_full_conversation_byte_for_byte() {
        let encoder = DsmlEncoder::default();
        for case in [
            "plain",
            "system",
            "assistant_reasoning",
            "tools_prompt",
            "empty_tools",
        ] {
            let spec = serving(case);
            let full_case =
                Case::from_serving(&spec.messages, spec.tools.as_deref(), &spec.opts, " ")
                    .expect("full case");
            assert!(
                !needs_preprocessing(&full_case),
                "{case}: the test's full shape must take the identity path"
            );
            let full = encoder.run(&full_case).expect("full render");
            for split in 1..spec.messages.len() {
                let prefix_case = Case::from_serving(
                    &spec.messages[..split],
                    spec.tools.as_deref(),
                    &spec.opts,
                    " ",
                )
                .expect("prefix case");
                let prefix_render = encoder.run(&prefix_case).expect("prefix render");
                let replay_end = prefix_render.replay_end.expect("a serving prefix header");
                let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
                assert_eq!(
                    prefix_render.text.get(cut..replay_end),
                    Some(BUILTIN_ASSISTANT_MARKER)
                );
                let prefix = RenderedPrefix {
                    text: prefix_render.text[..cut].to_owned(),
                    special_ranges: prefix_render
                        .special_ranges
                        .iter()
                        .filter(|range| range.end <= cut)
                        .cloned()
                        .collect(),
                    leading_system_end: prefix_render.leading_system_end,
                    start: prefix_case.messages.len(),
                };
                let continued = encoder
                    .render_prompt_continuing(
                        &spec.messages[split..],
                        prefix.start,
                        &spec.opts,
                        &prefix,
                        spec.messages[..split]
                            .last()
                            .map(|message| message.role.as_str()),
                        spec.tools.as_ref().is_some_and(|tools| !tools.is_empty()),
                    )
                    .unwrap_or_else(|error| {
                        panic!("{case} split {split}: the continuation renders: {error}")
                    });
                assert_eq!(
                    continued, full,
                    "{case} split {split}: the continuation differs from the full render"
                );
            }
        }
    }

    /// `continues_marker` is the `--exact-continue` evidence: it must hold
    /// exactly when the next turn's render of this turn's reply starts with
    /// this prompt byte for byte, so a checkpoint at the prompt's exact end is
    /// a prefix of the next prompt. Kept reasoning, an empty or absent
    /// reasoning string and chat mode keep the marker; dropped reasoning and a
    /// forced tool-call prefix do not.
    #[test]
    fn the_continue_evidence_holds_exactly_when_the_next_render_extends_the_prompt() {
        let encoder = DsmlEncoder::default();
        let options = |thinking: bool, keep: Option<bool>, forced: bool| {
            let mut opts = crate::chat::RenderOptions::default();
            opts.style.format = crate::chat::ChatFormat::DeepSeek;
            opts.enable_thinking = Some(thinking);
            opts.preserve_thinking = keep;
            opts.tool_choice_required = forced;
            opts
        };
        let cases = [
            (
                "thinking, tools",
                options(true, None, false),
                true,
                Some("Check the sky."),
                true,
            ),
            (
                "thinking, tools, empty reasoning",
                options(true, None, false),
                true,
                Some(""),
                true,
            ),
            (
                "thinking, tools, no reasoning",
                options(true, None, false),
                true,
                None,
                true,
            ),
            (
                "thinking, kept",
                options(true, Some(true), false),
                false,
                Some("Tides."),
                true,
            ),
            (
                "thinking, dropped",
                options(true, None, false),
                false,
                Some("Tides."),
                false,
            ),
            ("chat", options(false, None, false), false, None, true),
            ("chat, tools", options(false, None, false), true, None, true),
            (
                "forced tool choice",
                options(true, None, true),
                true,
                Some("Call it."),
                false,
            ),
        ];
        for (label, opts, with_tools, reasoning, expected) in cases {
            let tools = with_tools.then(|| vec![weather_tool()]);
            let first = vec![
                Message::system("You are a helpful assistant."),
                Message::user("What's the weather?"),
            ];
            let prompt = encoder
                .render_prompt(&first, tools.as_deref(), &opts)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(prompt.continues_marker, expected, "{label}: first turn");
            let mut reply = Message::assistant("It is sunny.");
            reply.reasoning = reasoning.map(str::to_owned);
            let mut next = first.clone();
            next.push(reply);
            next.push(Message::user("And tomorrow?"));
            let next_prompt = encoder
                .render_prompt(&next, tools.as_deref(), &opts)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(
                next_prompt.text.starts_with(&prompt.text),
                expected,
                "{label}: the next render extends the prompt exactly when the evidence holds"
            );
            assert_eq!(
                next_prompt.continues_marker, expected,
                "{label}: the evidence depends on the options, not on the history"
            );
        }
    }

    /// A user turn appended directly after a user turn is the text-only merge:
    /// the continuation writes the `\n\n` separator and the new body, not a
    /// second `<｜User｜>` marker.
    #[test]
    fn a_continuation_renders_the_text_only_user_merge() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(true);
        let previous = vec![
            Message::system("You are a coding assistant."),
            Message::user("Add 2 and 3."),
        ];
        let mut next = previous.clone();
        next.push(Message::user("Now double it."));
        next.push(Message::assistant("10"));
        next.push(Message::user("And the test?"));
        let full = encoder
            .render_prompt(&next, None, &opts)
            .expect("the merged conversation renders");
        let prefix_render = encoder
            .render_prompt(&previous, None, &opts)
            .expect("the prefix renders");
        let replay_end = prefix_render.replay_end.expect("header");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        let prefix = RenderedPrefix {
            text: prefix_render.text[..cut].to_owned(),
            special_ranges: prefix_render
                .special_ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: prefix_render.leading_system_end,
            start: previous.len(),
        };
        let continued = encoder
            .render_prompt_continuing(
                &next[previous.len()..],
                prefix.start,
                &opts,
                &prefix,
                Some("user"),
                false,
            )
            .expect("the merged continuation renders");
        assert_eq!(continued, full);
        assert!(
            continued.text.contains("Add 2 and 3.\n\nNow double it."),
            "the merge is one blank line, not a second marker: {:?}",
            continued.text
        );
        assert_eq!(
            continued.text.matches("<｜User｜>").count(),
            2,
            "the three user turns render as the system's two user blocks plus the merge: {:?}",
            continued.text
        );
    }

    /// A prefix that ends at the leading system preamble is extended by suffix
    /// system messages, and a non-system message closes it at the prefix end.
    /// The continuation matches the full render in both cases.
    #[test]
    fn a_system_only_prefix_extends_its_preamble_end() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(false);
        let first = vec![Message::system("Policy")];
        let prefix_render = encoder
            .render_prompt(&first, None, &opts)
            .expect("the system prefix renders");
        let replay_end = prefix_render.replay_end.expect("header");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        assert_eq!(
            prefix_render.leading_system_end,
            Some(cut),
            "a system-only first turn ends its preamble at the cut"
        );
        let prefix = RenderedPrefix {
            text: prefix_render.text[..cut].to_owned(),
            special_ranges: prefix_render
                .special_ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: prefix_render.leading_system_end,
            start: 1,
        };
        let suffix = vec![Message::system("More policy")];
        let mut all = first;
        all.extend(suffix.clone());
        let full = encoder
            .render_prompt(&all, None, &opts)
            .expect("the two-system prompt renders");
        let continued = encoder
            .render_prompt_continuing(&suffix, 1, &opts, &prefix, Some("system"), false)
            .expect("the system suffix continues");
        assert_eq!(continued, full);
        assert_eq!(
            continued.leading_system_end, full.leading_system_end,
            "the continuation extends the preamble across the suffix"
        );

        // The closing case: a user turn ends the preamble where the prefix
        // ended. Reporting None here disagreed with the fresh render's end.
        let suffix = vec![Message::user("Task")];
        let mut all = vec![Message::system("Policy")];
        all.extend(suffix.clone());
        let full = encoder
            .render_prompt(&all, None, &opts)
            .expect("the system-then-user prompt renders");
        let continued = encoder
            .render_prompt_continuing(&suffix, 1, &opts, &prefix, Some("system"), false)
            .expect("the user suffix continues");
        assert_eq!(continued, full);
        assert_eq!(
            continued.leading_system_end,
            Some(cut),
            "the closing suffix keeps the prefix's preamble end"
        );
    }

    /// A suffix the transforms would change is refused, so the caller falls
    /// back instead of publishing a prompt with a different structure.
    #[test]
    fn a_continuation_refuses_a_suffix_that_needs_preprocessing() {
        let encoder = DsmlEncoder::default();
        let mut opts = crate::chat::RenderOptions::default();
        opts.style.format = crate::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(false);
        let prefix_render = encoder
            .render_prompt(&[Message::user("Hello")], None, &opts)
            .expect("prefix");
        let replay_end = prefix_render.replay_end.expect("header");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        let prefix = RenderedPrefix {
            text: prefix_render.text[..cut].to_owned(),
            special_ranges: prefix_render
                .special_ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: prefix_render.leading_system_end,
            start: 1,
        };
        let mut tool_result = Message::user("{\"ok\": true}");
        tool_result.role = "tool".into();
        assert!(
            encoder
                .render_prompt_continuing(&[tool_result], 1, &opts, &prefix, Some("user"), false)
                .is_err(),
            "a tool result cannot follow a continuation without preprocessing"
        );
        let mut later_call = Message::user("");
        later_call.role = "assistant".into();
        later_call.tool_calls.push(crate::chat::ToolCallMessage {
            id: Some("later".into()),
            name: "lookup".into(),
            arguments: serde_json::json!({}),
        });
        assert!(encoder.render_prompt_continuing(
            &[Message::user("again"), later_call], 1, &opts, &prefix, Some("user"), false,
        ).is_err());
        assert!(
            encoder
                .render_prompt_continuing(
                    &[Message::user("again")],
                    2,
                    &opts,
                    &prefix,
                    Some("user"),
                    false,
                )
                .is_err(),
            "a start that disagrees with the prefix is a caller bug"
        );
    }

    #[test]
    fn an_invalid_reasoning_effort_refuses_by_name() {
        let with_effort = |effort: &str| crate::chat::RenderOptions {
            reasoning_effort: Some(effort.to_owned()),
            ..crate::chat::RenderOptions::default()
        };
        // `xhigh`, `medium`, `ultra`, `minimal` and `none` alias the protocol
        // levels; only an unknown string or an out-of-range integer refuses.
        for accepted in ["xhigh", "medium", "ultra", "minimal", "high", "low", "max"] {
            assert!(
                DsmlEncoder::default()
                    .render(&[Message::user("hi")], None, &with_effort(accepted))
                    .is_ok(),
                "{accepted} should parse"
            );
        }
        let err = DsmlEncoder::default()
            .render(&[Message::user("hi")], None, &with_effort("bogus"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("reasoning effort"), "{err}");
        assert!(DsmlEncoder::default()
            .render(&[Message::user("hi")], None, &with_effort("101"))
            .is_err());
    }

#[test]
fn direct_serving_render_is_byte_identical_to_transformed_reference() {
    let enc = DsmlEncoder::default();
    let tool_list = vec![weather_tool()];
    let complex_messages = vec![
        Message::system("Sys 0"),
        Message::system("Sys 1"),
        Message::user("First user"),
        Message::user("Adjacent user"),
        Message {
            role: "assistant".into(),
            content: "Calling tools".into(),
            reasoning: Some("Plan step 1".into()),
            tool_calls: vec![
                crate::chat::ToolCallMessage {
                    id: Some("call_1".into()),
                    name: "get_weather".into(),
                    arguments: serde_json::json!({
                        "location": "Paris",
                        "unit": "celsius",
                        "days": 3
                    }),
                },
                crate::chat::ToolCallMessage {
                    id: Some("call_2".into()),
                    name: "ns::lookup".into(),
                    arguments: serde_json::json!("{\"q\":\"ember\"}"),
                },
            ],
            tool_call_id: None,
        },
        // Out-of-order tool results interleaved with a user turn.
        Message {
            role: "tool".into(),
            content: "result for 2".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_2".into()),
        },
        Message::user("mid user note"),
        Message {
            role: "tool".into(),
            content: "result for 1".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".into()),
        },
        Message {
            role: "assistant".into(),
            content: String::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        Message {
            role: "latest_reminder".into(),
            content: "stay brief".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
    ];
    let no_system_messages = complex_messages[2..].to_vec();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}}
    });

    for msgs in [&complex_messages, &no_system_messages] {
        for tools in [None, Some(tool_list.as_slice())] {
            for thinking in [false, true] {
                for preserve in [false, true] {
                    for required in [false, true] {
                        for with_schema in [false, true] {
                            let mut opts = crate::chat::RenderOptions::default();
                            opts.style.format = crate::chat::ChatFormat::DeepSeek;
                            opts.enable_thinking = Some(thinking);
                            opts.preserve_thinking = Some(preserve);
                            opts.tool_choice_required = required;
                            opts.reasoning_effort =
                                if thinking { Some("high".into()) } else { None };
                            opts.response_format = with_schema.then(|| schema.clone());

                            let direct = enc.render_prompt(msgs, tools, &opts).unwrap();
                            let split = msgs.iter().position(|m| !m.tool_calls.is_empty()).unwrap();
                            let before = enc.render_prompt(&msgs[..split], tools, &opts).unwrap();
                            let cut = before.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
                            let prefix = RenderedPrefix {
                                start: split,
                                text: before.text[..cut].to_owned(),
                                special_ranges: before.special_ranges.into_iter()
                                    .take_while(|range| range.end <= cut).collect(),
                                leading_system_end: before.leading_system_end,
                            };
                            assert_eq!(
                                enc.render_prompt_continuing(
                                    &msgs[split..], split, &opts, &prefix,
                                    Some(&msgs[split - 1].role), tools.is_some(),
                                ).unwrap(),
                                direct,
                            );
                            let case =
                                Case::from_serving(msgs, tools, &opts, &enc.tag_separator).unwrap();
                            let reference = enc.run_transformed(&case).unwrap();
                            assert_eq!(
                                direct,
                                reference,
                                "direct render drifted (sys={}, tools={}, think={thinking}, \
                                 preserve={preserve}, req={required}, schema={with_schema})",
                                msgs[0].role == "system",
                                tools.is_some()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn serving_declarations_project_borrowed_fields_as_plain_python_json() {
    let tools = [
        serde_json::json!({"function": {
            "parameters": {"z": [1e-5, false], "a": null},
            "strict": true,
            "description": "😀\\\n<think>{dsml}",
            "name": "say\"hi"
        }}),
        serde_json::json!({"function": {"name": "empty", "description": false}}),
        serde_json::json!({"function": {"name": "null", "parameters": null}}),
    ];
    let rendered = DsmlEncoder::default()
        .render_prompt(&[Message::user("hi")], Some(&tools), &RenderOptions::default())
        .unwrap();
    let documents = concat!(
        r#"{"name": "say\"hi", "description": "😀\\\n<think>{dsml}", "parameters": {"z": [1e-05, false], "a": null}}"#,
        "\n",
        r#"{"name": "empty", "description": "", "parameters": {}}"#,
        "\n",
        r#"{"name": "null", "description": "", "parameters": null}"#,
    );
    let start = rendered.text.find(documents).expect("exact Python documents");
    assert!(rendered.special_ranges.iter().all(|range|
        range.end <= start || range.start >= start + documents.len()));
}

#[test]
fn serving_declaration_limits_include_the_root_object_not_the_prompt_prefix() {
    use crate::chat_jinja::{MAX_RENDER_OUTPUT_BYTES, MAX_TOJSON_NESTING};
    let mut tool = serde_json::json!({"function": {"name": "x", "parameters": null}});
    let mut value = Json::Null;
    for _ in 1..MAX_TOJSON_NESTING {
        value = Json::Array(vec![value]);
    }
    tool["function"]["parameters"] = value;
    let mut text = String::new();
    append_serving_tool(&mut text, &tool).unwrap();
    let deeper = tool["function"]["parameters"].take();
    tool["function"]["parameters"] = Json::Array(vec![deeper]);
    let err = append_serving_tool(&mut text, &tool).unwrap_err();
    assert!(err.to_string().contains("value nesting is deeper"), "{err}");

    let mut tool = serde_json::json!({"function": {"name": "x", "description": ""}});
    text.clear();
    append_serving_tool(&mut text, &tool).unwrap();
    let padding = MAX_RENDER_OUTPUT_BYTES - text.len();
    tool["function"]["description"] = Json::String("d".repeat(padding));
    let messages = [Message::user("hi")];
    let render = |tool: &Json| DsmlEncoder::default().render(
        &messages, Some(std::slice::from_ref(tool)), &RenderOptions::default(),
    );
    // At the document limit the surrounding prompt is what overflows.
    let err = render(&tool).unwrap_err();
    assert!(err.to_string().contains("dsml prompt is "), "{err}");
    tool["function"]["description"] = Json::String("d".repeat(padding + 1));
    let err = render(&tool).unwrap_err();
    assert!(err.to_string().contains("tojson: serialized value exceeds"), "{err}");
}

#[test]
fn render_prompt_continuing_suffix_matches_full_and_parts_across_shapes() {
    use crate::chat_jinja::MAX_RENDER_OUTPUT_BYTES;

    let enc = DsmlEncoder::from_builtin_asset();
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }
    })];
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(true),
        preserve_thinking: Some(true),
        ..RenderOptions::default()
    };

    // Exercise: (a) prose turn, (b) tool call + tool result, (c) merged
    // consecutive user turn (no assistant reply), (d) multi-system prefix.
    let cases: Vec<(Vec<Message>, Vec<Message>, bool)> = vec![
        (
            vec![Message::system("Sys."), Message::user("First question.")],
            vec![
                Message {
                    role: "assistant".into(),
                    content: "Answer one.".into(),
                    reasoning: Some("Think one.".into()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message::user("Follow-up question."),
            ],
            true,
        ),
        (
            vec![Message::system("Sys."), Message::user("Inspect a.rs.")],
            vec![
                Message {
                    role: "assistant".into(),
                    content: "Reading a.rs.".into(),
                    reasoning: Some("Need file.".into()),
                    tool_calls: vec![crate::chat::ToolCallMessage {
                        id: Some("c1".into()),
                        name: "read_file".into(),
                        arguments: serde_json::json!({"path": "a.rs"}),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: "fn a() {}".into(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("c1".into()),
                },
            ],
            true,
        ),
        (
            vec![
                Message::system("Sys A."),
                Message::system("Sys B."),
                Message::user("First user line.\n"),
            ],
            vec![Message::user("Merged second user message.")],
            false,
        ),
    ];

    for (prefix_msgs, suffix_msgs, with_tools) in cases {
        let tool_slice = with_tools.then_some(tools.as_slice());
        let prior = enc.render_prompt(&prefix_msgs, tool_slice, &opts).unwrap();
        let cut = prior.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
        let pfx_text = &prior.text[..cut];
        let pfx_ranges: Vec<_> = prior
            .special_ranges
            .iter()
            .take_while(|r| r.end <= cut)
            .cloned()
            .collect();
        let mut full_msgs = prefix_msgs.clone();
        full_msgs.extend(suffix_msgs.clone());
        let expected = enc.render_prompt(&full_msgs, tool_slice, &opts).unwrap();
        let parts = enc
            .render_prompt_continuing_parts(
                &suffix_msgs,
                prefix_msgs.len(),
                &opts,
                pfx_text,
                &pfx_ranges,
                prior.leading_system_end,
                prefix_msgs.last().map(|m| m.role.as_str()),
                with_tools,
            )
            .unwrap();
        let suffix = enc
            .render_prompt_continuing_suffix(
                &suffix_msgs,
                prefix_msgs.len(),
                &opts,
                pfx_text.len(),
                prior.leading_system_end,
                prefix_msgs.last().map(|m| m.role.as_str()),
                with_tools,
            )
            .unwrap();
        assert_eq!(parts, expected);
        assert_eq!(format!("{pfx_text}{}", suffix.text), expected.text);
        let mut combined_ranges = pfx_ranges.clone();
        combined_ranges.extend(suffix.special_ranges);
        assert_eq!(combined_ranges, expected.special_ranges);
        assert_eq!(suffix.replay_end, expected.replay_end);
        assert_eq!(suffix.leading_system_end, expected.leading_system_end);
        assert_eq!(suffix.shared_context_end, expected.shared_context_end);
        assert_eq!(suffix.continues_marker, expected.continues_marker);
    }

    // Overflow guard must count `prefix_len` toward `MAX_RENDER_OUTPUT_BYTES`.
    let err = enc
        .render_prompt_continuing_suffix(
            &[Message::user("overflow")],
            1,
            &opts,
            MAX_RENDER_OUTPUT_BYTES,
            None,
            Some("user"),
            false,
        )
        .unwrap_err();
    assert!(err.to_string().contains("dsml prompt is "), "{err}");
}

#[test]
fn grounding_tokens_are_special_in_assistant_reasoning_content_and_tool_args_only() {
    let enc = DsmlEncoder::default();
    let mut opts = crate::chat::RenderOptions::default();
    opts.style.format = crate::chat::ChatFormat::DeepSeek;
    opts.enable_thinking = Some(true);
    opts.preserve_thinking = Some(true);

    let all_eight = GROUNDING_TOKENS.join(" ");
    let messages = vec![
        Message::system("sys literal <｜box｜> and <｜ref｜>"),
        Message::user(format!("user literal {all_eight}")),
        Message {
            role: "assistant".into(),
            content: format!("answer {all_eight} and literal <｜User｜> <｜end▁of▁sentence｜>"),
            reasoning: Some(
                "think <｜ref｜>cat<｜/ref｜><｜box｜>[[1,2,3,4]]<｜/box｜> literal <｜Assistant｜>"
                    .to_string(),
            ),
            tool_calls: vec![crate::chat::ToolCallMessage {
                id: Some("call_1".into()),
                name: "click".into(),
                arguments: serde_json::json!({
                    "<｜point｜>coord<｜/point｜>": "<｜polygon｜>[[0,0],[1,1]]<｜/polygon｜> literal <｜User｜>",
                    "regions": ["<｜box｜>[[10,20,30,40]]<｜/box｜>", "<｜ref｜>btn<｜/ref｜>"]
                }),
            }],
            tool_call_id: None,
        },
        Message {
            role: "tool".into(),
            content: format!("tool result literal {all_eight}"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".into()),
        },
    ];

    let rendered = enc.render_prompt(&messages, None, &opts).unwrap();
    let specials: Vec<&str> = rendered
        .special_ranges
        .iter()
        .map(|r| &rendered.text[r.clone()])
        .collect();

    // Expected grounding occurrences ONLY from assistant reasoning (4), assistant
    // content (8), and assistant tool-call key/string-val/json-val (2 + 2 + 4 = 8)
    // = 20 total. None from system, user, or tool messages, and no promoted
    // `<｜User｜>` / `<｜Assistant｜>` / `<｜end▁of▁sentence｜>` inside assistant text.
    let grounding_hits: Vec<&str> = specials
        .iter()
        .copied()
        .filter(|tok| GROUNDING_TOKENS.contains(tok))
        .collect();
    assert_eq!(grounding_hits.len(), 20, "grounding_hits={grounding_hits:?}");

    // Ensure `<｜User｜>` appears as a special token strictly twice (user turn +
    // merged tool-result turn, never from the literal spelling in assistant text).
    assert_eq!(specials.iter().filter(|&&t| t == USER_SP).count(), 2);
    // Ensure `<｜Assistant｜>` appears as a special token strictly twice (turn + gen tail).
    assert_eq!(specials.iter().filter(|&&t| t == ASSISTANT_SP).count(), 2);
    // Ensure `<｜end▁of▁sentence｜>` appears as a special token strictly once (end of assistant turn).
    assert_eq!(specials.iter().filter(|&&t| t == EOS).count(), 1);

    // Parity between direct fast serving render and Case serving render.
    let case = Case::from_serving(&messages, None, &opts, enc.tag_separator()).unwrap();
    let via_case = enc.render_case_prompt(&case).unwrap();
    assert_eq!(rendered, via_case);

    // Parity on continuation suffix (absolute byte offsets of grounding tokens).
    let prior = enc.render_prompt(&messages[..2], None, &opts).unwrap();
    let cut = prior.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
    let pfx_ranges: Vec<_> = prior
        .special_ranges
        .iter()
        .take_while(|r| r.end <= cut)
        .cloned()
        .collect();
    let suffix = enc
        .render_prompt_continuing_suffix(
            &messages[2..],
            2,
            &opts,
            cut,
            prior.leading_system_end,
            Some("user"),
            false,
        )
        .unwrap();
    let mut combined = pfx_ranges;
    combined.extend(suffix.special_ranges);
    assert_eq!(combined, rendered.special_ranges);

    // End-to-end tokenization using the real V4.1 BPE tokenizer fixture extended
    // with the eight 1214 grounding token IDs (`129271..=129278`).
    let tok_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let tok_bytes =
        zstd::stream::decode_all(std::fs::File::open(&tok_path).expect("dsv41 fixture"))
            .expect("zstd decode");
    let mut tok_json: Json = serde_json::from_slice(&tok_bytes).unwrap();
    let added = tok_json
        .get_mut("added_tokens")
        .and_then(Json::as_array_mut)
        .expect("added_tokens array");
    for (idx, tok) in GROUNDING_TOKENS.iter().enumerate() {
        added.push(serde_json::json!({
            "id": 129271u32 + idx as u32,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        }));
    }
    let tok = crate::Tokenizer::from_json(&serde_json::to_vec(&tok_json).unwrap()).unwrap();
    let ids = tok
        .encode_prompt(&rendered.text, &rendered.special_ranges)
        .unwrap();
    let grounding_id_count = ids
        .iter()
        .filter(|&&id| (129271..=129278).contains(&id))
        .count();
    assert_eq!(
        grounding_id_count, 20,
        "only assistant/reasoning/tool-arg grounding tokens should emit 129271..=129278"
    );
}

#[test]
fn case_user_and_tool_result_images_emit_special_placeholder_ranges() {
    let enc = DsmlEncoder::default();
    let doc = serde_json::json!({
        "thinking_mode": "chat",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect"},
                    {"type": "image_url", "image_url": {"url": "a.png"}},
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [
                            {"type": "text", "text": "screenshot"},
                            {"type": "image_url", "image_url": {"url": "b.png"}}
                        ]
                    }
                ]
            }
        ]
    });
    let case = Case::from_vector(&doc, " ").unwrap();
    let rendered = enc.render_case_prompt(&case).unwrap();
    assert!(
        !rendered.text.contains("[Unsupported image]"),
        "tool_result image block must render placeholder, got: {}",
        rendered.text
    );
    let img_ranges: Vec<&str> = rendered
        .special_ranges
        .iter()
        .map(|r| &rendered.text[r.clone()])
        .filter(|&tok| tok == LEGACY_IMAGE_PLACEHOLDER)
        .collect();
    assert_eq!(img_ranges.len(), 2, "both user and tool_result images must be special_ranges");
}

#[test]
fn deferred_tools_are_omitted_from_serving_prompt_and_do_not_alias_tool_cache() {
    let enc = DsmlEncoder::default();
    let mut opts = crate::chat::RenderOptions::default();
    opts.style.format = crate::chat::ChatFormat::DeepSeek;
    opts.enable_thinking = Some(false);

    let full_tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {"name": "search", "description": "Search web", "parameters": {"type": "object"}}
        }),
        serde_json::json!({
            "type": "function",
            "function": {"name": "rare_tool", "description": "Rare", "parameters": {"type": "object"}}
        }),
    ];
    let deferred_tools = vec![
        full_tools[0].clone(),
        serde_json::json!({
            "type": "function",
            "defer_loading": true,
            "function": {"name": "rare_tool", "description": "Rare", "parameters": {"type": "object"}}
        }),
    ];

    let msgs = [Message::user("hi")];
    let with_all = enc.render(&msgs, Some(&full_tools), &opts).unwrap();
    assert!(with_all.contains("rare_tool"));

    let with_deferred = enc.render(&msgs, Some(&deferred_tools), &opts).unwrap();
    assert!(with_deferred.contains("search"));
    assert!(
        !with_deferred.contains("rare_tool"),
        "defer_loading: true tool must be omitted from initial tool schemas: {with_deferred}"
    );
    // Re-rendering full_tools must still hit its un-deferred entry (no cache aliasing).
    let with_all_again = enc.render(&msgs, Some(&full_tools), &opts).unwrap();
    assert_eq!(with_all_again, with_all);
}

#[test]
fn shared_context_end_tracks_trailing_user_pair_with_full_continuation_parity() {
    let enc = DsmlEncoder::from_builtin_asset();
    let opts = RenderOptions::default();

    let repo_map = "Repository context:\n".repeat(32);
    let task = "Fix the prefix boundary in serve/chat.rs.";

    // 1) [system, user(repo), user(task)] -> points right before `\n\n` separating user(repo) and user(task).
    let two_user_msgs = vec![
        Message::system("You are a coding agent."),
        Message::user(repo_map.clone()),
        Message::user(task),
    ];
    let full = enc.render_prompt(&two_user_msgs, None, &opts).unwrap();
    let ctx_end = full
        .shared_context_end
        .expect("consecutive trailing user messages publish shared_context_end");
    assert_eq!(&full.text[ctx_end..ctx_end + 2], "\n\n");
    assert!(full.text[..ctx_end].ends_with(&repo_map));
    assert!(full.text[ctx_end + 2..].starts_with(task));
    assert!(ctx_end > full.leading_system_end.unwrap());
    assert!(ctx_end < full.replay_end.unwrap());

    // Reference `run_transformed` (`encode_text`) agrees bit-for-bit on `shared_context_end`.
    let case = Case::from_serving(&two_user_msgs, None, &opts, &enc.tag_separator).unwrap();
    let reference = enc.run_transformed(&case).unwrap();
    assert_eq!(full, reference);

    // Continuation from both `[system]` and `[system, user(repo)]` reproduces exact `shared_context_end`.
    for split in [1usize, 2usize] {
        let prior = enc
            .render_prompt(&two_user_msgs[..split], None, &opts)
            .unwrap();
        let cut = prior.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
        let pfx_text = &prior.text[..cut];
        let pfx_ranges: Vec<_> = prior
            .special_ranges
            .iter()
            .take_while(|r| r.end <= cut)
            .cloned()
            .collect();
        let parts = enc
            .render_prompt_continuing_parts(
                &two_user_msgs[split..],
                split,
                &opts,
                pfx_text,
                &pfx_ranges,
                prior.leading_system_end,
                Some(two_user_msgs[split - 1].role.as_str()),
                false,
            )
            .unwrap();
        let suffix = enc
            .render_prompt_continuing_suffix(
                &two_user_msgs[split..],
                split,
                &opts,
                pfx_text.len(),
                prior.leading_system_end,
                Some(two_user_msgs[split - 1].role.as_str()),
                false,
            )
            .unwrap();
        assert_eq!(parts, full, "continuing_parts split={split}");
        assert_eq!(
            suffix.shared_context_end, full.shared_context_end,
            "continuing_suffix split={split}"
        );
    }

    // 2) [user(u1), user(u2), user(u3)] -> points right before the final user message u3.
    let three_users = vec![
        Message::user("Shared workspace header"),
        Message::user("Shared file contents"),
        Message::user("Task C"),
    ];
    let full3 = enc.render_prompt(&three_users, None, &opts).unwrap();
    let ctx3 = full3
        .shared_context_end
        .expect("three consecutive users publish boundary before final user");
    assert_eq!(&full3.text[ctx3..ctx3 + 2], "\n\n");
    assert!(full3.text[..ctx3].ends_with("Shared file contents"));
    assert!(full3.text[ctx3 + 2..].starts_with("Task C"));
    let case3 = Case::from_serving(&three_users, None, &opts, &enc.tag_separator).unwrap();
    assert_eq!(full3, enc.run_transformed(&case3).unwrap());

    // 3) Single user, assistant-terminated, or tool-terminated prompts yield `None`.
    let single = enc
        .render_prompt(&[Message::system("Sys"), Message::user("Only")], None, &opts)
        .unwrap();
    assert_eq!(single.shared_context_end, None);

    let after_assistant = enc
        .render_prompt(
            &[
                Message::user("u1"),
                Message::user("u2"),
                Message::assistant("reply"),
            ],
            None,
            &opts,
        )
        .unwrap();
    assert_eq!(after_assistant.shared_context_end, None);

    let tool_end = enc
        .render_prompt(
            &[
                Message::user("u1"),
                Message::user("u2"),
                Message {
                    role: "tool".into(),
                    content: "ok".into(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_1".into()),
                },
            ],
            None,
            &opts,
        )
        .unwrap();
    assert_eq!(tool_end.shared_context_end, None);

    // 4) Aider-style `[system, user(READ ONLY), assistant(ack), user(editable)]`
    // publishes `shared_context_end` right after the assistant EOS and before `<｜User｜>`,
    // matching `run_transformed` and continuation from `[system, user(READ ONLY), assistant(ack)]`.
    let aider_msgs = vec![
        Message::system("You are Aider."),
        Message::user("READ ONLY reference files:\nfn helper() -> usize { 42 }"),
        Message::assistant("Ok, I will use these files as references."),
        Message::user("Editable file v1: fix bug in main.rs."),
    ];
    let aider_full = enc.render_prompt(&aider_msgs, None, &opts).unwrap();
    let aider_ctx = aider_full
        .shared_context_end
        .expect("assistant->user transition publishes shared_context_end");
    assert!(aider_full.text[..aider_ctx].ends_with(EOS));
    assert!(aider_full.text[aider_ctx..].starts_with(USER_SP));
    let aider_case = Case::from_serving(&aider_msgs, None, &opts, &enc.tag_separator).unwrap();
    assert_eq!(aider_full, enc.run_transformed(&aider_case).unwrap());

    let aider_prior = enc.render_prompt(&aider_msgs[..3], None, &opts).unwrap();
    let aider_cut = aider_prior.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
    let aider_pfx_ranges: Vec<_> = aider_prior
        .special_ranges
        .iter()
        .take_while(|r| r.end <= aider_cut)
        .cloned()
        .collect();
    let aider_parts = enc
        .render_prompt_continuing_parts(
            &aider_msgs[3..],
            3,
            &opts,
            &aider_prior.text[..aider_cut],
            &aider_pfx_ranges,
            aider_prior.leading_system_end,
            Some("assistant"),
            false,
        )
        .unwrap();
    let aider_suffix = enc
        .render_prompt_continuing_suffix(
            &aider_msgs[3..],
            3,
            &opts,
            aider_cut,
            aider_prior.leading_system_end,
            Some("assistant"),
            false,
        )
        .unwrap();
    assert_eq!(aider_parts, aider_full);
    assert_eq!(aider_suffix.shared_context_end, aider_full.shared_context_end);

    // Reference `encode_text` with non-empty `case.context` (`dropped_context_len > 0`)
    // agrees with `render_prompt_continuing_suffix` at both `assistant -> user` and
    // `user -> user` context boundaries.
    let mut aider_ctx_case = Case::from_serving(&aider_msgs[3..], None, &opts, &enc.tag_separator)
        .unwrap();
    aider_ctx_case.context =
        Case::from_serving(&aider_msgs[..3], None, &opts, &enc.tag_separator)
            .unwrap()
            .messages;
    let aider_ctx_ref = enc.run_transformed(&aider_ctx_case).unwrap();
    assert_eq!(
        aider_ctx_ref.shared_context_end,
        Some(0),
        "encode_text continuation across assistant->user context boundary anchors at suffix byte 0"
    );
    assert_eq!(
        aider_suffix.shared_context_end,
        Some(aider_cut),
        "continuing_suffix anchors at exact base_offset for assistant->user context boundary"
    );

    let mut user_ctx_case =
        Case::from_serving(&two_user_msgs[2..], None, &opts, &enc.tag_separator).unwrap();
    user_ctx_case.context =
        Case::from_serving(&two_user_msgs[..2], None, &opts, &enc.tag_separator)
            .unwrap()
            .messages;
    let user_ctx_ref = enc.run_transformed(&user_ctx_case).unwrap();
    assert_eq!(
        user_ctx_ref.shared_context_end,
        Some(0),
        "encode_text continuation across user->user context boundary anchors at suffix byte 0"
    );

    // 5) Tool-result preceded user (`[assistant, tool, user]`) yields `None`.
    let tool_then_user = enc
        .render_prompt(
            &[
                Message::user("run check"),
                Message::assistant("running"),
                Message {
                    role: "tool".into(),
                    content: "passed".into(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_2".into()),
                },
                Message::user("next step"),
            ],
            None,
            &opts,
        )
        .unwrap();
    assert_eq!(tool_then_user.shared_context_end, None);
    let ttu_case = Case::from_serving(
        &[
            Message::user("run check"),
            Message::assistant("running"),
            Message {
                role: "tool".into(),
                content: "passed".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_2".into()),
            },
            Message::user("next step"),
        ],
        None,
        &opts,
        &enc.tag_separator,
    )
    .unwrap();
    assert_eq!(tool_then_user, enc.run_transformed(&ttu_case).unwrap());
}

#[test]
fn shared_context_end_stops_before_direct_user_prompt_past_leading_system_reminders() {
    let enc = DsmlEncoder::from_builtin_asset();
    let opts = RenderOptions::default();

    let agents_md = "<system-reminder>\nInstructions from: AGENTS.md\nShared repo guidance.\n</system-reminder>";
    let skills = "<system-reminder>\n<available_skills>\n- `build`: build project\n</available_skills>\n</system-reminder>";
    let runtime_a = "<system-reminder>\nWorking directory: /cells/cell-a\n</system-reminder>";
    let runtime_b = "<system-reminder>\nWorking directory: /cells/cell-b\n</system-reminder>";
    let clock_a = "<system-reminder>\nCurrent time: 2026-12-22T09:50:00Z\n</system-reminder>";
    let clock_b = "<system-reminder>\nCurrent time: 2026-12-22T09:51:00Z\n</system-reminder>";

    // 1) dsh#5 `before-prompt` Turn 1: [system, <sr>AGENTS, <sr>skills, unique_task, <sr>runtime, <sr>clock]
    //    `shared_context_end` must land immediately after `<sr>skills` and ahead of `unique_task`
    //    so trailing per-turn reminders never overwrite it past the cell-specific prompt.
    let cell_a = vec![
        Message::system("You are a coding agent."),
        Message::user(agents_md),
        Message::user(skills),
        Message::user("Fix bug A in crates/foo.rs."),
        Message::user(runtime_a),
        Message::user(clock_a),
    ];
    let cell_b = vec![
        Message::system("You are a coding agent."),
        Message::user(agents_md),
        Message::user(skills),
        Message::user("Fix bug B in crates/bar.rs."),
        Message::user(runtime_b),
        Message::user(clock_b),
    ];

    let full_a = enc.render_prompt(&cell_a, None, &opts).unwrap();
    let full_b = enc.render_prompt(&cell_b, None, &opts).unwrap();
    let ctx_a = full_a
        .shared_context_end
        .expect("before-prompt leading reminders publish shared_context_end");
    let ctx_b = full_b
        .shared_context_end
        .expect("sibling cell publishes identical shared_context_end");
    assert_eq!(ctx_a, ctx_b);
    assert_eq!(&full_a.text[..ctx_a], &full_b.text[..ctx_b]);
    assert!(full_a.text[..ctx_a].ends_with(skills));
    assert_eq!(&full_a.text[ctx_a..ctx_a + 2], "\n\n");
    assert!(full_a.text[ctx_a + 2..].starts_with("Fix bug A in crates/foo.rs."));

    let case_a = Case::from_serving(&cell_a, None, &opts, &enc.tag_separator).unwrap();
    assert_eq!(full_a, enc.run_transformed(&case_a).unwrap());

    // Continuation parity from [system], [system, AGENTS], and [system, AGENTS, skills].
    for split in [1usize, 2usize, 3usize] {
        let prior = enc.render_prompt(&cell_a[..split], None, &opts).unwrap();
        let cut = prior.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
        let pfx_text = &prior.text[..cut];
        let pfx_ranges: Vec<_> = prior
            .special_ranges
            .iter()
            .take_while(|r| r.end <= cut)
            .cloned()
            .collect();
        let parts = enc
            .render_prompt_continuing_parts(
                &cell_a[split..],
                split,
                &opts,
                pfx_text,
                &pfx_ranges,
                prior.leading_system_end,
                Some(cell_a[split - 1].role.as_str()),
                false,
            )
            .unwrap();
        let suffix = enc
            .render_prompt_continuing_suffix(
                &cell_a[split..],
                split,
                &opts,
                pfx_text.len(),
                prior.leading_system_end,
                Some(cell_a[split - 1].role.as_str()),
                false,
            )
            .unwrap();
        assert_eq!(parts, full_a, "continuing_parts split={split}");
        assert_eq!(
            suffix.shared_context_end, full_a.shared_context_end,
            "continuing_suffix split={split}"
        );
    }

    // 2) Multi-part direct prompt after leading reminders locks at the first direct prompt.
    let multi_prompt = vec![
        Message::system("You are a coding agent."),
        Message::user(agents_md),
        Message::user(skills),
        Message::user("Part 1 of task A."),
        Message::user("Part 2 of task A."),
        Message::user(runtime_a),
    ];
    let full_multi = enc.render_prompt(&multi_prompt, None, &opts).unwrap();
    assert_eq!(full_multi.shared_context_end, Some(ctx_a));
    let multi_case = Case::from_serving(&multi_prompt, None, &opts, &enc.tag_separator).unwrap();
    assert_eq!(full_multi, enc.run_transformed(&multi_case).unwrap());

    // 3) Default `after-prompt` shape: [system, unique_task, <sr>AGENTS, <sr>runtime, <sr>skills]
    //    must yield `shared_context_end == None` so `serve/chat.rs` falls back to
    //    `leading_system_boundary` instead of shadowing it with a private boundary.
    let after_prompt = vec![
        Message::system("You are a coding agent."),
        Message::user("Fix bug A in crates/foo.rs."),
        Message::user(agents_md),
        Message::user(runtime_a),
        Message::user(skills),
    ];
    let full_after = enc.render_prompt(&after_prompt, None, &opts).unwrap();
    assert_eq!(full_after.shared_context_end, None);
    let after_case = Case::from_serving(&after_prompt, None, &opts, &enc.tag_separator).unwrap();
    assert_eq!(full_after, enc.run_transformed(&after_case).unwrap());

    for split in [1usize, 2usize] {
        let prior = enc
            .render_prompt(&after_prompt[..split], None, &opts)
            .unwrap();
        let cut = prior.replay_end.unwrap() - BUILTIN_ASSISTANT_MARKER.len();
        let suffix = enc
            .render_prompt_continuing_suffix(
                &after_prompt[split..],
                split,
                &opts,
                cut,
                prior.leading_system_end,
                Some(after_prompt[split - 1].role.as_str()),
                false,
            )
            .unwrap();
        assert_eq!(
            suffix.shared_context_end, None,
            "after-prompt continuing_suffix split={split} must stay None"
        );
    }

    // 4) Aider-style `[system, user(READ ONLY), assistant(ack), user(editable), user(<sr>clock)]`
    //    keeps `shared_context_end` ahead of `<｜User｜>` rather than advancing past `editable`.
    let aider_with_reminder = vec![
        Message::system("Act as an expert software developer."),
        Message::user("READ ONLY context."),
        Message::assistant("Ok."),
        Message::user("Editable file contents."),
        Message::user(clock_a),
    ];
    let full_aider = enc
        .render_prompt(&aider_with_reminder, None, &opts)
        .unwrap();
    let aider_ctx = full_aider
        .shared_context_end
        .expect("assistant->user boundary preserved despite trailing reminder");
    assert!(full_aider.text[..aider_ctx].ends_with(EOS));
    assert!(full_aider.text[aider_ctx..].starts_with(USER_SP));
    assert!(full_aider.text[aider_ctx + USER_SP.len()..].starts_with("Editable file contents."));
    let aider_case =
        Case::from_serving(&aider_with_reminder, None, &opts, &enc.tag_separator).unwrap();
    assert_eq!(full_aider, enc.run_transformed(&aider_case).unwrap());
}
