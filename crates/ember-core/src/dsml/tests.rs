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

    /// One golden case in ember's serving shape, mirroring the oracle's case
    /// definitions in Ember's golden generator one for one.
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
    fn the_asset_document_is_schema_valid() {
        let doc: Json = serde_json::from_str(include_str!(
            "../../../../fixtures/deepseek/encoder/deepseek_encoder.json"
        ))
        .unwrap();
        let encoder = DsmlEncoder::from_asset_doc(&doc).unwrap();
        assert_eq!(encoder.tag_separator(), " ");
        assert_eq!(
            encoder.tag_separator(),
            DsmlEncoder::default().tag_separator()
        );
    }

    /// The raw-export fallback must be the exact document `packager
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
            include_bytes!("../../../../fixtures/deepseek/encoder/deepseek_encoder.official.json")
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

    fn golden(case: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/chat_goldens/dsv41")
            .join(format!("{case}.txt"));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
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
