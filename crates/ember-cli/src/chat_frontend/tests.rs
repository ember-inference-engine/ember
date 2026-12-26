//! The `chat_frontend` tests, moved out of `chat_frontend.rs` unchanged.
    use super::*;

    const QWEN38: &str = "<|im_start|>system\n# Tools\n<function=example_function_name>";
    const GLM53: &str = "[gMASK]<sop><|assistant|><arg_key>";
    /// The real canonical templates, copied verbatim from the checkpoints (and
    /// for the annotated E2B file, from the producer/control asset). The tests
    /// pin their bytes and digests; a shape-only fixture is intentionally not
    /// part of the compatibility identity.
    const GEMMA4_CANONICAL_E2B: &str =
        include_str!("../../../../fixtures/chat-templates/gemma4-canonical-e2b.jinja");
    const GEMMA4_CANONICAL_E2B_ANNOTATED: &str =
        include_str!("../../../../fixtures/chat-templates/gemma4-canonical-e2b-annotated.jinja");
    const GEMMA4_CANONICAL_12B_26B: &str =
        include_str!("../../../../fixtures/chat-templates/gemma4-canonical-12b-26b.jinja");
    /// Review 2093's exact legacy-Qwen template: it contains both Gemma 4 turn
    /// tokens, but it is not a canonical Gemma template.
    const REVIEW_MIXED_LEGACY_QWEN: &str = "{{ messages }}<|im_start|>assistant\n<|turn><turn|>";

    /// The exact 303-byte document `flarepack dsv41-encoder` writes. It is the
    /// patched package's `deepseek_encoder` asset and the raw path's built-in
    /// description; the equivalence test compares both paths against this one
    /// tokenizer.
    const DSV41_OFFICIAL_ASSET: &str =
        include_str!("../../../../fixtures/deepseek-encoder/deepseek_encoder.official.json");

    /// The real DeepSeek V4.1 recipe tokenizer, frozen by `tools/recipe-fixtures`.
    const DSV41_TOKENIZER_ZST: &[u8] =
        include_bytes!("../../../../fixtures/deepseek-recipe/tokenizer.json.zst");

    fn dsv41_tokenizer() -> ember_core::Tokenizer {
        let bytes = zstd::stream::decode_all(DSV41_TOKENIZER_ZST)
            .expect("the frozen DSV41 tokenizer decompresses");
        ember_core::Tokenizer::from_json(&bytes).expect("the frozen DSV41 tokenizer parses")
    }

    /// A synthetic tokenizer carrying exactly the supplied added tokens, for
    /// the boot-refusal boundary. The base vocabulary is empty because the
    /// cross-check reads the added table, which is the table
    /// `Tokenizer::encode_prompt` uses for a control-token range.
    fn tokenizer_with_added(contents: &[(&str, u32)]) -> ember_core::Tokenizer {
        let added: Vec<serde_json::Value> = contents
            .iter()
            .map(|(content, id)| {
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "special": false,
                })
            })
            .collect();
        let doc = serde_json::json!({
            "added_tokens": added,
            "model": {"vocab": {}},
            "pre_tokenizer": null,
        });
        ember_core::Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap())
            .expect("the synthetic tokenizer parses")
    }

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_owned(),
            content: content.to_owned(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    fn weather_tool() -> serde_json::Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                }
            }
        })
    }

    /// The six serving shapes the ticket names. Each case is rendered through
    /// both frontends and encoded with the same package tokenizer.
    fn dsv41_conversation_cases() -> Vec<(
        &'static str,
        Vec<Message>,
        Option<Vec<serde_json::Value>>,
        RenderOptions,
    )> {
        let mut tool_call = Message::assistant("I will look it up.");
        tool_call
            .tool_calls
            .push(ember_core::chat::ToolCallMessage {
                id: Some("call_1".into()),
                name: "get_weather".into(),
                arguments: serde_json::json!({"location": "Paris"}),
            });
        let mut tool_result = message("tool", "{\"temperature_c\":21}");
        tool_result.tool_call_id = Some("call_1".into());
        let mut reasoning = Message::assistant("The answer is 42.");
        reasoning.reasoning = Some("Six times seven is forty-two.".into());
        let mut first_turn = Message::assistant("Four.");
        first_turn.reasoning = Some("Two plus two.".into());

        let base = RenderOptions {
            style: dsml_style(),
            ..RenderOptions::default()
        };
        let keep_reasoning = RenderOptions {
            preserve_thinking: Some(true),
            ..base.clone()
        };
        vec![
            (
                "plain",
                vec![Message::user("Hello there.")],
                None,
                base.clone(),
            ),
            (
                "system",
                vec![
                    Message::system("You are a helpful assistant."),
                    Message::user("Name the capital of France."),
                ],
                None,
                base.clone(),
            ),
            (
                "tools",
                vec![
                    Message::system("You are a helpful assistant."),
                    Message::user("What is the weather in Paris?"),
                ],
                Some(vec![weather_tool()]),
                base.clone(),
            ),
            (
                "tool results",
                vec![
                    Message::system("You are a helpful assistant."),
                    Message::user("What is the weather in Paris?"),
                    tool_call,
                    tool_result,
                ],
                Some(vec![weather_tool()]),
                base.clone(),
            ),
            (
                "reasoning",
                vec![
                    Message::user("What is six times seven?"),
                    reasoning,
                    Message::user("And plus zero?"),
                ],
                None,
                keep_reasoning.clone(),
            ),
            (
                "multi-turn",
                vec![
                    Message::system("Be brief."),
                    Message::user("What is two plus two?"),
                    first_turn,
                    Message::user("And three plus three?"),
                    Message::assistant("Six."),
                    Message::user("Thanks."),
                ],
                None,
                keep_reasoning,
            ),
        ]
    }

    #[test]
    fn a_shipped_qwen_template_is_native_and_executable() {
        let front = ChatFrontend::select(
            Some("{{ messages }}<function=example_function_name>"),
            "<|im_start|>assistant\n",
            None,
        );
        assert!(front.is_native());
        assert!(front.refusal().is_none());
        assert!(matches!(
            front.native_format(),
            Some(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                ..
            })
        ));
    }

    #[test]
    fn a_shipped_glm_template_is_native_and_never_im_start() {
        let front = ChatFrontend::select(Some(GLM53), "<|assistant|>", None);
        assert!(front.is_native());
        assert!(front.refusal().is_none());
        assert!(matches!(
            front.native_format(),
            Some(NativeToolFormat::GlmArgumentTags)
        ));
        assert_eq!(front.style.format, ChatFormat::Unknown);
    }

    #[test]
    fn an_absent_or_unknown_template_is_refused_not_im_start() {
        for (template, marker) in [(None, ""), (Some("nonsense"), ""), (None, "<weird>")] {
            let front = ChatFrontend::select(template, marker, None);
            assert_eq!(front.style.format, ChatFormat::Unknown);
            assert!(front.refusal().is_some(), "{template:?} {marker:?}");
            assert!(!front.is_native());
        }
    }

    #[test]
    fn an_absent_template_with_a_declared_im_start_marker_is_explicit() {
        let front = ChatFrontend::select(None, "<|im_start|>assistant\n", None);
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::ImStart)
        ));
        assert!(front.refusal().is_none());
    }

    #[test]
    fn deepseek_without_the_encoder_asset_fails_closed_by_name() {
        let front = ChatFrontend::select(None, "<｜Assistant｜>", None);
        assert!(front.is_native());
        let refusal = front.refusal().expect("typed refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
        assert!(refusal.message().contains("deepseek_encoder"));
    }

    #[test]
    fn the_dsv41_identity_spellings_are_narrow() {
        for identity in [
            "DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017-FLARE",
            "DeepSeek_V4.1",
            "dsv41-mini",
        ] {
            assert!(is_dsv41_identity(identity), "{identity}");
        }
        for identity in ["DeepSeek-V3.1", "Qwen3.8-Flash", "gemma-4-E2B-it", ""] {
            assert!(!is_dsv41_identity(identity), "{identity}");
        }
        assert!(is_dsv41_architecture("DeepseekV4ForCausalLM"));
        assert!(!is_dsv41_architecture("Qwen3ForCausalLM"));
    }

    /// The acceptance fixture: a raw official export (no asset, no marker) and
    /// a patched copy (303-byte asset + the three markers) select the same
    /// encoder and produce byte-identical prompts and token ids for plain,
    /// system, tools, tool-result, reasoning and multi-turn conversations.
    #[test]
    fn a_raw_official_dsv41_package_boots_and_renders_like_the_patched_one() {
        let tokenizer = dsv41_tokenizer();
        let raw = ChatFrontend::select_declared(
            None,
            None,
            "",
            None,
            is_dsv41_identity("DeepSeek-V4.1-Flash-1017"),
            &tokenizer,
        )
        .expect("a raw official DSV41 export boots");
        let patched = ChatFrontend::select_declared(
            None,
            None,
            ember_core::dsml::BUILTIN_ASSISTANT_MARKER,
            Some(DSV41_OFFICIAL_ASSET.as_bytes()),
            false,
            &tokenizer,
        )
        .expect("a patched DSV41 package boots");
        for front in [&raw, &patched] {
            assert!(front.refusal().is_none(), "{:?}", front.refusal());
            assert!(front.is_dsml());
            assert!(matches!(
                front.native_format(),
                Some(NativeToolFormat::Dsml { ref tag_separator }) if tag_separator == " "
            ));
        }
        for (label, messages, tools, opts) in dsv41_conversation_cases() {
            let raw_prompt = raw
                .render_prompt(&messages, tools.as_deref(), &opts)
                .unwrap_or_else(|error| panic!("{label}: raw: {error}"));
            let patched_prompt = patched
                .render_prompt(&messages, tools.as_deref(), &opts)
                .unwrap_or_else(|error| panic!("{label}: patched: {error}"));
            assert_eq!(raw_prompt, patched_prompt, "{label}: prompt bytes differ");
            let raw_ids = tokenizer
                .encode_prompt(&raw_prompt.text, &raw_prompt.special_ranges)
                .unwrap_or_else(|error| panic!("{label}: raw tokenizer: {error}"));
            let patched_ids = tokenizer
                .encode_prompt(&patched_prompt.text, &patched_prompt.special_ranges)
                .unwrap_or_else(|error| panic!("{label}: patched tokenizer: {error}"));
            assert_eq!(raw_ids, patched_ids, "{label}: token ids differ");
            assert!(!raw_ids.is_empty(), "{label}: prompt encoded to no tokens");
        }
    }

    /// A patched package's signed asset is the authority: the raw fallback's
    /// tokenizer cross-check is not applied and the asset's separator reaches
    /// the parser unchanged.
    #[test]
    fn a_patched_dsv41_package_keeps_its_asset_values() {
        let tokenizer = tokenizer_with_added(&[]);
        let asset =
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","tool_tag_separator":"~"}"#;
        // Both the normal patched shape (marker + asset) and an asset without a
        // marker use the signed asset, never the raw fallback.
        for marker in ["", ember_core::dsml::BUILTIN_ASSISTANT_MARKER] {
            let front = ChatFrontend::select_declared(
                None,
                None,
                marker,
                Some(asset.as_bytes()),
                false,
                &tokenizer,
            )
            .expect("the asset path does not need the raw marker cross-check");
            assert!(
                front.refusal().is_none(),
                "{marker:?}: {:?}",
                front.refusal()
            );
            assert!(matches!(
                front.native_format(),
                Some(NativeToolFormat::Dsml { tag_separator }) if tag_separator == "~"
            ));
        }
    }

    /// A raw family package whose tokenizer does not carry a built-in marker as
    /// exactly one added token refuses the boot with a typed error naming the
    /// marker and the count. A missing marker and a duplicated spelling both
    /// fail; the renderer would otherwise emit a control range that the
    /// tokenizer cannot encode as one token.
    /// `FrontendSettings.prompt_encoder` is the package's selector; the
    /// runtime refuses an unknown value rather than falling back to identity
    /// inference (`helios/src/frontend/mod.rs:145-157`).
    #[test]
    fn the_declared_prompt_encoder_selects_the_renderer_and_refuses_unknown_values() {
        let with = |value: Option<u64>| ember_core::FrontendSettings {
            prompt_encoder: value,
            ..ember_core::FrontendSettings::default()
        };
        assert_eq!(
            declared_prompt_encoder(&with(None)),
            Ok(DeclaredPromptEncoder::Unset)
        );
        assert_eq!(
            declared_prompt_encoder(&with(Some(0))),
            Ok(DeclaredPromptEncoder::Jinja)
        );
        assert_eq!(
            declared_prompt_encoder(&with(Some(1))),
            Ok(DeclaredPromptEncoder::DeepseekV4)
        );
        assert_eq!(
            declared_prompt_encoder(&with(Some(2))),
            Ok(DeclaredPromptEncoder::DeepseekV41)
        );
        let error = declared_prompt_encoder(&with(Some(9))).unwrap_err();
        assert!(error.contains("unknown prompt_encoder 9"), "{error}");
    }

    #[test]
    fn a_raw_dsv41_marker_that_is_not_one_token_refuses_the_boot() {
        use ember_core::dsml::{
            BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
        };
        let complete: [(&str, u32); 3] = [
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
            (BUILTIN_SYSTEM_MARKER, 2),
        ];
        for (label, contents, expected_marker, expected_found) in [
            (
                "missing assistant",
                vec![
                    (BUILTIN_MESSAGE_END_MARKER, 1u32),
                    (BUILTIN_SYSTEM_MARKER, 2),
                ],
                BUILTIN_ASSISTANT_MARKER,
                0,
            ),
            (
                "missing system",
                vec![
                    (BUILTIN_ASSISTANT_MARKER, 0u32),
                    (BUILTIN_MESSAGE_END_MARKER, 1),
                ],
                BUILTIN_SYSTEM_MARKER,
                0,
            ),
            (
                "duplicate message end",
                vec![
                    (BUILTIN_ASSISTANT_MARKER, 0u32),
                    (BUILTIN_MESSAGE_END_MARKER, 1),
                    (BUILTIN_MESSAGE_END_MARKER, 3),
                    (BUILTIN_SYSTEM_MARKER, 2),
                ],
                BUILTIN_MESSAGE_END_MARKER,
                2,
            ),
        ] {
            let tokenizer = tokenizer_with_added(&contents);
            let error = match ChatFrontend::select_declared(None, None, "", None, true, &tokenizer)
            {
                Ok(_) => panic!("{label}: the boot must refuse a split marker"),
                Err(error) => error,
            };
            assert_eq!(error.marker(), expected_marker, "{label}");
            assert_eq!(error.found(), expected_found, "{label}");
            assert!(
                error.to_string().contains(expected_marker),
                "{label}: {error}"
            );
        }
        // The complete set still boots, so the refusal is the marker check and
        // not a blanket refusal of synthetic tokenizers.
        let tokenizer = tokenizer_with_added(&complete);
        let front = ChatFrontend::select_declared(None, None, "", None, true, &tokenizer)
            .expect("all three markers present");
        assert!(front.refusal().is_none());
    }

    /// A signed `｜Assistant｜` marker is also a DeepSeek V3 spelling; it is not
    /// an identity. A non-V4.1 package keeps the base per-request refusal and
    /// boot continues, even when the tokenizer carries all three built-in
    /// markers.
    #[test]
    fn a_non_v41_dsml_marker_keeps_the_per_request_refusal() {
        use ember_core::dsml::{
            BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
        };
        let tokenizer = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
            (BUILTIN_SYSTEM_MARKER, 2),
        ]);
        let front = ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            false,
            &tokenizer,
        )
        .expect("a non-V4.1 marker package keeps a bootable frontend");
        let refusal = front.refusal().expect("the base per-request refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
    }

    /// The same non-V4.1 package missing `<｜System｜>` must not abort the boot.
    /// The raw cross-check never runs without the signed identity; the base
    /// selection stores the per-request refusal and boot continues.
    #[test]
    fn a_non_v41_dsml_marker_without_system_does_not_refuse_the_boot() {
        use ember_core::dsml::{BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER};
        let tokenizer = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
        ]);
        let front = ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            false,
            &tokenizer,
        )
        .expect("a missing built-in marker is not a boot error without a V4.1 identity");
        let refusal = front.refusal().expect("the base per-request refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
    }

    /// The marker-only shape is still supported for a V4.1-identified package:
    /// the marker does not add identity, but it does not block the built-in
    /// path, and the tokenizer cross-check still aborts the boot.
    #[test]
    fn a_v41_identity_with_the_dsml_marker_uses_the_builtin_cross_check() {
        use ember_core::dsml::{
            BUILTIN_ASSISTANT_MARKER, BUILTIN_MESSAGE_END_MARKER, BUILTIN_SYSTEM_MARKER,
        };
        let complete = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
            (BUILTIN_SYSTEM_MARKER, 2),
        ]);
        let front = ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            true,
            &complete,
        )
        .expect("a V4.1 package with the marker boots");
        assert!(front.is_dsml());
        assert!(front.refusal().is_none());

        let missing = tokenizer_with_added(&[
            (BUILTIN_ASSISTANT_MARKER, 0),
            (BUILTIN_MESSAGE_END_MARKER, 1),
        ]);
        let error = match ChatFrontend::select_declared(
            None,
            None,
            BUILTIN_ASSISTANT_MARKER,
            None,
            true,
            &missing,
        ) {
            Ok(_) => panic!("a V4.1 package must still cross-check every marker"),
            Err(error) => error,
        };
        assert_eq!(error.marker(), BUILTIN_SYSTEM_MARKER);
        assert_eq!(error.found(), 0);
    }

    #[test]
    fn deepseek_uses_a_supplied_authenticated_encoder_template() {
        let asset = r#"{"schema":"deepseek-encoder/1","chat_template":"{{ messages }}<｜DSML｜tool_calls>"}"#.as_bytes();
        let front = ChatFrontend::select(Some(QWEN38), "<｜Assistant｜>", Some(asset));
        // The package's own template is not DeepSeek's; the encoder asset is.
        assert!(front.is_native());
        assert!(front.refusal().is_none());
        let rendered = front
            .render(
                &[ember_core::Message::user("hi")],
                None,
                &ember_core::RenderOptions::default(),
            )
            .expect("encoder template renders");
        assert!(rendered.contains("<｜DSML｜tool_calls>"), "{rendered}");
        assert!(!rendered.contains("<|im_start|>"), "{rendered}");
    }

    #[test]
    fn a_glm_marker_requires_a_glm_template_not_unknown_or_im_start() {
        for source in [
            "{{ messages }}",
            "<|im_start|>system\n{{ messages[0].content }}",
            "nonsense",
        ] {
            let front = ChatFrontend::select(Some(source), "<|assistant|>", None);
            assert!(!front.is_native(), "{source:?}");
            assert_eq!(front.style.format, ChatFormat::Unknown, "{source:?}");
            let refusal = front.refusal().expect("typed family refusal");
            assert!(
                refusal.message().contains("different families"),
                "{source:?}: {}",
                refusal.message()
            );
        }
    }

    #[test]
    fn a_non_utf8_template_asset_is_a_typed_refusal() {
        let error = decode_template_asset(vec![0xff, 0xfe, 0x00]).expect_err("non-UTF-8");
        assert!(error.contains("not valid UTF-8"), "{error}");
        assert!(decode_template_asset(b"{{ messages }}".to_vec()).is_ok());
    }

    #[test]
    fn a_present_unreadable_template_is_a_typed_refusal_not_im_start() {
        let front = ChatFrontend::select_with_template_error(
            None,
            Some("the chat_template asset is not valid UTF-8: invalid utf-8 sequence"),
            "<|im_start|>assistant\n",
            None,
        );
        assert!(!front.is_native());
        assert_eq!(front.style.format, ChatFormat::Unknown);
        assert!(front.refusal().is_some());
    }

    #[test]
    fn a_legacy_marker_and_legacy_template_must_name_the_same_family() {
        let gemma = "<start_of_turn>user\n{{ messages[0].content }}<end_of_turn>";
        let im_start = "<|im_start|>system\n{{ messages[0].content }}";
        for (source, marker) in [
            (gemma, "<|im_start|>assistant\n"),
            (im_start, "<start_of_turn>model"),
            (gemma, "<|turn>model"),
        ] {
            let front = ChatFrontend::select(Some(source), marker, None);
            assert!(matches!(
                front.kind,
                ChatFrontendKind::Legacy(ChatFormat::Unknown)
            ));
            assert!(front.refusal().is_some(), "{source:?} / {marker:?}");
        }
        // Retired Gemma 3 templates fail closed even with a matching marker.
        let retired = ChatFrontend::select(Some(gemma), "<start_of_turn>model", None);
        assert!(matches!(
            retired.kind,
            ChatFrontendKind::Legacy(ChatFormat::Unknown)
        ));
        assert!(retired.refusal().is_some());
        // Matching supported legacy families still select their renderer.
        let front = ChatFrontend::select(Some(im_start), "<|im_start|>assistant\n", None);
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::ImStart)
        ));
        assert!(front.refusal().is_none());
    }

    #[test]
    fn the_deepseek_encoder_separator_is_carried_to_the_parser() {
        for (tag, expected) in [("", ""), (" ", " ")] {
            let asset = format!(
                "{{\"schema\":\"deepseek-encoder/1\",\"tool_tag_separator\":\"{tag}\",\"chat_template\":\"{{{{ messages }}}}<｜DSML｜tool_calls>\"}}"
            );
            let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
            assert!(front.refusal().is_none(), "{tag:?}");
            assert!(matches!(
                front.native_format(),
                Some(NativeToolFormat::Dsml { tag_separator }) if tag_separator == expected
            ));
        }
    }

    #[test]
    fn a_schema_valid_encoder_template_must_still_name_deepseek() {
        let asset = r#"{"schema":"deepseek-encoder/1","chat_template":"{{ messages }}<|im_start|>assistant"}"#;
        let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
        let refusal = front.refusal().expect("typed encoder refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
        assert!(
            refusal.message().contains("DeepSeek/DSML"),
            "{}",
            refusal.message()
        );
    }

    /// The checked-in vendored encoder document, the exact bytes a package
    /// carries as its `deepseek_encoder` asset.
    const DSML_ENCODER_ASSET: &str =
        include_str!("../../../../fixtures/deepseek-encoder/deepseek_encoder.json");

    #[test]
    fn the_vendored_encoder_asset_selects_the_native_dsml_renderer() {
        let front =
            ChatFrontend::select(None, "<｜Assistant｜>", Some(DSML_ENCODER_ASSET.as_bytes()));
        assert!(front.is_native());
        assert!(front.refusal().is_none(), "{:?}", front.refusal());
        // The DSML turn markers flow into the render options' style.
        assert_eq!(front.style.format, ChatFormat::DeepSeek);
        // The DSML frontend renders the image marker; layout 7 supplies the span.
        assert!(front.supports_images());
        assert!(matches!(
            front.native_format(),
            Some(NativeToolFormat::Dsml { tag_separator }) if tag_separator == " "
        ));
    }

    #[test]
    fn the_vendored_encoder_renders_the_official_golden_bytes() {
        let front =
            ChatFrontend::select(None, "<｜Assistant｜>", Some(DSML_ENCODER_ASSET.as_bytes()));
        let opts = ember_core::RenderOptions {
            enable_thinking: Some(true),
            ..ember_core::RenderOptions::default()
        };
        let tools = serde_json::json!({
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
        });
        let rendered = front
            .render(
                &[
                    ember_core::Message::system("You are a helpful assistant."),
                    ember_core::Message::user("What's the weather?"),
                ],
                Some(&[tools]),
                &opts,
            )
            .expect("the vendored encoder renders");
        let golden = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ember-core/tests/chat_goldens/dsv41/tools_prompt.txt");
        let want = std::fs::read_to_string(&golden)
            .unwrap_or_else(|error| panic!("read {}: {error}", golden.display()));
        assert_eq!(rendered, want);
    }

    /// The prompt a GSM8K request renders with no `thinking` control is the
    /// official runtime's thinking prompt. The #254 ledger's 46.92 % run sent
    /// exactly this shape (messages only, `temperature: 0`); Ember answered it
    /// with the chat-mode prompt below, which closes the thinking block before
    /// the model can reason. The difference is the model contract, not a
    /// sampling coincidence: every GSM8K item rendered this way.
    #[test]
    fn a_gsm8k_prompt_opens_thinking_like_the_official_runtime() {
        let front =
            ChatFrontend::select(None, "<｜Assistant｜>", Some(DSML_ENCODER_ASSET.as_bytes()));
        assert!(front.style.thinking_by_default);
        assert!(front.prompt_opens_thinking(None));
        let question = "A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?";
        let opts = RenderOptions {
            style: front.style,
            ..RenderOptions::default()
        };
        let thinking = front
            .render(&[Message::user(question)], None, &opts)
            .expect("the vendored encoder renders");
        assert_eq!(
            thinking,
            concat!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ",
                "(range 1-100, the higher the value, the more thorough the reasoning)",
                "\n\n<｜User｜>A robe takes 2 bolts of blue fiber and half that much white ",
                "fiber.  How many bolts in total does it take?<｜Assistant｜><think>"
            )
        );
        let chat = RenderOptions {
            enable_thinking: Some(false),
            ..opts.clone()
        };
        let chat_prompt = front
            .render(&[Message::user(question)], None, &chat)
            .expect("the vendored encoder renders chat");
        assert_eq!(
            chat_prompt,
            concat!(
                "<｜begin▁of▁sentence｜><｜User｜>A robe takes 2 bolts of blue fiber and half ",
                "that much white fiber.  How many bolts in total does it take?",
                "<｜Assistant｜></think>"
            )
        );
        assert!(!front.prompt_opens_thinking(Some(false)));
    }

    #[test]
    fn an_encoder_asset_with_an_unknown_schema_refuses_by_name() {
        let asset = r#"{"schema":"deepseek-encoder/9","chat_template":"{{ messages }}"}"#;
        let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
        let refusal = front.refusal().expect("typed schema refusal");
        assert_eq!(refusal.code(), "external_encoder_required");
        let message = refusal.message();
        assert!(message.contains("deepseek-encoder/2"), "{message}");
        assert!(message.contains("deepseek-encoder/1"), "{message}");
        // A refused asset never renders: not through Jinja, not legacy.
        assert!(front
            .render(
                &[ember_core::Message::user("hi")],
                None,
                &ember_core::RenderOptions::default()
            )
            .is_err());
    }

    #[test]
    fn an_invalid_vendored_encoder_document_never_falls_back() {
        for asset in [
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v3"}"#,
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","extra":1}"#,
            r#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","reference_sha256":"00"}"#,
        ] {
            let front = ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
            let refusal = front.refusal().expect("typed refusal");
            assert_eq!(refusal.code(), "external_encoder_required", "{asset}");
            let message = refusal.message();
            assert!(message.contains("deepseek_encoder"), "{asset}: {message}");
        }
    }
    #[test]
    fn an_absent_encoder_asset_is_not_an_unreadable_one() {
        assert_eq!(
            encoder_read_error("container: no asset deepseek_encoder in the manifest"),
            None
        );
        // A declared asset that fails its digest, or an unauthenticated
        // payload-2 image, is a typed refusal carrying the container error -
        // never "absent", and never a silent switch to another family.
        for error in [
            "container: asset deepseek_encoder digest mismatch",
            "payload 2: the image is not authenticated",
        ] {
            let message = encoder_read_error(error).expect("a typed refusal");
            assert!(message.contains("cannot be read"), "{error}: {message}");
            assert!(message.contains(error), "{error}: {message}");
        }
    }

    #[test]
    fn a_marker_that_disagrees_with_the_template_is_refused() {
        let front = ChatFrontend::select(
            Some("{{ messages }}<function=example_function_name>"),
            "<|assistant|>",
            None,
        );
        assert!(front.refusal().is_some());
        assert!(!front.is_native());
        assert_eq!(front.style.format, ChatFormat::Unknown);
    }

    #[test]
    fn a_declared_legacy_marker_carries_its_format_without_a_template() {
        let front = ChatFrontend::select(None, "<|turn>", None);
        assert!(front.refusal().is_none());
        assert_eq!(front.style.format, ChatFormat::Gemma4);
        assert!(matches!(front.kind, ChatFrontendKind::Legacy(_)));

        // Retired Gemma 3 and Mistral markers fail closed as Unknown.
        for marker in ["<start_of_turn>", "[INST]"] {
            let front = ChatFrontend::select(None, marker, None);
            assert!(front.refusal().is_some(), "{marker}");
            assert_eq!(front.style.format, ChatFormat::Unknown, "{marker}");
            assert!(matches!(
                front.kind,
                ChatFrontendKind::Legacy(ChatFormat::Unknown)
            ));
        }
    }

    #[test]
    fn qwen35_im_start_stays_legacy() {
        let front = ChatFrontend::select(
            Some("{%- if enable_thinking is defined and enable_thinking is true %}<|im_start|>"),
            "<|im_start|>assistant\n",
            None,
        );
        assert!(!front.is_native());
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::ImStart)
        ));
    }

    /// The real E2B/12B/26B canonical templates are the only authenticated
    /// Gemma 4 identities. Each passes under the stale producer/control marker
    /// and renders the Gemma 4 generation prompt.
    #[test]
    fn the_real_canonical_gemma4_templates_are_authenticated() {
        for (label, source, bytes, sha256) in [
            (
                "E2B checkpoint",
                GEMMA4_CANONICAL_E2B,
                18_569usize,
                "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
            ),
            (
                "E2B annotated producer/control",
                GEMMA4_CANONICAL_E2B_ANNOTATED,
                18_593usize,
                "da76abd7d9f6d3fb5e095998c3a7d02b13d3ea0305a29270577c9086e622c153",
            ),
            (
                "12B/26B checkpoint",
                GEMMA4_CANONICAL_12B_26B,
                18_683usize,
                "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
            ),
        ] {
            assert_eq!(source.len(), bytes, "{label}");
            assert_eq!(
                hex::encode(sha2::Sha256::digest(source.as_bytes())),
                sha256,
                "{label}"
            );
            assert!(is_authenticated_canonical_gemma4(source), "{label}");

            let front = ChatFrontend::select(Some(source), STALE_GEMMA4_ASSISTANT_MARKER, None);
            assert!(front.refusal().is_none(), "{label}: {:?}", front.refusal());
            assert!(matches!(
                front.kind,
                ChatFrontendKind::Legacy(ChatFormat::Gemma4)
            ));
            assert_eq!(front.style.format, ChatFormat::Gemma4, "{label}");
            assert!(!front.style.thinking_by_default, "{label}");

            let opts = RenderOptions {
                style: front.style,
                ..RenderOptions::default()
            };
            let rendered = front
                .render(&[Message::user("hi")], None, &opts)
                .expect("the authenticated Gemma 4 template renders chat");
            assert_eq!(
                rendered, "<bos><|turn>user\nhi<turn|>\n<|turn>model\n",
                "{label}"
            );
            assert!(!rendered.contains("<|im_start|>"), "{label}: {rendered}");
        }
    }

    /// The real producer/control marker paired with the real annotated E2B
    /// template bytes. This is the fail-before/pass-after regression for the
    /// #196 guard: before the carve-out it returned `template_required`; now
    /// the template is the renderer's authority and chat reaches generation.
    #[test]
    fn the_existing_gemma4_package_pair_renders_its_authenticated_template() {
        let front = ChatFrontend::select(
            Some(GEMMA4_CANONICAL_E2B_ANNOTATED),
            STALE_GEMMA4_ASSISTANT_MARKER,
            None,
        );
        assert!(
            front.refusal().is_none(),
            "unexpected refusal: {:?}",
            front.refusal()
        );
        assert!(matches!(
            front.kind,
            ChatFrontendKind::Legacy(ChatFormat::Gemma4)
        ));
        assert_eq!(front.style.format, ChatFormat::Gemma4);
        assert!(!front.style.thinking_by_default);

        let opts = RenderOptions {
            style: front.style,
            ..RenderOptions::default()
        };
        let rendered = front
            .render(&[Message::user("hi")], None, &opts)
            .expect("the authenticated Gemma 4 template renders chat");
        assert_eq!(rendered, "<bos><|turn>user\nhi<turn|>\n<|turn>model\n");
        assert!(
            !rendered.contains("<|im_start|>"),
            "the stale marker must not select Qwen markers: {rendered}"
        );
    }

    /// A boot/chat smoke at the selection boundary: the regression was a 400
    /// `template_required` before generation, so success is a normal system/user
    /// render ending in the model generation turn.
    #[test]
    fn boot_chat_smoke_for_the_existing_gemma4_packages_reaches_generation() {
        let front = ChatFrontend::select(
            Some(GEMMA4_CANONICAL_E2B_ANNOTATED),
            STALE_GEMMA4_ASSISTANT_MARKER,
            None,
        );
        assert!(
            front.refusal().is_none(),
            "boot must not store template_required: {:?}",
            front.refusal()
        );
        let opts = RenderOptions {
            style: front.style,
            ..RenderOptions::default()
        };
        let rendered = front
            .render(
                &[Message::system("Be brief."), Message::user("hi")],
                None,
                &opts,
            )
            .expect("chat input reaches generation");
        assert!(
            rendered.starts_with("<bos><|turn>system\nBe brief.<turn|>\n"),
            "{rendered}"
        );
        assert!(rendered.ends_with("<|turn>model\n"), "{rendered}");
        assert!(!rendered.contains("<|im_start|>"), "{rendered}");
    }

    /// Review 2093's exact legacy-Qwen template contains both Gemma 4 turn
    /// tokens. Before the canonical-identity check it was silently rendered as
    /// Gemma; it must stay a typed `template_required` refusal.
    #[test]
    fn the_review_2093_mixed_legacy_qwen_template_is_refused() {
        let front = ChatFrontend::select(
            Some(REVIEW_MIXED_LEGACY_QWEN),
            STALE_GEMMA4_ASSISTANT_MARKER,
            None,
        );
        let refusal = front
            .refusal()
            .expect("the mixed legacy-Qwen template must refuse");
        assert_eq!(refusal.code(), "template_required");
        assert_eq!(front.style.format, ChatFormat::Unknown);
        assert!(!front.is_native());
    }

    /// Every mixed-family template that carries the Gemma 4 turn pair stays a
    /// typed refusal under the stale marker, including families that would
    /// otherwise enter the native GLM/DeepSeek paths first.
    #[test]
    fn mixed_family_templates_with_gemma4_tokens_are_template_required() {
        for (label, source) in [
            ("legacy Qwen/ImStart", REVIEW_MIXED_LEGACY_QWEN),
            (
                "Qwen/ImStart",
                "{{ messages }}<|im_start|>system\nhi<|im_end|><|turn>user\nhi<turn|>",
            ),
            (
                "Mistral/[INST]",
                "{{ bos_token }}[INST]hi[/INST]<|turn>user\nhi<turn|>",
            ),
            (
                "GLM/gMASK",
                "[gMASK]<sop><|assistant|><arg_key><|turn>user\nhi<turn|>",
            ),
            (
                "DeepSeek/DSML",
                "{{ messages }}<|turn>user\nhi<turn|><｜DSML｜tool_calls>",
            ),
            (
                "Gemma 3/<start_of_turn>",
                "<start_of_turn>user\nhi<end_of_turn><|turn>user\nhi<turn|>",
            ),
        ] {
            let front = ChatFrontend::select(Some(source), STALE_GEMMA4_ASSISTANT_MARKER, None);
            let refusal = front
                .refusal()
                .unwrap_or_else(|| panic!("{label}: mixed template was accepted"));
            assert_eq!(refusal.code(), "template_required", "{label}");
            assert_eq!(front.style.format, ChatFormat::Unknown, "{label}");
            assert!(!front.is_native(), "{label}");
        }
    }

    /// Even the real canonical bytes stop being canonical if another family's
    /// marker is appended. The digest is the identity, not the turn-token pair.
    #[test]
    fn canonical_gemma4_bytes_with_another_family_marker_are_refused() {
        for suffix in [
            "<|im_start|>assistant\n",
            "[INST]",
            "[gMASK]<sop><|assistant|><arg_key>",
            "<｜DSML｜tool_calls>",
            "<start_of_turn>",
        ] {
            let source = format!("{GEMMA4_CANONICAL_E2B_ANNOTATED}{suffix}");
            assert!(!is_authenticated_canonical_gemma4(&source), "{suffix}");
            let front = ChatFrontend::select(Some(&source), STALE_GEMMA4_ASSISTANT_MARKER, None);
            let refusal = front
                .refusal()
                .unwrap_or_else(|| panic!("mixed suffix {suffix:?} was accepted"));
            assert_eq!(refusal.code(), "template_required", "{suffix}");
        }
    }

    /// A single-byte change, or a shape-only synthetic template, is not one of
    /// the pinned canonical identities.
    #[test]
    fn only_the_pinned_canonical_bytes_are_authenticated() {
        let mutated = GEMMA4_CANONICAL_E2B.replacen("Google", "google", 1);
        assert_ne!(mutated.as_str(), GEMMA4_CANONICAL_E2B);
        assert!(!is_authenticated_canonical_gemma4(&mutated));
        let front = ChatFrontend::select(Some(&mutated), STALE_GEMMA4_ASSISTANT_MARKER, None);
        assert_eq!(
            front.refusal().expect("mutated bytes refuse").code(),
            "template_required"
        );

        let shape_only = "{{ bos_token }}<|turn>{{ messages }}<turn|>";
        assert!(!is_authenticated_canonical_gemma4(shape_only));
        assert_eq!(
            ChatFrontend::select(Some(shape_only), STALE_GEMMA4_ASSISTANT_MARKER, None)
                .refusal()
                .expect("shape-only template refuses")
                .code(),
            "template_required"
        );
    }

    /// Matching Gemma markers still select Gemma 4 without the canonical hash;
    /// the new identity check only narrows the stale-marker exception.
    #[test]
    fn matching_gemma4_markers_are_not_narrowed() {
        let shape_only = "{{ bos_token }}<|turn>{{ messages }}<turn|>";
        for source in [shape_only, GEMMA4_CANONICAL_E2B] {
            let front = ChatFrontend::select(Some(source), "<|turn>model\n", None);
            assert!(front.refusal().is_none(), "{source:?}");
            assert!(matches!(
                front.kind,
                ChatFrontendKind::Legacy(ChatFormat::Gemma4)
            ));
        }
    }

    /// The docs correction for review 2093: a Gemma template plus a DeepSeek
    /// marker takes the external-encoder path, not the Gemma or GLM path.
    #[test]
    fn a_gemma_template_with_a_deepseek_marker_requires_the_external_encoder() {
        let front = ChatFrontend::select(
            Some(GEMMA4_CANONICAL_E2B_ANNOTATED),
            "<｜Assistant｜>",
            None,
        );
        let refusal = front
            .refusal()
            .expect("DeepSeek marker without encoder refuses");
        assert_eq!(refusal.code(), "external_encoder_required");
        assert!(refusal.message().contains("deepseek_encoder"));

        let asset = r#"{"schema":"deepseek-encoder/1","chat_template":"{{ messages }}<｜DSML｜tool_calls>"}"#;
        let front = ChatFrontend::select(
            Some(GEMMA4_CANONICAL_E2B_ANNOTATED),
            "<｜Assistant｜>",
            Some(asset.as_bytes()),
        );
        assert!(front.refusal().is_none(), "{:?}", front.refusal());
        assert!(front.is_native());
        let rendered = front
            .render(&[Message::user("hi")], None, &RenderOptions::default())
            .expect("the encoder template renders");
        assert!(rendered.contains("<｜DSML｜tool_calls>"), "{rendered}");
        assert!(!rendered.contains("<|turn>"), "{rendered}");
    }

    /// The carve-out is exact: it does not make the authenticated template
    /// advisory, and it does not widen Qwen/GLM, Gemma 3, truncated Gemma 4 or
    /// any other mismatch into a fallback.
    #[test]
    fn the_gemma4_stale_marker_exception_is_not_a_generic_fallback() {
        let gemma3 = "<start_of_turn>user\n{{ messages[0].content }}<end_of_turn>";
        let qwen = "{{ messages }}<|im_start|>assistant\n";
        let truncated_gemma4 = "{{ bos_token }}<|turn>user\n{{ messages[0].content }}";
        let mixed_gemma3_and_gemma4 =
            "<start_of_turn>user\n{{ messages[0].content }}<end_of_turn><|turn><turn|>";
        for (source, marker) in [
            // The exception is Gemma 4 only; Gemma 3 keeps the #196 guard.
            (gemma3, STALE_GEMMA4_ASSISTANT_MARKER),
            // Not the exact known stale bytes.
            (GEMMA4_CANONICAL_E2B_ANNOTATED, "<|im_start|>assistant"),
            (GEMMA4_CANONICAL_E2B_ANNOTATED, "<|im_start|>system\n"),
            // A GLM marker cannot override a Gemma template.
            (GEMMA4_CANONICAL_E2B_ANNOTATED, "<|assistant|>"),
            // A Gemma marker cannot override a Qwen template.
            (qwen, "<|turn>model\n"),
            // The opening marker alone is not a verified canonical template.
            (truncated_gemma4, STALE_GEMMA4_ASSISTANT_MARKER),
            // `<start_of_turn>` precedence keeps an ambiguous mixed template
            // classified as Gemma 3, not Gemma 4.
            (mixed_gemma3_and_gemma4, STALE_GEMMA4_ASSISTANT_MARKER),
            // The review's mixed legacy-Qwen template is not a fallback.
            (REVIEW_MIXED_LEGACY_QWEN, STALE_GEMMA4_ASSISTANT_MARKER),
        ] {
            let front = ChatFrontend::select(Some(source), marker, None);
            let refusal = front
                .refusal()
                .unwrap_or_else(|| panic!("expected a typed refusal for {source:?} / {marker:?}"));
            assert_eq!(
                refusal.code(),
                "template_required",
                "{source:?} / {marker:?}"
            );
            assert_eq!(front.style.format, ChatFormat::Unknown, "{source:?}");
            assert!(!front.is_native(), "{source:?}");
        }
    }
