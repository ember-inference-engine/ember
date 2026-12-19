//! The `chat_jinja` tests, moved out of `chat_jinja.rs` unchanged.
    use super::*;
    use crate::chat::ToolCallMessage;
    use serde_json::json;

    const QWEN: &str = include_str!("../../tests/chat_templates/qwen38.jinja");
    const GLM: &str = include_str!("../../tests/chat_templates/glm53.jinja");

    fn weather_tools() -> Vec<Json> {
        vec![json!({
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
        })]
    }

    fn plain() -> Vec<Message> {
        vec![Message::user("Hello there!")]
    }
    fn weather_question() -> Vec<Message> {
        vec![Message::user("What's the weather?")]
    }
    fn system_user() -> Vec<Message> {
        vec![
            Message::system("You are a helpful assistant."),
            Message::user("What is 2+2?"),
        ]
    }
    fn assistant_reasoning() -> Vec<Message> {
        let mut reply = Message::assistant("The Moon pulls the oceans.");
        reply.reasoning = Some("Tides come from gravity.".into());
        vec![
            Message::user("Explain tides."),
            reply,
            Message::user("And the Sun?"),
        ]
    }
    fn tool_history() -> Vec<Message> {
        let mut call = Message::assistant("");
        call.tool_calls = vec![ToolCallMessage {
            id: Some("call_1".into()),
            name: "get_weather".into(),
            arguments: json!({
                "location": "Zürich",
                "unit": "celsius",
                "note": "emoji 😀 <tag> & 'quote'"
            }),
        }];
        let mut result = Message::user("{\"temp\": 21, \"sky\": \"晴れ\"}");
        result.role = "tool".into();
        result.tool_call_id = Some("call_1".into());
        vec![Message::user("What's the weather in Zürich?"), call, result]
    }

    struct Case {
        name: &'static str,
        messages: Vec<Message>,
        tools: Option<Vec<Json>>,
        opts: RenderOptions,
    }

    fn cases() -> Vec<Case> {
        let no_think = RenderOptions {
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        vec![
            Case {
                name: "plain",
                messages: plain(),
                tools: None,
                opts: RenderOptions::default(),
            },
            Case {
                name: "system",
                messages: system_user(),
                tools: None,
                opts: RenderOptions::default(),
            },
            Case {
                name: "assistant_reasoning",
                messages: assistant_reasoning(),
                tools: None,
                opts: RenderOptions::default(),
            },
            Case {
                name: "tool_history",
                messages: tool_history(),
                tools: None,
                opts: RenderOptions::default(),
            },
            Case {
                name: "tools_prompt",
                messages: weather_question(),
                tools: Some(weather_tools()),
                opts: RenderOptions::default(),
            },
            Case {
                name: "empty_tools",
                messages: weather_question(),
                tools: Some(Vec::new()),
                opts: RenderOptions::default(),
            },
            Case {
                name: "plain_nothink",
                messages: plain(),
                tools: None,
                opts: no_think,
            },
        ]
    }

    // Oracle: `tools/chat-goldens/generate.py`, which installs the HF/Helios
    // loader's JSON policy (ensure_ascii=false, sort_keys=false, no HTML
    // escaping) under Hugging Face's trim_blocks/lstrip_blocks loader flags.
    // It is deliberately not stock Jinja2 `tojson`: that filter sorts keys and
    // rejects the GLM template's `ensure_ascii=False` keyword.
    fn golden(family: &str, case: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/chat_goldens")
            .join(family)
            .join(format!("{case}.txt"));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    }

    fn render(
        source: &str,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> String {
        JinjaChatTemplate::compile(source)
            .unwrap()
            .render(messages, tools, opts)
            .unwrap()
    }

    #[test]
    fn both_shipped_templates_compile() {
        for (name, source) in [("qwen38", QWEN), ("glm53", GLM)] {
            let compiled = JinjaChatTemplate::compile(source)
                .unwrap_or_else(|e| panic!("{name} failed to compile: {e}"));
            let direct = compiled
                .render(&plain(), None, &RenderOptions::default())
                .unwrap();
            let free =
                render_chat_template(source, &plain(), None, &RenderOptions::default()).unwrap();
            assert_eq!(direct, free, "{name}");
        }
    }

    #[test]
    fn renders_exactly_like_the_official_loader() {
        for (family, source) in [("qwen38", QWEN), ("glm53", GLM)] {
            for case in cases() {
                let want = golden(family, case.name);
                let got = render(source, &case.messages, case.tools.as_deref(), &case.opts);
                assert_eq!(got, want, "{family}/{}", case.name);
            }
        }
    }

    #[test]
    fn weather_declaration_matches_the_official_loader_byte_for_byte() {
        // The review fixture: em dash, Japanese, Zürich 😀 and `<b> & 'x'`.
        // The oracle is the checked-in `tools_prompt` golden, generated by
        // tools/chat-goldens/generate.py from the HF/Helios JSON policy.
        let tools = weather_tools();
        for (family, source, expected_len) in
            [("qwen38", QWEN, 1546usize), ("glm53", GLM, 848usize)]
        {
            let got = render_chat_template(
                source,
                &weather_question(),
                Some(&tools),
                &RenderOptions::default(),
            )
            .unwrap();
            assert_eq!(got.len(), expected_len, "{family} bytes");
            assert_eq!(got, golden(family, "tools_prompt"), "{family}");
            assert!(got.contains("Get the weather for a city — 天気. <b> & 'x'"));
            assert!(got.contains("City name, e.g. Zürich 😀"));
            // Neither the ASCII-only form nor an HTML-safe form may appear.
            for escaped in [
                "\\u003c", "\\u003e", "\\u0026", "\\u0027", "\\u2014", "\\u5929", "\\u00fc",
                "\\ud83d",
            ] {
                assert!(!got.contains(escaped), "{family} rewrote {escaped}: {got}");
            }
        }
    }

    #[test]
    fn tojson_defaults_to_the_official_loader_policy() {
        // Helios's own format_json regression value, rendered through the same
        // `tojson` filter the templates use. Insertion order is `z`, then `a`.
        let value = json!({"z": "<é>😀&'", "a": [1e-6, false, null]});
        let got = render_chat_template(
            "{{ tools[0] | tojson }}",
            &plain(),
            Some(&[value]),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(got, "{\"z\": \"<é>😀&'\", \"a\": [1e-06, false, null]}");
        for escaped in ["\\u003c", "\\u003e", "\\u0026", "\\u0027", "\\u00e9"] {
            assert!(!got.contains(escaped), "HTML/ASCII rewrite: {got}");
        }
    }

    #[test]
    fn tojson_honors_ensure_ascii_sort_keys_separators_and_indent() {
        let value = json!({"z": "<é>😀&'", "a": [1e-6, false, null]});
        let ascii = render_chat_template(
            "{{ tools[0] | tojson(ensure_ascii=true, sort_keys=true, separators=[',', ':']) }}",
            &plain(),
            Some(std::slice::from_ref(&value)),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(
            ascii,
            "{\"a\":[1e-06,false,null],\"z\":\"<\\u00e9>\\ud83d\\ude00&'\"}"
        );

        let indented = render_chat_template(
            "{{ tools[0] | tojson(indent=2) }}",
            &plain(),
            Some(&[json!({"x": 2})]),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(indented, "{\n  \"x\": 2\n}");

        let string_indent = render_chat_template(
            "{{ tools[0] | tojson(indent='\t') }}",
            &plain(),
            Some(&[json!({"x": 2})]),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(string_indent, "{\n\t\"x\": 2\n}");
    }

    #[test]
    fn tojson_refuses_an_unknown_keyword_instead_of_silently_ignoring_it() {
        let error = render_chat_template(
            "{{ tools[0] | tojson(bogus=true) }}",
            &plain(),
            Some(&[json!({"z": 1, "a": 2})]),
            &RenderOptions::default(),
        )
        .expect_err("unknown tojson keyword must be refused");
        assert!(error.to_string().contains("bogus"), "{error}");
    }

    #[test]
    fn tojson_refuses_oversized_integer_indent_before_allocation() {
        // Review 2038 B8: both of these used to ask `" ".repeat(width)` for a
        // gigabyte or more. The declared width bound is checked first.
        for width in [i64::MAX, 1_000_000_000_i64] {
            let template = format!("{{{{ tools[0] | tojson(indent={width}) }}}}");
            let error = render_chat_template(
                &template,
                &plain(),
                Some(&[json!({"x": 1})]),
                &RenderOptions::default(),
            )
            .expect_err("oversized indent must be refused");
            assert!(error.to_string().contains("indent"), "{width}: {error}");
        }
    }

    #[test]
    fn tojson_bounds_indent_string_and_separator_lengths() {
        let value = json!({"x": 1});
        let render = |template: &str| {
            render_chat_template(
                template,
                &plain(),
                Some(std::slice::from_ref(&value)),
                &RenderOptions::default(),
            )
        };

        // An integer indent at the declared width is ordinary loader output.
        let at_limit = format!("{{{{ tools[0] | tojson(indent={MAX_TOJSON_INDENT_BYTES}) }}}}");
        assert!(render(&at_limit).is_ok());
        let over_limit = format!(
            "{{{{ tools[0] | tojson(indent={}) }}}}",
            MAX_TOJSON_INDENT_BYTES + 1
        );
        let error = render(&over_limit).expect_err("indent width over the limit");
        assert!(error.to_string().contains("indent width"), "{error}");

        // A literal string indent is length-checked while it is still borrowed.
        let indent = "x".repeat(100_000);
        let template = format!("{{{{ tools[0] | tojson(indent='{indent}') }}}}");
        let error = render(&template).expect_err("huge string indent");
        assert!(error.to_string().contains("indent string"), "{error}");

        // Both separators are bounded before either is copied.
        let separator = "s".repeat(100_000);
        let template = format!("{{{{ tools[0] | tojson(separators=['{separator}', ':']) }}}}");
        let error = render(&template).expect_err("huge separator");
        assert!(error.to_string().contains("separator"), "{error}");

        let at_limit = format!(
            "{{{{ tools[0] | tojson(separators=['{}', ':']) }}}}",
            "s".repeat(MAX_TOJSON_SEPARATOR_BYTES)
        );
        assert!(render(&at_limit).is_ok());
        let over_limit = format!(
            "{{{{ tools[0] | tojson(separators=['{}', ':']) }}}}",
            "s".repeat(MAX_TOJSON_SEPARATOR_BYTES + 1)
        );
        let error = render(&over_limit).expect_err("separator over the limit");
        assert!(error.to_string().contains("separator"), "{error}");
    }

    #[test]
    fn tojson_refuses_values_over_the_nesting_limit() {
        // Building the nested value is ordinary template work; serializing it
        // is not. The depth is checked iteratively before `to_value`, so this
        // does not recurse through the nested Rust frames.
        let depth = 1_000usize;
        let template = format!(
            "{{% set ns = namespace(x=[]) %}}{{% for i in range({depth}) %}}{{% set ns.x = [ns.x] %}}{{% endfor %}}{{{{ ns.x | tojson }}}}"
        );
        let error = render_chat_template(
            &template,
            &plain(),
            Some(&[json!({"x": 1})]),
            &RenderOptions::default(),
        )
        .expect_err("deep nesting must be refused");
        assert!(error.to_string().contains("nesting"), "{error}");
    }

    #[test]
    fn tojson_string_escaping_matches_serde_json_and_the_ascii_pass() {
        // The formatter now escapes straight into the bounded sink instead of
        // building a quoted copy first. Keep that byte-for-byte identical to
        // serde_json plus the loader's optional ASCII pass.
        use std::fmt::Write as _;

        let mut sample: String = (0u32..0x20)
            .map(|code| char::from_u32(code).expect("control character"))
            .collect();
        sample.push_str("\"\\/<> &'~\u{7f}é天😀\u{10ffff}");

        for ensure_ascii in [false, true] {
            let formatting = JsonFormatting {
                ensure_ascii,
                ..JsonFormatting::default()
            };
            let got = format_json_value(&json!(sample), &formatting).unwrap();
            let quoted = serde_json::to_string(&sample).unwrap();
            let expected = if ensure_ascii {
                let mut expected = String::new();
                for character in quoted.chars() {
                    if character <= '\u{7e}' {
                        expected.push(character);
                    } else {
                        for unit in character.encode_utf16(&mut [0; 2]) {
                            let _ = write!(expected, "\\u{unit:04x}");
                        }
                    }
                }
                expected
            } else {
                quoted
            };
            assert_eq!(got, expected, "ensure_ascii={ensure_ascii}");
        }
    }

    #[test]
    fn json_formatter_enforces_the_render_bound_from_the_first_byte() {
        let formatting = JsonFormatting::default();
        // `"abcd"` is exactly six bytes; one more byte is refused.
        assert_eq!(
            format_json_value_with_limit(&json!("abcd"), &formatting, 6).unwrap(),
            "\"abcd\""
        );
        let error = format_json_value_with_limit(&json!("abcde"), &formatting, 6)
            .expect_err("six-byte sink cannot hold a seven-byte string");
        assert!(error.to_string().contains("render limit"), "{error}");

        // Indentation and separators are charged to the same sink, not to a
        // buffer that is checked only after the whole value exists.
        let indented = JsonFormatting {
            indent: Some("  ".into()),
            ..JsonFormatting::default()
        };
        let value = json!({"a": [1, 2]});
        let exact = format_json_value(&value, &indented).unwrap().len();
        assert!(format_json_value_with_limit(&value, &indented, exact).is_ok());
        assert!(format_json_value_with_limit(&value, &indented, exact - 1).is_err());
    }

    #[test]
    fn tojson_value_size_is_checked_before_serde_conversion() {
        // The value itself already exists; the point is that the renderer must
        // not clone it into a second unbounded `serde_json::Value` first.
        let oversized = Value::from("x".repeat(MAX_RENDER_OUTPUT_BYTES + 1));
        let error = check_tojson_value_bounds(&oversized)
            .expect_err("a value over the render bound must be refused");
        assert!(error.to_string().contains("render limit"), "{error}");

        // Bytes expand to a JSON array of decimal numbers; a 2 MiB byte string
        // is over the 8 MiB lower bound before serde_json sees it.
        let bytes = Value::from_bytes(vec![0u8; MAX_RENDER_OUTPUT_BYTES / 4]);
        let error = check_tojson_value_bounds(&bytes)
            .expect_err("oversized Bytes must be refused before serde conversion");
        assert!(error.to_string().contains("render limit"), "{error}");
        let map = Value::from_object(BytesMap {
            key: bytes,
            value: Value::from(1),
        });
        let error = check_tojson_value_bounds(&map)
            .expect_err("a Bytes map key must be charged before serde conversion");
        assert!(error.to_string().contains("render limit"), "{error}");
    }

    #[test]
    fn tojson_refuses_a_lazy_sequence_while_it_is_iterated() {
        // The value has no declared length, so the only safe rule is a running
        // element count inside the iteration loop. This must return before the
        // stack or serde_json can grow with the sequence.
        let value = Value::make_iterable(|| {
            let mut yielded = 0;
            std::iter::from_fn(move || {
                yielded += 1;
                assert!(
                    yielded <= MAX_MATERIALIZED_ELEMENTS + 1,
                    "requested another element after the first over-budget one"
                );
                Some(Value::from(""))
            })
        });
        assert_eq!(value.len(), None, "exercise iteration, not a declared length");
        let error = check_tojson_value_bounds(&value)
            .expect_err("an unbounded lazy sequence must be refused");
        assert!(
            error.to_string().contains("materialization limit"),
            "{error}"
        );
    }

    #[test]
    fn glm_uses_glm_markers() {
        let plain = render(GLM, &plain(), None, &RenderOptions::default());
        assert!(plain.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Max"));
        assert!(!plain.contains("<|im_start|>"));

        let tools = weather_tools();
        let with_tools = render(
            GLM,
            &weather_question(),
            Some(&tools),
            &RenderOptions::default(),
        );
        assert!(with_tools.contains("<arg_key>"));
        assert!(with_tools.contains("<arg_value>"));
        assert!(!with_tools.contains("<|im_start|>"));

        let history = render(GLM, &tool_history(), None, &RenderOptions::default());
        assert!(history.contains("<|observation|>"));
        assert!(history.contains("<tool_call>get_weather<arg_key>"));
        assert!(!history.contains("<|im_start|>"));
    }

    #[test]
    fn qwen_uses_native_tool_block() {
        let tools = weather_tools();
        let with_tools = render(
            QWEN,
            &weather_question(),
            Some(&tools),
            &RenderOptions::default(),
        );
        assert!(with_tools.contains("<tools>"));
        assert!(with_tools.contains("<function=example_function_name>"));
        assert!(with_tools.contains("<tools>\n{\"type\": \"function\""));

        let empty = render(
            QWEN,
            &weather_question(),
            Some(&[]),
            &RenderOptions::default(),
        );
        assert!(!empty.contains("<tools>"));
        assert!(!empty.contains("You have access to the following functions"));

        let no_think = RenderOptions {
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let bare = render(QWEN, &plain(), None, &no_think);
        assert_eq!(
            bare,
            "<|im_start|>user\nHello there!<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(!bare.contains("Reasoning effort"));
    }

    #[test]
    fn qwen_tool_history_uses_native_markers() {
        let history = render(QWEN, &tool_history(), None, &RenderOptions::default());
        assert!(history.contains("<tool_call>"));
        assert!(history.contains("<function=get_weather>"));
        assert!(history.contains("<parameter=location>"));
        assert!(history.contains("<tool_response>"));
        assert!(history.contains("</tool_response>"));
    }

    #[test]
    fn family_detection_is_exact() {
        assert_eq!(ChatFamily::detect(QWEN), Some(ChatFamily::Qwen38));
        assert_eq!(ChatFamily::detect(GLM), Some(ChatFamily::Glm53));
        assert_eq!(
            ChatFamily::detect("<function=example_function_name>"),
            Some(ChatFamily::Qwen38)
        );
        assert_eq!(
            ChatFamily::detect("[gMASK]<sop><arg_key>"),
            Some(ChatFamily::Glm53)
        );
        assert_eq!(
            ChatFamily::detect("<｜Assistant｜>"),
            Some(ChatFamily::DeepSeekV41)
        );
        assert_eq!(
            ChatFamily::detect("<|DSML|tool_calls>"),
            Some(ChatFamily::DeepSeekV41)
        );
        // Half a signature is not a match.
        assert_eq!(ChatFamily::detect("[gMASK]<sop>"), None);
        assert_eq!(ChatFamily::detect("<arg_key>"), None);
        // An arbitrary template is unknown rather than guessed at.
        assert_eq!(ChatFamily::detect("{{ messages }}"), None);
        assert_eq!(ChatFamily::detect(""), None);
        // Qwen and GLM never classify as each other.
        assert_ne!(ChatFamily::detect(QWEN), Some(ChatFamily::Glm53));
        assert_ne!(ChatFamily::detect(GLM), Some(ChatFamily::Qwen38));
    }

    #[test]
    fn tool_choice_is_not_a_template_variable() {
        // The Python oracle for `tools_prompt` carried `tool_choice: "auto"`
        // in its context; both templates ignored it. Matching that oracle while
        // the Rust context has no `tool_choice` proves the choice never reaches
        // the prompt.
        for family in ["qwen38", "glm53"] {
            let want = golden(family, "tools_prompt");
            assert!(!want.contains("tool_choice"));
        }
        let tools = weather_tools();
        assert_eq!(
            render(
                QWEN,
                &weather_question(),
                Some(&tools),
                &RenderOptions::default()
            ),
            golden("qwen38", "tools_prompt")
        );
        assert_eq!(
            render(
                GLM,
                &weather_question(),
                Some(&tools),
                &RenderOptions::default()
            ),
            golden("glm53", "tools_prompt")
        );
    }

    #[test]
    fn malformed_history_arguments_are_refused() {
        let call = |arguments: Json| {
            let mut message = Message::assistant("");
            message.tool_calls = vec![ToolCallMessage {
                id: Some("call_1".into()),
                name: "get_weather".into(),
                arguments,
            }];
            vec![Message::user("weather?"), message]
        };
        let template = JinjaChatTemplate::compile(QWEN).unwrap();
        for arguments in [json!("not json"), json!("[1, 2]"), json!(42), json!(null)] {
            match template.render(&call(arguments), None, &RenderOptions::default()) {
                Err(Error::Container(message)) => {
                    assert!(message.contains("get_weather"), "{message}");
                    assert!(message.contains("not a JSON object"), "{message}");
                }
                other => panic!("expected a typed error, got {other:?}"),
            }
        }

        // A client that sent arguments as a JSON string gets the same prompt as
        // one that sent the object.
        let as_text = call(json!(
            r#"{"location":"Zürich","unit":"celsius","note":"emoji 😀 <tag> & 'quote'"}"#
        ));
        let as_object = call(json!({
            "location": "Zürich",
            "unit": "celsius",
            "note": "emoji 😀 <tag> & 'quote'"
        }));
        assert_eq!(
            template
                .render(&as_text, None, &RenderOptions::default())
                .unwrap(),
            template
                .render(&as_object, None, &RenderOptions::default())
                .unwrap()
        );
    }

    #[test]
    fn python_float_goldens_match_byte_for_byte() {
        // Generated by CPython 3.11: `json.dumps(v)` has the same float text as
        // `repr(v)` and Jinja's `tojson` (allow_nan defaults to true).
        let goldens: &[(f64, &str)] = &[
            (1e300, "1e+300"),
            (1e-7, "1e-07"),
            (1e20, "1e+20"),
            (1.0, "1.0"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1e-6, "1e-06"),
            (1.5e-5, "1.5e-05"),
            (std::f64::consts::PI, "3.141592653589793"),
            (0.1, "0.1"),
            (1.2345678901234567, "1.2345678901234567"),
            (1.234e16, "1.234e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (9007199254740992.0, "9007199254740992.0"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (2.2250738585072014e-308, "2.2250738585072014e-308"),
            // Review 2029: the exact binary value is ...39.25. CPython's
            // shortest tie break chooses the even final digit, not Rust
            // Debug's upward `.3`.
            (f64::from_bits(0x43119a71d3277dad), "1238722067160939.2"),
        ];
        for (value, expected) in goldens {
            let formatting = JsonFormatting {
                ensure_ascii: true,
                ..JsonFormatting::default()
            };
            assert_eq!(
                format_json_value(&json!(value), &formatting).unwrap(),
                *expected,
                "{value:?}"
            );
        }
        // Python's json.dumps(allow_nan=True) spelling, not a panic or a
        // non-JSON token.
        assert_eq!(python_float_repr(f64::NAN), "NaN");
        assert_eq!(python_float_repr(f64::INFINITY), "Infinity");
        assert_eq!(python_float_repr(f64::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn python_float_broad_and_targeted_goldens_have_zero_mismatches() {
        use std::io::Read;

        // Generated once by CPython (see tools/float-goldens/generate.py). The
        // renderer reads the checked-in goldens; it never invokes Python.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/float-goldens/python-float-goldens.tsv.gz");
        let mut text = String::new();
        flate2::read::GzDecoder::new(
            std::fs::File::open(&path)
                .unwrap_or_else(|error| panic!("open {}: {error}", path.display())),
        )
        .read_to_string(&mut text)
        .expect("gunzip float goldens");

        let mut broad = 0usize;
        let mut targeted = 0usize;
        let mut extra = 0usize;
        let mut mismatches = Vec::new();
        for (line_number, line) in text.lines().enumerate() {
            let mut parts = line.split('\t');
            let tag = parts.next().expect("tag");
            let bits = parts.next().expect("bits");
            let expected = parts.next().expect("repr");
            assert!(
                parts.next().is_none(),
                "line {}: extra column",
                line_number + 1
            );
            match tag {
                "broad" => broad += 1,
                "targeted" => targeted += 1,
                "extra" => extra += 1,
                other => panic!("line {}: unknown tag {other:?}", line_number + 1),
            }
            let bits = u64::from_str_radix(bits, 16)
                .unwrap_or_else(|error| panic!("line {}: bits: {error}", line_number + 1));
            let value = f64::from_bits(bits);
            let observed = python_float_repr(value);
            if observed != expected {
                mismatches.push(format!("{tag} {bits:016x}: {observed:?} != {expected:?}"));
            }
        }

        assert_eq!(broad, 15_028, "broad review suite");
        assert_eq!(targeted, 105_530, "targeted .25/.75/.5 review suite");
        assert!(extra >= 22, "notation and exact-bit controls: {extra}");
        assert!(
            mismatches.is_empty(),
            "{} CPython float mismatches (first 8): {:#?}",
            mismatches.len(),
            &mismatches[..mismatches.len().min(8)]
        );

        let exact = f64::from_bits(0x43119a71d3277dad);
        assert_eq!(exact.to_bits(), 0x43119a71d3277dad);
        assert_eq!(exact.fract(), 0.25);
        assert_eq!(python_float_repr(exact), "1238722067160939.2");
    }

    #[test]
    fn tojson_floats_reach_the_prompt_as_python_spells_them() {
        let mut call = Message::assistant("");
        call.tool_calls = vec![ToolCallMessage {
            id: Some("call_1".into()),
            name: "get_weather".into(),
            arguments: json!({
                "a": 1e300,
                "b": 1e-7,
                "c": 1e20,
                "d": 1.0,
                "e": f64::from_bits(0x43119a71d3277dad),
            }),
        }];
        let messages = vec![Message::user("weather?"), call];
        for source in [QWEN, GLM] {
            let rendered = render(source, &messages, None, &RenderOptions::default());
            for golden in ["1e+300", "1e-07", "1e+20", "1.0", "1238722067160939.2"] {
                assert!(
                    rendered.contains(golden),
                    "Python float {golden} missing from {rendered}"
                );
            }
            // Rust's Display would have expanded these into hundreds of digits
            // or a leading-zero decimal; neither may appear as an argument.
            assert!(!rendered.contains("0000000000000000000000000000000000000000000"));
            assert!(!rendered.contains("0.0000001"));
        }
    }

    #[derive(Debug)]
    struct BytesMap {
        key: Value,
        value: Value,
    }

    impl minijinja::value::Object for BytesMap {
        fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
            minijinja::value::ObjectRepr::Map
        }

        fn get_value(self: &std::sync::Arc<Self>, key: &Value) -> Option<Value> {
            (key == &self.key).then(|| self.value.clone())
        }

        fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
            minijinja::value::Enumerator::Iter(Box::new(std::iter::once(self.key.clone())))
        }

        fn enumerator_len(self: &std::sync::Arc<Self>) -> Option<usize> {
            Some(1)
        }
    }

    #[test]
    fn content_budget_charges_bytes_in_sequences_and_map_keys() {
        // A printable root byte string uses its lossy-UTF-8 Display length, not
        // the Debug spelling used for nested Bytes.
        let printable = Value::from_bytes(vec![b'x'; MAX_RENDER_OUTPUT_BYTES / 2]);
        assert!(
            check_value_content_bounds(&printable, StringifyMode::Display, "bytes").is_ok(),
            "a printable root byte string under the render bound must be accepted"
        );
        let root = Value::from_bytes(vec![b'x'; MAX_RENDER_OUTPUT_BYTES + 1]);
        let error = check_value_content_bounds(&root, StringifyMode::Display, "bytes")
            .expect_err("a root byte string over the Display budget must be refused");
        assert!(
            error.to_string().contains("stringification limit"),
            "root Bytes: {error}"
        );

        // `Display` of a root byte string is lossy UTF-8, but `pprint` uses
        // `{:#?}` and pays the escaped Debug length at the root too.
        let control = Value::from_bytes(vec![0u8; MAX_RENDER_OUTPUT_BYTES / 4]);
        check_value_content_bounds(&control, StringifyMode::Display, "bytes")
            .expect("a 2 MiB NUL byte string has a 2 MiB lossy Display");
        let error = check_value_content_bounds(&control, StringifyMode::Pretty, "bytes")
            .expect_err("pprint must charge the root Bytes escaped length");
        assert!(
            error.to_string().contains("stringification limit"),
            "root Bytes pprint: {error}"
        );

        let bytes = Value::from_bytes(vec![0u8; MAX_RENDER_OUTPUT_BYTES / 4]);
        let nested = Value::from(vec![bytes.clone()]);
        let error = check_value_content_bounds(&nested, StringifyMode::Display, "bytes")
            .expect_err("nested Bytes must be charged by their Debug length");
        assert!(
            error.to_string().contains("stringification limit"),
            "nested Bytes: {error}"
        );

        let map = Value::from_object(BytesMap {
            key: bytes,
            value: Value::from(1),
        });
        let error = check_value_content_bounds(&map, StringifyMode::Display, "bytes")
            .expect_err("a Bytes map key must be charged by its Debug length");
        assert!(
            error.to_string().contains("stringification limit"),
            "Bytes map key: {error}"
        );

        // Review 2068: printable bytes render one byte per input byte. A 2 MiB
        // printable key is a valid one-entry map (2,097,160 Display bytes),
        // not an 8 MiB Debug worst case.
        let printable_key = Value::from_bytes(vec![b'x'; 2 * 1024 * 1024]);
        let printable_map = Value::from_object(BytesMap {
            key: printable_key.clone(),
            value: Value::from(1),
        });
        let actual = format!("{printable_map}");
        assert_eq!(actual.len(), 2_097_160);
        assert_eq!(
            debug_bytes_len(&printable_key),
            Some(2 * 1024 * 1024 + 3),
            "nested printable Bytes are charged their actual escape_ascii length"
        );
        check_value_content_bounds(&printable_map, StringifyMode::Display, "bytes")
            .expect("a printable Bytes map key under the render bound must be accepted");

        // The installed `string` filter uses `ContentBudget` and `state.format`;
        // its output for the accepted value stays byte-identical to Display.
        let env = environment();
        let rendered = env
            .render_str(
                "{{ value | string }}",
                minijinja::context! { value => printable_map },
            )
            .expect("the installed string filter must accept the printable map");
        assert_eq!(rendered, actual);
    }

    #[test]
    fn debug_bytes_len_matches_the_actual_escape_ascii_spelling() {
        for raw in [
            b"printable ascii".to_vec(),
            (0..=255).collect::<Vec<u8>>(),
            b"\"'\\\t\n\r\x7f\x80".to_vec(),
            vec![b'x'; 2 * 1024 * 1024],
        ] {
            let value = Value::from_bytes(raw);
            assert_eq!(
                debug_bytes_len(&value),
                Some(format!("{value:?}").len()),
                "debug_bytes_len must equal the actual Debug spelling"
            );
        }
    }

    #[test]
    fn hostile_templates_are_resource_bounded() {
        let nested =
            "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}";
        let compiled = JinjaChatTemplate::compile(nested).expect("the loop template compiles");
        let error = compiled
            .render(&plain(), None, &RenderOptions::default())
            .expect_err("the nested loop must exhaust fuel");
        assert!(
            error.to_string().contains("fuel"),
            "typed resource refusal: {error}"
        );

        let oversized = "x".repeat(MAX_TEMPLATE_BYTES + 1);
        let error = match JinjaChatTemplate::compile(&oversized) {
            Ok(_) => panic!("template size bound"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("template source"), "{error}");

        let mut writer = LimitedOutput::new(4);
        assert!(std::io::Write::write_all(&mut writer, b"abcdef").is_err());
        assert!(writer.exceeded);
    }

    #[test]
    fn template_raise_exception_is_a_typed_error() {
        let template = JinjaChatTemplate::compile(QWEN).unwrap();
        match template.render(&[], None, &RenderOptions::default()) {
            Err(Error::Container(message)) => assert_eq!(message, "No messages provided."),
            other => panic!("expected a typed error, got {other:?}"),
        }
        let opts = RenderOptions {
            reasoning_effort: Some("turbo".into()),
            ..RenderOptions::default()
        };
        match template.render(&plain(), None, &opts) {
            Err(Error::Container(message)) => {
                assert!(
                    message.contains("Unexpected reasoning effort turbo"),
                    "{message}"
                );
            }
            other => panic!("expected a typed error, got {other:?}"),
        }
    }
