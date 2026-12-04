    use super::*;
    use serde_json::json;

    fn plain() -> Vec<Message> {
        vec![Message::user("Hello there!")]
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
        // Both of these used to ask `" ".repeat(width)` for a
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
    fn family_detection_is_exact() {
        let qwen = "<|im_start|>assistant\n<function=example_function_name>";
        let glm = "[gMASK]<sop><|assistant|><arg_key>";
        assert_eq!(ChatFamily::detect(qwen), Some(ChatFamily::Qwen38));
        assert_eq!(ChatFamily::detect(glm), Some(ChatFamily::Glm53));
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
        assert_ne!(ChatFamily::detect(qwen), Some(ChatFamily::Glm53));
        assert_ne!(ChatFamily::detect(glm), Some(ChatFamily::Qwen38));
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
            // The exact binary value is...39.25. CPython's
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

        // Generated once by CPython (see fixtures/template/generate.py). The
        // renderer reads the checked-in goldens; it never invokes Python.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/template/python-float-goldens.tsv.gz");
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

        assert_eq!(broad, 15_028, "broad suite");
        assert_eq!(targeted, 105_530, "targeted .25/.75/.5 suite");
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

        // Printable bytes render one byte per input byte. A 2 MiB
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

