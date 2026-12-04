//! The `grammar_serve` tests, moved out of `grammar_serve.rs` unchanged.
    use super::*;
    use ember_core::manifest::CatalogRow;
    use ember_core::{Graph, Node, Record};

    fn catalog(function: &str) -> Vec<CatalogRow> {
        vec![CatalogRow {
            module: "m".into(),
            function: function.into(),
            kinds: vec![8],
            attrs: Vec::new(),
        }]
    }

    fn node(catalog: u64, arg: [u8; 8]) -> Graph {
        Graph {
            records: vec![Record::Node(Node {
                catalog,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: vec![arg.to_vec()],
                slots: Vec::new(),
            })],
        }
    }

    #[test]
    fn response_format_maps_to_the_documented_schemas() {
        assert_eq!(
            response_format_schema(&json!({"response_format": {"type": "text"}})).unwrap(),
            None
        );
        assert_eq!(
            response_format_schema(&json!({"response_format": {"type": "json_object"}}))
                .unwrap()
                .unwrap(),
            json!({"type": "object"})
        );
        assert_eq!(
            response_format_schema(&json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}
                }
            }))
            .unwrap()
            .unwrap()["properties"]["a"]["type"],
            "string"
        );
        for bad in [
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}),
            json!({"response_format": {"type": "json_schema"}}),
            json!({"response_format": {"type": "regex"}}),
            json!({"response_format": {"type": "json_schema", "json_schema": {"schema": []}}}),
            json!({"response_format": "json"}),
        ] {
            let err = response_format_schema(&bad).unwrap_err();
            assert_eq!(err.code(), "invalid_request");
        }
    }

    #[test]
    fn the_consumer_node_must_bind_the_plan_mask_address() {
        let mask_va = 0x8118_0000_0000u64;
        let graph = node(0, mask_va.to_le_bytes());
        assert!(graph_consumes_mask(
            &graph,
            &catalog("grammar_mask_kernel"),
            mask_va
        ));
        assert!(!graph_consumes_mask(
            &graph,
            &catalog("sample_kernel"),
            mask_va
        ));
        assert!(!graph_consumes_mask(
            &graph,
            &catalog("grammar_mask_kernel"),
            mask_va + 8
        ));
    }

    #[test]
    fn mask_rows_are_lsb_first_and_bounded_by_words() {
        let row = vec![0x0000_0020, 1, 0x8000_0000u32];
        let write = mask_write(3, 2, 3, &row);
        assert_eq!(write.buffer, "sampling_grammar_mask");
        assert_eq!(write.offset, 2 * 3 * 4);
        assert_eq!(write.launch, 3);
        assert_eq!(
            write.data.unwrap(),
            [0x20, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0x80]
        );
        assert_eq!(admission_mask_write(0, 1, 3, &row).offset, 3 * 4);
        assert_eq!(admission_enabled_write(0, 1, true).offset, 4);
        assert_eq!(disabled_mask(2), vec![u32::MAX, u32::MAX]);
    }

#[test]
fn disabled_mask_write_and_indexed_detect_match_reference() {
    for (launch, row, words) in [(0usize, 0usize, 1usize), (2, 5, 16), (0, 31, 64)] {
        let direct = disabled_mask_write(launch, row, words);
        let via_mask = mask_write(launch, row, words, &disabled_mask(words));
        assert_eq!(direct, via_mask);
    }
    let custom = vec![0x1234_5678u32, 0x9abc_def0, 0x00ff_ff00, 0xffff_ffff];
    let writes = crate::serve::batch_grammar_writes(
        [
            (0, Some(custom.as_slice())),
            (3, None),
            (7, Some(custom.as_slice())),
        ],
        custom.len(),
    );
    assert_eq!(writes[0], mask_write(0, 0, custom.len(), &custom));
    assert_eq!(
        writes[1],
        mask_write(0, 3, custom.len(), &disabled_mask(custom.len()))
    );
    assert_eq!(writes[2], mask_write(0, 7, custom.len(), &custom));

    let mask_va = 0x8118_0000_0000u64;
    let rows = vec![
        CatalogRow {
            module: "m".into(),
            function: "sample_kernel".into(),
            kinds: vec![8],
            attrs: Vec::new(),
        },
        CatalogRow {
            module: "m".into(),
            function: "_ZN5flare19grammar_mask_kernelEv".into(),
            kinds: vec![8],
            attrs: Vec::new(),
        },
    ];
    let flags = grammar_catalog_flags(&rows);
    let va_bytes = mask_va.to_le_bytes();
    let bound = node(1, va_bytes);
    let wrong_fn = node(0, va_bytes);
    let wrong_va = node(1, (mask_va + 8).to_le_bytes());
    assert_eq!(
        graph_consumes_mask_indexed(&bound, &flags, &va_bytes),
        graph_consumes_mask(&bound, &rows, mask_va)
    );
    assert_eq!(
        graph_consumes_mask_indexed(&wrong_fn, &flags, &va_bytes),
        graph_consumes_mask(&wrong_fn, &rows, mask_va)
    );
    assert_eq!(
        graph_consumes_mask_indexed(&wrong_va, &flags, &va_bytes),
        graph_consumes_mask(&wrong_va, &rows, mask_va)
    );
}

    fn function_tool(name: &str, parameters: Value) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": format!("the {name} function"),
                "parameters": parameters,
            },
        })
    }

    fn weather(name: &str) -> Value {
        function_tool(
            name,
            json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
        )
    }

    fn city_tool(name: &str, city: &str) -> Value {
        function_tool(
            name,
            json!({
                "type": "object",
                "$defs": {"city": {"type": "string", "enum": [city]}},
                "properties": {"city": {"$ref": "#/$defs/city"}},
                "required": ["city"],
            }),
        )
    }

    #[test]
    fn tool_plan_ignores_thinking_on_a_tool_turn() {
        let plan = tool_plan(&json!({"tools": [weather("a")], "thinking": true}))
            .expect("thinking + tools is accepted");
        assert!(plan.unwrap().constraining());
    }

    #[test]
    fn tool_history_rejects_duplicate_and_unmatched_call_ids() {
        let duplicate = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "x"}
        ]});
        let error = validate_tool_history(&duplicate).unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("duplicates"));
        assert!(error.message().contains("tool_call_id"));
        assert!(error.message().contains("\"a\""));

        let unmatched = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "missing", "content": "x"}
        ]});
        let error = validate_tool_history(&unmatched).unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("does not match"));
        assert!(error.message().contains("\"missing\""));

        let valid = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "x"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "b", "content": "y"}
        ]});
        assert!(validate_tool_history(&valid).is_ok());
    }

    #[test]
    fn a_tool_request_needs_a_nonempty_well_formed_declaration() {
        let req = json!({"tools": [weather("weather")]});
        assert!(tool_request(&req));
        let plan = tool_plan(&req).unwrap().unwrap();
        assert_eq!(plan.tools.len(), 1);
        assert_eq!(plan.choice, Some(ToolChoicePlan::Any));

        // Two tools, auto/required/absent, are all one constrained call.
        let req = json!({"tools": [weather("a"), weather("b")], "tool_choice": "required"});
        assert!(tool_request(&req));
        let req = json!({"tools": [weather("a"), weather("b")], "tool_choice": "auto"});
        assert!(tool_request(&req));
        let req = json!({"tools": [weather("a"), weather("b")]});
        assert_eq!(tool_plan(&req).unwrap().unwrap().tools.len(), 2);

        // `tool_choice: none` declares but does not call: no grammar, no
        // capability, no preamble.
        let req = json!({"tools": [weather("a")], "tool_choice": "none"});
        assert!(!tool_request(&req));
        assert!(!tool_plan(&req).unwrap().unwrap().constraining());
        assert!(tool_plan(&json!({})).unwrap().is_none());
        let neutral = tool_plan(&json!({"tools": []})).unwrap().unwrap();
        assert!(neutral.neutral());
        assert!(!neutral.constraining());
        assert!(!tool_request(&json!({"tools": []})));
        assert!(tool_plan(&json!({"tools": [], "tool_choice": "auto"})).is_ok());
        assert!(tool_plan(&json!({"tools": [], "tool_choice": "required"})).is_err());
        // Without a `tools` array, every valid choice resolves to the neutral
        // path, as the production converter does.
        assert!(tool_plan(&json!({"tool_choice": "auto"}))
            .unwrap()
            .is_none());
        assert!(tool_plan(&json!({"tool_choice": "required"}))
            .unwrap()
            .is_none());
        assert!(tool_plan(&json!({"tool_choice": "none"}))
            .unwrap()
            .is_none());
        assert!(tool_plan(
            &json!({"tool_choice": {"type": "function", "function": {"name": "a"}}})
        )
        .unwrap()
        .is_none());
        assert!(tool_plan(&json!({"tool_choice": "sometimes"})).is_err());
        let empty_parameters = tool_plan(&json!({"tools": [function_tool("a", json!({}))]}))
            .unwrap()
            .unwrap();
        assert_eq!(
            empty_parameters.tools[0].parameters,
            json!({"type": "object"}),
            "an omitted/empty parameters document is normalized to an object schema"
        );

        // A named choice selects exactly that tool.
        let req = json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        });
        assert!(tool_request(&req));
        let plan = tool_plan(&req).unwrap().unwrap();
        assert_eq!(
            plan.callable().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            ["b"]
        );

        let too_many: Vec<Value> = (0..=MAX_TOOLS)
            .map(|index| function_tool(&format!("t{index}"), json!({})))
            .collect();
        let error = tool_plan(&json!({"tools": too_many})).unwrap_err();
        assert_eq!(error.code(), "invalid_request", "{error}");
        assert!(error.message().contains("at most"), "{error}");

        for (req, needle) in [
            (json!({"tools": [{"type": "function"}]}), "function object"),
            (
                json!({"tools": [{"function": weather("a")["function"].clone()}]}),
                "type",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "a", "extra": 1}}]}),
                "unknown key",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "a"}, "extra": 1}]}),
                "unknown key",
            ),
            (
                json!({"tools": [function_tool("a b", json!({}))]}),
                "must match",
            ),
            (
                json!({"tools": [function_tool(&"a".repeat(65), json!({}))]}),
                "must match",
            ),
            (
                json!({"tools": [weather("dup"), weather("dup")]}),
                "duplicates",
            ),
            (
                json!({"tools": [function_tool("a", json!([]))]}),
                "parameters must be an object",
            ),
            (
                json!({"tools": [function_tool("a", json!({"type": "array"}))]}),
                "must describe a JSON object",
            ),
            (
                json!({"tools": [{"type": "custom", "function": {"name": "a"}}]}),
                "only function",
            ),
            (
                json!({
                    "tools": [weather("a")],
                    "tool_choice": {"type": "function", "function": {"name": "missing"}},
                }),
                "not a declared function",
            ),
            (
                json!({"tools": [weather("a")], "tool_choice": {"type": "auto"}}),
                "type: \"function\"",
            ),
            (
                json!({"tools": [weather("a")], "tool_choice": "sometimes"}),
                "not supported",
            ),
        ] {
            let error = tool_plan(&req).expect_err(&format!("must refuse {req}"));
            assert_eq!(error.code(), "invalid_request", "{req}: {error}");
            assert!(error.message().contains(needle), "{req}: {error}");
            assert!(
                !tool_request(&req),
                "a refused request is not a tool request"
            );
        }
    }

    #[test]
    fn tool_parameters_are_gated_by_the_enforced_schema_subset() {
        let req = json!({"tools": [function_tool(
            "a",
            json!({"type": "object", "properties": {"x": {"$ref": "#/nope"}}}),
        )]});
        let error = tool_plan(&req).unwrap_err();
        assert_eq!(error.code(), "unsupported_schema", "{error}");
        assert!(error.message().contains("keyword `$ref`"), "{error}");
        assert!(
            error.message().contains("`#/properties/x/$ref`"),
            "the refusal names the path: {error}"
        );

        // The same gate now covers `response_format`.
        let req = json!({
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "x", "schema": {"type": "object", "unevaluatedProperties": false}
            }}
        });
        let error = response_format_schema(&req).unwrap_err();
        assert_eq!(error.code(), "unsupported_schema");
        assert!(
            error.message().contains("keyword `unevaluatedProperties`"),
            "{error}"
        );
    }

    #[test]
    fn an_absent_parameters_member_is_omitted_only_for_dsml() {
        let plan = tool_plan(&json!({"tools": [{
            "type": "function",
            "function": {"name": "ping", "description": "Ping."},
        }]}))
        .unwrap()
        .unwrap();
        let native = plan.declarations_json(false);
        assert_eq!(
            native[0]["function"]["parameters"],
            json!({"type": "object"}),
            "the other native templates keep their historical default"
        );
        let dsml = plan.declarations_json(true);
        assert!(
            dsml[0]["function"].get("parameters").is_none(),
            "the DSML encoder writes {{}} for an absent member"
        );

        let declared = tool_plan(&json!({"tools": [{
            "type": "function",
            "function": {"name": "ping", "parameters": {}},
        }]}))
        .unwrap()
        .unwrap();
        assert_eq!(
            declared.declarations_json(true)[0]["function"]["parameters"],
            json!({"type": "object"}),
            "an explicitly declared empty schema is still a member"
        );
    }

    #[test]
    fn tools_are_one_grammar_and_one_call() {
        for (extra, needle) in [
            (
                json!({"response_format": {"type": "json_object"}}),
                "response_format",
            ),
            (json!({"logprobs": true}), "logprobs"),
            (json!({"top_logprobs": 2}), "logprobs"),
        ] {
            let mut req = json!({"tools": [weather("a")]});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let error = tool_plan(&req).expect_err(&format!("must refuse {req}"));
            assert_eq!(error.code(), "invalid_request", "{req}: {error}");
            assert!(error.message().contains(needle), "{req}: {error}");
        }
        for extra in [
            json!({"stop": ["END"]}),
            json!({"stop": "END"}),
            json!({"parallel_tool_calls": true}),
            json!({"thinking": true}),
        ] {
            let mut req = json!({"tools": [weather("a")]});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(tool_plan(&req).is_ok(), "now accepted at plan level: {req}");
        }
        // Neutral spellings stay accepted.
        for extra in [
            json!({"response_format": null}),
            json!({"stop": []}),
            json!({"logprobs": false}),
            json!({"top_logprobs": 0}),
            json!({"thinking": false}),
            json!({"parallel_tool_calls": false}),
        ] {
            let mut req = json!({"tools": [weather("a")], "tool_choice": "none"});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(tool_plan(&req).is_ok(), "{req}");
        }
        // `strict` is accepted in both spellings; the grammar is always on.
        for strict in [json!(true), json!(false)] {
            let req = json!({"tools": [{
                "type": "function",
                "function": {"name": "a", "strict": strict, "parameters": {"type": "object"}},
            }]});
            let plan = tool_plan(&req).unwrap().unwrap();
            let declarations = plan.declarations_json(false);
            assert_eq!(
                declarations[0]["function"]["strict"], strict,
                "the accepted declaration is preserved for the template"
            );
        }
    }

    #[test]
    fn tool_grammar_is_one_call_object_or_an_anyof_of_tools() {
        let single = tool_plan(&json!({"tools": [weather("a")]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&single);
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["properties"]["name"], json!({"const": "a"}));
        assert_eq!(schema["properties"]["arguments"]["type"], "object");
        assert_eq!(schema["required"], json!(["name", "arguments"]));
        assert_eq!(schema["additionalProperties"], false);
        assert!(schema.get("anyOf").is_none());

        let multi = tool_plan(&json!({"tools": [weather("a"), weather("b")]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&multi);
        let alternatives = schema["anyOf"].as_array().expect("anyOf for two tools");
        assert_eq!(alternatives.len(), 2);
        assert_eq!(alternatives[0]["properties"]["name"], json!({"const": "a"}));
        assert_eq!(alternatives[1]["properties"]["name"], json!({"const": "b"}));
        // Every alternative is validated by the same subset gate.
        grammar_schema::validate(&schema).expect("the tool grammar is a valid subset schema");

        let named = tool_plan(&json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        }))
        .unwrap()
        .unwrap();
        let schema = tool_grammar(&named);
        assert_eq!(schema["properties"]["name"], json!({"const": "b"}));
        assert!(schema.get("anyOf").is_none());
    }

    #[test]
    fn tool_parameters_local_refs_resolve_in_the_wrapper() {
        let single = tool_plan(&json!({"tools": [city_tool("a", "Paris")]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&single);
        assert_eq!(
            schema["properties"]["arguments"]["properties"]["city"]["$ref"],
            json!("#/properties/arguments/$defs/city")
        );
        assert_eq!(
            schema["properties"]["arguments"]["$defs"]["city"]["enum"],
            json!(["Paris"])
        );
        grammar_schema::validate(&schema).expect("single tool resolves its local ref");

        let multi = tool_plan(&json!({
            "tools": [city_tool("a", "Paris"), city_tool("b", "Rome")]
        }))
        .unwrap()
        .unwrap();
        let schema = tool_grammar(&multi);
        let alternatives = schema["anyOf"].as_array().expect("anyOf for two tools");
        for (index, city) in ["Paris", "Rome"].iter().enumerate() {
            let prefix = format!("#/anyOf/{index}/properties/arguments");
            assert_eq!(
                alternatives[index]["properties"]["arguments"]["properties"]["city"]["$ref"],
                json!(format!("{prefix}/$defs/city"))
            );
            assert_eq!(
                alternatives[index]["properties"]["arguments"]["$defs"]["city"]["enum"],
                json!([city])
            );
        }
        grammar_schema::validate(&schema).expect("each alternative resolves its own $defs");

        // Construction is pure: the stored plan is not mutated.
        assert_eq!(tool_grammar(&multi), tool_grammar(&multi));
    }

    #[test]
    fn const_values_that_contain_ref_keys_are_not_rewritten() {
        let parameters = json!({
            "type": "object",
            "$defs": {"city": {"type": "string", "enum": ["Paris"]}},
            "properties": {
                "payload": {"const": {"$ref": "#/$defs/city"}},
                "city": {"$ref": "#/$defs/city"},
            },
            "required": ["payload", "city"],
        });
        let plan = tool_plan(&json!({"tools": [function_tool("a", parameters)]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&plan);
        assert_eq!(
            schema["properties"]["arguments"]["properties"]["payload"]["const"],
            json!({"$ref": "#/$defs/city"}),
            "const data is not a schema position"
        );
        assert_eq!(
            schema["properties"]["arguments"]["properties"]["city"]["$ref"],
            json!("#/properties/arguments/$defs/city")
        );
        grammar_schema::validate(&schema).expect("literal data does not affect resolution");
    }

    #[test]
    fn local_refs_compile_in_the_tool_grammar() {
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
                "a": 5, "b": 6, "c": 7
            }},
            "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 8, 1)
            .expect("fixture tokenizer");
        for tools in [
            vec![city_tool("a", "a")],
            vec![city_tool("a", "a"), city_tool("b", "b")],
        ] {
            let plan = tool_plan(&json!({"tools": tools})).unwrap().unwrap();
            let mut request = engine
                .request(tool_grammar(&plan))
                .expect("local refs resolve in the compiled wrapper");
            match request.step().expect("the first mask") {
                GrammarStep::Tokens(row) => assert!(
                    ember_ref::grammar::allows(&row, 0),
                    "an object must open with `{{`: {row:?}"
                ),
                GrammarStep::Complete => panic!("a tool call cannot be empty"),
            }
        }
    }

    #[test]
    fn the_tool_preamble_states_the_call_contract_and_the_tools() {
        let multi = tool_plan(&json!({"tools": [weather("a"), weather("b")]}))
            .unwrap()
            .unwrap();
        let preamble = tool_preamble(&multi);
        assert!(
            preamble.contains("{\"name\":<function name>,\"arguments\":<JSON arguments>}"),
            "the exact call shape is stated: {preamble}"
        );
        assert!(preamble.contains("the a function"), "{preamble}");
        assert!(preamble.contains("the b function"), "{preamble}");
        assert!(
            preamble.contains("\"city\""),
            "the parameters travel: {preamble}"
        );

        // The selection narrows what the preamble asks for.
        let named = tool_plan(&json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        }))
        .unwrap()
        .unwrap();
        let preamble = tool_preamble(&named);
        assert!(preamble.contains("the b function"), "{preamble}");
        assert!(!preamble.contains("the a function"), "{preamble}");

        // `tool_choice: none` declares without constraining, and the call site
        // only materializes a preamble for a constraining plan.
        let none = tool_plan(&json!({"tools": [weather("a")], "tool_choice": "none"}))
            .unwrap()
            .unwrap();
        assert!(!none.constraining());
    }

    #[test]
    fn the_tool_preamble_joins_an_existing_system_turn_or_leads() {
        let mut messages = vec![
            ember_core::Message::user("hi"),
            ember_core::Message::assistant("hello"),
        ];
        apply_tool_preamble(&mut messages, "PREAMBLE");
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, "PREAMBLE");
        assert_eq!(messages[1].content, "hi");

        let mut messages = vec![
            ember_core::Message::system("be brief"),
            ember_core::Message::user("hi"),
        ];
        apply_tool_preamble(&mut messages, "PREAMBLE");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "be brief\n\nPREAMBLE");
        assert_eq!(messages[1].content, "hi");
    }

    #[test]
    fn tool_history_is_refused_rather_than_dropped() {
        for req in [
            json!({"messages": [{"role": "tool", "content": "42"}]}),
            json!({"messages": [{"role": "assistant", "content": null, "tool_calls": [{"id": "c"}]}]}),
            json!({"messages": [{"role": "tool", "tool_call_id": "c", "content": "42"}]}),
        ] {
            let refusal = tool_history_refusal(&req).expect("tool history is refused");
            assert_eq!(refusal.code(), "invalid_request");
            assert!(refusal.message().contains("tool history"), "{refusal}");
        }
        assert!(tool_history_refusal(&json!({
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_none());
    }

    #[test]
    fn tool_routes_must_project_calls() {
        assert!(tool_route_refusal("/v1/chat/completions?trace=1").is_none());
        assert!(tool_route_refusal("/v1/chat/completions").is_none());
        assert!(tool_route_refusal("/v1/responses?trace=1").is_none());
        for path in ["/v1/messages", "/v1/completions", "/api/chat"] {
            let refusal = tool_route_refusal(path).expect(path);
            assert_eq!(refusal.code(), "invalid_request");
            assert!(refusal.message().contains("chat completions"), "{refusal}");
        }
    }

    #[test]
    fn a_tool_call_is_one_object_of_exactly_a_declared_name_and_arguments() {
        let plan = tool_plan(&json!({"tools": [weather("weather")]}))
            .unwrap()
            .unwrap();
        let call = parse_tool_call(&plan, r#"{"name":"weather","arguments":{"city":"Paris"}}"#)
            .expect("a valid call parses");
        assert_eq!(call.name, "weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
        // Whitespace in the arguments is not preserved: the wire string is the
        // compact serialization.
        let call = parse_tool_call(
            &plan,
            " {\"arguments\": { \"city\": \"Paris\" }, \"name\": \"weather\"} ",
        )
        .expect("a non-canonical call still parses");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);

        for (answer, why) in [
            (r#"{"name":"other","arguments":{}}"#, "wrong name"),
            (
                r#"{"name":"weather","arguments":{},"extra":1}"#,
                "extra key",
            ),
            (r#"{"name":"weather"}"#, "missing arguments"),
            (
                r#"{"name":"weather","arguments":{},"arguments2":{}}"#,
                "third key",
            ),
            (r#"[{"name":"weather","arguments":{}}]"#, "non-object"),
            (r#"{"name":"weather","arguments":{}"#, "truncated JSON"),
            (r#"Sure! {"name":"weather","arguments":{}}"#, "prose"),
        ] {
            assert!(parse_tool_call(&plan, answer).is_none(), "{why}: {answer}");
        }

        // A named choice only admits its own tool.
        let only = tool_plan(&json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        }))
        .unwrap()
        .unwrap();
        assert!(parse_tool_call(&only, r#"{"name":"a","arguments":{}}"#).is_none());
        assert!(parse_tool_call(&only, r#"{"name":"b","arguments":{}}"#).is_some());

        // `arguments` must be a JSON object. An array is not a call.
        assert!(
            parse_tool_call(&plan, r#"{"name":"weather","arguments":[1, 2]}"#).is_none(),
            "a non-object arguments value is refused"
        );
    }

    #[test]
    fn a_tool_grammar_accepts_a_real_call_and_the_lane_parses_it() {
        // A compact ByteLevel vocabulary for the exact call below. Single-byte
        // pieces keep the mask row one word and make the chosen id per target
        // character unambiguous.
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
                "a": 5, "c": 6, "e": 7, "g": 8, "h": 9, "i": 10, "m": 11,
                "n": 12, "r": 13, "s": 14, "t": 15, "u": 16, "w": 17,
                "y": 18, "P": 19, "x": 20
            }},
            "added_tokens": [{"id": 21, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 21, 1)
            .expect("fixture tokenizer builds an engine");
        let plan = tool_plan(&json!({"tools": [weather("weather")]}))
            .unwrap()
            .unwrap();
        let target = r#"{"name":"weather","arguments":{"city":"Paris"}}"#;
        let id_of = |ch: char| -> u32 {
            match ch {
                '{' => 0,
                '}' => 1,
                '"' => 2,
                ':' => 3,
                ',' => 4,
                'a' => 5,
                'c' => 6,
                'e' => 7,
                'g' => 8,
                'h' => 9,
                'i' => 10,
                'm' => 11,
                'n' => 12,
                'r' => 13,
                's' => 14,
                't' => 15,
                'u' => 16,
                'w' => 17,
                'y' => 18,
                'P' => 19,
                'x' => 20,
                other => panic!("no fixture token for {other:?}"),
            }
        };

        let mut lane = GrammarLane::new(&engine, tool_grammar(&plan)).expect("tool lane");
        for ch in target.chars() {
            let token = id_of(ch);
            assert!(
                ember_ref::grammar::allows(lane.launch_mask(), token),
                "the tool grammar must admit {ch:?} ({token}) at this position"
            );
            lane.advance(&[token])
                .unwrap_or_else(|e| panic!("the tool grammar rejected {ch:?}: {e}"));
        }
        assert!(lane.complete, "the complete call ends the grammar");
        let call = parse_tool_call(&plan, target).expect("the lane's bytes are one parsed call");
        assert_eq!(call.name, "weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn an_empty_or_recursive_grammar_is_refused_at_admission() {
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1}},
            "added_tokens": [{"id": 2, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 2, 1)
            .expect("fixture tokenizer");
        // A normal object grammar still admits `{`.
        assert!(GrammarLane::new(&engine, json!({"type": "object"})).is_ok());

        for (schema, empty_grammar) in [
            (json!({"$ref": "#"}), true),
            (
                json!({"$ref": "#/$defs/x", "$defs": {"x": {"$ref": "#/$defs/x"}}}),
                true,
            ),
            (json!(false), false),
        ] {
            let error = GrammarLane::new(&engine, schema)
                .err()
                .expect("an empty grammar is refused at admission");
            assert_eq!(error.code(), "invalid_request", "{error}");
            if empty_grammar {
                assert!(
                    error.message().contains("admits no token"),
                    "the refusal names the cause: {error}"
                );
            }
        }
    }

    #[test]
    fn a_multi_tool_grammar_compiles_as_an_anyof_and_opens_with_a_brace() {
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
                "a": 5, "b": 6, "c": 7
            }},
            "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 8, 1)
            .expect("fixture tokenizer");
        let plan = tool_plan(&json!({
            "tools": [function_tool("a", json!({})), function_tool("b", json!({}))],
            "tool_choice": "required",
        }))
        .unwrap()
        .unwrap();
        let schema = tool_grammar(&plan);
        assert_eq!(schema["anyOf"].as_array().unwrap().len(), 2);
        let mut req = engine
            .request(schema)
            .expect("the anyOf tool grammar compiles");
        match req.step().expect("the first mask") {
            GrammarStep::Tokens(row) => assert!(
                ember_ref::grammar::allows(&row, 0),
                "an object must open with `{{`: {row:?}"
            ),
            GrammarStep::Complete => panic!("a tool call cannot be empty"),
        }
    }

    #[test]
    fn a_tool_call_message_carries_a_null_content_and_the_call() {
        let call = ToolCall {
            name: "weather".into(),
            arguments: r#"{"city":"Paris"}"#.into(),
        };
        let message = tool_call_message(&call, "call-1");
        assert_eq!(
            message,
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": "{\"city\":\"Paris\"}",
                    },
                }],
            })
        );
    }

    #[test]
    fn blob_scan_matches_graph_parse_across_canonical_noncanonical_and_error_blobs() {
        use ember_core::graph::EventWait;
        use ember_core::{Bind, Edge, Memset, Slot};

        fn frame_record(body: &[u8]) -> Vec<u8> {
            let mut out = Vec::with_capacity(4 + body.len());
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
            out
        }

        let mask_va = 0x8118_0000_0040u64;
        let mask_va_bytes = mask_va.to_le_bytes();
        let other_va_bytes = (mask_va + 8).to_le_bytes();
        let cats = vec![
            CatalogRow {
                module: "m".into(),
                function: "grammar_mask_kernel".into(),
                kinds: vec![8],
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "m".into(),
                function: "sample_kernel".into(),
                kinds: vec![8],
                attrs: Vec::new(),
            },
        ];
        let flags = grammar_catalog_flags(&cats);

        // 1. Mixed canonical graph (Edge + Bind + EventWait + Memset + Meta + Node with slot + matching Node).
        let mut valid_memset_body = Vec::new();
        // Memset record: field 2 = { 1: {1: "buf", 2: 0}, 3: 0, 4: 4, 5: 1, 6: 1 }
        let mut ep = Vec::new();
        ember_core::pb::put_bytes(&mut ep, 1, b"buf");
        let mut ms = Vec::new();
        ember_core::pb::put_bytes(&mut ms, 1, &ep);
        ember_core::pb::put_u64(&mut ms, 4, 4);
        ember_core::pb::put_u64(&mut ms, 5, 1);
        ember_core::pb::put_u64(&mut ms, 6, 1);
        ember_core::pb::put_bytes(&mut valid_memset_body, 2, &ms);

        let mixed_bound = Graph {
            records: vec![
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [1, 2, 3, 4, 5, 6, 7, 8],
                }),
                Record::Bind(Bind {
                    src: "a".into(),
                    src_offset: 0,
                    dst: "b".into(),
                    dst_offset: 8,
                    size: 16,
                }),
                Record::EventWait(EventWait {
                    event: "ev0".into(),
                    raw: {
                        let mut ev_inner = Vec::new();
                        ember_core::pb::put_bytes(&mut ev_inner, 1, b"ev0");
                        let mut ev_body = Vec::new();
                        ember_core::pb::put_bytes(&mut ev_body, 5, &ev_inner);
                        ev_body
                    },
                }),
                Record::Memset(Memset {
                    dst: "buf".into(),
                    dst_offset: 0,
                    pitch: 0,
                    value: 0,
                    element_size: 4,
                    width: 1,
                    height: 1,
                    raw: valid_memset_body,
                }),
                Record::Node(Node {
                    catalog: 1,
                    grid: [4, 1, 1],
                    block: [128, 1, 1],
                    shared: 0,
                    args: vec![mask_va_bytes.to_vec()],
                    slots: vec![Slot {
                        index: 0,
                        blob: vec![0xaa; 16],
                    }],
                }),
                Record::Node(Node {
                    catalog: 0,
                    grid: [1, 1, 1],
                    block: [256, 1, 1],
                    shared: 0,
                    args: vec![other_va_bytes.to_vec(), mask_va_bytes.to_vec()],
                    slots: Vec::new(),
                }),
            ],
        }
        .encode();

        let mixed_unbound = Graph {
            records: vec![
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Node(Node {
                    catalog: 0,
                    grid: [1, 1, 1],
                    block: [64, 1, 1],
                    shared: 0,
                    args: vec![other_va_bytes.to_vec()],
                    slots: Vec::new(),
                }),
                Record::Node(Node {
                    catalog: 1,
                    grid: [1, 1, 1],
                    block: [64, 1, 1],
                    shared: 0,
                    args: vec![mask_va_bytes.to_vec()],
                    slots: Vec::new(),
                }),
            ],
        }
        .encode();

        // 2. Non-canonical NodeMsg: field 5 (`args`) BEFORE field 1 (`catalog`), plus varint-encoded arg.
        let mut arg_varint = Vec::new();
        ember_core::pb::put_u64(&mut arg_varint, 1, mask_va);
        let mut node_noncanon_body = Vec::new();
        ember_core::pb::put_bytes(&mut node_noncanon_body, 5, &arg_varint);
        ember_core::pb::put_u64(&mut node_noncanon_body, 1, 0);
        let mut noncanon_rec = Vec::new();
        ember_core::pb::put_bytes(&mut noncanon_rec, 1, &node_noncanon_body);
        let noncanon_blob = frame_record(&noncanon_rec);

        // 3. NodeMsg omitting field 1 (`catalog` defaults to 0, which matches `flags[0] == true`).
        let mut arg_bytes = Vec::new();
        ember_core::pb::put_bytes(&mut arg_bytes, 1, &mask_va_bytes);
        let mut node_default_cat = Vec::new();
        ember_core::pb::put_bytes(&mut node_default_cat, 5, &arg_bytes);
        let mut default_cat_rec = Vec::new();
        ember_core::pb::put_bytes(&mut default_cat_rec, 1, &node_default_cat);
        let default_cat_blob = frame_record(&default_cat_rec);

        // 4. Duplicate field 2 (`grid`): first is Varint, second is corrupt Bytes; Graph::parse
        // takes the first field 2 (not Bytes -> empty dims -> Ok), so streaming scan must match.
        let mut dup_grid_node = Vec::new();
        ember_core::pb::put_u64(&mut dup_grid_node, 1, 0);
        ember_core::pb::put_u64(&mut dup_grid_node, 2, 7);
        ember_core::pb::put_bytes(&mut dup_grid_node, 2, &[0x80]); // truncated varint if mistakenly read
        ember_core::pb::put_bytes(&mut dup_grid_node, 5, &arg_bytes);
        let mut dup_grid_rec = Vec::new();
        ember_core::pb::put_bytes(&mut dup_grid_rec, 1, &dup_grid_node);
        let dup_grid_blob = frame_record(&dup_grid_rec);

        for (label, blob, expected) in [
            ("empty", Vec::new(), false),
            ("mixed_bound", mixed_bound.clone(), true),
            ("mixed_unbound", mixed_unbound.clone(), false),
            ("noncanon_order_and_varint_arg", noncanon_blob, true),
            ("default_catalog_zero", default_cat_blob, true),
            ("duplicate_grid_first_wins", dup_grid_blob, true),
        ] {
            let parsed = Graph::parse(&blob).expect(label);
            let ref_ans = graph_consumes_mask_indexed(&parsed, &flags, &mask_va_bytes);
            let fast_ans = blob_consumes_mask_indexed(&blob, &flags, &mask_va_bytes).expect(label);
            assert_eq!(ref_ans, expected, "reference mismatch for {label}");
            assert_eq!(fast_ans, ref_ans, "streaming scan mismatch for {label}");
        }

        // 5. Corrupt blobs must fail just like `Graph::parse`.
        let mut bad_memset_ms = Vec::new();
        ember_core::pb::put_u64(&mut bad_memset_ms, 4, 3); // invalid element_size=3
        ember_core::pb::put_u64(&mut bad_memset_ms, 5, 1);
        ember_core::pb::put_u64(&mut bad_memset_ms, 6, 1);
        let mut bad_memset_body = Vec::new();
        ember_core::pb::put_bytes(&mut bad_memset_body, 2, &bad_memset_ms);
        let bad_memset_blob = frame_record(&bad_memset_body);

        let mut trailing = mixed_bound.clone();
        trailing.push(0x42);

        let truncated_node_blob = frame_record(&[0x0a, 0x03, 0x08, 0x80, 0x80]);
        let zero_len_blob = vec![0u8, 0, 0, 0];

        for (label, blob) in [
            ("zero_len", zero_len_blob),
            ("trailing_bytes", trailing),
            ("truncated_node_varint", truncated_node_blob.clone()),
            ("invalid_memset_dims", bad_memset_blob),
        ] {
            assert!(Graph::parse(&blob).is_err(), "reference should reject {label}");
            assert!(
                blob_consumes_mask_indexed(&blob, &flags, &mask_va_bytes).is_err(),
                "streaming scan must reject {label}"
            );
        }

        // 7. Parallel batch scan preserves exact index order across mixed Ok/Err slots.
        let batch: Vec<ember_core::Result<Vec<u8>>> = vec![
            Ok(mixed_bound.clone()),
            Ok(mixed_unbound),
            Err(ember_core::Error::Graph("fetch failed".into())),
            Ok(truncated_node_blob),
            Ok(mixed_bound),
        ];
        let results = scan_blobs_consume_mask_parallel(&batch, &flags, &mask_va_bytes);
        assert_eq!(results.len(), 5);
        assert_eq!(results[0].as_ref().unwrap(), &true);
        assert_eq!(results[1].as_ref().unwrap(), &false);
        assert_eq!(results[2].as_ref().unwrap(), &false); // fetch error reported before scan
        assert!(results[3].is_err());
        assert_eq!(results[4].as_ref().unwrap(), &true);
    }
