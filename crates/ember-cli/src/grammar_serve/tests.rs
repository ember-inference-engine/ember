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
fn dual_mode_narrow_ladder_prefills_count_as_sampling_graphs() {
    let graph = |name: &str, kind| ember_core::GraphContract {
        name: name.into(),
        kind,
        state_rows_per_request: 0,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    };
    let graphs = vec![
        graph("narrow-prefill128", 4),
        graph("narrow-prefill256", 4),
        graph("narrow-terminal_prefill128", 14),
        graph("cp4_prefill4096", 4),
        graph("cp4_terminal_prefill4096-no-mtp", 14),
    ];

    let sampled: Vec<&str> = graphs
        .iter()
        .filter(|graph| is_sampling_graph(&graphs, graph, true))
        .map(|graph| graph.name.as_str())
        .collect();
    assert_eq!(
        sampled,
        [
            "narrow-prefill256",
            "narrow-terminal_prefill128",
            "cp4_terminal_prefill4096-no-mtp",
        ]
    );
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
    fn native_schema_hit_reuses_only_verified_parameters() {
        let cache = NativeSchemaCache::default();
        let req = json!({"tools": [weather("a"), function_tool("b", json!({}))]});
        cache.plan(&req).unwrap();
        let mut cold = cache.plan(&req).unwrap().unwrap();
        let schemas = cold.take_parser_schemas();

        let mut updated = req.clone();
        updated["tools"][0]["function"]["strict"] = json!(false);
        updated["tools"][0]["function"]["description"] = json!("new description");
        updated["tools"][1]["function"].as_object_mut().unwrap().shift_remove("parameters");
        updated["tool_choice"] = json!({"type":"function", "function":{"name":"b"}});
        updated["parallel_tool_calls"] = json!(false);
        let fresh = tool_plan(&updated).unwrap().unwrap();
        let mut hit = cache.plan(&updated).unwrap().unwrap();
        assert_eq!(hit.choice, fresh.choice);
        assert_eq!(hit.parallel, fresh.parallel);
        for dsml in [false, true] {
            assert_eq!(hit.declarations_json(dsml), fresh.declarations_json(dsml));
        }
        assert!(Arc::ptr_eq(&schemas, &hit.take_parser_schemas()));

        let mut renamed = req.clone();
        renamed["tools"][1]["function"]["name"] = json!("other");
        let mut reordered = req.clone();
        reordered["tools"].as_array_mut().unwrap().reverse();
        let mut nested = req.clone();
        nested["tools"][0]["function"]["parameters"] = json!({
            "properties": {"city": {"type": "string"}}, "type": "object", "required": ["city"]
        });
        for changed in [renamed, reordered, nested] {
            let original = cache.plan(&req).unwrap().unwrap().take_parser_schemas();
            let changed = cache.plan(&changed).unwrap().unwrap().take_parser_schemas();
            assert!(!Arc::ptr_eq(&original, &changed));
        }
        let original = cache.plan(&req).unwrap().unwrap().take_parser_schemas();
        for (pointer, invalid) in [
            ("/tools/1/function/name", json!("a")),
            ("/tools/0/function/parameters", json!({"type":"object", "unknown":true})),
            ("/tools/0/function/description", json!(false)),
            ("/tools/0/type", json!("not-function")),
        ] {
            let mut bad = req.clone();
            *bad.pointer_mut(pointer).unwrap() = invalid;
            assert_eq!(cache.plan(&bad).unwrap_err(), tool_plan(&bad).unwrap_err());
        }
        let again = cache.plan(&req).unwrap().unwrap().take_parser_schemas();
        assert!(Arc::ptr_eq(&original, &again));
    }

    #[test]
    fn native_schema_cache_bounds_retention_and_distinguishes_float_zero() {
        let cache = NativeSchemaCache::default();
        let menu = |value| json!({"tools":[function_tool("a", json!({
            "type":"object", "default":value
        }))]});
        let negative = menu(json!(-0.0));
        cache.plan(&negative).unwrap();
        let same = cache.plan(&negative).unwrap().unwrap().take_parser_schemas();
        let positive = cache.plan(&menu(json!(0.0))).unwrap().unwrap().take_parser_schemas();
        assert!(!Arc::ptr_eq(&same, &positive));
        let positive = cache.plan(&menu(json!(0.0))).unwrap().unwrap().take_parser_schemas();
        let large = menu(json!(vec![Value::Null; 20_000]));
        let big = cache.plan(&large).unwrap().unwrap().take_parser_schemas();
        let again = cache.plan(&large).unwrap().unwrap().take_parser_schemas();
        assert!(!Arc::ptr_eq(&big, &again));
        let retained = cache.plan(&menu(json!(0.0))).unwrap().unwrap().take_parser_schemas();
        assert!(Arc::ptr_eq(&positive, &retained));
    }

    #[test]
    fn tool_plan_ignores_thinking_on_a_tool_turn() {
        // The pre-registered MT1 body carries `thinking: true` and a tool
        // declaration. A tool-call turn is served without reasoning; it is not
        // a request error.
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
    fn borrowed_declarations_preserve_the_ordered_normalization() {
        let canonical = json!({"type":"function","function":{
            "name":"f","description":"description","parameters":{
                "type":"object","properties":{"z":{"type":"number"},"a":{"type":"string"}}
            },"strict":false
        }});
        let reordered = json!({"function":{
            "parameters":{"type":"object"},"name":"g"
        },"type":"function"});
        let missing = json!({"type":"function","function":{"name":"f"}});
        let empty = json!({"type":"function","function":{"name":"f","parameters":{}}});
        let named = json!({"type":"function","function":{"name":"f"}});
        for (req, dsml, borrowed) in [
            (json!({"tools":[canonical]}), true, true),
            (json!({"tools":[canonical]}), false, true),
            (json!({"tools":[reordered]}), true, false),
            (json!({"tools":[missing]}), true, true),
            (json!({"tools":[missing]}), false, false),
            (json!({"tools":[empty]}), true, false),
            (json!({"tools":[reordered,canonical],"tool_choice":named}), true, true),
            (json!({"tools":[reordered,canonical],"tool_choice":named}), false, false),
        ] {
            let plan = tool_plan(&req).unwrap().unwrap();
            let actual = plan.render_declarations(&req, dsml);
            assert_eq!(matches!(actual, std::borrow::Cow::Borrowed(_)), borrowed);
            // Value equality would ignore object member order.
            assert_eq!(
                serde_json::to_vec(actual.as_ref()).unwrap(),
                serde_json::to_vec(&plan.declarations_json(dsml)).unwrap()
            );
        }
        let extra = json!({"tools":[{"type":"function","function":{"name":"f","bogus":true}}]});
        assert!(tool_plan(&extra)
            .unwrap_err()
            .message()
            .contains("unknown key"));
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

        // 6. Real decode1 graph fixture parity (both matching last node and non-matching VA).
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let decode1 = std::fs::read(format!("{base}/graph-28-decode1.bin")).unwrap();
        let parsed_decode1 = Graph::parse(&decode1).unwrap();
        let last = parsed_decode1.nodes().last().unwrap();
        let mut d1_flags = vec![false; (last.catalog as usize) + 1];
        d1_flags[last.catalog as usize] = true;
        let last_arg: [u8; 8] = last
            .args
            .iter()
            .find(|a| a.len() == 8)
            .unwrap()
            .as_slice()
            .try_into()
            .unwrap();
        assert_eq!(
            blob_consumes_mask_indexed(&decode1, &d1_flags, &last_arg).unwrap(),
            graph_consumes_mask_indexed(&parsed_decode1, &d1_flags, &last_arg)
        );
        let miss_arg = [0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe];
        assert_eq!(
            blob_consumes_mask_indexed(&decode1, &d1_flags, &miss_arg).unwrap(),
            graph_consumes_mask_indexed(&parsed_decode1, &d1_flags, &miss_arg)
        );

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

    #[test]
    fn native_schema_cache_retains_multiple_rotating_menus_and_guards_eviction() {
        let cache = NativeSchemaCache::default();
        let make_menu = |tag: usize, extra_prop: &str| {
            json!({
                "tools": [
                    function_tool(
                        &format!("tool_{tag}_a"),
                        json!({
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                extra_prop: {"type": "integer"}
                            },
                            "required": ["path"]
                        }),
                    ),
                    function_tool(
                        &format!("tool_{tag}_b"),
                        json!({
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"]
                        }),
                    ),
                ]
            })
        };

        // 1. Populate 16 distinct fleet menus (full LRU capacity) and verify
        //    every rotating menu hits without thrashing.
        let menus: Vec<Value> = (0..16).map(|i| make_menu(i, "line")).collect();
        let first_arcs: Vec<_> = menus
            .iter()
            .map(|req| cache.plan(req).unwrap().unwrap().take_parser_schemas())
            .collect();
        for (req, expected_arc) in menus.iter().zip(&first_arcs) {
            let fresh = tool_plan(req).unwrap().unwrap();
            let mut hit = cache.plan(req).unwrap().unwrap();
            assert_eq!(hit.choice, fresh.choice);
            assert_eq!(hit.parallel, fresh.parallel);
            assert_eq!(hit.required, fresh.required);
            assert_eq!(hit.declarations_json(false), fresh.declarations_json(false));
            assert_eq!(hit.declarations_json(true), fresh.declarations_json(true));
            assert!(
                Arc::ptr_eq(expected_arc, &hit.take_parser_schemas()),
                "all 16 fleet menus must stay resident across rotations"
            );
        }

        // 2. A burst of one-off menus must not evict any of the 16 hot menus
        //    (ghost-ring eviction guard).
        for one_off in 100..120 {
            let req = make_menu(one_off, "once");
            let mut plan = cache.plan(&req).unwrap().unwrap();
            let fresh = tool_plan(&req).unwrap().unwrap();
            assert_eq!(plan.declarations_json(true), fresh.declarations_json(true));
            let _ = plan.take_parser_schemas();
        }
        for (req, expected_arc) in menus.iter().zip(&first_arcs) {
            let hit = cache.plan(req).unwrap().unwrap().take_parser_schemas();
            assert!(
                Arc::ptr_eq(expected_arc, &hit),
                "one-off menus must not evict resident fleet menus"
            );
        }

        // 3. A persistent 17th menu seen twice is admitted on the second miss
        //    and hits on the third request.
        let persistent = make_menu(999, "persistent");
        let _ = cache.plan(&persistent).unwrap().unwrap();
        let admitted = cache
            .plan(&persistent)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        let hit = cache
            .plan(&persistent)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        assert!(Arc::ptr_eq(&admitted, &hit));

        // 4. Two menus with identical tool names (identical names_hash) but
        //    different parameter schemas never alias each other.
        let same_names_cache = NativeSchemaCache::default();
        let v1 = make_menu(0, "col_a");
        let v2 = make_menu(0, "col_b");
        let arc1 = same_names_cache
            .plan(&v1)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        let arc2 = same_names_cache
            .plan(&v2)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        assert!(!Arc::ptr_eq(&arc1, &arc2));
        assert!(Arc::ptr_eq(
            &arc1,
            &same_names_cache
                .plan(&v1)
                .unwrap()
                .unwrap()
                .take_parser_schemas()
        ));
        assert!(Arc::ptr_eq(
            &arc2,
            &same_names_cache
                .plan(&v2)
                .unwrap()
                .unwrap()
                .take_parser_schemas()
        ));

        // 5. Exact error-precedence parity between cache.plan and tool_plan
        //    even when schemas match a cached entry.
        let mut bad_cases: Vec<Value> = Vec::new();
        let mut bad_parallel = v1.clone();
        bad_parallel["parallel_tool_calls"] = json!("yes");
        bad_parallel["tools"][0]["extra"] = json!(1);
        bad_cases.push(bad_parallel);

        let mut bad_env_key = v1.clone();
        bad_env_key["tools"][0]["type"] = json!("bad");
        bad_env_key["tools"][0]["extra"] = json!(true);
        bad_cases.push(bad_env_key);

        let mut bad_fn_key = v1.clone();
        bad_fn_key["tools"][0]["function"]["description"] = json!(123);
        bad_fn_key["tools"][0]["function"]["bogus"] = json!(true);
        bad_cases.push(bad_fn_key);

        let mut bad_desc = v1.clone();
        bad_desc["tools"][0]["function"]["description"] = json!(42);
        bad_cases.push(bad_desc);

        let mut bad_strict = v1.clone();
        bad_strict["tools"][0]["function"]["strict"] = json!("true");
        bad_cases.push(bad_strict);

        let mut bad_choice = v1.clone();
        bad_choice["tool_choice"] = json!({"type": "function", "function": {"name": "missing"}});
        bad_cases.push(bad_choice);

        let mut bad_rf = v1.clone();
        bad_rf["response_format"] = json!({"type": "json_object"});
        bad_cases.push(bad_rf);

        let mut bad_lp = v1.clone();
        bad_lp["top_logprobs"] = json!(5);
        bad_cases.push(bad_lp);

        for bad in &bad_cases {
            assert_eq!(
                same_names_cache.plan(bad).unwrap_err(),
                tool_plan(bad).unwrap_err()
            );
        }
    }

    #[test]
    fn validate_tool_history_handles_parallel_out_of_order_and_earlier_turn_ids() {
        let valid = json!({"messages": [
            {"content": "start", "role": "user"},
            {
                "tool_calls": [
                    {"function": {"name": "f", "arguments": "{}"}, "type": "function", "id": "c1"},
                    {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "c3", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "c4", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "c5", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "c6", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ],
                "content": null,
                "role": "assistant"
            },
            {"content": "r6", "tool_call_id": "c6", "role": "tool"},
            {"content": "r1", "tool_call_id": "c1", "role": "tool"},
            {"content": "r5", "tool_call_id": "c5", "role": "tool"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c7", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c7", "content": "r7"},
            {"role": "tool", "tool_call_id": "c2", "content": "late match from earlier turn"}
        ]});
        assert!(validate_tool_history(&valid).is_ok());

        let dup_across_turns = json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]}
        ]});
        let err = validate_tool_history(&dup_across_turns).unwrap_err();
        assert!(err.message().contains("duplicates"));

        let empty_id = json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]}
        ]});
        let err = validate_tool_history(&empty_id).unwrap_err();
        assert!(err.message().contains("must be nonempty"));

        let non_object_call = json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": [42]}
        ]});
        let err = validate_tool_history(&non_object_call).unwrap_err();
        assert!(err.message().contains("must be a string"));
    }

    /// Verbatim pre-optimization `Vec` + linear-ghost-ring LRU for differential
    /// parity verification against the `O(1)` slot-arena `NativeSchemaLru`.
    struct LegacyNativeSchemaLru {
        entries: Vec<Arc<CachedNativeMenu>>,
        total_bytes: usize,
        cap: usize,
        max_total_bytes: usize,
        ghosts: Vec<u64>,
        ghost_cap: usize,
        ghost_cursor: usize,
        ghost_len: usize,
    }

    impl LegacyNativeSchemaLru {
        fn with_limits(cap: usize, max_total_bytes: usize, ghost_cap: usize) -> Self {
            Self {
                entries: Vec::new(),
                total_bytes: 0,
                cap,
                max_total_bytes,
                ghosts: vec![0; ghost_cap],
                ghost_cap,
                ghost_cursor: 0,
                ghost_len: 0,
            }
        }

        fn saw_ghost(&self, tag: u64) -> bool {
            self.ghosts[..self.ghost_len].contains(&tag)
        }

        fn record_ghost(&mut self, tag: u64) {
            self.ghosts[self.ghost_cursor] = tag;
            self.ghost_cursor = (self.ghost_cursor + 1) % self.ghost_cap;
            if self.ghost_len < self.ghost_cap {
                self.ghost_len += 1;
            }
        }

        fn lookup_and_promote(
            &mut self,
            names_hash: u64,
            schemas: &serde_json::Map<String, Value>,
        ) -> Option<Arc<CachedNativeMenu>> {
            let pos = self.entries.iter().position(|e| {
                e.names_hash == names_hash && same_schema_map(&e.schemas, schemas)
            })?;
            let item = Arc::clone(&self.entries[pos]);
            if pos > 0 {
                let moved = self.entries.remove(pos);
                self.entries.insert(0, moved);
            }
            Some(item)
        }

        fn remember(
            &mut self,
            names_hash: u64,
            schemas: &Arc<serde_json::Map<String, Value>>,
            descriptions: Box<[Option<Arc<str>>]>,
            charge: usize,
        ) {
            if let Some(pos) = self.entries.iter().position(|existing| {
                existing.names_hash == names_hash && same_schema_map(&existing.schemas, schemas)
            }) {
                if pos > 0 {
                    let item = self.entries.remove(pos);
                    self.entries.insert(0, item);
                }
                return;
            }
            let needs_eviction = self.entries.len() >= self.cap
                || self.total_bytes.saturating_add(charge) > self.max_total_bytes;
            if needs_eviction {
                let ghost_tag = names_hash ^ (charge as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                if !self.saw_ghost(ghost_tag) {
                    self.record_ghost(ghost_tag);
                    return;
                }
                while !self.entries.is_empty()
                    && (self.entries.len() >= self.cap
                        || self.total_bytes.saturating_add(charge) > self.max_total_bytes)
                {
                    if let Some(evicted) = self.entries.pop() {
                        self.total_bytes = self.total_bytes.saturating_sub(evicted.charge);
                    }
                }
            }
            if self.entries.len() < self.cap
                && self.total_bytes.saturating_add(charge) <= self.max_total_bytes
            {
                self.total_bytes += charge;
                self.entries.insert(
                    0,
                    Arc::new(CachedNativeMenu {
                        names_hash,
                        schemas: Arc::clone(schemas),
                        descriptions,
                        charge,
                    }),
                );
            }
        }
    }

    fn collect_lru_forward(lru: &NativeSchemaLru) -> Vec<Arc<CachedNativeMenu>> {
        let mut out = Vec::with_capacity(lru.len);
        let mut cur = lru.head;
        let mut prev = LRU_NONE;
        while cur != LRU_NONE {
            let slot = &lru.slots[cur as usize];
            assert_eq!(slot.lru_prev, prev, "broken lru_prev pointer");
            out.push(Arc::clone(
                slot.menu.as_ref().expect("live LRU node must hold menu"),
            ));
            prev = cur;
            cur = slot.lru_next;
        }
        assert_eq!(prev, lru.tail, "tail mismatch");
        assert_eq!(out.len(), lru.len, "len mismatch");
        out
    }

    #[test]
    fn native_schema_lru_matches_verbatim_legacy_oracle_across_2000_ops() {
        // Explicit GhostRing edge cases including tag=0, tag=u64::MAX, and heavy wraparound.
        let mut ghost = GhostRing::with_cap(8, 0xdead_beef_cafe_babe);
        let mut legacy_ring = [0u64; 8];
        let mut legacy_cur = 0usize;
        let mut legacy_len = 0usize;
        let special_tags = [
            0u64,
            1,
            u64::MAX,
            u64::MAX - 1,
            0x8000_0000_0000_0000,
            42,
            99,
            100,
            101,
            0,
            u64::MAX,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            0,
            1,
        ];
        for &tag in &special_tags {
            let l_saw = legacy_ring[..legacy_len].contains(&tag);
            assert_eq!(ghost.saw(tag), l_saw, "ghost saw mismatch for tag={tag}");
            if !l_saw {
                legacy_ring[legacy_cur] = tag;
                legacy_cur = (legacy_cur + 1) % 8;
                if legacy_len < 8 {
                    legacy_len += 1;
                }
                ghost.record(tag);
            }
            for &probe in &special_tags {
                assert_eq!(
                    ghost.saw(probe),
                    legacy_ring[..legacy_len].contains(&probe),
                    "post-record ghost saw mismatch probe={probe}"
                );
            }
        }

        // Pre-build 40 distinct menus with controlled charges and intentional hash collisions
        // (pairs sharing `names_hash` with different parameter schemas).
        let mut universe: Vec<(u64, Arc<serde_json::Map<String, Value>>, Box<[Option<Arc<str>>]>, usize)> =
            Vec::new();
        for i in 0..40usize {
            let mut map = serde_json::Map::new();
            map.insert(
                format!("fn_{}", i / 2),
                json!({"type": "object", "properties": { format!("p_{i}"): {"type": "integer"} }}),
            );
            // Pair adjacent indices on the same `names_hash` to stress bucket chaining.
            let names_hash = if i < 2 {
                0u64
            } else if i < 4 {
                u64::MAX
            } else {
                ((i / 2) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            };
            let charge = 512 + (i % 7) * 768;
            let descs: Box<[Option<Arc<str>>]> = vec![Some(Arc::from(format!("desc_{i}")))].into();
            universe.push((names_hash, Arc::new(map), descs, charge));
        }

        for &(cap, max_bytes, ghost_cap) in &[
            (4usize, 6_000usize, 8usize),
            (16, 1024 * 1024, 64),
            (12, 10_000, 16),
        ] {
            let mut fast = NativeSchemaLru::with_limits(cap, max_bytes, ghost_cap);
            let mut legacy = LegacyNativeSchemaLru::with_limits(cap, max_bytes, ghost_cap);
            let mut rng = 0x1234_5678_9abc_def0u64 ^ (cap as u64);
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            for step in 0..700usize {
                let r = next_u64();
                // Skewed hot/cold mix so hits, ghost misses, evictions, and collisions all fire.
                let idx = if r % 10 < 6 {
                    (r as usize) % (cap + 2).min(universe.len())
                } else {
                    (r as usize) % universe.len()
                };
                let (h, ref schemas, ref descs, charge) = universe[idx];
                if r % 3 == 0 {
                    let f_hit = fast.find_slot_matching(h, schemas).map(|slot_idx| {
                        let slot_gen = fast.slots[slot_idx as usize].generation;
                        let menu = Arc::clone(fast.slots[slot_idx as usize].menu.as_ref().unwrap());
                        fast.promote_if_live(slot_idx, slot_gen);
                        menu
                    });
                    let l_hit = legacy.lookup_and_promote(h, schemas);
                    assert_eq!(f_hit.is_some(), l_hit.is_some(), "step={step} cap={cap}");
                    if let (Some(fm), Some(lm)) = (f_hit, l_hit) {
                        assert!(same_schema_map(&fm.schemas, &lm.schemas));
                    }
                    // Stale generation promote must be a no-op.
                    fast.promote_if_live(0, u64::MAX);
                } else {
                    fast.remember_locked(h, schemas, descs.clone(), charge);
                    legacy.remember(h, schemas, descs.clone(), charge);
                }

                assert_eq!(fast.len, legacy.entries.len(), "len step={step}");
                assert_eq!(fast.total_bytes, legacy.total_bytes, "bytes step={step}");
                let f_order = collect_lru_forward(&fast);
                for (pos, (fm, lm)) in f_order.iter().zip(&legacy.entries).enumerate() {
                    assert_eq!(fm.names_hash, lm.names_hash, "hash step={step} pos={pos}");
                    assert_eq!(fm.charge, lm.charge, "charge step={step} pos={pos}");
                    assert!(
                        same_schema_map(&fm.schemas, &lm.schemas),
                        "schema order mismatch step={step} pos={pos}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_schema_cache_c256_scaling_collisions_and_suffix_inline_overflow() {
        let make_menu = |tag: usize, extra_prop: &str| {
            json!({
                "tools": [
                    function_tool(
                        &format!("tool_{tag}_a"),
                        json!({
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                extra_prop: {"type": "integer"}
                            },
                            "required": ["path"]
                        }),
                    ),
                    function_tool(
                        &format!("tool_{tag}_b"),
                        json!({
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"]
                        }),
                    ),
                ]
            })
        };

        // 1. All 256 distinct fleet menus remain resident without thrashing.
        let cache = NativeSchemaCache::default();
        let menus: Vec<Value> = (0..NATIVE_SCHEMA_CACHE_CAP)
            .map(|i| make_menu(i, "line"))
            .collect();
        let first_arcs: Vec<_> = menus
            .iter()
            .map(|req| cache.plan(req).unwrap().unwrap().take_parser_schemas())
            .collect();
        for (i, (req, expected_arc)) in menus.iter().zip(&first_arcs).enumerate() {
            let hit = cache.plan(req).unwrap().unwrap().take_parser_schemas();
            assert!(
                Arc::ptr_eq(expected_arc, &hit),
                "menu {i} must stay resident in C256 NativeSchemaCache"
            );
        }

        // 2. One-off burst does not evict any of the 256 resident menus.
        for one_off in 1_000..1_300 {
            let req = make_menu(one_off, "once");
            let _ = cache.plan(&req).unwrap().unwrap();
        }
        for (i, (req, expected_arc)) in menus.iter().zip(&first_arcs).enumerate() {
            let hit = cache.plan(req).unwrap().unwrap().take_parser_schemas();
            assert!(
                Arc::ptr_eq(expected_arc, &hit),
                "one-off burst must not evict resident menu {i}"
            );
        }

        // 3. A 257th persistent menu is admitted on its 2nd miss and hits on its 3rd call.
        let persistent = make_menu(9_999, "persistent");
        let miss1 = cache
            .plan(&persistent)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        let admitted = cache
            .plan(&persistent)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        let hit = cache
            .plan(&persistent)
            .unwrap()
            .unwrap()
            .take_parser_schemas();
        assert!(!Arc::ptr_eq(&miss1, &admitted));
        assert!(Arc::ptr_eq(&admitted, &hit));

        // 4. 12 menus sharing identical tool names (> INLINE_CANDIDATE_CAP=8) exercise the
        //    overflow candidate path without aliasing.
        let collision_cache = NativeSchemaCache::default();
        let colliding: Vec<Value> = (0..12)
            .map(|v| make_menu(0, &format!("variant_{v}")))
            .collect();
        let coll_arcs: Vec<_> = colliding
            .iter()
            .map(|req| {
                collision_cache
                    .plan(req)
                    .unwrap()
                    .unwrap()
                    .take_parser_schemas()
            })
            .collect();
        for i in 0..coll_arcs.len() {
            for j in (i + 1)..coll_arcs.len() {
                assert!(!Arc::ptr_eq(&coll_arcs[i], &coll_arcs[j]));
            }
            let hit = collision_cache
                .plan(&colliding[i])
                .unwrap()
                .unwrap()
                .take_parser_schemas();
            assert!(Arc::ptr_eq(&coll_arcs[i], &hit));
        }

        // 5. Duplicate tool name rejection across inline (<=16) and overflow (>16) tool counts.
        let mut wide_tools: Vec<Value> = (0..20)
            .map(|i| function_tool(&format!("fn_{i}"), json!({"type": "object"})))
            .collect();
        assert!(tool_plan(&json!({"tools": wide_tools})).unwrap().is_some());
        wide_tools.push(function_tool("fn_3", json!({"type": "object"})));
        assert!(
            tool_plan(&json!({"tools": wide_tools}))
                .unwrap_err()
                .message()
                .contains("duplicates")
        );

        // 6. validate_tool_history_suffix inline (<=8) and overflow (>8) parity.
        let prefix_seen: HashSet<Box<str>> = ["p0".into(), "p1".into()].into_iter().collect();
        for n_calls in [0usize, 1, 8, 9, 14] {
            let calls: Vec<Value> = (0..n_calls)
                .map(|i| json!({"id": format!("s{i}"), "type": "function", "function": {"name": "f", "arguments": "{}"}}))
                .collect();
            let mut suffix = vec![json!({"role": "assistant", "content": null, "tool_calls": calls})];
            for i in 0..n_calls {
                suffix.push(json!({"role": "tool", "tool_call_id": format!("s{i}"), "content": "ok"}));
            }
            suffix.push(json!({"role": "tool", "tool_call_id": "p1", "content": "ok"}));
            let new_ids = validate_tool_history_suffix(&prefix_seen, 4, &suffix).unwrap();
            assert_eq!(new_ids.len(), n_calls);
        }
        // Duplicate in overflow suffix (>8 calls) is rejected.
        let mut dup_calls: Vec<Value> = (0..10)
            .map(|i| json!({"id": format!("s{i}"), "type": "function", "function": {"name": "f", "arguments": "{}"}}))
            .collect();
        dup_calls.push(json!({"id": "s2", "type": "function", "function": {"name": "f", "arguments": "{}"}}));
        let dup_suffix = vec![json!({"role": "assistant", "content": null, "tool_calls": dup_calls})];
        assert!(
            validate_tool_history_suffix(&prefix_seen, 4, &dup_suffix)
                .unwrap_err()
                .message()
                .contains("duplicates")
        );
        // Unmatched tool response in inline suffix is rejected.
        let bad_tool_suffix = vec![json!({"role": "tool", "tool_call_id": "missing", "content": "x"})];
        assert!(
            validate_tool_history_suffix(&prefix_seen, 4, &bad_tool_suffix)
                .unwrap_err()
                .message()
                .contains("does not match")
        );
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_native_schema_cache_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let make_8tool_menu = |tenant: usize| {
            let tools: Vec<Value> = (0..8)
                .map(|t| {
                    function_tool(
                        &format!("tenant_{tenant}_tool_{t}"),
                        json!({
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "offset": {"type": "integer"},
                                "limit": {"type": "integer"},
                                "recursive": {"type": "boolean"}
                            },
                            "required": ["path"]
                        }),
                    )
                })
                .collect();
            json!({"tools": tools})
        };

        let mut checksum = 0usize;
        for &(label, n_menus, rounds) in &[
            ("menu16", 16usize, 800usize),
            ("menu64", 64usize, 200usize),
            ("menu256", 256usize, 50usize),
        ] {
            let cache = NativeSchemaCache::default();
            let menus: Vec<Value> = (0..n_menus).map(make_8tool_menu).collect();
            // Warm pass.
            for m in &menus {
                let p = cache.plan(m).unwrap().unwrap();
                checksum = checksum.wrapping_add(p.tools.len());
            }
            let total_reqs = n_menus * rounds;
            let t0 = Instant::now();
            for _ in 0..rounds {
                for m in &menus {
                    let p = cache.plan(black_box(m)).unwrap().unwrap();
                    checksum = checksum.wrapping_add(p.tools.len());
                }
            }
            let us_per_req = t0.elapsed().as_secs_f64() * 1e6 / total_reqs as f64;
            print!("{label}={us_per_req:.3}us ");
        }

        // Single-turn continuation suffix validation (2 tool calls).
        let prefix_seen: HashSet<Box<str>> = (0..32).map(|i| format!("call_{i}").into()).collect();
        let suffix = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_new_0", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "call_new_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "call_new_0", "content": "ok"}),
            json!({"role": "tool", "tool_call_id": "call_new_1", "content": "ok"}),
        ];
        let t1 = Instant::now();
        for _ in 0..50_000 {
            let ids = validate_tool_history_suffix(black_box(&prefix_seen), 64, black_box(&suffix))
                .unwrap();
            checksum = checksum.wrapping_add(ids.len());
        }
        let suffix_us = t1.elapsed().as_secs_f64() * 1e6 / 50_000.0;
        println!("suffix2={suffix_us:.3}us chk={checksum}");
    }

    #[test]
    fn allowed_tools_preserves_full_dsml_prompt_declarations_while_narrowing_callable_and_grammar()
    {
        let tools = json!([
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Edit a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"]
                    }
                }
            }
        ]);

        let req_auto = json!({
            "tools": tools,
            "tool_choice": "auto"
        });
        // OpenAI Chat Completions nested form.
        let req_allowed_nested = json!({
            "tools": tools,
            "tool_choice": {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [
                        {"type": "function", "function": {"name": "bash"}},
                        {"type": "function", "function": {"name": "read_file"}},
                        {"type": "function", "function": {"name": "read_file"}}
                    ]
                }
            }
        });
        // Responses-compatible flat form with mode=required.
        let req_allowed_flat_req = json!({
            "tools": tools,
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "read_file"}
                ]
            }
        });

        let plan_auto = tool_plan(&req_auto).unwrap().unwrap();
        let plan_nested = tool_plan(&req_allowed_nested).unwrap().unwrap();
        let plan_flat = tool_plan(&req_allowed_flat_req).unwrap().unwrap();

        // Full declared tool menu is preserved BYTE-IDENTICALLY in DSML and Jinja
        // renderings (so KV prefix cache hits 100% across mode switches!).
        for dsml in [false, true] {
            assert_eq!(
                plan_nested.declarations_json(dsml),
                plan_auto.declarations_json(dsml),
                "allowed_tools must not rewrite prompt tool declarations (dsml={dsml})"
            );
            assert_eq!(
                plan_flat.declarations_json(dsml),
                plan_auto.declarations_json(dsml),
                "required allowed_tools must not rewrite prompt tool declarations (dsml={dsml})"
            );
            assert_eq!(
                plan_nested.render_declarations(&req_allowed_nested, dsml).as_ref(),
                plan_auto.render_declarations(&req_auto, dsml).as_ref(),
            );
        }
        assert_eq!(plan_nested.selected_name(), None);
        assert!(plan_nested.enforces_allowed_subset());
        assert!(!plan_nested.required);
        assert_eq!(plan_nested.choice, Some(ToolChoicePlan::Allowed(vec![0, 2])));
        assert_eq!(
            plan_nested.callable().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            vec!["read_file", "bash"]
        );

        assert_eq!(plan_flat.selected_name(), None);
        assert!(plan_flat.enforces_allowed_subset());
        assert!(plan_flat.required);
        assert_eq!(plan_flat.choice, Some(ToolChoicePlan::Allowed(vec![0])));
        assert_eq!(
            plan_flat.callable().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            vec!["read_file"]
        );

        // Legacy JSON grammar schema and parser only allow the allowed subset.
        let schema_flat = tool_grammar(&plan_flat);
        assert_eq!(schema_flat["properties"]["name"]["const"], "read_file");
        assert!(
            parse_tool_call(&plan_flat, r#"{"name":"read_file","arguments":{"path":"a.rs"}}"#)
                .is_some()
        );
        assert!(
            parse_tool_call(&plan_flat, r#"{"name":"edit_file","arguments":{"path":"a.rs"}}"#)
                .is_none(),
            "disallowed tool must be rejected even though it was declared in prompt"
        );

        // NativeSchemaCache & CachedToolsSpec keep sharing the exact same DSML Arc.
        let mut plan_for_spec = plan_auto.clone();
        let schemas = plan_for_spec.take_parser_schemas();
        let spec = CachedToolsDraft::from_native_plan(&plan_auto, schemas)
            .into_spec(serde_json::to_vec(&tools).unwrap().into());
        let cached_auto = spec.plan_from_controls(&req_auto).unwrap().unwrap();
        let cached_allowed = spec.plan_from_controls(&req_allowed_nested).unwrap().unwrap();
        let dsml_auto = spec.dsml_declarations(&cached_auto).expect("full menu");
        let dsml_allowed = spec
            .dsml_declarations(&cached_allowed)
            .expect("allowed_tools shares full DSML declarations Arc");
        assert!(Arc::ptr_eq(dsml_auto, dsml_allowed));

        // Refusals: unknown tool, empty list, invalid mode, mixed forms.
        for bad in [
            json!({
                "tools": tools,
                "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": []}
            }),
            json!({
                "tools": tools,
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "function", "name": "nonexistent"}]
                }
            }),
            json!({
                "tools": tools,
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "none",
                    "tools": [{"type": "function", "name": "read_file"}]
                }
            }),
            json!({
                "tools": tools,
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "auto",
                    "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "name": "read_file"}]}
                }
            }),
            json!({
                "tools": [],
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "function", "name": "read_file"}]
                }
            }),
        ] {
            assert!(tool_plan(&bad).is_err(), "must reject {bad}");
        }
    }
