//! `/v1/responses` tests.
use super::*;

    #[test]
    fn responses_accepts_documented_input_items() {
        let request = parse_responses(&json!({
            "instructions": "be brief",
            "input": [
                {"role": "user", "content": "hello"},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "hi"}
                ]},
                {"type": "function_call", "call_id": "c1", "name": "lookup",
                 "arguments": "{\"q\":\"x\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "found"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "why"}]}
            ],
            "max_output_tokens": 32,
            "metadata": {"trace": "t1"},
            "parallel_tool_calls": false,
            "tool_choice": {"type": "function", "name": "lookup"},
            "include": ["message.output_text.logprobs"],
            "top_logprobs": 3,
            "reasoning": {"effort": "high"},
            "tools": [{"type": "function", "name": "lookup"}],
            "text": {"format": {"type": "json_object"}},
        }))
        .unwrap();
        assert_eq!(request.instructions.as_deref(), Some("be brief"));
        assert_eq!(request.input.len(), 5);
        assert_eq!(
            request.input[0],
            ResponsesInputItem::Message {
                role: "user".into(),
                content: vec![ResponsesContent::Text("hello".into())],
            }
        );
        assert!(matches!(
            request.input[1],
            ResponsesInputItem::Message { ref role, .. } if role == "assistant"
        ));
        assert!(matches!(
            request.input[2],
            ResponsesInputItem::FunctionCall { ref arguments, .. }
                if arguments == &json!({"q": "x"})
        ));
        assert!(matches!(
            request.input[3],
            ResponsesInputItem::ToolOutput { .. }
        ));
        assert_eq!(
            request.input[4],
            ResponsesInputItem::Reasoning {
                text: vec!["why".into()]
            }
        );
        assert_eq!(request.max_output_tokens, Some(32));
        assert_eq!(
            request.tool_choice,
            ResponsesToolChoice::Function("lookup".into())
        );
        assert_eq!(request.top_logprobs, Some(3));
        assert_eq!(request.effort.as_deref(), Some("high"));
        assert_eq!(request.metadata, json!({"trace": "t1"}));
        assert!(!request.parallel_tool_calls);
        assert_eq!(request.tools.len(), 1);
        assert_eq!(request.text_format, Some(json!({"type": "json_object"})));
    }

    #[test]
    fn responses_input_image_uses_the_pinned_string_form() {
        let request = parse_responses(&json!({
            "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": "https://example.test/a.png"}
            ]}]
        }))
        .unwrap();
        assert_eq!(
            request.input[0],
            ResponsesInputItem::Message {
                role: "user".into(),
                content: vec![ResponsesContent::ImageUrl(
                    "https://example.test/a.png".into()
                )],
            }
        );

        // The pin reads part.image_url as a string for input_image
        // (decode.rs:90); object forms are refused with the same message.
        for content in [
            json!({"type": "input_image",
                   "image_url": {"url": "https://example.test/a.png"}}),
            json!({"type": "input_image",
                   "image_url": {"image_url": "https://example.test/a.png"}}),
            json!({"type": "input_image"}),
        ] {
            assert_eq!(
                parse_responses(&json!({"input": [{"role": "user", "content": [content]}]}))
                    .unwrap_err()
                    .message,
                "image_url must be a string"
            );
        }

        // The sibling image_url part keeps its object form (decode.rs:89).
        let request = parse_responses(&json!({
            "input": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/b.png"}}
            ]}]
        }))
        .unwrap();
        assert_eq!(
            request.input[0],
            ResponsesInputItem::Message {
                role: "user".into(),
                content: vec![ResponsesContent::ImageUrl(
                    "https://example.test/b.png".into()
                )],
            }
        );
    }

    #[test]
    fn responses_rejects_state_and_unsupported_controls() {
        for (field, message) in [
            (json!({"store": true}), "store is not supported"),
            (
                json!({"previous_response_id": "r1"}),
                "previous_response_id is not supported",
            ),
            (
                json!({"conversation": "c1"}),
                "conversation is not supported",
            ),
            (json!({"background": true}), "background is not supported"),
            (
                json!({"truncation": "auto"}),
                "automatic truncation is not supported",
            ),
            (
                json!({"service_tier": "flex"}),
                "service tiers are not supported",
            ),
            (
                json!({"top_logprobs": 2}),
                "top_logprobs requires include: [\"message.output_text.logprobs\"]",
            ),
            (
                json!({"reasoning": {"effort": "extreme"}}),
                "unsupported reasoning effort",
            ),
            (
                json!({"tools": [{"type": "web_search"}]}),
                "only client function and text custom tools are supported",
            ),
            (
                json!({"tools": [{"type": "custom", "name": "custom", "strict": true}]}),
                "strict tool schemas require constrained tool generation",
            ),
        ] {
            let mut body = json!({"input": "x"});
            body.as_object_mut()
                .unwrap()
                .extend(field.as_object().unwrap().clone());
            assert_eq!(
                parse_responses(&body).unwrap_err().message,
                message,
                "{body}"
            );
        }
        // Explicit false is the neutral no-op.
        let request = parse_responses(&json!({"input": "x", "store": false})).unwrap();
        assert_eq!(request.input.len(), 1);
    }

    #[test]
    fn responses_input_validation_names_the_field() {
        for (body, message) in [
            (
                json!({"input": [{"role": "wizard", "content": "x"}]}),
                "invalid input role",
            ),
            (
                json!({"input": [{"type": "image_generation"}]}),
                "unsupported Responses input item image_generation",
            ),
            (
                json!({"input": [{"role": "user", "content": [{"type": "audio"}]}]}),
                "unsupported content type audio",
            ),
            (
                json!({"input": [{"type": "function_call", "call_id": "c",
                                  "name": "f", "arguments": "not json"}]}),
                "invalid tool arguments JSON:",
            ),
            (
                json!({"input": [{"type": "function_call", "call_id": "c",
                                  "name": "f", "arguments": "[1]"}]}),
                "tool arguments must be a JSON object",
            ),
            (
                json!({"input": [{"type": "function_call_output", "call_id": "c"}]}),
                "function_call_output requires output",
            ),
            (
                json!({"input": [{"type": "function_call_output", "call_id": "", "output": ""}]}),
                "call_id must be nonempty",
            ),
            (
                json!({"input": [{"type": "reasoning",
                                  "encrypted_content": "opaque"}]}),
                "encrypted-only reasoning history cannot be rendered",
            ),
        ] {
            let actual = parse_responses(&body).unwrap_err();
            assert!(
                actual.message.starts_with(message),
                "{body}: {}",
                actual.message
            );
        }
    }

    #[test]
    fn responses_include_requires_an_array_of_strings() {
        for body in [
            json!({"input": "x", "include": "message.output_text.logprobs"}),
            json!({"input": "x", "include": [5]}),
            json!({"input": "x", "include": {"a": 1}}),
            json!({"input": "x", "include": [null, 5]}),
        ] {
            let error = parse_responses(&body).unwrap_err();
            assert!(
                error
                    .message
                    .starts_with("include must be an array of strings"),
                "{body}: {}",
                error.message
            );
        }
        // Absent, empty, and null all parse to no requested includes.
        for body in [
            json!({"input": "x"}),
            json!({"input": "x", "include": []}),
            json!({"input": "x", "include": null}),
        ] {
            assert!(parse_responses(&body).unwrap().include.is_empty(), "{body}");
        }
        // A valid string array still reaches the request unchanged.
        let request =
            parse_responses(&json!({"input": "x", "include": ["message.output_text.logprobs"]}))
                .unwrap();
        assert_eq!(request.include, ["message.output_text.logprobs"]);
    }

    #[test]
    fn responses_output_items_and_response_shape_are_exact() {
        let items = [
            responses_output_item(
                "resp-1",
                0,
                ResponsesItemStatus::Completed,
                &ResponsesOutputKind::Text {
                    text: "hello".into(),
                    logprobs: Some(json!([])),
                },
            ),
            responses_output_item(
                "resp-1",
                1,
                ResponsesItemStatus::Completed,
                &ResponsesOutputKind::FunctionCall {
                    call_id: "c1".into(),
                    name: "lookup".into(),
                    namespace: Some("ns".into()),
                    arguments: "{\"q\":\"x\"}".into(),
                },
            ),
            responses_output_item(
                "resp-1",
                2,
                ResponsesItemStatus::InProgress,
                &ResponsesOutputKind::Reasoning {
                    text: "thinking".into(),
                },
            ),
        ];
        assert_eq!(items[0]["id"], "item_resp-1_0");
        assert_eq!(items[0]["type"], "message");
        assert_eq!(items[0]["role"], "assistant");
        assert_eq!(items[0]["content"][0]["type"], "output_text");
        assert_eq!(items[0]["content"][0]["logprobs"], json!([]));
        assert_eq!(items[1]["type"], "function_call");
        assert_eq!(items[1]["namespace"], "ns");
        assert_eq!(items[2]["status"], "in_progress");
        assert_eq!(items[2]["content"], json!([]));

        // Completed/incomplete empty reasoning items omit empty `reasoning_text` parts (#1047)
        // identically across DOM and direct-wire serializers.
        let empty_reasoning = ResponsesOutputKind::Reasoning {
            text: String::new(),
        };
        for status in [
            ResponsesItemStatus::Completed,
            ResponsesItemStatus::Incomplete,
        ] {
            let dom = responses_output_item("resp-1", 3, status, &empty_reasoning);
            assert_eq!(dom["type"], "reasoning");
            assert_eq!(dom["content"], json!([]));
            let mut wire = Vec::new();
            responses::write_output_item_with_id_into(
                &mut wire,
                "item_resp-1_3",
                status,
                &empty_reasoning,
            );
            let parsed: Value = serde_json::from_slice(&wire).expect("wire item JSON");
            assert_eq!(parsed, dom);
        }
        let non_empty_reasoning = ResponsesOutputKind::Reasoning {
            text: "step 1".into(),
        };
        let non_empty_dom = responses_output_item(
            "resp-1",
            4,
            ResponsesItemStatus::Completed,
            &non_empty_reasoning,
        );
        assert_eq!(
            non_empty_dom["content"],
            json!([{"type": "reasoning_text", "text": "step 1"}])
        );
        let mut non_empty_wire = Vec::new();
        responses::write_output_item_with_id_into(
            &mut non_empty_wire,
            "item_resp-1_4",
            ResponsesItemStatus::Completed,
            &non_empty_reasoning,
        );
        let non_empty_parsed: Value =
            serde_json::from_slice(&non_empty_wire).expect("non-empty wire JSON");
        assert_eq!(non_empty_parsed, non_empty_dom);

        let usage = responses_usage(9, 4, 3, 2);
        assert_eq!(usage["input_tokens"], 9);
        assert_eq!(usage["output_tokens"], 4);
        assert_eq!(usage["total_tokens"], 13);
        assert_eq!(usage["input_tokens_details"]["cached_tokens"], 3);
        assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 2);

        let response = responses_response(
            "resp-1",
            11,
            "m",
            ResponsesStatus::Incomplete,
            &items,
            Some(&usage),
            &json!({"trace": "t"}),
            false,
            &ResponsesToolChoice::Custom("patch".into()),
            &[json!({"type": "custom", "name": "patch"})],
            None,
        );
        assert_eq!(response["object"], "response");
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(response["store"], false);
        assert_eq!(response["tools"], json!([{"type": "custom", "name": "patch"}]));
        assert_eq!(response["text"]["format"]["type"], "text");
        assert_eq!(
            response["tool_choice"],
            json!({"type": "custom", "name": "patch"})
        );
        assert_eq!(response["usage"], usage);
        assert_eq!(response["error"], Value::Null);

        let failed = responses_response(
            "resp-1",
            11,
            "m",
            ResponsesStatus::Failed,
            &[],
            None,
            &json!({}),
            true,
            &ResponsesToolChoice::Auto,
            &[],
            Some(&json!({"code": "server_error", "message": "boom"})),
        );
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["error"]["code"], "server_error");
        assert_eq!(failed["usage"], Value::Null);
    }

    #[test]
    fn responses_events_carry_type_and_monotonic_sequence() {
        let frame = responses_event("response.created", 0, json!({"response": {"id": "r"}}));
        assert_eq!(frame.event.as_deref(), Some("response.created"));
        assert_eq!(frame.data["type"], "response.created");
        assert_eq!(frame.data["sequence_number"], 0);
        assert_eq!(frame.data["response"]["id"], "r");

        let completed = responses_terminal_event(7, json!({"id": "r", "status": "completed"}));
        assert_eq!(completed.event.as_deref(), Some("response.completed"));
        assert_eq!(completed.data["sequence_number"], 7);
        assert!(!completed.done);

        let incomplete = responses_terminal_event(8, json!({"id": "r", "status": "incomplete"}));
        assert_eq!(incomplete.event.as_deref(), Some("response.incomplete"));

        let failed = responses_terminal_event(9, json!({"id": "r", "status": "failed"}));
        assert_eq!(failed.event.as_deref(), Some("response.failed"));
    }

    #[test]
    fn responses_stream_lifecycle_is_named_and_monotonic() {
        let mut stream = ResponsesStream::new(
            "resp-test",
            7,
            "model",
            json!({"trace": "t"}),
            true,
            ResponsesToolChoice::Auto,
        );
        let mut frames = stream.start();
        assert_eq!(
            frames
                .iter()
                .map(|f| f.event.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("response.created"), Some("response.in_progress")]
        );
        assert!(frames
            .iter()
            .all(|f| f.data["response"]["status"] == "in_progress"));
        assert!(frames.iter().all(|f| !f.done));

        frames = stream.delta("Hi");
        assert_eq!(
            frames
                .iter()
                .map(|f| f.event.as_deref())
                .collect::<Vec<_>>(),
            vec![
                Some("response.output_item.added"),
                Some("response.content_part.added"),
                Some("response.output_text.delta"),
            ]
        );
        assert_eq!(frames[0].data["item"]["id"], "item_resp-test_0");
        assert_eq!(frames[0].data["item"]["status"], "in_progress");
        assert_eq!(frames[1].data["part"]["text"], "");
        assert_eq!(frames[2].data["delta"], "Hi");
        assert_eq!(frames[2].data["content_index"], 0);

        frames = stream.delta(" there");
        assert_eq!(frames.len(), 1);
        assert_eq!(
            frames[0].event.as_deref(),
            Some("response.output_text.delta")
        );

        let usage = responses_usage(3, 2, 1, 0);
        frames = stream.finish(ResponsesStatus::Completed, Some(&usage), None);
        assert_eq!(
            frames
                .iter()
                .map(|f| f.event.as_deref())
                .collect::<Vec<_>>(),
            vec![
                Some("response.output_text.done"),
                Some("response.content_part.done"),
                Some("response.output_item.done"),
                Some("response.completed"),
            ]
        );
        assert_eq!(frames[0].data["text"], "Hi there");
        assert_eq!(frames[2].data["item"]["content"][0]["text"], "Hi there");
        assert_eq!(frames[3].data["response"]["status"], "completed");
        assert_eq!(frames[3].data["response"]["usage"], usage);
        assert_eq!(frames[3].data["response"]["store"], false);
        assert!(
            !frames.iter().any(|f| f.done),
            "Responses never sends [DONE]"
        );

        let mut sequences: Vec<u64> = Vec::new();
        let mut empty = ResponsesStream::new(
            "resp-empty",
            1,
            "m",
            json!({}),
            true,
            ResponsesToolChoice::Auto,
        );
        let mut all = empty.start();
        all.extend(empty.finish(ResponsesStatus::Incomplete, None, None));
        for frame in &all {
            sequences.push(frame.data["sequence_number"].as_u64().expect("sequence"));
        }
        assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
        assert_eq!(all[2].event.as_deref(), Some("response.output_item.added"));
        assert_eq!(
            all.last().unwrap().event.as_deref(),
            Some("response.incomplete")
        );
        assert_eq!(
            all.last().unwrap().data["response"]["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
    }

    #[test]
    fn responses_stream_tracks_interleaved_message_and_calls() {
        let tools = vec![
            json!({"type": "function", "name": "read", "strict": true}),
            json!({"type": "function", "name": "list"}),
        ];
        let mut state = ResponsesStream::new(
            "r",
            1,
            "m",
            json!({}),
            true,
            ResponsesToolChoice::Auto,
        )
        .with_tools(tools.clone().into());

        let mut frames = state.begin_function("call-a", "read");
        assert_eq!(frames[0].data["response"]["tools"], json!(tools));
        assert_eq!(frames[1].data["response"]["tools"], json!(tools));
        assert_eq!(frames[2].data["item"], json!({
            "id": "item_r_0", "type": "function_call", "status": "in_progress",
            "call_id": "call-a", "name": "read", "arguments": ""
        }));
        frames.extend(state.function_delta(0, r#"{ "path" : "#));
        frames.extend(state.delta("Between calls"));
        frames.extend(state.begin_function("call-b", "list"));
        for (index, piece) in [(1, "{}"), (0, r#""a\n\u2603" }"#)] {
            let mut direct = state.clone();
            let mut bytes = Vec::new();
            direct.write_function_delta_into(index, piece, &mut bytes);
            let delta = state.function_delta(index, piece);
            assert_eq!(bytes, delta[0].render().as_bytes());
            assert_eq!(delta[0].data["delta"], piece);
            assert!(delta[0].data.get("content_index").is_none());
            frames.extend(delta);
        }
        let second = state.end_function(1);
        assert_eq!(second[0].data["item_id"], "item_r_2");
        assert_eq!(second[0].data["arguments"], "{}");
        assert_eq!(second[1].data["output_index"], 2);
        let second_item = second[1].data["item"].clone();
        frames.extend(second);
        let first = state.end_function(0);
        let exact = r#"{ "path" : "a\n\u2603" }"#;
        assert_eq!(first[0].data["item_id"], "item_r_0");
        assert_eq!(first[0].data["name"], "read");
        assert_eq!(first[0].data["arguments"], exact);
        assert_eq!(first[1].data["item"]["arguments"], exact);
        let first_item = first[1].data["item"].clone();
        frames.extend(first);
        let finish = state.finish(ResponsesStatus::Completed, None, None);
        assert_eq!(finish[0].data["output_index"], 1);
        let message = &finish[2].data["item"];
        assert_eq!(message["id"], "item_r_1");
        assert_eq!(message["content"][0]["text"], "Between calls");
        assert_eq!(finish[3].data["response"]["output"], json!([first_item, message, second_item]));
        assert_eq!(finish[3].data["response"]["tools"], json!(tools));
        frames.extend(finish);
        assert_eq!(
            frames.iter().map(|frame| frame.event.as_deref().unwrap()).collect::<Vec<_>>(),
            [
                "response.created", "response.in_progress", "response.output_item.added",
                "response.function_call_arguments.delta", "response.output_item.added",
                "response.content_part.added", "response.output_text.delta",
                "response.output_item.added", "response.function_call_arguments.delta",
                "response.function_call_arguments.delta", "response.function_call_arguments.done",
                "response.output_item.done", "response.function_call_arguments.done",
                "response.output_item.done", "response.output_text.done",
                "response.content_part.done", "response.output_item.done", "response.completed",
            ],
        );
        for (sequence, frame) in frames.iter().enumerate() {
            assert_eq!(frame.data["sequence_number"], sequence);
            assert_eq!(frame.data["type"].as_str(), frame.event.as_deref());
            assert!(!frame.done);
        }
        assert!(state.finish(ResponsesStatus::Completed, None, None).is_empty());
    }

    #[test]
    fn partial_function_arguments_survive_failure_and_token_cap() {
        for (status, terminal) in [
            (ResponsesStatus::Failed, "response.failed"),
            (ResponsesStatus::Incomplete, "response.incomplete"),
        ] {
            let mut state =
                ResponsesStream::new("r", 0, "m", json!({}), true, ResponsesToolChoice::Auto);
            let mut before = state.begin_function("call-0", "first");
            before.extend(state.function_delta(0, "{}"));
            before.extend(state.end_function(0));
            before.extend(state.begin_function("call-1", "second"));
            before.extend(state.function_delta(1, "{\"x\":"));
            let error = (status == ResponsesStatus::Failed)
                .then(|| json!({"code": "server_error", "message": "boom"}));
            let frames = state.finish(status, None, error.clone());
            assert_eq!(frames.len(), 3);
            assert_eq!(frames[0].data["sequence_number"], before.len());
            assert_eq!(frames[0].event.as_deref(), Some("response.function_call_arguments.done"));
            assert_eq!(frames[0].data["arguments"], "{\"x\":");
            assert_eq!(frames[0].data["item_id"], "item_r_1");
            let partial = &frames[1].data["item"];
            assert_eq!(partial["status"], "incomplete");
            assert_eq!(partial["arguments"], "{\"x\":");
            assert_eq!(frames[2].event.as_deref(), Some(terminal));
            let response = &frames[2].data["response"];
            assert_eq!(response["output"].as_array().unwrap().len(), 2);
            assert_eq!(response["output"][0]["status"], "completed");
            assert_eq!(&response["output"][1], partial);
            assert_eq!(response["error"], error.unwrap_or(Value::Null));
        }
    }

    #[test]
    fn responses_stream_set_text_drives_the_terminal_events() {
        let mut stream = ResponsesStream::new(
            "resp-text",
            1,
            "m",
            json!({}),
            true,
            ResponsesToolChoice::Auto,
        );
        let deltas = stream.delta("Hi");
        assert_eq!(
            deltas.last().unwrap().event.as_deref(),
            Some("response.output_text.delta")
        );
        assert_eq!(deltas.last().unwrap().data["delta"], "Hi");
        stream.set_text("buffered");
        let frames = stream.finish(ResponsesStatus::Completed, None, None);
        assert_eq!(
            frames
                .iter()
                .map(|f| f.event.as_deref())
                .collect::<Vec<_>>(),
            vec![
                Some("response.output_text.done"),
                Some("response.content_part.done"),
                Some("response.output_item.done"),
                Some("response.completed"),
            ]
        );
        assert_eq!(frames[0].data["text"], "buffered");
        assert_eq!(frames[1].data["part"]["text"], "buffered");
        assert_eq!(frames[2].data["item"]["content"][0]["text"], "buffered");
        assert_eq!(
            frames[3].data["response"]["output"][0]["content"][0]["text"],
            "buffered"
        );
        assert_eq!(frames[3].data["response"]["status"], "completed");
    }

    #[test]
    fn responses_tool_choice_folds_disable_parallel_tool_use() {
        let request = parse_responses(&json!({
            "input": "x",
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
        }))
        .unwrap();
        assert!(!request.parallel_tool_calls);
        assert_eq!(request.tool_choice, ResponsesToolChoice::Auto);

        // The top-level flag is combined with the tool-choice flag, not replaced.
        let request = parse_responses(&json!({
            "input": "x",
            "parallel_tool_calls": true,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
        }))
        .unwrap();
        assert!(!request.parallel_tool_calls);

        let request = parse_responses(&json!({
            "input": "x",
            "parallel_tool_calls": false,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": false},
        }))
        .unwrap();
        assert!(!request.parallel_tool_calls);

        // A string choice carries no flag and keeps the default true.
        assert!(
            parse_responses(&json!({"input": "x", "tool_choice": "auto"}))
                .unwrap()
                .parallel_tool_calls
        );

        assert_eq!(
            parse_responses(&json!({
                "input": "x",
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": "yes"},
            }))
            .unwrap_err()
            .message,
            "disable_parallel_tool_use must be boolean"
        );
    }

    #[test]
    fn completions_and_responses_refuse_global_controls() {
        for field in [
            "audio",
            "mcp_servers",
            "container",
            "prediction",
            "max_tool_calls",
        ] {
            let mut completion = json!({"prompt": "x"});
            let mut responses = json!({"input": "x"});
            completion[field] = json!({});
            responses[field] = json!({});
            assert_eq!(
                parse_completions(&completion).unwrap_err().message,
                format!("{field} is not supported"),
                "{completion}"
            );
            assert_eq!(
                parse_responses(&responses).unwrap_err().message,
                format!("{field} is not supported"),
                "{responses}"
            );
        }
        let message =
            "context_management supports only preserving all thinking; server-side context edits are not supported";
        assert_eq!(
            parse_completions(&json!({
                "prompt": "x",
                "context_management": {"edits": [{"type": "bogus"}]},
            }))
            .unwrap_err()
            .message,
            message
        );
        assert_eq!(
            parse_responses(&json!({
                "input": "x",
                "context_management": {"edits": []},
            }))
            .unwrap_err()
            .message,
            message
        );
        // An explicit false is Flare's neutral no-op for the rejected controls.
        assert!(parse_completions(&json!({"prompt": "x", "audio": false})).is_ok());
        assert!(parse_responses(&json!({"input": "x", "audio": false})).is_ok());
    }

    #[test]
    fn responses_refuses_logprobs_and_multiple_choices() {
        for (field, message) in [
            (
                json!({"logprobs": true}),
                "responses use include and top_logprobs",
            ),
            (
                json!({"prompt_logprobs": 2}),
                "prompt_logprobs requires completions or chat completions",
            ),
            (json!({"n": 2}), "n must be 1"),
            (json!({"n": 0}), "n must be positive"),
            (
                json!({"best_of": 2}),
                "best_of must equal n; ranked sampling is not supported",
            ),
            (
                json!({"logprob_token_ids": [1]}),
                "logprob_token_ids requires generation logprobs to be enabled",
            ),
            (
                json!({"return_tokens_as_token_ids": "yes"}),
                "return_tokens_as_token_ids must be boolean",
            ),
            (
                json!({"logprob_token_ids": [-1]}),
                "logprob_token_ids must contain nonnegative int32 integers",
            ),
            (
                json!({"logprob_token_ids": "1"}),
                "logprob_token_ids must be an array of integers",
            ),
        ] {
            let mut body = json!({"input": "x"});
            body.as_object_mut()
                .unwrap()
                .extend(field.as_object().unwrap().clone());
            assert_eq!(
                parse_responses(&body).unwrap_err().message,
                message,
                "{body}"
            );
        }

        let too_many = (0..129).collect::<Vec<_>>();
        assert_eq!(
            parse_responses(&json!({
                "input": "x",
                "include": ["message.output_text.logprobs"],
                "logprob_token_ids": too_many,
            }))
            .unwrap_err()
            .message,
            "logprob_token_ids accepts at most 128 elements"
        );

        let request = parse_responses(&json!({
            "input": "x",
            "include": ["message.output_text.logprobs"],
            "logprob_token_ids": [4, 4, 9],
            "return_tokens_as_token_ids": true,
            "n": 1,
            "best_of": 1,
        }))
        .unwrap();
        assert_eq!(request.logprob_token_ids, vec![4, 9]);
        assert!(request.return_tokens_as_token_ids);
    }

    #[test]
    fn responses_tool_choice_is_validated_against_declared_tools() {
        for (body, message) in [
            (
                json!({"input": "x", "tool_choice": "required"}),
                "required tool choice needs at least one tool",
            ),
            (
                json!({"input": "x", "tool_choice": {"type": "function", "name": "missing"}}),
                "selected tool \"missing\" is not declared in tools",
            ),
            (
                json!({
                    "input": "x",
                    "tools": [{"type": "custom", "name": "patch"}],
                    "tool_choice": {"type": "function", "name": "patch"},
                }),
                "tool_choice type must match the selected tool definition",
            ),
            (
                json!({
                    "input": "x",
                    "tools": [{"type": "function", "name": "lookup"}],
                    "tool_choice": {"type": "custom", "name": "lookup"},
                }),
                "tool_choice type must match the selected tool definition",
            ),
            (
                json!({
                    "input": "x",
                    "tools": [
                        {"type": "function", "name": "f"},
                        {"type": "function", "name": "f"},
                    ],
                }),
                "tool names must be nonempty and unambiguous, with object schemas",
            ),
            (
                json!({
                    "input": "x",
                    "tools": [{"type": "function", "name": "f", "parameters": []}],
                }),
                "tool names must be nonempty and unambiguous, with object schemas",
            ),
            (
                json!({"input": "x", "tools": [{"type": "function", "name": ""}]}),
                "tool names must be nonempty and unambiguous, with object schemas",
            ),
            (
                json!({
                    "input": "x",
                    "tools": [{"type": "custom", "name": "patch", "format": {"type": "json"}}],
                }),
                "custom tool format must be text, Lark, or regex",
            ),
        ] {
            assert_eq!(
                parse_responses(&body).unwrap_err().message,
                message,
                "{body}"
            );
        }

        // Both strict spellings make it into the package's tool plan.
        let request = parse_responses(&json!({
            "input": "x",
            "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object"}, "strict": true},
                {"type": "function", "name": "save", "strict": false},
            ],
            "tool_choice": {"type": "function", "name": "lookup"},
        }))
        .unwrap();
        assert_eq!(
            request.tool_choice,
            ResponsesToolChoice::Function("lookup".into())
        );

        assert_eq!(request.tools[0]["strict"], true);
        assert_eq!(request.tools[1]["strict"], false);
        assert!(request.tools[1].get("parameters").is_none());

        // Nullable optional fields on flat function tools are treated as absent
        // across both `/v1/responses` validation and chat `tool_plan` translation.
        let nullable_req = parse_responses(&json!({
            "input": "x",
            "tools": [
                {
                    "type": "function",
                    "name": "ping",
                    "description": null,
                    "parameters": null,
                    "strict": null,
                }
            ],
        }))
        .unwrap();
        let nested_tool = crate::serve::responses_chat_tool_from_flat(&nullable_req.tools[0]);
        let plan = crate::grammar_serve::tool_plan(&json!({"tools": [nested_tool]}))
            .unwrap()
            .unwrap();
        assert_eq!(plan.tools.len(), 1);
        assert_eq!(plan.tools[0].name, "ping");
        assert!(plan.tools[0].description.is_none());
        assert!(!plan.tools[0].parameters_declared);
        assert_eq!(plan.tools[0].strict, None);

        let tools: Vec<_> = (0..=crate::grammar_serve::MAX_TOOLS)
            .map(|i| json!({"type": "function", "name": format!("f{i}")}))
            .collect();
        assert!(parse_responses(&json!({"input": "x", "tools": tools})).unwrap_err().message.contains("at most"));

        // Matching function and custom declarations pass.
        let request = parse_responses(&json!({
            "input": "x",
            "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object"}},
                {"type": "custom", "name": "patch",
                 "format": {"type": "grammar", "syntax": "lark", "definition": "start: /x/"}},
            ],
            "tool_choice": {"type": "function", "name": "lookup"},
        }))
        .unwrap();
        assert_eq!(
            request.tool_choice,
            ResponsesToolChoice::Function("lookup".into())
        );

        // Names are qualified by their namespace, and nested namespaces are
        // not a shape the reference accepts.
        let request = parse_responses(&json!({
            "input": "x",
            "tools": [{"type": "namespace", "name": "ns", "tools": [
                {"type": "function", "name": "lookup"}
            ]}],
            "tool_choice": {"type": "function", "name": "ns__lookup"},
        }))
        .unwrap();
        assert_eq!(
            request.tool_choice,
            ResponsesToolChoice::Function("ns__lookup".into())
        );
        assert_eq!(
            parse_responses(&json!({
                "input": "x",
                "tools": [{"type": "namespace", "name": "ns", "tools": [
                    {"type": "function", "name": "lookup"}
                ]}],
                "tool_choice": {"type": "function", "name": "lookup"},
            }))
            .unwrap_err()
            .message,
            "selected tool \"lookup\" is not declared in tools"
        );
        assert_eq!(
            parse_responses(&json!({
                "input": "x",
                "tools": [{"type": "namespace", "name": "outer", "tools": [
                    {"type": "namespace", "name": "inner", "tools": []}
                ]}],
            }))
            .unwrap_err()
            .message,
            "only client function and text custom tools are supported"
        );
    }

    #[test]
    fn responses_stream_direct_wire_matches_dom_byte_for_byte() {
        let render_frames = |frames: &[SseFrame]| -> Vec<u8> {
            let mut buf = Vec::new();
            for frame in frames {
                frame.render_into(&mut buf);
            }
            buf
        };
        let raw_tools = vec![
            json!({
                "type": "function",
                "name": "read_file",
                "description": "Read \"quoted\"\nfile",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }),
            json!({
                "type": "function",
                "name": "run_cmd",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }),
        ];
        let cached = lookup_or_validate_responses_tools(&raw_tools).expect("valid tools");
        let uncached_arc: std::sync::Arc<[Value]> = raw_tools.clone().into();
        let choices = [
            ResponsesToolChoice::Auto,
            ResponsesToolChoice::None,
            ResponsesToolChoice::Required,
            ResponsesToolChoice::Function("read_file".into()),
            ResponsesToolChoice::Custom("custom\"name\n1".into()),
        ];

        for (case_idx, choice) in choices.iter().enumerate() {
            let tools_opt = match case_idx % 3 {
                0 => Some(std::sync::Arc::clone(&cached.echo_tools)),
                1 => Some(std::sync::Arc::clone(&uncached_arc)),
                _ => None,
            };
            let metadata = if case_idx % 2 == 0 {
                json!({})
            } else {
                json!({"session": "s\"1\n2", "turn": case_idx})
            };
            let make_stream = || {
                let s = ResponsesStream::new(
                    "resp_\"esc\"\n1",
                    1_700_000_000 + case_idx as u64,
                    "org/model\"v1",
                    metadata.clone(),
                    case_idx % 2 == 0,
                    choice.clone(),
                );
                if let Some(t) = tools_opt.as_ref() {
                    s.with_tools(std::sync::Arc::clone(t))
                } else {
                    s
                }
            };

            // 1. Interleaved tool call + text with '<' + incomplete second call.
            let mut dom = make_stream();
            let mut wire = make_stream();
            let mut dom_bytes = Vec::new();
            let mut wire_bytes = Vec::new();

            dom_bytes.extend_from_slice(&render_frames(&dom.begin_function("call_\"1", "read_file")));
            wire.write_begin_function_into("call_\"1", "read_file", &mut wire_bytes);
            for frag in ["{\"path\":", "\"src/main.rs\n", "🦀\"}"] {
                dom_bytes.extend_from_slice(&render_frames(&dom.function_delta(0, frag)));
                wire.write_function_delta_into(0, frag, &mut wire_bytes);
            }
            dom_bytes.extend_from_slice(&render_frames(&dom.end_function(0)));
            wire.write_end_function_into(0, &mut wire_bytes);

            for frag in ["Step 1: <tool_call> ", "check\t\"a\\b\"\n", "done"] {
                dom_bytes.extend_from_slice(&render_frames(&dom.delta(frag)));
                wire.write_delta_into(frag, &mut wire_bytes);
            }
            dom_bytes.extend_from_slice(&render_frames(&dom.begin_function("call_2", "run_cmd")));
            wire.write_begin_function_into("call_2", "run_cmd", &mut wire_bytes);
            dom_bytes.extend_from_slice(&render_frames(&dom.function_delta(1, "{\"cmd\":\"ls")));
            wire.write_function_delta_into(1, "{\"cmd\":\"ls", &mut wire_bytes);

            let usage = ResponsesUsage {
                input_tokens: 1200,
                output_tokens: 85,
                cached_tokens: 1024,
                reasoning_tokens: 19,
            };
            let usage_val = responses_usage(
                usage.input_tokens,
                usage.output_tokens,
                usage.cached_tokens,
                usage.reasoning_tokens,
            );
            dom_bytes.extend_from_slice(&render_frames(&dom.finish(
                ResponsesStatus::Incomplete,
                Some(&usage_val),
                None,
            )));
            wire.write_finish_into(ResponsesStatus::Incomplete, Some(usage), &mut wire_bytes);
            assert_eq!(
                String::from_utf8(wire_bytes).unwrap(),
                String::from_utf8(dom_bytes).unwrap(),
                "interleaved incomplete case {case_idx}"
            );
            assert_eq!(wire.finished_tool_calls(), 2);
            if tools_opt.is_some() {
                assert_eq!(
                    wire.finished_message_text(),
                    Some("Step 1: <tool_call> check\t\"a\\b\"\ndone")
                );
            } else {
                assert_eq!(wire.finished_message_text(), None);
            }

            // 2. Empty stream + set_text before start + Completed.
            let mut dom = make_stream();
            let mut wire = make_stream();
            dom.set_text("buffered \"answer\"");
            wire.set_text("buffered \"answer\"");
            let dom_bytes = render_frames(&dom.finish(ResponsesStatus::Completed, Some(&usage_val), None));
            let mut wire_bytes = Vec::new();
            wire.write_finish_into(ResponsesStatus::Completed, Some(usage), &mut wire_bytes);
            assert_eq!(
                String::from_utf8(wire_bytes).unwrap(),
                String::from_utf8(dom_bytes).unwrap(),
                "pending set_text case {case_idx}"
            );
            assert_eq!(wire.finished_tool_calls(), 0);

            // 3. Failure with error object mid-stream.
            let mut dom = make_stream();
            let mut wire = make_stream();
            let mut dom_bytes = render_frames(&dom.delta("partial"));
            let mut wire_bytes = Vec::new();
            wire.write_delta_into("partial", &mut wire_bytes);
            let err = json!({"message": "boom \"500\"", "type": "server_error", "code": "server_error"});
            dom_bytes.extend_from_slice(&render_frames(&dom.finish(
                ResponsesStatus::Failed,
                None,
                Some(err.clone()),
            )));
            wire.write_finish_with_error_into(
                ResponsesStatus::Failed,
                None,
                Some(&err),
                &mut wire_bytes,
            );
            assert_eq!(
                String::from_utf8(wire_bytes).unwrap(),
                String::from_utf8(dom_bytes).unwrap(),
                "failed case {case_idx}"
            );

            // 4. Mixed direct begin/end + legacy DOM finish (used by replay tests).
            let mut mixed_a = make_stream();
            let mut mixed_b = make_stream();
            let mut a_bytes = Vec::new();
            mixed_a.write_begin_function_into("c1", "read_file", &mut a_bytes);
            mixed_a.write_function_delta_into(0, "{\"path\":\"x\"}", &mut a_bytes);
            mixed_a.write_end_function_into(0, &mut a_bytes);
            a_bytes.extend_from_slice(&render_frames(&mixed_a.finish(
                ResponsesStatus::Completed,
                Some(&usage_val),
                None,
            )));
            let mut b_bytes = render_frames(&mixed_b.begin_function("c1", "read_file"));
            b_bytes.extend_from_slice(&render_frames(&mixed_b.function_delta(0, "{\"path\":\"x\"}")));
            b_bytes.extend_from_slice(&render_frames(&mixed_b.end_function(0)));
            mixed_b.write_finish_into(ResponsesStatus::Completed, Some(usage), &mut b_bytes);
            assert_eq!(
                String::from_utf8(a_bytes).unwrap(),
                String::from_utf8(b_bytes).unwrap(),
                "mixed dom/wire interop case {case_idx}"
            );
        }
    }

    #[test]
    fn responses_buffered_direct_wire_matches_dom_byte_for_byte() {
        let raw_tools = [json!({
            "type": "function",
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        })];
        let cached = lookup_or_validate_responses_tools(&raw_tools).expect("valid tools");
        let usage = ResponsesUsage {
            input_tokens: 420,
            output_tokens: 33,
            cached_tokens: 256,
            reasoning_tokens: 7,
        };
        let usage_val = responses_usage(
            usage.input_tokens,
            usage.output_tokens,
            usage.cached_tokens,
            usage.reasoning_tokens,
        );
        let metadata = json!({"k": "v\n\"1\""});
        let choice = ResponsesToolChoice::Function("lookup".into());
        let items = [
            responses_output_item(
                "resp_\"buf\"",
                0,
                ResponsesItemStatus::Completed,
                &ResponsesOutputKind::Text {
                    text: "Calling\t\"tool\"\n".into(),
                    logprobs: None,
                },
            ),
            responses_output_item(
                "resp_\"buf\"",
                1,
                ResponsesItemStatus::Completed,
                &ResponsesOutputKind::FunctionCall {
                    call_id: "call_0".into(),
                    name: "lookup".into(),
                    namespace: Some("ns".into()),
                    arguments: "{\"q\":\"rust 🦀\"}".into(),
                },
            ),
        ];
        for status in [
            ResponsesStatus::Completed,
            ResponsesStatus::Incomplete,
            ResponsesStatus::Failed,
        ] {
            let err = (status == ResponsesStatus::Failed)
                .then(|| json!({"message": "err", "type": "server_error"}));
            let dom = responses_response(
                "resp_\"buf\"",
                99,
                "model/1",
                status,
                &items,
                Some(&usage_val),
                &metadata,
                false,
                &choice,
                &raw_tools,
                err.as_ref(),
            );
            let want = serde_json::to_vec(&dom).unwrap();
            let mut got = Vec::new();
            write_responses_response_into(
                &mut got,
                "resp_\"buf\"",
                99,
                "model/1",
                status,
                Some(usage),
                &metadata,
                false,
                &choice,
                Some(&cached.echo_tools),
                err.as_ref(),
                |buf| -> Result<(), ()> {
                    write_responses_text_item_into(
                        buf,
                        "resp_\"buf\"",
                        0,
                        ResponsesItemStatus::Completed,
                        "Calling\t\"tool\"\n",
                        None,
                    );
                    buf.push(b',');
                    write_responses_function_call_item_into(
                        buf,
                        "resp_\"buf\"",
                        1,
                        ResponsesItemStatus::Completed,
                        "call_0",
                        "lookup",
                        Some("ns"),
                        "{\"q\":\"rust 🦀\"}",
                    );
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(
                String::from_utf8(got).unwrap(),
                String::from_utf8(want).unwrap(),
                "status={status:?}"
            );
        }
    }

    #[test]
    fn responses_tools_cache_handles_hits_key_order_and_ghost_eviction() {
        // A store owned by this test alone: every other test thread in this
        // binary shares `RESPONSES_TOOLS_CACHE`, and `serve::responses` clears
        // it, so admission here must not race them.
        let cache = TestResponsesToolsCache::new();
        let make_menu = |tag: usize| -> Vec<Value> {
            vec![json!({
                "type": "function",
                "name": format!("tool_{tag}"),
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "number"}}}
            })]
        };
        let m0 = make_menu(0);
        let first = cache.lookup(&m0).unwrap();
        let second = cache.lookup(&m0).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first.echo_tools, &second.echo_tools));
        assert!(std::sync::Arc::ptr_eq(
            &first.echo_tools_json,
            &second.echo_tools_json
        ));
        let cached_json = cache.cached_json(&first.echo_tools).expect("in cache");
        assert!(std::sync::Arc::ptr_eq(&cached_json, &first.echo_tools_json));
        assert_eq!(cached_json.as_ref(), serde_json::to_vec(&m0).unwrap().as_slice());

        // Different key order inside parameters must NOT match the cached entry.
        let m0_reordered = vec![json!({
            "type": "function",
            "name": "tool_0",
            "parameters": {"type": "object", "properties": {"b": {"type": "number"}, "a": {"type": "string"}}}
        })];
        let reordered = cache.lookup(&m0_reordered).unwrap();
        assert!(!std::sync::Arc::ptr_eq(
            &first.echo_tools,
            &reordered.echo_tools
        ));
        assert_eq!(
            reordered.echo_tools_json.as_ref(),
            serde_json::to_vec(&m0_reordered).unwrap().as_slice()
        );

        // Fill the remaining 14 slots (16 total), then probe with one-shot menus:
        // ghost admission must protect `m0` from one-shot eviction.
        for tag in 1..=14 {
            let _ = cache.lookup(&make_menu(tag)).unwrap();
        }
        // Re-touch m0 so it sits at MRU.
        let m0_hot = cache.lookup(&m0).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first.echo_tools, &m0_hot.echo_tools));

        for oneshot in 100..130 {
            let entry = cache.lookup(&make_menu(oneshot)).unwrap();
            assert!(
                cache.cached_json(&entry.echo_tools).is_none(),
                "one-shot menu {oneshot} must not evict hot menus on first sight"
            );
        }
        assert!(
            cache.cached_json(&first.echo_tools).is_some(),
            "hot menu m0 must remain resident after one-shot scan"
        );
        // Second sight of one-shot menu 100 passes the ghost gate and admits.
        let promoted = cache.lookup(&make_menu(100)).unwrap();
        assert!(
            cache.cached_json(&promoted.echo_tools).is_some(),
            "repeated menu must admit after ghost hit"
        );
    }

    #[test]
    fn responses_tools_fingerprint_separates_same_name_different_schema_and_key_order() {
        let base = vec![json!({
            "type": "function",
            "name": "bash",
            "description": "Run a shell command in the workspace",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_ms": {"type": "integer"}
                },
                "required": ["command"]
            }
        })];
        let diff_desc = vec![json!({
            "type": "function",
            "name": "bash",
            "description": "Run a sandboxed shell command in the repo",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_ms": {"type": "integer"}
                },
                "required": ["command"]
            }
        })];
        let reordered_props = vec![json!({
            "type": "function",
            "name": "bash",
            "description": "Run a shell command in the workspace",
            "parameters": {
                "type": "object",
                "properties": {
                    "timeout_ms": {"type": "integer"},
                    "command": {"type": "string"}
                },
                "required": ["command"]
            }
        })];
        let diff_prop_type = vec![json!({
            "type": "function",
            "name": "bash",
            "description": "Run a shell command in the workspace",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_ms": {"type": "number"}
                },
                "required": ["command"]
            }
        })];
        let f_base = TestResponsesToolsCache::fingerprint_of(&base).unwrap();
        let f_desc = TestResponsesToolsCache::fingerprint_of(&diff_desc).unwrap();
        let f_reord = TestResponsesToolsCache::fingerprint_of(&reordered_props).unwrap();
        let f_type = TestResponsesToolsCache::fingerprint_of(&diff_prop_type).unwrap();
        assert_ne!(f_base, f_desc, "different description must differ");
        assert_ne!(f_base, f_reord, "reordered property keys must differ");
        assert_ne!(f_base, f_type, "different property type must differ");

        let cache = TestResponsesToolsCache::new();
        let a = cache.lookup(&base).unwrap();
        let b = cache.lookup(&diff_desc).unwrap();
        let c = cache.lookup(&reordered_props).unwrap();
        let d = cache.lookup(&diff_prop_type).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&a.echo_tools, &b.echo_tools));
        assert!(!std::sync::Arc::ptr_eq(&a.echo_tools, &c.echo_tools));
        assert!(!std::sync::Arc::ptr_eq(&a.echo_tools, &d.echo_tools));
        assert!(std::sync::Arc::ptr_eq(
            &a.echo_tools,
            &cache.lookup(&base).unwrap().echo_tools
        ));
    }

    #[test]
    fn responses_tools_cache_concurrent_readers_hit_without_false_misses() {
        let cache = std::sync::Arc::new(TestResponsesToolsCache::new());
        let menu: std::sync::Arc<Vec<Value>> = std::sync::Arc::new(
            (0..64usize)
                .map(|i| {
                    json!({
                        "type": "function",
                        "name": format!("coding_tool_{i}"),
                        "description": format!("Perform workspace action #{i} with structured args"),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "line": {"type": "integer"},
                                "content": {"type": "string"}
                            },
                            "required": ["path"]
                        }
                    })
                })
                .collect(),
        );
        // Seed the hot menu at MRU slot 0.
        let seeded = cache.lookup(&menu).unwrap();
        let seeded_ptr = std::sync::Arc::clone(&seeded.echo_tools);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let cache = std::sync::Arc::clone(&cache);
            let menu = std::sync::Arc::clone(&menu);
            let seeded_ptr = std::sync::Arc::clone(&seeded_ptr);
            handles.push(std::thread::spawn(move || {
                for _ in 0..200 {
                    let hit = cache.lookup(&menu).unwrap();
                    assert!(
                        std::sync::Arc::ptr_eq(&hit.echo_tools, &seeded_ptr),
                        "concurrent RwLock readers on MRU menu must never suffer false misses"
                    );
                    let json = cache
                        .cached_json(&hit.echo_tools)
                        .expect("cached_json must succeed under concurrent readers");
                    assert!(std::sync::Arc::ptr_eq(&json, &hit.echo_tools_json));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn responses_tools_cache_concurrent_readers_and_colliding_writer_stay_consistent() {
        let cache = std::sync::Arc::new(TestResponsesToolsCache::new());
        let hot_menu: std::sync::Arc<Vec<Value>> = std::sync::Arc::new(
            (0..32usize)
                .map(|i| {
                    json!({
                        "type": "function",
                        "name": format!("shared_tool_{i}"),
                        "description": format!("Hot tenant tool #{i}"),
                        "parameters": {
                            "type": "object",
                            "properties": {"arg": {"type": "string"}},
                            "required": ["arg"]
                        }
                    })
                })
                .collect(),
        );
        let seeded = cache.lookup(&hot_menu).unwrap();
        let seeded_ptr = std::sync::Arc::clone(&seeded.echo_tools);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

        let writer_cache = std::sync::Arc::clone(&cache);
        let writer_stop = std::sync::Arc::clone(&stop);
        let writer = std::thread::spawn(move || {
            let mut variant = 0usize;
            while !writer_stop.load(std::sync::atomic::Ordering::Relaxed) {
                let alt: Vec<Value> = (0..32usize)
                    .map(|i| {
                        json!({
                            "type": "function",
                            "name": format!("shared_tool_{i}"),
                            "description": format!("Other tenant variant {variant} tool #{i}"),
                            "parameters": {
                                "type": "object",
                                "properties": {"arg": {"type": "string"}},
                                "required": ["arg"]
                            }
                        })
                    })
                    .collect();
                let res = writer_cache.lookup(&alt).unwrap();
                assert_eq!(res.echo_tools.len(), 32);
                variant += 1;
            }
        });

        let mut readers = Vec::new();
        for _ in 0..6 {
            let cache = std::sync::Arc::clone(&cache);
            let hot_menu = std::sync::Arc::clone(&hot_menu);
            let seeded_ptr = std::sync::Arc::clone(&seeded_ptr);
            let seeded_json = std::sync::Arc::clone(&seeded.echo_tools_json);
            readers.push(std::thread::spawn(move || {
                let mut hits = 0usize;
                for _ in 0..150 {
                    let got = cache.lookup(&hot_menu).unwrap();
                    assert_eq!(got.echo_tools_json.as_ref(), seeded_json.as_ref());
                    if std::sync::Arc::ptr_eq(&got.echo_tools, &seeded_ptr) {
                        hits += 1;
                    }
                }
                hits
            }));
        }
        let total_hits: usize = readers.into_iter().map(|h| h.join().unwrap()).sum();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        writer.join().unwrap();
        // Hot menu should stay resident and serve the vast majority of reads as Arc hits
        // even while another thread continuously churns same-name menus through ghost admission.
        assert!(
            total_hits > 800,
            "expected >800/900 Arc hits under concurrent writer churn, got {total_hits}"
        );
    }

    #[test]
    fn parse_completions_single_pass_refusal_order_and_logprob_token_id_dedup() {
        // Multi-error refusal order must remain identical: `logit_bias` before
        // `suffix`, `suffix` before `tools`, `tools` before `audio`, `audio`
        // before `context_management`.
        let err = parse_completions(&json!({
            "prompt": "hi",
            "context_management": {"x": 1},
            "audio": {"voice": "alloy"},
            "tools": [],
            "suffix": "end",
            "logit_bias": {"1": 1.0}
        }))
        .unwrap_err();
        assert!(err.message.contains("logit_bias"), "got: {}", err.message);

        let err = parse_completions(&json!({
            "prompt": "hi",
            "context_management": {"x": 1},
            "audio": {"voice": "alloy"},
            "tools": [],
            "suffix": "end"
        }))
        .unwrap_err();
        assert!(err.message.contains("suffix"), "got: {}", err.message);

        let err = parse_completions(&json!({
            "prompt": "hi",
            "context_management": {"x": 1},
            "audio": {"voice": "alloy"},
            "tools": []
        }))
        .unwrap_err();
        assert!(err.message.contains("tools"), "got: {}", err.message);

        let err = parse_completions(&json!({
            "prompt": "hi",
            "context_management": {"x": 1},
            "audio": {"voice": "alloy"}
        }))
        .unwrap_err();
        assert!(err.message.contains("audio"), "got: {}", err.message);

        // 128-element `logprob_token_ids` exercises the 256-slot stack table,
        // including edge IDs `0` and `i32::MAX` plus duplicate preservation order.
        let mut raw_ids = Vec::with_capacity(128);
        raw_ids.push(json!(0));
        raw_ids.push(json!(i32::MAX));
        for i in 0..63u32 {
            raw_ids.push(json!(i * 1009 + 7));
            raw_ids.push(json!(i * 1009 + 7));
        }
        assert_eq!(raw_ids.len(), 128);
        let req = parse_completions(&json!({
            "prompt": "hello",
            "logprobs": 5,
            "logprob_token_ids": raw_ids
        }))
        .unwrap();
        let mut expected = vec![0u32, i32::MAX as u32];
        for i in 0..63u32 {
            expected.push(i * 1009 + 7);
        }
        assert_eq!(req.logprob_token_ids, expected);

        // > 128 elements is still rejected.
        let too_many: Vec<Value> = (0..129u32).map(|i| json!(i)).collect();
        let err = parse_completions(&json!({
            "prompt": "hello",
            "logprobs": 5,
            "logprob_token_ids": too_many
        }))
        .unwrap_err();
        assert!(err.message.contains("128"), "got: {}", err.message);
    }

    #[test]
    fn translate_messages_turns_multi_block_exact_concat_for_inline_and_heap_counts() {
        for block_count in [0usize, 1, 2, 5, 8, 12] {
            let blocks: Vec<Value> = (0..block_count)
                .map(|i| json!({"type": "text", "text": format!("block-{i}:payload")}))
                .collect();
            let body = json!({
                "model": "deepseek-v4.1",
                "max_tokens": 64,
                "system": blocks.clone(),
                "messages": [{"role": "user", "content": blocks}]
            });
            let (chat_body, stops) =
                crate::protocols::parse_messages_to_chat_body(&body, true, false).unwrap();
            assert!(stops.is_empty());
            let msgs = chat_body["messages"].as_array().unwrap();
            assert_eq!(msgs.len(), 2);
            let want_sys: String = (0..block_count)
                .map(|i| format!("block-{i}:payload"))
                .collect::<Vec<_>>()
                .join("\n");
            let want_user: String = (0..block_count)
                .map(|i| format!("block-{i}:payload"))
                .collect::<Vec<_>>()
                .join("\n\n");
            assert_eq!(msgs[0]["content"].as_str().unwrap(), want_sys);
            assert_eq!(msgs[1]["content"].as_str().unwrap(), want_user);
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for Responses tools RwLock cache, multi-block messages, and parse_completions"]
    fn bench_protocols_responses_cache_and_messages_fast_paths() {
        use std::time::Instant;

        // 1. 8-thread concurrent lookup on a realistic 64-tool coding menu (~40 KiB JSON).
        let cache = std::sync::Arc::new(TestResponsesToolsCache::new());
        let menu: std::sync::Arc<Vec<Value>> = std::sync::Arc::new(
            (0..64usize)
                .map(|i| {
                    json!({
                        "type": "function",
                        "name": format!("workspace_tool_{i:02}"),
                        "description": format!("Execute workspace coding operation #{i} with strict schema validation and deterministic output"),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Absolute workspace file path"},
                                "start_line": {"type": "integer", "description": "1-based start line"},
                                "end_line": {"type": "integer", "description": "1-based inclusive end line"},
                                "content": {"type": "string", "description": "Replacement body"}
                            },
                            "required": ["path"]
                        }
                    })
                })
                .collect(),
        );
        let seeded = cache.lookup(&menu).unwrap();
        let seeded_ptr = std::sync::Arc::clone(&seeded.echo_tools);
        // Warm single-thread lookup
        let iters_st = 5_000u32;
        let t0 = Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters_st {
            let hit = cache.lookup(std::hint::black_box(&menu)).unwrap();
            sink += hit.echo_tools_json.len();
        }
        let st_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters_st);
        eprintln!("BENCH_PROTO responses_tools_hit_1t us={st_us:.3} sink={sink}");

        // 8-thread concurrent lookup (RwLock shared readers + 0 false misses)
        let iters_mt = 2_000u32;
        let t1 = Instant::now();
        let mut handles = Vec::new();
        for _ in 0..8 {
            let cache = std::sync::Arc::clone(&cache);
            let menu = std::sync::Arc::clone(&menu);
            let seeded_ptr = std::sync::Arc::clone(&seeded_ptr);
            handles.push(std::thread::spawn(move || {
                let mut hits = 0usize;
                for _ in 0..iters_mt {
                    let hit = cache.lookup(std::hint::black_box(&menu)).unwrap();
                    hits += usize::from(std::sync::Arc::ptr_eq(&hit.echo_tools, &seeded_ptr));
                }
                hits
            }));
        }
        let total_hits: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let mt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters_mt * 8);
        eprintln!(
            "BENCH_PROTO responses_tools_hit_8t us_per_op={mt_us:.3} hits={total_hits}/{}",
            iters_mt * 8
        );

        // 2. Multi-block Anthropic turn concat (128 KiB block 0 + 3 trailing blocks):
        // compare new single-alloc two-pass `translate_messages_turns_into` vs legacy
        // `bi == 0 => to_string(); reserve + push_str` reallocating block 0.
        let big0 = "a".repeat(128 * 1024);
        let tail = "b".repeat(4 * 1024);
        let turns = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": big0},
                {"type": "text", "text": tail},
                {"type": "text", "text": tail},
                {"type": "text", "text": "short trailing instruction"}
            ]
        })];
        let iters_msg = 5_000u32;
        let t2 = Instant::now();
        let mut out = Vec::with_capacity(4);
        let mut len_sum = 0usize;
        for _ in 0..iters_msg {
            out.clear();
            let role = crate::protocols::translate_messages_turns_into(
                std::hint::black_box(&turns),
                false,
                &mut out,
            )
            .unwrap();
            len_sum += role.len() + out[0]["content"].as_str().unwrap().len();
        }
        let msg_us = t2.elapsed().as_secs_f64() * 1e6 / f64::from(iters_msg);

        let t2_ref = Instant::now();
        let mut ref_len_sum = 0usize;
        for _ in 0..iters_msg {
            let blocks = std::hint::black_box(turns[0]["content"].as_array().unwrap());
            let mut joined = String::new();
            for (bi, b) in blocks.iter().enumerate() {
                let t = b["text"].as_str().unwrap();
                if bi == 0 {
                    joined = t.to_string();
                } else {
                    joined.reserve(2 + t.len());
                    joined.push_str("\n\n");
                    joined.push_str(t);
                }
            }
            ref_len_sum += 4 + joined.len();
            std::hint::black_box(joined);
        }
        let msg_ref_us = t2_ref.elapsed().as_secs_f64() * 1e6 / f64::from(iters_msg);
        assert_eq!(len_sum, ref_len_sum);
        eprintln!(
            "BENCH_PROTO messages_multiblock_136k ref_us={msg_ref_us:.3} new_us={msg_us:.3} speedup={:.2}x sink={len_sum}",
            msg_ref_us / msg_us
        );

        // 3. `parse_completions` with 128 `logprob_token_ids`.
        let ids_128: Vec<Value> = (0..128u32).map(|i| json!(i * 131 + 3)).collect();
        let comp_body = json!({
            "model": "deepseek-v4.1",
            "prompt": "fn main() {",
            "max_tokens": 256,
            "stream": true,
            "stream_options": {"include_usage": true},
            "logprobs": 5,
            "logprob_token_ids": ids_128,
            "stop": ["\n\n", "```"]
        });
        let iters_comp = 20_000u32;
        let t3 = Instant::now();
        let mut comp_sink = 0usize;
        for _ in 0..iters_comp {
            let req = parse_completions(std::hint::black_box(&comp_body)).unwrap();
            comp_sink += req.logprob_token_ids.len();
        }
        let comp_us = t3.elapsed().as_secs_f64() * 1e6 / f64::from(iters_comp);
        eprintln!("BENCH_PROTO parse_completions_128ids us={comp_us:.3} sink={comp_sink}");
    }

    #[test]
    fn responses_allowed_tools_parses_validates_and_serializes_identically() {
        let req_body = json!({
            "model": "m",
            "input": "check repo",
            "tools": [
                {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
                {"type": "function", "name": "edit_file", "parameters": {"type": "object"}},
                {"type": "custom", "name": "patch"}
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "read_file"},
                    {"type": "function", "name": "read_file"}
                ]
            }
        });
        let parsed = parse_responses(&req_body).expect("valid allowed_tools responses request");
        assert_eq!(
            parsed.tool_choice,
            ResponsesToolChoice::AllowedTools {
                required: true,
                tools: vec!["read_file".to_string()],
            }
        );

        // Direct wire serializer and DOM builder must match byte-for-byte.
        let dom = responses_response(
            "resp_1",
            10,
            "m",
            ResponsesStatus::Completed,
            &[],
            None,
            &json!({}),
            true,
            &parsed.tool_choice,
            &[],
            None,
        );
        let mut wire = Vec::new();
        write_responses_response_into::<std::convert::Infallible, _>(
            &mut wire,
            "resp_1",
            10,
            "m",
            ResponsesStatus::Completed,
            None,
            &json!({}),
            true,
            &parsed.tool_choice,
            None,
            None,
            |_| Ok(()),
        )
        .unwrap();
        let wire_val: Value = serde_json::from_slice(&wire).unwrap();
        assert_eq!(wire_val, dom);
        assert_eq!(
            wire_val["tool_choice"],
            json!({
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "read_file"}]
            })
        );

        // Undeclared tool, custom tool, and empty allowed list must be refused.
        for bad_choice in [
            json!({"type": "allowed_tools", "mode": "auto", "tools": []}),
            json!({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "missing"}]}),
            json!({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "patch"}]}),
            json!({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "custom", "name": "patch"}]}),
        ] {
            let mut body = req_body.clone();
            body["tool_choice"] = bad_choice;
            assert!(parse_responses(&body).is_err(), "must reject {body}");
        }
    }
