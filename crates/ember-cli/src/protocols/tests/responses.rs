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
                json!({"tools": [{"type": "function", "name": "f", "strict": true}]}),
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
            None,
        );
        assert_eq!(response["object"], "response");
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(response["store"], false);
        assert_eq!(response["tools"], json!([]));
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
